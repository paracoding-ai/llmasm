"""Cut a Gemma 4 31B GGUF into N tensor-parallel slices (one file per part) for the split engine (engine_gemma -DTPN=N).

Part r keeps: its 1/N of the attention heads (rows of attn_q; the matching columns of attn_output), its 1/N of the
key/value heads (sliding-window layers: 16 heads / N; global layers: the one key head its query heads use, as there are
only 4), its 1/N of the feed-forward rows (ffn_gate, ffn_up; the matching columns of ffn_down), and its 1/N of the
vocabulary rows (token_embd: the word table, used both to look words up and to score the next word). Everything else
(norms, rope frequencies, scales) is copied whole. The header's key-value section is copied byte for byte.
Usage: python3 slice_gguf.py <in.gguf> <out_dir> [N]
"""
import sys, os, struct, numpy as np
src, out, N = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8
NH, NKVS, NKVG, HDS, HDG = 32, 16, 4, 256, 512
f = open(src, "rb"); mm = np.memmap(src, dtype=np.uint8, mode="r")
def rd(fmt): return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]
assert f.read(4) == b"GGUF"; ver = rd("I"); nt = rd("Q"); nkv = rd("Q"); kv0 = f.tell()
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
align = 32
def skip(t):
    if t == 8: n = rd("Q"); f.seek(n, 1)
    elif t == 9: et = rd("I"); n = rd("Q"); [skip(et) for _ in range(n)] if et in (8, 9) else f.seek(SZ[et] * n, 1)
    else: f.seek(SZ[t], 1)
for _ in range(nkv):
    kl = rd("Q"); key = f.read(kl).decode(); t = rd("I")
    if key == "general.alignment": align = rd("I"); continue
    skip(t)
kv1 = f.tell(); f.seek(kv0); KV = f.read(kv1 - kv0)
TI = []
for _ in range(nt):
    nl = rd("Q"); name = f.read(nl).decode(); nd = rd("I"); ne = [rd("Q") for _ in range(nd)]; ty = rd("I"); off = rd("Q"); TI.append((name, ne, ty, off))
data0 = (f.tell() + align - 1) // align * align
BLK = {2: (32, 18), 8: (32, 34), 12: (256, 144), 14: (256, 210), 0: (1, 4), 1: (1, 2), 30: (1, 2)}   # type: (weights per block, bytes per block)
def rowbytes(ty, K): w, b = BLK[ty]; return K // w * b
def tensor(name, ne, ty, off):
    K = ne[0]; R = int(np.prod(ne[1:])) if len(ne) > 1 else 1; rb = rowbytes(ty, K); return mm[data0 + off: data0 + off + R * rb].reshape(R, rb), K, R, rb
def colslice(A, ty, K, k0, k1):
    w, b = BLK[ty]; assert k0 % w == 0 and k1 % w == 0; return np.ascontiguousarray(A[:, k0 // w * b: k1 // w * b])
os.makedirs(out, exist_ok=True)
for r in range(N):
    outs = []                                                  # (name, ne, ty, bytes)
    for name, ne, ty, off in TI:
        A, K, R, rb = tensor(name, ne, ty, off); p = name.split(".")
        if name == "token_embd.weight":
            v = R // N; B = A[r * v:(r + 1) * v]; outs.append((name, [K, v], ty, B)); continue
        if p[0] != "blk": outs.append((name, ne, ty, A)); continue
        kind = ".".join(p[2:]); swa = any(t[0] == f"blk.{p[1]}.attn_v.weight" for t in TI); hd = HDS if swa else HDG; nkvh = NKVS if swa else NKVG
        hq = NH // N; h0 = r * hq
        if kind == "attn_q.weight": outs.append((name, [K, hq * hd], ty, A[h0 * hd:(h0 + hq) * hd]))
        elif kind in ("attn_k.weight", "attn_v.weight"):
            if nkvh >= N: kq = nkvh // N; k0 = r * kq
            else: kq = 1; k0 = h0 // (NH // nkvh)
            outs.append((name, [K, kq * hd], ty, A[k0 * hd:(k0 + kq) * hd]))
        elif kind == "attn_output.weight": outs.append((name, [hq * hd, R], ty, colslice(A, ty, K, h0 * hd, (h0 + hq) * hd)))
        elif kind in ("ffn_gate.weight", "ffn_up.weight"): fr = R // N; outs.append((name, [K, fr], ty, A[r * fr:(r + 1) * fr]))
        elif kind == "ffn_down.weight": fk = K // N; outs.append((name, [fk, R], ty, colslice(A, ty, K, r * fk, (r + 1) * fk)))
        else: outs.append((name, ne, ty, A))
    path = os.path.join(out, f"part{r}of{N}.gguf"); g = open(path, "wb")
    g.write(b"GGUF" + struct.pack("<IQQ", ver, len(outs), nkv)); g.write(KV)
    offs = []; o = 0
    for name, ne, ty, B in outs: o = (o + align - 1) // align * align; offs.append(o); o += B.nbytes
    for (name, ne, ty, B), o in zip(outs, offs):
        nb = name.encode(); g.write(struct.pack("<Q", len(nb)) + nb + struct.pack("<I", len(ne)) + b"".join(struct.pack("<Q", x) for x in ne) + struct.pack("<IQ", ty, o))
    g.write(b"\0" * ((-g.tell()) % align)); base = g.tell()
    for (name, ne, ty, B), o in zip(outs, offs):
        pad = base + o - g.tell(); g.write(b"\0" * pad); g.write(np.ascontiguousarray(B).tobytes())
    g.close(); print(f"part {r}: {os.path.getsize(path) / 1e9:.2f} GB, {len(outs)} tensors", flush=True)
