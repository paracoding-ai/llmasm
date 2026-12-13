#!/usr/bin/env python3
# llmasm phase 2: how many bits of information do the quantized weights actually carry?
# Per tensor: Shannon entropy (order-0) of the 4-bit / 6-bit codes, order-1 (adjacent-pair) entropy
# per symbol, entropy of the per-sub-block scales and mins, and bits stored. Sums to a whole-model
# compressibility figure. GGUF Q4_K block = 256 weights in 144 bytes; Q6_K = 256 weights in 210 bytes.
import sys, numpy as np, collections
sys.path.insert(0, '/root/llama.cpp/gguf-py')
from gguf import GGUFReader, GGMLQuantizationType as T
def H(counts):
    p = counts[counts > 0] / counts.sum(); return float(-(p * np.log2(p)).sum())
def ent(sym, k):
    c = np.bincount(sym.ravel(), minlength=k).astype(np.float64); return H(c)
def ent_pairs(sym, k):  # order-1: H(pair)/2 per symbol, pairs within rows
    s = sym.reshape(-1); pairs = s[0:len(s)//2*2].reshape(-1, 2); idx = pairs[:,0].astype(np.int64)*k + pairs[:,1]
    return H(np.bincount(idx, minlength=k*k).astype(np.float64)) / 2
r = GGUFReader(sys.argv[1])
rows = []; tot_bits_stored = 0; tot_bits_h0 = 0; tot_bits_h1 = 0; tot_w = 0
per_type = collections.defaultdict(lambda: [0, 0, 0, 0])
for t in r.tensors:
    n = int(np.prod(t.shape)); raw = np.frombuffer(t.data.tobytes(), dtype=np.uint8)
    stored = raw.size * 8
    if t.tensor_type == T.Q4_K:
        b = raw.reshape(-1, 144); qs = b[:, 16:144]; codes = np.concatenate([qs & 0xF, qs >> 4], axis=1)
        h0 = ent(codes, 16); h1 = ent_pairs(codes, 16); sc = b[:, 4:16]
        hs = ent(sc, 256)                       # packed 6-bit scales+mins, as bytes
        hd = ent(b[:, 0:4].view(np.uint16), 65536)  # d, dmin f16
        side = (12*hs + 2*hd) / 256             # side-info bits per weight if entropy-coded
        bits_h0 = n*h0 + side*n; bits_h1 = n*h1 + side*n; kind = 'Q4_K'
    elif t.tensor_type == T.Q6_K:
        b = raw.reshape(-1, 210); ql = b[:, 0:128]; qh = b[:, 128:192]
        lo = np.concatenate([ql & 0xF, ql >> 4], axis=1)        # 256 low nibbles
        hi2 = np.concatenate([(qh >> s) & 3 for s in (0, 2, 4, 6)], axis=1)  # 256 two-bit highs
        codes = (lo | (hi2 << 4)).astype(np.uint8)
        h0 = ent(codes, 64); h1 = ent_pairs(codes, 64); hs = ent(b[:, 192:208], 256); hd = ent(b[:, 208:210].view(np.uint16), 65536)
        side = (16*hs + 1*hd) / 256; bits_h0 = n*h0 + side*n; bits_h1 = n*h1 + side*n; kind = 'Q6_K'
    else:
        kind = T(t.tensor_type).name; h0 = h1 = side = float('nan'); bits_h0 = bits_h1 = stored
    rows.append((t.name, kind, n, stored/n, h0, h1, side))
    tot_bits_stored += stored; tot_bits_h0 += bits_h0; tot_bits_h1 += bits_h1; tot_w += n
    pt = per_type[kind]; pt[0] += n; pt[1] += stored; pt[2] += bits_h0; pt[3] += bits_h1
print(f"{'tensor':44s} {'type':6s} {'weights':>11s} {'stored':>7s} {'H0':>6s} {'H1':>6s} {'side':>5s}")
for name, kind, n, bpw, h0, h1, side in rows:
    print(f"{name:44s} {kind:6s} {n:11d} {bpw:7.3f} {h0:6.3f} {h1:6.3f} {side:5.3f}")
print("\nPER TYPE  (bits/weight: stored, if entropy-coded order-0, order-1)")
for k, (n, s, b0, b1) in sorted(per_type.items()):
    print(f"  {k:6s} weights={n:12d} stored={s/n:6.3f} h0={b0/n:6.3f} h1={b1/n:6.3f}  -> order-0 saves {100*(1-b0/s):5.1f}%  order-1 saves {100*(1-b1/s):5.1f}%")
print(f"\nWHOLE MODEL: {tot_w/1e9:.2f} B weights, stored {tot_bits_stored/8/1e9:.3f} GB = {tot_bits_stored/tot_w:.3f} bits/weight")
print(f"  entropy-coded order-0: {tot_bits_h0/8/1e9:.3f} GB ({tot_bits_h0/tot_w:.3f} b/w) -> {100*(1-tot_bits_h0/tot_bits_stored):.1f}% fewer bytes per token")
print(f"  entropy-coded order-1: {tot_bits_h1/8/1e9:.3f} GB ({tot_bits_h1/tot_w:.3f} b/w) -> {100*(1-tot_bits_h1/tot_bits_stored):.1f}% fewer bytes per token")
