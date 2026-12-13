# [TPU-V1] 27 Nov 2026: minimal GGUF reader (numpy memmap) + dequantizers written for any array module (numpy or
# jax.numpy), so the same code dequantizes on the host (CPU check) or on the TPU chips (fast load).
import numpy as np, struct

GT = {0: 'F32', 1: 'F16', 2: 'Q4_0', 8: 'Q8_0', 12: 'Q4_K', 14: 'Q6_K', 30: 'BF16'}
BLK = {2: (32, 18), 8: (32, 34), 14: (256, 210), 12: (256, 144), 0: (1, 4), 1: (1, 2), 30: (1, 2)}


class GGUF:
    def __init__(self, path):
        self.f = open(path, 'rb'); b = self.f.read(1 << 24); p = 0
        def u(n, fmt):
            nonlocal p; v = struct.unpack_from(fmt, b, p)[0]; p += n; return v
        def s():
            nonlocal p; n = u(8, '<Q'); v = b[p:p + n].decode('utf8', 'replace'); p += n; return v
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        fm = {0: '<B', 1: '<b', 2: '<H', 3: '<h', 4: '<I', 5: '<i', 6: '<f', 7: '<B', 10: '<Q', 11: '<q', 12: '<d'}
        def val(t):
            nonlocal p
            if t == 8: return s()
            if t == 9:
                et = u(4, '<I'); n = u(8, '<Q')
                if et in sz and n > 64: p += sz[et] * n; return None
                return [val(et) for _ in range(n)]
            return u(sz[t], fm[t])
        assert b[:4] == b'GGUF'; p = 4; u(4, '<I'); nt = u(8, '<Q'); nkv = u(8, '<Q'); self.kv = {}
        for _ in range(nkv):
            k = s(); t = u(4, '<I'); self.kv[k] = val(t)
        self.t = {}
        for _ in range(nt):
            name = s(); nd = u(4, '<I'); ne = [u(8, '<Q') for _ in range(nd)]; ty = u(4, '<I'); off = u(8, '<Q')
            self.t[name] = (ne, ty, off)
        al = self.kv.get('general.alignment', 32); self.data0 = (p + al - 1) // al * al
        self.mm = np.memmap(path, dtype=np.uint8, mode='r')

    def raw(self, name):
        ne, ty, off = self.t[name]; n = int(np.prod(ne)); be, bb = BLK[ty]
        return self.mm[self.data0 + off: self.data0 + off + n // be * bb], ne, ty

    def rows(self, name, r0, r1):   # raw bytes of rows [r0, r1) of a 2-D tensor
        ne, ty, off = self.t[name]; be, bb = BLK[ty]; rb = ne[0] // be * bb
        return self.mm[self.data0 + off + r0 * rb: self.data0 + off + r1 * rb], ne, ty


def split_blocks(raw, ty):
    """host side: raw bytes -> (scale halves as uint16 array, payload uint8 array), both contiguous."""
    be, bb = BLK[ty]; a = np.asarray(raw).reshape(-1, bb)
    if ty == 2: return np.ascontiguousarray(a[:, :2]).view(np.uint16).reshape(-1), np.ascontiguousarray(a[:, 2:])
    if ty == 8: return np.ascontiguousarray(a[:, :2]).view(np.uint16).reshape(-1), np.ascontiguousarray(a[:, 2:])
    if ty == 14: return np.ascontiguousarray(a[:, 208:210]).view(np.uint16).reshape(-1), np.ascontiguousarray(a[:, :208])
    raise ValueError(ty)


def f16(xp, h):   # uint16 bits -> float32
    return h.view(xp.float16).astype(xp.float32) if xp is np else __import__('jax').lax.bitcast_convert_type(h, xp.float16).astype(xp.float32)


def deq(xp, d16, q, ty, K, out=None):
    """d16: [nb] uint16 scales, q: [nb, payload] uint8 -> [nb*be/K, K] float32 (rows of K)."""
    d = f16(xp, d16)[:, None]
    if ty == 2:
        lo = (q & 0xF).astype(xp.int8) - 8; hi = (q >> 4).astype(xp.int8) - 8
        w = xp.concatenate([lo, hi], axis=1).astype(xp.float32) * d
    elif ty == 8:
        w = (q.view(xp.int8) if xp is np else __import__('jax').lax.bitcast_convert_type(q, xp.int8)).astype(xp.float32) * d
    elif ty == 14:
        ql = q[:, :128].reshape(-1, 2, 64); qh = q[:, 128:192].reshape(-1, 2, 32)
        sc = (q[:, 192:208].view(xp.int8) if xp is np else __import__('jax').lax.bitcast_convert_type(q[:, 192:208], xp.int8)).astype(xp.float32).reshape(-1, 2, 8)
        a, b2 = ql[:, :, :32], ql[:, :, 32:]
        q1 = ((a & 0xF) | (((qh >> 0) & 3) << 4)).astype(xp.int32) - 32
        q2 = ((b2 & 0xF) | (((qh >> 2) & 3) << 4)).astype(xp.int32) - 32
        q3 = ((a >> 4) | (((qh >> 4) & 3) << 4)).astype(xp.int32) - 32
        q4 = ((b2 >> 4) | (((qh >> 6) & 3) << 4)).astype(xp.int32) - 32
        def sc_of(base):   # l in 0..31 -> is = l//16 -> scale index base + is
            return xp.repeat(sc[:, :, base:base + 2], 16, axis=2)
        parts = [q1 * sc_of(0), q2 * sc_of(2), q3 * sc_of(4), q4 * sc_of(6)]   # each [nb, 2, 32]
        w = xp.stack(parts, axis=2).reshape(-1, 256) * d     # order per half: q1(0-31) q2(32-63) q3(64-95) q4(96-127)
    else:
        raise ValueError(ty)
    return w.reshape(-1, K)


def tensor_f32(g, name):   # small tensors (norms, scalars) on the host
    raw, ne, ty = g.raw(name)
    if ty == 0: return np.asarray(raw).view(np.float32).reshape(ne[::-1]).copy()
    if ty == 1: return np.asarray(raw).view(np.float16).astype(np.float32).reshape(ne[::-1])
    d, q = split_blocks(raw, ty); return deq(np, d, q, ty, ne[0])


if __name__ == '__main__':
    import sys, collections
    g = GGUF(sys.argv[1]); c = collections.Counter()
    for n, (ne, ty, off) in g.t.items(): c[(GT.get(ty, ty), len(ne))] += 1
    print(c); print({k: v for k, v in g.kv.items() if 'gemma' in k or 'rope' in k or 'context' in k})
    for n in ['token_embd.weight', 'blk.0.attn_q.weight', 'blk.0.attn_v.weight', 'blk.5.attn_q.weight', 'blk.5.attn_k.weight',
              'blk.0.ffn_down.weight', 'blk.0.attn_output.weight', 'rope_freqs.weight', 'blk.0.layer_output_scale.weight']:
        print(n, g.t.get(n) and (g.t[n][0], GT.get(g.t[n][1])))
    print(sorted(set(n.split('.', 2)[2] for n in g.t if n.startswith('blk.5.'))))
