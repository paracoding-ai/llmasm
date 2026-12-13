# ref_beam.py - plain numpy reference for Reflection Beam 1.0 NVFP4 (follows transformers modeling_beam.py), fp32 throughout.
# usage: python3 ref_beam.py DIR NLAYERS tok1 tok2 ...   -> prints "S x <layer> ..." for the LAST position (same format as engine_beam BEAM_DUMP=1),
# and, when NLAYERS == 52, "TOP id:logit ..." (softcapped) for the last position.
import sys, os, json, struct, math, glob
import numpy as np

D, NH, NKV, HD, NL, NE, TOPK, NGRP, TOPG, SWA = 5120, 48, 8, 128, 52, 256, 8, 8, 4, 512
EPS, SOFTCAP, RSCALE = 1e-6, 30.0, 2.5

F8 = np.zeros(256, np.float32)
for i in range(256):
    s, e, m = i >> 7, (i >> 3) & 15, i & 7
    v = float('nan') if (e == 15 and m == 7) else (m / 8.0 * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7))
    F8[i] = -v if s else v
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)

class Store:
    def __init__(self, d):
        self.t = {}
        for f in sorted(glob.glob(os.path.join(d, '*.safetensors'))):
            with open(f, 'rb') as fh:
                n = struct.unpack('<Q', fh.read(8))[0]; hdr = json.loads(fh.read(n))
            mm = np.memmap(f, np.uint8, 'r')
            for k, v in hdr.items():
                if k == '__metadata__': continue
                a, b = v['data_offsets']; self.t[k] = (mm, 8 + n + a, 8 + n + b, v['dtype'], v['shape'])
    def raw(self, k):
        mm, a, b, dt, sh = self.t[k]; return np.asarray(mm[a:b]), dt, sh
    def f32(self, k):
        r, dt, sh = self.raw(k)
        if dt == 'BF16': return (r.view(np.uint16).astype(np.uint32) << 16).view(np.float32).reshape(sh)
        if dt == 'F32': return r.view(np.float32).reshape(sh).copy()
        raise ValueError(k + ' ' + dt)
    def nvfp4(self, pre):
        c, dt, sh = self.raw(pre + 'weight'); assert dt == 'U8', (pre, dt)
        rows, half = sh; cols = half * 2
        codes = c.reshape(rows, half)
        w = np.empty((rows, cols), np.float32); w[:, 0::2] = E2M1[codes & 15]; w[:, 1::2] = E2M1[codes >> 4]
        s, dt2, sh2 = self.raw(pre + 'weight_scale'); assert dt2 == 'F8_E4M3'
        w *= np.repeat(F8[s.reshape(rows, cols // 16)], 16, axis=1)
        return w * self.f32(pre + 'weight_scale_2').reshape(-1)[0]

def rms(x, w): return x / np.sqrt(np.mean(x.astype(np.float64) ** 2, -1, keepdims=True) + EPS).astype(np.float32) * w
def silu(x): return x / (1 + np.exp(-x))
def sig(x): return 1 / (1 + np.exp(-x))

def main():
    d, nl = sys.argv[1], int(sys.argv[2]); toks = [int(t) for t in sys.argv[3:]]; T = len(toks)
    S = Store(d)
    r, dt, sh = S.raw('model.embed_tokens.weight'); E = r.view(np.uint16).reshape(sh)
    x = (E[toks].astype(np.uint32) << 16).view(np.float32).copy()          # [T, D]
    pos = np.arange(T)
    inv = 10000.0 ** (-np.arange(0, HD, 2, dtype=np.float32) / HD)
    ang = pos[:, None] * inv[None, :]; cos = np.cos(np.concatenate([ang, ang], -1)); sin = np.sin(np.concatenate([ang, ang], -1))
    def rope(v):  # v [T, H, HD]
        rh = np.concatenate([-v[..., HD // 2:], v[..., :HD // 2]], -1)
        return v * cos[:, None, :] + rh * sin[:, None, :]
    for l in range(nl):
        p = f'model.layers.{l}.'
        h = rms(x, S.f32(p + 'input_layernorm.weight'))
        q = (h @ S.f32(p + 'self_attn.q_proj.weight').T).reshape(T, NH, HD)
        k = (h @ S.f32(p + 'self_attn.k_proj.weight').T).reshape(T, NKV, HD)
        v = (h @ S.f32(p + 'self_attn.v_proj.weight').T).reshape(T, NKV, HD)
        g = (h @ S.f32(p + 'self_attn.gate_proj.weight').T).reshape(T, NH, HD)
        q = rms(q, S.f32(p + 'self_attn.q_norm.weight')); k = rms(k, S.f32(p + 'self_attn.k_norm.weight'))
        full = (l % 6) == 5
        if full: q = q * np.exp(0.1 * np.log1p((pos + 1) / 2048.0)).astype(np.float32)[:, None, None]
        else: q, k = rope(q), rope(k)
        rep = NH // NKV; k = np.repeat(k, rep, 1); v = np.repeat(v, rep, 1)
        sc = np.einsum('thd,shd->hts', q, k) / math.sqrt(HD)
        mask = pos[None, :] <= pos[:, None]
        if not full: mask &= pos[None, :] > pos[:, None] - SWA
        sc = np.where(mask[None], sc, -np.inf); sc = np.exp(sc - sc.max(-1, keepdims=True)); sc /= sc.sum(-1, keepdims=True)
        o = np.einsum('hts,shd->thd', sc, v)
        o = o * sig(g + S.f32(p + 'self_attn.gate_bias')[None, :, None])
        a = o.reshape(T, NH * HD) @ S.f32(p + 'self_attn.o_proj.weight').T
        a = rms(a, S.f32(p + 'post_attention_layernorm.weight'))
        i = 2 * (l + 1); x = a / math.sqrt(i) + x * math.sqrt((i - 1) / i)
        h = rms(x, S.f32(p + 'pre_feedforward_layernorm.weight'))
        if l < 3:
            m = (silu(h @ S.f32(p + 'mlp.gate_proj.weight').T) * (h @ S.f32(p + 'mlp.up_proj.weight').T)) @ S.f32(p + 'mlp.down_proj.weight').T
        else:
            sc = sig(h @ S.f32(p + 'mlp.gate.weight').T); ch = sc + S.f32(p + 'mlp.gate.e_score_correction_bias')[None]
            m = np.zeros_like(h); use = {}
            for t in range(T):
                gs = np.sort(ch[t].reshape(NGRP, -1), -1)[:, -2:].sum(-1); keep = np.argsort(-gs, kind='stable')[:TOPG]
                c = np.full(NE, -np.inf, np.float32)
                for gi in keep: c[gi * 32:(gi + 1) * 32] = ch[t, gi * 32:(gi + 1) * 32]
                sel = np.argsort(-c, kind='stable')[:TOPK]; w = sc[t, sel]; w = w / (w.sum() + 1e-20)
                if t == T - 1: print('E', l, ' '.join(str(e) for e in sel), ' '.join('%.4f' % z for z in w))
                for e, we in zip(sel, w): use.setdefault(int(e), []).append((t, we))
            for e, lst in use.items():   # one expert at a time keeps memory small
                q3 = f'{p}mlp.experts.{e}.'
                G, U, Dn = S.nvfp4(q3 + 'gate_proj.'), S.nvfp4(q3 + 'up_proj.'), S.nvfp4(q3 + 'down_proj.')
                for t, we in lst: m[t] += we * ((silu(G @ h[t]) * (U @ h[t])) @ Dn.T)
                del G, U, Dn
            m *= RSCALE
        m = rms(m, S.f32(p + 'post_feedforward_layernorm.weight'))
        i += 1; x = m / math.sqrt(i) + x * math.sqrt((i - 1) / i)
        z = x[-1]; print('S x %d sum %.6e rms %.6e v0 %.6e v1 %.6e v2 %.6e v3 %.6e' % (l, z.sum(), math.sqrt((z.astype(np.float64) ** 2).mean()), z[0], z[1], z[2], z[3]), flush=True)
    if nl == NL:
        h = rms(x[-1:], S.f32('model.norm.weight'))[0]
        r, dt, sh = S.raw('lm_head.weight'); W = r.view(np.uint16).reshape(sh)
        lg = np.concatenate([((W[i:i + 8192].astype(np.uint32) << 16).view(np.float32) @ h) for i in range(0, sh[0], 8192)])
        lg = np.tanh(lg / SOFTCAP) * SOFTCAP; top = np.argsort(-lg)[:10]
        print('TOP ' + ' '.join('%d:%.4f' % (t, lg[t]) for t in top))

main()
