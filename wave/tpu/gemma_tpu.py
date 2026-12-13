# [TPU-V1] 27 Nov 2026, operator: "Try a 15-minute TPU test of Gemma 31B."  Gemma 4 31B in JAX, read straight from our
# Q4_0 GGUF (the same file the C engine uses), dequantized to bf16 ON the chips and split 4 ways (tensor parallel over
# the chips of one TPU host: heads, key/value heads, feed-forward rows and the vocabulary).  The layer maths follow
# bench/engine_gemma.c line for line (unscaled q.k, V = unit-rms K on the global layers, proportional rope there, output
# scale per layer, logit softcap 30).
#   python3 gemma_tpu.py cpucheck MODEL     on the box: layer-by-layer on the CPU (f32), score the reference sequence
#   python3 gemma_tpu.py tpu MODEL          on the TPU host: load, score, generate, time chunk sizes
import os, sys, time, json
import numpy as np
from gguf_np import GGUF, split_blocks, deq, tensor_f32

D, NH, FF, V, HDS, HDG, NKVS, NKVG, NL, SW, EPS, CAP = 5376, 32, 21504, 262144, 256, 512, 16, 4, 60, 1024, 1e-6, 30.0
GLOB = [(l % 6) == 5 for l in range(NL)]
REF = [int(t) for t in "2 105 2364 107 6974 496 565 1292 600 7623 506 1548 529 1076 18060 528 496 10820 236825 236812 236779 236745 236764 1594 625 607 1845 236779 3970 580 236743 236771 236764 236743 236770 236764 236743 236778 236810 236810 532 75276 236825 236812 236779 13740 568 1930 753 8097 508 77372 236784 7720 779 532 2072 506 1594 3938 236761 106 107 105 4368 107 100 45518 107 101  8291 563 506 8688 529 506 5499 1527 1292 1699 506 8143 5213 66217 48745 1107 508 236858 236751 8417 125546 837 175460 1186".split()]
SCORE_FROM = 69          # C engine: SCORE mean 0.2316 over 24 tokens (positions 69..92), 8 parts: 0.2353
NPROMPT = 70             # the generation prompt of the 8-machine run = REF[:70]

import jax, jax.numpy as jnp
F32 = jnp.float32


def rms(x, w=None):
    x = x.astype(F32); y = x * jax.lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + EPS)
    return y * w if w is not None else y


def rope(x, pos, base, ff):          # x [T, H, hd], neox halves, as rope_tab()/rope() in the C engine
    hd = x.shape[-1]; h = hd // 2
    inv = jnp.power(jnp.float32(base), -2.0 * jnp.arange(h, dtype=F32) / hd)
    if ff is not None: inv = inv / ff
    th = pos.astype(F32)[:, None] * inv[None, :]
    c, s = jnp.cos(th)[:, None, :], jnp.sin(th)[:, None, :]
    a, b = x[..., :h], x[..., h:]
    return jnp.concatenate([a * c - b * s, a * s + b * c], -1)


def mm(x, w, dt):                    # x [T, K] . w[R, K]^T -> [T, R] (f32 accumulate)
    return jnp.einsum('tk,rk->tr', x.astype(dt), w, preferred_element_type=F32)


def layer(x, w, kc, vc, pos, glob, ff, dt, shard=lambda a, s: a):
    """x [T, D] f32, pos [T] (consecutive), kc/vc [S, nkv, hd] cache; returns x, kc, vc."""
    hd, nkv = (HDG, NKVG) if glob else (HDS, NKVS); T = x.shape[0]; base = 1e6 if glob else 1e4
    xn = rms(x, w['attn_norm'])
    q = shard(mm(xn, w['q'], dt).reshape(T, NH, hd), 'h'); kr = shard(mm(xn, w['k'], dt).reshape(T, nkv, hd), 'h')
    v = rms(kr) if glob else rms(shard(mm(xn, w['v'], dt).reshape(T, nkv, hd), 'h'))
    q = rope(rms(q, w['q_norm']), pos, base, ff if glob else None)
    k = rope(rms(kr, w['k_norm']), pos, base, ff if glob else None)
    kc = jax.lax.dynamic_update_slice(kc, k.astype(kc.dtype), (pos[0], 0, 0))
    vc = jax.lax.dynamic_update_slice(vc, v.astype(vc.dtype), (pos[0], 0, 0))
    S = kc.shape[0]; qg = q.reshape(T, nkv, NH // nkv, hd)
    sc = jnp.einsum('tgjh,sgh->tgjs', qg.astype(kc.dtype), kc, preferred_element_type=F32)
    sp = jnp.arange(S)[None, :]; m = sp <= pos[:, None]
    if not glob: m = m & (sp > pos[:, None] - SW)
    p = jax.nn.softmax(jnp.where(m[:, None, None, :], sc, -1e30), axis=-1)
    o = jnp.einsum('tgjs,sgh->tgjh', p.astype(vc.dtype), vc, preferred_element_type=F32).reshape(T, NH * hd)
    x = x + rms(mm(o, w['o'], dt), w['post_attn'])
    xn = rms(x, w['ffn_norm'])
    h = jax.nn.gelu(mm(xn, w['gate'], dt), approximate=True) * mm(xn, w['up'], dt)
    x = (x + rms(mm(h, w['down'], dt), w['post_ffw'])) * w['out_scale']
    return x, kc, vc


NAMES = {'attn_norm': 'attn_norm.weight', 'q_norm': 'attn_q_norm.weight', 'k_norm': 'attn_k_norm.weight',
         'post_attn': 'post_attention_norm.weight', 'ffn_norm': 'ffn_norm.weight', 'post_ffw': 'post_ffw_norm.weight',
         'out_scale': 'layer_output_scale.weight'}
MATS = {'q': 'attn_q.weight', 'k': 'attn_k.weight', 'v': 'attn_v.weight', 'o': 'attn_output.weight',
        'gate': 'ffn_gate.weight', 'up': 'ffn_up.weight', 'down': 'ffn_down.weight'}


def nll(lg, t, cap=True):            # lg [V] logits (raw: cap=True) -> softcapped NLL of token t
    lg = lg.astype(np.float64)
    if cap: lg = CAP * np.tanh(lg / CAP)
    m = lg.max(); return float(np.log(np.exp(lg - m).sum()) + m - lg[t])


# ------------------------------------------------------------------------------------------------ CPU check (the box)
def cpucheck(path):
    g = GGUF(path); ff = tensor_f32(g, 'rope_freqs.weight'); T = len(REF); S = T
    emb_rows = lambda toks: np.stack([deq(np, *split_blocks(g.rows('token_embd.weight', t, t + 1)[0], 14), 14, D)[0] for t in toks])
    x = jnp.asarray(emb_rows(REF) * np.float32(np.sqrt(D)))
    pos = jnp.arange(T, dtype=jnp.int32)
    fl = {gl: jax.jit(lambda x, w, kc, vc, pos, gl=gl: layer(x, w, kc, vc, pos, gl, jnp.asarray(ff), F32)[0]) for gl in (False, True)}
    t0 = time.time()
    for l in range(NL):
        gl = GLOB[l]; w = {k: jnp.asarray(tensor_f32(g, f'blk.{l}.{n}')) for k, n in NAMES.items()}
        for k, n in MATS.items():
            if k == 'v' and gl: continue
            raw, ne, ty = g.raw(f'blk.{l}.{n}'); w[k] = jnp.asarray(deq(np, *split_blocks(raw, ty), ty, ne[0]))
        hd, nkv = (HDG, NKVG) if gl else (HDS, NKVS)
        z = jnp.zeros((S, nkv, hd), F32); x = fl[gl](x, w, z, z, pos)
        if l % 10 == 0: print(f'layer {l} done {time.time() - t0:.0f}s', flush=True)
    xn = np.asarray(rms(x, jnp.asarray(tensor_f32(g, 'output_norm.weight'))))[SCORE_FROM:T - 1]   # positions 69..92
    lg = np.zeros((xn.shape[0], V), np.float32); CH = 16384
    for r in range(0, V, CH):
        e = deq(np, *split_blocks(g.rows('token_embd.weight', r, r + CH)[0], 14), 14, D); lg[:, r:r + CH] = xn @ e.T
    sc = [nll(lg[i], REF[SCORE_FROM + i + 1]) for i in range(lg.shape[0])]
    for i, s in enumerate(sc): print(f'SCORE {SCORE_FROM + i} {s:.4f}')
    print(f'SCORE mean {np.mean(sc):.4f} over {len(sc)} tokens (C engine 0.2316); argmax at last prompt pos {int(lg[0].argmax())}')


# ------------------------------------------------------------------------------------------------ TPU run
def report(k, v):
    print(f'== {k}: {v}', flush=True)
    try:
        import urllib.request
        r = urllib.request.Request(f'http://metadata.google.internal/computeMetadata/v1/instance/guest-attributes/wave/{k}',
                                   data=str(v).encode(), method='PUT', headers={'Metadata-Flavor': 'Google'})
        urllib.request.urlopen(r, timeout=5).read()
    except Exception as e:
        print('guest attr failed', e, flush=True)


def tpu(path):
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    t00 = time.time(); devs = jax.devices(); n = len(devs); report('devices', f'{n} x {devs[0].device_kind}')
    mesh = Mesh(np.array(devs), ('m',)); NS = lambda *s: NamedSharding(mesh, P(*s)); BF = jnp.bfloat16
    g = GGUF(path); ff = jnp.asarray(tensor_f32(g, 'rope_freqs.weight'))
    dq = {}
    def load(name, col=False):     # -> [R, K] bf16, split by rows (or columns for o/down)
        raw, ne, ty = g.raw(name); d16, q = split_blocks(raw, ty)
        key = (ty, ne[0], col)
        if key not in dq:
            dq[key] = jax.jit(lambda d, q, ty=ty, K=ne[0]: deq(jnp, d, q, ty, K).astype(BF),
                              out_shardings=NS(None, 'm') if col else NS('m', None))
        return dq[key](jax.device_put(d16, NS('m')), jax.device_put(q, NS('m', None)))
    SL = [l for l in range(NL) if not GLOB[l]]; GL_ = [l for l in range(NL) if GLOB[l]]
    params = {'emb': load('token_embd.weight')}; jax.block_until_ready(params); report('loaded_emb', f'{time.time() - t00:.0f}s')
    for grp, ls in (('s', SL), ('g', GL_)):
        sh = (10, 5) if grp == 's' else (10,)
        for k, nm in MATS.items():
            if k == 'v' and grp == 'g': continue
            col = k in ('o', 'down'); parts = [load(f'blk.{l}.{nm}', col) for l in ls]
            spec = (None,) * len(sh) + ((None, 'm') if col else ('m', None))
            params[grp + k] = jax.jit(lambda *a, sh=sh: jnp.stack(a).reshape(sh + a[0].shape), out_shardings=NS(*spec))(*parts)
            del parts
        for k, nm in NAMES.items():
            params[grp + k] = jnp.asarray(np.stack([tensor_f32(g, f'blk.{l}.{nm}') for l in ls]).reshape(sh + (-1,)))
        report(f'loaded_{grp}', f'{time.time() - t00:.0f}s')
    params['onorm'] = jnp.asarray(tensor_f32(g, 'output_norm.weight'))
    jax.block_until_ready(params); report('load_s', f'{time.time() - t00:.0f}')

    S = 1024
    def shard_h(a, s): return jax.lax.with_sharding_constraint(a, NS(None, 'm', None))
    def new_cache():
        return (jnp.zeros((10, 5, S, NKVS, HDS), BF, device=NS(None, None, None, 'm', None)),
                jnp.zeros((10, 5, S, NKVS, HDS), BF, device=NS(None, None, None, 'm', None)),
                jnp.zeros((10, S, NKVG, HDG), BF, device=NS(None, None, 'm', None)),
                jnp.zeros((10, S, NKVG, HDG), BF, device=NS(None, None, 'm', None)))
    def fwd(p, cache, toks, pos0, all_logits):
        T = toks.shape[0]; pos = pos0 + jnp.arange(T, dtype=jnp.int32)
        x = p['emb'][toks].astype(F32) * jnp.float32(np.sqrt(D))
        ks, vs, kg, vg = cache
        sw = {k[1:]: p[k] for k in p if k[0] == 's'}; gw = {k[1:]: p[k] for k in p if k[0] == 'g'}
        def group(x, xs):
            w_s, w_g, ks, vs, kg, vg = xs
            def one(x, ys):
                w, kc, vc = ys; x, kc, vc = layer(x, w, kc, vc, pos, False, ff, BF, shard_h); return x, (kc, vc)
            x, (ks, vs) = jax.lax.scan(one, x, (w_s, ks, vs))
            x, kg, vg = layer(x, w_g, kg, vg, pos, True, ff, BF, shard_h)
            return x, (ks, vs, kg, vg)
        x, cache = jax.lax.scan(group, x, (sw, gw, ks, vs, kg, vg))
        xn = rms(x if all_logits else x[-1:], p['onorm'])
        lg = jnp.einsum('td,vd->tv', xn.astype(BF), p['emb'], preferred_element_type=F32)
        lg = CAP * jnp.tanh(lg / CAP)
        return lg if all_logits else jnp.argmax(lg[0]).astype(jnp.int32), cache
    f_all = jax.jit(lambda p, c, t, pos0: fwd(p, c, t, pos0, True), donate_argnums=(1,))
    f_next = jax.jit(lambda p, c, t, pos0: fwd(p, c, t, pos0, False), donate_argnums=(1,))

    # 1. correctness: score the reference sequence (C engine 0.2316 / 8 parts 0.2353)
    t0 = time.time(); lg, cache = f_all(params, new_cache(), jnp.asarray(REF, jnp.int32), jnp.int32(0)); lg = np.asarray(lg)
    sc = [nll(lg[i], REF[i + 1], cap=False) for i in range(SCORE_FROM, len(REF) - 1)]   # lg already capped
    report('score', f'mean {np.mean(sc):.4f} over {len(sc)} (C 0.2316) first {[round(s, 4) for s in sc[:4]]} compile+run {time.time() - t0:.1f}s')
    # 2. plain generation from the 70-token prompt, one token per step (the 8-machine CPU run: 10.39 t/s)
    cache = new_cache(); t0 = time.time()
    tok, cache = f_next(params, cache, jnp.asarray(REF[:NPROMPT], jnp.int32), jnp.int32(0)); tok.block_until_ready()
    report('prefill', f'{NPROMPT} tokens {time.time() - t0:.2f}s incl compile')
    out = [int(tok)]
    for i in range(1, 129):
        if i == 2: tg = time.time()
        tok, cache = f_next(params, cache, tok.reshape(1), jnp.int32(NPROMPT + i - 1)); out.append(int(tok))
    dt = time.time() - tg
    report('gen', f'127 tokens {dt:.2f}s = {127 / dt:.1f} t/s ({1000 * dt / 127:.1f} ms each)  first tokens {out[:8]} (CPU 8-part run: 2021 1527 506 1548 529)')
    # 3. what a guess-then-check step costs: one forward over T tokens at once (T=1 is plain decoding)
    res = {}
    for T in (1, 2, 4, 8, 16):
        c = new_cache(); _, c = f_next(params, c, jnp.asarray(REF[:NPROMPT], jnp.int32), jnp.int32(0))
        tt = jnp.asarray(REF[64:64 + T], jnp.int32)
        r, c = f_next(params, c, tt, jnp.int32(NPROMPT)); r.block_until_ready()          # compile for this T
        ts = []
        for j in range(5):
            t0 = time.time(); r, c = f_next(params, c, tt, jnp.int32(100 + 40 * j)); r.block_until_ready(); ts.append(time.time() - t0)
        res[T] = round(1000 * min(ts), 2)
    report('chunk_ms', json.dumps(res))
    report('total_s', f'{time.time() - t00:.0f}')


if __name__ == '__main__':
    {'cpucheck': cpucheck, 'tpu': tpu}[sys.argv[1]](sys.argv[2])
