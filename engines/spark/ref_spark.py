# ref_spark.py - plain numpy reference for the Muse Spark Open text model (Red Hat MXFP4 experts + FP8 rest), written from
# transformers' modeling_muse_spark.py, to check engine_spark.c layer by layer.
# usage: python3 ref_spark.py DIR NLAYERS tok1 tok2 ...   (prints "S x l ..." for the last token, like SPARK_DUMP=1)
import glob, json, struct, sys
import numpy as np
D, NH, NKV, HD, NE, TOPK, ME, SWA = 8192, 128, 16, 64, 256, 8, 4096, 2048
EPS, PEPS, QKS, THETA, MUL, RGT = 1e-5, 1e-8, 5.4730064863875, 500000.0, 0.17677669529663687, 0.3
T = {}
for f in sorted(glob.glob(sys.argv[1] + "/*.safetensors")):
    raw = np.memmap(f, dtype=np.uint8, mode="r"); n = struct.unpack("<Q", raw[:8].tobytes())[0]
    h = json.loads(raw[8:8 + n].tobytes()); h.pop("__metadata__", None)
    for k, v in h.items(): T[k] = (raw, 8 + n, v)
def R(name):
    raw, base, v = T[name]; a, b = v["data_offsets"]; return np.asarray(raw[base + a:base + b]), v
def bf(u16): return (u16.astype(np.uint32) << 16).view(np.float32)
def F(name):
    b, v = R(name)
    if v["dtype"] == "BF16": return bf(b.view(np.uint16)).reshape(v["shape"])
    if v["dtype"] == "F32": return b.view(np.float32).reshape(v["shape"]).copy()
    raise ValueError(v["dtype"])
def e4m3(x):
    s = np.where(x & 0x80, -1.0, 1.0); e = (x >> 3) & 15; m = x & 7
    return (s * np.where(e == 0, m / 8.0 * 2.0 ** -6, (1 + m / 8.0) * 2.0 ** (e.astype(np.float64) - 7))).astype(np.float32)
F8LUT = e4m3(np.arange(256, dtype=np.int64))
def W8(name):   # FP8 weight with 128x128 BF16 block scales -> float32
    b, v = R(name + ".weight"); r, c = v["shape"]; w = F8LUT[b].reshape(r, c)
    s = F(name + ".weight_scale"); return w * np.repeat(np.repeat(s, 128, 0), 128, 1)[:r, :c]
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
def W4(name):   # MXFP4: packed codes (low nibble = even element), one E8M0 scale per 32
    b, v = R(name + ".weight_packed"); r, c2 = v["shape"]; b = b.reshape(r, c2)
    w = np.empty((r, 2 * c2), np.float32); w[:, 0::2] = E2M1[b & 15]; w[:, 1::2] = E2M1[b >> 4]
    s, _ = R(name + ".weight_scale"); s = 2.0 ** (s.reshape(r, -1).astype(np.float32) - 127)
    return w * np.repeat(s, 32, 1)
def rms(x, eps, w=None):
    y = (x.astype(np.float64) * (np.mean(x.astype(np.float64) ** 2, -1, keepdims=True) + eps) ** -0.5).astype(np.float32)
    return y if w is None else y * w
def rope(x, pos):
    inv = THETA ** (-np.arange(0, HD, 2, dtype=np.float64) / HD); ang = pos * inv
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32); a, b = x[..., :HD // 2], x[..., HD // 2:]
    return np.concatenate([a * c - b * s, b * c + a * s], -1)
def gate(g):
    w = g / RGT; be = 1 / (1 + np.exp(-w)); al = np.sqrt(np.maximum((1 / (1 + np.exp(w))) * (1 + be), 1e-3)); return al, be
NL = int(sys.argv[2]); toks = [int(t) for t in sys.argv[3:]]; P = len(toks); pos = np.arange(P)
raw, base, v = T["model.language_model.embed_tokens.weight"]; a = v["data_offsets"][0]
x = rms(np.stack([bf(np.frombuffer(raw[base + a + 2 * D * t:base + a + 2 * D * (t + 1)].tobytes(), np.uint16)) for t in toks]), EPS)
for l in range(NL):
    p = "model.language_model.layers.%d." % l; full = (l % 4) == 1
    h = rms(x, EPS, 1 + F(p + "input_layernorm.weight"))
    q = (h @ W8(p + "self_attn.q_proj").T).reshape(P, NH, HD); k = (h @ W8(p + "self_attn.k_proj").T).reshape(P, NKV, HD)
    vv = (h @ W8(p + "self_attn.v_proj").T).reshape(P, NKV, HD); g = h @ W8(p + "self_attn.gate_proj").T
    q = rms(q, EPS) * QKS; k = rms(k, EPS)
    if not full: q = rope(q, pos[:, None, None]); k = rope(k, pos[:, None, None])
    out = np.zeros((P, NH, HD), np.float32)
    for hh in range(NH):
        kv = hh // (NH // NKV); s = (q[:, hh] @ k[:, kv].T) / np.sqrt(HD); mask = pos[None, :] > pos[:, None]
        if not full: mask |= pos[None, :] <= pos[:, None] - SWA
        s = np.where(mask, -np.inf, s); s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True); out[:, hh] = s @ vv[:, kv]
    o = rms(out, EPS).reshape(P, -1) * (1 / (1 + np.exp(-g)))
    att = rms(o @ W8(p + "self_attn.o_proj").T, PEPS)
    al, be = gate(F(p + "post_attention_residual_gate.gate")); x = al * x + be * att
    h = rms(x, EPS, 1 + F(p + "pre_feedforward_layernorm.weight"))
    lg = (h.astype(np.float32) @ F(p + "mlp.gate.weight").T) * MUL; sc = 1 / (1 + np.exp(-lg)); ch = sc + F(p + "mlp.gate.e_score_correction_bias")
    z = rms(h @ W8(p + "mlp.pre_expert_proj").T, EPS, 1 + F(p + "mlp.pre_expert_norm.weight")); pexn = 1 + F(p + "mlp.experts.post_expert_norm.weight")
    acc = np.zeros((P, ME), np.float32); use = {}
    for t in range(P):
        sel = np.argsort(-ch[t])[:TOPK]; w = sc[t, sel]; w = w / (w.sum() + 1e-15)
        if t == P - 1: print("E %d %s %s" % (l, " ".join(map(str, sel)), " ".join("%.4f" % x for x in w)))
        for e, we in zip(sel, w): use.setdefault(int(e), []).append((t, we))
    for e, lst in use.items():   # one expert at a time (each is 200 MB as float32)
        G, U, Dn = [W4(p + "mlp.experts.%d.%s_proj" % (e, j)) for j in ("gate", "up", "down")]
        for t, we in lst:
            gg = G @ z[t]; uu = U @ z[t]; d = Dn @ ((gg / (1 + np.exp(-gg))) * uu); acc[t] += we * rms(d * pexn, PEPS)
        del G, U, Dn
    m = acc @ W8(p + "mlp.post_expert_proj").T; m = rms(m * (1 + F(p + "post_feedforward_layernorm.weight")), PEPS)
    al, be = gate(F(p + "post_feedforward_residual_gate.gate")); x = al * x + be * m
    zz = x[-1].astype(np.float64)
    print("S x %d sum %.6e rms %.6e v0 %.6e v1 %.6e v2 %.6e v3 %.6e" % (l, zz.sum(), np.sqrt((zz * zz).mean()), *zz[:4]), flush=True)
