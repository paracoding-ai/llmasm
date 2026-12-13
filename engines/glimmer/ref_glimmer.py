# ref_glimmer.py - plain numpy reference for the Muse Glimmer 30B text model (float32 math, BF16 weights), written
# straight from transformers' modeling_muse_glimmer.py, to check engine_glimmer.c layer by layer.
# usage: python3 ref_glimmer.py DIR NLAYERS tok1 tok2 ...   (prints "S x l ..." for the last token, like GLIM_DUMP=1;
#        with NLAYERS=52 and the head present, also the top-10 final logits)
import glob, json, struct, sys
import numpy as np
D, NH, NKV, HD, FFD, SWA = 6656, 32, 2, 128, 19968, 2048
EPS, PEPS, QKS, THETA, CAP, MUL = 1e-5, 1e-8, 3.87, 500000.0, 20.0, 0.19611613513818404
T = {}
for f in sorted(glob.glob(sys.argv[1] + "/*.safetensors")):
    raw = np.memmap(f, dtype=np.uint8, mode="r"); n = struct.unpack("<Q", raw[:8].tobytes())[0]
    h = json.loads(raw[8:8 + n].tobytes()); h.pop("__metadata__", None)
    for k, v in h.items(): T[k] = (raw, 8 + n, v)
def W(name):
    raw, base, v = T[name]; a, b = v["data_offsets"]; assert v["dtype"] == "BF16", v["dtype"]
    u = np.frombuffer(raw[base + a:base + b].tobytes(), dtype=np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).reshape(v["shape"])
def rms(x, eps, w=None):
    y = (x.astype(np.float64) * (np.mean(x.astype(np.float64) ** 2, -1, keepdims=True) + eps) ** -0.5).astype(np.float32)
    return y if w is None else y * w
def rope(x, pos):
    inv = THETA ** (-np.arange(0, HD, 2, dtype=np.float64) / HD); ang = pos * inv
    c, s = np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)
    a, b = x[..., :HD // 2], x[..., HD // 2:]
    return np.concatenate([a * c - b * s, b * c + a * s], -1)
NL = int(sys.argv[2]); toks = [int(t) for t in sys.argv[3:]]; P = len(toks)
def rows(name, idx):
    raw, base, v = T[name]; a = v["data_offsets"][0]; n = v["shape"][1]
    u = np.stack([np.frombuffer(raw[base + a + 2 * n * i:base + a + 2 * n * (i + 1)].tobytes(), dtype=np.uint16) for i in idx]).astype(np.uint32) << 16
    return u.view(np.float32)
x = rms(rows("model.language_model.embed_tokens.weight", toks), EPS)   # [P, D]
pos = np.arange(P)
for l in range(NL):
    p = f"model.language_model.layers.{l}."; full = (l % 4) == 3
    cn = lambda v, nm, eps: rms(v, eps, 1.0 + W(p + nm + ".weight"))
    h = cn(x, "input_layernorm", EPS)
    q = (h @ W(p + "self_attn.q_proj.weight").T).reshape(P, NH, HD)
    k = (h @ W(p + "self_attn.k_proj.weight").T).reshape(P, NKV, HD)
    v = (h @ W(p + "self_attn.v_proj.weight").T).reshape(P, NKV, HD)
    g = h @ W(p + "self_attn.gate_proj.weight").T
    q = rms(q, EPS) * QKS; k = rms(k, EPS)
    if not full: q = rope(q, pos[:, None, None]); k = rope(k, pos[:, None, None])
    out = np.zeros((P, NH, HD), np.float32)
    for hh in range(NH):
        kv = hh // (NH // NKV)
        s = (q[:, hh] @ k[:, kv].T) / np.sqrt(HD)
        mask = pos[None, :] > pos[:, None]
        if not full: mask |= pos[None, :] <= pos[:, None] - SWA
        s = np.where(mask, -np.inf, s); s = np.exp(s - s.max(-1, keepdims=True)); s /= s.sum(-1, keepdims=True)
        out[:, hh] = s @ v[:, kv]
    a = (out.reshape(P, -1) * (1 / (1 + np.exp(-g)))) @ W(p + "self_attn.o_proj.weight").T
    x = x + cn(a, "post_attention_layernorm", PEPS)
    h = cn(x, "pre_feedforward_layernorm", EPS)
    gg = h @ W(p + "mlp.gate_proj.weight").T; uu = h @ W(p + "mlp.up_proj.weight").T
    m = ((gg / (1 + np.exp(-gg))) * uu) @ W(p + "mlp.down_proj.weight").T
    x = x + cn(m, "post_feedforward_layernorm", PEPS)
    z = x[-1].astype(np.float64)
    print("S x %d sum %.6e rms %.6e v0 %.6e v1 %.6e v2 %.6e v3 %.6e" % (l, z.sum(), np.sqrt((z * z).mean()), *z[:4]), flush=True)
if NL == 52 and "lm_head.weight" in T:
    hfin = rms(x[-1:], EPS, W("model.language_model.norm.weight"))
    lg = (hfin @ W("lm_head.weight").T)[0]; lg = CAP * np.tanh(lg * MUL / CAP)
    top = np.argsort(-lg)[:10]; print("TOP", " ".join("%d:%.4f" % (i, lg[i]) for i in top))
