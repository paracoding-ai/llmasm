"""Straight-line rule + a small leftover piece of the real layer, all fitted by least squares (no training).

For each layer in SET, the stream leaving the layer is fitted as one least-squares combination of
    the stream entering it (the straight-line rule)
  + optionally Gemma's own attention block output (VARIANT att...: the real attention runs, 1,638,400 numbers)
  + optionally the K busiest neurons of Gemma's own feed-forward block (gate and up rows kept exactly as Gemma has them,
    their output weights refitted together with the rule; without attention the neurons read the stream directly).
Layers are fitted in order: each fit sees the stream as the earlier replacements left it and aims at the true stream.
VARIANT: base | rule | mlp<K> (e.g. mlp256) | att<K> (e.g. att0, att256)     SET: e.g. "8" or "6-9" or "0,2,4"
Usage: python3 hybrid.py <model folder> <validation parquet> <train parquet>     Environment: NTRAIN (80) NVAL (24) THREADS (2)
"""
import sys, os, re, math, time, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
E_ = os.environ.get; NTRAIN, NVAL, T = int(E_("NTRAIN", "80")), int(E_("NVAL", "24")), 512; torch.set_num_threads(int(E_("THREADS", "2")))
VAR, SETS = E_("VARIANT", "rule"), E_("SET", "8")
def parse(t):
    out = []
    for part in t.split(","):
        if "-" in part: a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        else: out.append(int(part))
    return sorted(set(out))
S = parse(SETS); ATT = VAR.startswith("att"); K = int(re.sub(r"\D", "", VAR) or 0) if VAR not in ("base", "rule") else 0
mdir, valp, trainp = sys.argv[1:4]; tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32).eval(); cfg = model.config
layers = model.model.layers; D = cfg.hidden_size
def say(*a): print(*a, flush=True)
def windows(path, n):
    rows = pq.read_table(path, columns=["text"]).column(0).to_pylist(); ids = []; i = 0
    while len(ids) < n * (T - 1) and i < len(rows): ids += tok("".join(rows[i:i + 2000]), add_special_tokens=False).input_ids; i += 2000
    ids = torch.tensor(ids); return torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), ids[j * (T - 1):(j + 1) * (T - 1)]]) for j in range(n)])
tr, va = windows(trainp, NTRAIN), windows(valp, NVAL)
class Stop(Exception): pass
LEAF, MODE, W, SC, TOP = {}, {}, {}, {}, {}
def cap_attn(l):
    def h(mod, a, out): LEAF[(l, "A")] = out
    return h
def cap_act(l):
    def h(mod, a): LEAF[(l, "act")] = a[0]
    return h
for l in range(len(layers)): layers[l].post_attention_layernorm.register_forward_hook(cap_attn(l)); layers[l].mlp.down_proj.register_forward_pre_hook(cap_act(l))
def feats(l, h, scale=None):
    A = LEAF[(l, "A")]; parts = [h]
    if ATT: parts.append(A)
    if K:
        L_ = layers[l]; n = L_.pre_feedforward_layernorm(h + A if ATT else h); Wg, Wu = L_.mlp.gate_proj.weight[TOP[l]], L_.mlp.up_proj.weight[TOP[l]]
        parts.append(L_.mlp.act_fn(n @ Wg.T) * (n @ Wu.T))
    if scale is None: scale = [p.pow(2).mean().sqrt().item() + 1e-9 for p in parts]
    return torch.cat([p / s for p, s in zip(parts, scale)] + [torch.ones(*h.shape[:-1], 1)], -1), scale
def make(l):
    def hook(mod, args, kwargs, out):
        m = MODE.get(l); h = args[0] if args else kwargs["hidden_states"]
        if m == "stop": LEAF[(l, "in")] = h; raise Stop
        if m != "fit": return out
        new = (feats(l, h, SC[l])[0] @ W[l]).reshape(h.shape)
        return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
    return hook
for l in range(len(layers)): layers[l].register_forward_hook(make(l), with_kwargs=True)
@torch.no_grad()
def score():
    t = 0
    for i in range(0, NVAL, 4): lg = model(va[i:i + 4], use_cache=False).logits; t += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), va[i:i + 4][:, 1:].reshape(-1), reduction="sum").item()
    return math.exp(t / (NVAL * (T - 1)))
t0 = time.time()
if VAR == "base": say(f"RESULT base: Gemma as it is {score():.2f} choices per token"); sys.exit(0)
with torch.no_grad():
    TRUE = {l: [] for l in S}; imp = {l: 0 for l in S}
    for i in range(0, NTRAIN, 8):
        MODE.clear(); hs = model.model(tr[i:i + 8], output_hidden_states=True, use_cache=False).hidden_states
        for l in S:
            TRUE[l].append(hs[l + 1])
            if K: imp[l] = imp[l] + LEAF[(l, "act")].abs().mean((0, 1)) if i < 32 else imp[l]
    for l in S:
        if K: TOP[l] = (imp[l] * layers[l].mlp.down_proj.weight.norm(dim=0)).topk(K).indices
    for l in S:                         # fit in order; earlier layers of the set already replaced
        XtX = XtY = None
        for j, i in enumerate(range(0, NTRAIN, 8)):
            MODE[l] = "stop"                # the real layer runs once on the stream as it now arrives (fills its attention), then stop
            try: model.model(tr[i:i + 8], use_cache=False)
            except Stop: pass
            h = LEAF[(l, "in")]
            if j == 0: _, SC[l] = feats(l, h)
            f = feats(l, h, SC[l])[0]; f = f.reshape(-1, f.shape[-1]).double(); y = TRUE[l][j].reshape(-1, D).double()
            XtX = f.T @ f if XtX is None else XtX + f.T @ f; XtY = f.T @ y if XtY is None else XtY + f.T @ y
        XtX = XtX + 1e-5 * torch.diag(XtX.diagonal().mean().expand(len(XtX))); W[l] = torch.linalg.solve(XtX, XtY).float(); MODE[l] = "fit"
    MODE.update({l: "fit" for l in S})
n = (D + 1) * D + (1638400 + D * D if ATT else 0) + (3 * D * K if K else 0)
say(f"RESULT {VAR} layers {SETS} ({len(S)} of 18): {score():.2f} choices per token;  numbers per layer {n:,} (real layer 5,570,560, {5570560 / n:.1f}x fewer);  {time.time() - t0:.0f} s")
