"""The simplest equation for a layer: how much of each Gemma layer is one straight-line rule?

For every layer, the change it makes to the stream is fitted (exactly, by least squares; no training) as
    change = stream x one 640 x 640 table + one offset,
which is 14 times smaller than the layer and looks at one word at a time (no looking back). Measured on held-out text:
how much of the layer's change the rule misses, and Gemma's score with the layer replaced by the rule (next to Gemma
with the layer removed).   Usage: python3 linear.py <model folder> <validation parquet> <train parquet>
Environment: NTRAIN (150 windows of 512)  NVAL (24)  THREADS (4)
"""
import sys, os, math, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
NTRAIN, NVAL, T = int(os.environ.get("NTRAIN", "150")), int(os.environ.get("NVAL", "24")), 512; torch.set_num_threads(int(os.environ.get("THREADS", "4")))
mdir, valp, trainp = sys.argv[1:4]; tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval(); cfg = model.config
layers = model.model.layers; L = len(layers); D = cfg.hidden_size
def say(*a): print(*a, flush=True)
def windows(path, n):
    rows = pq.read_table(path, columns=["text"]).column(0).to_pylist(); ids = []; i = 0
    while len(ids) < n * (T - 1) and i < len(rows): ids += tok("".join(rows[i:i + 2000]), add_special_tokens=False).input_ids; i += 2000
    ids = torch.tensor(ids); return torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), ids[j * (T - 1):(j + 1) * (T - 1)]]) for j in range(n)])
tr, va = windows(trainp, NTRAIN), windows(valp, NVAL)
# fit: accumulate the sums least squares needs, layer by layer, without keeping every state
XtX = torch.zeros(L, D + 1, D + 1, dtype=torch.float64); XtY = torch.zeros(L, D + 1, D, dtype=torch.float64)
with torch.no_grad():
    for i in range(0, NTRAIN, 8):
        hs = model.model(tr[i:i + 8], output_hidden_states=True, use_cache=False).hidden_states
        for l in range(L):
            x = torch.cat([hs[l].reshape(-1, D), torch.ones(hs[l].shape[0] * T, 1)], 1).double(); y = (hs[l + 1] - hs[l]).reshape(-1, D).double(); XtX[l] += x.T @ x; XtY[l] += x.T @ y
Wl = []
for l in range(L):
    A = XtX[l]; A = A + 1e-6 * torch.diag(A.diagonal().mean().expand(D + 1)); Wl.append(torch.linalg.solve(A, XtY[l]).float())
say(f"fitted {L} straight-line rules on {NTRAIN * T:,} positions; each has {(D + 1) * D:,} numbers (a layer has 5,570,560)")
# how much of each layer's change the rule misses, on held-out text
miss = torch.zeros(L); tot = torch.zeros(L)
with torch.no_grad():
    for i in range(0, NVAL, 8):
        hs = model.model(va[i:i + 8], output_hidden_states=True, use_cache=False).hidden_states
        for l in range(L):
            x = hs[l].reshape(-1, D); y = (hs[l + 1] - hs[l]).reshape(-1, D); p = x @ Wl[l][:D] + Wl[l][D]; miss[l] += ((p - y) ** 2).sum(); tot[l] += (y ** 2).sum()
MODE = {}          # layer -> "lin" or "skip"
def make(i):
    def hook(mod, args, kwargs, out):
        m = MODE.get(i)
        if m is None: return out
        h = args[0] if args else kwargs["hidden_states"]; new = h if m == "skip" else h + h @ Wl[i][:D] + Wl[i][D]
        return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
    return hook
for i in range(L): layers[i].register_forward_hook(make(i), with_kwargs=True)
@torch.no_grad()
def score(m):
    global MODE; MODE = m; t = 0
    for i in range(0, NVAL, 8): lg = model(va[i:i + 8], use_cache=False).logits; t += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), va[i:i + 8][:, 1:].reshape(-1), reduction="sum").item()
    return math.exp(t / (NVAL * (T - 1)))
base = score({}); say(f"Gemma as it is: {base:.2f} choices per token")
for l in range(L):
    say(f"layer {l}: the rule misses {100 * miss[l] / tot[l]:.0f}% of the layer's change;  Gemma with the layer replaced by the rule: {score({l: 'lin'}):.2f};  with the layer removed: {score({l: 'skip'}):.2f}")
say("DONE")
