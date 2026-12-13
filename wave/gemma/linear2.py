"""Several layers at once as straight-line rules (follow-up to linear.py). No training.

For each set of layers, the rules are fitted in order: a layer's rule is fitted on the stream as it arrives WITH the earlier
layers of the set already replaced, and it is fitted to make the stream that leaves it equal the stream the real Gemma had
at that point (so each rule also corrects what the earlier rules got wrong, as far as a straight line can).
Scored: Gemma with the whole set replaced, and with the whole set removed.
Usage: python3 linear2.py <model folder> <validation parquet> <train parquet>
Environment: SETS (e.g. "6-9;1,5,7,8"; default below)  NTRAIN (150)  NVAL (24)  THREADS (4)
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
Wl = {}
MODE = {}
def make(i):
    def hook(mod, args, kwargs, out):
        m = MODE.get(i)
        if m is None: return out
        h = args[0] if args else kwargs["hidden_states"]; new = h if m == "skip" else h @ Wl[i][:D] + Wl[i][D]
        return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
    return hook
for i in range(L): layers[i].register_forward_hook(make(i), with_kwargs=True)
@torch.no_grad()
def states(ids, mode):
    global MODE; MODE = mode; return model.model(ids, output_hidden_states=True, use_cache=False).hidden_states
@torch.no_grad()
def fit(S):
    """rules for the layers in S, in order; each maps the stream entering it (earlier rules in place) to the true stream leaving it"""
    done = {}
    for l in sorted(S):
        A = torch.zeros(D + 1, D + 1, dtype=torch.float64); Bm = torch.zeros(D + 1, D, dtype=torch.float64)
        for i in range(0, NTRAIN, 8):
            true = states(tr[i:i + 8], {})[l + 1].reshape(-1, D).double(); x = states(tr[i:i + 8], dict(done))[l].reshape(-1, D)
            x = torch.cat([x, torch.ones(len(x), 1)], 1).double(); A += x.T @ x; Bm += x.T @ true
        A = A + 1e-6 * torch.diag(A.diagonal().mean().expand(D + 1)); Wl[l] = torch.linalg.solve(A, Bm).float(); done[l] = "lin"
@torch.no_grad()
def score(m):
    global MODE; MODE = m; t = 0
    for i in range(0, NVAL, 8): lg = model(va[i:i + 8], use_cache=False).logits; t += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), va[i:i + 8][:, 1:].reshape(-1), reduction="sum").item()
    return math.exp(t / (NVAL * (T - 1)))
def parse(t):
    out = []
    for part in t.split(","):
        if "-" in part: a_, b_ = part.split("-"); out += list(range(int(a_), int(b_) + 1))
        else: out.append(int(part))
    return out
SETS = os.environ.get("SETS", "6-9;7,8;1,5,7,8;0,1,3,5,7,8,10,6;0,2,4,6,8,10,12,14,16;0-10;0-17")
base = score({}); say(f"Gemma as it is: {base:.2f} choices per token")
for t in SETS.split(";"):
    S = parse(t); fit(S)
    say(f"layers {t} ({len(S)} of 18) as straight-line rules: {score({l: 'lin' for l in S}):.2f} choices per token;  the same layers removed: {score({l: 'skip' for l in S}):.2f}")
say("DONE")
