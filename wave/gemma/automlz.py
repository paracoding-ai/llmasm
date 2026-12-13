"""AutoML-Zero applied to one Gemma layer: evolve a small equation instead of training one.

AutoML-Zero (Google, 2020) searches for programs built from plain maths steps by evolution: keep a population, copy a good
one with a random change, drop the oldest.  Here the program reads the stream entering a layer and builds one or two new
feature rows from it with steps such as relu, multiply, "the word before", "average so far", a parameter-free look-back,
or a fixed scramble made from a seed.  The numbers are never trained: the straight-line rule (linear.py) is fitted first,
and whatever it misses is fitted by least squares on the program's feature rows.  Evolution only chooses the STEPS.
Fitness = how much of the layer's change is still missed on held-out text.  At the end the best equation replaces the
layer inside Gemma and the score is measured.   Usage: python3 automlz.py <model folder> <validation parquet> <train parquet>
Environment: LAYER (8)  MINUTES (15)  NTRAIN (60 windows)  NFIT (20)  NHOLD (8)  NVAL (24)  POP (60)  SEED (1)  THREADS (4)
"""
import sys, os, math, time, random, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
E_ = os.environ.get; LAYER, MINUTES, NTRAIN, NFIT, NHOLD, NVAL, POP, SEED, T = int(E_("LAYER", "8")), float(E_("MINUTES", "15")), int(E_("NTRAIN", "60")), int(E_("NFIT", "20")), int(E_("NHOLD", "8")), int(E_("NVAL", "24")), int(E_("POP", "60")), int(E_("SEED", "1")), 512
torch.set_num_threads(int(E_("THREADS", "4"))); random.seed(SEED)
mdir, valp, trainp = sys.argv[1:4]; tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval(); cfg = model.config
layers = model.model.layers; D = cfg.hidden_size
def say(*a): print(*a, flush=True)
def windows(path, n):
    rows = pq.read_table(path, columns=["text"]).column(0).to_pylist(); ids = []; i = 0
    while len(ids) < n * (T - 1) and i < len(rows): ids += tok("".join(rows[i:i + 2000]), add_special_tokens=False).input_ids; i += 2000
    ids = torch.tensor(ids); return torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), ids[j * (T - 1):(j + 1) * (T - 1)]]) for j in range(n)])
tr, va = windows(trainp, NTRAIN), windows(valp, NVAL)
@torch.no_grad()
def capture(ids):
    xs, ys = [], []
    for i in range(0, len(ids), 8): hs = model.model(ids[i:i + 8], output_hidden_states=True, use_cache=False).hidden_states; xs.append(hs[LAYER]); ys.append(hs[LAYER + 1] - hs[LAYER])
    return torch.cat(xs), torch.cat(ys)
X, Y = capture(tr)
def solve(A, B, ridge): A = A.double(); return torch.linalg.solve(A + ridge * torch.diag(A.diagonal().mean().expand(len(A))), B.double()).float()
x1 = torch.cat([X.reshape(-1, D), torch.ones(NTRAIN * T, 1)], 1); W0 = solve(x1.T @ x1, x1.T @ Y.reshape(-1, D), 1e-6); del x1
def lin(h): return h @ W0[:D] + W0[D]
Er = Y - lin(X)                                   # what the straight-line rule misses
Xf, Ef, Xh, Eh, Yh = X[:NFIT], Er[:NFIT].reshape(-1, D), X[NFIT:NFIT + NHOLD], Er[NFIT:NFIT + NHOLD].reshape(-1, D), Y[NFIT:NFIT + NHOLD]
tot = (Yh ** 2).sum().item(); base_miss = (Eh ** 2).sum().item() / tot
# ---- the steps a program may use
g = torch.Generator().manual_seed(7); R = [torch.linalg.qr(torch.randn(D, D, generator=g))[0] for _ in range(4)]
POS = torch.arange(1, T + 1).float()[None, :, None]; FUT = torch.ones(T, T).triu(0).bool()
def att(a, b):
    q = F.normalize(a, dim=-1); s = (q @ q.transpose(1, 2) * 8).masked_fill(FUT, float("-inf")); return torch.nan_to_num(torch.softmax(s, -1)) @ b
UN = {"relu": torch.relu, "abs": torch.abs, "tanh": torch.tanh, "norm": lambda a: a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-6),
      "prev": lambda a: torch.cat([torch.zeros_like(a[:, :1]), a[:, :-1]], 1), "avg_so_far": lambda a: a.cumsum(1) / POS, "max_so_far": lambda a: a.cummax(1).values,
      "scramble0": lambda a: a @ R[0], "scramble1": lambda a: a @ R[1], "scramble2": lambda a: a @ R[2], "scramble3": lambda a: a @ R[3]}
BI = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "gate": lambda a, b: a * torch.sigmoid(b), "look_back": att}
OPS = list(UN) + list(BI); NREG, MAXLEN = 5, 8
def run(prog, x):
    r = [x] * NREG
    for op, a, b, d in prog: r[d] = UN[op](r[a]) if op in UN else BI[op](r[a], r[b])
    return r
def text(ind):
    prog, out = ind; return "; ".join(f"r{d} = {op}(r{a})" if op in UN else f"r{d} = {op}(r{a}, r{b})" for op, a, b, d in prog) + f"  ->  uses {' and '.join('r%d' % o for o in out)}"
def feats(ind, x, scale=None):
    r = run(ind[0], x); fs = [r[o].reshape(-1, D) for o in ind[1]]
    if scale is None: scale = [f.pow(2).mean().sqrt().item() + 1e-9 for f in fs]
    return torch.cat([f / s for f, s in zip(fs, scale)], 1), scale
def rinstr(): return (random.choice(OPS), random.randrange(NREG), random.randrange(NREG), random.randrange(1, NREG))
def rout(): return tuple(sorted(random.sample(range(1, NREG), random.choice([1, 2]))))
def mutate(ind):
    prog, out = list(ind[0]), ind[1]; k = random.random()
    if k < 0.4 and len(prog) < MAXLEN: prog.insert(random.randrange(len(prog) + 1), rinstr())
    elif k < 0.55 and len(prog) > 1: prog.pop(random.randrange(len(prog)))
    elif k < 0.85 and prog:
        i = random.randrange(len(prog)); op, a, b, d = prog[i]; j = random.randrange(4)
        prog[i] = (random.choice(OPS), a, b, d) if j == 0 else (op, random.randrange(NREG), b, d) if j == 1 else (op, a, random.randrange(NREG), d) if j == 2 else (op, a, b, random.randrange(1, NREG))
    else: out = rout()
    return (tuple(prog), out)
CACHE = {}
@torch.no_grad()
def fitness(ind):
    if ind in CACHE: return CACHE[ind]
    try:
        f, sc = feats(ind, Xf); W1 = solve(f.T @ f, f.T @ Ef, 1e-3); fh, _ = feats(ind, Xh, sc); v = ((Eh - fh @ W1) ** 2).sum().item() / tot
        if not math.isfinite(v): v = 9e9
    except Exception: v = 9e9
    CACHE[ind] = v; return v
say(f"layer {LAYER}: the straight-line rule alone misses {100 * base_miss:.1f}% of the layer's change on held-out text (the number evolution has to beat)")
t0 = time.time(); pop = []
while len(pop) < POP: ind = ((rinstr(),), rout()); pop.append((fitness(ind), ind))
best = min(pop); say(f"  after {len(CACHE)} programs: best misses {100 * best[0]:.1f}%   {text(best[1])}")
while time.time() - t0 < MINUTES * 60:
    child = mutate(min(random.sample(pop, 8))[1]); fc = fitness(child); pop.append((fc, child)); pop.pop(0)
    if fc < best[0] - 1e-5: best = (fc, child); say(f"  after {len(CACHE)} programs ({(time.time() - t0) / 60:.1f} min): best misses {100 * best[0]:.1f}%   {text(best[1])}")
say(f"evolution stopped after {len(CACHE)} different programs.  Best equation: {text(best[1])}")
# ---- put the winner inside Gemma
ind = best[1]
with torch.no_grad():
    A = torch.zeros(D * len(ind[1]), D * len(ind[1])); B = torch.zeros(D * len(ind[1]), D); _, SC = feats(ind, X[:NFIT])
    for i in range(0, NTRAIN, 10): f, _ = feats(ind, X[i:i + 10], SC); A += f.T @ f; B += f.T @ Er[i:i + 10].reshape(-1, D)
    W1 = solve(A, B, 1e-3)
MODE = None
def hook(mod, args, kwargs, out):
    if MODE is None: return out
    h = args[0] if args else kwargs["hidden_states"]
    new = h if MODE == "skip" else h + lin(h) if MODE == "lin" else h + lin(h) + (feats(ind, h, SC)[0] @ W1).reshape(h.shape)
    return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
layers[LAYER].register_forward_hook(hook, with_kwargs=True)
@torch.no_grad()
def score(m):
    global MODE; MODE = m; t = 0
    for i in range(0, NVAL, 8): lg = model(va[i:i + 8], use_cache=False).logits; t += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), va[i:i + 8][:, 1:].reshape(-1), reduction="sum").item()
    MODE = None; return math.exp(t / (NVAL * (T - 1)))
n0, n1 = (D + 1) * D, D * D * len(ind[1])
say(f"RESULT layer {LAYER}: Gemma as it is {score(None):.2f};  straight-line rule ({n0:,} numbers) {score('lin'):.2f};  rule + evolved equation ({n0 + n1:,} numbers) {score('evo'):.2f};  layer removed {score('skip'):.2f}   (a layer has 5,570,560 numbers)")
say("DONE")
