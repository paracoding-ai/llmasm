"""(automlz4: as automlz3, but the search runs its big multiplies in 16-bit on AMX and solves by Cholesky; FAST=0 gives the old
32-bit path; BENCH=1 times both on the same programs and compares their scores, then exits.)

AutoML-Zero equation search with hints from Gemma's own equations, run as many islands on one big Spot machine.

As automlz2.py (evolution picks the steps, least squares fits the numbers, nothing is trained; one program shared by several
layers), plus:
  * hints from the real layer: the program may start from Gemma's own attention block (r1, costs 1,638,400 numbers),
    from Gemma's feed-forward block cut to its K busiest neurons (r2, K=256: 491,520 numbers), and may use Gemma's GELU curve.
  * every program is priced: selection uses  (what it misses / what the rule misses) x (1 + COSTW x its numbers / a layer's numbers),
    so "just keep the real layer" is not free.
  * islands: ISLAND_DIR shared by NISL processes with different SEEDs; every MIGRATE seconds each island posts its best and
    takes the best of the others.  Island SEED=1 waits for the rest at the end and scores the overall winner inside Gemma.
Usage: python3 automlz3.py <model folder> <validation parquet> <train parquet>
Environment: LAYERS ("2,8,12,15")  MINUTES (150)  NTRAIN (40)  NFIT (12)  NHOLD (6)  NVAL (24)  POP (100)  NREG (8)  MAXLEN (16)
  MAXOUT (3)  PASS (0.2)  K (256)  COSTW (1.0)  SEED (1)  THREADS (2)  ISLAND_DIR  NISL  MIGRATE (300)
"""
import sys, os, math, time, random, ast, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
E_ = os.environ.get; LS = [int(v) for v in E_("LAYERS", "2,8,12,15").split(",")]
MINUTES, NTRAIN, NFIT, NHOLD, NVAL, POP, PASS, SEED, T = float(E_("MINUTES", "150")), int(E_("NTRAIN", "40")), int(E_("NFIT", "12")), int(E_("NHOLD", "6")), int(E_("NVAL", "24")), int(E_("POP", "100")), float(E_("PASS", "0.2")), int(E_("SEED", "1")), 512
torch.set_num_threads(int(E_("THREADS", "2"))); K, COSTW, ISL, NISL, MIGRATE, FAST, BENCH = int(E_("K", "256")), float(E_("COSTW", "1.0")), E_("ISLAND_DIR", ""), int(E_("NISL", "1")), float(E_("MIGRATE", "300")), int(E_("FAST", "1")), int(E_("BENCH", "0")); random.seed(SEED)
mdir, valp, trainp = sys.argv[1:4]; tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval(); cfg = model.config
layers = model.model.layers; D = cfg.hidden_size
def say(*a): print(*a, flush=True)
def windows(path, n):
    rows = pq.read_table(path, columns=["text"]).column(0).to_pylist(); ids = []; i = 0
    while len(ids) < n * (T - 1) and i < len(rows): ids += tok("".join(rows[i:i + 2000]), add_special_tokens=False).input_ids; i += 2000
    ids = torch.tensor(ids); return torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), ids[j * (T - 1):(j + 1) * (T - 1)]]) for j in range(n)])
tr, va = windows(trainp, NTRAIN), windows(valp, NVAL)
def solve(A, B, ridge): A = A.double(); return torch.linalg.solve(A + ridge * torch.diag(A.diagonal().mean().expand(len(A))), B.double()).float()
LEAF = {}
def cap_attn(l):
    def h(mod, a, out): LEAF[(l, "A")] = out
    return h
def cap_act(l):
    def h(mod, a): LEAF[(l, "act")] = a[0]
    return h
for l in LS: layers[l].post_attention_layernorm.register_forward_hook(cap_attn(l)); layers[l].mlp.down_proj.register_forward_pre_hook(cap_act(l))
X, Er, W0, AT, MP, TOP, WD = {}, {}, {}, {}, {}, {}, {}
with torch.no_grad():
    xs = {l: [] for l in LS}; ys = {l: [] for l in LS}; at = {l: [] for l in LS}; ac = {l: [] for l in LS}
    for i in range(0, NTRAIN, 4):
        hs = model.model(tr[i:i + 4], output_hidden_states=True, use_cache=False).hidden_states
        for l in LS: xs[l].append(hs[l]); ys[l].append(hs[l + 1] - hs[l]); at[l].append(LEAF[(l, "A")]); ac[l].append(LEAF[(l, "act")])
    for l in LS:
        X[l] = torch.cat(xs[l]); y = torch.cat(ys[l]); AT[l] = torch.cat(at[l]); act = torch.cat(ac[l]); Wd = layers[l].mlp.down_proj.weight
        TOP[l] = (act.abs().mean((0, 1)) * Wd.norm(dim=0)).topk(K).indices; WD[l] = Wd[:, TOP[l]].clone(); MP[l] = act[..., TOP[l]] @ WD[l].T; del act
        x1 = torch.cat([X[l].reshape(-1, D), torch.ones(NTRAIN * T, 1)], 1)
        W0[l] = solve(x1.T @ x1, x1.T @ y.reshape(-1, D), 1e-6); Er[l] = y - (X[l] @ W0[l][:D] + W0[l][D]); del x1, y
    del xs, ys, at, ac
def lin(l, h): return h @ W0[l][:D] + W0[l][D]
PF, PH, SK = 6, 2, 160
g = torch.Generator().manual_seed(7); R = [torch.linalg.qr(torch.randn(D, D, generator=g))[0] for _ in range(4)]; S = torch.randn(D, SK, generator=g) / SK ** 0.5
RB, SB = [r.bfloat16() for r in R], S.bfloat16()
def mm(a, w, wb): return (a.bfloat16() @ wb).float() if FAST else a @ w
def lv(l, a, b): return (X[l][a:b], AT[l][a:b], MP[l][a:b])
DATA = {l: dict(Xf=lv(l, 0, NFIT), Ef=Er[l][:NFIT].reshape(-1, D), Xh=lv(l, NFIT, NFIT + NHOLD), Eh=Er[l][NFIT:NFIT + NHOLD].reshape(-1, D),
                Xp=lv(l, 0, PF), Ep=Er[l][:PF].reshape(-1, D), Xq=lv(l, NFIT, NFIT + PH), Eq=Er[l][NFIT:NFIT + PH].reshape(-1, D)) for l in LS}
for d in DATA.values(): d["Efb"] = d["Ef"].bfloat16(); d["Epb"] = d["Ep"].bfloat16()
for d in DATA.values(): d["bh"] = (d["Eh"] ** 2).sum().item(); d["bq"] = (d["Eq"] ** 2).sum().item()
# ---- the steps a program may use
FUT = torch.ones(T, T).triu(0).bool()
def att(a, b):
    q = F.normalize(a, dim=-1)
    if FAST: q = q.bfloat16(); s = (q @ q.transpose(1, 2)).float() * 8
    else: s = q @ q.transpose(1, 2) * 8
    p = torch.nan_to_num(torch.softmax(s.masked_fill(FUT, float("-inf")), -1)); return (p.bfloat16() @ b.bfloat16()).float() if FAST else p @ b
UN = {"relu": torch.relu, "gelu": lambda a: F.gelu(a, approximate="tanh"), "abs": torch.abs, "tanh": torch.tanh, "norm": lambda a: a * torch.rsqrt(a.pow(2).mean(-1, keepdim=True) + 1e-6),
      "prev": lambda a: torch.cat([torch.zeros_like(a[:, :1]), a[:, :-1]], 1), "avg_so_far": lambda a: a.cumsum(1) / torch.arange(1, a.shape[1] + 1).float()[None, :, None], "max_so_far": lambda a: a.cummax(1).values,
      "scramble0": lambda a: mm(a, R[0], RB[0]), "scramble1": lambda a: mm(a, R[1], RB[1]), "scramble2": lambda a: mm(a, R[2], RB[2]), "scramble3": lambda a: mm(a, R[3], RB[3])}
BI = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "gate": lambda a, b: a * torch.sigmoid(b), "look_back": att}
OPS = list(UN) + list(BI); NREG, MAXLEN, MAXOUT = int(E_("NREG", "8")), int(E_("MAXLEN", "16")), int(E_("MAXOUT", "3"))
def run(prog, xs):
    r = list(xs) + [xs[0]] * (NREG - 3)
    for op, a, b, d in prog: r[d] = UN[op](r[a]) if op in UN else BI[op](r[a], r[b])
    return r
def live(ind):
    """strip steps that cannot reach the answer"""
    prog, out = ind; need = set(out); keep = []
    for op, a, b, d in reversed(prog):
        if d in need: need.discard(d); need.add(a); keep.append((op, a, b if op in BI else 0, d)); need.add(b) if op in BI else None
    return (tuple(reversed(keep)), out)
def reads(ind):
    prog, out = live(ind); need = set(out)
    for op, a, b, d in reversed(prog):
        if d in need: need.discard(d); need.add(a); need.add(b) if op in BI else None
    return need
LAYERN = 5570560
def cost(ind):
    n = reads(ind); return (D + 1) * D + D * D * len(ind[1]) + (1638400 if 1 in n else 0) + (D * K * 3 if 2 in n else 0)
def text(ind):
    ind = live(ind); prog, out = ind; return "; ".join(f"r{d} = {op}(r{a})" if op in UN else f"r{d} = {op}(r{a}, r{b})" for op, a, b, d in prog) + f"  ->  uses {' and '.join('r%d' % o for o in out)}   [{cost(ind):,} numbers; misses {MISS(ind):.3f} of what the rule missed]"
def feats(ind, x, scale=None, sk=False):
    r = run(ind[0], x); fs = [(mm(r[o], S, SB) if sk else r[o]).reshape(-1, SK if sk else D) for o in ind[1]]
    if scale is None: scale = [f.pow(2).mean().sqrt().item() + 1e-9 for f in fs]
    return torch.cat([f / s for f, s in zip(fs, scale)], 1), scale
def rinstr(): return (random.choice(OPS), random.randrange(NREG), random.randrange(NREG), random.randrange(1, NREG))
def rout(): return tuple(sorted(random.sample(range(1, NREG), random.randint(1, MAXOUT))))
def mutate(ind):
    prog, out = list(ind[0]), ind[1]; k = random.random()
    if k < 0.4 and len(prog) < MAXLEN: prog.insert(random.randrange(len(prog) + 1), rinstr())
    elif k < 0.55 and len(prog) > 1: prog.pop(random.randrange(len(prog)))
    elif k < 0.85 and prog:
        i = random.randrange(len(prog)); op, a, b, d = prog[i]; j = random.randrange(4)
        prog[i] = (random.choice(OPS), a, b, d) if j == 0 else (op, random.randrange(NREG), b, d) if j == 1 else (op, a, random.randrange(NREG), d) if j == 2 else (op, a, b, random.randrange(1, NREG))
    else: out = rout()
    return (tuple(prog), out)
def csolve(A, B, ridge):
    A = A.double(); A = A + ridge * torch.diag(A.diagonal().mean().expand(len(A))); L, info = torch.linalg.cholesky_ex(A)
    return (torch.cholesky_solve(B.double(), L) if info.item() == 0 else torch.linalg.solve(A, B.double())).float()
def rel(ind, a, b, c, d_, base, sk, fast=None):
    fast = FAST if fast is None else fast; v = 0
    for l in LS:
        d = DATA[l]; f, sc = feats(ind, d[a], None, sk)
        if fast: fb = f.bfloat16(); W1 = csolve((fb.T @ fb).float(), (fb.T @ d[b + "b"]).float(), 1e-3)
        else: W1 = solve(f.T @ f, f.T @ d[b], 1e-3)
        fh, _ = feats(ind, d[c], sc, sk); v += ((d[d_] - fh @ W1) ** 2).sum().item() / d[base]
    return v / len(LS) if math.isfinite(v) else 9e9
CACHE = {}; RECENT = []; NFULL = 0
def MISS(ind): ind = live(ind); return CACHE.get(ind, 9e9) / (1 + COSTW * (cost(ind) - (D + 1) * D) / LAYERN)
@torch.no_grad()
def fitness(ind):
    global NFULL; ind = live(ind)
    if not ind[0]: return 9e9
    if ind in CACHE: return CACHE[ind]
    try:
        q = rel(ind, "Xp", "Ep", "Xq", "Eq", "bq", True); srt = sorted(RECENT[-300:]); ok = len(srt) < 60 or q <= srt[int(PASS * len(srt))]; RECENT.append(q)
        if ok: v = rel(ind, "Xf", "Ef", "Xh", "Eh", "bh", False); NFULL += 1
        else: v = 1.0 + q
        v = v * (1 + COSTW * (cost(ind) - (D + 1) * D) / LAYERN)
    except Exception: v = 9e9
    CACHE[ind] = v; return v
say("registers at the start: r0 = the stream, r1 = Gemma's own attention block, r2 = Gemma's feed-forward block cut to its %d busiest neurons, others = the stream" % K)
say(f"island {SEED}: layers {LS}: one shared equation; score = misses x (1 + its numbers / a layer's numbers); 1.000 = no better than the straight-line rule alone, lower is better (0.800 = a fifth of what the rule misses is recovered)")
t0 = time.time(); pop = []
if BENCH:
    progs = [] ; random.seed(5)
    while len(progs) < 24:
        ind = ((rinstr(),), rout())
        for _ in range(random.randrange(1, 8)): ind = mutate(ind)
        if live(ind)[0]: progs.append(live(ind))
    for name, fl in (("32-bit", 0), ("16-bit AMX + Cholesky", 1)):
        FAST = fl; t0 = time.time(); out = [rel(p, "Xf", "Ef", "Xh", "Eh", "bh", False, fl) for p in progs]; dt = (time.time() - t0) / len(progs)
        t1 = time.time()
        for p in progs:
            for l in LS: f, sc = feats(p, DATA[l]["Xf"]); feats(p, DATA[l]["Xh"], sc)
        tf = (time.time() - t1) / len(progs)
        say(f"BENCH {name}: of which building the features {1000 * tf:.0f} ms")
        say(f"BENCH {name}: {1000 * dt:.0f} ms per program (full test, {len(LS)} layers, {torch.get_num_threads()} threads)"); globals()["out" + str(fl)] = out
    dif = [abs(a - b) for a, b in zip(out0, out1)]; say(f"BENCH score difference 16-bit vs 32-bit: mean {sum(dif) / len(dif):.4f}, largest {max(dif):.4f};  scores: {' '.join(f'{v:.3f}' for v in out0[:8])}")
    sys.exit(0)
HINTS = [((("add", 1, 1, 3),), (3,)), ((("add", 2, 2, 3),), (3,)), ((("add", 1, 2, 3),), (3,)), ((("norm", 1, 0, 3),), (3,)), ((("gelu", 0, 0, 3),), (3,)), ((("gate", 0, 2, 3),), (3,)), ((("norm", 1, 0, 3), ("norm", 2, 0, 4)), (3, 4))]
for ind in HINTS: pop.append((fitness(ind), ind)); say(f"  hint: {pop[-1][0]:.3f}   {text(ind)}")
while len(pop) < POP: ind = ((rinstr(),), rout()); pop.append((fitness(ind), ind))
lastmig = time.time()
best = min(pop); say(f"  after {len(CACHE)} programs: best {best[0]:.3f}   {text(live(best[1]))}"); last = time.time()
while time.time() - t0 < MINUTES * 60:
    child = mutate(min(random.sample(pop, 10))[1]); fc = fitness(child); pop.append((fc, child)); pop.pop(0)
    if fc < best[0] - 5e-4: best = (fc, child); say(f"  after {len(CACHE)} programs ({(time.time() - t0) / 60:.0f} min, {NFULL} got the full test): best {best[0]:.3f}   {text(live(best[1]))}"); last = time.time()
    if ISL and time.time() - lastmig > MIGRATE:
        lastmig = time.time(); tmp = f"{ISL}/.{SEED}"; open(tmp, "w").write(repr((best[0], live(best[1])))); os.replace(tmp, f"{ISL}/{SEED}.txt")
        for fn in os.listdir(ISL):
            if fn.endswith(".txt") and fn != f"{SEED}.txt" and not fn.startswith("final"):
                try: v, ind = ast.literal_eval(open(f"{ISL}/{fn}").read())
                except Exception: continue
                if v < best[0] - 5e-4: CACHE[ind] = v; pop.append((v, ind)); pop.pop(0); best = (v, ind); say(f"  island {SEED} took a better program from island {fn[:-4]}: {v:.3f}   {text(ind)}")
    if time.time() - last > 1200: say(f"  after {len(CACHE)} programs ({(time.time() - t0) / 60:.0f} min, {NFULL} got the full test): no change, best still {best[0]:.3f}"); last = time.time()
if ISL:
    tmp = f"{ISL}/.final{SEED}"; open(tmp, "w").write(repr((best[0], live(best[1])))); os.replace(tmp, f"{ISL}/final{SEED}.txt")
    if SEED != 1: say(f"island {SEED} done"); sys.exit(0)
    t1 = time.time()
    while len([f for f in os.listdir(ISL) if f.startswith("final")]) < NISL and time.time() - t1 < 900: time.sleep(10)
    for fn in os.listdir(ISL):
        if fn.startswith("final"):
            v, ind = ast.literal_eval(open(f"{ISL}/{fn}").read())
            if v < best[0]: best = (v, ind); CACHE[ind] = v
    say(f"all islands: {len([f for f in os.listdir(ISL) if f.startswith('final')])} of {NISL} reported")
ind = live(best[1]); say(f"evolution stopped after {len(CACHE)} different programs ({NFULL} got the full test).  Best equation: {text(ind)}")
# ---- put the winner inside Gemma
W1, SC = {}, {}
with torch.no_grad():
    for l in LS:
        k = D * len(ind[1]); A = torch.zeros(k, k); B = torch.zeros(k, D); _, SC[l] = feats(ind, lv(l, 0, NFIT))
        for i in range(0, NTRAIN, 10): f, _ = feats(ind, lv(l, i, i + 10), SC[l]); A += f.T @ f; B += f.T @ Er[l][i:i + 10].reshape(-1, D)
        W1[l] = solve(A, B, 1e-3)
        d = DATA[l]  # per-layer share on held-out windows (numbers fitted on the fit windows only)
        f, sc = feats(ind, d["Xf"]); w = solve(f.T @ f, f.T @ d["Ef"], 1e-3); fh, _ = feats(ind, d["Xh"], sc); say(f"  layer {l}: equation leaves {((d['Eh'] - fh @ w) ** 2).sum().item() / d['bh']:.3f} of what the rule missed")
MODE = {}
def make(l):
    def hook(mod, args, kwargs, out):
        m = MODE.get(l)
        if m is None: return out
        h = args[0] if args else kwargs["hidden_states"]
        new = h if m == "skip" else h + lin(l, h) if m == "lin" else h + lin(l, h) + (feats(ind, (h, LEAF[(l, "A")], LEAF[(l, "act")][..., TOP[l]] @ WD[l].T), SC[l])[0] @ W1[l]).reshape(h.shape)
        return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
    return hook
for l in LS: layers[l].register_forward_hook(make(l), with_kwargs=True)
@torch.no_grad()
def score(m):
    global MODE; MODE = m; t = 0
    for i in range(0, NVAL, 4): lg = model(va[i:i + 4], use_cache=False).logits; t += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), va[i:i + 4][:, 1:].reshape(-1), reduction="sum").item()
    MODE = {}; return math.exp(t / (NVAL * (T - 1)))
say(f"RESULT Gemma as it is: {score({}):.2f} choices per token.  Numbers per layer: rule {(D + 1) * D:,}; rule + equation {cost(ind):,}; real layer 5,570,560")
for S_ in [[l] for l in LS] + [LS]:
    say(f"RESULT layers {S_}: straight-line rule {score({l: 'lin' for l in S_}):.2f};  rule + evolved equation {score({l: 'evo' for l in S_}):.2f};  removed {score({l: 'skip' for l in S_}):.2f}")
say("DONE")
