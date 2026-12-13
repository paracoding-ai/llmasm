"""AutoML-Zero for hashed weight rows: predict the next word from short hashes of the word rows (the output head).

Every word of the vocabulary is a weight row (262,144 rows of 640 in Gemma 3 270M; the head is 63% of its weights, and
about a quarter of what Gemma 4 26B reads per token). A hash keeps a few bytes per row. For each position the model's
final state is scored against every word's hash; the best M words are then scored exactly from their full rows, and the
best of those is the prediction. Evolution builds the hash and the scoring from steps applied to the state (query) and the
rows: rotations (main directions of the rows, of the states, Hadamard, random), rescale by the states' spread, keep the
first d numbers, the query's own biggest numbers, quantise rows or query to b bits (1 bit = sign hash), add the length of
the rest, multiply by the row's length (1 byte). Fitness: how often the model's real first choice is among the M shortlisted
(then the prediction is exactly the model's), at a budget of bytes per word.
Usage: python3 hashhead.py <model folder> <train parquet> <validation parquet>
Environment: BUDGETS ("4,8,16,32")  M (512)  MINUTES (6 per budget)  NQ (512 search positions)  NWIN (8)  THREADS (4)  SEED (1)
"""
import sys, os, math, time, random, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
E_ = os.environ.get; BUDGETS = [int(b) for b in E_("BUDGETS", "4,8,16,32").split(",")]; M, MINUTES, NQ, NWIN, T = int(E_("M", "512")), float(E_("MINUTES", "6")), int(E_("NQ", "512")), int(E_("NWIN", "8")), 512
torch.set_num_threads(int(E_("THREADS", "4"))); random.seed(int(E_("SEED", "1")))
def say(*a): print(*a, flush=True)
mdir, trainp, valp = sys.argv[1:4]; tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32).eval(); cfg = model.config
def windows(path, n):
    rows = pq.read_table(path, columns=["text"]).column(0).to_pylist(); ids = []; i = 0
    while len(ids) < n * (T - 1) and i < len(rows): ids += tok("".join(rows[i:i + 2000]), add_special_tokens=False).input_ids; i += 2000
    return torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), torch.tensor(ids[j * (T - 1):(j + 1) * (T - 1)])]) for j in range(n)])
W = model.lm_head.weight.detach().clone(); V, D = W.shape
@torch.no_grad()
def states(ids):
    hs = [model.model(ids[i:i + 4], use_cache=False).last_hidden_state.reshape(-1, D) for i in range(0, len(ids), 4)]; return torch.cat(hs)
Htr, Hva = states(windows(trainp, NWIN)), states(windows(valp, NWIN))
g = torch.Generator().manual_seed(5); Htr = Htr[torch.randperm(len(Htr), generator=g)]; Hva = Hva[torch.randperm(len(Hva), generator=g)][:4096]
Hs = Htr[:NQ]
def top1(H): return torch.cat([(H[i:i + 256] @ W.T).argmax(1) for i in range(0, len(H), 256)])
T1s, T1v = top1(Hs), top1(Hva)
PC_W = torch.linalg.eigh(W.T @ W)[1].flip(-1); PC_H = torch.linalg.eigh(Htr.T @ Htr)[1].flip(-1)
Hm = torch.ones(1, 1)
while Hm.shape[0] < 128: Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
HAD = torch.block_diag(*[Hm / math.sqrt(128)] * (D // 128)) if D % 128 == 0 else torch.eye(D); RND = torch.linalg.qr(torch.randn(D, D, generator=g))[0]
SDH = None
def quant(x, b):
    if b >= 16: return x
    if b == 1: return torch.sign(x) * x.abs().mean(-1, keepdim=True)
    lv = 2 ** (b - 1) - 1; s = x.abs().amax(-1, keepdim=True).clamp_min(1e-9) / lv; return torch.round(x / s) * s
OPS = ["pcaW", "pcaH", "had", "rand", "white", "keep", "qtop", "kq", "qq", "resid", "rownorm"]
PAR = {"keep": [8, 16, 32, 48, 64, 96, 128, 192, 256], "qtop": [4, 8, 16, 32, 64], "kq": [1, 2, 3, 4, 8], "qq": [1, 2, 4, 8]}
PREP = {}
def rows_of(prog):
    """the stored form of every row (depends only on the row steps), cached"""
    key = tuple(o for o in prog if o[0] not in ("qtop", "qq"))
    if key in PREP: return PREP[key]
    kv, d, b, res, rn = W.clone(), D, 16, None, False; Racc = torch.eye(D)
    for op, a in prog:
        if op in ("pcaW", "pcaH", "had", "rand") and kv.shape[1] == D: R = {"pcaW": PC_W, "pcaH": PC_H, "had": HAD, "rand": RND}[op]; kv = kv @ R; Racc = Racc @ R
        elif op == "white" and kv.shape[1] == D: kv = kv * sd_in(Racc)
        elif op == "keep" and a < kv.shape[1]: res = kv[:, a:].norm(dim=1); kv = kv[:, :a]
        elif op == "kq": b = min(b, a); kv = quant(kv, a)
        elif op == "rownorm": rn = True
    if rn: n = kv.norm(dim=1, keepdim=True).clamp_min(1e-9); kv = kv / n
    if len(PREP) >= 3: PREP.pop(next(iter(PREP)))   # each entry is up to 0.7 GB
    PREP[key] = (kv.contiguous(), res, n if rn else None); return PREP[key]
SDC = {}
def sd_in(Racc):
    """spread of the states in the current basis (a picker may precompute it)"""
    k = hash(Racc.sum().item()) ^ hash(Racc[0, :4].sum().item())
    if k not in SDC: SDC[k] = (Htr[:4096] @ Racc).std(0).clamp_min(1e-6)
    return SDC[k]
def qside(prog, H):
    qv = H.clone(); rq = None; Racc = torch.eye(D)
    for op, a in prog:
        if op in ("pcaW", "pcaH", "had", "rand") and qv.shape[1] == D: R = {"pcaW": PC_W, "pcaH": PC_H, "had": HAD, "rand": RND}[op]; qv = qv @ R; Racc = Racc @ R
        elif op == "white" and qv.shape[1] == D: qv = qv / sd_in(Racc)
        elif op == "keep" and a < qv.shape[1]: rq = qv[:, a:].norm(dim=1); qv = qv[:, :a]
        elif op == "qtop" and a < qv.shape[1]: idx = qv.abs().topk(a, 1).indices; qv = torch.zeros_like(qv).scatter(1, idx, qv.gather(1, idx))
        elif op == "qq": qv = quant(qv, a)
    return qv, rq
def nbytes(prog):
    d, b, sc, res, rn = D, 16, 0, False, False
    for op, a in prog:
        if op == "keep" and a < d: d = a
        elif op == "kq": b = min(b, a); sc = 1
        elif op == "resid": res = True
        elif op == "rownorm": rn = True
    return d * b / 8 + sc + (1 if res and d < D else 0) + (1 if rn else 0)
def recall(prog, H, t1, Mm=M):
    kv, res, n = rows_of(prog); hit = 0
    for i in range(0, len(H), 128):
        qv, rq = qside(prog, H[i:i + 128]); s = qv @ kv.T
        if any(o[0] == "resid" for o in prog) and res is not None and rq is not None: s = s + rq[:, None] * res[None]
        sl = s.topk(Mm, 1).indices; hit += (sl == t1[i:i + 128, None]).any(1).sum().item()
    return hit / len(H)
def rop(): op = random.choice(OPS); return (op, random.choice(PAR[op]) if op in PAR else 0)
def mutate(p):
    p = list(p); k = random.random()
    if k < 0.35 and len(p) < 7: p.insert(random.randrange(len(p) + 1), rop())
    elif k < 0.55 and p: p.pop(random.randrange(len(p)))
    elif p: i = random.randrange(len(p)); op, a = p[i]; p[i] = (op, random.choice(PAR[op])) if op in PAR and random.random() < 0.7 else rop()
    return tuple(p)
def text(p): return " -> ".join(f"{o}({a})" if o in PAR else o for o, a in p) or "(full rows)"
full_bytes = D * 4.5 / 8
say(f"vocabulary {V:,} words x {D}; a word row at 4.5 bits is {full_bytes:.0f} bytes; shortlist M = {M}; {len(Hs)} search positions, {len(Hva)} held out")
for name, p in [("sign hash of the raw row (SimHash-style, 1 bit x 640)", (("kq", 1),)), ("main directions, first 64 at 1 bit", (("pcaW", 0), ("keep", 64), ("kq", 1))), ("main directions of the states, first 32 at 4 bits", (("pcaH", 0), ("keep", 32), ("kq", 4)))]:
    say(f"baseline {name}: {nbytes(p):.0f} bytes per word, model's first choice in the shortlist {100 * recall(p, Hs, T1s):.1f}%")
WIN = {}
for B in BUDGETS:
    seen = {}
    def fit(p):
        if p not in seen: c = nbytes(p); seen[p] = recall(p, Hs, T1s) - (10 * (c - B) / B if c > B else 0)
        return seen[p]
    pop = [(fit(p), p) for p in [(("pcaW", 0), ("keep", B * 8), ("kq", 1)), (("pcaH", 0), ("keep", B * 2), ("kq", 4)), (("white", 0), ("pcaW", 0), ("keep", B * 4), ("kq", 2), ("resid", 0))]]
    while len(pop) < 40: p = tuple(rop() for _ in range(random.randint(1, 4))); pop.append((fit(p), p))
    best = max(pop); t0 = time.time()
    while time.time() - t0 < MINUTES * 60:
        c = mutate(max(random.sample(pop, 5))[1]); f = fit(c); pop.append((f, c)); pop.pop(0)
        if f > best[0] + 1e-4: best = (f, c); say(f"  budget {B} bytes: after {len(seen)} hashes ({(time.time() - t0) / 60:.1f} min): first choice in shortlist {100 * f:.1f}%   {text(c)}  [{nbytes(c):.1f} bytes]")
    WIN[B] = best[1]; PREP.clear()
    for Mm in (64, 256, 512, 2048):
        r = recall(best[1], Hva, T1v, Mm); rd = (V * nbytes(best[1]) + Mm * full_bytes) / (V * full_bytes)
        say(f"RESULT budget {B} bytes, shortlist {Mm}: same first choice as the full model on {100 * r:.2f}% of held-out positions;  head bytes read {100 * rd:.1f}% of the full head ({1 / rd:.0f}x less)   {text(best[1])}")
say("DONE")
