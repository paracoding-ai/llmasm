"""Our own mixture of experts, built from a dense model's weights (no training), designed by AutoML-Zero.

Every layer's feed-forward block (2,048 neurons in Gemma 3 270M) is cut into E experts (groups of neurons); a router made
from the weights themselves picks, for each word, which experts to compute; the others are not read at all.
Evolved design, per model:
  grouping    k-means of the neurons' gate rows | of how they fire on real text (co-activation) | of both | random
  E           8 / 16 / 32 / 64 experts
  router      for each expert a small summary of its gate rows (its top r directions, r = 1/2/4/8), scoring
              |summary . x|^2 (how strongly the expert would fire)  |  the expert's mean gate row . x  |  hybrid
  pick        the k best experts, or the fewest whose scores add up to a share p of the total, (+ a floor)
Score: Gemma's choices per token on held-out text (quality), and the share of feed-forward weights read per word
(experts picked + the router's own numbers). The search keeps designs within TOL of Gemma's quality and minimises reading.
Usage: python3 ourmoe.py <model folder> <train parquet> <validation parquet>
Environment: TOL (0.05)  MINUTES (40)  NCAL (6)  NVAL (8)  THREADS (4)  SEED (1)
"""
import sys, os, math, time, random, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
E_ = os.environ.get; TOL, MINUTES, NCAL, NVAL, T = float(E_("TOL", "0.05")), float(E_("MINUTES", "40")), int(E_("NCAL", "6")), int(E_("NVAL", "8")), 512
torch.set_num_threads(int(E_("THREADS", "4"))); random.seed(int(E_("SEED", "1"))); torch.manual_seed(1)
def say(*a): print(*a, flush=True)
mdir, trainp, valp = sys.argv[1:4]; tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32).eval(); cfg = model.config
def windows(path, n):
    rows = pq.read_table(path, columns=["text"]).column(0).to_pylist(); ids = []; i = 0
    while len(ids) < n * (T - 1) and i < len(rows): ids += tok("".join(rows[i:i + 2000]), add_special_tokens=False).input_ids; i += 2000
    return torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), torch.tensor(ids[j * (T - 1):(j + 1) * (T - 1)])]) for j in range(n)])
cal, va = windows(trainp, NCAL), windows(valp, NVAL)
layers = model.model.layers; L = len(layers); D = cfg.hidden_size; FF = layers[0].mlp.gate_proj.weight.shape[0]
MLPS = [l.mlp for l in layers]; ORIG = [m.forward for m in MLPS]; X = {}
def grab(i):
    def h(mod, a): X.setdefault(i, []).append(a[0].reshape(-1, D)[::4].clone())   # every 4th position is enough for statistics
    return h
hs = [MLPS[i].register_forward_pre_hook(grab(i)) for i in range(L)]
with torch.no_grad():
    for i in range(0, NCAL, 2): model.model(cal[i:i + 2], use_cache=False)
for h in hs: h.remove()
X = {i: torch.cat(v) for i, v in X.items()}
with torch.no_grad(): ACT = {i: (MLPS[i].act_fn(X[i] @ MLPS[i].gate_proj.weight.T) * (X[i] @ MLPS[i].up_proj.weight.T)) for i in range(L)}
def kmeans(P, k, it=15):
    C = P[torch.randperm(len(P))[:k]].clone()
    for _ in range(it):
        a = torch.cdist(P, C).argmin(1)
        for j in range(k):
            if (a == j).any(): C[j] = P[a == j].mean(0)
    return torch.cdist(P, C).argmin(1)
GROUPS = {}
def grouping(i, how, E):
    key = (i, how, E)
    if key in GROUPS: return GROUPS[key]
    Wg = MLPS[i].gate_proj.weight.detach(); A = ACT[i]
    if how == "gate": P = F.normalize(Wg, dim=1)
    elif how == "coact": P = F.normalize(A.abs().T, dim=1)
    elif how == "both": P = torch.cat([F.normalize(Wg, dim=1), F.normalize(A.abs().T, dim=1)], 1)
    else: P = None
    a = torch.randint(0, E, (FF,), generator=torch.Generator().manual_seed(i)) if P is None else kmeans(P, E)
    GROUPS[key] = a; return a
ROUTERS = {}
def router(i, how, E, rtype, r):
    key = (i, how, E, rtype, r)
    if key in ROUTERS: return ROUTERS[key]
    a = grouping(i, how, E); Wg = MLPS[i].gate_proj.weight.detach(); Wu = MLPS[i].up_proj.weight.detach(); S = []
    for e in range(E):
        rows = Wg[a == e]
        if len(rows) == 0: S.append(torch.zeros(r, D)); continue
        if rtype == "centroid": S.append(rows.mean(0, keepdim=True))
        else:
            U, s, Vh = torch.linalg.svd(rows, full_matrices=False); k = min(r, len(s)); m = torch.zeros(r, D); m[:k] = s[:k, None] * Vh[:k]; S.append(m)
    S = torch.stack(S)                       # E x r x D
    ROUTERS[key] = (a, S); return ROUTERS[key]
MODE = {}
def make(i):
    def fwd(x):
        c = MODE.get("c")
        if c is None: return ORIG[i](x)
        how, E, rtype, r, pick, val, floor = c
        a, S = router(i, how, E, rtype, r); xs = x.reshape(-1, D)
        z = torch.einsum("nd,erd->ner", xs, S)
        sc = z.pow(2).sum(-1) if rtype == "svd" else (torch.relu(z[..., 0]) if rtype == "centroid" else z.pow(2).sum(-1) + 0.0)
        if pick == "topk": sel = torch.zeros_like(sc, dtype=torch.bool).scatter(1, sc.topk(min(int(val), E), 1).indices, True)
        else:
            srt, idx = sc.sort(1, descending=True); cum = srt.cumsum(1) / srt.sum(1, keepdim=True).clamp_min(1e-12)
            keep = (cum - srt / srt.sum(1, keepdim=True).clamp_min(1e-12)) < val; keep[:, :floor] = True
            sel = torch.zeros_like(sc, dtype=torch.bool).scatter(1, idx, keep)
        m = sel.float()[:, a]                        # word x neuron mask
        MODE["read"] = MODE.get("read", 0) + m.sum().item(); MODE["n"] = MODE.get("n", 0) + m.shape[0]
        mlp = MLPS[i]; h = mlp.act_fn(mlp.gate_proj(xs)) * mlp.up_proj(xs) * m
        return mlp.down_proj(h).reshape(x.shape)
    return fwd
for i in range(L): MLPS[i].forward = make(i)
@torch.no_grad()
def ppl(c, n=NVAL):
    MODE.clear(); MODE["c"] = c; t = 0
    for i in range(0, n, 4): lg = model(va[i:i + 4], use_cache=False).logits; t += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), va[i:i + 4][:, 1:].reshape(-1), reduction="sum").item()
    frac = MODE.get("read", 0) / max(MODE.get("n", 1), 1) / FF if c is not None else 1.0
    MODE["c"] = None; return math.exp(t / (n * (T - 1))), frac
def router_frac(c):
    how, E, rtype, r, pick, val, floor = c; return (E * (1 if rtype == "centroid" else r) * D) / (3 * FF * D)
GENES = [["gate", "coact", "both", "random"], [8, 16, 32, 64], ["svd", "centroid"], [1, 2, 4, 8], ["topk", "mass"], None, [0, 1, 2]]
def rval(pick, E): return random.choice([1, 2, 3, 4, 6, 8, 12, 16, 24, 32]) if pick == "topk" else random.choice([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95])
def rnd():
    c = [random.choice(g) if g else None for g in GENES]; c[5] = rval(c[4], c[1]); return tuple(c)
def mut(c):
    c = list(c); i = random.choice([0, 1, 2, 3, 4, 5, 5, 6]); 
    if i == 5 or i == 4: c[4] = c[4] if i == 5 else random.choice(GENES[4]); c[5] = rval(c[4], c[1])
    else: c[i] = random.choice(GENES[i])
    if c[4] == "topk" and c[5] > c[1]: c[5] = c[1] // 2
    return tuple(c)
def text(c):
    how, E, rtype, r, pick, val, floor = c
    return f"{E} experts grouped by {how}; router: {'mean gate row' if rtype == 'centroid' else f'top {r} directions'}; pick {'the best ' + str(val) if pick == 'topk' else f'experts up to {val:.0%} of the router score' + (f' (at least {floor})' if floor else '')}"
base, _ = ppl(None); limit = base * (1 + TOL)
say(f"Gemma 3 270M as it is: {base:.2f} choices per token; designs must stay within {TOL:.0%} ({limit:.2f}); feed-forward = {3 * FF * D * L:,} weights")
seen = {}
def fit(c):
    if c not in seen:
        p, f = ppl(c); tot = f + router_frac(c); seen[c] = (tot if p <= limit else 2 + (p - limit) / base, p, tot)
    return seen[c][0]
pop = [(fit(c), c) for c in [("coact", 16, "svd", 4, "topk", 8, 0), ("coact", 16, "svd", 4, "topk", 12, 0), ("coact", 16, "svd", 8, "topk", 14, 0), ("gate", 32, "svd", 2, "mass", 0.8, 1), ("gate", 32, "svd", 8, "mass", 0.95, 2), ("both", 16, "svd", 4, "topk", 12, 0), ("coact", 64, "svd", 2, "topk", 48, 0)]]
while len(pop) < 16: c = rnd(); pop.append((fit(c), c))
best = min(pop); t0 = time.time(); say(f"  start: best reads {100 * seen[best[1]][2]:.1f}% of the feed-forward at {seen[best[1]][1]:.2f}   {text(best[1])}")
while time.time() - t0 < MINUTES * 60:
    ch = mut(min(random.sample(pop, 4))[1]); f = fit(ch); pop.append((f, ch)); pop.pop(0)
    if f < best[0]: best = (f, ch); say(f"  after {len(seen)} designs ({(time.time() - t0) / 60:.0f} min): reads {100 * seen[ch][2]:.1f}% of the feed-forward, {seen[ch][1]:.2f} choices per token   {text(ch)}")
ok = sorted([v for v in seen.items() if v[1][1] <= limit], key=lambda kv: kv[1][2])
say(f"BEST ({len(seen)} designs): {text(best[1])}: reads {100 * seen[best[1]][2]:.1f}% of the feed-forward ({1 / seen[best[1]][2]:.2f}x less), {seen[best[1]][1]:.2f} choices per token (Gemma {base:.2f})")
for TOL2 in (0.02, 0.05, 0.10, 0.20):
    cand = [kv for kv in seen.items() if kv[1][1] <= base * (1 + TOL2)]
    if cand: c, (f, p, tot) = min(cand, key=lambda kv: kv[1][2]); say(f"RESULT within {TOL2:.0%} of Gemma: reads {100 * tot:.1f}% of the feed-forward ({1 / tot:.2f}x less) at {p:.2f}   {text(c)}")
for c, (f, p, tot) in sorted(seen.items(), key=lambda kv: kv[1][2])[:40]: say(f"SEEN reads {100 * tot:5.1f}%  quality {p:8.2f}   {text(c)}")
say("DONE")
