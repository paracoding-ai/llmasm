"""AutoML-Zero for an attention picker: evolve a cheap program that guesses which earlier positions a word needs.

Each word normally reads every earlier position's key (256 numbers, 512 bytes each).  A picker keeps a small sketch of every
key (a few bytes), scores all positions with it, and reads only the best KEEP=128 in full.  Evolution builds the sketch from
paired steps applied to the query and the keys:  pca / hadamard / random rotation, whiten, keep the first d dims, keep the
query's r largest dims, quantise keys or query to b bits, and "resid" (add |rest of q| x |rest of k|, which turns the score into
a guaranteed upper bound: the provable kind, for the Lean step).
Fitness = share of the word's true attention that lands in the picked 128 (1.000 = as good as reading everything), on
Gemma's real queries and keys, with a hard budget of bytes stored per key.  The winner per budget is then put inside Gemma.
Usage: python3 pickevo.py <model folder> <train parquet> <validation parquet>
Environment: KEEP (128)  BUDGETS ("4,8,16,32")  MINUTES (8 per budget)  NWIN (4)  NQ (64)  NVAL (12)  T (2048)  THREADS (4)  SEED (1)
"""
import sys, os, math, time, random, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.gemma3 import modeling_gemma3 as m
E_ = os.environ.get; KEEP, MINUTES, NWIN, NQ, NVAL, T, SEED = int(E_("KEEP", "128")), float(E_("MINUTES", "8")), int(E_("NWIN", "4")), int(E_("NQ", "64")), int(E_("NVAL", "12")), int(E_("T", "2048")), int(E_("SEED", "1"))
BUDGETS = [int(b) for b in E_("BUDGETS", "4,8,16,32").split(",")]; torch.set_num_threads(int(E_("THREADS", "4"))); random.seed(SEED); torch.manual_seed(SEED)
def say(*a): print(*a, flush=True)
MODE = {"dump": False, "pick": None}; DUMP = {}
def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, **kw):
    li = module.layer_idx; k1 = key[:, 0]                                   # one key head shared by the 4 query heads
    mask = attention_mask[:, :, :, : key.shape[-2]] if attention_mask is not None else None
    if MODE["dump"]: DUMP.setdefault(li, []).append((query[0].half(), k1[0].half(), (mask[0, 0] > -1).cpu() if mask is not None else None))
    kr = m.repeat_kv(key, module.num_key_value_groups); vr = m.repeat_kv(value, module.num_key_value_groups)
    w = torch.matmul(query, kr.transpose(2, 3)) * scaling
    if softcap is not None: w = torch.tanh(w / softcap) * softcap
    if mask is not None: w = w + mask
    prog = MODE["pick"]
    if prog is not None and KEEP < w.shape[-1]:
        s = torch.stack([score(prog, li, query[b], k1[b], torch.arange(query.shape[2])) for b in range(query.shape[0])])
        if mask is not None: s = s.masked_fill(mask < -1, float("-inf"))
        idx = s.topk(KEEP, -1).indices; w = torch.full_like(w, float("-inf")).scatter(-1, idx, w.gather(-1, idx))
    p = torch.softmax(w, -1, dtype=torch.float32)
    return torch.matmul(p, vr).transpose(1, 2).contiguous(), None
m.ALL_ATTENTION_FUNCTIONS["eager"] = attention; m.eager_attention_forward = attention
mdir, trainp, valp = sys.argv[1:4]; tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32, attn_implementation="eager").eval(); cfg = model.config
L, HD = cfg.num_hidden_layers, cfg.head_dim
def windows(path, n):
    rows = pq.read_table(path, columns=["text"]).column(0).to_pylist(); ids = []; i = 0
    while len(ids) < n * (T - 1) and i < len(rows): ids += tok("".join(rows[i:i + 2000]), add_special_tokens=False).input_ids; i += 2000
    return torch.stack([torch.tensor([cfg.bos_token_id] + ids[j * (T - 1):(j + 1) * (T - 1)]) for j in range(n)])
tr, va = windows(trainp, NWIN), windows(valp, NVAL)
with torch.no_grad():
    MODE["dump"] = True
    for i in range(NWIN): model.model(tr[i:i + 1], use_cache=False)
    MODE["dump"] = False
# per-layer key statistics (what a picker may precompute): PCA basis and per-dim spread
PCA, HAD, RND = {}, None, None
Hm = torch.ones(1, 1)
while Hm.shape[0] < HD: Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
HAD = Hm / math.sqrt(HD); RND = torch.linalg.qr(torch.randn(HD, HD, generator=torch.Generator().manual_seed(7)))[0]
for li in range(L):
    K = torch.cat([d[1].float() for d in DUMP[li]]); ev, V = torch.linalg.eigh(K.T @ K); PCA[li] = V.flip(-1)
# sample queries (second half of each window) and their true attention
SAMPLE = {}
g = torch.Generator().manual_seed(3)
for li in range(L):
    for wi, (q, k, ok) in enumerate(DUMP[li]):
        pos = torch.randint(T // 2, T, (NQ,), generator=g); qs = q[:, pos].float(); okq = ok[pos] if ok is not None else torch.ones(NQ, T, dtype=torch.bool)
        sc = layers_scale = model.model.layers[li].self_attn.scaling
        logits = (qs @ k.float().T) * sc; logits = logits.masked_fill(~okq, float("-inf")); p = torch.softmax(logits, -1)
        SAMPLE[(li, wi)] = (qs, k.float(), okq, p, pos)
OPS = ["pca", "had", "rand", "white", "keep", "qtop", "kq", "qq", "resid", "recent", "first"]
PAR = {"keep": [4, 8, 16, 24, 32, 48, 64, 96, 128], "qtop": [2, 4, 8, 16, 32, 64], "kq": [1, 2, 3, 4, 8], "qq": [1, 2, 4, 8], "recent": [8, 16, 32, 64], "first": [1, 4, 16]}
def quant(x, b):
    if b == 1: return torch.sign(x) * x.abs().mean(-1, keepdim=True)
    lv = 2 ** (b - 1) - 1; s = x.abs().amax(-1, keepdim=True).clamp_min(1e-9) / lv; return torch.round(x / s) * s
def score(prog, li, q, k, qpos):
    """q: heads x n x 256, k: m x 256 -> picker scores heads x n x m"""
    qv, kv, rq, rk, res = q.float(), k.float(), None, None, False
    for op, a in prog:
        if op in ("pca", "had", "rand"):
            if kv.shape[-1] != HD: continue
            R = PCA[li] if op == "pca" else HAD if op == "had" else RND; qv, kv = qv @ R, kv @ R
        elif op == "white": sd = kv.std(0).clamp_min(1e-6); qv, kv = qv * sd, kv / sd
        elif op == "keep" and a < kv.shape[-1]: rq, rk = qv[..., a:].norm(dim=-1), kv[..., a:].norm(dim=-1); qv, kv = qv[..., :a], kv[..., :a]
        elif op == "qtop" and a < qv.shape[-1]: idx = qv.abs().topk(a, -1).indices; qv = torch.zeros_like(qv).scatter(-1, idx, qv.gather(-1, idx))
        elif op == "kq": kv = quant(kv, a)
        elif op == "qq": qv = quant(qv, a)
        elif op == "resid": res = True
    s = qv @ kv.T; kpos = torch.arange(k.shape[0])
    for op, a in prog:          # "always read" rules: the last a words before this one, and the first a words of the text
        if op == "recent": s = s + 1e6 * ((qpos[:, None] - kpos[None, :]) < a).float()
        elif op == "first": s = s + 1e6 * (kpos < a).float()[None, :]
    if res and rq is not None: s = s + rq[..., None] * rk[None, None, :] if rq.dim() == 2 else s + rq[..., None] * rk
    return s
def cost(prog):
    d, b, sc, res = HD, 16, 0, False
    for op, a in prog:
        if op == "keep" and a < d: d = a
        elif op == "kq": b = min(b, a); sc = 2
        elif op == "resid": res = True
    return d * b / 8 + sc + (2 if res and any(o == "keep" for o, _ in prog) else 0)
def mass(prog, layers_=None):
    tot, n = 0.0, 0
    for (li, wi), (qs, k, okq, p, pos) in SAMPLE.items():
        if layers_ is not None and li not in layers_: continue
        s = score(prog, li, qs, k, pos).masked_fill(~okq, float("-inf")); idx = s.topk(min(KEEP, k.shape[0]), -1).indices
        tot += p.gather(-1, idx).sum(-1).mean().item(); n += 1
    return tot / n
def rop(): op = random.choice(OPS); return (op, random.choice(PAR[op]) if op in PAR else 0)
def mutate(prog):
    p = list(prog); k = random.random()
    if k < 0.35 and len(p) < 7: p.insert(random.randrange(len(p) + 1), rop())
    elif k < 0.55 and p: p.pop(random.randrange(len(p)))
    elif p:
        i = random.randrange(len(p)); op, a = p[i]
        p[i] = (op, random.choice(PAR[op])) if op in PAR and random.random() < 0.7 else rop()
    return tuple(p)
def text(prog): return " -> ".join(f"{o}({a})" if o in PAR else o for o, a in prog) or "(nothing)"
say(f"picker keeps {KEEP} positions per word; sample: {len(SAMPLE)} (layer, window) pairs x 4 heads x {NQ} words")
BASE = {"read everything (exact scores, 512 bytes/key)": (), "keys to 1 bit, all 256 dims": (("kq", 1),), "SparQ-like: query's 16 biggest dims": (("qtop", 16),)}
for name, pr in BASE.items(): say(f"baseline {name}: keeps {mass(pr):.3f} of the attention  [{cost(pr):.0f} bytes per key]")
recent = 0.0; n = 0
for (li, wi), (qs, k, okq, p, _) in SAMPLE.items():
    pos = okq.long().cumsum(-1); last = okq.sum(-1, keepdim=True); sel = okq & (pos > last - KEEP); recent += (p * sel).sum(-1).mean().item(); n += 1
say(f"baseline just the last {KEEP} words: keeps {recent / n:.3f} of the attention  [0 bytes per key]")
WIN = {}
for B in BUDGETS:
    CACHE = {}
    def fit(pr):
        if pr not in CACHE: c = cost(pr); CACHE[pr] = mass(pr) - (10 * (c - B) / B if c > B else 0)
        return CACHE[pr]
    pop = [(fit(pr), pr) for pr in [(("pca", 0), ("keep", B * 8 // 16)), (("pca", 0), ("keep", B * 8 // 4), ("kq", 4)), (("pca", 0), ("keep", B * 8 // 2), ("kq", 2), ("resid", 0)), (("pca", 0), ("white", 0), ("keep", B * 8), ("kq", 1))]]
    while len(pop) < 60: pr = tuple(rop() for _ in range(random.randint(1, 4))); pop.append((fit(pr), pr))
    best = max(pop); t0 = time.time()
    while time.time() - t0 < MINUTES * 60:
        child = mutate(max(random.sample(pop, 6))[1]); f = fit(child); pop.append((f, child)); pop.pop(0)
        if f > best[0] + 1e-4: best = (f, child); say(f"  budget {B} bytes: after {len(CACHE)} programs ({(time.time() - t0) / 60:.1f} min): keeps {f:.3f}   {text(child)}  [{cost(child):.1f} bytes]")
    WIN[B] = best[1]; say(f"BEST budget {B} bytes per key ({len(CACHE)} programs tried): keeps {best[0]:.3f} of the attention   {text(best[1])}  [{cost(best[1]):.1f} bytes]")
@torch.no_grad()
def ppl():
    t = 0
    for i in range(NVAL):
        h = model.model(va[i:i + 1], use_cache=False).last_hidden_state[0]
        for a_ in range(0, T - 1, 1024): lg = model.lm_head(h[a_:min(a_ + 1024, T - 1)]); t += F.cross_entropy(lg, va[i, a_ + 1:min(a_ + 1024, T - 1) + 1], reduction="sum").item()
    return math.exp(t / (NVAL * (T - 1)))
MODE["pick"] = None; say(f"RESULT Gemma as it is ({T}-word windows): {ppl():.2f} choices per token")
MODE["pick"] = (); say(f"RESULT perfect picker, {KEEP} positions per word: {ppl():.2f}")
for B in BUDGETS: MODE["pick"] = WIN[B]; say(f"RESULT evolved picker, {cost(WIN[B]):.1f} bytes per key ({512 / max(cost(WIN[B]), 0.5):.0f}x less than a key), {KEEP} positions per word: {ppl():.2f}   {text(WIN[B])}")
say("DONE")
