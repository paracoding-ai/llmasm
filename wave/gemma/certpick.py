"""Certified attention picker: evolve the sketch, read as many positions as the guarantee needs (Lean: lean/PickerBound.lean).

Two kinds of sketch.  "norm": every key k is stored twice: in full (512 bytes, read only when needed) and as a sketch: in a rotated (and optionally rescaled)
basis, its first d numbers at b bits with one scale, plus two numbers rounded UP: the error of those d numbers and the length of
the rest.  For a query q that gives, for every position, a guaranteed upper bound on the true score (picker_upper_bound).
"page": keys are grouped in pages of P neighbours; per page and per number (in the rotated basis) the smallest and largest value
are stored at pb bits, rounded outward, which bounds q.k for every key of the page by  sum_i max(q_i lo_i, q_i hi_i)
(Lean: interval_upper_bound).  Each word reads: the first F words, the last W words, then positions in order of their bound until the attention that the unread
positions could still carry, sum exp(bound - best score read), is at most EPS (skipped_mass_le).  So the lost attention is at
most EPS by proof; how much is read depends on the sketch, and evolution looks for the sketch that reads the fewest bytes.
Bytes per word (one key head) = positions x sketch bytes + positions read x 1,024 (key and value in full); reading everything
is positions x 1,024.
Usage: python3 certpick.py <model folder> <train parquet> <validation parquet>
Environment: EPS ("0.01,0.05")  MINUTES (6 per EPS)  NWIN (3)  NQ (48)  NVAL (8)  T (2048)  CHUNK (1024)  THREADS (4)  SEED (1)
"""
import sys, os, math, time, random, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.gemma3 import modeling_gemma3 as m
E_ = os.environ.get; MINUTES, NWIN, NQ, NVAL, T, CHUNK, SEED = float(E_("MINUTES", "6")), int(E_("NWIN", "3")), int(E_("NQ", "48")), int(E_("NVAL", "8")), int(E_("T", "2048")), int(E_("CHUNK", "1024")), int(E_("SEED", "1"))
EPSS = [float(e) for e in E_("EPS", "0.01,0.05").split(",")]; torch.set_num_threads(int(E_("THREADS", "4"))); random.seed(SEED)
def say(*a): print(*a, flush=True)
MODE = {"dump": False, "pick": None}; DUMP = {}; STAT = {"read": 0.0, "pos": 0.0, "lost": 0.0, "lostmax": 0.0, "n": 0}
LO, RR = 1e-4, (1e7) ** (1 / 255)
def up8(x): return LO * RR ** torch.ceil(torch.log(x.clamp_min(LO) / LO) / math.log(RR)).clamp(0, 255)
def quant(x, b):
    if b >= 16: return x
    if b == 1: return torch.sign(x) * x.abs().mean(-1, keepdim=True)
    lv = 2 ** (b - 1) - 1; s = x.abs().amax(-1, keepdim=True).clamp_min(1e-9) / lv; return torch.round(x / s) * s
def sketch_bytes(c):
    rot, white, d, b, Fw, W, kind, P, pb = c
    if kind == "page": return (2 * HD * pb / 8 + 4) / P
    d = min(d, HD); return d * b / 8 + (2 if b < 16 else 0) + (1 if b < 16 else 0) + (1 if d < HD else 0)
def bounds(c, li, q, k, sc):
    """q: heads x n x HD, k: m x HD -> guaranteed upper bounds on the logits, heads x n x m"""
    rot, white, d, b, Fw, W, kind, P, pb = c; d = min(d, HD)
    R = None if rot == "none" else PCA[li] if rot == "pca" else HAD if rot == "had" else RND
    qv, kv = (q @ R, k @ R) if R is not None else (q, k)
    if white: s = SD[(li, rot)]; qv, kv = qv * s, kv / s
    if kind == "page":
        m_ = kv.shape[0]; npg = (m_ + P - 1) // P; pad = npg * P - m_
        kp = torch.cat([kv, kv[-1:].expand(pad, -1)]) if pad else kv; kp = kp.reshape(npg, P, -1); lo, hi = kp.amin(1), kp.amax(1)
        if pb < 16:
            lv = 2 ** (pb - 1) - 1; sc_ = torch.maximum(lo.abs(), hi.abs()).amax(-1, keepdim=True).clamp_min(1e-9) / lv
            lo, hi = torch.floor(lo / sc_) * sc_, torch.ceil(hi / sc_) * sc_
        u = torch.relu(qv) @ hi.T - torch.relu(-qv) @ lo.T
        return u.repeat_interleave(P, -1)[..., :m_] * sc
    kS, kR, qS, qR = kv[:, :d], kv[:, d:], qv[..., :d], qv[..., d:]
    kh = quant(kS, b); e = up8((kS - kh).norm(dim=-1)) if b < 16 else torch.zeros(k.shape[0])
    rn = up8(kR.norm(dim=-1)) if d < HD else torch.zeros(k.shape[0])
    u = qS @ kh.T + qS.norm(dim=-1, keepdim=True) * e + qR.norm(dim=-1, keepdim=True) * rn
    return u * sc
def select(c, eps, u, x, ok, qpos):
    """u, x: heads x n x m (bounds, exact logits; -inf where not allowed).  Returns read mask heads x n x m."""
    rot, white, d, b, Fw, W, kind, P, pb = c; kpos = torch.arange(u.shape[-1])
    always = ok & (((qpos[:, None] - kpos[None, :]) < W) | (kpos[None, :] < Fw))
    always = always.expand_as(u) | (ok & (kpos[None, :] == qpos[:, None]))     # a word always reads itself
    mx0 = x.masked_fill(~always, float("-inf")).amax(-1)                          # best exact score already read
    uu = u.masked_fill(~ok | always, float("-inf")); order = uu.sort(-1, descending=True); us = order.values
    xs = x.masked_fill(~ok, float("-inf")).gather(-1, order.indices)
    mt = torch.maximum(xs.cummax(-1).values, mx0[..., None])                       # best score read after reading t+1 by bound
    tail = torch.logcumsumexp(us.flip(-1), -1).flip(-1)                            # log sum of exp(bound) over positions t..end
    tail_after = torch.cat([tail[..., 1:], torch.full_like(tail[..., :1], float("-inf"))], -1)   # after reading 0..t
    okt = (tail_after - mt) <= math.log(eps); none_ok = (tail[..., 0] - mx0) <= math.log(eps)
    t = torch.where(none_ok, torch.zeros_like(mx0, dtype=torch.long), okt.float().argmax(-1) + 1)
    t = torch.where(okt.any(-1) | none_ok, t, torch.full_like(t, u.shape[-1]))
    rank = torch.empty_like(order.indices).scatter(-1, order.indices, torch.arange(u.shape[-1]).expand_as(order.indices))
    return always | (ok & (rank < t[..., None]))
def attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, **kw):
    li = module.layer_idx; k1 = key[:, 0]; mask = attention_mask[:, :, :, : key.shape[-2]] if attention_mask is not None else None
    if MODE["dump"]: DUMP.setdefault(li, []).append((query[0].half(), k1[0].half(), (mask[0, 0] > -1) if mask is not None else None))
    kr = m.repeat_kv(key, module.num_key_value_groups); vr = m.repeat_kv(value, module.num_key_value_groups)
    w = torch.matmul(query, kr.transpose(2, 3)) * scaling
    if mask is not None: w = w + mask
    c = MODE["pick"]
    if c is not None:
        cfg_, eps = c; ok = mask[0, 0] > -1; n = w.shape[-2]; qpos = torch.arange(n)
        u = bounds(cfg_, li, query[0].float(), k1[0].float(), scaling); rd = select(cfg_, eps, u, w[0], ok[None], qpos)
        p_full = torch.softmax(w[0], -1); lost = (p_full * (~rd)).sum(-1)
        STAT["read"] += rd.any(0).sum(-1).float().mean().item(); STAT["pos"] += ok.sum(-1).float().mean().item(); STAT["lost"] += lost.mean().item(); STAT["lostmax"] = max(STAT["lostmax"], lost.max().item()); STAT["n"] += 1
        w = w.masked_fill(~rd[None], float("-inf"))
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
Hm = torch.ones(1, 1)
while Hm.shape[0] < HD: Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
HAD = Hm / math.sqrt(HD); RND = torch.linalg.qr(torch.randn(HD, HD, generator=torch.Generator().manual_seed(7)))[0]; PCA, SD = {}, {}
for li in range(L):
    K = torch.cat([d[1].float() for d in DUMP[li]]); PCA[li] = torch.linalg.eigh(K.T @ K)[1].flip(-1)
    for rot, R in (("none", None), ("pca", PCA[li]), ("had", HAD), ("rand", RND)): SD[(li, rot)] = (K @ R if R is not None else K).std(0).clamp_min(1e-4)
SAMPLE = {}; g = torch.Generator().manual_seed(3)
for li in range(L):
    sc = model.model.layers[li].self_attn.scaling
    for wi, (q, k, ok) in enumerate(DUMP[li]):
        pos = torch.randint(T // 2, T, (NQ,), generator=g); qs = q[:, pos].float(); okq = ok[pos]
        x = ((qs @ k.float().T) * sc).masked_fill(~okq, float("-inf")); SAMPLE[(li, wi)] = (qs, k.float(), okq, x, pos, sc)
def evaluate(c, eps):
    rd_b, tot_b, lost, lmax = 0.0, 0.0, 0.0, 0.0; sb = sketch_bytes(c)
    for (li, wi), (qs, k, okq, x, pos, sc) in SAMPLE.items():
        u = bounds(c, li, qs, k, sc); rd = select(c, eps, u, x, okq[None], pos); n = okq.sum(-1).float()
        nread = rd.any(0).sum(-1).float(); rd_b += (n * sb + nread * 1024).mean().item(); tot_b += (n * 1024).mean().item()
        p = torch.softmax(x, -1); l = (p * (~rd)).sum(-1); lost += l.mean().item(); lmax = max(lmax, l.max().item())
    return rd_b / tot_b, lost / len(SAMPLE), lmax
ROT, DS, BS, FS, WS, KS, PS, PBS = ["none", "pca", "had", "rand"], [4, 8, 16, 24, 32, 48, 64, 96, 128, 256], [1, 2, 3, 4, 8, 16], [0, 1, 4], [0, 8, 16, 32, 64], ["norm", "page"], [4, 8, 16, 32, 64, 128], [2, 3, 4, 8, 16]
GENES = [ROT, [0, 1], DS, BS, FS, WS, KS, PS, PBS]
def rcfg(): return tuple(random.choice(g_) for g_ in GENES)
def mutate(c):
    c = list(c); i = random.randrange(len(GENES)); c[i] = random.choice(GENES[i]); return tuple(c)
def text(c):
    rot, white, d, b, Fw, W, kind, P, pb = c
    core = f"pages of {P}, min/max of every number at {pb} bits" if kind == "page" else f"first {min(d, HD)} numbers at {b} bits + length of the rest"
    return f"{rot}{' + rescale' if white else ''}, {core} ({sketch_bytes(c):.1f} bytes per key); always read first {Fw} + last {W} words"
say(f"certified picker: sample {len(SAMPLE)} (layer, window) pairs x 4 heads x {NQ} words; {T}-word windows")
WIN = {}
for eps in EPSS:
    CACHE = {}
    def fit(c):
        if c not in CACHE: CACHE[c] = evaluate(c, eps)
        return CACHE[c]
    seeds = [("pca", 0, 16, 4, 1, 16, "norm", 16, 8), ("none", 0, 16, 4, 1, 16, "page", 16, 8), ("pca", 0, 16, 4, 1, 16, "page", 32, 4), ("had", 0, 16, 4, 1, 32, "page", 8, 8), ("none", 0, 16, 4, 0, 0, "page", 64, 8)]
    pop = [(fit(c)[0], c) for c in seeds]
    while len(pop) < 40: c = rcfg(); pop.append((fit(c)[0], c))
    best = min(pop); t0 = time.time(); say(f"  EPS {eps}: start, best reads {100 * best[0]:.1f}% of the bytes   {text(best[1])}")
    while time.time() - t0 < MINUTES * 60:
        ch = mutate(min(random.sample(pop, 5))[1]); f = fit(ch)[0]; pop.append((f, ch)); pop.pop(0)
        if f < best[0] - 1e-4: best = (f, ch); fr, lo, lm = fit(ch); say(f"  EPS {eps}: after {len(CACHE)} sketches ({(time.time() - t0) / 60:.1f} min): reads {100 * fr:.1f}% of the bytes, lost attention mean {lo:.4f} worst {lm:.4f}   {text(ch)}")
    WIN[eps] = best[1]; fr, lo, lm = fit(best[1])
    say(f"BEST EPS {eps} ({len(CACHE)} sketches): reads {100 * fr:.1f}% of the bytes ({1 / fr:.1f}x less);  lost attention mean {lo:.4f}, worst {lm:.4f} (guarantee {eps})   {text(best[1])}")
@torch.no_grad()
def ppl():
    t = 0
    for i in range(NVAL):
        h = model.model(va[i:i + 1], use_cache=False).last_hidden_state[0]
        for a in range(0, T - 1, CHUNK): lg = model.lm_head(h[a:min(a + CHUNK, T - 1)]); t += F.cross_entropy(lg, va[i, a + 1:min(a + CHUNK, T - 1) + 1], reduction="sum").item()
    return math.exp(t / (NVAL * (T - 1)))
MODE["pick"] = None; say(f"RESULT Gemma as it is ({T}-word windows): {ppl():.2f} choices per token")
for eps in EPSS:
    for k_ in STAT: STAT[k_] = 0.0
    MODE["pick"] = (WIN[eps], eps); p_ = ppl(); n = max(STAT["n"], 1)
    say(f"RESULT certified picker EPS {eps}: {p_:.2f} choices per token;  reads {STAT['read'] / n:.0f} of {STAT['pos'] / n:.0f} positions on average;  lost attention mean {STAT['lost'] / n:.4f}, worst {STAT['lostmax']:.4f} (proof says <= {eps})   {text(WIN[eps])}")
say("DONE")
