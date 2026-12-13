"""AutoML-Zero for weight compression: evolve the whole compression pipeline, score it on what the layer outputs.

A codec is a pipeline of steps, each optional and evolved with its settings:
  rotate the input side (block Hadamard with random signs: free; or the main directions of the layer's input: stored, priced)
  rescale columns by how big their inputs are (activation-aware), split off a low-rank part (stored at 8 bits, priced),
  keep the largest few weights exactly (priced: 48 bits each), then quantise the rest: uniform or a learned level table,
  b bits, per group of g weights with a 16-bit scale, plain rounding or error-feedback rounding (GPTQ-style, using the
  layer's input statistics); or vector quantisation (d weights per code, a learned codebook, priced).
Score = error of the layer's OUTPUT on real inputs, tr(dW H dW^T) / tr(W H W^T), with H from Gemma 3 270M on real text,
over sample matrices, at a budget of bits per weight (everything stored counts).  Winners per budget are then applied to
every layer matrix of the model and Gemma is scored (choices per token).  Weight tables (word table) are left as they are.
Usage: python3 codec_search.py <model folder> <train parquet> <validation parquet>
Environment: BUDGETS ("0,3,2"; 0 = the fewest bits with the output error of today's 4-bit format)  MINUTES (8 per budget)  NCAL (16)  NVAL (16)  THREADS (4)  SEED (1)
"""
import sys, os, math, time, random, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
E_ = os.environ.get; BUDGETS = [float(b) for b in E_("BUDGETS", "0,3,2").split(",")]; MINUTES, NCAL, NVAL, T = float(E_("MINUTES", "8")), int(E_("NCAL", "16")), int(E_("NVAL", "16")), 512
torch.set_num_threads(int(E_("THREADS", "4"))); random.seed(int(E_("SEED", "1"))); torch.manual_seed(1)
def say(*a): print(*a, flush=True)
mdir, trainp, valp = sys.argv[1:4]; tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32).eval(); cfg = model.config
def windows(path, n):
    rows = pq.read_table(path, columns=["text"]).column(0).to_pylist(); ids = []; i = 0
    while len(ids) < n * (T - 1) and i < len(rows): ids += tok("".join(rows[i:i + 2000]), add_special_tokens=False).input_ids; i += 2000
    return torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), torch.tensor(ids[j * (T - 1):(j + 1) * (T - 1)])]) for j in range(n)])
cal, va = windows(trainp, NCAL), windows(valp, NVAL)
NAMES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
LIN = {}; HS = {}
for li, layer in enumerate(model.model.layers):
    for nm in NAMES:
        mod = layer.get_submodule(nm); LIN[(li, nm)] = mod
        def hook(m, a, out, key=(li, nm)):
            x = a[0].reshape(-1, a[0].shape[-1]).double(); HS[key] = HS.get(key, 0) + x.T @ x
        mod.register_forward_hook(hook)
with torch.no_grad():
    for i in range(0, NCAL, 4): model.model(cal[i:i + 4], use_cache=False)
for m in LIN.values(): m._forward_hooks.clear()
HS = {k: (v / (NCAL * T)).float() for k, v in HS.items()}
W0 = {k: m.weight.detach().clone() for k, m in LIN.items()}
SHARE = {nm: sum(W0[(0, n2)].shape[0] for n2 in NAMES if W0[(0, n2)].shape[1] == W0[(0, nm)].shape[1]) for nm in NAMES}   # rows sharing one input rotation
SAMPLE = [(3, "self_attn.q_proj"), (15, "self_attn.q_proj"), (3, "mlp.gate_proj"), (15, "mlp.gate_proj"), (9, "self_attn.o_proj"), (9, "mlp.down_proj")]
def bhad(n, bs=64):
    g = torch.Generator().manual_seed(11); Hm = torch.ones(1, 1)
    while Hm.shape[0] < bs: Hm = torch.cat([torch.cat([Hm, Hm], 1), torch.cat([Hm, -Hm], 1)], 0)
    R = torch.block_diag(*[Hm / math.sqrt(bs)] * (n // bs)); s = torch.randint(0, 2, (n,), generator=g).float() * 2 - 1; return R * s[:, None]
ROT = {}
def nearest(x, lv):
    """index of the nearest level (levels sorted), without an n x k table"""
    mid = (lv[1:] + lv[:-1]) / 2; return torch.bucketize(x.contiguous(), mid)
def lloyd(x, k, it=12):
    x = x[torch.randperm(len(x))[:200000]]; q = torch.quantile(x, torch.linspace(0.5 / k, 1 - 0.5 / k, k)).sort().values
    for _ in range(it):
        idx = nearest(x, q); cnt = torch.bincount(idx, minlength=k).float(); sm = torch.zeros(k).index_add_(0, idx, x)
        q = torch.where(cnt > 0, sm / cnt.clamp_min(1), q).sort().values
    return q
def levels(kind, b, wn):
    k = 2 ** b
    if kind == "uniform": return torch.linspace(-1, 1, k) if b > 1 else torch.tensor([-0.5, 0.5])
    return lloyd(wn.flatten(), k)
def quant_groups(W, H, b, g, kind, gptq, lv_cache):
    out, n = W.shape; g = n if g == 0 else g
    def scl(block): return block.abs().amax(1, keepdim=True).clamp_min(1e-9)
    if kind == "nonuniform":
        wn = torch.cat([W[:, i:i + g] / scl(W[:, i:i + g]) for i in range(0, n, g)], 1); lv = levels(kind, b, wn)
    else: lv = levels(kind, b, None)
    if not gptq:
        Q = torch.empty_like(W)
        for i in range(0, n, g): s = scl(W[:, i:i + g]); blk = W[:, i:i + g] / s; Q[:, i:i + g] = lv[nearest(blk, lv)] * s
        return Q
    W = W.clone(); Hd = H + 0.01 * H.diagonal().mean() * torch.eye(n)
    Hi = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(Hd)), upper=True); Q = torch.empty_like(W); B = 128; s = None
    for i1 in range(0, n, B):
        i2 = min(i1 + B, n); W1 = W[:, i1:i2].clone(); E1 = torch.empty_like(W1); Hi1 = Hi[i1:i2, i1:i2]
        for i in range(i2 - i1):
            if (i1 + i) % g == 0: s = scl(W1[:, i:i + g]) if i + g <= i2 - i1 else scl(torch.cat([W1[:, i:], W[:, i2:i1 + i + g]], 1))
            w = W1[:, i]; qq = lv[nearest(w / s[:, 0], lv)] * s[:, 0]; Q[:, i1 + i] = qq
            e = (w - qq) / Hi1[i, i]; W1[:, i:] -= e[:, None] * Hi1[i, i:][None]; E1[:, i] = e
        W[:, i2:] -= E1 @ Hi[i1:i2, i2:]
    return Q
def assign(X, C):
    return torch.cat([torch.cdist(X[i:i + 32768], C).argmin(1) for i in range(0, len(X), 32768)])
def vq(W, d, kbits):
    out, n = W.shape; s = W.abs().amax(1, keepdim=True).clamp_min(1e-9); X = (W / s).reshape(-1, d); K = min(2 ** kbits, 1024)
    Xs = X[torch.randperm(len(X))[:100000]]; C = Xs[torch.randperm(len(Xs))[:K]].clone()
    for _ in range(8):
        idx = assign(Xs, C); C = torch.zeros_like(C).index_add_(0, idx, Xs) / torch.bincount(idx, minlength=K).clamp_min(1)[:, None]
    idx = assign(X, C); return (C[idx].reshape(out, n)) * s, math.log2(K) / d + (K * d * 16 + out * 16) / (out * n)
def encode(c, key):
    """-> (decoded weight, bits per weight)"""
    rot, alpha, rank, outl, kind, b, g, gptq, vqd = c; W = W0[key].clone(); H = HS[key].clone(); out, n = W.shape; bits = 0.0
    R = None
    if rot == "had": R = ROT.setdefault(("had", n), bhad(n))
    elif rot == "pca": R = ROT.setdefault(("pca", key[0], n, key[1][:4]), torch.linalg.eigh(H.double())[1].float()); bits += 8 * n / SHARE[key[1]]
    if R is not None: W = W @ R; H = R.T @ H @ R
    sc = H.diagonal().clamp_min(1e-12) ** alpha if alpha > 0 else None
    if sc is not None: sc = sc / sc.mean(); W = W * sc; H = H / sc[:, None] / sc[None]
    L = 0
    if rank > 0:
        U, S, V = torch.linalg.svd(W, full_matrices=False); L = (U[:, :rank] * S[:rank]) @ V[:rank]; W = W - L; bits += 8 * rank * (out + n) / (out * n)
    keep = None
    if outl > 0:
        imp = W.abs() * H.diagonal().sqrt()[None]; k = max(1, int(outl * W.numel())); th = imp.flatten().topk(k).values[-1]; keep = imp >= th; Wk = W * keep; W = W * ~keep; bits += 48 * keep.sum().item() / (out * n)
    if vqd > 0: Q, bq = vq(W, vqd, int(b * vqd)); bits += bq
    else: Q = quant_groups(W, H, b, g, kind, gptq, None); bits += b + 16 / (g if g else n)
    if keep is not None: Q = Q * ~keep + Wk
    Q = Q + L
    if sc is not None: Q = Q / sc
    if R is not None: Q = Q @ R.T
    return Q, bits
def err(key, Q): d = (Q - W0[key]); H = HS[key]; return ((d @ H) * d).sum().item() / ((W0[key] @ H) * W0[key]).sum().item()
def score(c, keys=SAMPLE):
    e = bt = 0
    for k in keys: Q, b = encode(c, k); e += err(k, Q); bt += b * W0[k].numel()
    return e / len(keys), bt / sum(W0[k].numel() for k in keys)
GENES = [["none", "had", "pca"], [0, 0.25, 0.5, 0.75], [0, 4, 8, 16, 32, 64], [0, 0.001, 0.005, 0.01], ["uniform", "nonuniform"], [1, 2, 3, 4, 5, 6, 8], [16, 32, 64, 128, 0], [0, 1], [0, 0, 0, 2, 4, 8]]
def rnd(): return tuple(random.choice(gn) for gn in GENES)
def mut(c): c = list(c); i = random.randrange(len(GENES)); c[i] = random.choice(GENES[i]); return tuple(c)
def text(c):
    rot, alpha, rank, outl, kind, b, g, gptq, vqd = c; parts = [f"rotate:{rot}" if rot != "none" else "", f"rescale^{alpha}" if alpha else "", f"low-rank {rank}" if rank else "", f"keep {100 * outl:.1f}% exact" if outl else ""]
    q = f"vector codes {vqd} weights x {int(b * vqd)} bits" if vqd else f"{kind} {b}-bit, groups of {g or 'a row'}, {'error-feedback' if gptq else 'plain'} rounding"
    return ", ".join(p for p in parts if p) + (", " if any(parts) else "") + q
Q40 = ("none", 0, 0, 0, "uniform", 4, 32, 0, 0)
e, b = score(Q40); E40 = e; say(f"sample: {len(SAMPLE)} matrices of Gemma 3 270M; output error is relative (0.01 = 1%)")
say(f"BASE today's 4-bit format (uniform 4-bit, groups of 32, plain rounding): {b:.2f} bits per weight, output error {e:.4f}")
WIN = {}
for B in BUDGETS:
    seen = {}
    def fit(c):
        if c not in seen:
            try: e, b = score(c); seen[c] = ((b if e <= E40 else 100 + e / E40) if B == 0 else (e if b <= B else 1e3 + b), e, b)
            except Exception as ex: seen[c] = (1e9, 1e9, 99)
        return seen[c][0]
    pop = []
    for c in [Q40, ("had", 0.5, 0, 0, "nonuniform", max(1, int(B) - 1), 64, 1, 0), ("pca", 0.5, 0, 0, "uniform", max(1, int(B)), 128, 1, 0), ("had", 0, 0, 0, "uniform", 2, 0, 0, 4)]: pop.append((fit(c), c))
    while len(pop) < 24: c = rnd(); pop.append((fit(c), c))
    best = min(pop); t0 = time.time()
    while time.time() - t0 < MINUTES * 60:
        ch = mut(min(random.sample(pop, 4))[1]); f = fit(ch); pop.append((f, ch)); pop.pop(0)
        if f < best[0]: best = (f, ch); say(f"  {'same quality as 4-bit' if B == 0 else f'budget {B} bits'}: after {len(seen)} codecs ({(time.time() - t0) / 60:.1f} min): output error {seen[ch][1]:.4f} at {seen[ch][2]:.2f} bits   {text(ch)}")
    WIN[B] = best[1]; f, e, b = seen[best[1]]; say(f"BEST {'same quality as 4-bit, fewest bits' if B == 0 else f'budget {B}'} ({len(seen)} codecs): output error {e:.4f} at {b:.2f} bits per weight   {text(best[1])}")
@torch.no_grad()
def ppl():
    t = 0
    for i in range(0, NVAL, 4): lg = model(va[i:i + 4], use_cache=False).logits; t += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), va[i:i + 4][:, 1:].reshape(-1), reduction="sum").item()
    return math.exp(t / (NVAL * (T - 1)))
say(f"RESULT Gemma 3 270M as it is: {ppl():.2f} choices per token")
for name, c in [("today's 4-bit format", Q40)] + [("fewest bits at 4-bit quality" if B == 0 else f"best at {B} bits", WIN[B]) for B in BUDGETS]:
    tb = tn = 0
    for k, m in LIN.items(): Q, b = encode(c, k); m.weight.data.copy_(Q); tb += b * Q.numel(); tn += Q.numel()
    say(f"RESULT {name}: every layer matrix at {tb / tn:.2f} bits per weight ({4.5 / (tb / tn):.1f}x smaller than 4.5): {ppl():.2f} choices per token   {text(c)}")
    for k, m in LIN.items(): m.weight.data.copy_(W0[k])
say("DONE")
