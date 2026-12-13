"""One-layer test: can a wave layer learn to do what one Gemma layer does, with less work?

Gemma is run over text and the stream going into and out of one layer is recorded. A wave layer (strings, binding, a gated
mixing step; optionally with only the TOPK strongest channels active) is trained to produce the same change to the stream.
It is then put in Gemma in place of that layer and the whole model is scored on unseen text, next to Gemma as it is and
Gemma with that layer simply removed.

Usage: python3 distill1.py <model folder> <validation parquet> <train parquet>
Environment: LAYER (default 8)  K (channels, 192)  TOPK (active channels, 0 = all)  NL (wave layers, 1)  SELECT (1 = word-steered strings)
             NTRAIN (windows of 512 tokens, 600)  NVAL (24)  STEPS (1500)  BATCH (8)  LR (0.002)  THREADS (4)
"""
import sys, os, math, time, torch, torch.nn as nn, torch.nn.functional as F, pyarrow.parquet as pq
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import wavelib
from transformers import AutoTokenizer, AutoModelForCausalLM
E = lambda k, d: type(d)(os.environ.get(k, d))
LAYER, K, TOPK, NL, SELECT = E("LAYER", 8), E("K", 192), E("TOPK", 0), E("NL", 1), E("SELECT", 1)
NTRAIN, NVAL, STEPS, BATCH, LR, T = E("NTRAIN", 600), E("NVAL", 24), E("STEPS", 1500), E("BATCH", 8), E("LR", 0.002), 512
torch.set_num_threads(E("THREADS", 4)); torch.manual_seed(0)
mdir, valp, trainp = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval(); cfg = model.config; D = cfg.hidden_size
def say(*a): print(*a, flush=True)

def windows(path, n):
    rows = pq.ParquetFile(path).read_row_group(0, columns=["text"]).column(0).to_pylist(); ids = []; i = 0
    while len(ids) < n * (T - 1) and i < len(rows): ids += tok("".join(rows[i:i + 2000]), add_special_tokens=False).input_ids; i += 2000
    ids = torch.tensor(ids); return torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), ids[j * (T - 1):(j + 1) * (T - 1)]]) for j in range(min(n, len(ids) // (T - 1)))])

@torch.no_grad()
def record(ids):
    xs, ys = [], []
    for i in range(0, len(ids), 8):
        hs = model(ids[i:i + 8], output_hidden_states=True).hidden_states; xs.append(hs[LAYER].clone()); ys.append((hs[LAYER + 1] - hs[LAYER]).clone())
    return torch.cat(xs), torch.cat(ys)

class Student(nn.Module):
    def __init__(s):
        super().__init__(); s.inp = nn.Linear(D, 2 * K); s.layers = nn.ModuleList([wavelib.WaveLayer2(K, bool(SELECT)) for _ in range(NL)]); s.out = nn.Linear(2 * K, D)
    def forward(s, x):
        x = x / torch.sqrt((x ** 2).mean(-1, keepdim=True) + 1e-6); z = wavelib.norm(torch.view_as_complex(s.inp(x).view(*x.shape[:-1], K, 2).contiguous()))
        for l in s.layers: z = l(z)
        return s.out(torch.view_as_real(z).flatten(-2))

t0 = time.time(); tr = windows(trainp, NTRAIN); va = windows(valp, NVAL); say(f"layer {LAYER}: {len(tr)} training windows, {len(va)} held-out windows of {T} tokens")
X, Y = record(tr); XV, YV = record(va); ystd = Y.std().item(); say(f"recorded in {time.time() - t0:.0f} s; the layer changes the stream by {ystd:.2f} (stream itself {X.std().item():.2f})")
wavelib.TOPK = TOPK; st = Student(); nw = sum(p.numel() * (2 if p.is_complex() else 1) for p in st.parameters())
gw = sum(p.numel() for p in model.model.layers[LAYER].parameters()); say(f"student: {K} channels, {TOPK or K} active, {NL} wave layer(s), {nw / 1e6:.2f}M numbers (the Gemma layer has {gw / 1e6:.2f}M)")
opt = torch.optim.Adam(st.parameters(), lr=LR); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.1)
def heldout():
    with torch.no_grad(): return sum(F.mse_loss(st(XV[i:i + 8]), YV[i:i + 8] / ystd, reduction="sum").item() for i in range(0, len(XV), 8)) / (YV / ystd).pow(2).sum().item()
t0 = time.time()
for step in range(STEPS):
    idx = torch.randint(0, len(X), (BATCH,)); loss = F.mse_loss(st(X[idx]), Y[idx] / ystd); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(st.parameters(), 1.0); opt.step(); sched.step()
    if step % 100 == 0 or step == STEPS - 1: say(f"step {step}: part of the layer's change still missed: train {loss.item() / (Y[idx] / ystd).pow(2).mean().item():.3f}, held-out {heldout():.3f}  ({time.time() - t0:.0f} s)")

# put the student in Gemma in place of the layer and score the whole model
MODE = "exact"
def hook(mod, args, kwargs, out):
    if MODE == "exact": return out
    h = args[0] if args else kwargs["hidden_states"]; new = h if MODE == "skip" else h + st(h) * ystd
    return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
model.model.layers[LAYER].register_forward_hook(hook, with_kwargs=True)
@torch.no_grad()
def score():
    tot = 0
    for i in range(0, len(va), 8): lg = model(va[i:i + 8]).logits; tot += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), va[i:i + 8][:, 1:].reshape(-1), reduction="sum").item()
    return math.exp(tot / (len(va) * (T - 1)))
res = {}
for MODE in ("exact", "student", "skip"): res[MODE] = score(); say(f"Gemma with layer {LAYER} {'as it is' if MODE == 'exact' else 'replaced by the wave layer' if MODE == 'student' else 'removed'}: {res[MODE]:.2f} choices per token")
say(f"RESULT layer={LAYER} K={K} TOPK={TOPK} NL={NL} numbers={nw} missed={heldout():.3f} exact={res['exact']:.2f} student={res['student']:.2f} skip={res['skip']:.2f}")
