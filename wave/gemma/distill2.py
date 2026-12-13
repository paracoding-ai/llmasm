"""One-layer test, second version: more text, and an optional pair memory (combine, pile up, take apart).

Pair memory (MEM): at every word the layer writes a key bound with a value (channel by channel, the key a pure turn) into
a pile that fades; it reads by unbinding the pile with the current word's own key (the mirror-image turn). This is the
fixed-size counterpart of attention's stored history. Each setting in MEMS is trained on the same recorded text.
MEMS values add up: 1 = pair memory, 2 = sharpening on what the memory returns (strong channels are boosted, weak ones
pushed down, by a learned power of their strength), 4 = coupled oscillators (each channel's angle is pulled toward what
the other channels are doing, twice, with strengths left alone), 8 = laser-style competition on what the memory returns
(channels in groups of 8 share a fixed amount of energy; the stronger ones take it from the weaker, by a learned amount),
16 = interference read (the pile and the current key are overlapped and only the brightness, in step or out of step, is
kept, in place of unbinding).

One-layer test: can a wave layer learn to do what one Gemma layer does, with less work?

Gemma is run over text and the stream going into and out of one layer is recorded. A wave layer (strings, binding, a gated
mixing step; optionally with only the TOPK strongest channels active) is trained to produce the same change to the stream.
It is then put in Gemma in place of that layer and the whole model is scored on unseen text, next to Gemma as it is and
Gemma with that layer simply removed.

Usage: python3 distill1.py <model folder> <validation parquet> <train parquet>
Environment: LAYER (default 8)  K (channels, 192)  TOPK (active channels, 0 = all)  NL (wave layers, 1)  SELECT (1 = word-steered strings)
             MEMS (pair memory settings to run in turn, "0,1")  NTRAIN (windows of 512 tokens, 600)  NVAL (24)  STEPS (1500)  BATCH (8)  LR (0.002)  THREADS (4)
"""
import sys, os, math, time, torch, torch.nn as nn, torch.nn.functional as F, pyarrow.parquet as pq
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
import wavelib
from transformers import AutoTokenizer, AutoModelForCausalLM
E = lambda k, d: type(d)(os.environ.get(k, d))
LAYER, K, TOPK, NL, SELECT = E("LAYER", 8), E("K", 192), E("TOPK", 0), E("NL", 1), E("SELECT", 1)
NTRAIN, NVAL, STEPS, BATCH, LR, T = E("NTRAIN", 600), E("NVAL", 24), E("STEPS", 2000), E("BATCH", 8), E("LR", 0.002), 512
MEMS = [int(v) for v in E("MEMS", "0,1,3,4").split(",")]; MEM = 0
torch.set_num_threads(E("THREADS", 4)); torch.manual_seed(0)
mdir, valp, trainp = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval(); cfg = model.config; D = cfg.hidden_size
def say(*a): print(*a, flush=True)

def windows(path, n):
    rows = pq.read_table(path, columns=["text"]).column(0).to_pylist(); ids = []; i = 0
    while len(ids) < n * (T - 1) and i < len(rows): ids += tok("".join(rows[i:i + 2000]), add_special_tokens=False).input_ids; i += 2000
    ids = torch.tensor(ids); return torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), ids[j * (T - 1):(j + 1) * (T - 1)]]) for j in range(min(n, len(ids) // (T - 1)))])

@torch.no_grad()
def record(ids):
    xs, ys = [], []
    for i in range(0, len(ids), 8):
        hs = model(ids[i:i + 8], output_hidden_states=True).hidden_states; xs.append(hs[LAYER].clone()); ys.append((hs[LAYER + 1] - hs[LAYER]).clone())
    return torch.cat(xs), torch.cat(ys)

def turn(z): return z / torch.sqrt(z.real ** 2 + z.imag ** 2 + 1e-8)          # keep the angle, drop the strength
class Pile(nn.Module):
    """A fading, turning running sum per channel, one step per word: c = lam * c + x"""
    def __init__(s):
        super().__init__(); s.decay = nn.Parameter(torch.linspace(0.0, 5.0, K)); s.freq = nn.Parameter(torch.zeros(K))
    def forward(s, x):
        lam = torch.polar(torch.sigmoid(s.decay), s.freq); c = torch.zeros_like(x[:, 0]); out = []
        for t in range(x.shape[1]): c = lam * c + x[:, t]; out.append(c)
        return torch.stack(out, 1)

class PairMemory(nn.Module):
    def __init__(s):
        super().__init__(); s.Wk, s.Wv, s.Wq, s.Wo = (wavelib.cplx(K, K, scale=K ** -0.5) for _ in range(4)); s.pile = Pile(); s.p = nn.Parameter(torch.tensor(1.0)); s.tau = nn.Parameter(torch.tensor(0.5))
    def forward(s, x):
        pile = s.pile(turn(x @ s.Wk) * (x @ s.Wv))                              # bind key with value, add to the fading pile
        r = wavelib.norm(pile * turn(x @ s.Wq).conj())                          # unbind with the current word's key
        if MEM & 16: r = torch.complex(r.real, torch.zeros_like(r.real))         # interference: keep only how far in step pile and key are (bright or dark)
        if MEM & 8:                                                              # competition: within each group of 8 the strong take energy from the weak
            a = torch.log(r.real ** 2 + r.imag ** 2 + 1e-8).view(*r.shape[:-1], K // 8, 8); r = wavelib.norm(r * (8 * torch.softmax(s.tau * a, -1)).flatten(-2))
        if MEM & 2: r = wavelib.norm(r * torch.sqrt(r.real ** 2 + r.imag ** 2 + 1e-8) ** s.p)        # sharpening: a little stronger becomes a lot stronger
        return r @ s.Wo

class Couple(nn.Module):
    """Oscillators that nudge each other: every channel's angle is pulled toward the combined push of the others."""
    def __init__(s):
        super().__init__(); s.C = wavelib.cplx(K, K, scale=0.1 * K ** -0.5); s.g = nn.Parameter(torch.tensor(0.5))
    def forward(s, z):
        a = torch.sqrt(z.real ** 2 + z.imag ** 2 + 1e-8)
        for _ in range(2): z = turn(z + s.g * (z @ s.C)) * a                    # the angle moves, the strength stays
        return z

class Student(nn.Module):
    def __init__(s):
        super().__init__(); s.inp = nn.Linear(D, 2 * K); s.layers = nn.ModuleList([wavelib.WaveLayer2(K, bool(SELECT)) for _ in range(NL)]); s.out = nn.Linear(2 * K, D)
        s.mems = nn.ModuleList([PairMemory() for _ in range(NL)]) if MEM & 1 else None; s.cpl = nn.ModuleList([Couple() for _ in range(NL)]) if MEM & 4 else None
    def forward(s, x):
        x = x / torch.sqrt((x ** 2).mean(-1, keepdim=True) + 1e-6); z = wavelib.norm(torch.view_as_complex(s.inp(x).view(*x.shape[:-1], K, 2).contiguous()))
        for i, l in enumerate(s.layers):
            z = l(z)
            if s.cpl is not None: z = s.cpl[i](z)
            if s.mems is not None: z = wavelib.norm(z + s.mems[i](z))
        return s.out(torch.view_as_real(z).flatten(-2))

t0 = time.time(); tr = windows(trainp, NTRAIN); va = windows(valp, NVAL); say(f"layer {LAYER}: {len(tr)} training windows, {len(va)} held-out windows of {T} tokens")
X, Y = record(tr); XV, YV = record(va); ystd = Y.std().item(); say(f"recorded in {time.time() - t0:.0f} s; the layer changes the stream by {ystd:.2f} (stream itself {X.std().item():.2f})")
MODE = "exact"
def hook(mod, args, kwargs, out):
    if MODE == "exact": return out
    h = args[0] if args else kwargs["hidden_states"]; new = h if MODE == "skip" else h + st(h) * ystd
    return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
@torch.no_grad()
def score():
    tot = 0
    for i in range(0, len(va), 8): lg = model(va[i:i + 8]).logits; tot += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), va[i:i + 8][:, 1:].reshape(-1), reduction="sum").item()
    return math.exp(tot / (len(va) * (T - 1)))
model.model.layers[LAYER].register_forward_hook(hook, with_kwargs=True)
st = None
for MEM in MEMS:
    MODE = 'exact'
    wavelib.TOPK = TOPK; torch.manual_seed(0); st = Student(); nw = sum(p.numel() * (2 if p.is_complex() else 1) for p in st.parameters())
    gw = sum(p.numel() for p in model.model.layers[LAYER].parameters()); say(f"student ({'plain' if not MEM else ' + '.join(n for b, n in ((1, 'pair memory'), (2, 'sharpening'), (4, 'coupled oscillators'), (8, 'competition'), (16, 'interference read')) if MEM & b)}): {K} channels, {TOPK or K} active, {NL} wave layer(s), {nw / 1e6:.2f}M numbers (the Gemma layer has {gw / 1e6:.2f}M)")
    opt = torch.optim.Adam(st.parameters(), lr=LR); sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=STEPS, pct_start=0.1)
    def heldout():
        with torch.no_grad(): return sum(F.mse_loss(st(XV[i:i + 8]), YV[i:i + 8] / ystd, reduction="sum").item() for i in range(0, len(XV), 8)) / (YV / ystd).pow(2).sum().item()
    t0 = time.time()
    for step in range(STEPS):
        idx = torch.randint(0, len(X), (BATCH,)); loss = F.mse_loss(st(X[idx]), Y[idx] / ystd); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(st.parameters(), 1.0); opt.step(); sched.step()
        if step % 100 == 0 or step == STEPS - 1: say(f"step {step}: part of the layer's change still missed: train {loss.item() / (Y[idx] / ystd).pow(2).mean().item():.3f}, held-out {heldout():.3f}  ({time.time() - t0:.0f} s)")

    res = {}
    for MODE in ("exact", "student", "skip"): res[MODE] = score(); say(f"Gemma with layer {LAYER} {'as it is' if MODE == 'exact' else 'replaced by the wave layer' if MODE == 'student' else 'removed'}: {res[MODE]:.2f} choices per token")
    say(f"RESULT mem={MEM} layer={LAYER} K={K} TOPK={TOPK} NL={NL} numbers={nw} missed={heldout():.3f} exact={res['exact']:.2f} student={res['student']:.2f} skip={res['skip']:.2f}")
