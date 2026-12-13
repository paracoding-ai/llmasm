"""n-gram neurons for the wave model: neurons that are looked up, not multiplied.

A trained wave model is frozen. A memory text is read once and, for every position, the WAVE OF THE NEXT WORD is added into
tables at the spots given by keys of the context (recording, not training):
  exact keys   the last 1, 2 and 3 words (hashed)                        -- classic n-grams, but what is stored is a pile of waves
  soft key     a fingerprint of the context wave (signs of 23 fixed mixes) -- contexts that ring alike share a spot
When the model then reads other text, each key fetches its pile; a small learned "reader" (one mix per key, a trust gate
from how much is in the pile, and a bind with the context) adds it to the context wave before the word is chosen.
Only the reader is trained. Variants: exact keys, soft key, both. Scored on held-out text against the frozen model.

Usage: THREADS=4 python3 ngneuron.py <data folder> <model.pt> <memory text>     (model settings in the environment, as for train.py)
Environment: NMEM (words of memory text, 25000000)  RSTEPS (reader training steps, 1500)  VARIANTS ("exact,soft,both")
"""
import sys, os, math, time, json, torch, torch.nn as nn, torch.nn.functional as F
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here)
data, mpath, mempath = sys.argv[1:4]; sys.argv = [sys.argv[0], data]
import train as TR, wavelib
E = os.environ.get; NMEM, RSTEPS, VARIANTS = int(E("NMEM", "25000000")), int(E("RSTEPS", "1500")), E("VARIANTS", "exact,soft,both").split(",")
model, K, T, B = TR.model, TR.K, TR.T, TR.B; model.load_state_dict(torch.load(mpath)["state"]); model.eval()
for p in model.parameters(): p.requires_grad_(False)
def say(*a): print(*a, flush=True)
def loss_h(h, y):          # the model's own way of scoring the next word from a context wave (copied from train.Model.forward)
    n = TR.NOTE[TR.OUT]; ch = model.ch[TR.OUT]; u, inv = torch.unique(y, return_inverse=True); N = y.shape[0]
    pl = ch.placed(n.tab[u], n.n_in[u]); prefix = torch.cumsum(pl, 1) - pl; counts = n.n_out[y]; r = torch.repeat_interleave(torch.arange(N), counts)
    p = torch.arange(r.shape[0]) - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
    return F.cross_entropy(model.walk.scores(h[r], prefix[inv[r], p], p, ch.C, model.temp), n.tab[y[r], p], reduction="sum") / N
@torch.no_grad()
def context(x):            # frozen model: context wave at every position
    u, inv = torch.unique(x, return_inverse=True); return model.body(model.waves(u)[inv]).reshape(-1, K)
SIZES = [1 << 15, 1 << 22, 1 << 23, 1 << 22]; NAMES = ["last word", "last 2 words", "last 3 words", "wave fingerprint"]
g = torch.Generator().manual_seed(7); PLANES = torch.randn(2 * K, 23, generator=g); POW = (1 << torch.arange(23))[None, :]
def keys(x, h):
    a = x.reshape(-1); Bn, Tn = x.shape; b = torch.cat([torch.zeros(Bn, 1, dtype=torch.long), x[:, :-1]], 1).reshape(-1); c = torch.cat([torch.zeros(Bn, 2, dtype=torch.long), x[:, :-2]], 1).reshape(-1)
    k1 = a % SIZES[0]; k2 = ((a * 73856093) ^ (b * 19349663)) % SIZES[1]; k3 = ((a * 73856093) ^ (b * 19349663) ^ (c * 83492791)) % SIZES[2]
    bits = (torch.view_as_real(h).flatten(-2) @ PLANES > 0).long(); ks = (bits * POW).sum(1) % SIZES[3]
    return [k1, k2, k3, ks]
SUM = [torch.zeros(s, K, dtype=torch.cfloat) for s in SIZES]; CNT = [torch.zeros(s) for s in SIZES]
t0 = time.time(); words = open(mempath, encoding="utf-8").read().replace("\n", " <eos> ").split()[:NMEM]; mem = torch.tensor([TR.lut.get(w, 0) for w in words]); del words
nb = (len(mem) - 1) // (64 * T)
with torch.no_grad():
    for i in range(nb):
        x = mem[i * 64 * T:(i + 1) * 64 * T].reshape(64, T); y = mem[i * 64 * T + 1:(i + 1) * 64 * T + 1]; h = context(x); u, inv = torch.unique(y, return_inverse=True); v = model.waves(u)[inv]
        for j, k in enumerate(keys(x, h)): SUM[j].index_add_(0, k, v); CNT[j].index_add_(0, k, torch.ones(len(k)))
        if i % 200 == 0: say(f"recording: {i * 64 * T / 1e6:.1f}M words of {nb * 64 * T / 1e6:.1f}M  ({time.time() - t0:.0f} s)")
for j in range(4): say(f"{NAMES[j]}: {int((CNT[j] > 0).sum()):,} of {SIZES[j]:,} spots filled")
def fetch(x, h): ks = keys(x, h); return [wavelib.norm(SUM[j][k]) for j, k in enumerate(ks)], [torch.log1p(CNT[j][k]) for j, k in enumerate(ks)]
class Reader(nn.Module):
    def __init__(s, use):
        super().__init__(); s.use = use; s.R = nn.ParameterList([wavelib.cplx(K, K, scale=K ** -0.5) for _ in use]); s.a = nn.Parameter(torch.ones(len(use))); s.b = nn.Parameter(torch.full((len(use),), -1.0)); s.bind = wavelib.Bind(K)
    def forward(s, h, rs, cs):
        z = sum(torch.sigmoid(s.a[i] * cs[j] + s.b[i])[:, None] * (rs[j] @ s.R[i]) for i, j in enumerate(s.use)); return wavelib.norm(h + z + s.bind(h, z))
def evaluate(rd, k=40):
    tot = 0.0; gg = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for _ in range(k):
            x, y = TR.batch(TR.val, gg); h = context(x)
            if rd is not None: rs, cs = fetch(x, h); h = rd(h, rs, cs)
            tot += loss_h(h, y.reshape(-1)).item()
    return tot / k / math.log(2)
base = evaluate(None); say(f"frozen wave model alone: {base:.3f} bits per word, {2 ** base:.1f} choices per word")
USE = {"exact": [0, 1, 2], "soft": [3], "both": [0, 1, 2, 3]}
for name in VARIANTS:
    torch.manual_seed(0); rd = Reader(USE[name]); opt = torch.optim.Adam(rd.parameters(), lr=3e-3); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=RSTEPS, pct_start=0.1); t0 = time.time()
    for step in range(1, RSTEPS + 1):
        x, y = TR.batch(TR.train); h = context(x); rs, cs = fetch(x, h); loss = loss_h(rd(h, rs, cs), y.reshape(-1)); opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(rd.parameters(), 1.0); opt.step(); sched.step()
        if step % 250 == 0: say(f"{name} keys, step {step}: train {loss.item() / math.log(2):.3f} bits per word  ({time.time() - t0:.0f} s)")
    b = evaluate(rd); nr = sum(p.numel() * (2 if p.is_complex() else 1) for p in rd.parameters())
    say(f"RESULT {name} keys: {b:.3f} bits per word, {2 ** b:.1f} choices per word (frozen model alone {2 ** base:.1f}); reader has {nr:,} learned numbers; trust gates a={[round(v, 2) for v in rd.a.tolist()]} b={[round(v, 2) for v in rd.b.tolist()]}")
say("DONE")
