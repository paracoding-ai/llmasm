"""Slot-built word waves, second version.

A word is written in a notation: a few slots, one symbol per slot. Two notations are available:
  slot  - the word's spelling: one slot per letter (open vocabulary)
  code  - a short code built from the company the word keeps (codes.py): 3 slots with small alphabets
A word's wave is the chord of its symbols, each symbol's wave turned by its slot's phase.
The next word can be picked from the full word list (table) or walked out slot by slot (slot or code).

Settings (environment):
  IN=slot|code|table   OUT=slot|code|table   MODEL=wave|xf   K  INNER  LAYERS  DEC
  SELECT=1  RECALL=1  RICH=1  GAIN=lin|exp   STEPS  LR  SEED  T  B  VOCAB  SLOTS   CODES=<codes.json>   SAVE=<checkpoint>
Usage: python3 train.py <folder with train.txt and valid.txt>
"""
import os, sys, time, math, json, collections, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from wavelib import cplx, norm, Bind, WaveStack, TransformerStack

E = os.environ.get
IN, OUT, MODEL = E("IN", "slot"), E("OUT", "code"), E("MODEL", "wave")
K, INNER, LAYERS, DEC = int(E("K", "64")), int(E("INNER", "128")), int(E("LAYERS", "2")), int(E("DEC", "2"))
SELECT, RECALL, RICH, GAIN = E("SELECT", "0") == "1", E("RECALL", "0") == "1", E("RICH", "0") == "1", E("GAIN", "lin")
STEPS, LR, SEED = int(E("STEPS", "3000")), float(E("LR", "3e-3")), int(E("SEED", "0"))
T, B, VOCAB, SLOTS = int(E("T", "64")), int(E("B", "32")), int(E("VOCAB", "10000")), int(E("SLOTS", "16"))
torch.manual_seed(SEED); torch.set_num_threads(int(E("THREADS", "1")))

# ---- data ----
path = sys.argv[1]
def words(f): return open(os.path.join(path, f), encoding="utf-8").read().replace("\n", " <eos> ").split()
tr, va = words("train.txt"), words("valid.txt")
keep = [w for w, _ in collections.Counter(tr).most_common(VOCAB - 1) if w != "<unk>"]
vocab = ["<unk>"] + keep; lut = {w: i for i, w in enumerate(vocab)}; V = len(vocab)
train = torch.tensor([lut.get(w, 0) for w in tr]); val = torch.tensor([lut.get(w, 0) for w in va])

class Notation:
    """tab[w, p] = symbol in slot p of word w; n_in[w] = slots that sound in the word's chord; n_out[w] = choices made
    when the word is walked out; allowed[p, a] = whether symbol a may stand in slot p."""
    pass

END, UNK, EOS = 0, 1, 2
letters = sorted({c for w in vocab if w not in ("<unk>", "<eos>") for c in w}); cid = {c: i + 3 for i, c in enumerate(letters)}
def spell_of(w): return [UNK] if w == "<unk>" else [EOS] if w == "<eos>" else [cid.get(c, UNK) for c in w[:SLOTS]]
NOTE = {}
if "slot" in (IN, OUT):
    n = Notation(); n.A, n.P = 3 + len(letters), SLOTS + 1; n.tab = torch.zeros(V, n.P, dtype=torch.long); n.n_in = torch.zeros(V, dtype=torch.long)
    for i, w in enumerate(vocab):
        s = spell_of(w); n.tab[i, :len(s)] = torch.tensor(s); n.n_in[i] = len(s)
    n.n_out = n.n_in + 1; n.allowed = torch.ones(n.P, n.A, dtype=torch.bool); NOTE["slot"] = n      # the letters, then END
if "code" in (IN, OUT):
    cj = json.load(open(E("CODES", os.path.join(path, "codes.json")), encoding="utf-8")); assert cj["words"] == vocab, "the code file was built for a different vocabulary"
    n = Notation(); sizes = [2 ** b for b in cj["bits"]]; base = [sum(sizes[:i]) for i in range(len(sizes))]; n.A, n.P = sum(sizes), len(sizes)
    n.tab = torch.tensor(cj["slots"]) + torch.tensor(base)[None, :]; n.n_in = torch.full((V,), n.P); n.n_out = n.n_in.clone()
    n.allowed = torch.zeros(n.P, n.A, dtype=torch.bool)
    for p in range(n.P): n.allowed[p, base[p]:base[p] + sizes[p]] = True
    n.base, n.sizes = base, sizes; n.word_of = {tuple(r): i for i, r in enumerate(n.tab.tolist())}; NOTE["code"] = n

def batch(src, gen=None):
    i = torch.randint(0, len(src) - T - 1, (B,), generator=gen)
    return torch.stack([src[j:j + T] for j in i]), torch.stack([src[j + 1:j + T + 1] for j in i])

# ---- the model ----
class Chords(nn.Module):
    """Symbol waves for one notation, and how a word's wave is built from them."""
    def __init__(s, note):
        super().__init__()
        s.C = nn.Parameter(torch.randn(note.A, K, 2))                  # one wave per symbol, as (real, imaginary)
        s.slotfreq = nn.Parameter(torch.rand(K) * math.pi)             # how far each channel turns per slot
        s.chord = Bind(K); s.P = note.P

    def rot(s): return torch.polar(torch.ones(s.P, K), torch.arange(s.P)[:, None] * s.slotfreq[None, :])

    def placed(s, sym, n):
        """symbols (m, P), sounding slots n (m) -> each symbol's wave turned by its slot's phase, other slots silent"""
        on = torch.arange(s.P)[None, :] < n[:, None]
        return torch.view_as_complex(s.C[sym]) * s.rot()[None] * on[..., None]

    def word_waves(s, sym, n):
        e = norm(s.placed(sym, n).sum(1)); return norm(e + s.chord(e, e))

class Walker(nn.Module):
    """Walks the next word out slot by slot: at each slot, scores for every symbol given the context wave and the
    symbols already chosen."""
    def __init__(s, note):
        super().__init__()
        s.D1, s.D2, s.D3 = cplx(K, K, scale=K ** -0.5), cplx(K, K, scale=K ** -0.5), cplx(K, K, scale=K ** -0.5)
        s.slotwave = cplx(note.P, K, scale=1.0); s.dec = nn.ModuleList([Bind(K, part="walk") for _ in range(DEC - 1)]); s.bias = nn.Parameter(torch.zeros(note.A))
        s.register_buffer("block", torch.where(note.allowed, 0.0, float("-inf")))

    def scores(s, h, pre, p, C, temp):
        f = norm(pre) @ s.D2 + s.slotwave[p]
        z = norm((h @ s.D1) * f + h @ s.D3)
        for b in s.dec: z = norm(z + b(z, z))
        return F.linear(torch.view_as_real(z * (temp / math.sqrt(K))).flatten(-2), C.flatten(-2), s.bias) + s.block[p]

class Model(nn.Module):
    def __init__(s):
        super().__init__()
        s.rawtemp = nn.Parameter(torch.tensor(0.0 if GAIN == "exp" else 1.0))
        s.ch = nn.ModuleDict({k: Chords(NOTE[k]) for k in NOTE})
        if IN == "table": s.E = nn.Parameter(torch.randn(V, K, 2))
        if OUT == "table": s.wbias = nn.Parameter(torch.zeros(V))
        else: s.walk = Walker(NOTE[OUT])
        s.body = WaveStack(K, INNER, LAYERS, SELECT, RECALL, RICH) if MODEL == "wave" else TransformerStack(K, LAYERS, T)

    @property
    def temp(s): return torch.exp(s.rawtemp) if GAIN == "exp" else s.rawtemp

    def waves(s, ids):
        if IN == "table": return norm(torch.view_as_complex(s.E[ids]))
        n = NOTE[IN]; return s.ch[IN].word_waves(n.tab[ids], n.n_in[ids])

    def forward(s, x, y):
        """-> average loss per word, in nats"""
        Bn, Tn = x.shape; u, inv = torch.unique(x, return_inverse=True)
        h = s.body(s.waves(u)[inv]).reshape(Bn * Tn, K); y = y.reshape(-1); N = y.shape[0]
        if OUT == "table":
            logits = F.linear(torch.view_as_real(h * (s.temp / math.sqrt(K))).flatten(-2), torch.view_as_real(s.waves(torch.arange(V))).flatten(-2), s.wbias)
            return F.cross_entropy(logits, y)
        n = NOTE[OUT]; ch = s.ch[OUT]; u, inv = torch.unique(y, return_inverse=True)
        pl = ch.placed(n.tab[u], n.n_in[u]); prefix = torch.cumsum(pl, 1) - pl          # chord of the symbols before each slot
        counts = n.n_out[y]; r = torch.repeat_interleave(torch.arange(N), counts)
        p = torch.arange(r.shape[0]) - torch.repeat_interleave(torch.cumsum(counts, 0) - counts, counts)
        sc = s.walk.scores(h[r], prefix[inv[r], p], p, ch.C, s.temp)
        return F.cross_entropy(sc, n.tab[y[r], p], reduction="sum") / N

    @torch.no_grad()
    def generate(s, start, nwords, temp=0.8):
        """continue a list of word ids; returns the new words as text"""
        ctx = list(start); out = []
        for _ in range(nwords):
            h = s.body(s.waves(torch.tensor(ctx[-T:]))[None])[0, -1:]
            if OUT == "table":
                sc = F.linear(torch.view_as_real(h * (s.temp / math.sqrt(K))).flatten(-2), torch.view_as_real(s.waves(torch.arange(V))).flatten(-2), s.wbias)[0]
                w = int(torch.multinomial((sc / temp).softmax(-1), 1))
            else:
                n = NOTE[OUT]; ch = s.ch[OUT]; rot = ch.rot(); pre = torch.zeros(1, K, dtype=torch.cfloat); sym = []
                for p in range(n.P):
                    c = int(torch.multinomial((s.walk.scores(h, pre, torch.tensor([p]), ch.C, s.temp)[0] / temp).softmax(-1), 1))
                    if OUT == "slot" and c == END: break
                    sym.append(c); pre = pre + torch.view_as_complex(ch.C[c])[None] * rot[p][None]
                    if OUT == "slot" and c in (UNK, EOS): break
                if OUT == "code": w = n.word_of.get(tuple(sym), 0)
                else: w = lut.get("<unk>" if sym[:1] == [UNK] else "<eos>" if sym[:1] == [EOS] else "".join(letters[c - 3] for c in sym if c >= 3), 0)
            ctx.append(w); out.append(vocab[w])
        return " ".join(out)

model = Model()
params = sum(p.numel() * (2 if p.is_complex() else 1) for p in model.parameters())
table = (V * K * 2 if IN == "table" else 0) + (V if OUT == "table" else 0)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=STEPS, pct_start=0.1)

def evaluate(k=40):
    model.eval(); tot = 0.0; g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for _ in range(k): tot += model(*batch(val, g)).item()
    model.train(); return tot / k / math.log(2)

if __name__ == "__main__":
    tag = "%s in=%s out=%s%s%s%s" % (MODEL, IN, OUT, " select" if SELECT else "", " recall" if RECALL else "", " rich" if RICH else "")
    print("%s: %d numbers learned, %d of them in word tables" % (tag, params, table), flush=True)
    t0 = time.time()
    for step in range(1, STEPS + 1):
        loss = model(*batch(train))
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        if step == 20: print("%.2fs per step" % ((time.time() - t0) / 20), flush=True)
        if step % 500 == 0 or step == STEPS:
            print("step %d train %.3f bits/word  val %.3f bits/word  %.0fs" % (step, loss.item() / math.log(2), evaluate(10), time.time() - t0), flush=True)
    bits = evaluate()
    seed = [lut.get(w, 0) for w in E("PROMPT", "once upon a time").split()]
    print("sample: " + E("PROMPT", "once upon a time") + " " + model.generate(seed, 60).replace("<eos>", "/"), flush=True)
    print(json.dumps(dict(data=os.path.basename(path.rstrip("/")), vocab=V, model=MODEL, IN=IN, OUT=OUT, rich=RICH, select=SELECT, recall=RECALL, K=K, inner=INNER,
                          layers=LAYERS, dec=DEC, seed=SEED, lr=LR, steps=STEPS, gain=GAIN, sharpness=round(float(model.temp.detach()), 3), params=params,
                          word_table=table, val_bits=round(bits, 4), perplexity=round(2 ** bits, 1), secs=round(time.time() - t0))), flush=True)
    if E("SAVE"):
        torch.save(dict(state=model.state_dict(), letters=letters, vocab=vocab, cfg=dict(IN=IN, OUT=OUT, MODEL=MODEL, K=K, INNER=INNER, LAYERS=LAYERS, DEC=DEC, VOCAB=VOCAB,
                        SELECT=SELECT, RECALL=RECALL, RICH=RICH, GAIN=GAIN, SLOTS=SLOTS, T=T,
                        FOURIER=int(E("FOURIER", "0")), FDEPTH=int(E("FDEPTH", "3")), BFLY=int(E("BFLY", "0")), BDEPTH=int(E("BDEPTH", "1")),
                        GCONJ=int(E("GCONJ", "0")), FPARTS=E("FPARTS", "up,down,G,bind,self,C,W"),
                        BINDKIND=E("BINDKIND", "full"), CKIND=E("CKIND", "full"), GRANK=int(E("GRANK", "0")), BANK=int(E("BANK", "0")), TOPK=int(E("TOPK", "0")), PHASE=int(E("PHASE", "0")), UNITAMP=int(E("UNITAMP", "0")))), E("SAVE"))
