"""Idea: memory as knowledge. Turn the model's context wave into a short fingerprint and use it as an address into a table
of 'which word came next when the strings last rang like this', filled from the training text. At test time the table's
answer is blended with the model's own. Measures how much that helps.
Usage: python3 memtest.py <checkpoint> <data folder> <million training words to store>"""
import os, sys, time, math, numpy as np, torch, torch.nn.functional as F
pt, data, MW = sys.argv[1], sys.argv[2], float(sys.argv[3])
ck = torch.load(pt, weights_only=False)
for k, v in ck["cfg"].items(): os.environ[k] = str(int(v)) if isinstance(v, bool) else str(v)
os.environ["THREADS"] = "2"; sys.argv = ["train.py", data]; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train as S
S.model.load_state_dict(ck["state"]); S.model.eval(); m = S.model; K, T, V = S.K, 64, S.V
torch.manual_seed(1); TABLES, BITS = 4, [int(b) for b in os.environ.get("BITS", "14,18,22").split(",")]
proj = torch.randn(TABLES, max(BITS), 2 * K)

def waves(ids):                       # ids (B, T) -> context wave after each word, (B*T, K)
    u, inv = torch.unique(ids, return_inverse=True); return m.body(m.waves(u)[inv]).reshape(-1, K)

def prints(h):                        # -> (TABLES, max bits) booleans per position
    r = torch.view_as_real(h).flatten(-2); return (torch.einsum("tbd,nd->tnb", proj, r) > 0).numpy()

def keys(bits, nb):                   # first nb bits of each fingerprint as one number
    w = (1 << np.arange(nb, dtype=np.int64)); return (bits[:, :, :nb].astype(np.int64) * w).sum(-1)

def model_logp(h, y):                 # log-probability the model gives each true next word
    n = S.NOTE[S.OUT]; ch = m.ch[S.OUT]; N = y.shape[0]; u, inv = torch.unique(y, return_inverse=True)
    pl = ch.placed(n.tab[u], n.n_in[u]); prefix = torch.cumsum(pl, 1) - pl; P = n.P
    r = torch.repeat_interleave(torch.arange(N), P); p = torch.arange(N * P) % P
    sc = m.walk.scores(h[r], prefix[inv[r], p], p, ch.C, m.temp)
    return -F.cross_entropy(sc, n.tab[y[r], p], reduction="none").reshape(N, P).sum(1)

t0 = time.time(); nwin = int(MW * 1e6) // T; Bn = 64; store = {nb: [[] for _ in range(TABLES)] for nb in BITS}; nxt = []
with torch.no_grad():
    for b in range(0, nwin, Bn):
        idx = torch.arange(b, min(b + Bn, nwin))[:, None] * T + torch.arange(T)[None, :]
        bits = prints(waves(S.train[idx])); nxt.append(S.train[idx + 1].reshape(-1).numpy())
        for nb in BITS:
            kk = keys(bits, nb)
            for t in range(TABLES): store[nb][t].append(kk[t])
    nxt = np.concatenate(nxt); print("stored %d words in %.0fs" % (len(nxt), time.time() - t0), flush=True)
    # test text: validation windows
    vw = (len(S.val) - 1) // T; idx = torch.arange(vw)[:, None] * T + torch.arange(T)[None, :]; lp, vb, vy = [], [], []
    for b in range(0, vw, Bn):
        i = idx[b:b + Bn]; h = waves(S.val[i]); y = S.val[i + 1].reshape(-1); lp.append(model_logp(h, y).numpy()); vb.append(prints(h)); vy.append(y.numpy())
    lp = np.concatenate(lp); vy = np.concatenate(vy); vb = np.concatenate(vb, 1)
base = -lp.mean() / math.log(2); print("model alone: %.3f bits per word, %.1f choices per word (%d test words)" % (base, 2 ** base, len(lp)), flush=True)
half = len(lp) // 2
for nb in BITS:
    ptab = np.zeros(len(lp)); found = np.zeros(len(lp))
    for t in range(TABLES):
        k = np.concatenate(store[nb][t]); pair = k * V + nxt
        uk, ck_ = np.unique(k, return_counts=True); up, cp = np.unique(pair, return_counts=True)
        q = keys(vb, nb)[t]; i = np.searchsorted(uk, q).clip(max=len(uk) - 1); hit = uk[i] == q; n = np.where(hit, ck_[i], 0)
        j = np.searchsorted(up, q * V + vy).clip(max=len(up) - 1); c = np.where(up[j] == q * V + vy, cp[j], 0)
        ptab += np.where(n > 0, c / np.maximum(n, 1), 0); found += hit
    ptab /= TABLES; best = None
    for lam in (0.02, 0.05, 0.1, 0.15, 0.2, 0.3):
        mix = np.log((1 - lam) * np.exp(lp) + lam * ptab); a = -mix[:half].mean() / math.log(2)
        if best is None or a < best[0]: best = (a, lam, -mix[half:].mean() / math.log(2))
    b2 = -lp[half:].mean() / math.log(2)
    print("%2d-bit fingerprints, %d tables: address found %.0f%% of the time; table share %.2f; second half of test: %.1f -> %.1f choices per word (%.1f%% fewer)"
          % (nb, TABLES, 100 * found.mean() / TABLES, best[1], 2 ** b2, 2 ** best[2], 100 * (1 - 2 ** (best[2] - b2))), flush=True)
