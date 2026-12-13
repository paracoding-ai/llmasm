"""The vocabulary step as a dictionary used backwards: two ways to avoid comparing against every word. No training.

  families  the 262,144 words are grouped into families by meaning (k-means on their rows); the families are scored first
            and only the words inside the best few families are scored
  roots     every word's row is rewritten as a short string of codes, one per group of numbers, each code naming one of
            256 shared "root" patterns for that group; all words are scored from the codes (a few bytes per word), and
            only the best M are then scored exactly
For both: how often Gemma's true first choice survives, and how many words still have to be scored exactly.
Final states come from gemmafast (DUMPX) on two texts.   Usage: python3 vocab_codes.py g270.gw x_val.bin x_cal.bin
"""
import sys, numpy as np, torch
torch.set_num_threads(4); torch.manual_seed(0)
f = sys.argv[1]; h = np.fromfile(f, dtype=np.int32, count=8); L, D, V = int(h[1]), int(h[2]), int(h[6])
E = torch.from_numpy(np.asarray(np.memmap(f, dtype=np.float32, mode="r", offset=32 + 4 * L, shape=(V, D))).copy())
rs = np.random.RandomState(0); X = torch.from_numpy(np.concatenate([(lambda a: a[rs.choice(len(a), 300, replace=False)])(np.fromfile(p, dtype=np.float32).reshape(-1, D)) for p in sys.argv[2:4]]))
full = X @ E.T; top = full.argmax(1); n = len(X)
def say(*a): print(*a, flush=True)
def kmeans(P, k, iters=12):
    c = P[torch.randperm(len(P))[:k]].clone()
    for _ in range(iters):
        a = torch.cat([((P[i:i + 16384] ** 2).sum(1, keepdim=True) - 2 * P[i:i + 16384] @ c.T + (c ** 2).sum(1)[None]).argmin(1) for i in range(0, len(P), 16384)])
        s = torch.zeros_like(c).index_add_(0, a, P); cn = torch.bincount(a, minlength=k).float(); c = torch.where(cn[:, None] > 0, s / cn.clamp(min=1)[:, None], c)
    return c, a
for k in (1024, 4096):
    c, a = kmeans(E, k); sizes = torch.bincount(a, minlength=k); order = (X @ c.T).argsort(1, descending=True); fam = a[top]
    pos = (order == fam[:, None]).float().argmax(1)          # how far down the family ranking the true first choice's family is
    for P in (8, 32, 128):
        cand = sizes[order[:, :P]].sum(1).float(); say(f"families ({k}): open the best {P}: Gemma's first choice is inside {100 * (pos < P).float().mean():.1f}% of the time, {cand.mean():,.0f} words scored (plus {k} families)")
for S in (64, 128):
    d = D // S; codes = torch.empty(V, S, dtype=torch.long); books = []
    for s in range(S): c, a = kmeans(E[:, s * d:(s + 1) * d], 256, 8); books.append(c); codes[:, s] = a
    approx = torch.zeros(n, V)
    for s in range(S): approx += (X[:, s * d:(s + 1) * d] @ books[s].T)[:, codes[:, s]]
    rank = (approx > approx.gather(1, top[:, None])).sum(1)
    say(f"roots ({S} bytes per word, {V * S / 1e6:.0f} MB in all): rank of Gemma's first choice in the coded scoring: typical {rank.median():.0f}, mean {rank.float().mean():.1f}, worst {rank.max()};  kept if the best 64 are checked exactly: {100 * (rank < 64).float().mean():.1f}%, best 256: {100 * (rank < 256).float().mean():.1f}%, best 1,024: {100 * (rank < 1024).float().mean():.1f}%")
    del approx
say("DONE")
