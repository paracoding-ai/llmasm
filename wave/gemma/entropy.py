"""How compressible are Gemma's byte weights without losing anything? Rounds each matrix to bytes the way gemmafast does
(one scale per row) and measures how many bits per weight an ideal lossless coder would need, and how many weights are small.
Usage: python3 entropy.py g270.gw"""
import sys, numpy as np
f = sys.argv[1]; h = np.fromfile(f, dtype=np.int32, count=8); L, D, H, HD, FF, V = (int(x) for x in h[1:7])
off = 32 + 4 * L
def take(n_rows, n_cols, sample=None):
    global off
    m = np.memmap(f, dtype=np.float32, mode="r", offset=off, shape=(n_rows, n_cols)); off += 4 * n_rows * n_cols
    return np.asarray(m[:sample] if sample else m)
def stats(name, W):
    q = np.round(W / (np.abs(W).max(1, keepdims=True) / 127)).astype(np.int16); c = np.bincount((q + 128).ravel(), minlength=256).astype(np.float64); p = c[c > 0] / c.sum()
    ent = -(p * np.log2(p)).sum(); print(f"{name}: {ent:.2f} bits per weight needed (stored as 8);  within +-7: {100 * (np.abs(q) <= 7).mean():.0f}%,  within +-31: {100 * (np.abs(q) <= 31).mean():.0f}%,  typical size {q.std():.0f} of 127"); return ent, q.size
tot = []
tot.append(stats("word table (first 20,000 words)", take(V, D, 20000)))
for l in range(L):
    off += 4 * D; Wqkv = take((H + 2) * HD, D); Wo = take(D, H * HD); off += 4 * (HD + HD + D + D); Wgu = take(2 * FF, D); Wd = take(D, FF); off += 4 * D
    if l in (0, 8, 17): tot += [stats(f"layer {l} attention in", Wqkv), stats(f"layer {l} attention out", Wo), stats(f"layer {l} mixing in", Wgu), stats(f"layer {l} mixing out", Wd)]
print("average over what was looked at: %.2f bits per weight" % (sum(e * n for e, n in tot) / sum(n for e, n in tot)))
