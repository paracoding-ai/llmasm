# Screening the vocabulary on part of each row: order the 640 numbers by how much they matter, score on the first d,
# add each word's average contribution from the rest, and see how far down the coarse ranking the true top word falls.
import numpy as np
h = np.fromfile("g270.gw", dtype=np.int32, count=8); L, D, V = int(h[1]), int(h[2]), int(h[6])
E = np.asarray(np.memmap("g270.gw", dtype=np.float32, mode="r", offset=32 + 4 * L, shape=(V, D)))
Xv = np.fromfile("x_val.bin", dtype=np.float32).reshape(-1, D); Xc = np.fromfile("x_cal.bin", dtype=np.float32).reshape(-1, D)
rs = np.random.RandomState(0); Xt = Xv[rs.choice(len(Xv), 500, replace=False)]
full = Xt @ E.T; arg = full.argmax(1); t20 = np.argsort(-full, axis=1)[:, :20]
mu = Xc.mean(0); var = Xc.var(0); e2 = (E ** 2).mean(0)
def report(name, order, d, bias):
    a = order[:d]; r = order[d:]; coarse = Xt[:, a] @ E[:, a].T
    if bias: coarse += (E[:, r] @ mu[r])[None, :]
    rank = np.array([int((coarse[i] > coarse[i, arg[i]]).sum()) for i in range(len(arg))]); cr = np.argsort(np.argsort(-coarse, axis=1), axis=1); w20 = np.array([cr[i, t20[i]].max() for i in range(len(arg))])
    print(f"{name}, first {d}: error spread {(coarse - full).std():.2f}; true top word's coarse rank: mean {rank.mean():.1f}, 99th pct {np.percentile(rank, 99):.0f}, worst {rank.max()}; to hold the true top 20: median {np.median(w20):.0f}, 99th pct {np.percentile(w20, 99):.0f}, worst {w20.max()}")
o1 = np.argsort(-(Xc ** 2).mean(0)); o2 = np.argsort(-(var * e2))
for d in (320, 192, 128):
    report("by state energy, no average", o1, d, False); report("by variance x row energy, with average", o2, d, True)
