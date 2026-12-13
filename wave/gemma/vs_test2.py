# Screening the vocabulary with coarser copies of the same rows: how far down the coarse ranking does the true top word fall?
import numpy as np
h = np.fromfile("g270.gw", dtype=np.int32, count=8); L, D, V = int(h[1]), int(h[2]), int(h[6])
E = np.asarray(np.memmap("g270.gw", dtype=np.float32, mode="r", offset=32 + 4 * L, shape=(V, D)))
Xv = np.fromfile("x_val.bin", dtype=np.float32).reshape(-1, D); Xc = np.fromfile("x_cal.bin", dtype=np.float32).reshape(-1, D)
rs = np.random.RandomState(0); Xt = np.concatenate([Xv[rs.choice(len(Xv), 300, replace=False)], Xc[rs.choice(len(Xc), 300, replace=False)]])
full = Xt @ E.T; arg = full.argmax(1); srt = np.sort(full, axis=1)[:, ::-1]
print("gap between the top word and the 2nd: median %.2f; 64th word is %.1f below the top on average, 1000th %.1f" % (np.median(srt[:, 0] - srt[:, 1]), (srt[:, 0] - srt[:, 63]).mean(), (srt[:, 0] - srt[:, 999]).mean()))
mx = np.abs(E).max(1, keepdims=True)
def report(name, C):
    coarse = Xt @ C.T; rank = np.array([int((coarse[i] > coarse[i, arg[i]]).sum()) for i in range(len(arg))]); err = (coarse - full).std()
    # how many of the true top 20 are inside the coarse top M
    need = []
    t20 = np.argsort(-full, axis=1)[:, :20]
    cr = np.argsort(np.argsort(-coarse, axis=1), axis=1)
    worst20 = np.array([cr[i, t20[i]].max() for i in range(len(arg))])
    print(f"{name}: error spread {err:.3f};  rank of true top word: mean {rank.mean():.2f}, worst {rank.max()};  coarse rank needed to hold the whole true top 20: median {np.median(worst20):.0f}, 99th pct {np.percentile(worst20, 99):.0f}, worst {worst20.max()}")
for bits in (4, 3, 2):
    q = (1 << (bits - 1)) - 1; report(f"{bits}-bit rows", np.round(E / mx * q) * mx / q)
report("1-bit rows (sign)", np.sign(E) * np.abs(E).mean(1, keepdims=True))
for d in (320, 160):
    sel = np.argsort(-(Xc ** 2).mean(0))[:d]; C = np.zeros_like(E); C[:, sel] = E[:, sel]; report(f"8-bit, only the {d} strongest numbers of the state", C)
