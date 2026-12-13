# How well can the vocabulary step be screened? Turn the final states to a basis where their energy sits in few
# numbers (measured on one text), score every word on the leading d numbers only, and bound what the rest can add.
import numpy as np, sys
h = np.fromfile("g270.gw", dtype=np.int32, count=8); L, D, V = int(h[1]), int(h[2]), int(h[6])
E = np.memmap("g270.gw", dtype=np.float32, mode="r", offset=32 + 4 * L, shape=(V, D))
Xc = np.fromfile("x_cal.bin", dtype=np.float32).reshape(-1, D); Xv = np.fromfile("x_val.bin", dtype=np.float32).reshape(-1, D)
w, R = np.linalg.eigh(Xc.T @ Xc / len(Xc)); R = R[:, ::-1].copy(); w = w[::-1]
print("share of final-state energy in the leading numbers:", {d: round(float(w[:d].sum() / w.sum()), 4) for d in (16, 32, 64, 128, 256)})
ER = np.asarray(E) @ R
rs = np.random.RandomState(0); idx = rs.choice(len(Xv), 300, replace=False); Xt = Xv[idx] @ R
full = Xt @ ER.T; best = full.max(1); arg = full.argmax(1)
for d in (32, 64, 128, 192):
    coarse = Xt[:, :d] @ ER[:, :d].T; rn = np.linalg.norm(ER[:, d:], axis=1); xr = np.linalg.norm(Xt[:, d:], axis=1)
    upper = coarse + xr[:, None] * rn[None, :]
    c0 = (upper >= best[:, None]).sum(1); c5 = (upper >= best[:, None] - 5).sum(1)
    top = np.argsort(-coarse, axis=1)[:, :256]; hit = [(arg[i] in top[i, :k]) for i in range(len(arg)) for k in (1,)]
    rank = np.array([int((coarse[i] > coarse[i, arg[i]]).sum()) for i in range(len(arg))])
    resid = (full - coarse); 
    print(f"d={d}: sure-bound candidates for the top word: mean {c0.mean():.0f}, median {np.median(c0):.0f}, worst {c0.max()};  within 5 of top: mean {c5.mean():.0f};  rank of the true top word by coarse score: mean {rank.mean():.1f}, worst {rank.max()};  spread of what the rest adds: {resid.std():.2f} (logit spread {full.std():.2f})")
