"""Write the "roots" file for gemmafast: every word's row as S one-byte codes, each naming one of 256 shared root patterns
for its group of numbers (k-means per group). Usage: python3 vocab_roots.py g270.gw g270.roots [S=128]"""
import sys, numpy as np, torch
torch.set_num_threads(4); torch.manual_seed(0)
f, out = sys.argv[1:3]; S = int(sys.argv[3]) if len(sys.argv) > 3 else 128
h = np.fromfile(f, dtype=np.int32, count=8); L, D, V = int(h[1]), int(h[2]), int(h[6]); d = D // S
E = torch.from_numpy(np.asarray(np.memmap(f, dtype=np.float32, mode="r", offset=32 + 4 * L, shape=(V, D))).copy())
def kmeans(P, k, iters=10):
    c = P[torch.randperm(len(P))[:k]].clone()
    for _ in range(iters):
        a = torch.cat([((P[i:i + 65536] ** 2).sum(1, keepdim=True) - 2 * P[i:i + 65536] @ c.T + (c ** 2).sum(1)[None]).argmin(1) for i in range(0, len(P), 65536)])
        s = torch.zeros_like(c).index_add_(0, a, P); cn = torch.bincount(a, minlength=k).float(); c = torch.where(cn[:, None] > 0, s / cn.clamp(min=1)[:, None], c)
    return c, a
books = np.zeros((S, 256, d), dtype=np.float32); codes = np.zeros((V, S), dtype=np.uint8)
for s in range(S): c, a = kmeans(E[:, s * d:(s + 1) * d], 256); books[s] = c.numpy(); codes[:, s] = a.numpy().astype(np.uint8)
blocks = np.ascontiguousarray(codes.reshape(V // 64, 64, S).transpose(0, 2, 1))          # [block of 64 words][group][word in block]
with open(out, "wb") as o: o.write(np.array([S, d, V], dtype=np.int32).tobytes()); o.write(books.tobytes()); o.write(blocks.tobytes())
print("wrote", out, f"{S} codes per word, {V * S / 1e6:.0f} MB")
