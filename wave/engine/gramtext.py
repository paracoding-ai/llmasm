"""Build the word-history tables straight from text, without running the engine: they only need to know which word
followed which, so any amount of tokenised text can be added in minutes.
Usage: python3 gramtext.py <codes.json> <table out> <text file> [more text files ...]
       python3 gramtext.py <codes.json> --check <dump> <text file>     (confirm the word numbers match the engine's)"""
import sys, json, numpy as np
cj = json.load(open(sys.argv[1], encoding="utf-8")); sizes = [2 ** b for b in cj["bits"]]
def number(sl):
    c = 0
    for s, z in zip(sl, sizes): c = c * z + s
    return c
lut = {w: number(sl) for w, sl in zip(cj["words"], cj["slots"])}; unk = lut[cj["words"][0]]
def codes(path): return np.array([lut.get(w, unk) for w in open(path, encoding="utf-8").read().replace("\n", " <eos> ").split()], dtype=np.uint64)
if sys.argv[2] == "--check":
    d = np.fromfile(sys.argv[3], dtype="<u4").reshape(-1, 5)[:200000, 4]; c = codes(sys.argv[4])[1:200001]
    print("word numbers agree with the engine on %d of %d words" % (int((d == c).sum()), len(d))); sys.exit(0)
M = np.uint64(0xFFFFFFFF)
def mix2(a, b): return ((a * np.uint64(0x9E3779B1)) & M) ^ ((b * np.uint64(0x85EBCA77)) & M)
def mix3(a, b, c): return ((mix2(a, b) * np.uint64(0xC2B2AE3D)) & M) ^ ((c * np.uint64(0x27D4EB2F)) & M)
d = np.concatenate([codes(p) for p in sys.argv[3:]])
nxt = d[3:]; w1 = d[2:-1]; w2 = d[1:-2]; w3 = d[:-3]
with open(sys.argv[2], "wb") as f:
    np.array([3], dtype="<i4").tofile(f); tot = 0
    for key in (w1, mix2(w1, w2), mix3(w1, w2, w3)):
        pair = (key << np.uint64(32)) | nxt; up, cnt = np.unique(pair, return_counts=True); del pair
        k = (up >> np.uint64(32)).astype(np.uint32); w = (up & M).astype(np.uint32); del up
        uk, first = np.unique(k, return_index=True); start = np.append(first, len(k)).astype(np.uint32)
        np.array([len(uk), len(k)], dtype="<u4").tofile(f); uk.astype("<u4").tofile(f); start.astype("<u4").tofile(f); w.astype("<u4").tofile(f); cnt.astype("<u4").tofile(f)
        tot += 4 * (2 * len(uk) + 1 + 2 * len(k))
print("%d words stored, word-history tables %.0f MB" % (len(nxt), tot / 1e6))
