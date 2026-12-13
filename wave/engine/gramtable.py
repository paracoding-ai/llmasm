"""Build the word-history tables for the engine's memory from a fingerprint dump (engine mode memdump): which word
followed each exact run of 1, 2 and 3 words. Uses only the word column of the dump.
Usage: python3 gramtable.py <dump> <table out> [million words to use]"""
import sys, numpy as np
MT = 4; d = np.fromfile(sys.argv[1], dtype="<u4").reshape(-1, MT + 1)[:, MT].astype(np.uint64)
if len(sys.argv) > 3: d = d[:int(float(sys.argv[3]) * 1e6)]
M = np.uint64(0xFFFFFFFF)
def mix2(a, b): return ((a * np.uint64(0x9E3779B1)) & M) ^ ((b * np.uint64(0x85EBCA77)) & M)
def mix3(a, b, c): return ((mix2(a, b) * np.uint64(0xC2B2AE3D)) & M) ^ ((c * np.uint64(0x27D4EB2F)) & M)
# record t holds the word that followed position t; the word heard at position t is record t-1
nxt = d[3:]; w1 = d[2:-1]; w2 = d[1:-2]; w3 = d[:-3]
with open(sys.argv[2], "wb") as f:
    np.array([3], dtype="<i4").tofile(f); tot = 0
    for key in (w1, mix2(w1, w2), mix3(w1, w2, w3)):
        pair = (key << np.uint64(32)) | nxt; up, cnt = np.unique(pair, return_counts=True)
        k = (up >> np.uint64(32)).astype(np.uint32); w = (up & M).astype(np.uint32)
        uk, first = np.unique(k, return_index=True); start = np.append(first, len(k)).astype(np.uint32)
        np.array([len(uk), len(k)], dtype="<u4").tofile(f); uk.astype("<u4").tofile(f); start.astype("<u4").tofile(f); w.astype("<u4").tofile(f); cnt.astype("<u4").tofile(f)
        tot += 4 * (2 * len(uk) + 1 + 2 * len(k))
print("%d words, word-history tables %.0f MB" % (len(nxt), tot / 1e6))
