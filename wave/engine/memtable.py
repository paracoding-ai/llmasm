"""Build the look-up table for the engine's memory from a fingerprint dump (engine mode memdump).
Usage: python3 memtable.py <dump> <table out> <bits>"""
import sys, numpy as np
MT = 4; d = np.fromfile(sys.argv[1], dtype="<u4").reshape(-1, MT + 1); nb = int(sys.argv[3])
with open(sys.argv[2], "wb") as f:
    np.array([MT, nb], dtype="<i4").tofile(f); tot = 0
    for t in range(MT):
        pair = (d[:, t].astype(np.uint64) << np.uint64(32)) | d[:, MT].astype(np.uint64); up, cnt = np.unique(pair, return_counts=True)
        k = (up >> np.uint64(32)).astype(np.uint32); w = (up & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        uk, first = np.unique(k, return_index=True); start = np.append(first, len(k)).astype(np.uint32)
        np.array([len(uk), len(k)], dtype="<u4").tofile(f); uk.astype("<u4").tofile(f); start.astype("<u4").tofile(f); w.astype("<u4").tofile(f); cnt.astype("<u4").tofile(f)
        tot += 4 * (2 * len(uk) + 1 + 2 * len(k))
print("%d words stored, table %.0f MB" % (len(d), tot / 1e6))
