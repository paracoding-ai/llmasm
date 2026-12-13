"""Prepare the learn-by-reading test from text the model and its memory have never seen (the WikiText-103 test articles).
Each article is cut in half: the engine reads the first half and may take notes; it is scored on the second half.
Writes <out>.txt (tokens, for evalfile.py) and two marks files per variant, one for choosing settings (first 20 articles)
and one for the reported score (the rest):  <out>.first.{tune,test}  notes come only from the first half
                                            <out>.online.{tune,test} notes keep being taken during the second half too
Usage: python3 learnfile.py <test parquet> <out prefix>"""
import re, sys, numpy as np, pyarrow.parquet as pq
pat = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]"); rows = pq.ParquetFile(sys.argv[1]).read().column(0).to_pylist()
arts, cur = [], []
for t in rows:
    t = t.strip()
    if not t: continue
    if t.startswith("=") and not t.startswith("= ="):            # a top-level heading: a new article
        if cur: arts.append(cur)
        cur = []; continue
    if t.startswith("="): continue
    cur.append(pat.findall(t.lower()))
if cur: arts.append(cur)
lines, flags = [], {k: [] for k in ("first.tune", "first.test", "online.tune", "online.test")}; nart = 0
for a in arts:
    n = sum(len(p) + 1 for p in a)
    if n < 400: continue
    pos = 0
    for p in a:
        lines.append(" ".join(p))
        for _ in range(len(p) + 1):                               # the paragraph's words and its end-of-line token
            second = pos >= n // 2; start = 4 if pos == 0 else 0; tune = nart < 20
            for k in flags:
                online = k.startswith("online"); mine = k.endswith("tune") == tune
                flags[k].append(start | (2 if (not second or online) else 0) | (1 if (second and mine) else 0))
            pos += 1
    nart += 1
open(sys.argv[2] + ".txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
for k, v in flags.items(): np.array(v, dtype=np.uint8).tofile(sys.argv[2] + "." + k)
print("%d articles, %d words; scored words: %d for choosing settings, %d for the reported score" % (nart, len(flags["first.tune"]), sum(1 for f in flags["first.tune"] if f & 1), sum(1 for f in flags["first.test"] if f & 1)))
