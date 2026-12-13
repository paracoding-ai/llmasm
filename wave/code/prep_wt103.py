"""Turn WikiText-103 (raw, parquet) into space-separated lower-case tokens, one line per paragraph. Headings are dropped.
Usage: python3 prep_wt103.py <train.parquet> <valid.parquet> <out folder> <million train tokens to keep>"""
import re, sys, collections, pyarrow.parquet as pq
pat = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")
def lines(path, limit):
    out, n = [], 0
    for b in pq.ParquetFile(path).iter_batches(batch_size=20000, columns=["text"]):
        for t in b.column(0).to_pylist():
            t = t.strip()
            if not t or t.startswith("="): continue
            w = pat.findall(t.lower()); out.append(" ".join(w)); n += len(w)
            if n >= limit: return out
    return out
tr = lines(sys.argv[1], float(sys.argv[4]) * 1e6); va = lines(sys.argv[2], 1e12)
open(sys.argv[3] + "/train.txt", "w", encoding="utf-8").write("\n".join(tr) + "\n"); open(sys.argv[3] + "/valid.txt", "w", encoding="utf-8").write("\n".join(va) + "\n")
c = collections.Counter(w for l in tr for w in l.split()); tot = sum(c.values())
print("train tokens", tot, "valid tokens", sum(len(l.split()) for l in va), "distinct", len(c), "covered by top 8000: %.4f" % (sum(v for _, v in c.most_common(8000)) / tot))
