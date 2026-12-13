"""Tokenise the rest of WikiText-103 (everything after the first N million words of the first file, plus the second file)
into one text file per half, for filling the look-up memory with text the model was not trained on.
Usage: python3 prep_more.py <train0.parquet> <train1.parquet> <million words to skip> <out prefix>"""
import re, sys, pyarrow.parquet as pq
pat = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")
skip = float(sys.argv[3]) * 1e6; n = 0; out = []
for path in sys.argv[1:3]:
    for b in pq.ParquetFile(path).iter_batches(batch_size=20000, columns=["text"]):
        for t in b.column(0).to_pylist():
            t = t.strip()
            if not t or t.startswith("="): continue
            w = pat.findall(t.lower()); n += len(w)
            if n > skip: out.append(" ".join(w))
half = len(out) // 2
for i, part in enumerate((out[:half], out[half:])):
    open("%s%d.txt" % (sys.argv[4], i), "w", encoding="utf-8").write("\n".join(part) + "\n"); print("part", i, sum(len(l.split()) + 1 for l in part), "words")
