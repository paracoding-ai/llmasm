"""Give every word a short slot code: a few slots, a small alphabet in each.

Words that keep the same company (the same kinds of neighbours before and after) get codes that start the same way,
so the first slot says roughly what kind of word it is and later slots narrow it down. The code is built by splitting
the vocabulary in half again and again along the direction in which the words differ most; the sequence of halves is
the word's code, cut into slots.

Usage: python3 codes.py <data folder> <vocab size> <bits per slot, e.g. 5,4,4> <out.json>
"""
import os, sys, json, collections, torch

path, VOCAB, bits, outp = sys.argv[1], int(sys.argv[2]), [int(b) for b in sys.argv[3].split(",")], sys.argv[4]
torch.manual_seed(0)
tr = open(os.path.join(path, "train.txt"), encoding="utf-8").read().replace("\n", " <eos> ").split()
keep = [w for w, _ in collections.Counter(tr).most_common(VOCAB - 1) if w != "<unk>"]
vocab = ["<unk>"] + keep; lut = {w: i for i, w in enumerate(vocab)}; V = len(vocab)
assert V <= 2 ** sum(bits), "not enough code space: %d words, %d codes" % (V, 2 ** sum(bits))
ids = torch.tensor([lut.get(w, 0) for w in tr])

# the company each word keeps: which common words come right after it and right before it
Fq = 400; common = torch.zeros(V, dtype=torch.long) + Fq
cnt = torch.bincount(ids, minlength=V); top = torch.argsort(cnt, descending=True)[:Fq]; common[top] = torch.arange(Fq)
nxt = torch.zeros(V, Fq + 1); prv = torch.zeros(V, Fq + 1)
nxt.index_put_((ids[:-1], common[ids[1:]]), torch.ones(len(ids) - 1), accumulate=True)
prv.index_put_((ids[1:], common[ids[:-1]]), torch.ones(len(ids) - 1), accumulate=True)
feat = torch.cat([(nxt / nxt.sum(1, keepdim=True).clamp(min=1)).sqrt(), (prv / prv.sum(1, keepdim=True).clamp(min=1)).sqrt()], 1)
feat = feat - feat.mean(0, keepdim=True)
U, S, _ = torch.pca_lowrank(feat, q=32, center=False); feat = U * S

code = torch.zeros(V, dtype=torch.long); depth = sum(bits)
def split(idx, d):
    if d == depth or len(idx) <= 1: return
    x = feat[idx] - feat[idx].mean(0, keepdim=True)
    if len(idx) > 2:
        _, _, Vh = torch.linalg.svd(x, full_matrices=False); proj = x @ Vh[0]
    else: proj = x[:, 0]
    o = torch.argsort(proj); half = (len(idx) + 1) // 2; lo, hi = idx[o[:half]], idx[o[half:]]
    code[hi] |= 1 << (depth - 1 - d)
    split(lo, d + 1); split(hi, d + 1)
split(torch.arange(V), 0)
assert len(set(code.tolist())) == V, "codes are not unique"

slots = []; shift = depth
for b in bits:
    shift -= b; slots.append(((code >> shift) & ((1 << b) - 1)).tolist())
json.dump(dict(bits=bits, words=vocab, slots=[[slots[s][i] for s in range(len(bits))] for i in range(V)]), open(outp, "w"), ensure_ascii=False)
first = collections.defaultdict(list)
for i in torch.argsort(cnt, descending=True)[:1500].tolist(): first[slots[0][i]].append(vocab[i])
print("%d words, %d slots with alphabets %s" % (V, len(bits), [2 ** b for b in bits]))
for k in sorted(first)[:12]: print("first slot = %2d: %s" % (k, " ".join(first[k][:14])))
