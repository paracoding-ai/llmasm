"""Compare the engine with PyTorch on the same 64 words: the cost of each next word must agree.
Usage: python3 evalfile.py <checkpoint> <engine model file> <data folder>"""
import os, sys, subprocess, struct, numpy as np, torch
pt, binf, data = sys.argv[1], sys.argv[2], sys.argv[3]; NW, OUTF = int(sys.argv[4]), sys.argv[5]; ARGV = list(sys.argv)
ck = torch.load(pt, weights_only=False)
for k, v in ck["cfg"].items(): os.environ[k] = str(int(v)) if isinstance(v, bool) else str(v)
sys.argv = ["train.py", data]; sys.path.insert(0, "code")
import train as S
S.model.load_state_dict(ck["state"]); S.model.eval(); m = S.model
n = S.NOTE[S.OUT]; ch = m.ch[S.OUT]; nin = S.NOTE["slot"]
# write the first N validation words for the engine's eval mode
if len(ARGV) > 6:       # a sixth argument names a text file to use instead (tokens separated by spaces, one paragraph per line)
    TEXT = open(ARGV[6], encoding="utf-8").read().replace("\n", " <eos> ").split(); src = torch.tensor([S.lut.get(w, 0) for w in TEXT]); N = len(src); ids = src
else:
    src = S.train if NW < 0 else S.val; N = len(src) if NW < 0 else NW; ids = src[:N]      # a negative word count means: all of the training text
with open(OUTF, "wb") as f:
    f.write(struct.pack("<i", N))
    for i in ids.tolist():
        k = int(nin.n_in[i]); f.write(struct.pack("<i", k)); f.write(struct.pack("<%di" % k, *nin.tab[i, :k].tolist()))
        f.write(struct.pack("<%di" % n.P, *n.tab[i].tolist()))
print("wrote", OUTF, N, "words")
