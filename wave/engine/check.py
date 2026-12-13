"""Compare the engine with PyTorch on the same 64 words: the cost of each next word must agree.
Usage: python3 evalfile.py <checkpoint> <engine model file> <data folder>"""
import os, sys, subprocess, struct, numpy as np, torch
pt, binf, data = sys.argv[1], sys.argv[2], sys.argv[3]
ck = torch.load(pt, weights_only=False)
for k, v in ck["cfg"].items(): os.environ[k] = str(int(v)) if isinstance(v, bool) else str(v)
sys.argv = ["train.py", data]; sys.path.insert(0, "code")
import train as S
S.model.load_state_dict(ck["state"]); S.model.eval(); m = S.model
ids = S.val[2000:2064]; n = S.NOTE[S.OUT]; ch = m.ch[S.OUT]; nin = S.NOTE["slot"]
with torch.no_grad():
    h = m.body(m.waves(ids)[None])[0]; rot = ch.rot(); ref = []
    for t in range(63):
        y = int(ids[t + 1]); pre = torch.zeros(1, S.K, dtype=torch.cfloat); nats = 0.0
        for p in range(int(n.n_out[y])):
            sc = m.walk.scores(h[t:t + 1], pre, torch.tensor([p]), ch.C, m.temp)[0]; tgt = int(n.tab[y, p])
            nats += float(torch.logsumexp(sc, 0) - sc[tgt])
            if p < int(n.n_in[y]): pre = pre + torch.view_as_complex(ch.C[tgt])[None] * rot[p][None]
        ref.append(nats)
ref = np.array(ref)
import json; json.dump(dict(words=[S.vocab[i] for i in ids.tolist()], nats=ref.tolist()), open("engine/check_words.json", "w"))
with open("engine/words.bin", "wb") as f:
    f.write(struct.pack("<i", 64))
    for i in ids.tolist():
        k = int(nin.n_in[i]); f.write(struct.pack("<i", k)); f.write(struct.pack("<%di" % k, *nin.tab[i, :k].tolist()))
        if S.OUT == "code": f.write(struct.pack("<%di" % n.P, *n.tab[i].tolist()))
for exe in ("waveengine_c", "waveengine_asm"):
    subprocess.run(["engine/" + exe, binf, "check", "engine/words.bin", "engine/out.bin"], check=True)
    got = np.fromfile("engine/out.bin", dtype="<f4")
    print("%s: largest difference from PyTorch %.2e nats per word (average word costs %.2f nats)" % (exe, np.abs(got - ref).max(), ref.mean()))
