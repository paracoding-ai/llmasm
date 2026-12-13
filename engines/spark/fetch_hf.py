# Range-fetch chosen tensors of a Hugging Face safetensors model into one small safetensors file (local checks).
# usage: python3 fetch_hf.py REPO INDEX.json OUTFILE REGEX
import json, re, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
repo, idx, out, pat = sys.argv[1], sys.argv[2], sys.argv[3], re.compile(sys.argv[4])
R = "https://huggingface.co/%s/resolve/main/" % repo
def rng(f, a, b):
    for t in range(4):   # a dropped connection (curl 55/56) is retried here; curl --retry only covers some errors
        r = subprocess.run(["curl", "-sfL", "--retry", "5", "-r", "%d-%d" % (a, b - 1), R + f], capture_output=True)
        if r.returncode == 0 and len(r.stdout) == b - a: return r.stdout
    raise RuntimeError("range %s %d-%d failed: rc %d, %d bytes" % (f, a, b, r.returncode, len(r.stdout)))
wm = json.load(open(idx))["weight_map"]; files = sorted(set(f for k, f in wm.items() if pat.search(k)))
hdr = {}
for f in files:
    n = struct.unpack("<Q", rng(f, 0, 8))[0]; h = json.loads(rng(f, 8, 8 + n)); h.pop("__metadata__", None)
    for k, v in h.items():
        if pat.search(k): hdr[k] = (f, 8 + n, v)
names = sorted(hdr); meta = {}; off = 0
for k in names:
    f, base, v = hdr[k]; a, b = v["data_offsets"]; meta[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + b - a]}; off += b - a
hb = json.dumps(meta).encode(); hb += b" " * (-len(hb) % 8)
def chunks(k):
    f, base, v = hdr[k]; a, b = v["data_offsets"]; CH = 32 << 20
    return [(f, base + s, base + min(b, s + CH)) for s in range(a, b, CH)]
with open(out, "wb") as o, ThreadPoolExecutor(16) as ex:
    o.write(struct.pack("<Q", len(hb))); o.write(hb)
    allc = [c for k in names for c in chunks(k)]
    for i in range(0, len(allc), 32):   # bounded read-ahead: 32 chunks of 32 MB in memory, written in order
        for data in ex.map(lambda c: rng(*c), allc[i:i + 32]): o.write(data)
print("wrote", out, len(names), "tensors", off, "bytes")
