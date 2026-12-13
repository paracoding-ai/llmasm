# Range-fetch chosen Glimmer tensors from Hugging Face into one small safetensors file (for local engine/reference checks).
# usage: python3 fetch_glim.py OUTFILE REGEX
import json, re, struct, subprocess, sys
R = "https://huggingface.co/meta-models/Muse-Glimmer-30B/resolve/main/"
out, pat = sys.argv[1], re.compile(sys.argv[2])
def rng(f, a, b):
    return subprocess.run(["curl", "-sfL", "-r", f"{a}-{b-1}", R + f], check=True, capture_output=True).stdout
hdr = {}
for f in ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]:
    n = struct.unpack("<Q", rng(f, 0, 8))[0]
    h = json.loads(rng(f, 8, 8 + n)); h.pop("__metadata__", None)
    for k, v in h.items():
        if pat.search(k): hdr[k] = (f, 8 + n, v)
names = sorted(hdr); meta = {}; off = 0
for k in names:
    f, base, v = hdr[k]; a, b = v["data_offsets"]
    meta[k] = {"dtype": v["dtype"], "shape": v["shape"], "data_offsets": [off, off + b - a]}; off += b - a
hb = json.dumps(meta).encode(); hb += b" " * (-len(hb) % 8)
with open(out, "wb") as o:
    o.write(struct.pack("<Q", len(hb))); o.write(hb)
    for k in names:
        f, base, v = hdr[k]; a, b = v["data_offsets"]
        CH = 256 << 20
        for s in range(a, b, CH):
            o.write(rng(f, base + s, base + min(b, s + CH)))
        print(k, v["dtype"], v["shape"], flush=True)
print("wrote", out, off, "bytes")
