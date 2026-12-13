"""Print what gemmafast gen wrote, one block per stream.   Usage: python3 gw_decode.py <model folder> <prompt.bin> <out.bin>"""
import sys, struct
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
p = open(sys.argv[2], "rb").read(); n = struct.unpack("<i", p[:4])[0]; prompt = tok.decode(struct.unpack("<%di" % n, p[4:4 + 4 * n]), skip_special_tokens=True)
o = open(sys.argv[3], "rb").read(); B, N = struct.unpack("<2i", o[:8])
for b in range(B):
    ids = struct.unpack("<%di" % N, o[8 + 4 * N * b: 8 + 4 * N * (b + 1)])
    print("--- stream %d ---" % (b + 1)); print("[" + prompt + "]" + tok.decode(ids, skip_special_tokens=True)); print()
