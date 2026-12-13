"""Turn a piece of text into a token file for gemmafast gen.   Usage: python3 gw_prompt.py <model folder> <out.bin> "text" """
import sys, struct
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1]); ids = [tok.bos_token_id] + tok(sys.argv[3], add_special_tokens=False).input_ids
open(sys.argv[2], "wb").write(struct.pack("<i", len(ids)) + struct.pack("<%di" % len(ids), *ids)); print("wrote", sys.argv[2], len(ids), "tokens")
