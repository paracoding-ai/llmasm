"""Write a stretch of tokens for gemmawave.c from a WikiText parquet file.
Usage: python3 gw_tokens.py <model folder> <parquet> <out.bin> <number of tokens> [rows to skip]"""
import sys, struct, torch, pyarrow.parquet as pq
from transformers import AutoTokenizer
mdir, path, outp, N = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]); skip = int(sys.argv[5]) if len(sys.argv) > 5 else 0
tok = AutoTokenizer.from_pretrained(mdir); rows = pq.ParquetFile(path).read_row_group(0, columns=["text"]).column(0).to_pylist()
ids = tok("".join(rows[skip:skip + 4000]), add_special_tokens=False, return_tensors="pt").input_ids[0][:N - 1]
ids = torch.cat([torch.tensor([tok.bos_token_id]), ids]); open(outp, "wb").write(struct.pack("<i", len(ids)) + ids.to(torch.int32).numpy().tobytes()); print("wrote", outp, len(ids), "tokens")
