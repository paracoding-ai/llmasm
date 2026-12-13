"""Write Gemma 3's weights, unchanged, in the plain layout gemmawave.c reads, plus a stretch of test tokens and the
reference cost of each next token from the standard implementation.
Usage: python3 gw_export.py <model folder> <validation parquet> <out.gw> <tokens.bin> <ref.bin> [number of tokens]"""
import sys, struct, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
mdir, valp, outp, tokp, refp = sys.argv[1:6]; N = int(sys.argv[6]) if len(sys.argv) > 6 else 400
tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32).eval(); c = model.config
def w(f, t): f.write(t.detach().to(torch.float32).contiguous().numpy().tobytes())
with open(outp, "wb") as f:
    f.write(struct.pack("<8i", 0x47574156, c.num_hidden_layers, c.hidden_size, c.num_attention_heads, c.head_dim, c.intermediate_size, c.vocab_size, c.sliding_window))
    f.write(struct.pack("<%di" % c.num_hidden_layers, *[int(t == "full_attention") for t in c.layer_types]))
    m = model.model; w(f, m.embed_tokens.weight)
    for ly in m.layers:
        a, p = ly.self_attn, ly.mlp
        w(f, 1 + ly.input_layernorm.weight); w(f, a.q_proj.weight); w(f, a.k_proj.weight); w(f, a.v_proj.weight); w(f, a.o_proj.weight); w(f, 1 + a.q_norm.weight); w(f, 1 + a.k_norm.weight)
        w(f, 1 + ly.post_attention_layernorm.weight); w(f, 1 + ly.pre_feedforward_layernorm.weight); w(f, p.gate_proj.weight); w(f, p.up_proj.weight); w(f, p.down_proj.weight); w(f, 1 + ly.post_feedforward_layernorm.weight)
    w(f, 1 + m.norm.weight)
rows = pq.ParquetFile(valp).read_row_group(0, columns=["text"]).column(0).to_pylist(); text = "".join(rows[:3000])
ids = torch.cat([torch.tensor([c.bos_token_id]), tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0][:N - 1]])
with torch.no_grad(): lg = model(input_ids=ids[None]).logits[0, :-1]
ref = F.cross_entropy(lg, ids[1:], reduction="none")
open(tokp, "wb").write(struct.pack("<i", len(ids)) + ids.to(torch.int32).numpy().tobytes()); open(refp, "wb").write(ref.to(torch.float32).numpy().tobytes())
print("wrote %s; %d test tokens; reference: %.3f bits per token" % (outp, len(ids), float(ref.mean()) / 0.6931471805599453))
