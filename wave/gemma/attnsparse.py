"""How many earlier words does attention really need?  (room check for an evolved attention-reading picker)

Oracle test (a perfect picker): every query keeps only its k highest-weight earlier positions (weights renormalised), in every
layer, on 2,048-word windows; Gemma is scored.  Also, per layer: how many positions hold 90% of a query's attention (median).
Usage: python3 attnsparse.py <model folder> <validation parquet>     Environment: NVAL (12) T (2048) THREADS (4)
"""
import sys, os, math, torch, torch.nn as nn, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.gemma3 import modeling_gemma3 as m
NVAL, T = int(os.environ.get("NVAL", "12")), int(os.environ.get("T", "2048")); torch.set_num_threads(int(os.environ.get("THREADS", "4")))
KEEP = None; STATS = {}
def topk_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, softcap=None, **kw):
    if scaling is None: scaling = module.head_dim ** -0.5
    k_ = m.repeat_kv(key, module.num_key_value_groups); v_ = m.repeat_kv(value, module.num_key_value_groups)
    w = torch.matmul(query, k_.transpose(2, 3)) * scaling
    if softcap is not None: w = torch.tanh(w / softcap) * softcap
    if attention_mask is not None: w = w + attention_mask[:, :, :, : k_.shape[-2]]
    p = torch.softmax(w, -1, dtype=torch.float32)
    if KEEP is None:
        srt = p.sort(-1, descending=True).values.cumsum(-1); n90 = (srt < 0.9).sum(-1) + 1
        STATS.setdefault(module.layer_idx, []).append(n90[..., T // 2:].float().median().item())
    elif KEEP < p.shape[-1]:
        idx = p.topk(KEEP, -1).indices; p = torch.zeros_like(p).scatter(-1, idx, p.gather(-1, idx)); p = p / p.sum(-1, keepdim=True)
    return torch.matmul(p, v_).transpose(1, 2).contiguous(), None
m.ALL_ATTENTION_FUNCTIONS["eager"] = topk_attention; m.eager_attention_forward = topk_attention
mdir, valp = sys.argv[1:3]; tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32, attn_implementation="eager").eval(); cfg = model.config
def say(*a): print(*a, flush=True)
rows = pq.read_table(valp, columns=["text"]).column(0).to_pylist(); ids = tok("".join(rows), add_special_tokens=False).input_ids
va = torch.stack([torch.tensor([cfg.bos_token_id] + ids[j * (T - 1):(j + 1) * (T - 1)]) for j in range(NVAL)])
@torch.no_grad()
def score():
    t = 0
    for i in range(NVAL): lg = model(va[i:i + 1], use_cache=False).logits; t += F.cross_entropy(lg[0, :-1], va[i, 1:], reduction="sum").item()
    return math.exp(t / (NVAL * (T - 1)))
with torch.no_grad(): model(va[:1], use_cache=False)
glob = [i for i, t in enumerate(cfg.layer_types) if "full" in t] if hasattr(cfg, "layer_types") else []
for i in sorted(STATS): say(f"layer {i} ({'whole window' if i in glob else 'last 512 words'}): 90% of a query's attention sits on {STATS[i][0]:.0f} positions (median, second half of the window)")
say(f"Gemma as it is ({T}-word windows): {score():.2f} choices per token")
for k in (256, 128, 64, 32, 16, 8):
    KEEP = k; say(f"each query reads only its best {k} earlier positions, every layer (a perfect picker): {score():.2f} choices per token")
say("DONE")
