"""Depth as time, with no training: how close are Gemma's own layers to "the same rule applied again and again"?

For every layer l, Gemma is scored with layer l+1 replaced by a second run of layer l (weights untouched), next to Gemma
with layer l+1 simply removed. If repeating a layer is much better than removing its neighbour, neighbouring layers do
similar work and one shared layer has an easy job. Also tried: layers 6-9 as one layer run four times.

Usage: python3 repeat.py <model folder> <validation parquet>          Environment: NVAL (24)  THREADS (4)
"""
import sys, os, math, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
NVAL, T = int(os.environ.get("NVAL", "24")), 512; torch.set_num_threads(int(os.environ.get("THREADS", "4")))
mdir, valp = sys.argv[1:3]; tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval(); cfg = model.config
layers = model.model.layers; L = len(layers)
def say(*a): print(*a, flush=True)
rows = pq.read_table(valp, columns=["text"]).column(0).to_pylist(); ids = torch.tensor(tok("".join(rows[:2000]), add_special_tokens=False).input_ids)
va = torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), ids[j * (T - 1):(j + 1) * (T - 1)]]) for j in range(NVAL)])
MAP = {}            # layer -> the layer whose weights run in its place, or None to remove it
def make(i):
    def hook(mod, args, kwargs, out):
        src = MAP.get(i, i)
        if src == i: return out
        if src is None: h = args[0] if args else kwargs["hidden_states"]; return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h
        return layers[src](*args, **kwargs)
    return hook
for i in range(L): layers[i].register_forward_hook(make(i), with_kwargs=True)
@torch.no_grad()
def score(m):
    global MAP; MAP = m; tot = 0
    for i in range(0, len(va), 8): lg = model(va[i:i + 8], use_cache=False).logits; tot += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), va[i:i + 8][:, 1:].reshape(-1), reduction="sum").item()
    return math.exp(tot / (len(va) * (T - 1)))
base = score({}); say(f"Gemma as it is: {base:.2f} choices per token")
for l in range(L - 1):
    rep, rem = score({l + 1: l}), score({l + 1: None}); say(f"layer {l + 1}: replaced by a second run of layer {l}: {rep:.2f}   removed: {rem:.2f}")
for src in (6, 7, 8, 9): say(f"layers 6-9 all run as layer {src}: {score({i: src for i in range(6, 10)}):.2f}")
say(f"layers 6-9 removed: {score({i: None for i in range(6, 10)}):.2f}")
say("DONE")
