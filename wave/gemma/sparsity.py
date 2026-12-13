"""How many feed-forward neurons does each word really need?  (room check for an evolved neuron picker)

Oracle test (a perfect picker, which no real picker beats): in every layer, for every word, compute only the k% of the 2,048
neurons with the largest contribution |activation| x |output row|, drop the rest, and score Gemma.  Also: per layer, the share of
neurons needed to keep 90% / 99% of the feed-forward output (by size of the error vector).
Usage: python3 sparsity.py <model folder> <validation parquet>     Environment: NVAL (24) THREADS (4)
"""
import sys, os, math, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
NVAL, T = int(os.environ.get("NVAL", "24")), 512; torch.set_num_threads(int(os.environ.get("THREADS", "4")))
mdir, valp = sys.argv[1:3]; tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, dtype=torch.float32).eval(); cfg = model.config
layers = model.model.layers; L = len(layers)
def say(*a): print(*a, flush=True)
rows = pq.read_table(valp, columns=["text"]).column(0).to_pylist(); ids = tok("".join(rows), add_special_tokens=False).input_ids
va = torch.stack([torch.tensor([cfg.bos_token_id] + ids[j * (T - 1):(j + 1) * (T - 1)]) for j in range(NVAL)])
WN = [l.mlp.down_proj.weight.norm(dim=0) for l in layers]; FRAC = None; STATS = {}
def make(i):
    def pre(mod, a):
        act = a[0]; c = act.abs() * WN[i]
        if FRAC is None:            # statistics: neurons needed for 90% / 99% of the output
            full = act @ mod.weight.T; srt = c.sort(-1, descending=True).indices
            for q in (0.9, 0.99):
                lo, hi = 1, act.shape[-1]
                while lo < hi:
                    k = (lo + hi) // 2; m = torch.zeros_like(act).scatter(-1, srt[..., :k], 1.0)
                    err = ((act * m) @ mod.weight.T - full).norm(dim=-1) / (full.norm(dim=-1) + 1e-9)
                    if err.median() <= 1 - q: hi = k
                    else: lo = k + 1
                STATS.setdefault((i, q), []).append(lo)
            return None
        k = max(1, int(FRAC * act.shape[-1])); idx = c.topk(k, -1).indices
        return (torch.zeros_like(act).scatter(-1, idx, act.gather(-1, idx)),)
    return pre
for i in range(L): layers[i].mlp.down_proj.register_forward_pre_hook(make(i))
@torch.no_grad()
def score(n=NVAL):
    t = 0
    for i in range(0, n, 4): lg = model(va[i:i + 4], use_cache=False).logits; t += F.cross_entropy(lg[:, :-1].reshape(-1, lg.shape[-1]), va[i:i + 4][:, 1:].reshape(-1), reduction="sum").item()
    return math.exp(t / (n * (T - 1)))
with torch.no_grad(): model(va[:4], use_cache=False)
for i in range(L): say(f"layer {i}: a typical word needs {100 * STATS[(i, 0.9)][0] / 2048:.0f}% of the neurons for 90% of the feed-forward output, {100 * STATS[(i, 0.99)][0] / 2048:.0f}% for 99%")
FRAC = 1.0; say(f"Gemma as it is: {score():.2f} choices per token")
for f in (0.5, 0.3, 0.2, 0.1, 0.05):
    FRAC = f; say(f"only the best {100 * f:.0f}% of neurons per word, every layer (a perfect picker): {score():.2f} choices per token")
say("DONE")
