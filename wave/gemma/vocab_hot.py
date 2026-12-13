"""The vocabulary step: how many of Gemma's 262,144 words does English text actually need?

Words are ranked by how often they occur in a stretch of training text (WikiText-103, tokenised here). For a "hot set" of
the N commonest, measured on unseen validation text with Gemma itself:
  - how often the true next word is in the set
  - how often Gemma's own first choice is in the set
  - how much of Gemma's probability falls outside the set
  - choices per token if only the hot set is scored (probabilities rescaled over the set; a true word outside the set is
    charged as if it had probability one in a million)
Usage: python3 vocab_hot.py <model folder> <validation parquet> <train parquet> [out.npy]      Environment: NROWS (150000)  NVAL (24)
"""
import sys, os, math, numpy as np, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
NROWS, NVAL, T = int(os.environ.get("NROWS", "150000")), int(os.environ.get("NVAL", "24")), 512; torch.set_num_threads(4)
mdir, valp, trainp = sys.argv[1:4]; tok = AutoTokenizer.from_pretrained(mdir); V = len(tok)
def say(*a): print(*a, flush=True)
rows = pq.read_table(trainp, columns=["text"]).column(0).to_pylist()[:NROWS]; cnt = np.zeros(V + 1024, dtype=np.int64); n = 0
for i in range(0, len(rows), 2000):
    ids = np.asarray(tok("".join(rows[i:i + 2000]), add_special_tokens=False).input_ids); cnt += np.bincount(ids, minlength=len(cnt)); n += len(ids)
order = np.argsort(-cnt, kind="stable"); used = int((cnt > 0).sum()); say(f"{n / 1e6:.1f} million tokens of training text use {used:,} different words of {V:,}")
cum = np.cumsum(cnt[order]) / n
for N in (4096, 8192, 16384, 32768, 65536): say(f"the {N:,} commonest words cover {100 * cum[N - 1]:.3f}% of the training text")
if len(sys.argv) > 4: np.save(sys.argv[4], order.astype(np.int32))
model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval(); cfg = model.config
vrows = pq.read_table(valp, columns=["text"]).column(0).to_pylist(); ids = torch.tensor(tok("".join(vrows[:2000]), add_special_tokens=False).input_ids)
va = torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), ids[j * (T - 1):(j + 1) * (T - 1)]]) for j in range(NVAL)])
NS = (8192, 16384, 32768, 65536, 131072); rank = torch.empty(len(cnt), dtype=torch.long); rank[torch.from_numpy(order.copy())] = torch.arange(len(cnt))
st = {N: dict(true=0, top=0, out=0.0, nll=0.0) for N in NS}; full = 0.0; tot = 0
with torch.no_grad():
    for i in range(0, NVAL, 4):
        lg = model(va[i:i + 4], use_cache=False).logits[:, :-1].reshape(-1, model.config.vocab_size).float(); tgt = va[i:i + 4][:, 1:].reshape(-1); lp = F.log_softmax(lg, -1)
        full += -lp.gather(-1, tgt[:, None]).sum().item(); tot += len(tgt); top = lg.argmax(-1); p = lp.exp(); r = rank[:lg.shape[1]]
        for N in NS:
            hot = r < N; mass = p[:, hot].sum(-1); s = st[N]; tin = hot[tgt]; s["true"] += tin.sum().item(); s["top"] += hot[top].sum().item(); s["out"] += (1 - mass).sum().item()
            ll = lp.gather(-1, tgt[:, None])[:, 0] - mass.log(); s["nll"] += -(torch.where(tin, ll, torch.full_like(ll, math.log(1e-6)))).sum().item()
        del lg, lp, p
say(f"Gemma scoring all {V:,} words: {math.exp(full / tot):.2f} choices per token")
for N in NS:
    s = st[N]; say(f"hot set of {N:,}: true next word inside {100 * s['true'] / tot:.2f}%, Gemma's first choice inside {100 * s['top'] / tot:.2f}%, probability outside {100 * s['out'] / tot:.3f}%, choices per token {math.exp(s['nll'] / tot):.2f}")
say("DONE")
