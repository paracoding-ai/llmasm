"""Conversion experiments on an existing model (Gemma 3 270M), with no training.

The model's weights are used exactly as they are. Parts of how they are *run* are swapped for cheaper forms and the cost in
quality is measured on held-out text:
  exact      attention recomputed here from the model's own weights; must match the library to rounding error
  pos        an attention head replaced by a fixed fading pattern over how far back a word is (what a ringing string computes),
             measured from the head's own behaviour on other text
  quiet      in each mixing block only the k most active hidden units do any work
Usage: python3 lab.py <model folder> <validation parquet> <train parquet> <experiment> [args]
"""
import sys, math, time, json, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.gemma3 import modeling_gemma3 as M

torch.set_num_threads(int(__import__("os").environ.get("THREADS", "4"))); torch.manual_seed(0)
mdir, valp, trainp, exp = sys.argv[1:5]; args = sys.argv[5:]
T = 512; NWIN = int(__import__("os").environ.get("NWIN", "24")); NCAL = int(__import__("os").environ.get("NCAL", "12"))
tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval()
cfg = model.config; L, H, HD = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.head_dim

def windows(path, n, skip=0):
    """n windows of T tokens of running text (each starts with the model's start token)"""
    rows = pq.ParquetFile(path).read_row_group(0, columns=["text"]).column(0).to_pylist(); text = "".join(rows[skip:skip + 6000])
    ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids[0]; out = []
    for i in range(n): out.append(torch.cat([torch.tensor([cfg.bos_token_id]), ids[i * (T - 1):(i + 1) * (T - 1)]]))
    return torch.stack(out)

MODE = {}            # (layer, head) -> "exact" | "pos" ; missing means exact
PROF = {}            # (layer, head) -> (pattern over distance back [T], share given to the start token at each position [T])
STATS = None         # when set: collect each head's attention by distance
QUIET = 0            # hidden units kept in each mixing block (0 = all)
QUIET_BY = "gate"    # choose them by the gate alone (so the rest of the block can be skipped) or by the full product
OWN = True           # use this file's attention instead of the library's
SHARP = 0            # keep only each head's SHARP strongest look-backs exactly (0 = keep all)
REST = "drop"        # what happens to the rest of the head's attention: "drop" (rescale the kept ones) or "strings" (spread it by the head's fixed distance pattern)

def my_attention(self, hidden_states, position_embeddings=None, attention_mask=None, **kw):
    if not OWN: return ORIG_ATT(self, hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, **kw)
    B, Tn, _ = hidden_states.shape; l = self.layer_idx
    q = self.q_norm(self.q_proj(hidden_states).view(B, Tn, -1, HD).transpose(1, 2)); k = self.k_norm(self.k_proj(hidden_states).view(B, Tn, -1, HD).transpose(1, 2))
    v = self.v_proj(hidden_states).view(B, Tn, -1, HD).transpose(1, 2); cos, sin = position_embeddings; q, k = M.apply_rotary_pos_emb(q, k, cos, sin)
    k = k.repeat_interleave(self.num_key_value_groups, 1); v = v.repeat_interleave(self.num_key_value_groups, 1)
    s = (q @ k.transpose(-1, -2)) * self.scaling; future = torch.triu(torch.ones(Tn, Tn, dtype=torch.bool), 1)
    if self.sliding_window is not None and Tn > self.sliding_window: future = future | torch.tril(torch.ones(Tn, Tn, dtype=torch.bool), -self.sliding_window)
    w = s.masked_fill(future, float("-inf")).softmax(-1)                                  # (B, heads, T, T)
    if STATS is not None:
        lag = (torch.arange(Tn)[:, None] - torch.arange(Tn)[None, :]).clamp(min=0)
        for h in range(H):
            a = w[:, h].mean(0); body = a.clone(); body[:, 0] = 0                       # the start token is kept apart
            STATS["lag"][l, h].index_add_(0, lag.reshape(-1), body.reshape(-1)); STATS["bos"][l, h] += a[:, 0]; STATS["n"][l, h] += 1
    for h in range(H):
        if MODE.get((l, h)) == "pos": w[:, h] = pos_weights(l, h, Tn)[None]
        if SCORE is not None and (l, h) in PROF: SCORE[(l, h)] = SCORE.get((l, h), 0) + float(0.5 * (w[:, h] - pos_weights(l, h, Tn)[None]).abs().sum(-1).mean())
    if SHARP:
        kk = min(SHARP, Tn); vals, idx = w.topk(kk, dim=-1); keep = torch.zeros_like(w).scatter_(-1, idx, vals)
        if REST == "drop": w = keep / keep.sum(-1, keepdim=True)
        else:
            pw = torch.stack([pos_weights(l, h, Tn) for h in range(H)])[None]; w = keep + (1 - keep.sum(-1, keepdim=True)) * pw
    out = (w @ v).transpose(1, 2).reshape(B, Tn, -1)
    return self.o_proj(out), None

SCORE = None
def pos_weights(l, h, Tn):
    prof, bos = PROF[(l, h)]; lag = torch.arange(Tn)[:, None] - torch.arange(Tn)[None, :]
    w = torch.where(lag >= 0, prof[lag.clamp(min=0)], torch.zeros(()))
    w[:, 0] = 0; w = w / w.sum(-1, keepdim=True).clamp(min=1e-9) * (1 - bos[:Tn, None]); w[:, 0] = bos[:Tn]; w[0, 0] = 1.0
    return w

def my_mlp(self, x):
    g = self.act_fn(self.gate_proj(x)); h = g * self.up_proj(x)
    if QUIET and QUIET < h.shape[-1]:
        a = (g if QUIET_BY == "gate" else h).abs(); th = torch.topk(a, QUIET, dim=-1).values[..., -1:]; h = h * (a >= th)
    if GSTAT is not None: GSTAT.append((g.abs() < 0.05).float().mean().item())
    return self.down_proj(h)

GSTAT = None
ORIG_ATT = M.Gemma3Attention.forward; M.Gemma3Attention.forward = my_attention; M.Gemma3MLP.forward = my_mlp

@torch.no_grad()
def bits(wins):
    tot, n = 0.0, 0
    for i in range(0, len(wins), 4):
        x = wins[i:i + 4]; lg = model(input_ids=x).logits[:, :-1]; tot += F.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1), reduction="sum").item(); n += x[:, 1:].numel()
    return tot / n / math.log(2)

def say(name, b, base=None): print("%-58s %.3f bits per token, %7.2f choices per token%s" % (name, b, 2 ** b, "" if base is None else "  (%+.1f%%)" % (100 * (2 ** (b - base) - 1))), flush=True)

t0 = time.time(); val = windows(valp, NWIN); cal = windows(trainp, NCAL)
print("%d layers, %d heads each; %d test tokens, %d tokens for measuring patterns" % (L, H, val.numel(), cal.numel()), flush=True)

if exp == "check":
    OWN = False; a = bits(val[:8]); OWN = True; b = bits(val[:8]); say("library attention", a); say("this file's attention", b, a)

def measure_patterns():
    global STATS
    STATS = dict(lag=torch.zeros(L, H, T), bos=torch.zeros(L, H, T), n=torch.zeros(L, H))
    with torch.no_grad():
        for i in range(0, len(cal), 4): model(input_ids=cal[i:i + 4])
    cnt = (T - torch.arange(T)).float()                                                    # how many positions can look that far back
    for l in range(L):
        for h in range(H):
            PROF[(l, h)] = (STATS["lag"][l, h] / STATS["n"][l, h] / cnt, STATS["bos"][l, h] / STATS["n"][l, h])
    STATS = None

if exp == "heads":
    # how much of each head is a fixed pattern over distance, and what replacing heads by that pattern costs
    measure_patterns(); base = bits(val); say("model as it is", base)
    SCORE = {}; bits(val[:8]); miss = {k: v / 2 for k, v in SCORE.items()}; SCORE = None      # share of attention the pattern gets wrong (0 = none, 1 = all)
    order = sorted(miss, key=miss.get)
    print("share of each head's attention that a fixed distance pattern gets wrong, layer by layer (4 heads each):")
    for l in range(L): print("  layer %2d: %s" % (l, "  ".join("%.2f" % miss[(l, h)] for h in range(H))))
    json.dump({"%d.%d" % k: v for k, v in miss.items()}, open("heads_miss.json", "w"))
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        MODE.clear(); n = int(round(frac * L * H))
        for k in order[:n]: MODE[k] = "pos"
        say("%3d of %d heads replaced by their distance pattern" % (n, L * H), bits(val), base)
    MODE.clear()

if exp == "quiet":
    base = bits(val); say("model as it is", base); GSTAT = []; bits(val[:4]); print("hidden units whose gate is nearly shut (below 0.05): %.1f%%" % (100 * sum(GSTAT) / len(GSTAT))); GSTAT = None
    for by in ("gate", "product"):
        QUIET_BY = by
        for k in (1024, 512, 256, 128, 64):
            QUIET = k; say("mixing blocks keep %4d of %d units, chosen by the %s" % (k, cfg.intermediate_size, by), bits(val), base)
    QUIET = 0
if exp == "sharp":
    # attention as a few exact look-ups plus a background: how many look-ups does each head really need?
    measure_patterns(); base = bits(val); say("model as it is", base)
    for rest in ("drop", "strings"):
        REST = rest
        for k in (1, 2, 4, 8, 16, 32):
            SHARP = k; say("each head keeps its %2d strongest look-backs, rest %s" % (k, "dropped" if rest == "drop" else "spread by its distance pattern"), bits(val), base)
    SHARP = 0
if exp == "rank":
    # Can Gemma's weights be re-expressed in any other set of axes (Fourier or otherwise) so that fewer numbers carry them?
    # The best possible re-expression of a matrix, for keeping the most with the fewest numbers, is its singular value
    # decomposition, so this is the ceiling for every such transformation. Keep a share of each matrix's axes and score.
    base = bits(val); say("model as it is", base); mats = []
    for layer in model.model.layers:
        a, m = layer.self_attn, layer.mlp
        for lin in (a.q_proj, a.k_proj, a.v_proj, a.o_proj, m.gate_proj, m.up_proj, m.down_proj): mats.append(lin)
    orig = [l.weight.data.clone() for l in mats]; dec = [torch.linalg.svd(w, full_matrices=False) for w in orig]
    for share in (0.5, 0.9, 0.99):
        need = sum(float((torch.cumsum(S ** 2, 0) / (S ** 2).sum() < share).sum() + 1) / len(S) for _, S, _ in dec) / len(dec)
        print("to keep %.0f%% of a matrix's strength you need on average %.0f%% of its axes" % (100 * share, 100 * need), flush=True)
    for frac in (0.75, 0.5, 0.25):
        for l, (U, S, Vh) in zip(mats, dec):
            r = max(1, int(frac * len(S))); l.weight.data = (U[:, :r] * S[:r]) @ Vh[:r]
        say("every matrix rebuilt from its strongest %d%% of axes" % (100 * frac), bits(val), base)
    for l, w in zip(mats, orig): l.weight.data = w
print("done in %.0fs" % (time.time() - t0))
