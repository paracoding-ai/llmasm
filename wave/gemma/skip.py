"""Switches, with no training: for each word, how many of Gemma's later layers actually matter?

Step 1. For every layer from FIRST on, Gemma is run with that layer removed, and for every word the change in Gemma's own
        next-word guesses is measured (how far the guesses move; the true next word is not looked at).
Step 2. A layer is then switched off for exactly the words where removing it moved the guesses by less than a threshold,
        all layers at once, and the whole model is scored. A switched-off word passes through that layer unchanged.
This is a best case: the switch here knows the effect of each layer because the layer was run to find out. A real switch
would have to guess from the stream beforehand and would do worse. The interaction of several layers switched off for the
same word IS measured honestly, since the final score is of the model with all of them off together.

Usage: python3 skip.py <model folder> <validation parquet>       Environment: NVAL (24)  FIRST (6)  THREADS (4)
"""
import sys, os, math, torch, torch.nn.functional as F, pyarrow.parquet as pq
from transformers import AutoTokenizer, AutoModelForCausalLM
NVAL, FIRST, T, BS = int(os.environ.get("NVAL", "24")), int(os.environ.get("FIRST", "6")), 512, 4; torch.set_num_threads(int(os.environ.get("THREADS", "4")))
mdir, valp = sys.argv[1:3]; tok = AutoTokenizer.from_pretrained(mdir); model = AutoModelForCausalLM.from_pretrained(mdir, torch_dtype=torch.float32).eval(); cfg = model.config
layers = model.model.layers; L = len(layers); LS = list(range(FIRST, L))
def say(*a): print(*a, flush=True)
rows = pq.read_table(valp, columns=["text"]).column(0).to_pylist(); ids = torch.tensor(tok("".join(rows[:2000]), add_special_tokens=False).input_ids)
va = torch.stack([torch.cat([torch.tensor([cfg.bos_token_id]), ids[j * (T - 1):(j + 1) * (T - 1)]]) for j in range(NVAL)])
OFF = {}            # layer -> None (run as usual), True (removed for every word), or a mask [windows in this batch, T] of words to switch off
def make(i):
    def hook(mod, args, kwargs, out):
        m = OFF.get(i)
        if m is None: return out
        h = args[0] if args else kwargs["hidden_states"]; o = out[0] if isinstance(out, tuple) else out
        new = h if m is True else torch.where(m[:, :, None], h, o)
        return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
    return hook
for i in range(L): layers[i].register_forward_hook(make(i), with_kwargs=True)
move = torch.zeros(L, NVAL, T); base = 0.0
with torch.no_grad():
    for i in range(0, NVAL, BS):
        OFF = {}; lp = F.log_softmax(model(va[i:i + BS], use_cache=False).logits, -1); base += -lp[:, :-1].gather(-1, va[i:i + BS][:, 1:, None]).sum().item(); p = lp.exp()
        for l in LS:
            OFF = {l: True}; lq = F.log_softmax(model(va[i:i + BS], use_cache=False).logits, -1); move[l, i:i + BS] = (p * (lp - lq)).sum(-1); del lq
        del lp, p; say(f"measured windows {i + 1}-{i + BS}")
say(f"Gemma as it is: {math.exp(base / (NVAL * (T - 1))):.2f} choices per token")
for l in LS: say(f"layer {l}: removing it moves the guesses by less than 0.01 for {100 * (move[l] < 0.01).float().mean():.0f}% of words, less than 0.03 for {100 * (move[l] < 0.03).float().mean():.0f}%, less than 0.1 for {100 * (move[l] < 0.1).float().mean():.0f}%  (typical word: {move[l].median():.3f})")
for th in (0.003, 0.01, 0.03, 0.1):
    tot = 0.0
    with torch.no_grad():
        for i in range(0, NVAL, BS):
            OFF = {l: move[l, i:i + BS] < th for l in LS}; lp = F.log_softmax(model(va[i:i + BS], use_cache=False).logits, -1); tot += -lp[:, :-1].gather(-1, va[i:i + BS][:, 1:, None]).sum().item(); del lp
    off = torch.stack([move[l] < th for l in LS]).float(); per = off.sum(0)
    say(f"threshold {th}: {100 * off.mean():.0f}% of the layer runs from layer {FIRST} on switched off ({per.mean():.1f} of {len(LS)} layers per word; {100 * (per >= len(LS) / 2).float().mean():.0f}% of words lose half or more): {math.exp(tot / (NVAL * (T - 1))):.2f} choices per token")
say("DONE")
