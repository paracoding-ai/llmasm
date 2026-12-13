"""n-grams as a draft TREE: at every step the index offers its w best next tokens for the current context, not one.

Replays logged assistant messages like draft_index.py. The tree is a "caterpillar": the best guess is followed for up to K
steps and, at each step, the next w-1 guesses are checked too as single extra branches. A pass accepts the run of correct
best guesses, plus one more token if a side branch was right where the run broke, plus the model's own next token.
Guesses for a context are the distinct tokens that followed its earlier occurrences (last 3 tokens must match), longest
match first, most recent first; taken from the conversation so far and from the large index. No model is run.
Usage: python3 draft_tree.py <tokenizer folder> <thread.jsonl ...> -- <extra text files ...>
"""
import sys, json
from transformers import AutoTokenizer
a = sys.argv[1:]; tok = AutoTokenizer.from_pretrained(a[0]); sep = a.index("--"); threads, extras = a[1:sep], a[sep + 1:]; MINM = 3
enc = lambda s: tok(s, add_special_tokens=False).input_ids
class Index:
    def __init__(s): s.t = []; s.h = {}
    def add(s, ids):
        for x in ids:
            s.t.append(x); n = len(s.t)
            if n >= MINM + 1: s.h.setdefault(tuple(s.t[n - 1 - MINM:n - 1]), []).append(n - 1)
    def cands(s, ctx):
        out = []
        for p in reversed(s.h.get(tuple(ctx[-MINM:]), [])[-32:]):
            l = MINM
            while l < 24 and l < len(ctx) and p - 1 - l >= 0 and s.t[p - 1 - l] == ctx[-1 - l]: l += 1
            out.append((l, p, s.t[p]))
        return out
big = Index()
for f in extras:
    txt = open(f, errors="replace").read()
    for i in range(0, len(txt), 200000): big.add(enc(txt[i:i + 200000]))
msgs = []
for f in threads:
    for l in open(f, errors="replace"):
        try: d = json.loads(l)
        except Exception: continue
        for m in d.get("seq", []):
            body = (m.get("content") or "") + ("".join(json.dumps(c) for c in m.get("tool_calls") or []))
            if body: msgs.append((m.get("role"), body))
conv = Index(); own = None
def guesses(ctx, w):
    c = sorted(conv.cands(ctx) + own.cands(ctx) + big.cands(ctx), key=lambda x: (-x[0], -x[1])); seen = []
    for _, _, t in c:
        if t not in seen: seen.append(t)
        if len(seen) == w: break
    return seen
SHAPES = ((16, 1), (16, 2), (8, 4), (32, 2), (16, 4)); stats = {s: [0, 0] for s in SHAPES}
for role, body in msgs:
    G = enc(body)
    if role == "assistant" and len(G) >= 8:
        for K, w in SHAPES:
            own = Index(); own.add(conv.t[-8:]); i = 0; ctx = conv.t[-8:]; passes = 0
            while i < len(G):
                n = 0; side = 0
                while n < K and i + n < len(G):
                    g = guesses(ctx + G[i:i + n], w)
                    if g and g[0] == G[i + n]: n += 1; continue
                    if G[i + n] in g[1:]: side = 1
                    break
                step = min(n + side + 1, len(G) - i); own.add(G[i:i + step]); ctx = ctx + G[i:i + step]; i += step; passes += 1
            stats[(K, w)][0] += len(G); stats[(K, w)][1] += passes
    conv.add(G)
for (K, w), (n, p) in stats.items(): print(f"depth {K}, {w} guess(es) per step ({K * w} checked per pass): {n / max(p, 1):.2f} tokens per pass")
