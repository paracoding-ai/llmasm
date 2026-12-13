"""How many tokens per pass would copy-drafting accept on real logged conversations, with a small window and with a big index?

Replays the assistant messages of the gateway's conversation threads in order. At each point the "draft" is the text that
followed the longest earlier match of the last few tokens (at least 3), up to K tokens; the tokens that agree with what
the model really wrote are accepted, and the model's own next token is added (as in the engine's copy guesses).
  window   matches are looked for in the conversation so far (everything before this point, the last 65,536 tokens)
  index    the same plus a large text index held in memory (knowledge-base runs, the repository's own text, solved tasks)
No model is run: this counts what a pass would have accepted. Tokens are Gemma 3's (a stand-in for Gemma 4's tokenizer).
Usage: python3 draft_index.py <tokenizer folder> <thread.jsonl ...> -- <extra text files ...>
"""
import sys, json
from transformers import AutoTokenizer
a = sys.argv[1:]; tok = AutoTokenizer.from_pretrained(a[0]); sep = a.index("--"); threads, extras = a[1:sep], a[sep + 1:]; K, MINM, WIN = 16, 3, 65536
enc = lambda s: tok(s, add_special_tokens=False).input_ids
class Index:
    def __init__(s): s.t = []; s.h = {}
    def add(s, ids):
        for x in ids:
            s.t.append(x); n = len(s.t)
            if n >= MINM + 1: s.h.setdefault(tuple(s.t[n - 1 - MINM:n - 1]), []).append(n - 1)      # key = the 3 tokens before position n-1
    def draft(s, ctx, lo=0):
        if len(ctx) < MINM: return []
        best, bl = -1, 0
        for p in reversed(s.h.get(tuple(ctx[-MINM:]), [])[-24:]):
            if p < lo: break
            l = MINM
            while l < 32 and l < len(ctx) and p - 1 - l >= 0 and s.t[p - 1 - l] == ctx[-1 - l]: l += 1
            if l > bl: best, bl = p, l
        return s.t[best:best + K] if best >= 0 else []
big = Index()
for f in extras:
    txt = open(f, errors="replace").read()
    for i in range(0, len(txt), 200000): big.add(enc(txt[i:i + 200000]))
print(f"index: {len(big.t):,} tokens of extra text", flush=True)
msgs = []
for f in threads:
    for l in open(f, errors="replace"):
        try: d = json.loads(l)
        except Exception: continue
        for m in d.get("seq", []):
            body = (m.get("content") or "") + ("".join(json.dumps(c) for c in m.get("tool_calls") or []))
            if body: msgs.append((m.get("role"), bool(m.get("tool_calls")), body))
conv = Index(); stats = {}
def run(G, use_big, ctx0):
    i = passes = 0; ctx = list(ctx0)
    while i < len(G):
        d = conv.draft(ctx, max(0, len(conv.t) - WIN)); own = 0
        # the engine also copies from what this message has written so far; conv does not hold it yet, so look in ctx itself
        if use_big:
            d2 = big.draft(ctx)
            def acc(dr): n = 0; [None for _ in iter(int, 1) if False]; return n
            a1 = 0
            while a1 < len(d) and i + a1 < len(G) and d[a1] == G[i + a1]: a1 += 1
            a2 = 0
            while a2 < len(d2) and i + a2 < len(G) and d2[a2] == G[i + a2]: a2 += 1
            n = max(a1, a2)                    # a tree with two branches: whichever source was right for longer
        else:
            n = 0
            while n < len(d) and i + n < len(G) and d[n] == G[i + n]: n += 1
        step = min(n + 1, len(G) - i); ctx += G[i:i + step]; i += step; passes += 1
    return passes
for role, tool, body in msgs:
    G = enc(body)
    if role == "assistant" and len(G) >= 8:
        kind = "tool calls" if tool else "prose"; ctx0 = conv.t[-64:]
        for name, ub in (("window", False), ("index", True)):
            s = stats.setdefault((kind, name), [0, 0]); s[0] += len(G); s[1] += run(G, ub, ctx0)
    conv.add(G)
for kind in ("tool calls", "prose"):
    for name in ("window", "index"):
        if (kind, name) in stats: n, p = stats[(kind, name)]; print(f"{kind}, {name}: {n:,} tokens written in {p:,} passes = {n / p:.2f} tokens per pass")
tn = sum(v[0] for k, v in stats.items() if k[1] == "window")
for name in ("window", "index"): p = sum(v[1] for k, v in stats.items() if k[1] == name); print(f"all assistant messages, {name}: {tn / max(p, 1):.2f} tokens per pass")
