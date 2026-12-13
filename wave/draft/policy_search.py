"""AutoML-Zero for the draft-guessing policy (inner search), replayed on recorded traces (engine MODE 9).

At each pass the engine has read the conversation up to position t and knows the next token y0.  A policy builds the guesses
for the following tokens from: the draft model's greedy chain (8 deep, top 4 at each depth), 3-deep chains after its 2nd and
3rd first guesses, single alternatives (2nd-4th choice) at any depth, and copies from earlier text (this conversation and
earlier ones, like the engine's copy guesses and memory ring).  The target checks all guesses in one pass of T tokens; the
longest guessed path that matches what the target writes is kept, plus one token from the target itself.
Speed = tokens / (sum over passes of: measured verify time for T tokens + draft steps x measured draft-step time).
A policy is a small program: an ordered list of rules (source, settings, condition) and a cap on guesses; evolution
mutates it (change a setting, add / drop / reorder a rule).  "chain only" policies run on today's engine; policies with
branches need tree checking in the engine (not built yet), and are reported apart.
Usage: python3 policy_search.py <trace_out> <trace_in_gen> [minutes]       Environment: NTRAIN (10)  SEED (1)  POP (80)
"""
import sys, os, random, time, bisect, math
TR, TI = sys.argv[1], sys.argv[2]; MIN = float(sys.argv[3]) if len(sys.argv) > 3 else 10; NTRAIN = int(os.environ.get("NTRAIN", "10")); random.seed(int(os.environ.get("SEED", "1")))
SEQ = [list(map(int, l.split()))[2:] for l in open(TI) if l.strip()]
DATA, COST, DMS = {}, {}, None; cur = None
for l in open(TR):
    f = l.split()
    if not f: continue
    if f[0] == "S": it = int(f[1]); DATA[it] = {"R": int(f[2]), "N": int(f[3]), "P": {}}
    elif f[0] == "P": it, t = int(f[1]), int(f[2]); cur = {"A": int(f[3]), "D": [], "B": {2: [], 3: []}}; DATA[it]["P"][t] = cur
    elif f[0] == "D": cur["D"].append([(int(f[2 + 2 * j]), float(f[3 + 2 * j])) for j in range(4)])
    elif f[0] == "B": cur["B"][int(f[1])].append([(int(f[3]), float(f[4])), (int(f[5]), float(f[6]))])
    elif f[0] == "COST" and f[1] == "verify": COST[int(f[2])] = float(f[4])
    elif f[0] == "COST" and f[1] == "draft": DMS = float(f[3])
KS = sorted(COST)
def vcost(T):
    if T in COST: return COST[T]
    if T > KS[-1]: a, b = KS[-2], KS[-1]; return COST[b] + (COST[b] - COST[a]) / (b - a) * (T - b)
    i = bisect.bisect(KS, T); a, b = KS[i - 1], KS[i]; return COST[a] + (COST[b] - COST[a]) * (T - a) / (b - a)
ITS = sorted(it for it in DATA if len(DATA[it]["P"]) > 20 and len(DATA[it]["P"][min(DATA[it]["P"])]["D"]) == 8)
def agree(it): P = DATA[it]["P"]; s = SEQ[it]; return sum(1 for t, e in P.items() if t + 1 < len(s) and e["A"] == s[t + 1]) / len(P)
BAD = [it for it in ITS if agree(it) < 0.9]; ITS = [it for it in ITS if it not in BAD]   # a record that does not follow its text is broken
if BAD: print(f"left out (record does not follow its text): conversations {BAD}")
def copy_guess(hist, p, m, L, mem):
    """longest earlier match of the last tokens (>= m) in this text, else in earlier texts (mem); -> following tokens"""
    best, bj = 0, -1
    for j in range(p - 1, m - 2, -1):
        if hist[j] != hist[p]: continue
        k = 1
        while k < 32 and j - k >= 0 and hist[j - k] == hist[p - k]: k += 1
        if k > best: best, bj = k, j
        if k >= 32: break
    if best >= m: return hist[bj + 1: min(bj + 1 + min(L, 2 * best), p + 1)]
    key = tuple(hist[p - 2:p + 1])
    if mem is not None and key in mem: s, j = mem[key]; return s[j + 1: j + 1 + min(L, 6)]
    return []
def build_mem(its):
    mem = {}
    for it in its:
        s = SEQ[it]
        for j in range(2, len(s) - 1): mem[tuple(s[j - 2:j + 1])] = (s, j)
    return mem
RULES = ["chain", "alt", "leaf", "copy"]
def rrule():
    r = random.choice(RULES)
    if r == "chain": return ("chain", random.randint(1, 8), random.choice([0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5]))
    if r == "alt": return ("alt", random.choice([2, 3]), random.randint(1, 4), random.choice([0.5, 0.7, 0.8, 0.9, 0.95, 1.01]))
    if r == "leaf": return ("leaf", random.randint(1, 8), random.choice([2, 3, 4]), random.choice([0.3, 0.5, 0.7, 0.9, 1.01]))
    return ("copy", random.choice([2, 3, 4, 5]), random.choice([4, 8, 12, 15]), random.choice([0, 1]), random.choice([0, 1]))
def mutate(pol):
    rules, cap = list(pol[0]), pol[1]; k = random.random()
    if k < 0.25 and len(rules) < 6: rules.insert(random.randrange(len(rules) + 1), rrule())
    elif k < 0.4 and len(rules) > 1: rules.pop(random.randrange(len(rules)))
    elif k < 0.5 and len(rules) > 1: i, j = random.sample(range(len(rules)), 2); rules[i], rules[j] = rules[j], rules[i]
    elif k < 0.6: cap = random.randint(1, 15)
    elif rules:
        i = random.randrange(len(rules)); r = list(rules[i]); n = rrule()
        if n[0] == r[0]: j = random.randrange(1, len(r)); r[j] = n[j]; rules[i] = tuple(r)
        else: rules[i] = n
    return (tuple(rules), cap)
def is_chain(pol): return all(r[0] in ("chain", "copy") for r in pol[0])
def run(pol, its, mem_its):
    """mem_its: earlier conversations the memory ring already holds; each conversation joins it once it is done"""
    toks = tm = passes = 0.0
    mem = build_mem(mem_its)
    for it in its:
        d = DATA[it]; s = SEQ[it]; P = d["P"]; t = d["R"] - 1; end = max(P)
        while t <= end - 1:
            if t not in P: t += 1; continue
            e = P[t]; Dd = e["D"]; paths = []; steps = 1; skip_draft = False
            for r in pol[0]:
                if r[0] == "copy":
                    c = copy_guess(s, t + 1, r[1], r[2], mem if r[4] else None)
                    if c and (not r[3] or c[0] == Dd[0][0][0]): paths.append(c)
                    if c and r[3] and c[0] == Dd[0][0][0]: skip_draft = True
                elif skip_draft: continue
                elif r[0] == "chain":
                    ch = []
                    for k in range(r[1]):
                        if Dd[k][0][1] < r[2]: break
                        ch.append(Dd[k][0][0])
                    if ch: paths.append(ch); steps = max(steps, len(ch))
                elif r[0] == "alt":
                    if Dd[0][0][1] < r[3]:
                        b = e["B"][r[1]]; ch = [Dd[0][r[1] - 1][0]] + [b[k][0][0] for k in range(min(r[2] - 1, len(b)))]; paths.append(ch); steps += max(0, len(ch) - 1)
                elif r[0] == "leaf":
                    dd = r[1] - 1
                    if Dd[dd][0][1] < r[3]: paths.append([Dd[k][0][0] for k in range(dd)] + [Dd[dd][r[2] - 1][0]]); steps = max(steps, dd + 1)
            nodes = set(); keep = []
            for pth in paths:
                q = []
                for x in pth:
                    q.append(x); key = tuple(q)
                    if key not in nodes:
                        if len(nodes) >= pol[1]: break
                        nodes.add(key)
                keep.append(q)
            acc = 0
            for pth in keep:
                a = 0
                while a < len(pth) and (t + 1 + a) in P and pth[a] == P[t + 1 + a]["A"]: a += 1   # guess a = token at t+2+a = what the target writes after t+1+a
                acc = max(acc, a)
            toks += acc + 1; tm += vcost(len(nodes) + 1) + steps * DMS; passes += 1; t += acc + 1
        mem.update(build_mem([it]))
    return toks / (tm / 1000.0), toks / max(passes, 1)
PROD = ((("copy", 3, 15, 1, 1), ("chain", 8, 0.0)), 15)
CHAIN1 = ((("chain", 1, 0.0),), 1)
NOGUESS = ((), 0)
tr, te = ITS[:NTRAIN], ITS[NTRAIN:]
print(f"{len(ITS)} conversations ({len(tr)} to search on, {len(te)} held out), {sum(len(DATA[i]['P']) for i in ITS)} answer positions")
print("verify pass cost (ms): " + "  ".join(f"{k} tokens {COST[k]:.0f}" for k in KS) + f";  draft step {DMS:.1f} ms")
for name, pol in (("no guesses", NOGUESS), ("today's engine (copy if the draft agrees, else 8-deep draft chain)", PROD)):
    a, b = run(pol, tr, []); c, d_ = run(pol, te, tr)
    print(f"BASE {name}: {a:.2f} tokens/s ({b:.2f} per pass) on search set;  {c:.2f} tokens/s ({d_:.2f} per pass) held out")
best = {}
for kind in ("chain", "tree"):
    pop = []; seen = {}
    def fit(p):
        if p not in seen: seen[p] = run(p, tr, [])[0]
        return seen[p]
    seeds = [PROD, CHAIN1, ((("copy", 3, 15, 1, 1), ("chain", 4, 0.1)), 8)]
    for p in seeds: pop.append((fit(p), p))
    while len(pop) < int(os.environ.get("POP", "80")):
        p = (tuple(rrule() for _ in range(random.randint(1, 3))), random.randint(1, 15))
        if kind == "chain" and not is_chain(p): continue
        pop.append((fit(p), p))
    b = max(pop); t0 = time.time()
    while time.time() - t0 < MIN * 60:
        c = mutate(max(random.sample(pop, 6))[1])
        if kind == "chain" and not is_chain(c): continue
        f = fit(c); pop.append((f, c)); pop.pop(0)
        if f > b[0] + 1e-3: b = (f, c); print(f"  {kind}: after {len(seen)} policies ({(time.time() - t0) / 60:.1f} min): {f:.2f} tokens/s   {c}", flush=True)
    best[kind] = b[1]; hs, hp = run(b[1], te, tr)
    print(f"BEST {kind} ({len(seen)} policies): search set {b[0]:.2f} tokens/s;  held out {hs:.2f} tokens/s ({hp:.2f} per pass)   {b[1]}", flush=True)
print("DONE")
