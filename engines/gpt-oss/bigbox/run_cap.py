# Drive engine_oss on one prompt with a time cap [OSS-CAP-V1]: greedy; if the model is still in its analysis channel
# after TMAX seconds, cancel (SIGUSR1, the engine keeps its cache) and continue with "<|end|><|start|>assistant<|channel|>final<|message|>"
# so it answers from what it has (at most ANS tokens). HARD = total cap. Tokens go to gen.tok as they come.
# usage: python3 run_cap.py ENGINE MODEL THREADS PROMPT_IDS_FILE [TMAX HARD ANS]
import os, signal, subprocess, sys, time
eng, model, nt, pf = sys.argv[1:5]
TMAX, HARD, ANS = (float(sys.argv[5]), float(sys.argv[6]), int(sys.argv[7])) if len(sys.argv) > 7 else (1380.0, 1800.0, 4000)
FORCE = [200007, 200006, 173781, 200005, 17196, 200008]
toks = [int(x) for x in open(pf).read().split()]
p = subprocess.Popen([eng, model, nt], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=dict(os.environ, MAXP="131072"))
out = open("gen.tok", "w"); gen = []; t0 = None; answering = False; cancelled = False; forced = False
def job(keep, maxgen, tk):
    p.stdin.write("G %d %d 0 1 0 0 0 0 %d %s\n" % (keep, maxgen, len(tk), " ".join(map(str, tk)))); p.stdin.flush()
def run_phase():
    global t0, answering, cancelled
    for line in p.stdout:
        f = line.split()
        if not f: continue
        if f[0] == "T":
            x = int(f[1]); gen.append(x); out.write("%d " % x); out.flush()
            if t0 is None: t0 = time.time()
            if len(gen) >= 2 and gen[-2] == 200005 and x == 17196: answering = True
            if len(gen) % 2000 == 0: print("%d tokens at %.0f s" % (len(gen), time.time() - t0), flush=True)
            el = time.time() - t0
            if not cancelled and ((not answering and not forced and el > TMAX) or el > HARD):
                p.send_signal(signal.SIGUSR1); cancelled = True; print("cancel at %.0f s, %d tokens, answering=%s" % (el, len(gen), answering), flush=True)
        elif f[0] == "D":
            print("D", " ".join(f[1:]), flush=True); return int(f[1])
        else: print(line.rstrip(), flush=True)
    sys.exit("engine ended")
job(0, 125000, toks); npos = run_phase()
if cancelled and not answering and time.time() - t0 < HARD:
    forced = True; cancelled = False; print("FORCED: thought closed at %.0f s after %d tokens" % (time.time() - t0, len(gen)), flush=True)
    tail = [gen[-1]] + FORCE; gen.extend(FORCE); out.write(" ".join(map(str, FORCE)) + " "); out.flush()
    job(npos, ANS, tail); run_phase()
el = time.time() - t0
print("total %d tokens in %.0f s (%.1f t/s), forced=%s, ended with %s" % (len(gen), el, len(gen) / el, forced, gen[-1]), flush=True)
p.stdin.close(); p.wait()
