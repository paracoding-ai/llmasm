"""Let the target model write its own answers (greedy, the engine's serving mode 8) to the prompts in a trace-input file,
so the trace (MODE 9) follows the path the model really takes.  Usage: python3 gen_answers.py <trace_in> <out> [max new]"""
import sys, subprocess
src, out = sys.argv[1], sys.argv[2]; MAXN = int(sys.argv[3]) if len(sys.argv) > 3 else 600
LO, HI = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, 10**9)   # which prompts (line numbers, from 0)
STOPS = [106, 1, 50]   # filled in below from the tokenizer when available
try:
    import os, importlib.util
    os.environ.setdefault("LLMASM_BUILD", "/srv/wave/eng"); os.environ.setdefault("GEMMA_MODEL", "/var/lib/llmasm/models/gemma-4-26B_q4_0-it.gguf")
    spec = importlib.util.spec_from_file_location("server", "/opt/llmasm/repo/gemma/server.py"); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
    STOPS = S.Chat(S.Tok()).STOPS
except Exception as e: print("tokenizer stops not loaded:", e, file=sys.stderr)
env = dict(os.environ, MTP="/var/lib/llmasm/models/mtp-gemma-4-26B-A4B-it-Q4_0.gguf")
eng = subprocess.Popen(["/srv/wave/eng/engine_gemma26_pick", "/var/lib/llmasm/models/gemma-4-26B_q4_0-it.gguf", "4", "0", "8"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env)
fo = open(out, "w"); tot = 0
for li, line in enumerate(open(src)):
    if not (LO <= li < HI): continue
    v = list(map(int, line.split())); R, N = v[0], v[1]; prompt = v[2:2 + R]
    eng.stdin.write("G 0 %d %d %s %d %s\n" % (MAXN, len(STOPS), " ".join(map(str, STOPS)), len(prompt), " ".join(map(str, prompt)))); eng.stdin.flush()
    toks = []
    while True:
        l = eng.stdout.readline()
        if not l: raise SystemExit("engine stopped")
        if l.startswith("T "): toks.append(int(l.split()[1]))
        elif l.startswith("D "): stat = l.strip(); break
        elif l.startswith("E "): print(l.strip(), file=sys.stderr); break
    s = prompt + toks; tot += len(toks); fo.write(f"{R} {len(s)} " + " ".join(map(str, s)) + "\n"); fo.flush()
    print(f"answer of {len(toks)} tokens; {stat}", file=sys.stderr, flush=True)
eng.stdin.close(); print(f"{tot} answer tokens written", file=sys.stderr)
