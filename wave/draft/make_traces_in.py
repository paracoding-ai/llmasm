"""Build the input of the engine's trace mode (MODE 9) from logged solved tasks: the task as the user turn, the verified
answer as the model turn, rendered with the model's own chat template and tokenised with its own tokenizer.
Usage: python3 make_traces_in.py <solved.jsonl> <out> [n_sequences] [max answer tokens per sequence]"""
import sys, os, json, importlib.util
os.environ.setdefault("LLMASM_BUILD", "/srv/wave/eng"); os.environ.setdefault("GEMMA_MODEL", "/var/lib/llmasm/models/gemma-4-26B_q4_0-it.gguf")
spec = importlib.util.spec_from_file_location("server", "/opt/llmasm/repo/gemma/server.py"); S = importlib.util.module_from_spec(spec); spec.loader.exec_module(S)
tok = S.Tok(); chat = S.Chat(tok)
src, out = sys.argv[1], sys.argv[2]; NS = int(sys.argv[3]) if len(sys.argv) > 3 else 14; MAXA = int(sys.argv[4]) if len(sys.argv) > 4 else 600
rows = [json.loads(l) for l in open(src) if l.strip()]; seqs = []; tot = 0
for r in rows:
    t = r.get("text", "")
    if "## Task" not in t or "## Verified answer" not in t: continue
    task = t.split("## Task", 1)[1].split("## Verified answer", 1)[0].strip(); ans = t.split("## Verified answer", 1)[1].strip()
    p = tok.encode(chat.render([{"role": "user", "content": task}], think=False), True); a = tok.encode(ans, False)[:MAXA] + [chat.TURN_END]
    if len(a) < 120 or len(p) > 3000: continue
    seqs.append((len(p), p + a)); tot += len(a)
    if len(seqs) >= NS: break
with open(out, "w") as f:
    for R, s in seqs: f.write(f"{R} {len(s)} " + " ".join(map(str, s)) + "\n")
print(f"{len(seqs)} conversations, {tot} answer tokens, prompts {sum(R for R, _ in seqs)} tokens", file=sys.stderr)
