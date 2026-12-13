# [ERGO-RUN-V1] client for the Ergo Spot box: tokenizes on this box (the Spot box has no Python deps), sends engine jobs through
# gs://.../ergo/ctl, decodes and grades what comes back.
#   prep TASK [maxgen] [temp] [seed]   qeval task -> ctl/job-TASK.txt        sanity -> ctl/job-sanity.txt (L job on a known text)
#   show NAME                           decode out-NAME.txt (+ grade for qeval tasks)
import sys, subprocess, json, re
from transformers import AutoTokenizer
C = "gs://YOUR_BUCKET/ergo/ctl"
tok = AutoTokenizer.from_pretrained("/srv/wave/ergo/hf"); import transformers.models.ergo.tokenization_ergo
sys.path.append("/opt/llmasm/repo/lab/qeval")
def put(name, text): subprocess.run(["gcloud", "storage", "cp", "-q", "-", "%s/%s" % (C, name)], input=text, text=True, check=True)
def get(name): return subprocess.run(["gcloud", "storage", "cat", "%s/%s" % (C, name)], capture_output=True, text=True).stdout
SANITY = ("The Eiffel Tower is a wrought-iron lattice tower on the Champ de Mars in Paris, France. It is named after the engineer "
          "Gustave Eiffel, whose company designed and built the tower from 1887 to 1889. Locally nicknamed \"La dame de fer\" (French "
          "for \"Iron Lady\"), it was constructed as the centrepiece of the 1889 World's Fair, and to crown the centennial anniversary "
          "of the French Revolution.\n\ndef fibonacci(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n")
cmd = sys.argv[1]
if cmd == "prep":
    name = sys.argv[2]; maxgen = int(sys.argv[3]) if len(sys.argv) > 3 else 8000; temp = sys.argv[4] if len(sys.argv) > 4 else "1.0"; seed = sys.argv[5] if len(sys.argv) > 5 else "1"
    if name == "sanity":
        ids = tok(SANITY, add_special_tokens=False)["input_ids"]; put("job-sanity.txt", "L 0 %d %s\n" % (len(ids), " ".join(map(str, ids))))
        json.dump(ids, open("/srv/wave/ergo/sanity_ids.json", "w")); print("sanity: %d tokens" % len(ids)); sys.exit()
    from tasks import T, CODE_SUFFIX, MATH_SUFFIX
    t = {x["id"]: x for x in T}[name]; prompt = t["prompt"] + (CODE_SUFFIX if t["kind"] == "code" else MATH_SUFFIX if t["kind"] == "math" else "")
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    put("job-%s.txt" % name, "G 0 %d %s 0.99 %s %d %s\n" % (maxgen, temp, seed, len(ids), " ".join(map(str, ids)))); print("%s: %d prompt tokens, maxgen %d, temp %s" % (name, len(ids), maxgen, temp))
elif cmd == "show":
    name = sys.argv[2]; out = get("out-%s.txt" % name).splitlines()
    if name.endswith("sanity"):
        ids = json.load(open("/srv/wave/ergo/sanity_ids.json")); rows = [l.split() for l in out if l.startswith("P ")]; hit1 = hit5 = 0
        for i, r in enumerate(rows[:-1]):
            top = [int(r[2 + 2 * j]) for j in range(5)]; hit1 += top[0] == ids[i + 1]; hit5 += ids[i + 1] in top
        print("next-token: top-1 %d/%d, top-5 %d/%d" % (hit1, len(rows) - 1, hit5, len(rows) - 1)); print([l for l in out if l.startswith("D")]); sys.exit()
    gen = [int(l.split()[1]) for l in out if l.startswith("T ")]; d = [l for l in out if l.startswith(("D", "E"))]
    text = tok.decode(gen, skip_special_tokens=False)
    think, _, ans = text.partition("<ctrl2>") if "<ctrl2>" in text else ("", "", text)
    ans = ans.split("<ctrl100>")[0]
    print("tokens %d %s" % (len(gen), d)); print("--- reasoning: %d chars; tail:\n%s" % (len(think), think[-1500:])); print("--- answer:\n%s" % ans[-3000:])
    if d:
        from grade_lib import grade_row
        try: print("GRADE:", grade_row({"id": name.split("-", 1)[-1] if name[:2].isdigit() else name, "content": ans, "finish": "stop"}))
        except Exception as e: print("grade error", e)
