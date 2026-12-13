# [G26-BIG-V1] send AIME problems (with and without the notes) to several Gemma servers at once; grade; measure total speed.
# usage: python3 client.py PROBLEMS.json NOTES.md PORTS(comma) IDX(comma) MODES(comma: plain,notes) MAXTOK
import json, sys, time, re, threading, queue, urllib.request
probs = {p["problem_idx"]: p for p in json.load(open(sys.argv[1]))}; notes = open(sys.argv[2]).read()
ports = [int(x) for x in sys.argv[3].split(",")]; idx = [int(x) for x in sys.argv[4].split(",")]; modes = sys.argv[5].split(","); maxtok = int(sys.argv[6])
ASK = "\n\nSolve the problem. End your reply with one line of the form `Answer: N`, where N is the integer answer."
def post(port, body, timeout=3600):
    r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=timeout).read())
def wait_ready(port):
    for _ in range(40):   # at most ~8 minutes, then report instead of waiting for the job timeout
        try: post(port, {"messages": [{"role": "user", "content": "Say OK."}], "max_tokens": 4, "enable_thinking": False}, 10); return True
        except Exception: time.sleep(2)
    return False
def answer_of(text):
    m = re.findall(r"Answer:\s*\**\s*(-?\d+)", text) or re.findall(r"\\boxed\{\s*(-?\d+)\s*\}", text)
    return int(m[-1]) if m else None
t0 = time.time(); ok = [wait_ready(p) for p in ports]; print("servers ready: %s in %.0fs" % (ok, time.time() - t0), flush=True)
if not all(ok): print("NOT READY: giving up"); sys.exit(1)
jobs = queue.Queue(); [jobs.put((i, m)) for m in modes for i in idx]; out = []; lock = threading.Lock()
def worker(port):
    while True:
        try: i, m = jobs.get_nowait()
        except queue.Empty: return
        msgs = ([{"role": "system", "content": notes}] if m == "notes" else []) + [{"role": "user", "content": probs[i]["problem"] + ASK}]
        s = time.time()
        try: r = post(port, {"messages": msgs, "max_tokens": maxtok})
        except Exception as e: r = {"error": repr(e)}
        el = time.time() - s
        msg = (r.get("choices") or [{}])[0].get("message", {}); text = msg.get("content") or ""; tm = r.get("timings", {}); u = r.get("usage", {})
        a = answer_of(text); rec = dict(problem=i, mode=m, port=port, answer=a, gold=probs[i]["answer"], correct=a == probs[i]["answer"], secs=round(el, 1),
            gen_tokens=u.get("completion_tokens"), think_chars=len(msg.get("reasoning_content") or ""), gen_tps=round(tm.get("predicted_n", 0) / max(1e-9, tm.get("predicted_ms", 0) / 1e3), 1),
            prompt=tm.get("prompt_n"), cached=tm.get("cache_n"), drafts="%s/%s" % (tm.get("draft_accepted"), tm.get("draft_tried")), note=tm.get("note"), tail=text[-160:], err=r.get("error"))
        with lock: out.append(rec); print(json.dumps(rec), flush=True)
T = time.time(); th = [threading.Thread(target=worker, args=(p,)) for p in ports]; [t.start() for t in th]; [t.join() for t in th]; wall = time.time() - T
tok = sum(r["gen_tokens"] or 0 for r in out)
print("SUMMARY %d requests on %d servers: %d tokens written in %.0fs wall = %.1f t/s total; per stream avg %.1f t/s; correct %s" % (
    len(out), len(ports), tok, wall, tok / wall, sum(r["gen_tps"] for r in out) / max(1, len(out)),
    {m: "%d/%d" % (sum(r["correct"] for r in out if r["mode"] == m), sum(1 for r in out if r["mode"] == m)) for m in modes}), flush=True)
