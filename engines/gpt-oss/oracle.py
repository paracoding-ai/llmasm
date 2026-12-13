# Capture ground truth from llama.cpp (llama-server on :8080) for verifying engine_oss: for each prompt the token ids,
# the greedy continuation and the top-5 log-probabilities at every step.   oracle.py OUT.json
import json,os,sys,urllib.request
def post(p,b): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%s"%os.environ.get("ORACLE_PORT","8080")+p,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600).read())
long_text=("Notes on the barrier problem. A barrier lets N threads wait until all of them have arrived, then releases them together. "
 "A common bug is to publish the new generation before the arrival counter is reset: a fast thread can then re-enter and its arrival is wiped. ")*6
P=["The capital of France is",
   "<|start|>user<|message|>Write a C function that reverses a string in place.<|end|><|start|>assistant",
   "def fib(n):\n    if n < 2:\n        return n\n",
   long_text+"In one sentence, the fix is to"]
out=[]
for p in P:
    toks=post("/tokenize",{"content":p,"add_special":False,"parse_special":True})["tokens"]
    r=post("/completion",{"prompt":toks,"n_predict":48,"temperature":0,"cache_prompt":False,"n_probs":5,"return_tokens":True,"post_sampling_probs":False})
    steps=[dict(id=s["id"],logprob=s["logprob"],top=[(t["id"],t["logprob"]) for t in s["top_logprobs"]]) for s in r["completion_probabilities"]]
    out.append(dict(prompt=p,tokens=toks,gen=[s["id"] for s in steps],steps=steps,text=r["content"]))
    print(len(toks),"prompt tokens ->",repr(r["content"][:80]),flush=True)
json.dump(out,open(sys.argv[1],"w"))
