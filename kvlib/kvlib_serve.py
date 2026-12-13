#!/usr/bin/env python3
# [KVLIB-V1] server smoke test: two conversations that alternate (A1 B1 A2 B2 A3 B3), run against gemma/server.py of the
# worktree twice, GEMMA_KVLIB=0 and =1; the answers must be the same and the second run must put prefixes back.
# Usage: kvserve.py OUTDIR
import os,sys,json,time,subprocess,urllib.request,glob
W="/srv/kv/kvlib"; OUT=sys.argv[1]; os.makedirs(OUT,exist_ok=True); PORT=18391
def docs(seed,n):
    fs=sorted(glob.glob(W+"/docs/*.md"))+sorted(glob.glob(W+"/results/*.md")); t=""
    i=seed
    while len(t)<n: t+="\n## %s\n%s\n"%(os.path.basename(fs[i%len(fs)]),open(fs[i%len(fs)]).read()); i+=1
    return t[:n]
SYS={"A":"You are the fleet advisor. Rules and reference follow.\n"+docs(2,22000),"B":"You are a benchmark agent. Rules and reference follow.\n"+docs(9,26000)}
ASK={"A":["Which spec in the reference is the newest, in one sentence?","Name one risk of it in one sentence.","Thanks. One more sentence: what should be measured first?"],
     "B":["Summarise the benchmark rules above in two sentences.","Which number in the reference is the largest? One sentence.","Say in one sentence what you would run next."]}
def post(body):
    r=urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions"%PORT,data=json.dumps(body).encode(),headers={"Content-Type":"application/json"})
    return json.loads(urllib.request.urlopen(r,timeout=900).read())
def start(kv):
    env=dict(os.environ,PORT=str(PORT),GEMMA_ENGINE=W+"/build/engine_gemma26",GEMMA_MODEL="/var/lib/llmasm/models/gemma-4-26B_q4_0-it.gguf",
             GEMMA_DRAFT="/var/lib/llmasm/models/mtp-gemma-4-26B-A4B-it-Q4_0.gguf",GEMMA_KVLIB=str(min(kv,1)),GEMMA_KVLIB_DIR=OUT+"/kvdir",GEMMA_GEN_LOCK=OUT+"/gen.lock",GEMMA_NAME="kvlib-test")
    if kv==1: env["GEMMA_KVLIB_BF16"]=os.environ.get("KVS_BF16","1")
    if kv==2: env["GEMMA_KVLIB_MIN"]="1000000000"   # reference: the library on (aligned checkpoint) but nothing stored or loaded
    lg=open(OUT+"/server-kv%d.log"%kv,"w"); S=subprocess.Popen(["python3",W+"/gemma/server.py"],env=env,stdout=lg,stderr=lg)
    t0=time.time()
    while True:
        try:
            if json.loads(urllib.request.urlopen("http://127.0.0.1:%d/health"%PORT,timeout=5).read()).get("status")=="ok": break
        except Exception: pass
        if S.poll() is not None or time.time()-t0>600: print("server did not come up"); S.kill(); return None
        time.sleep(3)
    print("kv%d: server up in %.0fs"%(kv,time.time()-t0),flush=True); return S
def stop(S):
    S.terminate()
    try: S.wait(timeout=30)
    except Exception: S.kill()
    time.sleep(5)
def run(kv):
    S=start(kv)
    if not S: return None
    conv={c:[{"role":"system","content":SYS[c]}] for c in "AB"}; res=[]
    for t in range(3):
        for c in "AB":
            conv[c].append({"role":"user","content":ASK[c][t]}); t1=time.time()
            r=post({"model":"x","messages":conv[c],"max_tokens":160,"think_max":96})
            m=r["choices"][0]["message"]; tm=r.get("timings",{})
            conv[c].append({"role":"assistant","content":m.get("content","")})
            res.append(dict(turn="%s%d"%(c,t+1),content=m.get("content",""),reasoning=m.get("reasoning_content",""),cache_n=tm.get("cache_n"),prompt_n=tm.get("prompt_n"),prompt_ms=tm.get("prompt_ms"),note=tm.get("note"),wall=time.time()-t1,usage=r.get("usage")))
            print("kv%d %s%d: prompt %s cached %s read %s in %.1fs, wall %.1fs %s | %r"%(kv,c,t+1,r["usage"]["prompt_tokens"],tm.get("cache_n"),tm.get("prompt_n"),(tm.get("prompt_ms") or 0)/1e3,time.time()-t1,tm.get("note"),m.get("content","")[:80]),flush=True)
    stop(S); return res
R={}
for kv in [int(x) for x in os.environ.get("KVS_RUNS","0,1").split(",")]: R[kv]=run(kv)
json.dump(R,open(OUT+"/serve.json","w"),indent=1)
RB=2 if R.get(2) else 0
if R.get(RB) and R.get(1):
    same=[a["content"]==b["content"] and a["reasoning"]==b["reasoning"] for a,b in zip(R[RB],R[1])]
    print("answers same:",same,"ALL SAME" if all(same) else "SOME DIFFERENT")
    print("prompt read s: kv%d %.1f, kv1 %.1f"%(RB,sum(x["prompt_ms"] for x in R[RB])/1e3,sum(x["prompt_ms"] for x in R[1])/1e3))
if os.environ.get("KVS_REPLAY")=="1":   # gate 2 material from kv/kvreplay, run against this server with the library on
    S=start(1)
    if S:
        subprocess.run(["python3","/srv/kv/kvreplay/lab/kv_replay.py","run","--port",str(PORT),"--label","after-kvlib","--out",OUT+"/replay_after.jsonl"],timeout=3000)
        stop(S)
