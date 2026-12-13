import json,urllib.request,time,subprocess,os,glob,sys
R="/opt/llmasm/repo"; text=""
for f in sorted(glob.glob(R+"/image/*.py")): text+="\n### FILE %s\n"%os.path.basename(f)+open(f,errors="replace").read()
SYS="You are a code assistant. The project's source follows.\n"+text[:42000]
Q=["Write a Python function parse_kv(s) that parses 'a=1;b=2' into a dict of strings. Code only.","In two sentences: what does the function ctxfit in gateway.py do?","Write a Python function clamp(x,lo,hi). Code only."]
def ask(q):
    t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18300/v1/chat/completions",json.dumps({"messages":[{"role":"system","content":SYS},{"role":"user","content":q}],"max_tokens":1500}).encode(),{"Content-Type":"application/json"}),timeout=1800)); tm=r["timings"]
    print("%5.1fs | cached %5d read %5d | wrote %4d | %s"%(time.time()-t,tm["cache_n"],tm["prompt_n"],tm["predicted_n"],tm["note"][:90]),flush=True); return r["choices"][0]["message"]["content"]
def server():
    p=subprocess.Popen(["python3",R+"/gemma/server.py"],env=dict(os.environ,GEMMA_ENGINE="/root/bench/engine_gemma_ring",GEMMA_RING=os.environ.get("RING","8192")),stdout=subprocess.DEVNULL,stderr=open("/root/bench/ringsrv.log","a"))
    for i in range(90):
        try:
            if b"ok" in urllib.request.urlopen("http://127.0.0.1:18300/health",timeout=2).read(): break
        except Exception: time.sleep(2)
    return p
p=server(); a=[ask(Q[0]),ask(Q[1]),ask(Q[2]),ask(Q[1]),ask(Q[0])]; p.terminate(); p.wait(); time.sleep(3)
p=server(); f1=ask(Q[1]); p.terminate(); p.wait(); time.sleep(3)
p=server(); f0=ask(Q[0]); p.terminate(); p.wait()
print("forked answer == fresh answer: Q1",a[1]==f1,a[3]==f1,"| Q0",a[0]==f0,a[4]==f0)
