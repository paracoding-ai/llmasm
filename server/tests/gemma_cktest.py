# [CKPT-V1] test: a new task after a long one continues from the checkpoint at the end of the fixed prompt, and writes the
# same answer as when it continues from there in the ordinary way.
import json,urllib.request,time,subprocess,os,glob,sys
R="/opt/llmasm/repo"; text="".join("\n### FILE %s\n"%os.path.basename(f)+open(f,errors="replace").read() for f in sorted(glob.glob(R+"/image/*.py")+glob.glob(R+"/lab/*.py")))
S="You are a careful engineer. Reference notes follow.\n"+text[:12000]; LONG="Summarise this source in 40 words.\n"+text[12000:12000+int(os.environ.get("LONGCH","34000"))]
def ask(ms,mx=200,tag=""):
    t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18300/v1/chat/completions",json.dumps({"messages":[{"role":"system","content":S}]+ms,"max_tokens":mx,"enable_thinking":False}).encode(),{"Content-Type":"application/json"}),timeout=1800)); tm=r["timings"]
    print("%-22s %5.1fs | slot %d cached %5d read %5d wrote %4d | %s"%(tag,time.time()-t,tm.get("slot",-1),tm["cache_n"],tm["prompt_n"],tm["predicted_n"],tm["note"][:60]),flush=True); return r["choices"][0]["message"]["content"]
U=lambda q:[{"role":"user","content":q}]
p=subprocess.Popen(["python3","/opt/llmasm/repo/gemma/server.py"],env=dict(os.environ,GEMMA_ENGINE=sys.argv[1]),stdout=subprocess.DEVNULL,stderr=open("/root/bench/cksrv.log","a"))
for i in range(150):
    try:
        if b"ok" in urllib.request.urlopen("http://127.0.0.1:18300/health",timeout=2).read(): break
    except Exception: time.sleep(2)
Q2="Write a Python function that returns the n-th Fibonacci number, with a short explanation."; Q3="Explain in about 120 words what a B-tree is."
ask(U("Say hello."),20,"first read")
n2=ask(U(Q2),tag="Q2 ordinary"); n3=ask(U(Q3),tag="Q3 ordinary")
ask(U(LONG),60,"long task"); c2=ask(U(Q2),tag="Q2 after long task")
ask(U(LONG),60,"long task again"); c3=ask(U(Q3),tag="Q3 after long task"); c2b=ask(U(Q2),tag="Q2 ordinary again")
print("same answers:",n2==c2,n3==c3,n2==c2b)
if n2!=c2: print(repr(n2[:300])); print(repr(c2[:300]))
p.terminate()
