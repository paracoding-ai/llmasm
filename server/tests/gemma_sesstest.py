import json,urllib.request,time,subprocess,os,glob,threading
R="/opt/llmasm/repo"; text="".join("\n### FILE %s\n"%os.path.basename(f)+open(f,errors="replace").read() for f in sorted(glob.glob(R+"/image/*.py")))
S1="You are agent ONE. The project's source follows.\n"+text[:30000]; S2="You are agent TWO. Notes follow.\n"+text[30000:52000]
def ask(q,sysm,mx=300,tag=""):
    ms=([{"role":"system","content":sysm}] if sysm else [])+[{"role":"user","content":q}]
    t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18300/v1/chat/completions",json.dumps({"messages":ms,"max_tokens":mx,"enable_thinking":False}).encode(),{"Content-Type":"application/json"}),timeout=1800)); tm=r["timings"]
    print("%-8s %5.1fs | slot %d cached %5d read %5d | wrote %4d at %4.1f tok/s | %s"%(tag,time.time()-t,tm.get("slot",-1),tm["cache_n"],tm["prompt_n"],tm["predicted_n"],tm["predicted_n"]/max(1e-9,tm["predicted_ms"]/1e3),tm["note"][:50]),flush=True); return r["choices"][0]["message"]["content"]
p=subprocess.Popen(["python3","/opt/llmasm/repo/gemma/server.py"],env=dict(os.environ,GEMMA_ENGINE="/root/bench/engine_gemma_sess"),stdout=subprocess.DEVNULL,stderr=open("/root/bench/sesssrv.log","a"))
for i in range(120):
    try:
        if b"ok" in urllib.request.urlopen("http://127.0.0.1:18300/health",timeout=2).read(): break
    except Exception: time.sleep(2)
QA="Explain in about 200 words what gateway.py does."; QB="Explain in about 200 words what these notes are about."; QC="Explain in about 150 words what a B-tree is."
a1=ask(QA,S1,tag="A alone"); b1=ask(QB,S2,tag="B alone"); c1=ask(QC,None,tag="C alone")
res={}
def th(k,*a): res[k]=ask(*a,tag=k)
t=time.time(); T=[threading.Thread(target=th,args=("A+",QA+" ",S1)),threading.Thread(target=th,args=("B+",QB+" ",S2))]; [x.start() for x in T]; [x.join() for x in T]; print("A and B at the same time: %.1fs wall"%(time.time()-t),flush=True)
t=time.time(); T=[threading.Thread(target=th,args=("A2",QA,S1)),threading.Thread(target=th,args=("B2",QB,S2)),threading.Thread(target=th,args=("C2",QC,None))]; [x.start() for x in T]; [x.join() for x in T]; print("A, B and a short side call at the same time: %.1fs wall"%(time.time()-t),flush=True)
print("same answers as alone:",res["A2"]==a1,res["B2"]==b1,res["C2"]==c1)
p.terminate()
