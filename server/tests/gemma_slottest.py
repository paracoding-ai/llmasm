import json,urllib.request,time,subprocess,os,glob
R="/opt/llmasm/repo"; text="".join("\n### FILE %s\n"%os.path.basename(f)+open(f,errors="replace").read() for f in sorted(glob.glob(R+"/image/*.py")))
SYS="You are a code assistant. The project's source follows.\n"+text[:42000]
def ask(q,sysm=SYS,mx=800):
    ms=([{"role":"system","content":sysm}] if sysm else [])+[{"role":"user","content":q}]
    t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18300/v1/chat/completions",json.dumps({"messages":ms,"max_tokens":mx,"enable_thinking":False}).encode(),{"Content-Type":"application/json"}),timeout=1800)); tm=r["timings"]
    print("%5.1fs | slot %d cached %5d read %5d | wrote %4d | %s"%(time.time()-t,tm.get("slot",-1),tm["cache_n"],tm["prompt_n"],tm["predicted_n"],tm["note"][:60]),flush=True); return r["choices"][0]["message"]["content"]
def server(env={}):
    p=subprocess.Popen(["python3","/opt/llmasm/repo/gemma/server.py"],env=dict(os.environ,GEMMA_ENGINE="/root/bench/engine_gemma_slot",**env),stdout=subprocess.DEVNULL,stderr=open("/root/bench/slotsrv.log","a"))
    for i in range(90):
        try:
            if b"ok" in urllib.request.urlopen("http://127.0.0.1:18300/health",timeout=2).read(): break
        except Exception: time.sleep(2)
    return p
A="Write a Python function clamp(x,lo,hi). Code only."; B="Reply with one word: SOLVED or CONTINUE. The user asked for 2+2 and the reply was 4."; C="Write a Python function parse_kv(s) for 'a=1;b=2'. Code only."; T="Give a five-word title for a chat about parsing durations."
p=server(); r=[ask(A),ask(B,"You check answers."),ask(C),ask(T,None),ask(A),ask(B,"You check answers.")]; p.terminate(); p.wait(); time.sleep(3)
p=server({"GEMMA_SIDE":"0"}); f=[ask(C),ask(B,"You check answers."),ask(T,None)]; p.terminate(); p.wait()
print("same answers with and without the second slot:",r[2]==f[0],r[1]==f[1],r[5]==f[1],r[3]==f[2])
