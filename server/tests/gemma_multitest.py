import subprocess,time,os,glob,sys
R="/opt/llmasm/repo"; M="/var/lib/llmasm/models/gemma-4-31B_q4_0-it.gguf"; E=sys.argv[1] if len(sys.argv)>1 else "/root/bench/engine_gemma_multi"
tok=subprocess.Popen([R+"/build/oss_tok",M],stdin=subprocess.PIPE,stdout=subprocess.PIPE); tok.stdout.readline()
def enc(t):
    b=t.encode(); tok.stdin.write(b"E 1 1 %d\n"%len(b)+b); tok.stdin.flush(); return tok.stdout.readline().split()[1:]
code=open(R+"/image/envcard.py").read()[:6000]
def chat(q): return [x.decode() for x in enc("<|turn>user\n"+q+"<turn|>\n<|turn>model\n<|channel>thought\n<channel|>")]
A=chat("Here is a Python file:\n"+code+"\nExplain in about 200 words what this file does."); B=chat("Explain in about 200 words how a hash table handles collisions."); C=chat("Write a Python class Stack with push, pop, peek and is_empty, with docstrings.")
p=subprocess.Popen([E,M,"15","0","8"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=dict(os.environ,MTP="/var/lib/llmasm/models/mtp-gemma-4-31B-it-Q4_0.gguf",CPU0="1"))
while p.stdout.readline().strip()!="READY": pass
def run(jobs,mx=260):
    t=time.time(); p.stdin.write("M %d\n"%len(jobs)+"".join("%d 0 %d 1 106 %d %s\n"%(sl,mx,len(tk)," ".join(tk)) for sl,tk in jobs)); p.stdin.flush(); out=[[] for _ in jobs]; done=0; D=[None]*len(jobs)
    while done<len(jobs):
        l=p.stdout.readline().split()
        if not l: print("engine died"); sys.exit(1)
        if l[0]=="T": out[int(l[1])].append(l[2])
        elif l[0]=="D": D[int(l[1])]=l; done+=1
        elif l[0]=="E": print(" ".join(l)); sys.exit(1)
    w=time.time()-t; n=sum(len(o) for o in out); gs=max(float(d[4]) for d in D)
    print("%d job(s): %d tokens written in %.1f s of writing = %.1f tok/s in total | per job: %s"%(len(jobs),n,gs,n/max(gs,1e-9),", ".join("%d tok %.1f tok/s"%(len(o),len(o)/max(float(d[4]),1e-9)) for o,d in zip(out,D))),flush=True); return out
a=run([(0,A)])[0]; b=run([(1,B)])[0]; c=run([(1,C)])[0]
ab=run([(0,A),(1,B)]); ac=run([(0,A),(1,C)])
print("same tokens together as alone:",ab[0]==a,ab[1]==b,ac[0]==a,ac[1]==c)
p.stdin.write("Q\n"); p.stdin.flush()
