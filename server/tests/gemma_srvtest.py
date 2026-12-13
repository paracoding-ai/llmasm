import subprocess,re,time,sys
E="/root/bench/engine_gemma_srv"; M="/var/lib/llmasm/models/gemma-4-31B_q4_0-it.gguf"; MTP="/var/lib/llmasm/models/mtp-gemma-4-31B-it-Q4_0.gguf"
import os; env=dict(os.environ); env.setdefault("MTP",MTP)
ids=open("/root/bench/gtok.txt").read().split(); print("prompt",len(ids),flush=True)
def oneshot(toks,n):
    o=subprocess.run([E,M,"32",str(n),"7"]+toks,capture_output=True,text=True,env=env).stdout
    m=re.search(r"^OUT(.*)",o,re.M); print("  oneshot:",[l for l in o.split("\n") if l.startswith(("prompt","SPEC"))],flush=True); return m.group(1).split() if m else o[-300:]
p=subprocess.Popen([E,M,"32","0","8"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
while True:
    l=p.stdout.readline()
    if not l: print("engine died"); sys.exit(1)
    if l.startswith("READY"): break
def job(keep,maxgen,stops,toks):
    t=time.time(); p.stdin.write("G %d %d %d %s %d %s\n"%(keep,maxgen,len(stops)," ".join(map(str,stops)),len(toks)," ".join(toks))); p.stdin.flush(); out=[]
    while True:
        l=p.stdout.readline().split()
        if not l: print("engine died"); sys.exit(1)
        if l[0]=="T": out.append(l[1])
        elif l[0] in "DE": print("  serve:"," ".join(l),"wall %.1fs"%(time.time()-t),flush=True); return out,l
a=oneshot(ids,48)
b,d=job(0,48,[],ids); print("1 full read == oneshot:",a[:len(b)]==b,len(a),len(b),flush=True)

npos=int(d[1])
ext="107 105 2364 107 3689 1599 236881 106 107 105 4368 107".split()
c,d2=job(npos,32,[],ext)
a2=oneshot(ids+b+ext,32); print("2 continue == oneshot of whole:",a2[:len(c)]==c,len(a2),len(c),flush=True)

e,d3=job(len(ids)-4,48,[],ids[-4:]); print("3 roll back and rewrite == first:",e==b,flush=True)
f,d4=job(len(ids)-4,48,[b[5]],ids[-4:]); print("4 stop token:",f==b[:b.index(b[5])+1],len(f),flush=True)
g,d5=job(100,8,[],ids[100:]); print("5 deep keep refused:",d5[0]=="E",flush=True)
p.stdin.write("Q\n"); p.stdin.flush(); print("exit",p.wait())
