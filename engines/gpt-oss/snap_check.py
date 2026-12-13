#!/usr/bin/env python3
# Check conversation snapshots: park conversation A, run conversation B over it, bring A back, and the continuation must be
# token-for-token what it was before.   usage: snap_check.py build/engine_oss model.gguf [threads]
import subprocess,sys,random,time
eng,model=sys.argv[1],sys.argv[2]; nt=sys.argv[3] if len(sys.argv)>3 else "32"
p=subprocess.Popen([eng,model,nt],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True); l=p.stdout.readline(); print("first line:",repr(l[:80]),file=sys.stderr,flush=True); assert l.strip()=="READY"
def cmd(l):
    print("cmd",l[:40],file=sys.stderr,flush=True)
    p.stdin.write(l+"\n"); p.stdin.flush(); r=p.stdout.readline().split(); assert r and r[0]!="E",r; return r
def gen(keep,toks,n=12):
    print("gen",keep,len(toks),file=sys.stderr,flush=True)
    p.stdin.write("G %d %d 0 1 1 0 1 0 %d %s\n"%(keep,n,len(toks)," ".join(map(str,toks)))); p.stdin.flush(); out=[]
    while True:
        raw=p.stdout.readline(); r=raw.split()
        if not raw: raise SystemExit("engine closed its output")
        if not r or r[0] not in "TED": print("engine said:",repr(raw[:120]),file=sys.stderr,flush=True); continue
        if r[0]=="T": out.append(int(r[1]))
        elif r[0]=="E": raise SystemExit("engine error: "+" ".join(r))
        elif r[0]=="D": return out
random.seed(7); A=[random.randrange(1000,150000) for _ in range(700)]; B=[random.randrange(1000,150000) for _ in range(900)]
a1=gen(0,A); t=time.time(); cmd("W 3 %d"%len(A)); tw=time.time()-t
b1=gen(0,B); cmd("W 5 %d"%len(B))
t=time.time(); r=cmd("R 3 0"); tr=time.time()-t; assert int(r[1])==len(A)
a2=gen(len(A)-1,A[-1:]); cmd("R 5 0"); b2=gen(len(B)-1,B[-1:]); cmd("F 3 0"); a3=gen(0,A)
ok=a1==a2==a3 and b1==b2
print("A before",a1); print("A after ",a2); print("B before",b1); print("B after ",b2)
print("save %.3fs restore %.3fs for %d tokens"%(tw,tr,len(A))); print("SNAPSHOT CHECK","PASS" if ok else "FAIL"); p.stdin.write("Q\n"); p.stdin.flush(); sys.exit(0 if ok else 1)
