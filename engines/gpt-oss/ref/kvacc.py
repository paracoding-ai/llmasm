#!/usr/bin/env python3
# kvacc.py ENGINE OUT.json [BASE.json] -- next-token predictions at growing context. Without BASE: greedy, each predicted
# token fed back (the baseline). With BASE: the baseline's tokens are fed (teacher forcing) and this run's prediction and
# top-5 log-probabilities are recorded at every step, so one early difference cannot snowball.
import os,sys,subprocess,time,json,glob
R="/opt/llmasm/repo"; MODEL="/var/lib/llmasm/models/current.gguf"
eng=sys.argv[1]; outp=sys.argv[2]; base=json.load(open(sys.argv[3])) if len(sys.argv)>3 else None
CTXS=[int(x) for x in os.environ.get("CTXS","4000,20000,45000").split(",")]; M=int(os.environ.get("STEPS","64"))
tok=subprocess.Popen([R+"/build/oss_tok",MODEL],stdin=subprocess.PIPE,stdout=subprocess.PIPE); assert tok.stdout.readline().startswith(b"READY")
def enc(t):
    b=t.encode(); tok.stdin.write(b"E 1 0 %d\n"%len(b)+b); tok.stdin.flush(); return [int(x) for x in tok.stdout.readline().split()[1:]]
text=""
for f in sorted(glob.glob(R+"/oss/*.py")+glob.glob(R+"/image/*.py")+glob.glob(R+"/kb/*.py")+glob.glob(R+"/image/*.md")+glob.glob(R+"/oss/*.c")):
    text+="\n### FILE %s\n"%os.path.basename(f)+open(f,errors="replace").read()
ids=enc(text); p=subprocess.Popen([eng,MODEL,"24"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=dict(os.environ,MAXP="65536"))
while True:
    l=p.stdout.readline()
    if not l: sys.exit("engine died during load")
    if l.startswith("READY"): break
def step(keep,toks):
    p.stdin.write("G %d 1 0 1 0 0 1 5 %d %s\n"%(keep,len(toks)," ".join(map(str,toks)))); p.stdin.flush(); t=None; lp=None
    while True:
        l=p.stdout.readline().split()
        if not l: sys.exit("engine died")
        if l[0]=="T": t=int(l[1])
        elif l[0]=="L": lp=[(int(l[i]),float(l[i+1])) for i in range(1,len(l)-1,2)]
        elif l[0]=="E": sys.exit(" ".join(l))
        elif l[0]=="D": return t,lp
out={}; have=0
for c in CTXS:
    t,lp=step(have,ids[have:c]); have=c; rows=[dict(tok=t,lp=lp)]; npos=c
    for i in range(M-1):
        feed=base[str(c)][i]["tok"] if base else t
        t,lp=step(npos,[feed]); npos+=1; rows.append(dict(tok=t,lp=lp))
    out[str(c)]=rows; print("ctx=%d done"%c,flush=True)
json.dump(out,open(outp,"w")); p.stdin.write("Q\n"); p.stdin.flush(); p.wait(timeout=60)
if base:
    for c in CTXS:
        a=base[str(c)]; b=out[str(c)]; agree=sum(1 for x,y in zip(a,b) if x["tok"]==y["tok"]); d=[]; 
        for x,y in zip(a,b):
            ya=dict(y["lp"]); 
            if x["lp"][0][0] in ya: d.append(abs(x["lp"][0][1]-ya[x["lp"][0][0]]))
        first=next((i for i,(x,y) in enumerate(zip(a,b)) if x["tok"]!=y["tok"]),None)
        print("ctx=%d: same next token %d of %d (first difference at step %s); log-prob of the baseline's choice: mean |diff| %.4f, max %.4f"%(c,agree,len(a),first,sum(d)/max(1,len(d)),max(d) if d else 0),flush=True)
