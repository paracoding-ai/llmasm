#!/usr/bin/env python3
# genprof.py ENGINE [NT] -- generation speed and per-phase profile at growing context (CTXS), plus a perf sample of the
# engine while it generates at the largest one. One prompt, extended in place, so the cache is reused.
import os,sys,subprocess,time,json,glob
R="/opt/llmasm/repo"; MODEL="/var/lib/llmasm/models/current.gguf"
eng=sys.argv[1]; NT=sys.argv[2] if len(sys.argv)>2 else "24"; CTXS=[int(x) for x in os.environ.get("CTXS","2000,20000,45000").split(",")]; NG=int(os.environ.get("NGEN","96"))
tok=subprocess.Popen([R+"/build/oss_tok",MODEL],stdin=subprocess.PIPE,stdout=subprocess.PIPE); assert tok.stdout.readline().startswith(b"READY")
def enc(t):
    b=t.encode(); tok.stdin.write(b"E 1 0 %d\n"%len(b)+b); tok.stdin.flush(); return [int(x) for x in tok.stdout.readline().split()[1:]]
text=""
for f in sorted(glob.glob(R+"/oss/*.py")+glob.glob(R+"/image/*.py")+glob.glob(R+"/kb/*.py")+glob.glob(R+"/image/*.md")+glob.glob(R+"/oss/*.c")):
    text+="\n### FILE %s\n"%os.path.basename(f)+open(f,errors="replace").read()
ids=enc(text); p=subprocess.Popen([eng,MODEL,NT],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=dict(os.environ,MAXP="65536"))
while True:
    l=p.stdout.readline()
    if not l: sys.exit("engine died during load")
    if l.startswith("READY"): break
def run(keep,maxgen,toks):
    p.stdin.write("G %d %d 0 1 0 0 1 0 %d %s\n"%(keep,maxgen,len(toks)," ".join(map(str,toks)))); p.stdin.flush(); gen=[]
    while True:
        l=p.stdout.readline().split()
        if not l: sys.exit("engine died")
        if l[0]=="T": gen.append(int(l[1]))
        elif l[0]=="E": sys.exit(" ".join(l))
        elif l[0]=="D": return gen,int(l[1]),float(l[4]),float(l[5])
def prof():
    p.stdin.write("S\n"); p.stdin.flush(); return p.stdout.readline().strip()
have=0; out={}
for c in CTXS:
    run(have,1,ids[have:c]); have=c; prof()                      # read up to c tokens; drop that profile
    perf=None
    if c==CTXS[-1] and os.environ.get("PERF","1")=="1":
        perf=subprocess.Popen(["perf","record","-q","-e","cpu-clock","-F","1999","-p",str(p.pid),"-o","/root/amx/genprof.perf","--","sleep","600"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL); time.sleep(1)
    gen,npos,pt,gt=run(c,NG if perf is None else 3*NG,[ids[c]])     # one more token in, then generate
    if perf: perf.send_signal(2); perf.wait()
    pr=prof(); out[c]=dict(gen_tps=round(len(gen)/gt,2),prof=pr,gen=gen[:24]); print("ctx=%d gen %.2f tok/s (%d tokens) | %s"%(c,len(gen)/gt,len(gen),pr),flush=True)
json.dump(out,open(os.environ.get("OUT","/root/amx/genprof.json"),"w")); p.stdin.write("Q\n"); p.stdin.flush(); p.wait(timeout=60)
