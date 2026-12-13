#!/usr/bin/env python3
# bench_prefill.py ENGINE [NT] -- prompt-reading speed of an engine build on real text (4k / 16k / 30k tokens),
# the per-phase profile, and the first 24 greedy tokens after each prompt (to compare builds for correctness).
import os,sys,subprocess,time,json,glob
R="/opt/llmasm/repo"; MODEL="/var/lib/llmasm/models/current.gguf"
eng=sys.argv[1]; NT=sys.argv[2] if len(sys.argv)>2 else "24"; SIZES=[int(x) for x in os.environ.get("SIZES","4000,16000,30000").split(",")]
tok=subprocess.Popen([R+"/build/oss_tok",MODEL],stdin=subprocess.PIPE,stdout=subprocess.PIPE); assert tok.stdout.readline().startswith(b"READY")
def enc(t):
    b=t.encode(); tok.stdin.write(b"E 1 0 %d\n"%len(b)+b); tok.stdin.flush(); return [int(x) for x in tok.stdout.readline().split()[1:]]
text=""
for f in sorted(glob.glob(R+"/oss/*.py")+glob.glob(R+"/image/*.py")+glob.glob(R+"/kb/*.py")+glob.glob(R+"/image/*.md")+glob.glob(R+"/oss/*.c")):
    text+="\n### FILE %s\n"%os.path.basename(f)+open(f,errors="replace").read()
ids=enc(text); print("corpus tokens",len(ids),flush=True)
while len(ids)<max(SIZES)+100: ids=ids+ids
env=dict(os.environ,MAXP=str(max(SIZES)+512))
p=subprocess.Popen([eng,MODEL,NT],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
t=time.time()
while True:
    l=p.stdout.readline()
    if not l: sys.exit("engine died during load")
    if l.startswith("READY"): break
print("load %.0fs"%(time.time()-t),flush=True)
out={}
for n in SIZES:
    q="Read the following source files, then answer: what does the function forward_desc do?\n"+""; qi=enc(q)
    prompt=ids[:n-len(qi)]+qi
    p.stdin.write("G 0 24 0 1 0 0 1 0 %d %s\n"%(len(prompt)," ".join(map(str,prompt)))); p.stdin.flush(); gen=[]
    while True:
        l=p.stdout.readline().split()
        if not l: sys.exit("engine died")
        if l[0]=="T": gen.append(int(l[1]))
        elif l[0]=="E": sys.exit(" ".join(l))
        elif l[0]=="D": break
    pt,gt=float(l[4]),float(l[5]); p.stdin.write("S\n"); p.stdin.flush(); prof=p.stdout.readline().strip()
    out[n]=dict(prompt_tok=len(prompt),prefill_s=round(pt,2),prefill_tps=round(len(prompt)/pt,1),gen_tps=round(max(1,len(gen)-1)/gt,1) if gt>0 else 0,gen=gen,prof=prof)
    print("n=%d prefill %.1fs = %.1f tok/s | gen %.1f tok/s | %s"%(len(prompt),pt,len(prompt)/pt,out[n]["gen_tps"],prof),flush=True)
p.stdin.write("Q\n"); p.stdin.flush(); p.wait(timeout=60)
json.dump(out,open(os.environ.get("OUT","/root/amx/bench_%s.json"%os.path.basename(eng)),"w"))
