#!/usr/bin/env python3
# Reading and writing speed at long context, and what gets written there (to compare two engine builds).
#   long_bench.py ENGINE MODEL.gguf [threads] [contexts, e.g. 2000,8000,30000] [out.json]
# For each context length C: the first C-1024 tokens are loaded, then the next 1024 tokens are timed (reading speed AT that
# context), then 64 tokens are written greedily (writing speed at that context). The text is this repository's own sources
# at a pinned commit (needs the git checkout).
import subprocess,sys,os,glob,json
eng,model=sys.argv[1:3]; nt=sys.argv[3] if len(sys.argv)>3 else str(os.cpu_count()); CT=[int(x) for x in (sys.argv[4] if len(sys.argv)>4 else "2000,8000,30000").split(",")]
tok=subprocess.Popen([os.path.join(os.path.dirname(eng),"oss_tok"),model],stdin=subprocess.PIPE,stdout=subprocess.PIPE); assert tok.stdout.readline().startswith(b"READY")
def enc(b): tok.stdin.write(b"E 1 0 %d\n"%len(b)+b); tok.stdin.flush(); return [int(x) for x in tok.stdout.readline().split()[1:]]
# the text is the repository's sources AS OF ONE COMMIT, so every run of this benchmark reads the same tokens
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); X=[]; PIN="1491f30"
git=lambda *a: subprocess.run(["git","-C",R]+list(a),capture_output=True).stdout
for f in sorted(x for x in git("ls-tree","-r","--name-only",PIN).decode().split("\n") if x=="oss/README.md" or (x.split("/")[0] in ("image","kb","oss") and x.endswith(".py")) or (x.startswith("lab/") and x.endswith(".sh"))):
    b=git("show",PIN+":"+f)
    for i in range(0,len(b),20000): X+=enc(b"\n\n# file "+os.path.basename(f).encode()+b"\n"+b[i:i+20000])
    if len(X)>max(CT)+100: break
tok.kill(); assert len(X)>max(CT),"not enough text: %d tokens"%len(X)
p=subprocess.Popen([eng,model,nt],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=dict(os.environ,MAXP=str(max(CT)+4096))); assert p.stdout.readline().strip()=="READY"
def job(keep,toks,gen):
    p.stdin.write("G %d %d 0 1 1 0 1 0 %d %s\n"%(keep,gen,len(toks)," ".join(map(str,toks)))); p.stdin.flush(); out=[]
    while True:
        r=p.stdout.readline().split()
        if r[0]=="T": out.append(int(r[1]))
        elif r[0]=="E": raise SystemExit(" ".join(r))
        elif r[0]=="D": return out,float(r[4]),float(r[5])
def prof():   # seconds per phase since the last call: qkv, attention, o, gate/up, down, head, serial
    p.stdin.write("S\n"); p.stdin.flush(); r=p.stdout.readline().split(); return dict(zip(r[1::2],map(float,r[2::2]))) if r and r[0]=="PROF" else {}
res={}; have=0
for C in CT:
    a=C-1024
    if a>have: job(have,X[have:a],0)   # load up to the measuring point (not timed)
    prof(); out,tp,tg=job(a,X[a:C],64); have=C; pr=prof()   # the written tokens are dropped again by the next job's keep
    res[C]=dict(read=1024/tp,write=(len(out)-1)/tg if tg>0 else 0,tokens=out)
    print("context %6d: reads %6.1f tokens/s, writes %5.1f tokens/s | attention %.0f%% of the time | %s"%(C,res[C]["read"],res[C]["write"],100*pr.get("att",0)/max(pr.get("total",1),1e-9)," ".join(map(str,out[:8]))),flush=True)
p.stdin.write("Q\n"); p.stdin.flush()
if len(sys.argv)>5: json.dump(res,open(sys.argv[5],"w"))
