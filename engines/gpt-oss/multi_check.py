#!/usr/bin/env python3
# Check and time multi-stream writing (job M): several continuations of one shared conversation written in the same pass.
# Each stream must write exactly what the engine writes for that continuation on its own.
#   multi_check.py ENGINE MODEL.gguf TEXTFILE [threads] [tokens per stream]
import subprocess,sys,os
eng,model,textfile=sys.argv[1:4]; nt=sys.argv[4] if len(sys.argv)>4 else str(os.cpu_count()); G=int(sys.argv[5]) if len(sys.argv)>5 else 64
tok=subprocess.Popen([os.path.join(os.path.dirname(eng),"oss_tok"),model],stdin=subprocess.PIPE,stdout=subprocess.PIPE); assert tok.stdout.readline().startswith(b"READY")
def enc(b): tok.stdin.write(b"E 1 0 %d\n"%len(b)+b); tok.stdin.flush(); return [int(x) for x in tok.stdout.readline().split()[1:]]
X=enc(open(textfile,"rb").read()[:6000])
B=[enc(b) for b in (b"\n\nIn one sentence, the main point of the text above is", b"\n\nThe three most important numbers in the text above are", b"\n\nA reader new to this would first ask:", b"\n\nTo reproduce the measurements above, start by",
                    b"\n\n## Open questions\n\n1.", b"\n\nTranslated into plain English for a manager:", b"\n\nWhat could go wrong with the approach above?", b"\n\nKey terms used above, defined briefly:\n\n-")]
tok.kill(); P=len(X); R=256; print("shared %d tokens, %d different continuations, %d tokens each"%(P,len(B),G),flush=True)
p=subprocess.Popen([eng,model,nt],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=dict(os.environ,MAXP="32768")); assert p.stdout.readline().strip()=="READY"
def job(keep,toks,gen):
    p.stdin.write("G %d %d 0 1 1 0 1 0 %d %s\n"%(keep,gen,len(toks)," ".join(map(str,toks)))); p.stdin.flush(); out=[]
    while True:
        r=p.stdout.readline().split()
        if r[0]=="T": out.append(int(r[1]))
        elif r[0]=="E": raise SystemExit(" ".join(r))
        elif r[0]=="D": return out,float(r[5])
def multi(streams):
    job(P-1,X[-1:],0)   # make sure the shared part (and nothing else we rely on) is what the engine holds
    p.stdin.write("M %d %d %d 0 1 1 0 1 %d %s\n"%(P,R,G,len(streams)," ".join("%d %s"%(len(b)," ".join(map(str,b))) for b in streams))); p.stdin.flush(); out=[[] for _ in streams]
    while True:
        r=p.stdout.readline().split()
        if r[0]=="T": out[int(r[1])].append(int(r[2]))
        elif r[0]=="E": raise SystemExit(" ".join(r))
        elif r[0]=="D": return out,float(r[3]),float(r[4])
job(0,X,1); ref=[]; ts=0; n1=0
for b in B:
    o,t=job(P,b,G); ref.append(o); ts+=t; n1+=len(o)-1
single=n1/ts; print("one at a time: %.1f tokens/s"%single,flush=True)
ok=True
for S in (1,2,4,8,16,32):
    st=[B[i%len(B)] for i in range(S)]; out,to,tg=multi(st); tot=sum(len(o) for o in out); same=0; first=None
    for i,o in enumerate(out):
        r=ref[i%len(B)]; k=0
        while k<min(len(o),len(r)) and o[k]==r[k]: k+=1
        full=(k==min(len(o),len(r))); same+=full
        if not full and first is None: first=(i,k)
    ok&=(same==S)
    print("%2d streams: %d of %d write exactly the single-stream text%s | %.1f tokens/s in total (%.2fx), %.1f per stream"%(S,same,S,"" if same==S else " (stream %d differs at token %d)"%first,(tot-S)/tg,(tot-S)/tg/single,(tot-S)/tg/S),flush=True)
print("MULTI CHECK","PASS" if ok else "DIFFERENCES"); p.stdin.write("Q\n"); p.stdin.flush()
