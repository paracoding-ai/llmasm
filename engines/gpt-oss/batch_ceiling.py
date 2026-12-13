#!/usr/bin/env python3
# How much can verifying several tokens in one pass save? Measures the engine's cost per token when it evaluates
# k tokens together (PB=k) against one at a time, on real text. This bounds what speculative decoding can give:
# a step that verifies k+1 tokens costs time(k+1); it pays off only if that is well under (tokens accepted) x time(1).
#   batch_ceiling.py ENGINE MODEL.gguf TEXTFILE [threads]
import subprocess,sys,os,time
eng,model,textfile=sys.argv[1:4]; nt=sys.argv[4] if len(sys.argv)>4 else str(os.cpu_count())
tok=subprocess.Popen([os.path.join(os.path.dirname(eng),"oss_tok"),model],stdin=subprocess.PIPE,stdout=subprocess.PIPE); assert tok.stdout.readline().startswith(b"READY")
b=open(textfile,"rb").read()[:14000]; tok.stdin.write(b"E 1 0 %d\n"%len(b)+b); tok.stdin.flush(); ids=[int(x) for x in tok.stdout.readline().split()[1:]]; tok.kill()
WARM,N=600,960; assert len(ids)>=WARM+N,len(ids); print("tokens",len(ids),flush=True)
def run(env,pb):
    p=subprocess.Popen([eng,model,nt],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=dict(os.environ,**env)); assert p.stdout.readline().strip()=="READY"
    def job(keep,toks,gen):
        p.stdin.write("G %d %d 0 1 1 0 1 0 %d %s\n"%(keep,gen,len(toks)," ".join(map(str,toks)))); p.stdin.flush(); n=0
        while True:
            r=p.stdout.readline().split()
            if r[0]=="T": n+=1
            elif r[0]=="E": raise SystemExit(" ".join(r))
            elif r[0]=="D": return float(r[4]),float(r[5]),n
    job(0,ids[:WARM],1)                                # warm context, same for every setting
    tp,_,_=job(WARM,ids[WARM:WARM+N],1)                # N tokens evaluated pb at a time
    _,tg,n=job(WARM+N,ids[WARM+N:WARM+N+1],121) if pb==1 else (0,0,0)
    p.stdin.write("Q\n"); p.stdin.flush(); p.wait()
    return tp/N,(tg/max(1,n-1) if n else None)
base,dec=run(dict(PB="1",PBMIN="2"),1)
print("one at a time, no next-token step: %.1f ms/token (%.1f t/s)"%(base*1e3,1/base)); print("writing (with next-token step):     %.1f ms/token (%.1f t/s)"%(dec*1e3,1/dec),flush=True)
head=dec-base
for k in (2,3,4,5,6,8,16,64):
    t,_=run(dict(PB=str(k),PBMIN="2"),k); step=t*k
    print("batch %2d: %.1f ms/token; a %d-token pass costs %.2f single tokens (%.2f with every next-token step)"%(k,t*1e3,k,step/base,(step+k*head)/dec),flush=True)
