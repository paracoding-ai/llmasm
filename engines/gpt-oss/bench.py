# Speed bench for engine_oss: a long prompt (prefill t/s) and a long greedy generation (decode t/s), then a second request that
# reuses the cache at a longer context.   bench.py ENGINE MODEL ORACLE.json [threads] [prompt_tokens] [gen_tokens]
import json,subprocess,sys,os
a=sys.argv; nt=a[4] if len(a)>4 else "32"; NP=int(a[5]) if len(a)>5 else 2000; NG=int(a[6]) if len(a)>6 else 200
base=json.load(open(a[3]))[3]["tokens"]; toks=(base*(NP//len(base)+1))[:NP]
eng=subprocess.Popen([a[1],a[2],nt],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True); assert eng.stdout.readline().strip()=="READY"
def job(keep,new,maxgen):
    eng.stdin.write("G %d %d %s 1 %s %s 7 0 %d %s\n"%(keep,maxgen,os.environ.get("TEMP","0"),os.environ.get("TOPK","0"),os.environ.get("MINP","0"),len(new)," ".join(map(str,new)))); eng.stdin.flush(); g=[]
    while True:
        l=eng.stdout.readline().split()
        if l[0]=="T": g.append(int(l[1]))
        elif l[0]=="D": break
    eng.stdin.write("S\n"); eng.stdin.flush(); prof=eng.stdout.readline().strip()
    if os.environ.get("SKCHECK"): prof+="\n  "+eng.stdout.readline().strip()
    return g,int(l[1]),float(l[4]),float(l[5]),prof
g,npos,tp,tg,prof=job(0,toks,NG); print("prompt %d tok: %.1f t/s | gen %d tok at ctx ~%d: %.1f t/s"%(len(toks),len(toks)/tp,len(g),npos,(len(g)-1)/tg)); print("  "+prof)
more=(base*40)[:8000]; g2,npos2,tp2,tg2,prof=job(npos,more,NG); print("prompt +%d tok (ctx %d): %.1f t/s | gen %d tok at ctx ~%d: %.1f t/s"%(len(more),npos+len(more),len(more)/tp2,len(g2),npos2,(len(g2)-1)/tg2)); print("  "+prof)
eng.stdin.write("Q\n"); eng.stdin.flush()
