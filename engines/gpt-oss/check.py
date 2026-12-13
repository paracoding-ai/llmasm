# Compare engine_oss against the llama.cpp oracle: greedy tokens and top-5 log-probabilities.  check.py ENGINE MODEL ORACLE.json [threads]
import json,subprocess,sys,os
REF=os.environ.get('REFDIR'); pi=-1
eng=subprocess.Popen([sys.argv[1],sys.argv[2],sys.argv[4] if len(sys.argv)>4 else "32"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
assert eng.stdout.readline().strip()=="READY"
for o in json.load(open(sys.argv[3])):
    pi+=1
    eng.stdin.write("G 0 %d 0 1 0 0 0 5 %d %s\n"%(len(o["gen"]),len(o["tokens"])," ".join(map(str,o["tokens"])))); eng.stdin.flush()
    gen=[]; lps=[]
    while True:
        l=eng.stdout.readline().split()
        if l[0]=="L": lps.append({int(l[i]):float(l[i+1]) for i in range(1,len(l),2)})
        elif l[0]=="T": gen.append(int(l[1]))
        elif l[0]=="D": d=l; break
        else: print(" ".join(l))
    same=0
    while same<len(gen) and same<len(o["gen"]) and gen[same]==o["gen"][same]: same+=1
    errs=[abs(lps[i][t]-lp) for i in range(min(same+1,len(lps),len(o["steps"]))) for t,lp in o["steps"][i]["top"] if t in lps[i]]
    print("%4d prompt tok: %2d/%d greedy tokens identical; top-5 logprob error mean %.4f max %.4f; prompt %.1f t/s, gen %.1f t/s"%(
        len(o["tokens"]),same,len(o["gen"]),sum(errs)/max(1,len(errs)),max(errs or [0]),int(d[2])/float(d[4]),(int(d[3])-1)/max(1e-9,float(d[5]))),flush=True)
    eng.stdin.write("S\n"); eng.stdin.flush(); print("   "+eng.stdout.readline().strip())
    if REF and os.path.exists("%s/ref%d.json"%(REF,pi)):
        ref=dict(json.load(open("%s/ref%d.json"%(REF,pi)))["top"]); mine=[abs(lps[0][t]-ref[t]) for t in lps[0] if t in ref]; ll=[abs(lp-ref[t]) for t,lp in o["steps"][0]["top"] if t in ref]
        print("   vs float64 reference (next-token top-5 logprob error): ours %.4f, llama.cpp %.4f"%(sum(mine)/len(mine),sum(ll)/len(ll)))
    if same<len(o["gen"]) and same<len(lps): print("   first difference at step",same,"ours",sorted(lps[same].items(),key=lambda x:-x[1])[:3],"oracle",o["steps"][same]["top"][:3])
eng.stdin.write("Q\n"); eng.stdin.flush()
