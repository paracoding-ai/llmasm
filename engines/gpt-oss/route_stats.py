#!/usr/bin/env python3
# Routing statistics while writing real text: how lopsided the expert weights are, how often a layer's favourite expert
# is used, how many experts repeat from one token to the next.   route_stats.py ENGINE MODEL.gguf TEXTFILE [threads]
import subprocess,sys,os
eng,model,textfile=sys.argv[1:4]; nt=sys.argv[4] if len(sys.argv)>4 else str(os.cpu_count())
tok=subprocess.Popen([os.path.join(os.path.dirname(eng),"oss_tok"),model],stdin=subprocess.PIPE,stdout=subprocess.PIPE); assert tok.stdout.readline().startswith(b"READY")
def enc(b): tok.stdin.write(b"E 1 1 %d\n"%len(b)+b); tok.stdin.flush(); return [int(x) for x in tok.stdout.readline().split()[1:]]
P=[b"<|start|>user<|message|>Explain step by step how a write-ahead log makes a database crash-safe, then give a short C example.<|end|><|start|>assistant",
   b"<|start|>user<|message|>Which gcloud command lists Compute Engine instances in a project, and how do I filter by zone and status? Think it through.<|end|><|start|>assistant",
   open(textfile,"rb").read()[:3000]]
ids=[enc(p) for p in P]; tok.kill()
p=subprocess.Popen([eng,model,nt],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=dict(os.environ,XSTAT="1")); assert p.stdout.readline().strip()=="READY"
tot=0;tt=0
for t in ids:
    p.stdin.write("G 0 400 0 1 1 0 1 0 %d %s\n"%(len(t)," ".join(map(str,t)))); p.stdin.flush()
    while True:
        r=p.stdout.readline().split()
        if r[0]=="D": tot+=int(r[3]); tt+=float(r[5]); break
        if r[0]=="E": raise SystemExit(" ".join(r))
p.stdin.write("S\n"); p.stdin.flush()
print("wrote %d tokens at %.1f t/s"%(tot,tot/tt))
while True:
    l=p.stdout.readline()
    if l.startswith("ROUTE"): print(l.strip()); break
    if not l: break
p.stdin.write("Q\n"); p.stdin.flush()
