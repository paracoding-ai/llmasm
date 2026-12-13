#!/usr/bin/env python3
# gbench.py ENGINE SIZES [NGEN]  -- our Gemma engine on real text: prompt-reading speed, writing speed, the engine's own
# profile lines and the generated tokens (to compare builds for identical output). Mode 4 = batched prompt + generation.
import os,sys,subprocess,time,glob,json,re
R="/opt/llmasm/repo"; M="/var/lib/llmasm/models/gemma-4-31B_q4_0-it.gguf"
eng=sys.argv[1]; sizes=[int(x) for x in sys.argv[2].split(",")]; ngen=sys.argv[3] if len(sys.argv)>3 else "64"; NT=os.environ.get("NT","32"); mode=os.environ.get("MODE","4")
tok=subprocess.Popen([R+"/build/oss_tok",M],stdin=subprocess.PIPE,stdout=subprocess.PIPE); assert tok.stdout.readline().startswith(b"READY")
def enc(t):
    b=t.encode(); tok.stdin.write(b"E 1 0 %d\n"%len(b)+b); tok.stdin.flush(); return [int(x) for x in tok.stdout.readline().split()[1:]]
text=""
for f in sorted(glob.glob(R+"/oss/*.py")+glob.glob(R+"/image/*.py")+glob.glob(R+"/kb/*.py")): text+="\n### FILE %s\n"%os.path.basename(f)+open(f,errors="replace").read()
ids=enc("<start_of_turn>user\nRead these source files, then say in two sentences what the code is for.\n"+text); print("corpus tokens",len(ids),flush=True)
out={}
for n in sizes:
    p=ids[:n-8]+enc("\n<end_of_turn>\n<start_of_turn>model\n")[1:]
    t=time.time(); r=subprocess.run([eng,M,NT,ngen,mode]+[str(x) for x in p],capture_output=True,text=True,env=dict(os.environ)); o=r.stdout
    pm=re.search(r"prompt (\d+) tokens in ([\d.]+)s \(([\d.]+) t/s\)",o); gm=re.search(r"generated \d+ tokens in [\d.]+s: ([\d.]+) t/s(.*)",o) or re.search(r"SPEC kmax \d+ pmin [\d.]+: \d+ tokens in [\d.]+s = ([\d.]+) t/s(.*)",o); om=re.search(r"^OUT(.*)$",o,re.M)
    out[n]=dict(prompt=len(p),prefill_tps=float(pm.group(3)) if pm else None,gen_tps=float(gm.group(1)) if gm else None,gen=[int(x) for x in om.group(1).split()] if om else None,wall=round(time.time()-t,1))
    print("n=%d read %s tok/s | write %s tok/s%s | wall %.0fs"%(len(p),out[n]["prefill_tps"],out[n]["gen_tps"],gm.group(2) if gm else "",time.time()-t),flush=True)
    for l in o.split("\n"):
        if re.match(r"^(PROF|loaded|repacked|batched|KV)",l): print("   ",l[:200],flush=True)
    if not om: print("   ENGINE OUTPUT TAIL:",(o+r.stderr)[-400:],flush=True)
json.dump(out,open(os.environ.get("OUT","/root/bench/gbench.json"),"w"))
