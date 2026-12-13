#!/usr/bin/env python3
# [KVLIB-V1] gate 1: greedy continuation after "L" (snapshot put back) must give the same tokens as after a full re-read.
# Drives the engine binary directly over its stdin protocol. Usage: kvgate1.py ENGINE OUTDIR
import os,sys,json,time,threading,queue,glob,subprocess
W="/srv/kv/kvlib"; sys.path.insert(0,W+"/gemma")
os.environ.setdefault("GEMMA_MODEL","/var/lib/llmasm/models/gemma-4-26B_q4_0-it.gguf")
import server as SV
ENGINE,OUT=sys.argv[1],sys.argv[2]; os.makedirs(OUT,exist_ok=True)
DRAFT="/var/lib/llmasm/models/mtp-gemma-4-26B-A4B-it-Q4_0.gguf"; G=int(os.environ.get("KVG_GEN","96"))
LOG=open(OUT+"/gate.log","a")
def log(*a):
    m=" ".join(str(x) for x in a); print(m,flush=True); LOG.write(time.strftime("%H:%M:%S ")+m+"\n"); LOG.flush()
TOK=SV.Tok(); CHAT=SV.Chat(TOK)
# ---- prompts: Flow Hood-like (a long fixed part: instructions + reference docs, then a task), from the repo's own docs
docs=[]
for p in sorted(glob.glob(W+"/docs/*.md"))+sorted(glob.glob(W+"/results/*.md"))+[W+"/README.md"]:
    try: docs.append((os.path.basename(p),open(p).read()))
    except Exception: pass
def build(target,seed):
    sysmsg="You are a coding agent on the Paracoding fleet. Follow the house rules below, use the reference material, answer precisely.\n\n"
    i=seed; parts=[]
    while True:
        nm,t=docs[i%len(docs)]; i+=1
        cand=sysmsg+"".join(parts)+"\n## %s\n%s\n"%(nm,t)
        n=len(TOK.encode(cand))
        if n>target-400:
            room=target-400-len(TOK.encode(sysmsg+"".join(parts)))
            if room>200: parts.append("\n## %s\n%s\n"%(nm,t[:room*3]))
            break
        parts.append("\n## %s\n%s\n"%(nm,t))
    sm=sysmsg+"".join(parts)
    ms=[{"role":"system","content":sm},{"role":"user","content":"Task %d: in a few sentences, say which of the documents above matters most for making long prompts cheaper to read again, and why. Then list three concrete risks."%seed}]
    ids=TOK.encode(CHAT.render(ms,None,True)); hp=TOK.encode(CHAT.t.render(messages=CHAT.prep(ms[:1]),tools=None,add_generation_prompt=False,enable_thinking=True,bos_token="",eos_token=""))
    h=0
    while h<min(len(hp),len(ids)) and hp[h]==ids[h]: h+=1
    return ids,h
P={}
for name,tg,seed in (("p2k",2000,3),("p8k",8000,7),("p20k",20000,1)):
    ids,h=build(tg,seed); P[name]=(ids,h); log("prompt",name,"tokens",len(ids),"fixed part",h)
# ---- engine
env=dict(os.environ,MTP=DRAFT,GEMMA_FULL_SLOTS="1",CPU0="1",GEMMA_KVLIB_DIR=OUT+"/kvdir"); env.pop("GEMMA_KVLIB_BF16",None)
t0=time.time(); E=subprocess.Popen([ENGINE,os.environ["GEMMA_MODEL"],"15","0","8"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
while True:
    l=E.stdout.readline()
    if not l: log("engine died at start"); sys.exit(1)
    if l.strip()=="READY": break
log("engine ready in %.1fs"%(time.time()-t0))
Q=queue.Queue(); KQ=queue.Queue(); WQ=queue.Queue()
def rd():
    for l in E.stdout:
        f=l.split()
        if not f: continue
        if f[0]=="K": (WQ if len(f)>1 and f[1]=="W" else KQ).put(f)
        elif f[0] in ("T","D","E"): Q.put(f)
        else: log("engine:",l.rstrip())
threading.Thread(target=rd,daemon=True).start()
NID=[0]
def job(slot,keep,toks,maxgen=G,ck=0):
    NID[0]+=1; jid=NID[0]; st=CHAT.STOPS
    E.stdin.write("J %d %d %d %d %d %d %s %d %s\n"%(jid,slot,keep,maxgen,ck,len(st)," ".join(map(str,st)),len(toks)," ".join(map(str,toks)))); E.stdin.flush()
    out=[]
    while True:
        f=Q.get(timeout=900)
        if int(f[1])!=jid: continue
        if f[0]=="T": out.append(int(f[2]))
        elif f[0]=="D": return out,dict(npos=int(f[2]),prompt_s=float(f[3]),gen_s=float(f[4]))
        else: return None," ".join(f[2:])
def kc(line):
    E.stdin.write(line+"\n"); E.stdin.flush(); return KQ.get(timeout=600)
R={"prompts":{k:dict(n=len(v[0]),fixed=v[1]) for k,v in P.items()},"cases":[],"saves":[],"loads":[]}
def save(slot,n,key,lo=None,fmt=0):
    f=kc("S %d %d %s %d %d"%(slot,n,key,n if lo is None else lo,fmt))
    if f[1]!="S": log("SAVE FAILED",key," ".join(f)); return None
    d=dict(key=key,n=int(f[3]),lo=int(f[4]),bytes=int(f[5]),ms=float(f[6]),fnv=f[7],src=f[8],fmt=fmt,bytes_per_pos=int(f[5])/int(f[3]))
    log("saved",key,"n",d["n"],"lo",d["lo"],"%.3f GB"%(d["bytes"]/2**30),"%.1f ms"%d["ms"],d["src"],"fmt",fmt,"%.1f KB/pos"%(d["bytes_per_pos"]/1024)); R["saves"].append(d); return d
def load(slot,key):
    f=kc("L %d %s"%(slot,key))
    if f[1]!="L": log("LOAD FAILED",key," ".join(f)); return None
    d=dict(key=key,slot=slot,n=int(f[3]),minkeep=int(f[5]),bytes=int(f[6]),ms=float(f[7]),src=f[8])
    log("loaded",key,"into slot",slot,"n",d["n"],"minkeep",d["minkeep"],"%.1f ms"%d["ms"],d["src"]); R["loads"].append(d); return d
def zero(slot): f=kc("KZ %d"%slot); assert f[1]=="Z",f
def case(name,ref,got,extra=None):
    same=got==ref; k=0
    while k<min(len(ref),len(got or [])) and ref[k]==got[k]: k+=1
    d=dict(case=name,same=same,ntok=len(got or []),first_diff=None if same else k,tokens=got); d.update(extra or {})
    R["cases"].append(d); log("CASE",name,"SAME" if same else "DIFFERENT (first difference at token %d of %d/%d)"%(k,len(ref),len(got or [])),extra or "")

A=512   # the engine reads a prompt in batches of PB=512 positions from where it starts: a continuation from a multiple of 512 is batched exactly like a full read
def cmp(k1,k2):
    f=kc("KC %s %s"%(k1,k2)); log("compare",k1,k2,":"," ".join(f[2:])); R.setdefault("compares",[]).append(" ".join(f[2:])); return f[4]=="same"
REF={}
for name,(ids,h) in P.items():
    out,d=job(0,0,ids); REF[name]=out; R["prompts"][name].update(full_read_s=d["prompt_s"],ref=out)
    log("reference",name,"read %d in %.2fs (%.0f tok/s), wrote %d"%(len(ids),d["prompt_s"],len(ids)/d["prompt_s"],len(out)))
NAT={}
for name in ("p20k","p8k","p2k"):
    ids,h=P[name]; ha=h-h%A; R["prompts"][name]["aligned"]=ha
    ck=5120 if name=="p20k" else 0
    out,d=job(0,0,ids[:h],maxgen=300 if name=="p20k" else 1,ck=ck); R["prompts"][name]["fixed_read_s"]=d["prompt_s"]
    log("read fixed part",name,h,"in %.2fs"%d["prompt_s"],"npos",d["npos"])
    for fmt in (0,1):
        save(0,ha,"%sa%d"%(name,fmt),ha,fmt); save(0,h,"%su%d"%(name,fmt),h,fmt)
    if name=="p20k":
        save(0,d["npos"],"p20kspan",ha,0); save(0,5120,"p20kck",5120,0)
        f=kc("S 0 3072 p20kbad 3072 0"); log("expected stale refusal:"," ".join(f)); R["stale_refusal"]=" ".join(f)
    # the existing path (no load): continue in the slot at h; then the same after a load must give the same tokens
    out,d=job(0,h,ids[h:]); NAT[name]=out; case(name+" existing cache path, continued at %d (no load) vs full read"%h,REF[name],out)
    for fmt in (0,1):
        zero(0); ld=load(0,"%sa%d"%(name,fmt))
        if ld:
            if fmt==0 or name=="p2k": save(0,ha,"%sa%dre"%(name,fmt),ha,fmt); cmp("%sa%d"%(name,fmt),"%sa%dre"%(name,fmt)); kc("X %sa%dre"%(name,fmt))
            out,d=job(0,ha,ids[ha:]); case("%s L %s at %d (aligned) vs full read"%(name,"f32" if fmt==0 else "bf16",ha),REF[name],out,dict(load_ms=ld["ms"],tail=len(ids)-ha))
        zero(0); ld=load(0,"%su%d"%(name,fmt))
        if ld:
            out,d=job(0,h,ids[h:]); case("%s L %s at %d (unaligned) vs existing cache path"%(name,"f32" if fmt==0 else "bf16",h),NAT[name],out,dict(load_ms=ld["ms"]))
    for k in ("%su0"%name,"%su1"%name,"%sa1"%name): kc("X "+k)
    if name!="p20k": continue
    zero(0); ld=load(0,"p20kspan")
    if ld:
        out,d=job(0,ha,ids[ha:]); case("p20k L span (n %d, continued at %d) vs full read"%(ld["n"],ha),REF["p20k"],out)
        r=job(0,100,ids[100:])[1]; log("expected deep refusal:",r); R["deep_refusal"]=r
    zero(0); ld=load(0,"p20kck")
    if ld: out,d=job(0,5120,ids[5120:]); case("p20k L ck (saved from the checkpoint at 5120) vs full read",REF["p20k"],out)
    for k in ("p20kspan","p20kck"): kc("X "+k)
ids,h=P["p20k"]; ha=h-h%A
ids8,h8=P["p8k"]; ha8=h8-h8%A; job(0,0,ids8,maxgen=8); ld=load(0,"p20ka0")
if ld: out,d=job(0,ha,ids[ha:]); case("p20k L f32 after another conversation in the slot vs full read",REF["p20k"],out)
ids2,h2=P["p2k"]; ha2=h2-h2%A; zero(1); ld=load(1,"p2ka0")
if ld: out,d=job(1,ha2,ids2[ha2:]); case("p2k L f32 into slot 1 vs full read",REF["p2k"],out)
E.stdin.write("W p8ka0\n"); E.stdin.flush(); f=WQ.get(timeout=600); log("spill:"," ".join(f)); R["spill"]=" ".join(f)
for fn in glob.glob(OUT+"/kvdir/p8ka0.*.kv"):
    fd=os.open(fn,os.O_RDONLY); os.fsync(fd); os.posix_fadvise(fd,0,0,os.POSIX_FADV_DONTNEED); os.close(fd); R["spill_file_bytes"]=os.path.getsize(fn)
zero(0); ld=load(0,"p8ka0")
if ld:
    save(0,ha8,"p8kdre",ha8,0); cmp("p8ka0","p8kdre"); E.stdin.write("W p8ka0\n"); E.stdin.flush(); log("spill again (file kept):"," ".join(WQ.get(timeout=60)))
    out,d=job(0,ha8,ids8[ha8:]); case("p8k L f32 from disk vs full read",REF["p8k"],out,dict(load_ms=ld["ms"]))
f=kc("KI")
while True:
    log("store:"," ".join(f))
    if f[2]=="end": break
    f=KQ.get(timeout=60)
json.dump(R,open(OUT+"/gate.json","w"),indent=1)
E.stdin.write("Q\n"); E.stdin.flush(); E.wait(timeout=60)
log("ALL SAME" if all(c["same"] for c in R["cases"] if "existing cache path" not in c["case"]) else "SOME DIFFERENT")
