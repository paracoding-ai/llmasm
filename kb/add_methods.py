# [METHODS-LIVE-V1] 18 Nov 2026, operator: the house playbooks (kb/methods/*.md: problem solving, Lean checks, Python speed,
# contest math notes) must be in the live knowledge base, not only in a build script or a test VM. This upserts them into the
# algorithms rack in place - same records as build_algo.py (id algo:house/methods/<file>), same embedding - and asks the
# knowledge-base server to reload the rack (/reload_algo), in seconds instead of a full rebuild. A full build_algo.py run
# includes them too. Run as root on the box: python3 kb/add_methods.py
import glob,json,os,re,shutil,sys,time,urllib.request
import numpy as np
K=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,K); import embed
ADIR=os.environ.get("LLMASM_ALGO_DIR","/var/lib/llmasm/algo")
def etext(r):   # as build_algo.etext: the title, then the start of the text without code fences
    t=r["text"].split("\n\n",1)[-1]; core=re.sub(r"```\w*\n","",t)[:520]; return r["title"]+"\n"+core
recs=[json.loads(l) for l in open(os.path.join(ADIR,"recipes.jsonl"))]; emb=np.load(os.path.join(ADIR,"emb.npy"))
assert len(recs)==len(emb), "rack and index differ: %d docs, %d vectors"%(len(recs),len(emb))
pos={r["id"]:i for i,r in enumerate(recs)}; enc=embed.Encoder(4); new=[]; changed=0
for f in sorted(glob.glob(os.path.join(K,"methods","*.md"))):
    t=open(f).read().strip(); h=re.search(r"(?m)^#\s+(.+)$",t); url="asm-engine:kb/methods/"+os.path.basename(f)
    r=dict(id="algo:house/methods/"+os.path.basename(f),source="algo/house",title=(h.group(1) if h else os.path.basename(f))[:200],url=url,
           date=time.strftime("%Y-%m-%d"),text="[house, Apache-2.0] %s\n\n"%url+t[:7000])
    v=np.clip(np.round(enc.encode([etext(r)])*127),-127,127).astype(np.int8)[0]
    if r["id"] in pos:
        i=pos[r["id"]]
        if recs[i]["text"]==r["text"] and recs[i]["title"]==r["title"]: continue
        recs[i]=r; emb[i]=v; changed+=1; print("updated",r["id"])
    else: recs.append(r); new.append(v); print("added",r["id"])
if not new and not changed: print("nothing to do"); sys.exit(0)
if new: emb=np.concatenate([emb,np.stack(new)])
tmp=ADIR+".tmp"; shutil.rmtree(tmp,ignore_errors=True); os.makedirs(tmp)
np.save(os.path.join(tmp,"emb.npy"),emb)
with open(os.path.join(tmp,"recipes.jsonl"),"w") as f:
    for r in recs: f.write(json.dumps(r,ensure_ascii=False)+"\n")
with open(os.path.join(tmp,"meta.jsonl"),"w") as f:
    for r in recs: f.write(json.dumps(dict(id=r["id"],source=r["source"],title=r["title"],url=r["url"],snippet=r["text"][:1800]),ensure_ascii=False)+"\n")
shutil.rmtree(ADIR+".old",ignore_errors=True); os.rename(ADIR,ADIR+".old"); os.rename(tmp,ADIR)
print("rack: %d documents; reload:"%len(recs),urllib.request.urlopen("http://127.0.0.1:8700/reload_algo",timeout=120).read().decode()[:200])
