import os
import sys
# Local knowledge-box API for the model's tools (127.0.0.1:8700).
#   /search?q=&source=&k=   ranked chunks (full text; websearch syntax, falls back to any-word match)
#   /doc?id=&offset=        document text, 8000 chars per page
#   /memory?q=              memory-graph entities + facts      /related?name=&depth=  graph neighbourhood
import json,threading,psycopg2,re,time
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
from urllib.parse import urlparse,parse_qs
L=threading.local()
def cur():
    if not getattr(L,"c",None): cx=psycopg2.connect(dbname="kb",user="postgres",host="/var/run/postgresql",port=5433); cx.autocommit=True; L.c=cx.cursor()
    return L.c
SRC={"python":"python/%","gcp":"gcp/%","gcloud":"gcp/gcloud%","api":"gcp/api%","terraform":"gcp/terraform%","docs":"gcp/docs%","samples":"gcp/samples%","fleet":"fleet/%","memory":"fleet/memory%","findings":"fleet/findings%"}
def search(q,source,k,exclude=None):
    c=cur(); like=SRC.get(source,(source+"%") if source else "%"); k=max(1,min(int(k or 8),20))
    sql="""SELECT doc_id,source,title,ts_headline('english',body,qq,'MaxWords=60,MinWords=25,MaxFragments=2') snip,ts_rank_cd(tsv,qq) r
           FROM chunks, %s qq WHERE tsv @@ qq AND source LIKE %%s ORDER BY r DESC LIMIT %%s"""
    c.execute(sql%"websearch_to_tsquery('english',%s)",(q,like,k)); rows=c.fetchall()
    if len(rows)<3:
        words=[w for w in re.findall(r"[A-Za-z0-9_]{2,}",q)][:12]
        if words: c.execute(sql%"to_tsquery('english',%s)",(" | ".join(words),like,k)); rows=rows+[r for r in c.fetchall() if r[0] not in {x[0] for x in rows}]
    c.execute("SELECT id,url FROM docs WHERE id = ANY(%s)",([r[0] for r in rows],)); urls=dict(c.fetchall())
    if exclude:   # benchmark hygiene: drop any hit whose document mentions the case under test
        ex=[e.lower() for e in exclude if len(e)>=6]; c.execute("SELECT id,lower(text) FROM docs WHERE id = ANY(%s)",([r[0] for r in rows],)); tx=dict(c.fetchall())
        rows=[r for r in rows if not any(e in tx.get(r[0],"") or e in (r[2] or "").lower() for e in ex)]
    return [dict(id=r[0],source=r[1],title=r[2],url=urls.get(r[0],""),snippet=r[3]) for r in rows[:k]]
def doc(i,off,exclude=None):
    c=cur(); c.execute("SELECT title,url,text FROM docs WHERE id=%s",(i,)); r=c.fetchone()
    if not r: return dict(error="no such document")
    if exclude and any(e.lower() in r[2].lower() for e in exclude if len(e)>=6): return dict(error="document not available in this session")
    off=int(off or 0); return dict(id=i,title=r[0],url=r[1],offset=off,total=len(r[2]),text=r[2][off:off+8000])
# ---- exact lookup tables --------------------------------------------------------------------------------------------
# /lookup?key=   the complete record for a NAME, in one call: no ranking, no snippets. The key table maps the names people
# actually use (an API method id, a type name, a man page, a gcloud command, an advisory id) to documents. It is built once
# from the loaded documents (and travels with the database snapshot).
KEYS_READY=[False]
KEY_SQL=[
 # Google Cloud REST methods: disc:<api>:<ver>:<method id>
 "INSERT INTO keys SELECT lower(split_part(id,':',4)),id,'api method' FROM docs WHERE source='gcp/api' AND id LIKE 'disc:%:%:%' AND split_part(id,':',4)<>'schema' AND split_part(id,':',4)<>''",
 # Google Cloud REST types: disc:<api>:<ver>:schema:<Name>  (by Name, and by api.Name)
 "INSERT INTO keys SELECT lower(split_part(id,':',5)),id,'api type' FROM docs WHERE source='gcp/api' AND id LIKE 'disc:%:%:schema:%'",
 "INSERT INTO keys SELECT lower(split_part(id,':',2)||'.'||split_part(id,':',5)),id,'api type' FROM docs WHERE source='gcp/api' AND id LIKE 'disc:%:%:schema:%'",
 # an API itself: disc:<api>:<ver>
 "INSERT INTO keys SELECT lower(split_part(id,':',2)),id,'api' FROM docs WHERE source='gcp/api' AND id ~ '^disc:[^:]+:[^:]+$'",
 # gcloud reference pages, by the command as typed
 "INSERT INTO keys SELECT 'gcloud '||replace(regexp_replace(url,'^.*/sdk/gcloud/reference/?',''),'/',' '),id,'gcloud command' FROM docs WHERE source='gcp/docs' AND url LIKE '%/sdk/gcloud/reference/%'",
 # Linux man pages: man/linux:NAME.SEC  (by name, and by name(sec))
 "INSERT INTO keys SELECT lower(regexp_replace(split_part(id,':',2),'\\.[0-9][a-z]*$','')),id,'man page' FROM docs WHERE source='man/linux'",
 "INSERT INTO keys SELECT lower(regexp_replace(split_part(id,':',2),'\\.([0-9][a-z]*)$','(\\1)')),id,'man page' FROM docs WHERE source='man/linux'",
 # advisories by id (CVE-..., GHSA-...)
 "INSERT INTO keys SELECT lower(substr(id,strpos(id,':')+1)),id,'advisory' FROM docs WHERE source LIKE 'osv/%'",
 # proto files by path
 "INSERT INTO keys SELECT lower(substr(id,strpos(id,':')+1)),id,'proto file' FROM docs WHERE source='gcp/protos'",
]
def build_keys():
    try:
        cx=psycopg2.connect(dbname="kb",user="postgres",host="/var/run/postgresql",port=5433); cx.autocommit=True; c=cx.cursor()
        c.execute("SELECT pg_advisory_lock(8700)")   # two servers starting together (boot script + unit) must not build the table at the same time
        c.execute("SELECT to_regclass('keys_done')")
        if c.fetchone()[0] is None:
            c.execute("DROP TABLE IF EXISTS keys; CREATE UNLOGGED TABLE keys(k text, doc_id text, kind text)")
            for q in KEY_SQL: c.execute(q)
            c.execute("CREATE INDEX keys_k ON keys(k text_pattern_ops); ANALYZE keys; CREATE TABLE keys_done(at timestamptz DEFAULT now())")
        c.execute("SELECT count(*) FROM keys"); print("lookup keys ready:",c.fetchone()[0],flush=True); KEYS_READY[0]=True
    except Exception as e: print("lookup keys not built:",repr(e)[:300],flush=True)
PACKDIR=os.environ.get("LLMASM_KB_PACK","")
if not PACKDIR: threading.Thread(target=build_keys,daemon=True).start()
def _vrank(doc_id):   # newest stable API version first: v2 > v1 > v2beta1 > v1alpha
    m=re.match(r"disc:[^:]+:([^:]+)",doc_id); v=m.group(1) if m else ""
    num=tuple(int(x) for x in re.findall(r"\d+",v)[:3]) or (0,)   # v2 -> (2,), v1.1 -> (1,1), 2026-11-01 -> (2026,11,1)
    return (0 if re.search(r"alpha|beta|preview|internal|sandbox",v) else 1,num)
def _doc_row(i):
    c=cur(); c.execute("SELECT id,title,url,text FROM docs WHERE id=%s",(i,)); return c.fetchone()
def _keys_exact(k):
    c=cur(); c.execute("SELECT doc_id,kind FROM keys WHERE k=%s LIMIT 60",(k,)); return c.fetchall()
def _keys_near(k):
    c=cur(); c.execute("SELECT DISTINCT k,kind FROM keys WHERE k LIKE %s ORDER BY k LIMIT 12",(k.replace("%","").replace("_","\\_")+"%",)); near=c.fetchall()
    if not near and "." in k: c.execute("SELECT DISTINCT k,kind FROM keys WHERE k LIKE %s ORDER BY k LIMIT 12",("%."+k.split(".")[-1].replace("%",""),)); near=c.fetchall()
    return near
# gcloud reference pages are long (the page for `gcloud compute instances create` is 60,000 characters, 152 flags) and a
# record is cut at 9,000. So a single flag can be looked up by itself - "gcloud compute instances create --boot-disk-size" -
# and the command's own record starts at NAME (not at the site's navigation) and lists every flag it has.
FLAGREC=os.environ.get("LLMASM_FLAGREC","1")!="0"
GFLAG=re.compile(r"^(--(?:\[no-\])?[a-z0-9][a-z0-9\-]*)",re.M)
GEND=re.compile(r"^(--[a-z0-9\[]|(?:NAME|SYNOPSIS|DESCRIPTION|EXAMPLES?|POSITIONAL ARGUMENTS|COMMANDS|GROUPS|NOTES|API REFERENCE|(?:[A-Z][A-Z ]* )?FLAGS)\s*$)",re.M)
def gcloud_flags(text): return list(dict.fromkeys(m.group(1).replace("[no-]","") for m in GFLAG.finditer(text)))
def gcloud_flag(text,flag):
    """the section of one flag: from its line to the next flag line or section heading"""
    f=flag.replace("[no-]",""); pat=re.compile(r"^--(\[no-\])?%s(?=[=\s,;]|$)"%re.escape(f[2:][3:] if f.startswith("--no-") else f[2:]),re.M); best=None
    for m in pat.finditer(text):
        e=GEND.search(text,m.end())
        sec=text[m.start():e.start() if e else len(text)].strip()
        if best is None or len(sec)>len(best): best=sec   # the synopsis mentions the flag too; the definition is the long one
    return best
def gcloud_clean(text):
    i=text.find("\nNAME\n"); return text[i+1:] if 0<=i<3000 else text
def lookup(key,version="",exclude=None):
    if not KEYS_READY[0]: return dict(error="lookup tables are still being built; try again in a minute, or use search")
    k=re.sub(r"\s+"," ",(key or "").strip().lower()); k=re.sub(r"\(\)$","",k)
    if not k: return dict(error="empty key")
    flag=None; mf=re.match(r"^(gcloud [a-z0-9][a-z0-9 \-]*?)\s+(--[a-z0-9][a-z0-9\-\[\]]*)(=\S*)?$",k) if FLAGREC else None
    if mf and not _keys_exact(k): k,flag=mf.group(1).strip(),mf.group(2)
    rows=[(key.strip(),"document")] if _doc_row(key.strip()) else _keys_exact(k)
    near=[]
    if not rows:   # nothing exact: offer the nearest names instead of a guess
        near=_keys_near(k)
        return dict(found=False,key=key,nearest=[dict(key=a,kind=b) for a,b in near],note="No record has exactly this name. If one of the nearest names is what you meant, look that up; otherwise use search_knowledge.")
    if version: rows=[r for r in rows if (":"+version.lower()+":") in r[0].lower() or r[0].lower().endswith(":"+version.lower())] or rows
    rows=sorted(rows,key=lambda r:_vrank(r[0]),reverse=True)
    d=_doc_row(rows[0][0])
    if exclude and any(e.lower() in d[3].lower() for e in exclude if len(e)>=6): return dict(error="record not available in this session")
    PROV={"api method":"Generated directly from Google's API Discovery document (the machine-readable definition the API itself publishes). Verb, URL template, parameters, request type and response type below are exactly as the API defines them.",
          "api type":"Generated directly from Google's API Discovery document: the type's fields exactly as the API defines them.","api":"Generated from Google's API Discovery document.",
          "gcloud command":"The official gcloud reference page for this command.","man page":"The Linux man-pages project page.","advisory":"The OSV advisory record.","proto file":"The .proto source from googleapis."}
    if FLAGREC and rows[0][1]=="gcloud command":
        body=gcloud_clean(d[3]); fl=gcloud_flags(body)
        if flag:
            sec=gcloud_flag(body,flag)
            if not sec:
                w=flag.strip("-").split("-")[0]; return dict(found=False,key=key,command=k,note="This command has no flag with exactly that name.",nearest=[x for x in fl if w in x][:12] or fl[:40])
            return dict(found=True,kind="gcloud flag",id=d[0],title=d[1],url=d[2],command=k,provenance="The official gcloud reference page for this command: the complete section for this flag.",record=sec[:9000])
        out=dict(found=True,kind=rows[0][1],id=d[0],title=d[1],url=d[2],provenance=PROV["gcloud command"],record=body[:9000])
        if len(body)>9000: out["more"]="The page is long (%d characters) and is cut here. For one flag, look it up by itself: '%s --flag-name' returns that flag's complete section."%(len(body),k)
        out["flags"]=fl[:200]
        return out
    out=dict(found=True,kind=rows[0][1],id=d[0],title=d[1],url=d[2],provenance=PROV.get(rows[0][1],"A document in the knowledge base."),record=d[3][:9000])
    if len(d[3])>9000: out["more"]="record continues: read_document id=%s offset=9000"%d[0]
    if len(rows)>1: out["other_versions_or_matches"]=[r[0] for r in rows[1:13]]; out["note"]="Several records carry this name; the newest stable one is shown. Pass version (e.g. v1) to pick another."
    return out
def memory(q):
    c=cur(); c.execute("""SELECT e.name,e.entity_type,array_agg(o.text ORDER BY o.created_at DESC) FROM mem_entities e LEFT JOIN mem_obs o ON o.entity_id=e.id
       WHERE e.name ILIKE %s OR e.aliases::text ILIKE %s OR e.id IN (SELECT entity_id FROM mem_obs WHERE to_tsvector('english',text) @@ websearch_to_tsquery('english',%s))
       GROUP BY e.name,e.entity_type LIMIT 8""",("%"+q+"%","%"+q+"%",q))
    return [dict(entity=r[0],type=r[1],facts=[x for x in (r[2] or []) if x][:15]) for r in c.fetchall()]
def related(name,depth):
    c=cur(); c.execute("""WITH RECURSIVE g(n,d) AS (SELECT %s::text,0 UNION SELECT CASE WHEN r.from_name=g.n THEN r.to_name ELSE r.from_name END, g.d+1
       FROM mem_rel r JOIN g ON g.n IN (r.from_name,r.to_name) WHERE g.d < %s)
       SELECT DISTINCT r.from_name,r.relation_type,r.to_name FROM mem_rel r JOIN g ON g.n IN (r.from_name,r.to_name) LIMIT 60""",(name,int(depth or 2)))
    return [dict(src=a,rel=b,dst=x) for a,b,x in c.fetchall()]
# /similar?q=&k=&hide=a/,b/&source=   meaning-based search over the problem racks (embeddings in RAM); loaded in the background
EIDX=[None]; EDIR=os.environ.get("LLMASM_EMBED_DIR","/mnt/llmasm/embed")
def _load_index():
    try:
        sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import embed
        if os.path.exists(os.path.join(EDIR,"emb.npy")): EIDX[0]=embed.Index(EDIR); print("similar-problem index loaded:",len(EIDX[0].meta),"docs",flush=True)
    except Exception as e: print("similar-problem index not available:",repr(e)[:200],flush=True)
import threading; threading.Thread(target=_load_index,daemon=True).start()
def similar(q,k,hide,source):
    if EIDX[0] is None: return []
    return EIDX[0].search(q,max(1,min(int(k or 3),10)),tuple(h for h in hide.split(",") if h),source)
# ---- pack backend (kb/kbpack.py): the same endpoints from a compact read-only pack, no Postgres ----
if PACKDIR:
    import bisect,kbpack
    P=kbpack.Pack(PACKDIR); KEYS_READY[0]=True; print("knowledge pack loaded:",P.N,"documents",flush=True)
    def _row(n): return (P.ids[n],P.titles[n],P.urls[n],P.text(n))
    def _doc_row(i):
        n=P.idn.get(i); return _row(n) if n is not None else None
    def _keys_exact(k): return [(P.ids[n],kind) for n,kind in P.keys.get(k,[])][:60]
    def _keys_near(k):
        i=bisect.bisect_left(P.keylist,k); near=[(x,P.keys[x][0][1]) for x in P.keylist[i:i+12] if x.startswith(k)]
        if not near and "." in k:
            suf="."+k.split(".")[-1]; near=[(x,P.keys[x][0][1]) for x in P.keylist if x.endswith(suf)][:12]
        return near
    def search(q,source,k,exclude=None):
        like=SRC.get(source,(source+"%") if source else ""); k=max(1,min(int(k or 8),20))
        hits=P.search(q,like,k*3 if exclude else k); out=[]
        ex=[e.lower() for e in (exclude or []) if len(e)>=6]
        for n,_ in hits:
            if ex:
                tx=P.text(n).lower()
                if any(e in tx or e in P.titles[n].lower() for e in ex): continue
            out.append(dict(id=P.ids[n],source=P.sources[P.src[n]],title=P.titles[n],url=P.urls[n],snippet=P.snippet(n,q)))
            if len(out)>=k: break
        return out
    def doc(i,off,exclude=None):
        r=_doc_row(i)
        if not r: return dict(error="no such document")
        if exclude and any(e.lower() in r[3].lower() for e in exclude if len(e)>=6): return dict(error="document not available in this session")
        off=int(off or 0); return dict(id=i,title=r[1],url=r[2],offset=off,total=len(r[3]),text=r[3][off:off+8000])
    def memory(q):
        ql=q.lower(); words=[w for w in re.findall(r"\w+",ql) if len(w)>2]; ents={e[0]:e for e in P.graph["entities"]}; facts={}
        for eid,text,at in P.graph["obs"]: facts.setdefault(eid,[]).append((at or "",text))
        out=[]
        for eid,e in ents.items():
            name=(e[1] or "").lower(); al=(e[3] or "").lower()
            fl=" ".join(t for _,t in facts.get(eid,[])).lower()
            if ql in name or ql in al or (words and all(w in fl for w in words)):
                out.append(dict(entity=e[1],type=e[2],facts=[t for _,t in sorted(facts.get(eid,[]),reverse=True)][:15]))
            if len(out)>=8: break
        return out
    def related(name,depth):
        seen={name}; frontier={name}; out=set()
        for _ in range(int(depth or 2)):
            nxt=set()
            for a,r,b in P.graph["rel"]:
                if a in frontier or b in frontier:
                    out.add((a,r,b)); nxt|={a,b}
            frontier=nxt-seen; seen|=nxt
        return [dict(src=a,rel=r,dst=b) for a,r,b in list(out)[:60]]
# [RECIPES-V1] the recipes rack (kb/recipes.py, built by kb/build_recipes.py): past fleet work as task -> what was done ->
# evidence. /search?source=recipes, /doc?id=recipes/..., merged into /similar by score, /reload_recipes after a rebuild.
RDIR=os.environ.get("LLMASM_RECIPES_DIR","/var/lib/llmasm/recipes"); RX=[None]
def _load_recipes():
    try:
        sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import recipes
        if os.path.exists(os.path.join(RDIR,"recipes.jsonl")): RX[0]=recipes.Recipes(RDIR); print("recipes loaded:",len(RX[0].docs),flush=True)
    except Exception as e: print("recipes not available:",repr(e)[:200],flush=True)
    return dict(ok=RX[0] is not None,recipes=len(RX[0].docs) if RX[0] else 0)
threading.Thread(target=_load_recipes,daemon=True).start()
# [RUNLEARN-V1] POST /learn {id,title,text}: one more recipe, from the appliance's own verified run (the gateway sends it
# after a task ended SOLVED with its answer supported by the tool results). Kept in LLMASM_RUNS_DIR/runs.jsonl (build_recipes.py
# merges that file on every rebuild) and added to the live rack at once: one embedding, files rewritten, rack reloaded.
RUNS=os.environ.get("LLMASM_RUNS_DIR","/var/lib/llmasm/runs"); _learn_lock=threading.Lock()
def _learn(d):
    from scrub import scrub
    import numpy as np
    rid=str(d.get("id") or ""); title=scrub(str(d.get("title") or ""))[:200]; text=scrub(str(d.get("text") or ""))[:7000]
    if not re.match(r"^recipes/(run|web)-[0-9a-f]{12}$",rid) or len(text)<160 or not title: return dict(error="need id recipes/run-<12 hex> or recipes/web-<12 hex>, a title and at least 160 chars of text")
    web=rid.startswith("recipes/web-")   # [WEBLEARN-V1] facts learned from a web search or a page, in our own words
    R=RX[0]
    if R is None or R.idx is None: return dict(error="recipes rack not loaded")
    with _learn_lock:
        if rid in R.byid: return dict(ok=True,known=True,recipes=len(R.docs))
        rec=dict(id=rid,source="recipes/web" if web else "recipes/run",title=title,url=str(d.get("url") or "")[:500] if web else "",date=time.strftime("%Y-%m-%d"),text=text)
        os.makedirs(RUNS,exist_ok=True)
        with open(os.path.join(RUNS,"runs.jsonl"),"a") as f: f.write(json.dumps(rec,ensure_ascii=False)+"\n")
        a=text.find("TASK:"); b=text.find("WHAT WAS DONE"); core=(text[a:a+260]+" "+text[b:b+260]) if a>=0 and b>=0 else text[:520]
        if web: core=text.split("\n",1)[0][:400]   # matched on the question it answers, so a repeat of it scores near 1.0
        v=np.clip(np.round(R.idx.enc.encode([(core if web else title+"\n"+core)])*127),-127,127).astype(np.int8)
        emb=np.concatenate([np.asarray(R.idx.emb),v]); tmp=os.path.join(RDIR,"emb.tmp.npy"); np.save(tmp,emb); os.replace(tmp,os.path.join(RDIR,"emb.npy"))
        with open(os.path.join(RDIR,"meta.jsonl"),"a") as f: f.write(json.dumps(dict(id=rid,source=rec["source"],title=title,url=rec["url"],snippet=text[:1800]),ensure_ascii=False)+"\n")
        with open(os.path.join(RDIR,"recipes.jsonl"),"a") as f: f.write(json.dumps(rec,ensure_ascii=False)+"\n")
        return dict(_load_recipes(),learned=rid)
# [WEBLEARN-V1] GET /web_cache?q=&min=  the closest learned web entry for a query (score = meaning similarity), so the
# appliance can answer from what it already learned instead of paying for the same search again.
def web_cache(q,mn):
    R=RX[0]
    if R is None or R.idx is None or not q: return dict(hit=None)
    try: hits=R.idx.search(q,3,source="recipes/web")
    except Exception as e: return dict(hit=None,error=repr(e)[:200])
    hits=[h for h in hits if h.get("score",0)>=float(mn or 0.9) and h["id"] in R.byid]
    if not hits: return dict(hit=None)
    x=R.byid[hits[0]["id"]]; return dict(hit=dict(id=x["id"],title=x["title"],date=x.get("date",""),url=x.get("url",""),score=hits[0]["score"],text=x["text"]))
# [CODE-V1] the code rack: every definition (function, class, route, label) in the fleet's own source, built by
# kb/build_code.py into LLMASM_CODE_DIR/code.jsonl and kept current by llmasm-codeindex.timer. /search?source=code finds a
# definition by its exact name first (also the last part of a dotted or route name), then by words; /doc?id=code:... gives
# its text; /reload_code after a rebuild. "Where is X defined" is one lookup instead of several greps and file reads.
CDIR=os.environ.get("LLMASM_CODE_DIR","/var/lib/llmasm/code"); CX=[None,{}]
def _load_code():
    try:
        sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import recipes
        if os.path.exists(os.path.join(CDIR,"code.jsonl")):
            R=recipes.Recipes(CDIR,"code.jsonl"); sym={}
            for i,x in enumerate(R.docs):
                name=x["title"].split(" (",1)[0].strip().lower()
                for k in {name,name.rsplit(".",1)[-1],name.split(" ",1)[-1]}:
                    if k: sym.setdefault(k,[]).append(i)
            CX[0]=R; CX[1]=sym; print("code rack loaded:",len(R.docs),flush=True)
    except Exception as e: print("code rack not available:",repr(e)[:200],flush=True)
    return dict(ok=CX[0] is not None,symbols=len(CX[0].docs) if CX[0] else 0)
threading.Thread(target=_load_code,daemon=True).start()
def code_search(q,k):
    R=CX[0]
    if not R: return []
    k=max(1,min(int(k or 8),20)); out=[]; seen=set()
    # exact names: the whole query, and inside a sentence only words that look like identifiers (pcStatusChecks, att_a, /api/x)
    for w in [q.strip().lower()]+[t.lower() for t in re.findall(r"[A-Za-z_/][A-Za-z0-9_./:-]{2,}",q) if re.search(r"[A-Z_/.0-9]",t[1:])]:
        for i in CX[1].get(w,[])[:k]:
            if i not in seen: seen.add(i); x=R.docs[i]; out.append(dict(id=x["id"],source="code",title=x["title"],url="",snippet=x["text"][:600],score=99.0))
    for h in R.search(q,k):
        if h["id"] not in {o["id"] for o in out}: out.append(h)
    return out[:k]
_search0,_doc0,_similar0=search,doc,similar
def search(q,source,k,exclude=None):
    if (source or "").startswith("recipes"): return RX[0].search(q,k) if RX[0] else []
    if (source or "")=="code": return code_search(q,k)
    return _search0(q,source,k,exclude)
def doc(i,off,exclude=None):
    if str(i).startswith("recipes/"): return RX[0].doc(i,off) if RX[0] else dict(error="recipes not loaded")
    if str(i).startswith("code:"): return CX[0].doc(i,off) if CX[0] else dict(error="code rack not loaded")
    if str(i).startswith("algo:"): return AX[0].doc(i,off) if AX[0] else dict(error="algorithms rack not loaded")
    return _doc0(i,off,exclude)
# [ALGO-RACK-V1] the algorithms rack (kb/build_algo.py): standard algorithms - write-ups and code from cp-algorithms, TheAlgorithms,
# PyRival and KACTL - searched with every /similar like the recipes rack (or alone with source=algo); /doc serves algo:... ids.
ADIR=os.environ.get("LLMASM_ALGO_DIR","/var/lib/llmasm/algo"); AX=[None]
def _load_algo():
    try:
        sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import recipes
        if os.path.exists(os.path.join(ADIR,"recipes.jsonl")): AX[0]=recipes.Recipes(ADIR); print("algorithms rack loaded:",len(AX[0].docs),flush=True)
    except Exception as e: print("algorithms rack not available:",repr(e)[:200],flush=True)
    return dict(ok=AX[0] is not None,algo=len(AX[0].docs) if AX[0] else 0)
threading.Thread(target=_load_algo,daemon=True).start()
def similar(q,k,hide,source):
    if (source or "").startswith("algo"): return AX[0].similar(q,max(1,min(int(k or 3),10))) if AX[0] else []
    rs=(source or "").startswith("recipes"); out=[] if rs else _similar0(q,k,hide,source)
    if RX[0] and (rs or not source) and "recipes" not in (hide or ""):
        kk=max(1,min(int(k or 3),10)); seen=set(); m=[]
        for h in sorted(out+RX[0].similar(q,kk),key=lambda h:-h.get("score",0)):
            if h.get("id") in seen: continue
            seen.add(h.get("id")); m.append(h)
        out=m[:kk]
    if AX[0] and not source and "algo" not in (hide or ""):   # [ALGO-RACK-V1]
        kk=max(1,min(int(k or 3),10)); out=sorted(out+AX[0].similar(q,kk),key=lambda h:-h.get("score",0))[:kk]
    return out
class H(BaseHTTPRequestHandler):
    def log_message(self,*a): pass
    def do_GET(self):
        u=urlparse(self.path); a={k:v[0] for k,v in parse_qs(u.query).items()}
        try:
            ex=[e for e in a.get("exclude","").split("|") if e]
            if u.path=="/search": out=search(a.get("q",""),a.get("source",""),a.get("k"),ex)
            elif u.path=="/doc": out=doc(a.get("id",""),a.get("offset"),ex)
            elif u.path=="/lookup": out=lookup(a.get("key",""),a.get("version",""),ex)
            elif u.path=="/memory": out=memory(a.get("q",""))
            elif u.path=="/related": out=related(a.get("name",""),a.get("depth"))
            elif u.path=="/similar": out=similar(a.get("q",""),a.get("k"),a.get("hide",""),a.get("source",""))
            elif u.path=="/web_cache": out=web_cache(a.get("q",""),a.get("min"))
            elif u.path=="/health": out=dict(ok=True,similar=EIDX[0] is not None,lookup=KEYS_READY[0],recipes=len(RX[0].docs) if RX[0] else 0)
            elif u.path=="/reload_recipes": out=_load_recipes()
            elif u.path=="/reload_code": out=_load_code()
            elif u.path=="/reload_algo": out=_load_algo()
            else: out=dict(error="unknown endpoint")
        except Exception as e: L.c=None; out=dict(error=repr(e)[:300])
        b=json.dumps(out,ensure_ascii=False).encode(); self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers(); self.wfile.write(b)
def _post(self):
    try:
        n=int(self.headers.get("Content-Length") or 0); d=json.loads(self.rfile.read(min(n,200000)) or b"{}")
        out=_learn(d) if urlparse(self.path).path=="/learn" else dict(error="unknown endpoint")
    except Exception as e: out=dict(error=repr(e)[:300])
    b=json.dumps(out).encode(); self.send_response(200); self.send_header("Content-Type","application/json"); self.end_headers(); self.wfile.write(b)
H.do_POST=_post
ThreadingHTTPServer(("127.0.0.1",8700),H).serve_forever()
