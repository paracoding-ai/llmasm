# Load knowledge-box docs (gzipped JSONL from the bucket) into Postgres: docs table + ~1500-char chunks with full-text index,
# plus an optional memory graph. Idempotent per file (load_log).   kb_load.py DIR
import os,sys,json,gzip,io,glob,re,psycopg2
D=sys.argv[1]; cx=psycopg2.connect(dbname="kb",user="postgres",host="/var/run/postgresql",port=5433); cx.autocommit=True; c=cx.cursor()
c.execute("""CREATE TABLE IF NOT EXISTS docs(id text PRIMARY KEY, source text, title text, url text, text text);
CREATE TABLE IF NOT EXISTS chunks(doc_id text, seq int, source text, title text, body text,
  tsv tsvector GENERATED ALWAYS AS (setweight(to_tsvector('english',coalesce(title,'')),'A') || to_tsvector('english',body)) STORED);
CREATE TABLE IF NOT EXISTS load_log(file text PRIMARY KEY, docs int, chunks int, at timestamptz DEFAULT now());
CREATE TABLE IF NOT EXISTS mem_entities(id text PRIMARY KEY, name text, entity_type text, aliases jsonb, status text);
CREATE TABLE IF NOT EXISTS mem_obs(id text PRIMARY KEY, entity_id text, text text, confidence text, author text, created_at text);
CREATE TABLE IF NOT EXISTS mem_rel(from_name text, to_name text, relation_type text);""")
def chunks(text,n=1500):
    parts=re.split(r"(\n\s*\n)",text); cur=""
    for p in parts:
        if len(cur)+len(p)>n and cur.strip(): yield cur; cur=""
        while len(p)>2*n: yield p[:n]; p=p[n:]
        cur+=p
    if cur.strip(): yield cur
def esc(s): return (s or "").replace("\\","\\\\").replace("\t"," ").replace("\n","\\n").replace("\r"," ").replace("\x00","")
for fn in sorted(glob.glob(os.path.join(D,"**","*.jsonl.gz"),recursive=True)):
    rel=os.path.relpath(fn,D); c.execute("SELECT 1 FROM load_log WHERE file=%s",(rel,))
    if c.fetchone(): continue
    db=io.StringIO(); cb=io.StringIO(); nd=nc=0; seen=set()
    it=gzip.open(fn,"rt",errors="replace"); bad=False
    while True:
        try: line=next(it)
        except StopIteration: break
        except Exception as e: print("damaged archive, keeping what was readable:",rel,repr(e)[:100],flush=True); bad=True; break   # e.g. a file caught mid-upload
        try: x=json.loads(line)
        except Exception: continue
        if not isinstance(x,dict) or "id" not in x or "source" not in x: continue
        if x["id"] in seen: continue
        seen.add(x["id"]); nd+=1
        db.write("\t".join(esc(x.get(k)) for k in ("id","source","title","url","text"))+"\n")
        for i,ch in enumerate(chunks(x.get("text") or "")): cb.write("\t".join((esc(x["id"]),str(i),esc(x["source"]),esc(x.get("title")),esc(ch)))+"\n"); nc+=1
    c.execute("CREATE TEMP TABLE IF NOT EXISTS d_in (LIKE docs)"); c.execute("TRUNCATE d_in"); db.seek(0); c.copy_expert("COPY d_in FROM STDIN",db)
    c.execute("DELETE FROM chunks WHERE doc_id IN (SELECT id FROM d_in); INSERT INTO docs SELECT * FROM d_in ON CONFLICT (id) DO UPDATE SET source=EXCLUDED.source,title=EXCLUDED.title,url=EXCLUDED.url,text=EXCLUDED.text")
    cb.seek(0); c.copy_expert("COPY chunks(doc_id,seq,source,title,body) FROM STDIN",cb)
    if not bad: c.execute("INSERT INTO load_log(file,docs,chunks) VALUES (%s,%s,%s)",(rel,nd,nc))   # a damaged file is retried at the next load
    print("loaded",rel,nd,"docs",nc,"chunks",flush=True)
g=os.path.join(D,"fleet","graph.json.gz")
if os.path.exists(g):
    G=json.load(gzip.open(g,"rt")); c.execute("TRUNCATE mem_entities, mem_obs, mem_rel")
    for e in G["entities"]: c.execute("INSERT INTO mem_entities VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",(e["id"],e["name"],e.get("entity_type"),json.dumps(e.get("aliases")),e.get("status")))
    for o in G["observations"]: c.execute("INSERT INTO mem_obs VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",(o["id"],o["entity_id"],o["text"],o.get("confidence"),o.get("author"),str(o.get("created_at"))))
    for r in G["relations"]: c.execute("INSERT INTO mem_rel VALUES (%s,%s,%s)",(r["from_name"],r["to_name"],r["relation_type"]))
    print("memory graph",len(G["entities"]),len(G["observations"]),len(G["relations"]))
c.execute("CREATE INDEX IF NOT EXISTS chunks_tsv ON chunks USING gin(tsv); CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id); CREATE INDEX IF NOT EXISTS chunks_src ON chunks(source); ANALYZE")
c.execute("SELECT count(*), (SELECT count(*) FROM chunks), pg_size_pretty(pg_database_size('kb')) FROM docs"); print("KB:",c.fetchone())
