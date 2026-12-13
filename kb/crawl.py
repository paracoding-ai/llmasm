# Polite sitemap crawler for docs.cloud.google.com: obeys robots.txt, English pages only, ~6 req/s.
# Saves HTML in batch dirs of 5000; after each batch runs BATCH_HOOK <dir> (normalize + upload).
#   crawl.py OUTDIR "<batch hook command>"
import os,sys,re,time,gzip,subprocess,urllib.request,urllib.robotparser,concurrent.futures as cf,threading
OUT,HOOK=sys.argv[1],sys.argv[2]; os.makedirs(OUT,exist_ok=True)
UA="llmasm-kb-builder/1.0 (documentation index for an internal assistant)"
RP=urllib.robotparser.RobotFileParser("https://docs.cloud.google.com/robots.txt"); RP.read()
def get(u,binary=False):
    r=urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":UA}),timeout=60); b=r.read()
    if u.endswith(".gz") or b[:2]==b"\x1f\x8b": b=gzip.decompress(b)
    return b if binary else b.decode("utf-8","replace")
FAILS=[0]
def sitemap(u,acc):
    if FAILS[0]>=3: return          # three sitemaps in a row failed: stop and use link discovery instead
    for a in range(3):   # sub-sitemaps intermittently return 500: back off and retry
        try: x=get(u); FAILS[0]=0; break
        except Exception as e: err=e; time.sleep(15*(a+1))
    else: FAILS[0]+=1; print("sitemap skipped:",u,repr(err)[:120],flush=True); return
    locs=re.findall(r"<loc>\s*(.*?)\s*</loc>",x)
    if "<sitemapindex" in x:
        for l in locs: sitemap(l,acc)
    else: acc.extend(locs)
HOST="https://docs.cloud.google.com"; MAXPAGES=int(os.environ.get("MAXPAGES","200000"))
def keep(u): return u.startswith(HOST+"/") and "?" not in u and "/hl/" not in u and RP.can_fetch(UA,u)
urls=[]; sitemap(HOST+"/sitemap.xml",urls)
urls=sorted(set(u for u in urls if keep(u)))
print("urls to fetch:",len(urls),flush=True)
LINKS=not urls     # sitemaps unavailable: discover pages by following links from the docs index (same host, robots-allowed)
if LINKS: urls=[HOST+"/docs"]; print("sitemaps unavailable: following links from",urls[0],flush=True)
lock=threading.Lock(); last=[0.0]
def fetch(u):
    with lock:
        w=last[0]+1/6.0-time.time()
        if w>0: time.sleep(w)
        last[0]=time.time()
    for a in range(3):
        try: return get(u)
        except Exception as e:
            if "404" in str(e): return None
            time.sleep(5*(a+1))
    return None
B=5000; seen=set(urls)
def links(h):
    out=[]
    for l in re.findall(r'href="(/[^"#?]*|'+re.escape(HOST)+r'/[^"#?]*)"',h):
        u=(HOST+l if l.startswith("/") else l).rstrip("/")
        if u not in seen and keep(u) and not re.search(r"\.(png|jpe?g|gif|svg|pdf|zip|gz|css|js|json|xml|txt)$",u): seen.add(u); out.append(u)
    return out
bi=0; nb=0
while bi<len(urls) and bi<MAXPAGES:
    d=os.path.join(OUT,"b%04d"%nb); nb+=1
    batch=urls[bi:bi+B]
    if os.path.exists(os.path.join(d,"DONE")) and not LINKS: bi+=len(batch); continue
    os.makedirs(d,exist_ok=True)
    with cf.ThreadPoolExecutor(4) as ex, open(os.path.join(d,"urls.tsv"),"w") as tsv:
        for i,(u,h) in enumerate(zip(batch,ex.map(fetch,batch))):
            if h:
                fn="%05d.html"%i; open(os.path.join(d,fn),"w").write(h); tsv.write("%s\t%s\n"%(fn,u))
                if LINKS: urls.extend(links(h))
    open(os.path.join(d,"DONE"),"w").close(); subprocess.run(HOOK+" "+d,shell=True); bi+=len(batch); print("batch",nb-1,"done:",bi,"fetched, known urls",len(urls),flush=True)
print("CRAWL-DONE",flush=True)
