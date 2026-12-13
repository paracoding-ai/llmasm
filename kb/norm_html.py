# HTML pages (a crawl dir: one .html per URL plus urls.tsv) -> text docs.   norm_html.py DIR SOURCE OUT.jsonl.gz
import os,sys,json,gzip,re
from html.parser import HTMLParser
class P(HTMLParser):
    def __init__(s): super().__init__(); s.out=[]; s.skip=0; s.title=""; s.int=False
    def handle_starttag(s,t,a):
        if t in ("script","style","nav","header","footer","noscript","svg","devsite-header","devsite-footer-linkboxes","devsite-book-nav"): s.skip+=1
        if t=="title": s.int=True
        if t in ("p","div","li","tr","h1","h2","h3","h4","pre","br","section","table","dt","dd"): s.out.append("\n")
        if t in ("h1","h2","h3","h4"): s.out.append("# ")
    def handle_endtag(s,t):
        if t in ("script","style","nav","header","footer","noscript","svg","devsite-header","devsite-footer-linkboxes","devsite-book-nav") and s.skip: s.skip-=1
        if t=="title": s.int=False
    def handle_data(s,d):
        if s.int: s.title+=d
        elif not s.skip: s.out.append(d)
d,src,out=sys.argv[1:4]; urls=dict(l.rstrip("\n").split("\t",1) for l in open(os.path.join(d,"urls.tsv")) if "\t" in l); n=0
with gzip.open(out,"wt") as f:
    for fn,url in urls.items():
        try: h=open(os.path.join(d,fn),encoding="utf-8",errors="replace").read()
        except Exception: continue
        m=re.search(r"<article.*?</article>",h,re.S) or re.search(r"<main.*?</main>",h,re.S); body=m.group(0) if m else h
        p=P(); p.feed(body); t=re.sub(r"\n\s*\n+","\n\n",re.sub(r"[ \t]+"," ","".join(p.out))).strip()
        if len(t)<200: continue
        ph=P(); ph.feed(h[:5000]); title=(ph.title or url).strip()
        f.write(json.dumps(dict(id="%s:%s"%(src,url),source=src,title=title,url=url,text=t))+"\n"); n+=1
print(src,"pages",n)
