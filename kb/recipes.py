# Recipes overlay for kb_server: a small rack held apart from the big pack so it can be rebuilt and reloaded in seconds.
#   BM25 over kbpack.tokens (title counted twice) for /search?source=recipes, embed.Index (AVX-512 VNNI scorer) for /similar,
#   full text for /doc. Built by build_recipes.py.
import os,json,math
import kbpack
class Recipes:
    def __init__(s,d,fname="recipes.jsonl"):
        s.d=d; s.docs=[json.loads(l) for l in open(os.path.join(d,fname))]; s.byid={x["id"]:x for x in s.docs}
        s.tf=[]; s.df={}; s.dl=[]
        for x in s.docs:
            c={}
            for t in kbpack.tokens(x["title"],200)*2+kbpack.tokens(x["text"]): c[t]=c.get(t,0)+1
            s.tf.append(c); s.dl.append(sum(c.values()))
            for t in c: s.df[t]=s.df.get(t,0)+1
        s.avg=(sum(s.dl)/len(s.dl)) if s.dl else 1.0; s.idx=None
        if s.docs and os.path.exists(os.path.join(d,"emb.npy")):
            import embed; s.idx=embed.Index(d)
    def search(s,q,k=8):
        N=len(s.docs); terms=list(dict.fromkeys(kbpack.tokens(q,40)))[:16]; sc={}
        for t in terms:
            df=s.df.get(t)
            if not df: continue
            idf=math.log(1+(N-df+0.5)/(df+0.5))
            for i,c in enumerate(s.tf):
                f=c.get(t)
                if f: sc[i]=sc.get(i,0)+idf*f*2.2/(f+1.2*(0.25+0.75*s.dl[i]/s.avg))
        top=sorted(sc.items(),key=lambda x:-x[1])[:max(1,min(int(k or 8),20))]
        return [dict(id=s.docs[i]["id"],source=s.docs[i]["source"],title=s.docs[i]["title"],url="",snippet=s.snip(s.docs[i]["text"],terms),score=round(v,2)) for i,v in top]
    def snip(s,text,terms):
        low=text.lower(); pos=min([p for p in (low.find(t) for t in terms if len(t)>2) if p>=0] or [0])
        a=max(0,pos-200); return ("..." if a else "")+text[a:a+600]
    def similar(s,q,k=3): return s.idx.search(q,k) if s.idx is not None and len(s.docs) else []
    def doc(s,i,off=0):
        x=s.byid.get(i)
        if not x: return dict(error="no such document")
        off=int(off or 0); return dict(id=i,title=x["title"],url="",offset=off,total=len(x["text"]),text=x["text"][off:off+8000])
