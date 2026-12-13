# kbpack.py -- the knowledge base as a compact, read-only pack (no Postgres): zstd-compressed documents, our own
# block-packed inverted index (BM25), the exact lookup keys and the memory graph. Built once from the loaded Postgres
# knowledge base; served by kb_server.py when LLMASM_KB_PACK points at the pack directory.
#   build:  python3 kbpack.py build OUTDIR [workers]
#   query:  python3 kbpack.py search OUTDIR "words" [source]
#
# Layout (all little-endian, memory-mapped):
#   docs.zst     concatenated per-document zstd frames (one dictionary per source family)   doc_off.u64, doc_dict.u8
#   ids.txt      document ids, one per line (index = document number); src.u16 + sources.json (source per document)
#   titles.zst, urls.zst   one zstd frame each, newline separated
#   term_h.i64   sorted 63-bit term hashes -> term_off.u64 / term_nblk.u32 / term_df.u32 into post.bin
#   post.bin     postings: blocks of up to 128 documents; per block a header (first doc u32, bit width u8, count u8),
#                the doc-number deltas bit-packed at that width, then term frequencies as 4-bit nibbles
#   dlen.u16     document length in tokens (BM25)     keys.json.zst exact lookup     graph.json.zst memory graph
import os,sys,re,json,math,struct,hashlib,mmap,time,ctypes,threading
import numpy as np
try: import zstandard as zstd
except ImportError: zstd=None

WORD=re.compile(r"[A-Za-z0-9_]+")
CAMEL=re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[0-9]+")
STOP=set("a an and are as at be but by for from has have if in into is it its of on or that the their then there these this to was were will with not no can you your we our they he she i me my do does did so than too very also any all".split())
BLOCK=128; MAXTOK=6000; TITLEW=3

def stem(w):
    if len(w)>4 and w.endswith("ies"): return w[:-3]+"y"
    if len(w)>3 and w.endswith("s") and not w.endswith("ss") and not w.endswith("us"): return w[:-1]
    return w
def tokens(text,limit=MAXTOK):
    """word tokens: lowercase words, plus camelCase / snake_case parts; light plural stemming."""
    out=[]
    for m in WORD.finditer(text):
        w=m.group(0)
        if len(w)>60: continue
        lw=w.lower()
        if lw not in STOP and len(lw)>1: out.append(stem(lw))
        if "_" in w or (not w.islower() and not w.isupper()):
            for p in CAMEL.findall(w.replace("_"," ")):
                pl=p.lower()
                if pl!=lw and len(pl)>1 and pl not in STOP: out.append(stem(pl))
        if len(out)>=limit: break
    return out
def th(t): return int.from_bytes(hashlib.blake2b(t.encode(),digest_size=8).digest(),"little")>>1   # 63-bit, fits int64

# ---------------------------------------------------------------------------------------------------- bit packing
def pack_block(docs,tfs):
    d=np.diff(docs.astype(np.int64)) if len(docs)>1 else np.zeros(0,np.int64)
    w=int(d.max()).bit_length() if len(d) and d.max()>0 else 0
    hdr=struct.pack("<IBB",int(docs[0]),w,len(docs))
    if w and len(d):
        bits=((d[:,None]>>np.arange(w-1,-1,-1))&1).astype(np.uint8).ravel()
        body=np.packbits(bits).tobytes()
    else: body=b""
    t=np.minimum(tfs,15).astype(np.uint8)
    if len(t)%2: t=np.append(t,0)
    nib=(t[0::2]<<4|t[1::2]).astype(np.uint8).tobytes()
    return hdr+body+nib
def unpack_blocks(buf,off,nblocks):
    D=[];T=[]
    for _ in range(nblocks):
        first,w,n=struct.unpack_from("<IBB",buf,off); off+=6; m=n-1
        if w and m:
            nb=(m*w+7)//8; bits=np.unpackbits(np.frombuffer(buf,np.uint8,nb,off))[:m*w].reshape(m,w); off+=nb
            d=bits.astype(np.int64)@(1<<np.arange(w-1,-1,-1,dtype=np.int64))
            docs=np.concatenate(([first],first+np.cumsum(d)))
        else: docs=np.full(n,first,np.int64) if not m else np.concatenate(([first],np.full(m,first)))
        nn=(n+1)//2; nib=np.frombuffer(buf,np.uint8,nn,off); off+=nn
        tf=np.empty(nn*2,np.uint8); tf[0::2]=nib>>4; tf[1::2]=nib&15
        D.append(docs); T.append(tf[:n])
    return (np.concatenate(D).astype(np.uint32),np.concatenate(T)) if D else (np.zeros(0,np.uint32),np.zeros(0,np.uint8))

# ---------------------------------------------------------------------------------------------------- build
def _family(source): return source.split("/")[0] if source else "x"
def _tok_worker(args):
    lo,hi,dsn=args
    import psycopg2
    cx=psycopg2.connect(dsn); c=cx.cursor(name="w%d"%lo); c.itersize=2000
    c.execute("SELECT n,title,text FROM pack_order WHERE n>=%s AND n<%s ORDER BY n",(lo,hi))
    H=[];Dc=[];TF=[];L=[]
    for n,title,text in c:
        cnt={}
        for t in tokens(title or "",200):
            h=th(t); cnt[h]=cnt.get(h,0)+TITLEW
        tt=tokens(text or "")
        for t in tt:
            h=th(t); cnt[h]=cnt.get(h,0)+1
        L.append((n,min(65535,len(tt))))
        for h,v in cnt.items(): H.append(h); Dc.append(n); TF.append(min(v,255))
    cx.close()
    return np.array(H,np.int64),np.array(Dc,np.uint32),np.array(TF,np.uint8),np.array(L,np.int64).reshape(-1,2)
def _zst_worker(args):
    lo,hi,dsn,dicts=args
    import psycopg2
    cx=psycopg2.connect(dsn); c=cx.cursor(name="z%d"%lo); c.itersize=2000
    c.execute("SELECT n,source,text FROM pack_order WHERE n>=%s AND n<%s ORDER BY n",(lo,hi))
    C={f:zstd.ZstdCompressor(level=15,dict_data=zstd.ZstdCompressionDict(b)) for f,b in dicts.items()}; plain=zstd.ZstdCompressor(level=15)
    out=[]
    for n,source,text in c:
        f=_family(source); z=C.get(f,plain); out.append((n,f if f in C else "",z.compress((text or "").encode())))
    cx.close(); return out
def build(outdir,workers=16):
    import psycopg2,multiprocessing as mp
    t0=time.time(); os.makedirs(outdir,exist_ok=True); dsn="dbname=kb user=postgres host=/var/run/postgresql port=5433"
    cx=psycopg2.connect(dsn); cx.autocommit=True; c=cx.cursor()
    c.execute("DROP TABLE IF EXISTS pack_order; CREATE UNLOGGED TABLE pack_order AS SELECT (row_number() OVER (ORDER BY source,id))-1 AS n,id,source,title,url,text FROM docs; CREATE INDEX ON pack_order(n)")
    c.execute("SELECT count(*) FROM pack_order"); N=c.fetchone()[0]; print("documents",N,flush=True)
    c.execute("SELECT id,source,coalesce(title,''),coalesce(url,'') FROM pack_order ORDER BY n"); rows=c.fetchall()
    sources=sorted({r[1] for r in rows}); si={s:i for i,s in enumerate(sources)}
    with open(os.path.join(outdir,"ids.txt"),"w") as f:
        for r in rows: f.write(r[0].replace("\n"," ")+"\n")
    np.array([si[r[1]] for r in rows],np.uint16).tofile(os.path.join(outdir,"src.u16")); json.dump(sources,open(os.path.join(outdir,"sources.json"),"w"))
    open(os.path.join(outdir,"titles.zst"),"wb").write(zstd.ZstdCompressor(level=19).compress("\n".join(r[2].replace("\n"," ") for r in rows).encode()))
    open(os.path.join(outdir,"urls.zst"),"wb").write(zstd.ZstdCompressor(level=19).compress("\n".join(r[3].replace("\n"," ") for r in rows).encode()))
    idx={r[0]:i for i,r in enumerate(rows)}; del rows
    keys={}
    try:
        c.execute("SELECT k,doc_id,kind FROM keys")
        for k,d,kind in c.fetchall():
            if d in idx: keys.setdefault(k,[]).append([idx[d],kind])
    except Exception as e: print("no keys table:",e)
    open(os.path.join(outdir,"keys.json.zst"),"wb").write(zstd.ZstdCompressor(level=19).compress(json.dumps(keys).encode()))
    G={}
    for t,q in (("entities","SELECT id,name,entity_type,aliases::text,status FROM mem_entities"),("obs","SELECT entity_id,text,created_at FROM mem_obs"),("rel","SELECT from_name,relation_type,to_name FROM mem_rel")):
        try: c.execute(q); G[t]=c.fetchall()
        except Exception: G[t]=[]
    open(os.path.join(outdir,"graph.json.zst"),"wb").write(zstd.ZstdCompressor(level=19).compress(json.dumps(G).encode()))
    print("ids, titles, keys (%d), graph done %.0fs"%(len(keys),time.time()-t0),flush=True)
    c.execute("SELECT split_part(source,'/',1) f, count(*) FROM pack_order GROUP BY 1"); fams=[f for f,nf in c.fetchall() if nf>=2000]
    dicts={}
    for f in fams:
        c.execute("SELECT text FROM pack_order WHERE split_part(source,'/',1)=%s ORDER BY random() LIMIT 4000",(f,))
        samp=[(t or "").encode()[:20000] for (t,) in c.fetchall()]
        try: dicts[f]=zstd.train_dictionary(112640,samp).as_bytes()
        except Exception as e: print("no dictionary for",f,e)
    for f,b in dicts.items(): open(os.path.join(outdir,"dict_%s.zd"%f),"wb").write(b)
    json.dump(sorted(dicts),open(os.path.join(outdir,"dicts.json"),"w")); fi={f:i+1 for i,f in enumerate(sorted(dicts))}
    print("dictionaries",len(dicts),"%.0fs"%(time.time()-t0),flush=True)
    step=(N+workers*8-1)//(workers*8); ranges=[(lo,min(N,lo+step)) for lo in range(0,N,step)]
    off=np.zeros(N+1,np.uint64); dic=np.zeros(N,np.uint8); pos=0; zin={}
    with open(os.path.join(outdir,"docs.zst"),"wb") as f, mp.Pool(workers) as pool:
        for part in pool.imap(_zst_worker,[(lo,hi,dsn,dicts) for lo,hi in ranges]):
            for n,fam,z in part: off[n]=pos; dic[n]=fi.get(fam,0); f.write(z); pos+=len(z)
    off[N]=pos; off.tofile(os.path.join(outdir,"doc_off.u64")); dic.tofile(os.path.join(outdir,"doc_dict.u8"))
    print("documents compressed: %.2f GB  %.0fs"%(pos/1e9,time.time()-t0),flush=True)
    Hs=[];Ds=[];Ts=[]; dlen=np.zeros(N,np.uint16)
    with mp.Pool(workers) as pool:
        for H,Dc,TF,L in pool.imap(_tok_worker,[(lo,hi,dsn) for lo,hi in ranges]):
            Hs.append(H);Ds.append(Dc);Ts.append(TF)
            if len(L): dlen[L[:,0]]=L[:,1]
    H=np.concatenate(Hs); Dc=np.concatenate(Ds); TF=np.concatenate(Ts); del Hs,Ds,Ts
    print("postings",len(H),"%.0fs"%(time.time()-t0),flush=True)
    o=np.lexsort((Dc,H)); H=H[o]; Dc=Dc[o]; TF=TF[o]; del o
    starts=np.flatnonzero(np.r_[True,H[1:]!=H[:-1]]); ends=np.r_[starts[1:],len(H)]
    th_=H[starts]; df=(ends-starts).astype(np.uint32); boff=np.zeros(len(starts),np.uint64); nblk=np.zeros(len(starts),np.uint32)
    with open(os.path.join(outdir,"post.bin"),"wb") as f:
        p=0
        for i,(a,b) in enumerate(zip(starts,ends)):
            boff[i]=p; nb=0
            for s in range(a,b,BLOCK):
                e=min(b,s+BLOCK); blob=pack_block(Dc[s:e],TF[s:e]); f.write(blob); p+=len(blob); nb+=1
            nblk[i]=nb
            if i%1000000==0: print("  packed terms",i,"of",len(starts),"%.0fs"%(time.time()-t0),flush=True)
    th_.astype(np.int64).tofile(os.path.join(outdir,"term_h.i64")); boff.tofile(os.path.join(outdir,"term_off.u64")); nblk.tofile(os.path.join(outdir,"term_nblk.u32")); df.tofile(os.path.join(outdir,"term_df.u32"))
    dlen.tofile(os.path.join(outdir,"dlen.u16"))
    json.dump(dict(N=N,terms=len(starts),postings=int(len(H)),avgdl=float(dlen.mean()),built=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())),open(os.path.join(outdir,"meta.json"),"w"))
    c.execute("DROP TABLE pack_order")
    tot=sum(os.path.getsize(os.path.join(outdir,x)) for x in os.listdir(outdir))
    print("pack done: %d docs, %d terms, %d postings, %.2f GB on disk, %.0fs"%(N,len(starts),len(H),tot/1e9,time.time()-t0),flush=True)

# ---------------------------------------------------------------------------------------------------- query
def _kern():
    """the AVX-512 search kernels (kernels/kbkern.asm -> build/libkbkern.so); None = use the numpy path (LLMASM_KBKERN=0 forces that)"""
    e=os.environ.get("LLMASM_KBKERN","")
    if e=="0": return None
    for p in (e,os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","build","libkbkern.so")):
        if p and os.path.exists(p):
            try:
                L=ctypes.CDLL(p); V=ctypes.c_void_p
                L.kb_term.argtypes=[V,ctypes.c_uint64,ctypes.c_uint32,ctypes.c_uint64,V,ctypes.c_float,V]; L.kb_term.restype=None
                L.kb_topk.argtypes=[V,ctypes.c_uint32,V,ctypes.c_int,V,V]; L.kb_topk.restype=ctypes.c_int; return L
            except OSError: pass
    return None
class Pack:
    def __init__(s,d):
        s.d=d; s.meta=json.load(open(os.path.join(d,"meta.json"))); s.N=s.meta["N"]
        mm=lambda n,t: np.memmap(os.path.join(d,n),t,"r")
        s.off=mm("doc_off.u64",np.uint64); s.dic=mm("doc_dict.u8",np.uint8); s.src=mm("src.u16",np.uint16); s.dlen=np.array(mm("dlen.u16",np.uint16),np.float32)
        s.th=mm("term_h.i64",np.int64); s.toff=mm("term_off.u64",np.uint64); s.tnb=mm("term_nblk.u32",np.uint32); s.tdf=mm("term_df.u32",np.uint32)
        f=open(os.path.join(d,"post.bin"),"rb"); s.post=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        f=open(os.path.join(d,"docs.zst"),"rb"); s.docs=mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ)
        s.sources=json.load(open(os.path.join(d,"sources.json")))
        s.ids=open(os.path.join(d,"ids.txt")).read().split("\n")[:s.N]; s.idn={x:i for i,x in enumerate(s.ids)}
        Z=zstd.ZstdDecompressor()
        s.titles=Z.decompress(open(os.path.join(d,"titles.zst"),"rb").read(),max_output_size=1<<31).decode().split("\n")
        s.urls=Z.decompress(open(os.path.join(d,"urls.zst"),"rb").read(),max_output_size=1<<31).decode().split("\n")
        s.keys=json.loads(Z.decompress(open(os.path.join(d,"keys.json.zst"),"rb").read(),max_output_size=1<<31))
        s.keylist=sorted(s.keys)
        s.graph=json.loads(Z.decompress(open(os.path.join(d,"graph.json.zst"),"rb").read(),max_output_size=1<<31))
        fams=json.load(open(os.path.join(d,"dicts.json")))
        s.dicts=[None]+[zstd.ZstdCompressionDict(open(os.path.join(d,"dict_%s.zd"%f),"rb").read()) for f in fams]
        s.avgdl=s.meta["avgdl"] or 1.0
        s.K=_kern() if "avx512bw" in open("/proc/cpuinfo").read() else None; s.klock=threading.Lock(); s.masks={}
        if s.K is not None:
            s.norm=np.ascontiguousarray(1.2*(1-0.75+0.75*s.dlen/s.avgdl),np.float32); s.acc=np.zeros(2*s.N+32,np.float32)   # per document: score, words hit
            s.postnp=np.frombuffer(s.post,np.uint8); s.od=np.zeros(256,np.uint32); s.os=np.zeros(256,np.float32)
    def text(s,n):
        a,b=int(s.off[n]),int(s.off[n+1]); dd=s.dicts[int(s.dic[n])]
        z=zstd.ZstdDecompressor(dict_data=dd) if dd is not None else zstd.ZstdDecompressor()   # a decompressor per call: safe across server threads
        return z.decompress(s.docs[a:b],max_output_size=1<<28).decode("utf-8","replace")
    def postings(s,t):
        h=th(t); i=int(np.searchsorted(s.th,h))
        if i>=len(s.th) or s.th[i]!=h: return None,None,0
        D,T=unpack_blocks(s.post,int(s.toff[i]),int(s.tnb[i])); return D,T,int(s.tdf[i])
    def source_mask(s,like):
        """like: a SQL LIKE pattern as kb_server uses ('gcp/api%') or a plain prefix"""
        pre=like.rstrip("%"); ok=np.array([x.startswith(pre) for x in s.sources]); return ok[s.src]
    def search(s,q,prefix="",k=8):
        terms=list(dict.fromkeys(tokens(q,40)))[:16]
        if not terms: return []
        if s.K is not None: return s._search_kern(terms,prefix,min(k,256))
        sc=np.zeros(s.N,np.float32); hits=np.zeros(s.N,np.uint8); k1,b=1.2,0.75
        for t in terms:
            D,T,df=s.postings(t)
            if D is None: continue
            idf=math.log(1+(s.N-df+0.5)/(df+0.5))
            if df>s.N*0.3: idf*=0.2
            tf=T.astype(np.float32); dl=s.dlen[D]
            sc[D]+=idf*tf*(k1+1)/(tf+k1*(1-b+b*dl/s.avgdl)); hits[D]+=1
        sc*=1+0.25*hits
        if prefix and prefix!="%": sc[~s.source_mask(prefix)]=0
        cand=np.flatnonzero(sc>0)
        if not len(cand): return []
        top=cand[np.argsort(-sc[cand])[:k]]
        return [(int(n),float(sc[n])) for n in top]
    def _search_kern(s,terms,prefix,k):
        with s.klock:
            n=0
            for t in terms:
                h=th(t); i=int(np.searchsorted(s.th,h))
                if i>=len(s.th) or s.th[i]!=h: continue
                df=int(s.tdf[i]); idf=math.log(1+(s.N-df+0.5)/(df+0.5))
                if df>s.N*0.3: idf*=0.2
                s.K.kb_term(s.postnp.ctypes.data,int(s.toff[i]),int(s.tnb[i]),len(s.postnp),s.norm.ctypes.data,idf*2.2,s.acc.ctypes.data); n+=1
            if not n: return []
            m=None
            if prefix and prefix!="%":
                m=s.masks.get(prefix)
                if m is None:
                    if len(s.masks)>64: s.masks.clear()
                    m=s.masks[prefix]=np.ascontiguousarray(np.append(s.source_mask(prefix),np.zeros(16,bool)),np.uint8)
            c=s.K.kb_topk(s.acc.ctypes.data,s.N,m.ctypes.data if m is not None else None,k,s.od.ctypes.data,s.os.ctypes.data)
            return [(int(s.od[i]),float(s.os[i])) for i in range(c)]
    def snippet(s,n,q,width=320):
        tx=s.text(n); words=[w for w in set(tokens(q,40)) if len(w)>2]
        if not words: return tx[:width]
        low=tx.lower(); best=0; bpos=0
        for m in re.finditer("|".join(re.escape(w) for w in words[:12]),low):
            st=max(0,m.start()-width//3); win=low[st:st+width]; c=sum(1 for w in words if w in win)
            if c>best: best,bpos=c,st
            if best==len(words): break
        snip=tx[bpos:bpos+width]
        for w in sorted(words,key=len,reverse=True)[:8]: snip=re.sub("(?i)(%s)"%re.escape(w),r"<b>\1</b>",snip)
        return snip.replace("\n"," ")

if __name__=="__main__":
    if sys.argv[1]=="build": build(sys.argv[2],int(sys.argv[3]) if len(sys.argv)>3 else 16)
    elif sys.argv[1]=="check":      # kernels against the numpy path: python3 kbpack.py check PACKDIR [queries]
        import random
        P=Pack(sys.argv[2]); assert P.K is not None,"no kernels (build/libkbkern.so missing or no AVX-512)"; random.seed(7); nq=int(sys.argv[3]) if len(sys.argv)>3 else 300
        Q=[P.titles[random.randrange(P.N)] for _ in range(nq)]+["how do I create a service account key","list instances compute engine zone","error permission denied bucket","python asyncio timeout","the of and to"]
        pre=["","gcp/api%","gcp/","man/"]; bad=0; tk=tn=0; kern=P.K
        for j,q in enumerate(Q):
            px=pre[j%len(pre)]; t=time.time(); a=P.search(q,px,10); tk+=time.time()-t
            P.K=None; t=time.time(); b=P.search(q,px,10); tn+=time.time()-t; P.K=kern
            same=len(a)==len(b) and all(abs(x[1]-y[1])<=1e-3*max(1,abs(y[1])) for x,y in zip(a,b)) and all(x[0]==y[0] or abs(x[1]-y[1])<1e-4*max(1,abs(y[1])) for x,y in zip(a,b))
            if not same:
                bad+=1
                if bad<=5: print("DIFF",repr(q[:60]),px,a[:3],b[:3])
        print("%d queries: %d differ | kernels %.2f ms/query, numpy %.2f ms/query (%.0fx)"%(len(Q),bad,1000*tk/len(Q),1000*tn/len(Q),tn/max(tk,1e-9)))
    elif sys.argv[1]=="search":
        P=Pack(sys.argv[2]); t=time.time(); r=P.search(sys.argv[3],sys.argv[4] if len(sys.argv)>4 else ""); dt=time.time()-t
        for n,v in r: print("%.2f %s | %s | %s"%(v,P.ids[n],P.titles[n][:60],P.snippet(n,sys.argv[3])[:160]))
        print("%.3fs"%dt)
