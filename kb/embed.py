# Meaning-based retrieval for the problem racks: sentence embeddings (all-MiniLM-L6-v2, ONNX, CPU) held in RAM as int8.
#   embed.py build SRC_DIR OUT_DIR     embed every doc of the problem-like racks found under SRC_DIR (the synced bucket)
#   import embed; embed.Index(dir).search(text,k,hide)     used by kb_server (/similar)
import os,sys,json,gzip,glob,time
import numpy as np
MODEL_DIR=os.environ.get("LLMASM_EMBED_MODEL","/var/lib/llmasm/embed-model"); RACKS=("solved/","bench/","reason/","se/","fixes/","methods/","books/","asm/llmasm")
class Encoder:
    def __init__(s,threads=0):
        import onnxruntime as ort; from tokenizers import Tokenizer
        so=ort.SessionOptions(); so.intra_op_num_threads=threads or (os.cpu_count() or 4)
        s.sess=ort.InferenceSession(os.path.join(MODEL_DIR,"model.onnx"),so,providers=["CPUExecutionProvider"]); s.tok=Tokenizer.from_file(os.path.join(MODEL_DIR,"tokenizer.json"))
        s.tok.enable_truncation(128); s.tok.enable_padding(); s.names={i.name for i in s.sess.get_inputs()}
    def encode(s,texts):
        e=s.tok.encode_batch(texts); ids=np.array([x.ids for x in e],dtype=np.int64); m=np.array([x.attention_mask for x in e],dtype=np.int64)
        f={"input_ids":ids,"attention_mask":m}
        if "token_type_ids" in s.names: f["token_type_ids"]=np.zeros_like(ids)
        h=s.sess.run(None,f)[0]; v=(h*m[:,:,None]).sum(1)/np.maximum(m.sum(1,keepdims=True),1); return v/np.maximum(np.linalg.norm(v,axis=1,keepdims=True),1e-9)
def doc_text(x): return ((x.get("title") or "")+"\n"+(x.get("text") or "")[:700]).strip()
def build(src,out):
    os.makedirs(out,exist_ok=True); enc=Encoder(); meta=open(os.path.join(out,"meta.jsonl"),"w"); vecs=[]; n=0; t0=time.time(); buf=[]; rows=[]
    def flush():
        nonlocal buf,rows
        if not buf: return
        vecs.append(np.clip(np.round(enc.encode(buf)*127),-127,127).astype(np.int8))
        for r in rows: meta.write(json.dumps(r)+"\n")
        buf=[]; rows=[]
    for fn in sorted(glob.glob(os.path.join(src,"**","*.jsonl.gz"),recursive=True)):
        try:
            for line in gzip.open(fn,"rt",errors="replace"):
                try: x=json.loads(line)
                except Exception: continue
                if not str(x.get("source","")).startswith(RACKS): break      # a file holds one source
                buf.append(doc_text(x)); rows.append(dict(id=x["id"],source=x["source"],title=(x.get("title") or "")[:200],url=x.get("url") or "",snippet=(x.get("text") or "")[:1800])); n+=1
                if len(buf)>=128: flush()
                if n%20000==0: print(n,"docs %.0f/s"%(n/(time.time()-t0)),fn,flush=True)
        except Exception as e: print("skipped rest of",fn,repr(e)[:80],flush=True)
    flush(); meta.close(); np.save(os.path.join(out,"emb.npy"),np.concatenate(vecs) if vecs else np.zeros((0,384),np.int8)); print("EMBED-DONE",n,"docs in %.0fs"%(time.time()-t0))
class Index:
    def __init__(s,d):
        s.emb=np.load(os.path.join(d,"emb.npy"),mmap_mode="r"); s.meta=[json.loads(l) for l in open(os.path.join(d,"meta.jsonl"))]; s.enc=Encoder(8); s.src=np.array([m["source"] for m in s.meta])
        s.dot=None
        try:   # [I8DOT-V1] AVX-512 VNNI scoring (kernels/kbkern.asm kb_i8dot); the numpy path below stays as the fallback
            import ctypes
            if s.emb.ndim==2 and s.emb.shape[1]==384 and os.environ.get("LLMASM_I8DOT","1")=="1":
                L=ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),"..","build","libkbkern.so")); f=L.kb_i8dot; f.restype=None
                s.rs=np.empty(len(s.emb),np.int32)
                for i in range(0,len(s.emb),131072): s.rs[i:i+131072]=s.emb[i:i+131072].sum(axis=1,dtype=np.int32)
                s.dot=f
        except Exception as e: print("i8dot not available:",repr(e)[:160],flush=True)
    def search(s,text,k=3,hide=(),source=""):
        q=s.enc.encode([text[:2000]])[0].astype(np.float32)/127.0; sc=np.empty(len(s.emb),np.float32)
        if s.dot is not None:
            import ctypes
            qu=(np.clip(np.rint(q*127.0*127.0),-127,127).astype(np.int16)+128).astype(np.uint8); out=np.empty(len(s.emb),np.int32)
            s.dot(ctypes.c_void_p(s.emb.ctypes.data),ctypes.c_long(len(s.emb)),ctypes.c_void_p(qu.ctypes.data),ctypes.c_void_p(s.rs.ctypes.data),ctypes.c_void_p(out.ctypes.data))
            sc[:]=out*(1.0/(127.0*127.0))
            cand=np.argpartition(-sc,min(k*64,len(sc)-1))[:k*64]; sc[cand]=s.emb[np.sort(cand)].astype(np.float32)@q if False else np.asarray(s.emb[cand],dtype=np.float32)@q   # exact float scores for the candidates
        else:
            for i in range(0,len(s.emb),131072): sc[i:i+131072]=s.emb[i:i+131072].astype(np.float32)@q
        if hide or source:
            ok=np.ones(len(sc),bool)
            for h in hide: ok&=~np.char.startswith(s.src,h)
            if source: ok&=np.char.startswith(s.src,source)
            sc=np.where(ok,sc,-1)
        top=np.argpartition(-sc,min(k*4,len(sc)-1))[:k*4]; top=top[np.argsort(-sc[top])]; out=[]; seen=set()
        for i in top:
            m=s.meta[i]
            if m["title"] in seen: continue
            seen.add(m["title"]); out.append(dict(m,score=round(float(sc[i]),3)))
            if len(out)>=k: break
        return out
if __name__=="__main__" and len(sys.argv)>3 and sys.argv[1]=="build": build(sys.argv[2],sys.argv[3])
