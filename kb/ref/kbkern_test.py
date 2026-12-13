# Compare the assembly knowledge-base kernels (kernels/kbkern.asm) with the C reference (kb/ref/kbkern_ref.c), bit for bit.
#   python3 kb/ref/kbkern_test.py REF.so ASM.so [PACKDIR]
# Random posting streams built with kbpack.pack_block (all bit widths, incl. the >25-bit and end-of-file slow paths), random
# accumulators for top-k (ties, allow lists, every tail length), random embeddings for the dot product; then timings.
import ctypes,os,sys,time,random
import numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),".."))
import kbpack
V=ctypes.c_void_p
def load(p):
    L=ctypes.CDLL(p)
    L.kb_term.argtypes=[V,ctypes.c_uint64,ctypes.c_uint32,ctypes.c_uint64,V,ctypes.c_float,V]; L.kb_term.restype=None
    L.kb_topk.argtypes=[V,ctypes.c_uint32,V,ctypes.c_int,V,V]; L.kb_topk.restype=ctypes.c_int
    L.kb_i8dot.argtypes=[V,ctypes.c_long,V,V,V]; L.kb_i8dot.restype=None
    return L
R,A=load(sys.argv[1]),load(sys.argv[2]); rng=np.random.default_rng(7); random.seed(7)
def ptr(a): return a.ctypes.data
def stream(N,nblocks,maxgap,maxn):
    out=bytearray(); d=0
    for _ in range(nblocks):
        n=random.randint(1,maxn); gaps=[random.randint(1,maxgap) for _ in range(n)]
        if random.random()<0.05: gaps=[gaps[0]]+[0]*(n-1)          # width 0: repeated document
        docs=[];
        for g in gaps: d+=g; docs.append(d)
        if docs[-1]>=N: break
        tfs=[random.randint(1,15) for _ in range(n)]
        out+=kbpack.pack_block(np.array(docs),np.array(tfs))
    return bytes(out)
def term(L,post,nb,norm,N,pad):
    buf=np.frombuffer(post+b"\0"*pad,dtype=np.uint8).copy(); acc=np.zeros(2*N,np.uint32)
    L.kb_term(ptr(buf),0,nb,len(post)+pad,ptr(norm),ctypes.c_float(1.7),ptr(acc)); return acc
def count_blocks(post):
    i=0; k=0
    while i<len(post):
        w=post[i+4]; n=post[i+5]; i+=6+(((n-1)*w+7)>>3 if (w and n>1) else 0)+((n+1)>>1); k+=1
    assert i==len(post); return k
cases=0
for N,maxgap,maxn in ((5000,3,128),(200000,400,128),(3000000,40000,128),(2**31-2,2**27,128),(2**31-2,2**29,60),(100000,1,128),(100000,70,1),(100000,70,17)):
    Ne=min(N,4000000); norm=(rng.random(Ne,dtype=np.float32)+0.2)
    for rep in range(40):
        post=stream(Ne,random.randint(1,30),min(maxgap,max(1,Ne//4000)) if N>Ne else maxgap,maxn)
        if not post: continue
        nb=count_blocks(post)
        for pad in (0,1,3,4,11,64):            # pad 0..11 forces the end-of-file paths
            a=term(R,post,nb,norm,Ne,pad); b=term(A,post,nb,norm,Ne,pad)
            assert np.array_equal(a,b),("kb_term differs",N,maxgap,maxn,pad); cases+=1
print("kb_term: %d streams identical"%cases)
# wide deltas (>25 bits) need a big document space: use a sparse accumulator of 2^31 entries? no - craft blocks by hand
def raw_block(first,w,deltas,tfs):
    bits="".join(format(x,"0%db"%w) for x in deltas); bits+="0"*((-len(bits))%8)
    nib="".join(format(t,"04b") for t in tfs); nib+="0"*((-len(nib))%8)
    return first.to_bytes(4,"little")+bytes([w,len(tfs)])+int(bits,2).to_bytes(len(bits)//8,"big")+int(nib,2).to_bytes(len(nib)//8,"big") if deltas else first.to_bytes(4,"little")+bytes([w,len(tfs)])+int(nib,2).to_bytes(len(nib)//8,"big")
wide=0
for w in (26,27,29,31,32):
    for rep in range(30):
        n=random.randint(2,40); deltas=[0]*(n-1)        # value fits the width but is zero except a few small ones: stays in range
        for _ in range(3): deltas[random.randrange(n-1)]=random.randint(0,3)
        post=raw_block(random.randint(0,1000),w,deltas,[random.randint(1,15) for _ in range(n)]); norm=(rng.random(5000,dtype=np.float32)+0.2)
        for pad in (0,2,16):
            assert np.array_equal(term(R,post,1,norm,5000,pad),term(A,post,1,norm,5000,pad)),("wide",w,pad); wide+=1
print("kb_term wide/slow path: %d blocks identical"%wide)
tk=0
for N in (0,1,5,15,16,17,31,32,33,100,1000,4099,65536,200003):
    for rep in range(12):
        acc=np.zeros(2*N,np.uint32); f=acc.view(np.float32)
        if N:
            hit=rng.random(N)<random.choice((0.01,0.2,0.9)); f[0::2]=np.where(hit,np.round(rng.random(N)*random.choice((3,50)),random.choice((0,1,3))),0).astype(np.float32)
            acc[1::2]=np.where(hit,rng.integers(1,6,N),0)
        allow=None if rep%3==0 else (rng.random(max(N,1)+16)<0.6).astype(np.uint8)
        for K in (1,2,5,20):
            res=[]
            for L in (R,A):
                a=acc.copy(); od=np.zeros(K,np.uint32); os_=np.zeros(K,np.float32)
                c=L.kb_topk(ptr(a),N,ptr(allow) if allow is not None else None,K,ptr(od),ptr(os_)); assert not a.any()
                res.append((c,od[:c].tobytes(),os_[:c].tobytes()))
            assert res[0]==res[1],("kb_topk differs",N,K,rep); tk+=1
print("kb_topk: %d cases identical"%tk)
dt=0
for n in (0,1,2,3,4,5,7,8,9,63,1000,4097):
    E=rng.integers(-127,128,(n,384),dtype=np.int8); rs=E.sum(axis=1,dtype=np.int32) if n else np.zeros(0,np.int32)
    q=rng.integers(-127,128,384); qu=(q+128).astype(np.uint8); exp=(E.astype(np.int32)@q.astype(np.int32)).astype(np.int32) if n else np.zeros(0,np.int32)
    for L in (R,A):
        out=np.full(n+2,-7,np.int32); L.kb_i8dot(ptr(E) if n else None,n,ptr(qu),ptr(rs) if n else None,ptr(out))
        assert np.array_equal(out[:n],exp) and out[n]==-7,("kb_i8dot",n)
    dt+=1
print("kb_i8dot: %d sizes exact"%dt)
# ---- timings (best of 5)
def best(fn,r=5):
    b=1e9
    for _ in range(r): t=time.perf_counter(); fn(); b=min(b,time.perf_counter()-t)
    return b
n=809245; E=rng.integers(-127,128,(n,384),dtype=np.int8); rs=E.sum(axis=1,dtype=np.int32); qu=rng.integers(1,255,384).astype(np.uint8); out=np.zeros(n,np.int32)
for nm,L in (("C",R),("asm",A)): print("  kb_i8dot %-3s %d rows: %.1f ms"%(nm,n,1e3*best(lambda:L.kb_i8dot(ptr(E),n,ptr(qu),ptr(rs),ptr(out)))))
N=1540182; acc0=np.zeros(2*N,np.uint32); f=acc0.view(np.float32); hit=rng.random(N)<0.15; f[0::2]=np.where(hit,rng.random(N)*20,0).astype(np.float32); acc0[1::2]=np.where(hit,rng.integers(1,5,N),0)
od=np.zeros(60,np.uint32); os_=np.zeros(60,np.float32)
for nm,L in (("C",R),("asm",A)):
    def run():
        a=acc0.copy(); t=time.perf_counter(); L.kb_topk(ptr(a),N,None,60,ptr(od),ptr(os_)); return time.perf_counter()-t
    print("  kb_topk  %-3s %d docs: %.2f ms"%(nm,N,1e3*min(run() for _ in range(7))))
post=stream(N,60000,12,128) ; nb=count_blocks(post); buf=np.frombuffer(post+b"\0"*64,dtype=np.uint8).copy(); norm=(rng.random(N,dtype=np.float32)+0.2); acc=np.zeros(2*N,np.uint32)
for nm,L in (("C",R),("asm",A)): print("  kb_term  %-3s %d blocks (%.1f MB): %.2f ms"%(nm,nb,len(post)/1e6,1e3*best(lambda:L.kb_term(ptr(buf),0,nb,len(post)+64,ptr(norm),ctypes.c_float(1.7),ptr(acc)))))
if len(sys.argv)>3:   # real pack, real queries, whole search path
    outs=[]
    for so in sys.argv[1:3]:
        os.environ["LLMASM_KBKERN"]=so; import importlib; importlib.reload(kbpack); P=kbpack.Pack(sys.argv[3]); r=[]; t=time.perf_counter()
        for q in ("cloud run deploy permission denied service account","pubsub topic create","gitlab runner systemd restart","terraform google_compute_instance","python asyncio timeout","error","the of and to in","gcloud compute ssh tunnel through iap"):
            r.append([(int(n),round(float(s),5)) for n,s in P.search(q,"",20)])
        outs.append(r); print("  real pack via %s: 8 queries %.1f ms"%(os.path.basename(so),1e3*(time.perf_counter()-t)))
    assert outs[0]==outs[1],"real-pack results differ"; print("real pack: 8 queries identical top-20")
print("ALL KB KERNEL TESTS PASS")
