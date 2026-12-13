# Independent float64 reference forward pass for gpt-oss (no activation quantisation), used to certify engine_oss.
#   ref.py MODEL.gguf ORACLE.json PROMPT_INDEX OUT.json     -> log-probabilities of the next token after the prompt
import sys,json,math,numpy as np
sys.path.insert(0,"/opt/llmasm/llama.cpp/gguf-py"); import gguf
r=gguf.GGUFReader(sys.argv[1]); T={t.name:t for t in r.tensors}
D,NB,NH,NKV,HD=2880,90,64,8,64
NL=sum(1 for n in T if n.endswith(".attn_norm.weight")); NE=int(np.asarray(T["blk.0.ffn_gate_inp.bias"].data).size)   # 120b: 36 layers, 128 experts; 20b: 24, 32
print("model: %d layers, %d experts"%(NL,NE),flush=True)
KV=np.array([0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12],dtype=np.float32)
def raw(n): return np.asarray(T[n].data).reshape(-1).view(np.uint8)
def f32(n): return np.asarray(T[n].data).reshape(-1).view(np.float32).astype(np.float64)
def q8(n,rows,K,r0=0,nr=None):
    nr=rows if nr is None else nr; b=raw(n)[r0*(K//32)*34:(r0+nr)*(K//32)*34].reshape(-1,34)
    d=b[:,:2].copy().view(np.float16).astype(np.float32); return (b[:,2:].view(np.int8).astype(np.float32)*d).reshape(nr,K)
def mx(n,e):
    b=raw(n)[e*D*NB*17:(e+1)*D*NB*17].reshape(-1,17); sc=np.ldexp(np.float32(1),b[:,0].astype(np.int32)-128)[:,None]
    return (np.concatenate([KV[b[:,1:]&15],KV[b[:,1:]>>4]],axis=1)*sc).reshape(D,D)
def rms(x,w): return x/np.sqrt(np.mean(x*x)+1e-5)*w
base=150000.0; lo=max(0,math.floor(64*math.log(4096/(32*2*math.pi))/(2*math.log(base)))); hi=min(63,math.ceil(64*math.log(4096/(1*2*math.pi))/(2*math.log(base))))
i=np.arange(32); ramp=1-np.clip((i-lo)/max(0.001,hi-lo),0,1); FREQ=base**(-2.0*i/64)*((1/32)*(1-ramp)+ramp); MS=1+0.1*math.log(32)
def rope(x,pos):
    x=x.reshape(-1,64).copy(); c=np.cos(pos*FREQ)*MS; s=np.sin(pos*FREQ)*MS; a=x[:,:32].copy(); b=x[:,32:].copy(); x[:,:32]=a*c-b*s; x[:,32:]=a*s+b*c; return x
o=json.load(open(sys.argv[2]))[int(sys.argv[3])]; toks=o["tokens"]; n=len(toks)
X=[q8("token_embd.weight",201088,D,t,1)[0].astype(np.float64) for t in toks]
for l in range(NL):
    p="blk.%d."%l; Wq=q8(p+"attn_q.weight",4096,D); Wk=q8(p+"attn_k.weight",512,D); Wv=q8(p+"attn_v.weight",512,D); Wo=q8(p+"attn_output.weight",D,4096)
    an=f32(p+"attn_norm.weight"); pn=f32(p+"post_attention_norm.weight"); sinks=f32(p+"attn_sinks.weight"); gw=f32(p+"ffn_gate_inp.weight").reshape(NE,D); gb=f32(p+"ffn_gate_inp.bias")
    B=[f32(p+"ffn_%s_exps.bias"%m).reshape(NE,D) for m in ("gate","up","down")]; Ks=[]; Vs=[]; cache={}
    for t in range(n):
        xn=rms(X[t],an); q=rope(Wq@xn+f32(p+"attn_q.bias"),t); Ks.append(rope(Wk@xn+f32(p+"attn_k.bias"),t)); Vs.append((Wv@xn+f32(p+"attn_v.bias")).reshape(8,64))
        j0=max(0,t-127) if l%2==0 else 0; ao=np.zeros((64,64))
        for h in range(64):
            g=h//8; s=np.array([q[h]@Ks[j][g] for j in range(j0,t+1)])*0.125; M=max(s.max(),sinks[h]); e=np.exp(s-M); ao[h]=sum(e[k]*Vs[j0+k][g] for k in range(len(e)))/(e.sum()+math.exp(sinks[h]-M))
        fi=X[t]+Wo@ao.reshape(-1)+f32(p+"attn_output.bias"); xn=rms(fi,pn); lg=gw@xn+gb; sel=np.argsort(-lg)[:4]; w=np.exp(lg[sel]-lg[sel].max()); w/=w.sum(); acc=np.zeros(D)
        for k,e in enumerate(sel):
            e=int(e)
            if e not in cache: cache[e]=[mx(p+"ffn_%s_exps.weight"%m,e) for m in ("gate","up","down")]
            G,U,Dn=cache[e]; x=np.minimum(G@xn+B[0][e],7.0); y=np.clip(U@xn+B[1][e],-7.0,7.0); acc+=w[k]*(Dn@(x/(1+np.exp(-1.702*x))*(y+1))+B[2][e])
        X[t]=fi+acc
    print("layer",l,"done",flush=True)
lg=np.zeros(201088); xn=rms(X[-1],f32("output_norm.weight"))
for r0 in range(0,201088,8192): lg[r0:r0+8192]=q8("output.weight",201088,D,r0,min(8192,201088-r0))@xn
lp=lg-(np.log(np.sum(np.exp(lg-lg.max())))+lg.max()); top=np.argsort(-lp)[:20]
json.dump(dict(prompt=int(sys.argv[3]),top=[(int(t),float(lp[t])) for t in top]),open(sys.argv[4],"w"))
print("reference top-5:",[(int(t),round(float(lp[t]),4)) for t in top[:5]]); print("llama.cpp top-5:",[(a,round(b,4)) for a,b in o["steps"][0]["top"]])
print("llama.cpp vs reference: mean abs logprob error %.4f"%np.mean([abs(lp[a]-b) for a,b in o["steps"][0]["top"]]))
