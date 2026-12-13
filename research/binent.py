# (1) Q4_K codes as BINARY: per-bit-plane entropy, joint entropy, and context from the row above (same column).
# (2) the published BF16 open weights: entropy of sign / exponent / mantissa fields (byte ranges fetched from HF).
import sys, json, struct, urllib.request, numpy as np
sys.path.insert(0,'/root/llama.cpp/gguf-py')
from gguf import GGUFReader, GGMLQuantizationType as T
def H(c): c=c[c>0]; p=c/c.sum(); return float(-(p*np.log2(p)).sum())
r=GGUFReader('/root/models/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf')
print("== (1) Q4_K codes as bits")
for name in ('blk.15.ffn_up.weight','blk.15.attn_q.weight'):
    t=[t for t in r.tensors if t.name==name][0]; rows,cols=int(t.shape[1]),int(t.shape[0])
    b=np.frombuffer(t.data.tobytes(),np.uint8).reshape(rows,cols//256,144)[:,:,16:]
    codes=np.concatenate([np.stack([b[:,:,32*c:32*c+32]&15, b[:,:,32*c:32*c+32]>>4],axis=2).reshape(rows,cols//256,64) for c in range(4)],axis=2).reshape(rows,cols)
    planes=[H(np.bincount(((codes>>k)&1).ravel(),minlength=2).astype(float)) for k in range(4)]
    joint=H(np.bincount(codes.ravel(),minlength=16).astype(float))
    above=H(np.bincount((codes[1:]*16+codes[:-1]).ravel(),minlength=256).astype(float))-H(np.bincount(codes[:-1].ravel(),minlength=16).astype(float))
    left=H(np.bincount((codes[:,1:]*16+codes[:,:-1]).ravel(),minlength=256).astype(float))-H(np.bincount(codes[:,:-1].ravel(),minlength=16).astype(float))
    print(f"{name:24s} bit-planes (LSB..MSB) {' '.join(f'{p:.4f}' for p in planes)} sum={sum(planes):.3f} | joint 4-bit H={joint:.3f} | H(code|left)={left:.3f} | H(code|row above)={above:.3f}  bits/weight", flush=True)
print("== (2) published BF16 weights (deepseek-ai/DeepSeek-R1-Distill-Llama-8B), fields")
base="https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Llama-8B/resolve/main/"
idx=json.load(urllib.request.urlopen(base+"model.safetensors.index.json"))["weight_map"]
def fetch(url,a,b):
    req=urllib.request.Request(url,headers={"Range":f"bytes={a}-{b}"}); return urllib.request.urlopen(req).read()
for tn in ("model.layers.15.mlp.up_proj.weight","model.layers.15.self_attn.q_proj.weight"):
    url=base+idx[tn]; n=struct.unpack('<Q',fetch(url,0,7))[0]; hdr=json.loads(fetch(url,8,8+n-1)); m=hdr[tn]; s,e=m["data_offsets"]
    raw=np.frombuffer(fetch(url,8+n+s,8+n+e-1),np.uint16); sign=raw>>15; ex=(raw>>7)&255; man=raw&127
    hs,he,hm=H(np.bincount(sign,minlength=2).astype(float)),H(np.bincount(ex,minlength=256).astype(float)),H(np.bincount(man,minlength=128).astype(float))
    hj=H(np.bincount(raw,minlength=65536).astype(float))
    print(f"{tn:42s} {m['dtype']} {raw.size/1e6:.1f}M weights | sign {hs:.3f}/1  exponent {he:.3f}/8  mantissa {hm:.3f}/7 | whole 16-bit value H={hj:.3f}/16 -> lossless {100*(1-hj/16):.1f}% smaller; distinct exponents used: {int((np.bincount(ex,minlength=256)>0).sum())}", flush=True)
