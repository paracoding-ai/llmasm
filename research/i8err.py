# AMX needs one int8 grid per accumulation run. Q4_K has 8 sub-block scales per 256 weights.
# Cost of re-gridding the EXACT Q4_K values onto one int8 grid per (row, 256-block) or per (row, 64-chunk):
import sys, numpy as np
sys.path.insert(0,'/root/llama.cpp/gguf-py')
from gguf import GGUFReader, GGMLQuantizationType as T
from gguf.quants import dequantize
r=GGUFReader('/root/models/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf')
for name in ('blk.0.attn_q.weight','blk.15.ffn_gate.weight','blk.15.ffn_up.weight','blk.31.attn_output.weight'):
    t=[t for t in r.tensors if t.name==name][0]; W=dequantize(t.data,t.tensor_type).astype(np.float64).reshape(int(t.shape[1]),int(t.shape[0]))
    out=[]
    for G in (256,64,32):
        Wg=W.reshape(W.shape[0],-1,G); s=np.abs(Wg).max(axis=2,keepdims=True)/127; s[s==0]=1
        Wi=np.clip(np.round(Wg/s),-127,127)*s; e=np.sqrt(((Wi-Wg)**2).mean()/(Wg**2).mean())
        # how many distinct Q4_K levels collapse onto the same int8 code (information actually lost)
        out.append(f"grid/{G}: rel_rms_err={100*e:.3f}%")
    x=np.random.default_rng(0).standard_normal(W.shape[1]); y=W@x
    Wg=W.reshape(W.shape[0],-1,256); s=np.abs(Wg).max(axis=2,keepdims=True)/127; Wi=(np.clip(np.round(Wg/s),-127,127)*s).reshape(W.shape)
    yo=Wi@x; out.append(f"output rel err (grid/256) {100*np.sqrt(((yo-y)**2).mean()/(y**2).mean()):.3f}%")
    print(f"{name:28s}", " | ".join(out), flush=True)
