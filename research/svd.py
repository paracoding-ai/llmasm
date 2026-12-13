# Is there low-rank structure? Singular-value energy of real (dequantized) weight matrices.
import sys, numpy as np
sys.path.insert(0,'/root/llama.cpp/gguf-py')
from gguf import GGUFReader
from gguf.quants import dequantize
r=GGUFReader('/root/models/DeepSeek-R1-Distill-Llama-8B-Q4_K_M.gguf'); want={'blk.15.attn_q.weight','blk.15.attn_k.weight','blk.15.attn_output.weight','blk.15.ffn_gate.weight','blk.15.ffn_down.weight'}
for t in r.tensors:
    if t.name not in want: continue
    W=dequantize(t.data,t.tensor_type).astype(np.float32).reshape(int(t.shape[1]),int(t.shape[0]))
    s=np.linalg.svd(W,compute_uv=False); e=np.cumsum(s**2)/np.sum(s**2); n=len(s)
    k=[int(np.searchsorted(e,f))+1 for f in (0.5,0.9,0.99)]
    print(f"{t.name:28s} {W.shape[0]:5d}x{W.shape[1]:5d} rank-for-50%={k[0]:5d} ({100*k[0]/n:4.1f}%) 90%={k[1]:5d} ({100*k[1]/n:4.1f}%) 99%={k[2]:5d} ({100*k[2]/n:4.1f}%)  s_max/s_med={s[0]/np.median(s):6.1f}", flush=True)
