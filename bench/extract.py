# dump every Q4_K tensor of the GGUF into one raw file + index (name rows nb byte_offset)
import sys, numpy as np
sys.path.insert(0,'/root/llama.cpp/gguf-py')
from gguf import GGUFReader, GGMLQuantizationType as T
r=GGUFReader(sys.argv[1]); off=0
with open('/root/asm/q4k.bin','wb') as fb, open('/root/asm/q4k.idx','w') as fi:
    for t in r.tensors:
        if t.tensor_type!=T.Q4_K: continue
        cols,rows=int(t.shape[0]),int(t.shape[1]); raw=t.data.tobytes(); assert len(raw)==rows*(cols//256)*144
        fb.write(raw); fi.write(f"{t.name} {rows} {cols//256} {off}\n"); off+=len(raw)
print("q4k bytes",off)
