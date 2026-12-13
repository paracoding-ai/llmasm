# dump Q4_K and Q6_K tensors (except the token_embd lookup) into raw files + index (name rows nb byte_offset)
import sys
sys.path.insert(0,'/root/llama.cpp/gguf-py')
from gguf import GGUFReader, GGMLQuantizationType as T
r=GGUFReader(sys.argv[1]); BS={T.Q4_K:144,T.Q6_K:210}; off={T.Q4_K:0,T.Q6_K:0}; tot={}
files={k:(open(f'/root/asm/{n}.bin','wb'),open(f'/root/asm/{n}.idx','w')) for k,n in ((T.Q4_K,'w4'),(T.Q6_K,'w6'))}
for t in r.tensors:
    if t.tensor_type not in BS or t.name.startswith('token_embd'): continue
    cols,rows=int(t.shape[0]),int(t.shape[1]); raw=t.data.tobytes(); assert len(raw)==rows*(cols//256)*BS[t.tensor_type]
    fb,fi=files[t.tensor_type]; fb.write(raw); fi.write(f"{t.name} {rows} {cols//256} {off[t.tensor_type]}\n"); off[t.tensor_type]+=len(raw)
for k,(fb,fi) in files.items(): fb.close(); fi.close()
others=[(t.name,T(t.tensor_type).name) for t in r.tensors if t.tensor_type not in BS and not t.name.endswith('norm.weight')]
print("Q4_K bytes",off[T.Q4_K],"Q6_K bytes",off[T.Q6_K],"other non-norm tensors:",others[:6])
