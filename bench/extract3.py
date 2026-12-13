# F32 tensors (norms, rope_freqs), the token_embd table, hyperparameters, and the vocab for decoding.
import sys, json
sys.path.insert(0,'/root/llama.cpp/gguf-py')
from gguf import GGUFReader, GGMLQuantizationType as T
r=GGUFReader(sys.argv[1]); off=0
with open('/root/asm/f32.bin','wb') as fb, open('/root/asm/f32.idx','w') as fi:
    for t in r.tensors:
        if t.tensor_type==T.F32:
            raw=t.data.tobytes(); fb.write(raw); fi.write(f"{t.name} {len(raw)//4} {off}\n"); off+=len(raw)
        if t.name=='token_embd.weight':
            assert t.tensor_type==T.Q4_K; open('/root/asm/te.bin','wb').write(t.data.tobytes())
def val(k):
    f=r.fields[k]; return f.parts[f.data[0]].tolist()[0] if len(f.data)==1 else None
meta={k:val(k) for k in r.fields if k.startswith('llama.') and len(r.fields[k].data)==1}
meta['bos']=val('tokenizer.ggml.bos_token_id'); print(json.dumps(meta))
f=r.fields['tokenizer.ggml.tokens']; toks=[bytes(f.parts[i]).decode('utf-8') for i in f.data]
json.dump(toks,open('/root/asm/vocab.json','w')); print("vocab",len(toks))
