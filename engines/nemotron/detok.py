import sys, struct
f=open(sys.argv[1],"rb"); rd=lambda fm: struct.unpack("<"+fm,f.read(struct.calcsize("<"+fm)))[0]
def rs(): n=rd("Q"); return f.read(n).decode("utf-8","replace")
def rv(t):
    if t==8: return rs()
    if t==9:
        at=rd("I"); n=rd("Q"); return [rv(at) for _ in range(n)]
    return rd({0:"B",1:"b",2:"H",3:"h",4:"I",5:"i",6:"f",7:"?",10:"Q",11:"q",12:"d"}[t])
f.read(4); rd("I"); rd("Q"); nkv=rd("Q"); toks=None
for _ in range(nkv):
    k=rs(); t=rd("I"); v=rv(t)
    if k=="tokenizer.ggml.tokens": toks=v; break
bs=list(range(33,127))+list(range(161,173))+list(range(174,256)); cs=bs[:]; n=0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256+n); n+=1
dec={chr(c):b for b,c in zip(bs,cs)}
ids=[int(x) for x in sys.argv[2:]]
out=b"".join(bytes(dec.get(ch,ord("?")) for ch in toks[i]) if not toks[i].startswith("<") else toks[i].encode() for i in ids)
print(out.decode("utf-8","replace"))
