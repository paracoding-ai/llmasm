import sys, struct, collections
# Minimal GGUF header reader (works on a partially downloaded file: only needs metadata + tensor infos)
TYPES = {0:'F32',1:'F16',2:'Q4_0',3:'Q4_1',6:'Q5_0',7:'Q5_1',8:'Q8_0',9:'Q8_1',10:'Q2_K',11:'Q3_K',12:'Q4_K',13:'Q5_K',14:'Q6_K',15:'Q8_K',30:'BF16',39:'MXFP4',40:'NVFP4'}
f = open(sys.argv[1], 'rb')
def rd(fmt): return struct.unpack('<'+fmt, f.read(struct.calcsize('<'+fmt)))[0]
def rs(): n = rd('Q'); return f.read(n).decode('utf-8', 'replace')
def rv(t):
    if t == 8: return rs()
    if t == 9:
        at = rd('I'); n = rd('Q'); return [rv(at) for _ in range(n)]
    return rd({0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}[t])
assert f.read(4) == b'GGUF'; ver = rd('I'); nt = rd('Q'); nkv = rd('Q')
print('version', ver, 'tensors', nt, 'kv', nkv)
for _ in range(nkv):
    k = rs(); t = rd('I'); v = rv(t)
    if isinstance(v, list) and len(v) > 16:
        if all(isinstance(x,(int,float)) for x in v): v = ('list', len(v), v[:100]) if 'tokens' not in k else ('list', len(v))
        else: v = ('list', len(v))
    print('KV', k, '=', v)
cnt = collections.Counter(); byt = collections.Counter(); shapes = {}
infos = []
for _ in range(nt):
    name = rs(); nd = rd('I'); dims = [rd('Q') for _ in range(nd)]; t = rd('I'); off = rd('Q')
    infos.append((name, dims, TYPES.get(t, t), off))
for name, dims, t, off in infos:
    import re
    g = re.sub(r'blk\.\d+\.', 'blk.N.', name)
    cnt[(g, t, tuple(dims))] += 1
for (g, t, d), c in sorted(cnt.items()):
    print('T %-40s %-6s %-28s x%d' % (g, t, str(list(d)), c))
# layer kinds
kinds = {}
for name, dims, t, off in infos:
    m = re.match(r'blk\.(\d+)\.(\w+)', name)
    if m:
        i = int(m.group(1)); s = m.group(2)
        k = 'M' if s.startswith('ssm') else 'A' if s.startswith('attn_q') or s == 'attn_qkv' else 'E' if 'exps' in s else None
        if k: kinds[i] = k
print('PATTERN', ''.join(kinds.get(i, '?') for i in range(max(kinds)+1)))
print('LASTOFF', max(o for _,_,_,o in infos))
