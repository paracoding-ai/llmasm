#!/usr/bin/env python3
# OpenAI-style chat endpoint in front of the Gemma 4 engine (bench/engine_gemma.c, mode 8) - model name paracoding-gemma31b.
# Renders the model's own chat template (read from the GGUF), keeps the conversation in the engine between requests (only
# the new part of a prompt is read), and returns thinking, answer and tool calls separately. Greedy decoding only: the
# engine writes with its draft model and checks every token with the 31B, so the text is what the 31B alone would write.
import os,sys,json,time,uuid,threading,subprocess,re,datetime,struct,shutil,math
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import jinja2,jinja2.sandbox
BUILD=os.environ.get("LLMASM_BUILD","/opt/llmasm/repo/build"); MODEL=os.environ.get("GEMMA_MODEL","/var/lib/llmasm/models/gemma-4-31B_q4_0-it.gguf")
DRAFT=os.environ.get("GEMMA_DRAFT","/var/lib/llmasm/models/mtp-gemma-4-31B-it-Q4_0.gguf"); ENGINE=os.environ.get("GEMMA_ENGINE",BUILD+"/engine_gemma")
def _cores():   # one thread per real core: on these Xeons a second thread on the same core makes reading and writing slower
    n=os.cpu_count() or 8; seen=set()   # (12 Nov 2026, 32 CPUs = 16 cores: 120B reads 544 tok/s with 16 threads, 460 with 32; Gemma 173 vs 135)
    try:
        for c in range(n):
            k=tuple(open("/sys/devices/system/cpu/cpu%d/topology/%s"%(c,f)).read().strip() for f in ("physical_package_id","core_id"))
            if k in seen: break   # the engine pins thread i to CPU i, so only the leading run of distinct cores counts
            seen.add(k)
    except Exception: return n
    return len(seen) if len(seen)>=4 else n
THINK_STABLE=os.environ.get("GEMMA_THINK_STABLE","1")=="1"
GEN_LOCK=os.environ.get("GEMMA_GEN_LOCK","/run/llmasm-gen.lock"); PORT=int(os.environ.get("PORT","18300")); RESERVE=int(os.environ.get("GEMMA_RESERVE_CORES","1"))   # cores left to the rest of the box (GitLab, Flow Hood): 15 of 16 cores read 224 tok/s and write 17.0, 16 read 232 and write 18.1 (12 Nov 2026)
NT=os.environ.get("GEMMA_THREADS") or str(max(4,_cores()-RESERVE)); CTX=int(os.environ.get("GEMMA_CTX","32768")); NAME=os.environ.get("GEMMA_NAME","paracoding-gemma31b")
# [ONE-CONV-V1] 13 Nov 2026, operator: one Flow Hood conversation at a time; a second full slot cost ~20 GB.
MAXGEN=int(os.environ.get("GEMMA_MAXGEN","8192")); THINK_MAX=int(os.environ.get("GEMMA_THINK_MAX","2000")); FULL=int(os.environ.get("GEMMA_FULL_SLOTS","1")); SIDE_CTX=8192; SIDE_PROMPT=int(os.environ.get("GEMMA_SIDE_PROMPT","3000")); THINK=os.environ.get("GEMMA_THINK","1")!="0"   # thinking on unless the request says otherwise
# [KVLIB-V1] 15 Nov 2026, operator: "if a prompt repeats a whole bunch in the beginning, we can have the math for that already
# done and not redo it." The engine keeps snapshots of a slot's attention state (S/L/X/W, bench/engine_gemma.c); this
# server decides what to keep: the fixed part (instructions + tools) and each finished request, keyed by a hash of the
# tokens; before a job the longest stored prefix that is longer than what the slot already shares is put back. LRU by
# bytes: GEMMA_KVLIB_GB of RAM (default 8), then GEMMA_KVLIB_DISK_GB of files (default 40) in GEMMA_KVLIB_DIR. Off unless
# GEMMA_KVLIB=1. The engine stores the bf16 copies only (exact, a third of the bytes); GEMMA_KVLIB_BF16=0: float32 too. See docs/KVLIB-SPEC.md.
# GEMMA_KVLIB_ALIGN (512): the engine reads a prompt in batches of 512 positions counted from where the job starts, and the
# numbers depend a little on how the batches fall (measured: continuing a prompt in the slot at an arbitrary point gives a
# few different tokens after 13-76 tokens than reading it whole). Snapshots start, and continue, at multiples of 512, so
# a job after a load is batched exactly like a full read and writes the same tokens (gate 1). 1 turns this off.
import queue as _queue
KVLIB=os.environ.get("GEMMA_KVLIB","0")=="1"; KV_RAM_B=int(float(os.environ.get("GEMMA_KVLIB_GB","8"))*2**30); KV_DISK_B=int(float(os.environ.get("GEMMA_KVLIB_DISK_GB","40"))*2**30)
# [FROZEN-PREFIX-V1] 16 Nov 2026, operator: "our weights don't change" - so the math of reading the fixed part of a prompt
# (instructions, tools, notes) is the same every time. GEMMA_KVLIB_FIXED_ONLY=1 keeps only that snapshot (the end of the
# fixed part), not the conversation-so-far ones, so the library fits a small box.
KV_FIXED_ONLY=os.environ.get("GEMMA_KVLIB_FIXED_ONLY","0")=="1"
KV_DIR=os.environ.get("GEMMA_KVLIB_DIR","/var/lib/llmasm/kvlib"); KV_SPAN=int(os.environ.get("GEMMA_KVLIB_SPAN","4096")); KV_MIN=int(os.environ.get("GEMMA_KVLIB_MIN","1024"))
KV_PERSIST=os.environ.get("GEMMA_KVLIB_PERSIST","1")=="1"
KV_SUB=os.path.join(KV_DIR,"%s-%d-%d"%(os.path.basename(MODEL),os.path.getsize(MODEL) if os.path.exists(MODEL) else 0,
       int(os.path.getmtime(ENGINE)) if os.path.exists(ENGINE) else 0))   # [KVLIB-V2] one folder per model file and engine binary
KV_GAIN=int(os.environ.get("GEMMA_KVLIB_GAIN","256")); KV_ALIGN=max(1,int(os.environ.get("GEMMA_KVLIB_ALIGN","512"))); KV_SLOTS=[int(x) for x in os.environ.get("GEMMA_KVLIB_SLOTS","0").split(",") if x.strip()]; RING=int(os.environ.get("GEMMA_RING","8192"))
# [CAD-V1] 17 Nov 2026, operator: "calculate how unlikely words are ... and combine". Context-aware decoding: a request with
# llmasm_cad={"messages": the same conversation WITHOUT the notes, "alpha", "beta"} is written one token at a time on two
# slots (with notes on the full slot, without on the small one); each token = argmax of (1+alpha)*with - alpha*without over
# the tokens the with-notes model itself finds plausible (score >= beta * its best). Needs GEMMA_TOPK (the engine's top scores).
TOPKN=int(os.environ.get("GEMMA_TOPK","0")); TOPKS={}
def kv_fnv(t):   # the engine's hash of the tokens (FNV-1a over 32-bit token ids), to check that it saved what we think it holds
    h=14695981039346656037
    for x in t: h=((h^(x&0xffffffff))*1099511628211)&0xFFFFFFFFFFFFFFFF
    return h
def kv_lcp(a,b):   # length of the common prefix (list slices compare in C)
    n=min(len(a),len(b))
    if a[:n]==b[:n]: return n
    lo,hi=0,n
    while lo<hi:
        m=(lo+hi+1)//2
        if a[:m]==b[:m]: lo=m
        else: hi=m-1
    return lo
def kv_minkeep(lo):   # the engine's ring keeps positions from a=(lo-1024)&~31 on: a job may continue from a+1024 on
    a=max(0,lo-1024)&~31
    return a,(a+1024 if a else 0)
class Tok:
    def __init__(s):
        s.p=subprocess.Popen([BUILD+"/oss_tok",MODEL],stdin=subprocess.PIPE,stdout=subprocess.PIPE); r=s.p.stdout.readline(); assert r.startswith(b"READY"); n=int(r.split()[1])
        s.p.stdin.write(b"V\n"); s.p.stdin.flush(); s.lock=threading.Lock(); s.pieces=[bytes.fromhex(s.p.stdout.readline().strip().decode()) for _ in range(n)]
        s.p.stdin.write(b"C\n"); s.p.stdin.flush(); nb=int(s.p.stdout.readline()); s.template=s.p.stdout.read(nb).decode()
    def encode(s,text,bos=True):
        b=text.encode()
        with s.lock:
            s.p.stdin.write(b"E %d 1 %d\n"%(1 if bos else 0,len(b))+b); s.p.stdin.flush(); r=s.p.stdout.readline().split()
        return [int(x) for x in r[1:]]
    def decode(s,ids): return b"".join(s.pieces[i] for i in ids).decode("utf-8","replace")
def _raise(m): raise jinja2.exceptions.TemplateError(m)
Q='<|"|>'
def gvalue(t,i):   # Gemma's tool-call value syntax: {key:value,...}  [v,...]  <|"|>text<|"|>  number  true/false/null
    if t.startswith(Q,i):
        j=t.find(Q,i+len(Q)); j=len(t) if j<0 else j; return t[i+len(Q):j],j+len(Q)
    if t[i:i+1]=="{":
        o={}; i+=1
        while i<len(t) and t[i]!="}":
            if t.startswith(Q,i): k,i=gvalue(t,i)
            else:
                j=t.find(":",i); j=len(t) if j<0 else j; k=t[i:j].strip(); i=j
            i+=1; v,i=gvalue(t,i); o[k]=v
            if t[i:i+1]==",": i+=1
        return o,i+1
    if t[i:i+1]=="[":
        a=[]; i+=1
        while i<len(t) and t[i]!="]":
            v,i=gvalue(t,i); a.append(v)
            if t[i:i+1]==",": i+=1
        return a,i+1
    m=re.compile(r"[^,}\]]*").match(t,i); w=m.group(0).strip()
    try: v=json.loads(w)
    except Exception: v=w
    return v,m.end()
class Chat:
    def __init__(s,tok):
        env=jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True); env.globals["raise_exception"]=_raise
        env.globals["strftime_now"]=lambda f: datetime.datetime.now().strftime(f); s.t=env.from_string(tok.template); s.tok=tok
        one=lambda x: tok.encode(x,False)[0]
        s.TURN_END,s.CH,s.CH_END,s.CALL,s.CALL_END,s.RESP=[one(x) for x in ("<turn|>","<|channel>","<channel|>","<|tool_call>","<tool_call|>","<|tool_response>")]
        s.STOPS=[s.TURN_END,1,s.RESP]
    def prep(s,messages):
        ms=[]
        for m in messages:
            m=dict(m)
            if m.get("tool_calls"):
                tcs=[]
                for c in m["tool_calls"]:
                    c=json.loads(json.dumps(c)); a=c.get("function",{}).get("arguments")
                    if isinstance(a,str):
                        try: c["function"]["arguments"]=json.loads(a)
                        except Exception: pass
                    tcs.append(c)
                m["tool_calls"]=tcs
            if m.get("content") is None: m["content"]=""
            ms.append(m)
        return ms
    def render(s,messages,tools=None,think=True):
        return s.t.render(messages=s.prep(messages),tools=tools or None,add_generation_prompt=True,enable_thinking=think,bos_token="",eos_token="")
    def parse(s,ids):   # -> answer, thinking, tool calls
        while ids and ids[-1] in s.STOPS: ids=ids[:-1]
        content=[]; thought=[]; calls=[]; i=0; n=len(ids)
        def upto(i,end):
            j=i
            while j<n and ids[j]!=end: j+=1
            return ids[i:j],min(n,j+1)
        while i<n:
            t=ids[i]
            if t==s.CH: seg,i=upto(i+1,s.CH_END); x=s.tok.decode(seg); thought.append(x[len("thought"):].lstrip("\n") if x.startswith("thought") else x)
            elif t==s.CALL:
                seg,i=upto(i+1,s.CALL_END); x="".join(Q if k==52 else s.tok.decode([k]) for k in seg); m=re.match(r"\s*call:([^{\s]+)\s*",x)
                if m:
                    try: args,_=gvalue(x,m.end()) if x[m.end():m.end()+1]=="{" else ({},0)
                    except Exception: args={"_raw":x[m.end():]}
                    calls.append({"id":"call_"+uuid.uuid4().hex[:20],"type":"function","function":{"name":m.group(1),"arguments":json.dumps(args,ensure_ascii=False)}})
                else: content.append(x)
            else: content.append(s.tok.decode([t])); i+=1
        return "".join(content).strip(),"".join(thought).strip(),calls
class Engine:
    # [SESSION-V1] The engine takes jobs at any time ("J id slot ..."), writes up to two conversations in the same passes and
    # answers with the job id on every line. Slots: FULL full-size ones (the agents' long prompts) and one small one (short
    # prompts that share nothing with them: titles, checks, plans). A request holds its slot from its first token to its last.
    def __init__(s):
        s.p=None; s.ready=False; s.lock=threading.Lock(); s.cv=threading.Condition(s.lock); s.nfull=FULL; s.nslot=FULL+1
        s.cur=[[] for _ in range(s.nslot)]; s.ck=[[] for _ in range(s.nslot)]; s.running={}; s.busy=[False]*s.nslot; s.used=[0.0]*s.nslot; s.q={}; s.nid=0; s.wlock=threading.Lock()
        s.ring=[RING]*s.nfull+[2048]; s.rv=[0]*s.nslot; s.far=[0]*s.nslot   # [KVLIB-V1] mirror of the engine's ring bookkeeping (RV, NPS)
        s.kv={}; s.kvq=_queue.Queue(); s.kvlock=threading.Lock(); s.kvdl=threading.Lock(); s.kvram=s.kvdisk=0; s.kvhits=s.kvsaved=0
        threading.Thread(target=s.start,daemon=True).start()
    def start(s):
        env=dict(os.environ,MTP=DRAFT,GEMMA_FULL_SLOTS=str(FULL))
        if "CPU0" not in env: env["CPU0"]=str(RESERVE)   # thread i is pinned to CPU RESERVE+i: the first RESERVE cores stay free
        if KVLIB:   # [KVLIB-V2] snapshots live in a folder per engine binary and model; files of other engines or models are removed
            try:
                os.makedirs(KV_SUB,exist_ok=True)
                for fn in os.listdir(KV_DIR):
                    fp=os.path.join(KV_DIR,fn)
                    if fp==KV_SUB: continue
                    if os.path.isdir(fp): shutil.rmtree(fp,ignore_errors=True)
                    elif fn.endswith(".kv") or fn.endswith(".kv.tmp"): os.unlink(fp)
                for fn in os.listdir(KV_SUB):
                    if fn.endswith(".tmp"): os.unlink(os.path.join(KV_SUB,fn))
                env["GEMMA_KVLIB_DIR"]=KV_SUB
            except Exception as ex: print("kvlib: cannot prepare %s: %r"%(KV_DIR,ex),file=sys.stderr,flush=True)
        s.p=subprocess.Popen([ENGINE,MODEL,NT,"0","8"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=env)
        while True:
            l=s.p.stdout.readline()
            if not l: print("engine failed to start",file=sys.stderr,flush=True); os._exit(1)
            if l.strip()=="READY": break
        threading.Thread(target=s._reader,daemon=True).start()
        if KVLIB: s.kv_adopt_all()
        s.ready=True; print("engine ready (%d full slot(s) + 1 small)"%s.nfull,file=sys.stderr,flush=True)
    def _reader(s):
        while True:
            l=s.p.stdout.readline()
            if not l: print("engine died",file=sys.stderr,flush=True); os._exit(1)
            f=l.split()
            if f and f[0]=="K":   # [KVLIB-V1] snapshot replies; "K W" (a file written in the background) can come at any time
                if len(f)>1 and f[1]=="W": s._kv_w(f)
                else: s.kvq.put(f)
                continue
            if len(f)>=2 and f[0] in ("T","D","E","L"):
                q=s.q.get(int(f[1]))
                if q is not None: q.put(f)
    def _cp(s,ids,k):
        c=0; m=min(len(ids)-1,len(s.cur[k]))
        while c<m and ids[c]==s.cur[k][c]: c+=1
        return c
    def acquire(s,ids,maxgen=0):
        """Pick the slot for this prompt and hold it: the full slot that already holds most of it, else the small slot for a
        short unrelated prompt, else the full slot that has been idle longest."""
        with s.cv:
            while True:
                cps=[s._cp(ids,k) for k in range(s.nfull)]; best=max(range(s.nfull),key=lambda k:cps[k])
                if cps[best]>=256: k=best
                elif len(ids)<SIDE_PROMPT and len(ids)+maxgen<=SIDE_CTX-64: k=s.nslot-1   # [SIDE-FIT-V1] the small slot only when the whole reply fits its 8,192 tokens
                else:
                    free=[k for k in range(s.nfull) if not s.busy[k]]; k=min(free,key=lambda k:s.used[k]) if free else min(range(s.nfull),key=lambda k:s.used[k])
                if not s.busy[k]: s.busy[k]=True; s.used[k]=time.time(); return k
                s.cv.wait(1.0)
    def release(s,k):
        with s.cv: s.busy[k]=False; s.used[k]=time.time(); s.cv.notify_all()
    def _job(s,k,keep,maxgen,stops,toks,ck=0):
        import queue
        with s.lock: s.nid+=1; jid=s.nid; q=queue.Queue(); s.q[jid]=q
        s.running[threading.get_ident()]=jid   # [CANCEL-V1]
        with s.wlock: s.p.stdin.write("J %d %d %d %d %d %d %s %d %s\n"%(jid,k,keep,maxgen,ck,len(stops)," ".join(map(str,stops)),len(toks)," ".join(map(str,toks)))); s.p.stdin.flush()
        out=[]
        pp=PARTS.get(threading.get_ident())
        if pp is not None: pp["cur"]=out   # [STREAM-V1] the tokens of this part, as they come
        try:
            while True:
                f=q.get()
                if f[0]=="T": out.append(int(f[2]))
                elif f[0]=="L": TOPKS[threading.get_ident()]=[(int(x.split(":")[0]),float(x.split(":")[1])) for x in f[2:]]   # [CAD-V1]
                elif f[0]=="D": s._ring_job(k,keep,int(f[2])); return out,f[1:]
                else: return None,f[1:]
        finally:
            with s.lock: s.q.pop(jid,None)
            s.running.pop(threading.get_ident(),None)
    def cancel(s,tid):
        """[CANCEL-V1] the caller of thread tid hung up: tell the engine to end its job now instead of writing the reply out"""
        jid=s.running.get(tid)
        if jid is None or not s.p: return
        with s.wlock: s.p.stdin.write("X %d\n"%jid); s.p.stdin.flush()
        print("cancel: caller gone, job %d ended"%jid,file=sys.stderr,flush=True)
    def generate(s,k,ids,maxgen,stops,hist=0):
        """hist: where this prompt's fixed part ends (instructions and tools). The engine saves a checkpoint
        there while it reads past it, and a later prompt that shares that part continues from it however far this one runs."""
        small=k==s.nslot-1
        if small: maxgen=min(maxgen,SIDE_CTX-len(ids)-64)
        if maxgen<1: return [],{"cache_n":0,"prompt_n":0,"prompt_ms":0.0,"predicted_n":0,"predicted_ms":0.0,"draft_accepted":0,"draft_tried":0,"note":" (stopped: the slot's context is full)"}   # [SIDE-FIT-V1] no room left: stop cleanly instead of an engine refusal and a 500 (abc388_f, 13 Nov: "bad job (keep 8127, valid 8131)")
        if KVLIB and k in KV_SLOTS: hist-=hist%KV_ALIGN   # [KVLIB-V1] the checkpoint (and the snapshot of the fixed part) at a multiple of 512
        def ckfor(keep): return hist if (not small and keep<hist<len(ids) and hist>=1024) else 0
        c=s._cp(ids,k); note=""
        if KVLIB and k in KV_SLOTS: c,note=s.kv_before(k,ids,c)   # [KVLIB-V1] put a stored prefix back instead of reading it again
        q=ckfor(c); out,d=s._job(k,c,maxgen,stops,ids[c:],q)
        if out is None: print("engine refused:"," ".join(d),"| slot",k,"keep",c,"new",len(ids)-c,"cur",len(s.cur[k]),"ck",len(s.ck[k]),file=sys.stderr,flush=True)
        if out is None and d[1]=="deep":
            n=len(s.ck[k])
            if n and n<=c and ids[:n]==s.ck[k]: c=n; note=" (continued from the checkpoint at %d)"%n
            else: c=0; note=" (re-read: went back further than the short-range layers remember)"
            q=ckfor(c); out,d=s._job(k,c,maxgen,stops,ids[c:],q)
            if out is None and c: c=0; note=" (re-read: checkpoint refused)"; q=ckfor(0); out,d=s._job(k,0,maxgen,stops,ids,q)
        if out is not None and q: s.ck[k]=list(ids[:q])
        elif out is not None and len(s.ck[k])>c: s.ck[k]=[]   # the conversation changed below the checkpoint
        if out is None: s.cur[k]=[]; raise RuntimeError(" ".join(d[1:]))
        s.cur[k]=(ids+out)[:int(d[1])]; pt,gt=float(d[2]),float(d[3])   # [VALID-V1] only what the engine actually holds: a reply that ends at the length limit leaves its last token unwritten ("bad job (keep 1803, valid 1802)")
        return out,{"cache_n":c,"prompt_n":len(ids)-c,"prompt_ms":pt*1e3,"predicted_n":len(out),"predicted_ms":gt*1e3,"draft_accepted":int(d[5]),"draft_tried":int(d[6]),"note":note+(" (stopped: repeating a block of %s tokens)"%d[10] if len(d)>10 and int(d[10]) else ""),"loop":int(d[10]) if len(d)>10 else 0,"slot":k,"copy":("copied %d of %d guessed in %d passes"%(int(d[8]),int(d[9]),int(d[7])) if len(d)>9 and int(d[7]) else "")}
    # ---- [KVLIB-V1]
    def _ring_ok(s,k,keep):   # the engine's ring_ok: the sliding-window ring still holds the SWAW positions before keep
        return keep<=0 or max(0,keep-1024)>=max(s.rv[k],s.far[k]-s.ring[k])
    def _ring_job(s,k,keep,npos):   # what a finished job did to the engine's RV / NPS (far is an upper bound: drafts write ahead)
        if keep==0: s.rv[k]=0
        elif not s._ring_ok(k,keep): s.rv[k]=kv_minkeep(keep)[0]   # it continued from its checkpoint
        else: s.rv[k]=max(s.rv[k],s.far[k]-s.ring[k])
        s.far[k]=npos+16
    def _usable(s,k,ids,c):   # how much of what the slot shares the engine can really continue from
        if c<=0 or s._ring_ok(k,c): return max(c,0)
        n=len(s.ck[k])
        return n if n and n<=c and ids[:n]==s.ck[k] else 0
    def _kvcmd(s,line,key):
        with s.kvlock:
            with s.wlock: s.p.stdin.write(line+"\n"); s.p.stdin.flush()
            t=time.time()+120
            while True:
                f=s.kvq.get(timeout=max(1,t-time.time()))
                if (len(f)>2 and f[2]==key) or (len(f)>3 and f[1]=="E" and f[3]==key): return f
    def kv_adopt_all(s):
        """[KVLIB-V2] snapshot files left by an earlier run of this engine and model go back in the library (on disk), newest
        first, within GEMMA_KVLIB_DISK_GB: the first message after the box wakes puts its prompt back instead of reading it."""
        try:
            fs=sorted((os.path.join(KV_SUB,fn) for fn in os.listdir(KV_SUB) if fn.endswith(".kv")),key=os.path.getmtime,reverse=True)
        except Exception: fs=[]
        t0=time.time(); n=0; tot=0
        for fp in fs:
            try:
                with open(fp,"rb") as fh:
                    h=fh.read(64); magic=h[:8]; nn,lo,a,p1,by=struct.unpack("<5q",h[8:48])
                    if not magic.startswith(b"KVLIB1") or nn<=0: raise ValueError("bad header")
                    toks=list(struct.unpack("<%di"%nn,fh.read(4*nn)))
                if tot+by>KV_DISK_B: os.unlink(fp); continue
                key=os.path.basename(fp).split(".")[0]
                f=s._kvcmd("A %s"%fp,key)
                if f[1]!="A" or int(f[6],16)!=kv_fnv(toks): print("kvlib: not adopted %s: %s"%(fp," ".join(f[1:])),file=sys.stderr,flush=True); os.unlink(fp); continue
                am,mk=kv_minkeep(lo)
                with s.kvdl: s.kv[key]=dict(toks=toks,n=nn,lo=lo,a=am,minkeep=mk,bytes=by,ram=False,disk=True,spill=False,used=os.path.getmtime(fp)); s.kvram,s.kvdisk=int(f[7]),int(f[8])
                n+=1; tot+=by
            except Exception as ex:
                print("kvlib: cannot adopt %s: %r"%(fp,ex),file=sys.stderr,flush=True)
                try: os.unlink(fp)
                except Exception: pass
        print("kvlib: %d snapshot(s) from earlier runs back in the library (%.2f GB on disk) in %.1f s"%(n,tot/2**30,time.time()-t0),file=sys.stderr,flush=True)
    def _kv_w(s,f):   # K W key ok|fail|skip bytes ms ram disk inram
        key=f[2]
        with s.kvdl:
            e=s.kv.get(key)
            if e:
                e["spill"]=False
                if f[3]=="ok": e["disk"]=True; e["ram"]=f[8]=="1"
                elif f[3]=="fail": e["nospill"]=True
            s.kvram,s.kvdisk=int(f[6]),int(f[7])
        if f[3]!="skip": print("kvlib: written to disk %s: %s %.2f GB in %s ms (store %.2f GB RAM, %.2f GB disk)"%(key,f[3],int(f[4])/2**30,f[5],s.kvram/2**30,s.kvdisk/2**30),file=sys.stderr,flush=True)
    def _kv_drop(s,key):
        f=s._kvcmd("X %s"%key,key)
        with s.kvdl:
            s.kv.pop(key,None)
            if f[1]=="X": s.kvram,s.kvdisk=int(f[4]),int(f[5])
    def kv_evict(s):   # LRU by bytes: RAM over GEMMA_KVLIB_GB -> oldest to disk (oldest files dropped to make room) or dropped
        with s.kvdl:
            ents=sorted(s.kv.items(),key=lambda x:x[1]["used"])
            dsk=sum(e["bytes"] for _,e in ents if e["disk"] or e["spill"])
        for key,e in ents:   # [KVLIB-V2] files over GEMMA_KVLIB_DISK_GB: the oldest on-disk-only ones go
            if dsk<=KV_DISK_B: break
            if e["disk"] and not e["ram"] and not e["spill"] and key in s.kv: s._kv_drop(key); dsk-=e["bytes"]; print("kvlib: dropped %s from disk (%d positions)"%(key,e["n"]),file=sys.stderr,flush=True)
        with s.kvdl:
            ents=sorted(s.kv.items(),key=lambda x:x[1]["used"])
            ram=sum(e["bytes"] for _,e in ents if e["ram"] and not e["spill"]); disk=sum(e["bytes"] for _,e in ents if e["disk"] or e["spill"])
        for key,e in ents:
            if ram<=KV_RAM_B: break
            if not e["ram"] or e["spill"] or key not in s.kv: continue
            b=e["bytes"]; tofile=e["disk"] or (KV_DISK_B>0 and b<=KV_DISK_B and not e.get("nospill"))
            if tofile and not e["disk"]:
                for k2,e2 in ents:
                    if disk+b<=KV_DISK_B: break
                    if e2 is e or not e2["disk"] or e2["ram"] or e2["spill"] or k2 not in s.kv: continue
                    s._kv_drop(k2); disk-=e2["bytes"]; print("kvlib: dropped %s from disk (%d positions)"%(k2,e2["n"]),file=sys.stderr,flush=True)
                tofile=disk+b<=KV_DISK_B
            if tofile:
                with s.kvdl: e["spill"]=True
                with s.wlock: s.p.stdin.write("W %s\n"%key); s.p.stdin.flush()
                if not e["disk"]: disk+=b
            else: s._kv_drop(key); print("kvlib: dropped %s (%d positions)"%(key,e["n"]),file=sys.stderr,flush=True)
            ram-=b
    def kv_before(s,k,ids,c):
        """Before a job: the longest stored prefix of ids that is longer than what slot k can continue from goes back in.
        -> (keep, note)."""
        try:
            ce=s._usable(k,ids,c); best=None; bm=0
            with s.kvdl: ents=list(s.kv.items())
            for key,e in ents:
                m=min(kv_lcp(ids,e["toks"]),len(ids)-1); m-=m%KV_ALIGN
                if m>=e["minkeep"] and m>bm: bm=m; best=(key,e)
            if best and bm>=KV_MIN and bm>=ce+KV_GAIN:
                key,e=best; f=s._kvcmd("L %d %s"%(k,key),key)
                if f[1]=="L":   # K L key n lo minkeep bytes ms src ram disk
                    with s.kvdl: e["used"]=time.time(); e["ram"]=True; s.kvram,s.kvdisk=int(f[9]),int(f[10])
                    s.cur[k]=list(e["toks"]); s.rv[k]=e["a"]; s.far[k]=e["n"]
                    if s.ck[k] and not (len(s.ck[k])<=e["n"] and e["toks"][:len(s.ck[k])]==s.ck[k]): s.ck[k]=[]
                    s.kvhits+=1; s.kvsaved+=bm-ce
                    print("kvlib: hit slot %d: put back %d positions (%s, %s ms, %.2f GB) for a prompt of %d; the slot could continue from %d: %d tokens not read again (%d hits, %d tokens in all)"%(
                        k,e["n"],f[8],f[7],int(f[6])/2**30,len(ids),ce,bm-ce,s.kvhits,s.kvsaved),file=sys.stderr,flush=True)
                    s.kv_evict()
                    return bm," (kvlib: %d tokens put back)"%(bm-ce)
                print("kvlib: load of %s refused: %s"%(key," ".join(f[1:])),file=sys.stderr,flush=True); s._kv_drop(key)
            else: print("kvlib: miss slot %d: prompt %d, the slot could continue from %d, longest stored prefix %d (%d snapshots)"%(k,len(ids),ce,bm,len(ents)),file=sys.stderr,flush=True)
        except Exception as ex: print("kvlib: error before the job: %r"%ex,file=sys.stderr,flush=True)
        return c,""
    def kv_snap(s,k,ids,hist):
        """After a finished request: snapshots at the end of the fixed part (hist) and of the conversation so far (what
        slot k holds now, continuable from the end of this request's prompt on)."""
        if not KVLIB or k not in KV_SLOTS or not s.p: return
        try:
            cur=s.cur[k]; pts=[]; n=len(cur)
            ha=hist-hist%KV_ALIGN
            if ha>=KV_MIN and n>=ha and cur[:ha]==ids[:ha]: pts.append((ha,ha))
            if n>=KV_MIN and not KV_FIXED_ONLY:
                span=min(KV_SPAN,s.ring[k]-1200); p0=min(len(ids),n) if cur[:min(len(ids),n)]==ids[:min(len(ids),n)] else n
                lo=p0-p0%KV_ALIGN
                if n-lo>span: lo=n-span; lo+=(-lo)%KV_ALIGN
                if lo<=n and (n,lo)!=(ha,ha): pts.append((n,lo))
            for n,lo in pts:
                toks=cur[:n]; h=kv_fnv(toks); key="k%016x%d"%(h,n)
                with s.kvdl: e=s.kv.get(key)
                if e: e["used"]=time.time(); continue
                f=s._kvcmd("S %d %d %s %d"%(k,n,key,lo),key)
                if f[1]!="S": print("kvlib: not saved (%d positions from %d on): %s"%(n,lo," ".join(f[1:])),file=sys.stderr,flush=True); continue
                if int(f[7],16)!=h: print("kvlib: the engine holds other tokens than expected (%s): not kept"%key,file=sys.stderr,flush=True); s._kv_drop(key); continue
                a,mk=kv_minkeep(lo)
                with s.kvdl: s.kv[key]=dict(toks=toks,n=n,lo=lo,a=a,minkeep=mk,bytes=int(f[5]),ram=True,disk=False,spill=False,used=time.time()); s.kvram,s.kvdisk=int(f[9]),int(f[10]); ne=len(s.kv)
                if KV_PERSIST:   # [KVLIB-V2] also on disk (kept in RAM): it outlives the engine
                    with s.wlock: s.p.stdin.write("P %s\n"%key); s.p.stdin.flush()
                print("kvlib: saved slot %d: %d positions (continuable from %d) in %.2f GB, %s ms (%s); store %.2f GB RAM, %.2f GB disk, %d snapshots"%(
                    k,n,mk,int(f[5])/2**30,f[6],f[8],s.kvram/2**30,s.kvdisk/2**30,ne),file=sys.stderr,flush=True)
            s.kv_evict()
        except Exception as ex: print("kvlib: error saving: %r"%ex,file=sys.stderr,flush=True)
# [CANCEL-V2] 15 Nov 2026: a cancelled Flow Hood turn kept the engine writing for 30-40 s: the gateway shut its socket down but
# this server did not see it. The gateway now names each request (llmasm_rid) and calls POST /v1/cancel {"rid"} when its caller goes.
RIDS={}
# [STREAM-V1] 15 Nov 2026, operator: show replies in Flow Hood as they are written. PARTS[handler thread] holds the tokens of
# the request being written; GET /v1/partial?rid= returns the visible text so far (the thought and any tool call left out).
PARTS={}
def partial_text(p):
    toks=list(p.get("base") or [])+list(p.get("cur") or [])
    inth=bool(p.get("opened")); vis=[]
    for t in toks:
        if t==CHAT.CH: inth=True
        elif t==CHAT.CH_END: inth=False
        elif t==CHAT.CALL: return {"text":TOK.decode(vis),"state":"tool"}
        elif t in CHAT.STOPS: break
        elif not inth: vis.append(t)
    return {"text":TOK.decode(vis),"state":"thinking" if inth else "writing"}
# [CUT-EARLY-V1] 19 Nov 2026, operator: "spot Gemma going in circles faster and stop it faster". The gateway watches a step
# while it is written: GET /v1/partial?rid=..&all=1 gives the token counts by part (thought, reply text, tool call) and the
# end of the thought + reply text; POST /v1/cancel {"rid","cut":true} ends the job and returns what was written so far,
# marked llmasm_cut, without closing the thought and writing on.
CUTS=set()
def partial_all(p):
    toks=list(p.get("base") or [])+list(p.get("cur") or [])
    inth=bool(p.get("opened")); nth=nco=nca=0; txt=[]; ctx=[]; call=False
    for t in toks:
        if call: nca+=1; ctx.append(t)
        elif t==CHAT.CH: inth=True
        elif t==CHAT.CH_END: inth=False; txt.append(t)
        elif t==CHAT.CALL: call=True
        elif t in CHAT.STOPS: break
        else:
            txt.append(t)
            if inth: nth+=1
            else: nco+=1
    return {"n":len(toks),"thought":nth,"content":nco,"call":nca,"in_call":call,"text":TOK.decode(txt[-2500:]),"call_text":TOK.decode(ctx[-2500:]) if ctx else ""}
class H(BaseHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    def log_message(s,*a): pass
    def send(s,code,obj):
        b=json.dumps(obj).encode(); s.send_response(code); s.send_header("Content-Type","application/json"); s.send_header("Content-Length",str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_GET(s):
        if s.path=="/health": return s.send(200 if ENG.ready else 503,{"status":"ok" if ENG.ready else "loading model"})
        if s.path=="/v1/models": return s.send(200,{"object":"list","data":[{"id":NAME,"object":"model","owned_by":"paracoding"}]})
        if s.path.startswith("/v1/partial?rid="):   # [STREAM-V1] the visible text written so far for a request (no thought, no tool call)
            rid=s.path.split("=",1)[1]; allp=rid.endswith("&all=1"); rid=rid.split("&")[0][:64]; tid=RIDS.get(rid); p=PARTS.get(tid) if tid is not None else None
            if not p: return s.send(200,{"text":"","state":"none","n":0})
            if allp: return s.send(200,partial_all(p))
            return s.send(200,partial_text(p))
        s.send(404,{"error":{"message":"not found"}})
    def do_POST(s):
        try: req=json.loads(s.rfile.read(int(s.headers.get("Content-Length","0"))) or b"{}")
        except Exception as e: return s.send(400,{"error":{"message":"bad json: %r"%e}})
        if s.path=="/v1/cancel":   # [CANCEL-V2] the gateway's caller hung up: end that request's engine job now
            tid=RIDS.get(str(req.get("rid") or ""))
            if tid is not None:
                if req.get("cut"): CUTS.add(tid)
                ENG.cancel(tid)
            return s.send(200,{"ok":tid is not None})
        if s.path!="/v1/chat/completions": return s.send(404,{"error":{"message":"not found"}})
        if not ENG.ready: return s.send(503,{"error":{"message":"Loading model","type":"unavailable_error","code":503}})
        tid=threading.get_ident(); done=threading.Event(); conn=s.connection
        def watch():   # [CANCEL-V1] the caller hanging up ends the engine job (the stop button, a cancelled turn, a killed run)
            import select,socket
            while not done.wait(1.0):
                try:
                    r,_,_=select.select([conn],[],[],0)
                    if r and conn.recv(1,socket.MSG_PEEK|socket.MSG_DONTWAIT)==b"": ENG.cancel(tid); return
                except (BlockingIOError,InterruptedError): pass
                except Exception: return
        threading.Thread(target=watch,daemon=True).start()
        try: return s._post(req)
        except BrokenPipeError: return   # the caller left (a cancelled turn)
        finally: done.set(); PARTS.pop(tid,None)
    def _post(s,req):
        if req.get("llmasm_rid"):   # [CANCEL-V2]
            RIDS[str(req["llmasm_rid"])]=threading.get_ident()
            CUTS.discard(threading.get_ident())
            while len(RIDS)>500: RIDS.pop(next(iter(RIDS)))
        think=THINK
        if "enable_thinking" in req: think=bool(req["enable_thinking"])
        elif (req.get("reasoning_effort") or (req.get("chat_template_kwargs") or {}).get("reasoning_effort")) in ("none","minimal"): think=False
        # [THINK-STABLE-V1] The template puts a thinking marker at the very top of the prompt when thinking is on, so switching
        # thinking on or off between two steps changed token 4 and the whole 18,000-token prompt was read again. The prompt is
        # now always rendered with thinking on; a step without thinking gets an empty, already closed thought at the end.
        try:
            # [E2B-V1] GEMMA_THINK_STABLE=0: render with the real setting. E2B thinks whenever the <|think|> marker is at the top,
            # even after an empty closed thought, and its plan came back as the answer; it has no long shared prompt to protect.
            prompt=CHAT.render(req.get("messages") or [],req.get("tools"),True if THINK_STABLE else think)
            if not think and prompt.endswith("<|turn>model\n"): prompt+="<|channel>thought\n<channel|>"
            # [THINK-OFF-V1] 19 Nov 2026: after a tool result the template opens the thought itself, so a step asked not to think
            # ("none"/"minimal") thought anyway - and with no budget, because the budget below was only applied to steps that
            # were asked to think (seen: 5,000 and 8,000 tokens of thought, six minutes, cut only by the gateway's watcher).
            # A step without thinking now gets that opened thought closed, like every other step without thinking.
            elif not think and prompt.rstrip("\n").endswith("<|channel>thought"): prompt=prompt.rstrip("\n")+"\n<channel|>"
            # [FORCE-THINK-V1] 13 Nov 2026: the 26B often skips its thought channel on a long prompt and reasons in the answer
            # instead, then runs out of tokens before the answer (the Lean check got pages of walked-through examples and no
            # file). A request may ask for the thought to be opened for it, so the thinking budget and closing apply.
            elif think and req.get("force_think") and prompt.endswith("<|turn>model\n"): prompt+="<|channel>thought\n"
        except Exception as e: return s.send(400,{"error":{"message":"chat template: %s"%str(e)[:300]}})
        ids=TOK.encode(prompt); maxgen=int(req.get("max_tokens") or req.get("max_completion_tokens") or MAXGEN)
        if req.get("llmasm_cad") and TOPKN and not think:   # [CAD-V1]
            r=s._cad(req,prompt,ids,maxgen)
            if r is not None: return r
        if len(ids)>=CTX-64: return s.send(400,{"error":{"message":"prompt (%d tokens) exceeds the context (%d)"%(len(ids),CTX),"type":"exceed_context_size_error"}})
        maxgen=max(1,min(maxgen,MAXGEN,CTX-len(ids)-48)); t0=time.time()   # MAXGEN is also the ceiling: greedy output that runs to the limit is nearly always a loop
        # [THINK-BUDGET-V1] Greedy thinking can run away (a loop, or pages of re-deriving), and asking again gives the same
        # run. The thought gets THINK_MAX tokens; when they are used up or the engine stops a loop inside the thought, the
        # thought is closed (a loop is cut back to its first round) and the model goes on to the answer.
        opened=1 if prompt.rstrip("\n").endswith("<|channel>thought") else 0
        inthought=lambda g: opened+g.count(CHAT.CH)>g.count(CHAT.CH_END)
        HIST=0
        try:   # the fixed part of the prompt: the instructions and tools, before the first message of the conversation.
            # An agent that drops old tasks from its history comes back to exactly this point at the start of a new task.
            ms=req.get("messages") or []; lu=min((i for i,m in enumerate(ms) if m.get("role") not in ("system","developer")),default=-1)
            if lu>0:
                hp=TOK.encode(CHAT.t.render(messages=CHAT.prep(ms[:lu]),tools=req.get("tools") or None,add_generation_prompt=False,enable_thinking=True,bos_token="",eos_token=""))
                while HIST<min(len(hp),len(ids)) and hp[HIST]==ids[HIST]: HIST+=1
        except Exception: HIST=0
        SL=ENG.acquire(ids,maxgen)
        # [TWO-MODEL-V1] 13 Nov 2026, operator: run the fast 26B and the smart 31B side by side on one box and escalate.
        # Both engines pin their threads to the same 15 cores, so two working at once would each run at half speed or worse:
        # a box-wide lock lets one engine compute at a time (the other model waits, already loaded in RAM).
        GL=None
        if GEN_LOCK:
            import fcntl; GL=open(GEN_LOCK,"a+"); fcntl.flock(GL,fcntl.LOCK_EX)   # the slot is held from first token to last: a thought that is closed and continued cannot be interleaved
        try:
            tmax=int(req.get("think_max") or THINK_MAX)   # a request may set its own thought budget
            PARTS[threading.get_ident()]=dict(opened=opened,base=[],cur=[])   # [STREAM-V1]
            gen,tm=ENG.generate(SL,ids,min(maxgen,tmax) if (think or opened) else maxgen,CHAT.STOPS,HIST); parts=[tm]
            for _ in range(3):
                ended=bool(gen) and gen[-1] in CHAT.STOPS and not tm.get("loop")
                if ended or len(gen)>=maxgen-8: break
                if threading.get_ident() in CUTS: break
                if inthought(gen):
                    if tm.get("loop") and len(gen)>3*tm["loop"]: gen=gen[:len(gen)-3*tm["loop"]]
                    gen=gen+[CHAT.CH_END]; why=" (thought closed: %s)"%("it was repeating itself" if tm.get("loop") else "%d tokens used"%tmax)
                elif tm.get("loop"): break   # a loop in the answer itself: stop there
                else: why=""
                _pp=PARTS.get(threading.get_ident())
                if _pp is not None: _pp["base"]=list(gen); _pp["cur"]=[]
                g2,tm=ENG.generate(SL,ids+gen,max(1,maxgen-len(gen)),CHAT.STOPS); gen=gen+g2; tm=dict(tm,note=why+tm["note"]); parts.append(tm)
            tm=dict(parts[-1],cache_n=parts[0]["cache_n"],prompt_n=parts[0]["prompt_n"],prompt_ms=parts[0]["prompt_ms"],predicted_n=len(gen),
                    predicted_ms=sum(x["predicted_ms"] for x in parts)+sum(x["prompt_ms"] for x in parts[1:]),note="".join(x["note"] for x in parts),
                    draft_accepted=sum(x["draft_accepted"] for x in parts),draft_tried=sum(x["draft_tried"] for x in parts))
            ENG.kv_snap(SL,ids,HIST)   # [KVLIB-V1] keep this prompt's finished math for later
        except Exception as e: return s.send(500,{"error":{"message":repr(e)[:300]}})
        finally:
            ENG.release(SL)
            if GL: GL.close()   # [TWO-MODEL-V1] closing the file releases the lock
        stopped=bool(gen) and gen[-1] in CHAT.STOPS
        content,reasoning,calls=CHAT.parse(([CHAT.CH] if prompt.rstrip("\n").endswith("<|channel>thought") else [])+gen)   # after a tool result the template opens the thought itself
        msg={"role":"assistant","content":content}
        if reasoning: msg["reasoning_content"]=reasoning
        if calls: msg["tool_calls"]=calls
        fin="tool_calls" if calls else ("stop" if stopped else "length")
        print("req: slot %d cached %d, prompt %d tok %.1f t/s, gen %d tok %.1f t/s, drafts %d/%d, %s%s %s"%(tm.get("slot",0),tm["cache_n"],tm["prompt_n"],tm["prompt_n"]/max(1e-9,tm["prompt_ms"]/1e3),tm["predicted_n"],tm["predicted_n"]/max(1e-9,tm["predicted_ms"]/1e3),tm["draft_accepted"],tm["draft_tried"],fin,tm["note"],tm["copy"]),file=sys.stderr,flush=True)
        body={"id":"chatcmpl-"+uuid.uuid4().hex[:24],"object":"chat.completion","created":int(t0),"model":NAME,"choices":[{"index":0,"message":msg,"finish_reason":fin}],
              "usage":{"prompt_tokens":len(ids),"completion_tokens":len(gen),"total_tokens":len(ids)+len(gen)},"timings":tm}
        if threading.get_ident() in CUTS: CUTS.discard(threading.get_ident()); body["llmasm_cut"]=True; body["choices"][0]["finish_reason"]="length"
        if not req.get("stream"): return s.send(200,body)
        d=dict(msg); ch=dict(body,object="chat.completion.chunk",choices=[{"index":0,"delta":d,"finish_reason":fin}])   # whole answer as one chunk
        if calls: d["tool_calls"]=[dict(c,index=i) for i,c in enumerate(calls)]
        b=("data: "+json.dumps(ch)+"\n\ndata: [DONE]\n\n").encode(); s.send_response(200); s.send_header("Content-Type","text/event-stream"); s.send_header("Content-Length",str(len(b))); s.end_headers(); s.wfile.write(b)
def _cad_pick(W,WO,alpha,beta):
    if not W: return None
    M=max(v for _,v in W); cut=M+math.log(beta); wo=dict(WO); floor=min(wo.values()) if wo else 0.0
    best=None; bs=-1e30
    for t,v in W:
        if v<cut: continue
        sc=(1+alpha)*v-alpha*wo.get(t,floor)
        if sc>bs: bs=sc; best=t
    return best
def _cad_method(s,req,prompt,ids,maxgen):
    c=req["llmasm_cad"]; alpha=float(c.get("alpha",0.5)); beta=float(c.get("beta",0.1))
    p2=CHAT.render(c.get("messages") or [],req.get("tools"),True if THINK_STABLE else False)
    if p2.endswith("<|turn>model\n"): p2+="<|channel>thought\n<channel|>"
    ids2=TOK.encode(p2); kw,kwo=0,ENG.nslot-1; maxgen=min(maxgen,1024)
    if len(ids2)+maxgen>SIDE_CTX-96: print("cad: the prompt without notes (%d tokens) does not fit the small slot: normal decoding"%len(ids2),file=sys.stderr,flush=True); return None
    with ENG.cv:
        while ENG.busy[kw] or ENG.busy[kwo]: ENG.cv.wait(1.0)
        ENG.busy[kw]=ENG.busy[kwo]=True; ENG.used[kw]=ENG.used[kwo]=time.time()
    t0=time.time(); out=[]; tid=threading.get_ident(); pr=[0,0.0]; diff=0
    try:
        for _ in range(maxgen):
            g1,t1=ENG.generate(kw,ids+out,1,CHAT.STOPS); W=TOPKS.pop(tid,None)
            g2,t2=ENG.generate(kwo,ids2+out,1,CHAT.STOPS); WO=TOPKS.pop(tid,None)
            if not W or g1 is None: break
            for t in (t1,t2): pr[0]+=t.get("prompt_n",0); pr[1]+=t.get("prompt_ms",0.0)
            y=_cad_pick(W,WO or [],alpha,beta)
            if y is None: break
            diff+=y!=W[0][0]; out.append(y)
            if y in CHAT.STOPS: break
    finally:
        ENG.release(kw); ENG.release(kwo)
    ms=(time.time()-t0)*1e3
    stopped=bool(out) and out[-1] in CHAT.STOPS
    content,reasoning,calls=CHAT.parse(([CHAT.CH] if prompt.rstrip("\n").endswith("<|channel>thought") else [])+out)
    msg={"role":"assistant","content":content}
    if reasoning: msg["reasoning_content"]=reasoning
    if calls: msg["tool_calls"]=calls
    fin="tool_calls" if calls else ("stop" if stopped else "length")
    tm={"cache_n":0,"prompt_n":pr[0],"prompt_ms":pr[1],"predicted_n":len(out),"predicted_ms":ms,"draft_accepted":0,"draft_tried":0,"note":" (cad: alpha %.2f beta %.2f, %d of %d tokens differ from plain greedy)"%(alpha,beta,diff,len(out)),"loop":0,"slot":kw,"copy":""}
    print("cad: %d tokens in %.1fs, %d differ from plain greedy; prompt with notes %d, without %d"%(len(out),ms/1e3,diff,len(ids),len(ids2)),file=sys.stderr,flush=True)
    body={"id":"chatcmpl-"+uuid.uuid4().hex[:24],"object":"chat.completion","created":int(t0),"model":NAME,"choices":[{"index":0,"message":msg,"finish_reason":fin}],
          "usage":{"prompt_tokens":len(ids),"completion_tokens":len(out),"total_tokens":len(ids)+len(out)},"timings":tm}
    return s.send(200,body)
H._cad=_cad_method
if __name__=="__main__":
    TOK=Tok(); CHAT=Chat(TOK); ENG=Engine(); print("tokenizer ready; engine loading",file=sys.stderr,flush=True)
    ThreadingHTTPServer(("127.0.0.1",PORT),H).serve_forever()
