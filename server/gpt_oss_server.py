#!/usr/bin/env python3
# oss/server.py -- OpenAI-compatible chat endpoint (127.0.0.1:8080) backed by our engine (engine_oss). Drop-in for the reference server
# behind the llmasm gateway: renders the model's own chat template (harmony), keeps the KV cache across requests (only the
# changed tail of the prompt is re-evaluated), parses analysis / final / tool-call channels back into an OpenAI message.
import json,os,re,subprocess,sys,threading,time,uuid,random,datetime,hashlib,signal,select,socket
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import jinja2,jinja2.sandbox
MODEL=os.environ.get("LLMASM_MODEL","/var/lib/llmasm/models/current.gguf"); BUILD=os.environ.get("LLMASM_BUILD","/opt/llmasm/repo/build")
PORT=int(os.environ.get("PORT","8080")); CTX=int(os.environ.get("LLMASM_CTX","65536"))
# threads: all vCPUs up to 32; one per physical core on bigger shapes (measured: 72 vs 67 t/s on c4-standard-96)
def _cores():   # one thread per real core: on these Xeons a second thread on the same core makes reading and writing slower
    n=os.cpu_count() or 8; seen=set()   # (12 Nov 2026, 32 CPUs = 16 cores: 120B reads 544 tok/s with 16 threads, 460 with 32; Gemma 173 vs 135)
    try:
        for c in range(n):
            k=tuple(open("/sys/devices/system/cpu/cpu%d/topology/%s"%(c,f)).read().strip() for f in ("physical_package_id","core_id"))
            if k in seen: break   # the engine pins thread i to CPU i, so only the leading run of distinct cores counts
            seen.add(k)
    except Exception: return n
    return len(seen) if len(seen)>=4 else n
NT=os.environ.get("LLMASM_THREADS") or str(max(8,_cores()//8*8))
TOPK=int(os.environ.get("LLMASM_TOP_K","40")); MINP=float(os.environ.get("LLMASM_MIN_P","0.05"))   # same sampler defaults as the reference server

SNAPS=int(os.environ.get("LLMASM_SNAPS","6")); SNAP_MIN=int(os.environ.get("LLMASM_SNAP_MIN","2000")); SNAP_TOK=int(os.environ.get("LLMASM_SNAP_TOK","150000"))   # parked conversations: how many, smallest worth parking, total tokens (74 KB each)
# Prompt snapshots on disk. A harness sends the same long beginning with every request (system prompt + tool list: 15,000
# tokens, two minutes to read on the 120b model). The VM powers off when idle, so without this every wake-up pays for that
# prompt again; with it the state of a long prompt is written to disk once and loaded back in about a second.
SNAPDIR=os.environ.get("LLMASM_SNAPDIR","/var/lib/llmasm/snap"); DISK_MIN=int(os.environ.get("LLMASM_DISK_MIN","4000")); DISK_SNAPS=int(os.environ.get("LLMASM_DISK_SNAPS","4"))
FMT="k2"   # snapshot file format (k2: K stored 16 positions at a time); files of another format are deleted at start
TAG=re.sub(r"\W","",os.path.basename(os.path.realpath(MODEL)))[:40]+FMT   # snapshots belong to one model and one format
class Tok:
    def __init__(s):
        s.p=subprocess.Popen([BUILD+"/oss_tok",MODEL],stdin=subprocess.PIPE,stdout=subprocess.PIPE); assert s.p.stdout.readline().startswith(b"READY")
        s.p.stdin.write(b"V\n"); s.p.stdin.flush(); s.lock=threading.Lock(); s.pieces=[]
        n=201088
        for _ in range(n): s.pieces.append(bytes.fromhex(s.p.stdout.readline().strip().decode()))
        s.p.stdin.write(b"C\n"); s.p.stdin.flush(); nb=int(s.p.stdout.readline()); s.template=s.p.stdout.read(nb).decode()
    def encode(s,text,special=True):
        b=text.encode()
        with s.lock:
            s.p.stdin.write(b"E 1 %d %d\n"%(1 if special else 0,len(b))+b); s.p.stdin.flush(); r=s.p.stdout.readline().split()
        return [int(x) for x in r[1:]]
    def decode(s,ids): return b"".join(s.pieces[i] for i in ids).decode("utf-8","replace")

def _tojson(x,ensure_ascii=False,indent=None,separators=None,sort_keys=False): return json.dumps(x,ensure_ascii=ensure_ascii,indent=indent,separators=separators,sort_keys=sort_keys)
def _raise(m): raise jinja2.exceptions.TemplateError(m)
class Chat:
    def __init__(s,tok):
        env=jinja2.sandbox.ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True); env.filters["tojson"]=_tojson
        env.globals["raise_exception"]=_raise; env.globals["strftime_now"]=lambda f: datetime.datetime.now().strftime(f)
        s.t=env.from_string(tok.template); s.tok=tok
        ids=lambda x: tok.encode(x)[0]
        s.START,s.END,s.MESSAGE,s.CHANNEL,s.CALL,s.RETURN=[ids(x) for x in ("<|start|>","<|end|>","<|message|>","<|channel|>","<|call|>","<|return|>")]
    def render(s,messages,tools=None,reasoning_effort="medium",**kw):
        ms=[]
        for m in messages:
            m=dict(m)
            if m.get("reasoning_content") and m.get("tool_calls"): m["thinking"]=m["reasoning_content"]   # as the reference does for this template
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
        return s.t.render(messages=ms,tools=tools or None,add_generation_prompt=True,reasoning_effort=reasoning_effort,bos_token="",eos_token="",**kw)
    def _hdr(s,ids):   # a header with its special tokens kept as visible separators (they decode to nothing)
        return "".join(" <|channel|>" if t==s.CHANNEL else " " if t>=199998 else s.tok.decode([t]) for t in ids)
    def parse(s,ids):
        msgs=[]; hdr=[]; body=[]; inb=False
        for t in ids:
            if t==s.MESSAGE and not inb: inb=True
            elif t in (s.END,s.CALL,s.RETURN) or t==199999: msgs.append((s._hdr(hdr),s.tok.decode(body),t)); hdr=[]; body=[]; inb=False
            elif t==s.START and not inb: hdr=[]
            elif inb: body.append(t)
            else: hdr.append(t)
        if hdr or body: msgs.append((s._hdr(hdr),s.tok.decode(body),None))
        content=""; reasoning=""; calls=[]
        for h,b,end in msgs:
            ch=re.search(r"<\|channel\|>\s*(\w+)",h); ch=ch.group(1) if ch else ""; to=re.search(r"to=([\w.\-]+)",h)
            if to and to.group(1) not in ("assistant","user"):
                name=to.group(1); name=name[10:] if name.startswith("functions.") else name
                calls.append({"id":"call_"+uuid.uuid4().hex[:24],"type":"function","function":{"name":name,"arguments":b.strip()}})
            elif ch=="analysis": reasoning+=b
            else: content+=b
        return content,reasoning,calls

class Engine:
    cancelled=False
    def __init__(s):
        s.p=None; s.ready=False; s.lock=threading.RLock(); s.cache=[]; s.snaps={}; s.note=""; threading.Thread(target=s.start,daemon=True).start()
    def start(s):
        try: s._start()
        except Exception as e: print("engine failed to start:",repr(e),file=sys.stderr,flush=True); os._exit(1)
    def _start(s):
        s.p=subprocess.Popen([BUILD+"/"+os.environ.get("LLMASM_ENGINE","engine_oss"),MODEL,NT],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,env=dict(os.environ,MAXP=str(CTX)))
        l=s.p.stdout.readline()
        if l.strip()!="READY": print("engine failed to start:",l,file=sys.stderr,flush=True); os._exit(1)
        s._disk_index(); s.ready=True; print("engine ready",file=sys.stderr,flush=True)
    def _disk_index(s):
        s.disk={}
        if not SNAPDIR: return
        try:
            os.makedirs(SNAPDIR,exist_ok=True)
            for f in os.listdir(SNAPDIR):
                if (FMT+"-") not in f or f.endswith(".tmp"):
                    try: os.remove(os.path.join(SNAPDIR,f))
                    except OSError: pass
            for f in os.listdir(SNAPDIR):
                kv=os.path.join(SNAPDIR,f[:-5]+".kv")
                if f.startswith(TAG+"-") and f.endswith(".json") and os.path.exists(kv): s.disk[kv]=json.load(open(os.path.join(SNAPDIR,f)))
            if s.disk: print("prompt snapshots on disk: %s tokens"%", ".join(str(len(t)) for t in s.disk.values()),file=sys.stderr,flush=True)
        except Exception as e: print("prompt snapshots unavailable:",repr(e),file=sys.stderr,flush=True)
    def persist(s):   # before the machine powers off: the live conversation goes to disk too, so the next start resumes it instead of re-reading it
        with s.lock:
            if s.ready and len(s.cache)>=DISK_MIN: s._disk_save(list(s.cache),0.999)
    def _disk_save(s,prompt,cover=0.9):
        if not SNAPDIR or len(prompt)<DISK_MIN or any(s._common(t,prompt)>=cover*len(prompt) for t in s.disk.values()): return
        try:
            name=os.path.join(SNAPDIR,"%s-%s"%(TAG,hashlib.sha1(" ".join(map(str,prompt)).encode()).hexdigest()[:16])); t0=time.time()
            s._cmd("P %s.kv.tmp %d"%(name,len(prompt))); os.replace(name+".kv.tmp",name+".kv"); json.dump(prompt,open(name+".json","w")); s.disk[name+".kv"]=list(prompt)
            gone=[k for k,t in s.disk.items() if k!=name+".kv" and len(t)<len(prompt) and s._common(t,prompt)==len(t)]   # shorter snapshots this one fully contains
            for old in gone+[k for k in sorted(s.disk,key=os.path.getmtime)[:-DISK_SNAPS] if k not in gone]:   # ... and keep the newest few
                s.disk.pop(old)
                for x in (old,old[:-3]+".json"):
                    try: os.remove(x)
                    except OSError: pass
            print("prompt snapshot written to disk: %d tokens, %.1fs"%(len(prompt),time.time()-t0),file=sys.stderr,flush=True)
        except Exception as e: print("prompt snapshot not written:",repr(e),file=sys.stderr,flush=True)
    # Conversation snapshots. The engine holds one live conversation; when a request belongs to a different one (another chat,
    # another strain, a second loop) the live state would be thrown away and tens of thousands of tokens re-read. Instead the
    # live state is parked in RAM (about 74 KB per token) and brought back when that conversation returns.
    def _cmd(s,line):
        s.p.stdin.write(line+"\n"); s.p.stdin.flush(); l=s.p.stdout.readline().split()
        if not l: print("engine died",file=sys.stderr,flush=True); os._exit(1)
        if l[0]=="E": raise RuntimeError(" ".join(l))
        return l
    @staticmethod
    def _common(a,b):
        n=min(len(a),len(b)); i=0
        while i<n and a[i]==b[i]: i+=1
        return i
    def _park(s,protect=None):   # protect: a snapshot about to be restored - never overwrite or evict it
        if len(s.cache)<SNAP_MIN: return
        sid=None
        for k,sn in s.snaps.items():
            if s._common(sn["tok"],s.cache)>=0.8*len(sn["tok"]): sid=k; break   # the same conversation, grown: replace it
        if sid is not None and sid==protect: return   # the live state is that snapshot's own continuation
        if sid is None:
            free=[k for k in range(SNAPS) if k not in s.snaps]; old=[k for k in s.snaps if k!=protect]
            if not free and not old: return
            sid=free[0] if free else min(old,key=lambda k:s.snaps[k]["t"])
        s.snaps.pop(sid,None)
        while [k for k in s.snaps if k!=protect] and sum(len(x["tok"]) for x in s.snaps.values())+len(s.cache)>SNAP_TOK:
            old=min([k for k in s.snaps if k!=protect],key=lambda k:s.snaps[k]["t"]); s._cmd("F %d 0"%old); s.snaps.pop(old)
        if sum(len(x["tok"]) for x in s.snaps.values())+len(s.cache)>SNAP_TOK: return
        try: s._cmd("W %d %d"%(sid,len(s.cache))); s.snaps[sid]=dict(tok=list(s.cache),t=time.time())
        except RuntimeError as e: print("snapshot not saved:",e,file=sys.stderr,flush=True)
    def generate(s,*a,**k):
        """[TWO-MODEL-V1] one engine computes at a time on this box: the Gemma engines take the same lock"""
        gl=os.environ.get("GEMMA_GEN_LOCK","/run/llmasm-gen.lock")
        if not gl: return s._generate(*a,**k)
        import fcntl
        with open(gl,"a+") as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            return s._generate(*a,**k)
    def _generate(s,prompt,maxgen,temp,top_p,top_k,min_p,seed,gone=None):
        with s.lock:
            keep=min(s._common(s.cache,prompt),len(prompt)-1); note=""
            if SNAPS:
                best,bc=None,0
                for k,sn in s.snaps.items():
                    c=s._common(sn["tok"],prompt)
                    if c>bc: best,bc=k,c
                diverged=keep<0.7*len(s.cache)   # most of the live state is not part of this prompt: a different conversation
                if best is not None and bc>keep+256:
                    if diverged: s._park(protect=best)
                    s._cmd("R %d 0"%best); s.cache=list(s.snaps[best]["tok"]); s.snaps[best]["t"]=time.time(); keep=min(s._common(s.cache,prompt),len(prompt)-1)   # recomputed from what was actually loaded; note=" (restored snapshot %d)"%best
                elif diverged: s._park(); note=" (parked previous conversation)"
            if s.disk and len(prompt)>=DISK_MIN:
                dbest,dc=None,0
                for pth,tk in s.disk.items():
                    c=s._common(tk,prompt)
                    if c>dc: dbest,dc=pth,c
                if dbest and dc>keep+1000:   # the disk holds far more of this prompt than memory does (after a restart: everything)
                    try:
                        t1=time.time(); s._cmd("L %s"%dbest); s.cache=list(s.disk[dbest]); keep=min(s._common(s.cache,prompt),len(prompt)-1); os.utime(dbest); note+=" (prompt snapshot from disk: %d tokens in %.1fs)"%(keep,time.time()-t1)
                    except Exception as e: s.cache=[]; keep=0; print("prompt snapshot not loaded:",repr(e),file=sys.stderr,flush=True)
            s.note=note
            new=prompt[keep:]; s.p.stdin.write("G %d %d %g %g %d %g %d 0 %d %s\n"%(keep,maxgen,temp,top_p,top_k,min_p,seed,len(new)," ".join(map(str,new)))); s.p.stdin.flush(); gen=[]
            while True:
                l=s.p.stdout.readline().split()
                if not l: print("engine died",file=sys.stderr,flush=True); os._exit(1)
                if l[0]=="T":
                    gen.append(int(l[1]))
                    if gone and len(gen)%16==0 and not s.cancelled and gone():   # [CANCEL-V1] the caller hung up: stop writing for no one
                        s.cancelled=True; s.p.send_signal(signal.SIGUSR1); print("caller gone after %d tokens: generation cancelled"%len(gen),file=sys.stderr,flush=True)
                elif l[0]=="E": raise RuntimeError(" ".join(l))
                elif l[0]=="D": break
            s.cancelled=False
            npos=int(l[1]); s.cache=(prompt+gen)[:npos]
            if len(new)>=2000 and npos>=len(prompt): s._disk_save(prompt)   # a long prompt was just read: keep its state for the next start
            return gen,dict(cache_n=keep,prompt_n=len(new),prompt_ms=float(l[4])*1e3,predicted_n=len(gen),predicted_ms=float(l[5])*1e3)

    # Several continuations of one conversation written in the same pass (engine job M). prompts: token lists that share a
    # beginning; the shared part is read (or reused from the cache) once, then every stream writes its own continuation.
    def multi(s,prompts,maxgen,temp,top_p,top_k,min_p,seed):
        with s.lock:
            P=min(len(x) for x in prompts)-1
            for x in prompts[1:]:
                i=0
                while i<P and x[i]==prompts[0][i]: i+=1
                P=i
            if P<1: raise RuntimeError("the parts share no beginning")
            R=max(len(x) for x in prompts)-P+maxgen+8
            if P+len(prompts)*R>=CTX-8: raise RuntimeError("parts do not fit the context (%d shared + %d x %d > %d)"%(P,len(prompts),R,CTX))
            _,tm0=s.generate(prompts[0][:P],0,temp,top_p,top_k,min_p,seed)   # the shared part, through the usual cache / snapshot logic
            s.p.stdin.write("M %d %d %d %g %g %d %g %d %d %s\n"%(P,R,maxgen,temp,top_p,top_k,min_p,seed,len(prompts)," ".join("%d %s"%(len(x)-P," ".join(map(str,x[P:]))) for x in prompts))); s.p.stdin.flush()
            out=[[] for _ in prompts]
            while True:
                l=s.p.stdout.readline().split()
                if not l: print("engine died",file=sys.stderr,flush=True); os._exit(1)
                if l[0]=="T": out[int(l[1])].append(int(l[2]))
                elif l[0]=="E": raise RuntimeError(" ".join(l))
                elif l[0]=="D": break
            s.cache=s.cache[:P]   # the engine keeps only the shared part
            return out,dict(shared_n=P,cache_n=tm0["cache_n"],shared_ms=tm0["prompt_ms"],open_ms=float(l[3])*1e3,predicted_n=sum(len(o) for o in out),predicted_ms=float(l[4])*1e3)

TOK=CHAT=ENG=None
class H(BaseHTTPRequestHandler):
    protocol_version="HTTP/1.1"
    def log_message(s,*a): pass
    def send(s,code,obj):
        b=json.dumps(obj).encode(); s.send_response(code); s.send_header("Content-Type","application/json"); s.send_header("Content-Length",str(len(b))); s.end_headers(); s.wfile.write(b)
    def do_GET(s):
        if s.path.startswith("/health"): return s.send(200,{"status":"ok"}) if ENG and ENG.ready else s.send(503,{"error":{"message":"Loading model","type":"unavailable_error","code":503}})
        if s.path.startswith("/v1/models"): return s.send(200,{"object":"list","data":[{"id":os.environ.get("PARACODING_MODEL","paracoding-gpt120b"),"object":"model","owned_by":"paracoding"}]})
        s.send(404,{"error":{"message":"not found"}})
    def do_POST(s):
        try: req=json.loads(s.rfile.read(int(s.headers.get("Content-Length") or 0)) or b"{}")
        except Exception: return s.send(400,{"error":{"message":"bad json"}})
        if s.path.startswith("/v1/persist"):
            if ENG: ENG.persist()
            return s.send(200,{"ok":True})
        if s.path.startswith("/tokenize"): return s.send(200,{"tokens":TOK.encode(req.get("content",""),req.get("parse_special",True))})
        kw=dict(req.get("chat_template_kwargs") or {}); eff=req.get("reasoning_effort") or kw.pop("reasoning_effort",None) or "medium"
        try: prompt=CHAT.render(req.get("messages",[]),req.get("tools"),eff,**kw)
        except Exception as e: return s.send(400,{"error":{"message":"template error: "+repr(e)[:300]}})
        if s.path.startswith("/apply-template"): return s.send(200,{"prompt":prompt})
        if s.path.startswith("/v1/multi"):   # {"messages": shared conversation, "branches": [[extra messages], ...]} -> one result per branch, written together
            if not (ENG and ENG.ready): return s.send(503,{"error":{"message":"Loading model","type":"unavailable_error","code":503}})
            try: prompts=[TOK.encode(CHAT.render(req.get("messages",[])+list(b),req.get("tools"),eff,**kw)) for b in req.get("branches",[])]
            except Exception as e: return s.send(400,{"error":{"message":"template error: "+repr(e)[:300]}})
            if not prompts or len(prompts)>64: return s.send(400,{"error":{"message":"1 to 64 branches"}})
            t0=time.time(); maxgen=int(req.get("max_tokens") or 2048)
            try: outs,tm=ENG.multi(prompts,maxgen,float(req.get("temperature",1.0)),float(req.get("top_p",1.0)),int(req.get("top_k",TOPK)),float(req.get("min_p",MINP)),int(req.get("seed") or random.getrandbits(31)))
            except Exception as e: return s.send(500,{"error":{"message":repr(e)[:300]}})
            res=[]
            for gen in outs:
                stopped=bool(gen) and gen[-1] in (CHAT.RETURN,CHAT.CALL,199999); content,reasoning,calls=CHAT.parse(gen); msg={"role":"assistant","content":content}
                if reasoning: msg["reasoning_content"]=reasoning
                if calls: msg["tool_calls"]=calls
                res.append({"message":msg,"finish_reason":"tool_calls" if calls else ("stop" if stopped else "length"),"completion_tokens":len(gen)})
            print("multi: %d streams, shared %d (cached %d), wrote %d tok at %.1f t/s in total"%(len(outs),tm["shared_n"],tm["cache_n"],tm["predicted_n"],tm["predicted_n"]/max(1e-9,tm["predicted_ms"]/1e3)),file=sys.stderr,flush=True)
            return s.send(200,{"results":res,"usage":{"prompt_tokens":tm["shared_n"]+sum(len(x)-tm["shared_n"] for x in prompts),"completion_tokens":tm["predicted_n"]},"timings":tm,"seconds":round(time.time()-t0,2)})
        if not s.path.startswith("/v1/chat/completions"): return s.send(404,{"error":{"message":"not found"}})
        if not (ENG and ENG.ready): return s.send(503,{"error":{"message":"Loading model","type":"unavailable_error","code":503}})
        ids=TOK.encode(prompt); maxgen=int(req.get("max_tokens") or req.get("max_completion_tokens") or 16384)
        if len(ids)>=CTX-16: return s.send(400,{"error":{"message":"prompt (%d tokens) exceeds the context (%d)"%(len(ids),CTX),"type":"exceed_context_size_error"}})
        maxgen=min(maxgen,CTX-len(ids)-8); t0=time.time()
        def gone():   # readable with nothing to read = the caller closed the connection
            try:
                r,_,_=select.select([s.connection],[],[],0)
                return bool(r) and s.connection.recv(1,socket.MSG_PEEK|socket.MSG_DONTWAIT)==b""
            except (BlockingIOError,InterruptedError): return False
            except Exception: return True
        try: gen,tm=ENG.generate(ids,maxgen,float(req.get("temperature",1.0)),float(req.get("top_p",1.0)),int(req.get("top_k",TOPK)),float(req.get("min_p",MINP)),int(req.get("seed") or random.getrandbits(31)),gone)
        except Exception as e: return s.send(500,{"error":{"message":repr(e)[:300]}})
        stopped=bool(gen) and gen[-1] in (CHAT.RETURN,CHAT.CALL,199999); content,reasoning,calls=CHAT.parse(gen)
        msg={"role":"assistant","content":content}
        if reasoning: msg["reasoning_content"]=reasoning
        if calls: msg["tool_calls"]=calls
        fin="tool_calls" if calls else ("stop" if stopped else "length")
        print("req: cached %d, prompt %d tok %.1f t/s, gen %d tok %.1f t/s, %s%s"%(tm["cache_n"],tm["prompt_n"],tm["prompt_n"]/max(1e-9,tm["prompt_ms"]/1e3),tm["predicted_n"],tm["predicted_n"]/max(1e-9,tm["predicted_ms"]/1e3),fin,ENG.note),file=sys.stderr,flush=True)
        s.send(200,{"id":"chatcmpl-"+uuid.uuid4().hex[:24],"object":"chat.completion","created":int(t0),"model":"gpt-oss-120b","choices":[{"index":0,"message":msg,"finish_reason":fin}],
                    "usage":{"prompt_tokens":len(ids),"completion_tokens":len(gen),"total_tokens":len(ids)+len(gen)},"timings":tm})
if __name__=="__main__":
    TOK=Tok(); CHAT=Chat(TOK); ENG=Engine(); print("tokenizer ready; engine loading",file=sys.stderr,flush=True)
    ThreadingHTTPServer(("127.0.0.1",PORT),H).serve_forever()
