import json,urllib.request,time,sys,subprocess,os
code=open("/opt/llmasm/repo/image/envcard.py").read()[:5000]
P=[("edit a file (no thinking)",{"messages":[{"role":"user","content":"Here is a Python file:\n\n```python\n"+code+"\n```\n\nRename the function `card` to `environment_card` everywhere and return the complete file in one code block, nothing else."}],"enable_thinking":False,"max_tokens":2500}),
   ("edit a file (thinking)",{"messages":[{"role":"user","content":"Here is a Python file:\n\n```python\n"+code+"\n```\n\nAdd a module-level constant VERSION = 2 right after the imports and return the complete file in one code block, nothing else."}],"max_tokens":3000}),
   ("plain question",{"messages":[{"role":"user","content":"A function reads a file with open(path).read() inside a loop over 10,000 paths and never closes the handles. In three short sentences: what is wrong and what is the fix?"}],"max_tokens":600}),
   ("tool call",{"messages":[{"role":"user","content":"Read lines 100 to 180 of /opt/llmasm/repo/image/gateway.py, then lines 1 to 40 of /opt/llmasm/repo/image/envcard.py."}],"tools":[{"type":"function","function":{"name":"read_source","description":"Read lines of a source file","parameters":{"type":"object","properties":{"path":{"type":"string"},"line_start":{"type":"integer"},"line_end":{"type":"integer"}},"required":["path"]}}}],"max_tokens":400})]
res={}
for label,env in [("copy min %s"%x,{"LKMIN":x}) for x in os.environ.get("MINS","").split(",") if x] or (("copy drafts on",{}),("copy drafts off",{"NOCOPY":"1"})):
    sp=subprocess.Popen(["python3","/opt/llmasm/repo/gemma/server.py"],env=dict(os.environ,**env),stdout=subprocess.DEVNULL,stderr=open("/root/bench/copysrv.log","a"))
    for i in range(90):
        try:
            if b"ok" in urllib.request.urlopen("http://127.0.0.1:18300/health",timeout=2).read(): break
        except Exception: time.sleep(2)
    for name,body in P:
        r=json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18300/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=1800)); m=r["choices"][0]["message"]; tm=r["timings"]
        res[(label,name)]=json.dumps(m,sort_keys=True) if not m.get("tool_calls") else json.dumps([c["function"] for c in m["tool_calls"]])+(m.get("content") or "")
        print("%-16s | %-26s | wrote %4d tokens at %5.1f tok/s (%.1fs) | %s"%(label,name,tm["predicted_n"],tm["predicted_n"]/max(1e-9,tm["predicted_ms"]/1e3),tm["predicted_ms"]/1e3,tm.get("copy","")),flush=True)
    sp.terminate(); sp.wait(); time.sleep(3)
ks=sorted({k[0] for k in res})
for name,_ in P: print("same output in all runs:",name,len({res[(k,name)] for k in ks})==1)
