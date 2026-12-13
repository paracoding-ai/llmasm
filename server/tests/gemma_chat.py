import json,urllib.request,time,sys
def ask(body):
    t=time.time(); r=urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:18300/v1/chat/completions",json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=900); j=json.load(r)
    m=j["choices"][0]["message"]; tm=j["timings"]; print("--- %.1fs | cached %d read %d (%.0f t/s) wrote %d (%.1f t/s) %s"%(time.time()-t,tm["cache_n"],tm["prompt_n"],tm["prompt_n"]/max(1e-9,tm["prompt_ms"]/1e3),tm["predicted_n"],tm["predicted_n"]/max(1e-9,tm["predicted_ms"]/1e3),j["choices"][0]["finish_reason"]))
    if m.get("reasoning_content"): print("THINK:",m["reasoning_content"][:300].replace("\n"," "))
    print("ANSWER:",m["content"][:700]); 
    if m.get("tool_calls"): print("CALLS:",json.dumps(m["tool_calls"])[:400])
    return m
ms=[{"role":"user","content":"A function reads a file with open(path).read() inside a loop over 10,000 paths and never closes the handles. In three short sentences: what is wrong and what is the fix?"}]
m=ask({"messages":ms,"max_tokens":600}); ms.append({"role":"assistant","content":m["content"]}); ms.append({"role":"user","content":"Now show the fixed loop in Python, code only."})
ask({"messages":ms,"max_tokens":600})
ask({"messages":[{"role":"user","content":"What is 17*23? Answer with the number only."}],"enable_thinking":False,"max_tokens":50})
tools=[{"type":"function","function":{"name":"read_source","description":"Read lines of a source file in the repository","parameters":{"type":"object","properties":{"path":{"type":"string"},"line_start":{"type":"integer"},"line_end":{"type":"integer"}},"required":["path"]}}}]
tm=[{"role":"user","content":"Look at lines 20 to 60 of image/gateway.py and tell me what they do."}]
m=ask({"messages":tm,"tools":tools,"max_tokens":600})
if m.get("tool_calls"):
    tm.append({"role":"assistant","content":m["content"],"tool_calls":m["tool_calls"]}); tm.append({"role":"tool","tool_call_id":m["tool_calls"][0]["id"],"name":"read_source","content":"20: def fit(msgs,limit):\n21:     # drop the oldest tool results until the prompt fits\n22:     while count(msgs)>limit: msgs.pop(1)\n23:     return msgs"})
    ask({"messages":tm,"tools":tools,"max_tokens":600})
