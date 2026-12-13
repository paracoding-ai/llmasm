# Compare our prompt rendering + tokenisation with the reference server's (llama-server on :8080 /apply-template, /tokenize).
#   LLMASM_BUILD=/root/llmasm/build python3 oss/template_check.py
import json,sys,os,urllib.request
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,"/opt/llmasm/repo/image"); import server as S, tools as T
def post(p,b): return json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8080"+p,json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=120).read())
tok=S.Tok(); chat=S.Chat(tok)
call=[{"id":"call_1","type":"function","function":{"name":"run_code","arguments":json.dumps({"language":"python","code":"print(2+2)"})}}]
convs=[
 ("user only",[{"role":"user","content":"Hello there"}],None),
 ("system+user",[{"role":"system","content":"You are terse."},{"role":"user","content":"What is 2+2?"}],None),
 ("tools",[{"role":"system","content":"Use tools."},{"role":"user","content":"Compute 2+2 with code."}],T.TOOLS),
 ("tool round trip",[{"role":"system","content":"Use tools."},{"role":"user","content":"Compute 2+2 with code."},
    {"role":"assistant","content":"","reasoning_content":"I should run it.","tool_calls":call},{"role":"tool","tool_call_id":"call_1","content":"build ok\nrun 1: exit 0\n4\n"}],T.TOOLS),
 ("two rounds + nudge",[{"role":"user","content":"Compute 2+2 with code."},
    {"role":"assistant","content":"","reasoning_content":"run it","tool_calls":call},{"role":"tool","tool_call_id":"call_1","content":"4"},
    {"role":"assistant","content":"The answer is 4.","reasoning_content":"done"},{"role":"user","content":"Now 3+3: unicode é中 \"quotes\" and\ttabs."}],T.TOOLS)]
bad=0
for name,ms,tools in convs:
    for eff in ("low","medium","high"):
        body=dict(messages=ms,chat_template_kwargs={"reasoning_effort":eff});
        if tools: body["tools"]=tools
        ref=post("/apply-template",body)["prompt"]; mine=chat.render(ms,tools,eff)
        if ref!=mine:
            bad+=1; i=0
            while i<min(len(ref),len(mine)) and ref[i]==mine[i]: i+=1
            print("DIFF %-20s %-6s at char %d\n   ref : %r\n   mine: %r"%(name,eff,i,ref[max(0,i-80):i+160],mine[max(0,i-80):i+160]))
        else:
            rt=post("/tokenize",{"content":ref,"add_special":True,"parse_special":True})["tokens"]; mt=tok.encode(mine)
            print("same %-20s %-6s %5d chars, tokens %s"%(name,eff,len(ref),"identical (%d)"%len(rt) if rt==mt else "DIFFER")); bad+=rt!=mt
print("TEMPLATE CHECK:", "all identical" if not bad else "%d differences"%bad)
