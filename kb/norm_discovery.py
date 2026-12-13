# Every Google REST API from the Discovery service -> one doc per API, per method, per schema.
import json,sys,gzip,urllib.request,concurrent.futures as cf
OUT=sys.argv[1]
def get(u):
    for _ in range(3):
        try: return json.loads(urllib.request.urlopen(u,timeout=60).read())
        except Exception: pass
    return None
apis=get("https://discovery.googleapis.com/discovery/v1/apis")["items"]
def docs_for(a):
    d=get(a["discoveryRestUrl"]); out=[]
    if not d: return out
    base="%s %s"%(d.get("name"),d.get("version")); link=d.get("documentationLink","")
    out.append(dict(id="disc:%s:%s"%(d["name"],d["version"]),source="gcp/api",title="%s API (%s)"%(d.get("title",d["name"]),d["version"]),url=link,
        text="%s\n%s\nroot: %s%s\nscopes: %s"%(d.get("title"),d.get("description",""),d.get("rootUrl",""),d.get("servicePath",""),", ".join((d.get("auth",{}).get("oauth2",{}).get("scopes") or {}).keys()))))
    root=d.get("rootUrl","")+d.get("servicePath","")   # method paths are relative to servicePath (older APIs such as groupssettings have one)
    def method(m):
                ps="\n".join("  %s (%s%s, %s): %s"%(pn,p.get("type"),", required" if p.get("required") else "",p.get("location"),p.get("description","").replace("\n"," ")) for pn,p in (m.get("parameters") or {}).items())
                out.append(dict(id="disc:%s:%s:%s"%(d["name"],d["version"],m.get("id")),source="gcp/api",title="%s %s"%(m.get("id"),m.get("httpMethod")),url=link,
                  text="%s %s\n%s %s%s\nrequest: %s\nresponse: %s\n%s\nparameters:\n%s\nscopes: %s"%(m.get("id"),base,m.get("httpMethod"),root,m.get("flatPath") or m.get("path"),
                       (m.get("request") or {}).get("$ref","") or "none",(m.get("response") or {}).get("$ref","") or "none",m.get("description",""),ps,", ".join(m.get("scopes",[])))))   # request/response right under the URL: they must survive any truncation
    def walk(res):
        for rn,r in (res or {}).items():
            for m in (r.get("methods") or {}).values(): method(m)
            walk(r.get("resources"))
    for m in (d.get("methods") or {}).values(): method(m)   # methods at the API root
    walk(d.get("resources"))
    for sn,s in (d.get("schemas") or {}).items():
        props="\n".join("  %s (%s%s): %s"%(pn,p.get("type") or p.get("$ref"),"[]" if p.get("type")=="array" else "",p.get("description","").replace("\n"," ")) for pn,p in (s.get("properties") or {}).items())
        out.append(dict(id="disc:%s:%s:schema:%s"%(d["name"],d["version"],sn),source="gcp/api",title="%s %s schema"%(base,sn),url=link,text="%s (%s)\n%s\nfields:\n%s"%(sn,base,s.get("description",""),props)))
    return out
n=0
with gzip.open(OUT,"wt") as f, cf.ThreadPoolExecutor(16) as ex:
    for docs in ex.map(docs_for,apis):
        for x in docs: f.write(json.dumps(x)+"\n"); n+=1
print("discovery apis",len(apis),"docs",n)
