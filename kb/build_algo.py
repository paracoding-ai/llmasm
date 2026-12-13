#!/usr/bin/env python3
# [ALGO-RACK-V1] 13 Nov 2026, operator: "add a large set of standard algorithms, write-ups and code to the knowledge base".
# Builds the algorithms rack from open-licensed collections (cloned shallow, read-only use, sources and licences kept on
# every document):
#   cp-algorithms   github.com/cp-algorithms/cp-algorithms      CC BY-SA 4.0  write-ups with proofs and C++ code (split by section)
#   TheAlgorithms   github.com/TheAlgorithms/Python             MIT           ~1,300 Python implementations with docstrings
#   PyRival         github.com/cheran-senthil/PyRival           Apache-2.0    competitive-programming library in Python (FFT, trees ...)
#   KACTL           github.com/kth-competitive-programming/kactl CC0          the KTH team notebook (C++), each with its description
# Output: OUTDIR/recipes.jsonl (full text for /doc), meta.jsonl + emb.npy (int8 MiniLM vectors for /similar), same format as the
# recipes rack. Run as root on vmcp:  python3 build_algo.py [OUTDIR]   (default /var/lib/llmasm/algo), then GET /reload_algo.
import os,sys,re,json,time,subprocess,glob,shutil
OUT=sys.argv[1] if len(sys.argv)>1 else "/var/lib/llmasm/algo"; SRC=os.environ.get("ALGO_SRC","/var/lib/llmasm/algo-src")
REPOS=[("cp-algorithms","https://github.com/cp-algorithms/cp-algorithms","CC BY-SA 4.0","https://cp-algorithms.com/",None),
       ("TheAlgorithms","https://github.com/TheAlgorithms/Python","MIT","https://github.com/TheAlgorithms/Python/blob/master/",None),
       ("PyRival","https://github.com/cheran-senthil/PyRival","Apache-2.0","https://github.com/cheran-senthil/PyRival/blob/master/",None),
       ("KACTL","https://github.com/kth-competitive-programming/kactl","CC0","https://github.com/kth-competitive-programming/kactl/blob/main/",None),
       # [ALGO-RACK-V2] 13 Nov 2026, operator: also Rosetta Code, Go (popular on GCP), TypeScript (MCP development) and assembly
       ("RosettaCode","https://github.com/acmeism/RosettaCodeData","GFDL 1.2","https://rosettacode.org/wiki/",None),
       ("TheAlgorithms-Go","https://github.com/TheAlgorithms/Go","MIT","https://github.com/TheAlgorithms/Go/blob/master/",None),
       ("TheAlgorithms-TypeScript","https://github.com/TheAlgorithms/TypeScript","MIT","https://github.com/TheAlgorithms/TypeScript/blob/master/",None),
       ("go.dev","https://github.com/golang/website","BSD-3-Clause / CC BY 4.0","https://go.dev/",["_content/doc","_content/ref"]),
       ("golang-samples","https://github.com/GoogleCloudPlatform/golang-samples","Apache-2.0","https://github.com/GoogleCloudPlatform/golang-samples/blob/main/",
        ["run","firestore","storage","pubsub","functions","eventarc","secretmanager","iam","bigquery","logging","tasks","spanner"]),
       ("python-docs-samples","https://github.com/GoogleCloudPlatform/python-docs-samples","Apache-2.0","https://github.com/GoogleCloudPlatform/python-docs-samples/blob/main/",
        ["run","firestore","storage","pubsub","functions","eventarc","secretmanager","iam","bigquery","logging","tasks"]),
       ("nodejs-docs-samples","https://github.com/GoogleCloudPlatform/nodejs-docs-samples","Apache-2.0","https://github.com/GoogleCloudPlatform/nodejs-docs-samples/blob/main/",
        ["run","functions","eventarc","secret-manager"]),
       ("mcp-typescript-sdk","https://github.com/modelcontextprotocol/typescript-sdk","MIT / Apache-2.0","https://github.com/modelcontextprotocol/typescript-sdk/blob/main/",None),
       ("mcp-servers","https://github.com/modelcontextprotocol/servers","MIT / Apache-2.0","https://github.com/modelcontextprotocol/servers/blob/main/",["src"]),
       ("mcp-spec","https://github.com/modelcontextprotocol/modelcontextprotocol","Apache-2.0 / CC BY 4.0","https://modelcontextprotocol.io/",["docs"]),
       ("typescript-handbook","https://github.com/microsoft/TypeScript-Website","CC BY 4.0","https://www.typescriptlang.org/docs/",["packages/documentation/copy/en"]),
       # [ALGO-RACK-V3] 13 Nov 2026, operator: Terraform (every Google provider resource, Google's own samples, the language) and Lean 4
       ("terraform-provider-google","https://github.com/hashicorp/terraform-provider-google","MPL-2.0","https://registry.terraform.io/providers/hashicorp/google/latest/docs/",["website/docs"]),
       ("terraform-docs-samples","https://github.com/terraform-google-modules/terraform-docs-samples","Apache-2.0","https://github.com/terraform-google-modules/terraform-docs-samples/blob/main/",None),
       ("opentofu-language","https://github.com/opentofu/opentofu","MPL-2.0","https://opentofu.org/docs/",["website/docs/language"]),
       ("lean-theorem-proving","https://github.com/leanprover/theorem_proving_in_lean4","Apache-2.0","https://lean-lang.org/theorem_proving_in_lean4/",None),
       ("lean-functional-programming","https://github.com/leanprover/functional_programming_in_lean","Apache-2.0","https://lean-lang.org/functional_programming_in_lean/",None),
       ("mathematics-in-lean","https://github.com/leanprover-community/mathematics_in_lean","Apache-2.0","https://leanprover-community.github.io/mathematics_in_lean/",None),
       ("lean4-doc","https://github.com/leanprover/lean4","Apache-2.0","https://lean-lang.org/doc/",["doc"])]
os.makedirs(SRC,exist_ok=True)
for name,url,lic,web,sparse in REPOS:
    d=os.path.join(SRC,name)
    if os.path.isdir(d): subprocess.run(["git","-C",d,"pull","-q","--ff-only"],capture_output=True); continue
    if sparse:
        subprocess.run(["git","clone","-q","--depth","1","--filter=blob:none","--sparse",url,d],check=True)
        subprocess.run(["git","-C",d,"sparse-checkout","set"]+sparse,check=True)
    else: subprocess.run(["git","clone","-q","--depth","1",url,d],check=True)
recs=[]; seen=set()
def add(src,lic,path,title,text,url):
    text=text.strip()
    if len(text)<200: return
    rid="algo:%s/%s"%(src,path)
    if rid in seen: return
    seen.add(rid); recs.append(dict(id=rid,source="algo/"+src,title=title[:200],url=url,date=time.strftime("%Y-%m-%d"),
                                    text=("[%s, %s] %s\n\n"%(src,lic,url))+text[:7000]))
def nice(p): return re.sub(r"[_-]+"," ",os.path.splitext(os.path.basename(p))[0]).strip()
# cp-algorithms: markdown articles, split at second-level headings so each piece fits
d=os.path.join(SRC,"cp-algorithms","src")
for f in sorted(glob.glob(d+"/**/*.md",recursive=True)):
    rel=os.path.relpath(f,d); t=open(f,errors="replace").read()
    m=re.search(r"^#\s+(.+)$",t,re.M); head=(m.group(1).strip() if m else nice(rel))
    parts=re.split(r"(?m)^(?=##\s)",t); url="https://cp-algorithms.com/"+rel[:-3]+".html"
    if len(parts)==1 or len(t)<6000: add("cp-algorithms","CC BY-SA 4.0",rel,"Algorithm: "+head,t,url); continue
    intro=parts[0]
    for i,p in enumerate(parts):
        sm=re.match(r"##\s+(.+)",p); sec=sm.group(1).strip() if sm else "overview"
        add("cp-algorithms","CC BY-SA 4.0","%s#%d"%(rel,i),"Algorithm: %s - %s"%(head,sec),(intro[:800]+"\n\n"+p) if i else p,url)
# TheAlgorithms/Python: one document per implementation
d=os.path.join(SRC,"TheAlgorithms")
for f in sorted(glob.glob(d+"/**/*.py",recursive=True)):
    rel=os.path.relpath(f,d)
    if "/test" in rel or rel.startswith("scripts/") or os.path.basename(f).startswith("__"): continue
    t=open(f,errors="replace").read(); cat=rel.split("/")[0].replace("_"," ")
    add("TheAlgorithms","MIT",rel,"Python implementation: %s (%s)"%(nice(rel),cat),"```python\n"+t+"\n```","https://github.com/TheAlgorithms/Python/blob/master/"+rel)
# PyRival: the library
d=os.path.join(SRC,"PyRival","pyrival")
for f in sorted(glob.glob(d+"/**/*.py",recursive=True)):
    rel=os.path.relpath(f,d)
    if os.path.basename(f).startswith("__"): continue
    t=open(f,errors="replace").read(); cat=rel.split("/")[0].replace("_"," ")
    add("PyRival","Apache-2.0",rel,"Competitive programming in Python: %s (%s)"%(nice(rel),cat),"```python\n"+t+"\n```","https://github.com/cheran-senthil/PyRival/blob/master/pyrival/"+rel)
# KACTL: C++ notebook entries with their header (description, time complexity)
d=os.path.join(SRC,"KACTL","content")
for f in sorted(glob.glob(d+"/**/*.h",recursive=True)):
    rel=os.path.relpath(f,d); t=open(f,errors="replace").read()
    add("KACTL","CC0",rel,"Algorithm (C++ notebook): %s (%s)"%(nice(rel),rel.split("/")[0]),"```cpp\n"+t+"\n```","https://github.com/kth-competitive-programming/kactl/blob/main/content/"+rel)
def md_split(src,lic,rel,head,t,url,prefix):
    parts=re.split(r"(?m)^(?=##\s)",t)
    if len(parts)==1 or len(t)<6000: add(src,lic,rel,prefix+head,t,url); return
    for i,p in enumerate(parts):
        sm=re.match(r"##\s+(.+)",p); sec=sm.group(1).strip() if sm else "overview"
        add(src,lic,"%s#%d"%(rel,i),"%s%s - %s"%(prefix,head,sec),(parts[0][:800]+"\n\n"+p) if i else p,url)
def html_text(t): t=re.sub(r"(?is)<(script|style).*?</\1>","",t); t=re.sub(r"(?i)<h2[^>]*>","\n## ",t); t=re.sub(r"<[^>]+>","",t); return re.sub(r"\n{3,}","\n\n",t)
def code_tree(src,lic,base,web,exts,prefix,skip=r"(_test\.go|\.test\.ts|\.spec\.ts|/test_[^/]*\.py|_test\.py|/tests?/|node_modules|/vendor/)"):
    for f in sorted(glob.glob(base+"/**/*",recursive=True)):
        rel=os.path.relpath(f,base)
        if not os.path.isfile(f) or re.search(skip,"/"+rel): continue
        ext=os.path.splitext(f)[1].lower()
        if ext not in exts: continue
        t=open(f,errors="replace").read(); url=web+rel
        if ext==".markdown":   # Terraform provider docs: an auto-generated comment block and front matter, then the page; name it after the resource
            t=re.sub(r"(?s)\A.*?^---\s*$.*?^---\s*$\n","",t,count=1,flags=re.M) if t.count("\n---")>=2 else t
            kind="data source" if "/d/" in "/"+rel else ("resource" if "/r/" in "/"+rel else "guide")
            base_=os.path.basename(rel).split(".")[0]; name=("google_"+base_) if kind!="guide" else nice(rel)
            md_split(src,lic,rel,"%s (%s)"%(name,kind),t,url+("r/" if kind=="resource" else "d/" if kind=="data source" else "guides/")+base_,prefix)
        elif ext in (".md",".mdx"):
            m=re.search(r"(?m)^#\s+(.+)$",t) or re.search(r"(?m)^title:\s*(.+)$",t); md_split(src,lic,rel,(m.group(1).strip() if m else nice(rel)),t,url,prefix)
        elif ext==".html":
            m=re.search(r'(?i)"Title"\s*:\s*"([^"]+)"|<title>([^<]+)',t); h=((m.group(1) or m.group(2)) if m else nice(rel)); md_split(src,lic,rel,h,html_text(t),url,prefix)
        elif ext==".lean" and len(t)>6500:   # book chapters written in Lean (Verso): split at headings or blank lines into ~6,000-char pieces
            pieces=[]; cur=""
            for para in re.split(r"\n(?=#+ )|\n\n",t):
                if len(cur)+len(para)>6000 and cur: pieces.append(cur); cur=""
                cur+=para+"\n\n"
            if cur.strip(): pieces.append(cur)
            for i,pc in enumerate(pieces):
                hm=re.search(r"(?m)^#+\s+(.+)$",pc); add(src,lic,"%s#%d"%(rel,i),"%s%s - %s"%(prefix,nice(rel),(hm.group(1).strip()[:80] if hm else "part %d"%(i+1))),"```lean\n"+pc+"\n```",url)
        else:
            lang={".go":"go",".py":"python",".ts":"typescript",".js":"javascript",".tf":"hcl",".lean":"lean"}.get(ext,"")
            add(src,lic,rel,"%s%s (%s)"%(prefix,nice(rel),os.path.dirname(rel) or "root"),"```%s\n%s\n```"%(lang,t),url)
code_tree("TheAlgorithms-Go","MIT",os.path.join(SRC,"TheAlgorithms-Go"),"https://github.com/TheAlgorithms/Go/blob/master/",{".go"},"Go implementation: ")
code_tree("TheAlgorithms-TypeScript","MIT",os.path.join(SRC,"TheAlgorithms-TypeScript"),"https://github.com/TheAlgorithms/TypeScript/blob/master/",{".ts"},"TypeScript implementation: ")
code_tree("go.dev","BSD-3-Clause / CC BY 4.0",os.path.join(SRC,"go.dev","_content"),"https://go.dev/",{".md",".html"},"Go documentation: ")
code_tree("golang-samples","Apache-2.0",os.path.join(SRC,"golang-samples"),"https://github.com/GoogleCloudPlatform/golang-samples/blob/main/",{".go",".md"},"Google Cloud sample (Go): ")
code_tree("python-docs-samples","Apache-2.0",os.path.join(SRC,"python-docs-samples"),"https://github.com/GoogleCloudPlatform/python-docs-samples/blob/main/",{".py",".md"},"Google Cloud sample (Python): ")
code_tree("nodejs-docs-samples","Apache-2.0",os.path.join(SRC,"nodejs-docs-samples"),"https://github.com/GoogleCloudPlatform/nodejs-docs-samples/blob/main/",{".js",".ts",".md"},"Google Cloud sample (Node.js): ")
code_tree("mcp-typescript-sdk","MIT / Apache-2.0",os.path.join(SRC,"mcp-typescript-sdk"),"https://github.com/modelcontextprotocol/typescript-sdk/blob/main/",{".ts",".md"},"MCP TypeScript SDK: ")
code_tree("mcp-servers","MIT / Apache-2.0",os.path.join(SRC,"mcp-servers"),"https://github.com/modelcontextprotocol/servers/blob/main/",{".ts",".py",".md"},"MCP reference server: ")
code_tree("mcp-spec","Apache-2.0 / CC BY 4.0",os.path.join(SRC,"mcp-spec","docs"),"https://modelcontextprotocol.io/",{".md",".mdx"},"MCP documentation: ")
code_tree("typescript-handbook","CC BY 4.0",os.path.join(SRC,"typescript-handbook","packages","documentation","copy","en"),"https://www.typescriptlang.org/docs/",{".md"},"TypeScript handbook: ")
code_tree("terraform-provider-google","MPL-2.0",os.path.join(SRC,"terraform-provider-google","website","docs"),"https://registry.terraform.io/providers/hashicorp/google/latest/docs/",{".markdown",".md"},"Terraform Google provider: ")
code_tree("terraform-docs-samples","Apache-2.0",os.path.join(SRC,"terraform-docs-samples"),"https://github.com/terraform-google-modules/terraform-docs-samples/blob/main/",{".tf",".md"},"Google Cloud Terraform sample: ")
code_tree("opentofu-language","MPL-2.0",os.path.join(SRC,"opentofu-language","website","docs","language"),"https://opentofu.org/docs/language/",{".md",".mdx"},"Terraform/OpenTofu language: ")
for nm,base,web,pre in (("lean-theorem-proving","lean-theorem-proving","https://lean-lang.org/theorem_proving_in_lean4/","Theorem Proving in Lean 4: "),
                        ("lean-functional-programming","lean-functional-programming","https://lean-lang.org/functional_programming_in_lean/","Functional Programming in Lean: "),
                        ("mathematics-in-lean","mathematics-in-lean","https://leanprover-community.github.io/mathematics_in_lean/","Mathematics in Lean: "),
                        ("lean4-doc","lean4-doc/doc","https://lean-lang.org/doc/","Lean 4 documentation: ")):
    code_tree(nm,"Apache-2.0",os.path.join(SRC,base),web,{".md",".lean"},pre)
# Rosetta Code: one document per task and language: the task statement, then the solution
RLANG={"Python":"python","Go":"go","TypeScript":"typescript","JavaScript":"javascript","X86-Assembly":"asm","X86-64-Assembly":"asm"}
d=os.path.join(SRC,"RosettaCode","Task")
for task in sorted(os.listdir(d)):
    tf=os.path.join(d,task,"00-TASK.txt"); desc=open(tf,errors="replace").read() if os.path.exists(tf) else ""
    desc=re.sub(r"\[\[(?:wp:)?[^|\]]*\|([^\]]+)\]\]",r"\1",desc); desc=re.sub(r"\[\[(?:wp:)?([^\]]+)\]\]",r"\1",desc); desc=re.sub(r"\{\{[^}]*\}\}|'{2,3}","",desc)[:1500]
    for lang,tag in RLANG.items():
        ld=os.path.join(d,task,lang)
        if not os.path.isdir(ld): continue
        code="\n\n".join(open(os.path.join(ld,f),errors="replace").read() for f in sorted(os.listdir(ld)))[:5500]
        add("RosettaCode","GFDL 1.2",task+"/"+lang,"Rosetta Code: %s in %s"%(task.replace("-"," "),lang.replace("-"," ")),"TASK\n"+desc.strip()+"\n\n```%s\n%s\n```"%(tag,code),"https://rosettacode.org/wiki/"+task)
# [LEAN-CHECK-V1] the house playbooks (kb/methods/*.md: problem solving, Lean checks) go into the rack too
import glob as _g
for _f in sorted(_g.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)),"methods","*.md"))):
    _t=open(_f).read(); _h=re.search(r"(?m)^#\s+(.+)$",_t)
    add("house","Apache-2.0","methods/"+os.path.basename(_f),(_h.group(1) if _h else nice(_f)),_t,"asm-engine:kb/methods/"+os.path.basename(_f))
print("documents:",len(recs),{x[0]:sum(1 for r in recs if r["source"]=="algo/"+x[0]) for x in REPOS},flush=True)
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, embed
def etext(r):   # the encoder reads ~128 tokens: the title, then the description or docstring, not the licence line or imports
    t=r["text"].split("\n\n",1)[-1]
    m=re.search(r'"""(.*?)"""',t,re.S) or re.search(r"\*\s*Description:(.*?)\*/",t,re.S)
    core=(m.group(1) if m else re.sub(r"```\w*\n","",t))[:520]
    return r["title"]+"\n"+core
tmp=OUT+".tmp"; shutil.rmtree(tmp,ignore_errors=True); os.makedirs(tmp)
t0=time.time(); enc=embed.Encoder(8); vecs=[]
for i in range(0,len(recs),64): vecs.append(np.clip(np.round(enc.encode([etext(r) for r in recs[i:i+64]])*127),-127,127).astype(np.int8))
np.save(os.path.join(tmp,"emb.npy"),np.concatenate(vecs) if vecs else np.zeros((0,384),np.int8))
with open(os.path.join(tmp,"recipes.jsonl"),"w") as f:
    for r in recs: f.write(json.dumps(r,ensure_ascii=False)+"\n")
with open(os.path.join(tmp,"meta.jsonl"),"w") as f:
    for r in recs: f.write(json.dumps(dict(id=r["id"],source=r["source"],title=r["title"],url=r["url"],snippet=r["text"][:1800]),ensure_ascii=False)+"\n")
if os.path.isdir(OUT): shutil.rmtree(OUT+".old",ignore_errors=True); os.rename(OUT,OUT+".old")
os.rename(tmp,OUT)
print("ALGO-DONE %d documents embedded in %.1fs -> %s"%(len(recs),time.time()-t0,OUT))
