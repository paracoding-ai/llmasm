# Text/code files under a directory -> one doc per file.   norm_files.py ROOT SOURCE URL_PREFIX OUT.jsonl.gz [exts]
import os,sys,json,gzip
root,src,urlp,out=sys.argv[1:5]; exts=tuple((sys.argv[5] if len(sys.argv)>5 else ".md,.txt,.rst,.py,.go,.js,.ts,.java,.cs,.tf,.yaml,.yml,.sh,.proto,.json,.html,.sql,.rb,.php,.kt").split(","))
n=0
with gzip.open(out,"wt") as f:
    for d,dirs,files in os.walk(root):
        dirs[:]=[x for x in dirs if x not in (".git","node_modules","vendor","third_party","__pycache__","dist","build")]
        for fn in files:
            if not fn.endswith(exts): continue
            p=os.path.join(d,fn); rel=os.path.relpath(p,root)
            try:
                if os.path.getsize(p)>300000: continue
                t=open(p,encoding="utf-8",errors="replace").read()
            except Exception: continue
            if not t.strip(): continue
            f.write(json.dumps(dict(id="%s:%s"%(src,rel),source=src,title=rel,url=urlp+rel,text=t))+"\n"); n+=1
print(src,"files",n)
