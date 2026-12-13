# Reference "racks" for the knowledge base: solved problems people already wrote down.
#   build_refs.py se SITE OUT      Stack Exchange site dump (Posts.xml): question + accepted/top answer        source se/<site>
#   build_refs.py so OUT           Stack Overflow (HF mirror, streamed twice): tagged questions + accepted answer  source se/stackoverflow
#   build_refs.py fixes DIR NAME URL OUT [since]   fix commits of a git clone: message + diff                     source fixes/<name>
#   build_refs.py osv ZIP ECOSYSTEM OUT             OSV advisories: summary, details, fix references              source osv/<ecosystem>
#   build_refs.py man DIR OUT                        rendered man pages                                           source man/linux
import sys,os,re,json,gzip,html,subprocess,zipfile
mode=sys.argv[1]
def clean(h): return re.sub(r"\n{3,}","\n\n",html.unescape(re.sub(r"<[^>]+>","",re.sub(r"</?(pre|code)[^>]*>","\n```\n",h or "").replace("</p>","\n")))).strip()
TAGS={"c","assembly","x86","x86-64","simd","avx","avx512","intrinsics","multithreading","concurrency","pthreads","atomic","lock-free","mutex","linux","linux-kernel","bash","shell","gcc","gdb","memory",
      "performance","optimization","google-cloud-platform","gcloud","google-cloud-storage","google-compute-engine","google-kubernetes-engine","google-cloud-run","google-cloud-functions","google-bigquery",
      "google-cloud-iam","kubernetes","terraform","docker","postgresql","sql","git","python","go","rust","c++","algorithm","data-structures","security","cryptography","oauth-2.0","jwt","regex","systemd","nginx"}
if mode=="se":
    import xml.etree.ElementTree as ET
    site,out=sys.argv[2],sys.argv[3]; q={}; a={}
    for _,e in ET.iterparse("Posts.xml"):
        if e.tag!="row": continue
        t=e.get("PostTypeId")
        if t=="1" and int(e.get("Score") or 0)>=3: q[e.get("Id")]=(e.get("Title"),e.get("Body"),e.get("Tags"),e.get("AcceptedAnswerId"),e.get("Score"))
        elif t=="2" and int(e.get("Score") or 0)>=2:
            p=e.get("ParentId"); s=int(e.get("Score") or 0)
            if p not in a or s>a[p][0] : a[p]=(s,e.get("Id"),e.get("Body"))
        e.clear()
    n=0
    with gzip.open(out,"wt") as f:
        for i,(title,body,tags,acc,score) in q.items():
            if i not in a: continue
            f.write(json.dumps(dict(id="se/%s:%s"%(site,i),source="se/"+site,title=title,url="https://%s/questions/%s"%(site,i),
                text=("## Question (score %s, tags %s)\n%s\n\n## Top answer (score %d)\n%s"%(score,tags,clean(body),a[i][0],clean(a[i][2])))[:30000]))+"\n"); n+=1
    print("se/"+site,n,"docs")
elif mode=="so":
    from datasets import load_dataset
    out=sys.argv[2]; want={}; MINQ=int(os.environ.get("MINQ","8"))
    for r in load_dataset("mikex86/stackoverflow-posts",split="train",streaming=True):
        if r["PostTypeId"]==1 and r["AcceptedAnswerId"] and (r["Score"] or 0)>=MINQ and TAGS.intersection(r["Tags"] or []): want[r["AcceptedAnswerId"]]=(r["Id"],r["Title"],r["Body"],r["Tags"],r["Score"])
    print("stackoverflow questions kept:",len(want),flush=True); n=0
    with gzip.open(out,"wt") as f:
        for r in load_dataset("mikex86/stackoverflow-posts",split="train",streaming=True):
            if r["PostTypeId"]==2 and r["Id"] in want:
                qi,title,body,tags,score=want[r["Id"]]
                f.write(json.dumps(dict(id="se/stackoverflow:%s"%qi,source="se/stackoverflow",title=title,url="https://stackoverflow.com/q/%s"%qi,
                    text=("## Question (score %s, tags %s)\n%s\n\n## Accepted answer (score %s)\n%s"%(score,",".join(tags or []),body,r["Score"],r["Body"]))[:30000]))+"\n"); n+=1
    print("se/stackoverflow",n,"docs")
elif mode=="fixes":
    d,name,url,out=sys.argv[2:6]; since=sys.argv[6] if len(sys.argv)>6 else "2023-01-01"; CAP=int(os.environ.get("CAP","15000"))
    log=subprocess.run(["git","-C",d,"log","--since="+since,"--no-merges","-i","-E","--grep=^Fixes:|\\bfix(es|ed)?\\b|\\bbug\\b|CVE-","--format=%H"],capture_output=True,text=True).stdout.split()[:CAP]; n=0
    with gzip.open(out,"wt") as f:
        for h in log:
            t=subprocess.run(["git","-C",d,"show","--stat","--patch","--format=%s%n%n%b%n(%ad)","--date=short",h],capture_output=True,text=True,errors="replace").stdout
            if len(t)<200 or len(t)>60000: continue
            f.write(json.dumps(dict(id="fixes/%s:%s"%(name,h[:12]),source="fixes/"+name,title=t.split("\n",1)[0][:200],url="%s/commit/%s"%(url,h),text=t[:16000]))+"\n"); n+=1
    print("fixes/"+name,n,"docs")
elif mode=="osv":
    z,eco,out=sys.argv[2:5]; n=0
    with gzip.open(out,"wt") as f, zipfile.ZipFile(z) as zf:
        for nm in zf.namelist():
            try: x=json.loads(zf.read(nm))
            except Exception: continue
            if x.get("withdrawn") or not (x.get("summary") or x.get("details")) or str(x.get("id","")).startswith("MAL-"): continue   # (MAL- = malicious-package notices: no fix knowledge)
            pk=sorted({a.get("package",{}).get("name","") for a in x.get("affected",[])}-{""})[:8]; refs=x.get("references",[])
            fixes=[r["url"] for r in refs if r.get("type") in ("FIX","PATCH")][:6]; other=[r["url"] for r in refs if r.get("type") not in ("FIX","PATCH")][:6]
            fixed=sorted({ev["fixed"] for a in x.get("affected",[]) for rg in a.get("ranges",[]) for ev in rg.get("events",[]) if "fixed" in ev})[:8]
            t="%s\naliases: %s\npackages: %s\nfixed in: %s\n\n%s\n\nfix commits / patches:\n%s\n\nreferences:\n%s"%(x.get("summary",""),", ".join(x.get("aliases",[])[:6]),", ".join(pk),", ".join(fixed),x.get("details",""),"\n".join(fixes),"\n".join(other))
            f.write(json.dumps(dict(id="osv/%s:%s"%(eco,x["id"]),source="osv/"+eco,title="%s %s %s"%(x["id"],", ".join(pk[:3]),(x.get("summary") or "")[:120]),url="https://osv.dev/vulnerability/"+x["id"],text=t[:12000]))+"\n"); n+=1
    print("osv/"+eco,n,"docs")
elif mode=="man":
    d,out=sys.argv[2],sys.argv[3]; n=0
    with gzip.open(out,"wt") as f:
        for root,_,files in os.walk(d):
            for fn in sorted(files):
                m=re.match(r"(.+)\.(\d\w*)$",fn)
                if not m or "/man" not in root: continue
                t=subprocess.run("MANWIDTH=110 man -l %s 2>/dev/null | col -bx"%json.dumps(os.path.join(root,fn)),shell=True,capture_output=True,text=True,errors="replace").stdout
                if len(t)<300: continue
                f.write(json.dumps(dict(id="man/linux:%s.%s"%(m.group(1),m.group(2)),source="man/linux",title="%s(%s) - Linux manual page"%(m.group(1),m.group(2)),url="https://man7.org/linux/man-pages/man%s/%s.%s.html"%(m.group(2)[0],m.group(1),m.group(2)),text=t[:60000]))+"\n"); n+=1
    print("man/linux",n,"docs")
