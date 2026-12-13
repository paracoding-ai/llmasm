import json, urllib.request, time
U="http://127.0.0.1:8081/v1/chat/completions"
P=[("code","Write a Python function that parses an ISO-8601 duration string like P3DT4H12M into a timedelta, with docstring and three doctests."),
   ("prose","Explain in about 200 words how a spot VM differs from an on-demand VM on Google Cloud, and when to use each."),
   ("gcp","Write the gcloud commands to create a c4-highmem-32 spot VM in us-east1-b with a 400 GB balanced disk, then stop it.")]
for name,q in P:
    body={"model":"m","max_tokens":300,"temperature":0,"chat_template_kwargs":{"enable_thinking":False},"messages":[{"role":"user","content":q}]}
    t=time.time(); r=json.loads(urllib.request.urlopen(urllib.request.Request(U,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=900).read())
    tm=r.get("timings",{}); print(name, "tg %.2f t/s"%tm.get("predicted_per_second",0), "n=%s"%tm.get("predicted_n"), "draft_n=%s accepted=%s"%(tm.get("draft_n"),tm.get("draft_n_accepted")), "wall %.1fs"%(time.time()-t))
