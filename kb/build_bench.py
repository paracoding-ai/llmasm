# Public benchmark / problem sets -> knowledge-base docs (problem + reference solution + tests), one jsonl.gz per set.
#   build_bench.py OUTDIR [only,names]        sources are tagged "bench/<set>" so they can be hidden when a set is used for scoring
# Only openly downloadable sets; each loader is independent (a set that fails or is gated is skipped and reported).
import sys,os,json,gzip,itertools,traceback
from datasets import load_dataset
OUT=sys.argv[1]; ONLY=set(sys.argv[2].split(",")) if len(sys.argv)>2 else None; os.makedirs(OUT,exist_ok=True); CAP=int(os.environ.get("CAP","20000"))
def J(x):
    try: return x if isinstance(x,str) else json.dumps(x,ensure_ascii=False,default=str)
    except Exception: return str(x)
def sec(title,body,cap=12000):
    b=J(body).strip() if body is not None else ""
    return "\n\n## %s\n%s"%(title,b[:cap]) if b else ""
def first(x,n=2):
    if isinstance(x,str):
        try: x=json.loads(x)
        except Exception: return [x]
    return list(x)[:n] if isinstance(x,(list,tuple)) else [x]
S=[]   # (name, hf id, config, split, url, fn(row)->(title,text) or None)
PFX={}
def add(name,hid,cfg,split,fn,url=None,pfx="bench"): PFX[name]=pfx; S.append((name,hid,cfg,split,url or "https://huggingface.co/datasets/"+hid,fn))
add("humaneval","openai/openai_humaneval",None,"test",lambda r:(r["task_id"],sec("Problem",r["prompt"])+sec("Reference solution",r["canonical_solution"])+sec("Tests",r["test"])))
add("mbpp","google-research-datasets/mbpp","full","train+validation+test+prompt",lambda r:("MBPP %s"%r["task_id"],sec("Problem",r["text"])+sec("Reference solution",r["code"])+sec("Tests","\n".join(r["test_list"]))))
add("apps","codeparrot/apps","all","train+test",lambda r:("APPS %s (%s)"%(r["problem_id"],r["difficulty"]),sec("Problem",r["question"])+"".join(sec("Solution %d"%(i+1),s,6000) for i,s in enumerate(first(r["solutions"])))+sec("Starter",r.get("starter_code"))))
add("bigcodebench","bigcode/bigcodebench",None,"v0.1.4",lambda r:(r["task_id"],sec("Task",r["instruct_prompt"])+sec("Signature and docstring",r["complete_prompt"])+sec("Reference solution",r["canonical_solution"])+sec("Tests",r["test"])+sec("Libraries",r.get("libs"))))
add("ds1000","xlangai/DS-1000",None,"test",lambda r:("DS-1000 %s"%J(r["metadata"])[:80],sec("Problem",r["prompt"])+sec("Reference solution",r["reference_code"])))
for nm,hid in (("swebench","princeton-nlp/SWE-bench"),("swebench_verified","princeton-nlp/SWE-bench_Verified")):
    add(nm,hid,None,"test",lambda r:("%s %s"%(r["repo"],r["instance_id"]),sec("Issue",r["problem_statement"])+sec("Hints",r.get("hints_text"),4000)+sec("Fix (patch)",r["patch"])+sec("Test patch",r["test_patch"],6000)+sec("Failing tests fixed",r.get("FAIL_TO_PASS"),2000)))
add("swebench_train","princeton-nlp/SWE-bench",None,"train",lambda r:("%s %s"%(r["repo"],r["instance_id"]),sec("Issue",r["problem_statement"])+sec("Fix (patch)",r["patch"])+sec("Test patch",r["test_patch"],6000)))
for lang in ("python","js","java","go","cpp","rust"):
    add("humanevalpack_"+lang,"bigcode/humanevalpack",lang,"test",lambda r,lang=lang:("%s (%s): %s"%(r["task_id"],lang,r.get("bug_type","")),sec("Problem",r["prompt"])+sec("Buggy solution (%s; symptom: %s)"%(r.get("bug_type"),r.get("failure_symptoms")),r["buggy_solution"])+sec("Correct solution",r["canonical_solution"])+sec("Tests",r["test"])))
add("quixbugs","Muennighoff/quixbugs",None,"train",lambda r:("QuixBugs %s"%r["name"],sec("Docstring",r.get("docstring"))+sec("Buggy program",r.get("buggy_program"))+sec("Correct program",r.get("solution"))+sec("Tests",r.get("tests"),4000)))
add("codecontests","deepmind/code_contests",None,"train",lambda r:("%s"%r["name"],sec("Problem",r["description"])+"".join(sec("Solution %d"%(i+1),s,6000) for i,s in enumerate(list(r["solutions"]["solution"])[:2]))+sec("Public tests",r.get("public_tests"),2000)))
add("livecodebench","livecodebench/code_generation_lite","release_v5","test",lambda r:("%s (%s %s)"%(r["question_title"],r["platform"],r["difficulty"]),sec("Problem",r["question_content"])+sec("Starter",r.get("starter_code"))+sec("Public tests",r.get("public_test_cases"),3000)))
add("devign","google/code_x_glue_cc_defect_detection",None,"train",lambda r:("%s %s (%s)"%(r["project"],r["commit_id"][:10],"vulnerable" if r["target"] else "not vulnerable"),sec("Function (%s)"%("VULNERABLE" if r["target"] else "not vulnerable"),r["func"])))
add("bigvul","bstee615/bigvul",None,"train",lambda r:(("%s %s %s"%(r.get("project"),r.get("CVE ID"),r.get("CWE ID"))) ,sec("Summary",r.get("Summary"))+sec("Vulnerable function",r.get("func_before"))+sec("Fixed function",r.get("func_after"))+sec("Commit message",r.get("commit_message"),2000)) if str(r.get("vul"))=="1" else None)
add("vuln_dpo","CyberNative/Code_Vulnerability_Security_DPO",None,"train",lambda r:("%s: %s"%(r["lang"],r["vulnerability"][:80]),sec("Vulnerability",r["vulnerability"])+sec("Task",r["question"])+sec("Secure version",r["chosen"])+sec("Vulnerable version",r["rejected"])))
add("gsm8k","openai/gsm8k","main","train+test",lambda r:("GSM8K",sec("Question",r["question"])+sec("Worked answer",r["answer"])))
for sub in ("algebra","counting_and_probability","geometry","intermediate_algebra","number_theory","prealgebra","precalculus"):
    add("math_"+sub,"EleutherAI/hendrycks_math",sub,"train+test",lambda r:("MATH %s %s"%(r["type"],r["level"]),sec("Problem",r["problem"])+sec("Solution",r["solution"])))
add("aqua","deepmind/aqua_rat","raw","train",lambda r:("AQuA",sec("Question",r["question"])+sec("Options",r["options"])+sec("Rationale",r["rationale"])+sec("Answer",r["correct"])))
add("spider","xlangai/spider",None,"train+validation",lambda r:("Spider db %s"%r["db_id"],sec("Question",r["question"])+sec("SQL",r["query"])))
add("text2sql","gretelai/synthetic_text_to_sql",None,"train",lambda r:("%s: %s"%(r["domain"],r["sql_task_type"]),sec("Schema",r["sql_context"],4000)+sec("Question",r["sql_prompt"])+sec("SQL",r["sql"])+sec("Explanation",r["sql_explanation"])))
add("nl2bash","jiacheng-ye/nl2bash",None,"train+validation+test",lambda r:("nl2bash",sec("Task",r["nl"])+sec("Command",r["bash"])))
KEEP={"C","C++","Python","Go","Rust","Java","JavaScript","UNIX Shell","X86 Assembly","X86-64 Assembly","SQL","AWK","TypeScript","Assembly"}
add("rosetta","christopher/rosetta-code",None,"train",lambda r:("%s (%s)"%(r["task_name"],r["language_name"]),sec("Task",r["task_description"],5000)+sec("%s solution"%r["language_name"],r["code"])) if r["language_name"] in KEEP else None)
# ---- reasoning racks (source "reason/<set>"): worked reasoning - decompositions, multi-step explanations, proofs, science and logic
R=dict(pfx="reason")
add("scienceqa","derek-thomas/ScienceQA",None,"train",lambda r:("%s: %s"%(r["topic"],r["skill"]),sec("Question",r["question"])+sec("Choices",r["choices"])+sec("Background",r["lecture"],3000)+sec("Answer",r["choices"][r["answer"]])+sec("Reasoning",r["solution"])) if r.get("solution") and r.get("image") is None else None,**R)
add("strategyqa","ChilleD/StrategyQA",None,"train+test",lambda r:("StrategyQA",sec("Question",r["question"])+sec("Facts needed",r["facts"])+sec("Answer",r["answer"])),**R)
add("hotpotqa","hotpotqa/hotpot_qa","distractor","train",lambda r:("HotpotQA (%s, %s)"%(r["type"],r["level"]),sec("Question",r["question"])+sec("Supporting facts (which sources had to be combined)",r["supporting_facts"])+sec("Answer",r["answer"])),**R)
add("qasc","allenai/qasc",None,"train",lambda r:("QASC",sec("Question",r["formatted_question"])+sec("Fact 1",r["fact1"])+sec("Fact 2",r["fact2"])+sec("Combined fact",r["combinedfact"])+sec("Answer",r["answerKey"])),**R)
add("theoremqa","TIGER-Lab/TheoremQA",None,"test",lambda r:("TheoremQA: %s"%r.get("theorem",""),sec("Question",r["Question"])+sec("Theorem to apply",r.get("theorem"))+sec("Answer",r["Answer"])),**R)
add("proofnet","hoskinson-center/proofnet",None,"validation+test",lambda r:("ProofNet %s"%r["id"],sec("Statement",r["nl_statement"])+sec("Proof",r["nl_proof"])+sec("Lean statement",r.get("formal_statement"))),**R)
add("metamath","meta-math/MetaMathQA",None,"train",lambda r:("MetaMathQA (%s)"%r["type"],sec("Problem",r["query"])+sec("Worked solution",r["response"])),**R)
for subj in ("physics","chemistry","math","biology"):
    add("camel_"+subj,"camel-ai/"+subj,None,"train",lambda r:("%s: %s"%(r["topic;"] if "topic;" in r else r.get("topic",""),r.get("sub_topic","")),sec("Problem",r["message_1"])+sec("Worked solution",r["message_2"])),**R)
add("entailmentbank","ariesutiono/entailment-bank","task_1","train",lambda r:("EntailmentBank",sec("Question",r["question"])+sec("Answer",r["answer"])+sec("Hypothesis",r["hypothesis"])+sec("Step-by-step proof",r["proof"])+sec("Facts",r.get("triples"),3000)),**R)
add("logiqa","lucasmccabe/logiqa",None,"train",lambda r:("LogiQA",sec("Passage",r["context"])+sec("Question",r["query"])+sec("Options",r["options"])+sec("Correct option",r["options"][r["correct_option"]])),**R)
add("aqua_full","deepmind/aqua_rat","raw","train",lambda r:None,**R)   # (already under bench/aqua)
rep=[]
for name,hid,cfg,split,url,fn in S:
    if ONLY and name not in ONLY: continue
    n=0; err=None; out=os.path.join(OUT,"%s_%s.jsonl.gz"%(PFX[name],name))
    try:
        with gzip.open(out,"wt") as f:
            for sp in split.split("+"):
                try: ds=load_dataset(hid,cfg,split=sp,streaming=True)
                except Exception as e: err=repr(e)[:160]; continue
                for i,r in enumerate(itertools.islice(ds,CAP*(40 if name=='rosetta' else 1))):
                    try: x=fn(r)
                    except Exception as e: err="row: "+repr(e)[:120]; break
                    if not x or not x[1].strip(): continue
                    f.write(json.dumps(dict(id="%s/%s:%s:%d"%(PFX[name],name,sp,i),source=PFX[name]+"/"+name,title=str(x[0])[:200],url=url,text=x[1][:40000]))+"\n"); n+=1
    except Exception as e: err=repr(e)[:160]
    if not n: os.remove(out)
    rep.append((name,n,err)); print("%-22s %7d docs %s"%(name,n,("  ("+err+")") if err else ""),flush=True)
print("TOTAL",sum(n for _,n,_ in rep),"docs from",sum(1 for _,n,_ in rep if n),"sets; skipped:",[a for a,n,_ in rep if not n])
