import os, subprocess, numpy as np, torch, sys
from transformers import AutoModelForCausalLM
D = "/srv/wave/ergo/tiny"; R = np.random.default_rng(7)
toks = list(range(5, 45))
def hf(dt):
    m = AutoModelForCausalLM.from_pretrained(os.path.join(D, "tiny_q"), dtype=dt).eval()
    with torch.no_grad(): return m(torch.tensor([toks])).logits[0].float().numpy()
f32 = hf(torch.float32); b16 = hf(torch.bfloat16)
def eng(env):
    p = subprocess.run(["./engine_ergo", os.path.join(D, "tiny_mx"), "2"], input="L 0 40 %s\nQ\n" % " ".join(map(str, toks)), capture_output=True, text=True, env=dict(os.environ, ERGO_RBF="1", **env))
    rows = [l.split() for l in p.stdout.splitlines() if l.startswith("P ")]; return [(int(r[2]), float(r[3])) for r in rows]
def cmp(name, ref, got):
    agree = sum(int(ref[i].argmax()) == got[i][0] for i in range(40)); err = max(abs(got[i][1] - ref[i][got[i][0]]) for i in range(40)); print("%-28s top-1 %d/40, top-1 logit err max %.4f" % (name, agree, err))
cmp("HF bf16 vs HF fp32", f32, [(int(b16[i].argmax()), float(b16[i].max())) for i in range(40)])
for nm, env in (("engine int (15-bit) vs fp32", {"ERGO_BF": "0", "ERGO_ATT": "0"}), ("engine bf16 mm vs fp32", {"ERGO_BF": "1", "ERGO_ATT": "0"}), ("engine bf16 mm+att vs fp32", {"ERGO_BF": "1", "ERGO_ATT": "1"})):
    e = eng(env); cmp(nm, f32, e); cmp(nm.replace("fp32", "HF bf16"), b16, e)
