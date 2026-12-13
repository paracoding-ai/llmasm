# [ERGO-TINY-V1] Correctness check of engine_ergo against the official transformers Ergo model, on a tiny random model with the
# real architecture (dense first layer, MoE layers with shared expert, 3 sliding + 1 global attention layers, residual gates).
# Writes the same weights twice: tiny_mx (Ergo's MXFP4 checkpoint layout, read by the engine) and tiny_bf (Ergo-bf16 layout, read
# by transformers through its own conversion mapping). Expert weights are generated as MXFP4 so both copies are exactly equal.
import json, os, subprocess, sys, numpy as np, torch
from safetensors.torch import save_file
R = np.random.default_rng(7)
C = dict(hidden_size=512, num_attention_heads=4, num_key_value_heads=2, head_dim=128, num_hidden_layers=8, num_dense_blocks=1,
         num_experts=16, num_experts_per_tok=4, moe_intermediate_size=256, intermediate_size=256, shared_intermediate_size=512,
         first_dense_intermediate_size=1024, vocab_size=512, local_attention_window=8, global_attention_every_n_layers=4,
         global_attention_scale=None, rms_norm_eps=1e-12, rope_theta=10000.0, moe_routed_scaling_factor=8 ** 0.5,
         moe_routing_method="sigmoid_topk", moe_load_balance_strategy="deepseek", moe_expert_output_rms_norm=True, moe_latent_size=0,
         max_position_embeddings=4096, model_type="ergo", architectures=["ErgoForCausalLM"], bos_token_id=2, eos_token_id=1,
         pad_token_id=0, tie_word_embeddings=False, torch_dtype="bfloat16", model_flavor="tiny", source_tp_size=1)
H, E, FI, SI, DI, V, NL = 512, 16, 256, 512, 1024, 512, 8
QKV = (4 + 2 * 2) * 128
LUT = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
def bf(a): return torch.tensor(np.asarray(a, np.float32)).to(torch.bfloat16)
def f32(a): return torch.tensor(np.asarray(a, np.float32))
def mx(rows, cols, e0):   # random MXFP4 [E][rows][cols]: packed (low nibble = even input), e8m0 scales, and the float values
    q = R.integers(0, 256, (E, rows, cols // 2), dtype=np.uint8); s = R.integers(e0 - 1, e0 + 2, (E, rows, cols // 32)).astype(np.uint8)
    v = np.empty((E, rows, cols), np.float32); v[..., 0::2] = LUT[q & 15]; v[..., 1::2] = LUT[q >> 4]
    v *= np.repeat(2.0 ** (s.astype(np.float32) - 127), 32, axis=-1); return q, s, v
T_mx, T_bf = {}, {}
def both(k, t): T_mx[k] = t; T_bf[k] = t
both("tok_embeddings.weight", f32(R.standard_normal((V, H))))
both("output.weight", bf(R.standard_normal((V, H)) * 0.05))
both("norm.weight", f32(1 + 0.1 * R.standard_normal(H)))
for l in range(NL):
    p = "layers.%d." % l
    both(p + "attention.wqkv.weight", bf(R.standard_normal((QKV, H)) * 0.04))
    both(p + "attention.wo.weight", bf(R.standard_normal((H, 512)) * 0.04))
    both(p + "attention.q_norm.weight", f32(1 + 0.1 * R.standard_normal(128)))
    both(p + "attention.k_norm.weight", f32(1 + 0.1 * R.standard_normal(128)))
    for nm in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"): both(p + nm + ".weight", f32(1 + 0.1 * R.standard_normal(H)))
    both(p + "post_attention_residual.scale", f32(0.7 * R.standard_normal(H)))
    both(p + "post_ffn_residual.scale", f32(0.7 * R.standard_normal(H)))
    if l == 0:
        both(p + "feed_forward.up.weight", bf(R.standard_normal((DI, H)) * 0.04)); both(p + "feed_forward.down.weight", bf(R.standard_normal((H, DI)) * 0.03)); continue
    both(p + "feed_forward.gate_kernel", bf(R.standard_normal((H, E)) * 0.05))
    both(p + "feed_forward.router_bias", f32(0.1 * R.standard_normal(E)))
    both(p + "feed_forward.expert_output_norm.scale", f32(1 + 0.1 * R.standard_normal((E, H))))
    both(p + "feed_forward.shared_expert_output_norm.scale", f32(1 + 0.1 * R.standard_normal(H)))
    both(p + "feed_forward.shared_up_proj", bf(R.standard_normal((H, SI)) * 0.04))     # (in, out)
    both(p + "feed_forward.shared_down_proj", bf(R.standard_normal((SI, H)) * 0.03))
    uq, us, uv = mx(FI, H, 122); dq, ds, dv = mx(H, FI, 122)                          # MXFP4: [E][out][in]
    T_mx[p + "feed_forward.up_proj"] = torch.from_numpy(uq); T_mx[p + "feed_forward.up_proj_scale"] = torch.from_numpy(us)
    T_mx[p + "feed_forward.down_proj"] = torch.from_numpy(dq); T_mx[p + "feed_forward.down_proj_scale"] = torch.from_numpy(ds)
    T_bf[p + "feed_forward.up_proj"] = bf(uv.transpose(0, 2, 1)); T_bf[p + "feed_forward.down_proj"] = bf(dv.transpose(0, 2, 1))   # bf16 layout: [E][in][out]
D = sys.argv[1] if len(sys.argv) > 1 else "."
for name, T, extra in (("tiny_mx", T_mx, {"quantization_config": {"quant_method": "mxfp4"}}), ("tiny_bf", T_bf, {})):
    d = os.path.join(D, name); os.makedirs(d, exist_ok=True); fn = "model-00001-of-00001.safetensors"
    save_file({k: v.contiguous() for k, v in T.items()}, os.path.join(d, fn), metadata={"format": "pt"})
    json.dump(dict(C, **extra), open(os.path.join(d, "config.json"), "w"), indent=1)
    json.dump({"metadata": {}, "weight_map": {k: fn for k in T}}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
def q8(w, trans):   # the engine's Q8: per row, per 32 inputs, int8 with scale amax/127 (w as [out][in])
    a = w.float().numpy(); a = a.T.copy() if trans else a.copy(); r, c = a.shape; b = a.reshape(r, c // 32, 32)
    d = np.abs(b).max(-1, keepdims=True) / 127; q = np.where(d > 0, np.clip(np.rint(b / np.where(d > 0, d, 1)), -127, 127), 0) * d
    q = q.reshape(r, c); return torch.tensor(q.T if trans else q, dtype=torch.float32)
QREF = os.environ.get("QREF", "1") == "1"
if QREF:
    T_q = {}
    for k, v in T_bf.items():
        if v.dtype == torch.bfloat16 and v.dim() == 2 and "gate_kernel" not in k: T_q[k] = q8(v, k.endswith("shared_up_proj") or k.endswith("shared_down_proj"))
        else: T_q[k] = v
    d = os.path.join(D, "tiny_q"); os.makedirs(d, exist_ok=True); fn = "model-00001-of-00001.safetensors"
    save_file({k: v.contiguous() for k, v in T_q.items()}, os.path.join(d, fn), metadata={"format": "pt"})
    json.dump(dict(C, torch_dtype="float32"), open(os.path.join(d, "config.json"), "w"), indent=1)
    json.dump({"metadata": {}, "weight_map": {k: fn for k in T_q}}, open(os.path.join(d, "model.safetensors.index.json"), "w"))
toks = [int(x) for x in R.integers(3, V, 40)]
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained(os.path.join(D, "tiny_q" if QREF else "tiny_bf"), dtype=torch.float32).eval()
with torch.no_grad(): ref = m(torch.tensor([toks])).logits[0].float().numpy()
eng = sys.argv[2] if len(sys.argv) > 2 else "./engine_ergo"
p = subprocess.run([eng, os.path.join(D, "tiny_mx"), os.environ.get("NTH", "2")], input="L 0 %d %s\nQ\n" % (len(toks), " ".join(map(str, toks))), capture_output=True, text=True, env=dict(os.environ, ERGO_RBF="0"))
rows = [l.split() for l in p.stdout.splitlines() if l.startswith("P ")]
if len(rows) != len(toks): print(p.stderr[-3000:]); sys.exit("engine gave %d rows" % len(rows))
agree = 0; worst = 0
for i, r in enumerate(rows):
    ids = [int(r[2 + 2 * j]) for j in range(5)]; lg = [float(r[3 + 2 * j]) for j in range(5)]
    hid = int(ref[i].argmax()); agree += ids[0] == hid
    err = max(abs(lg[j] - ref[i][ids[j]]) for j in range(5)); worst = max(worst, err)
    if True: print("pos %2d engine top %4d %.4f  hf top %4d %.4f  max|dlogit| %.4f" % (i, ids[0], lg[0], hid, ref[i][hid], err))
spread = float(np.std(ref))
print("top-1 agreement %d/%d, worst logit error %.4f (logit std %.3f)" % (agree, len(toks), worst, spread))
print("PASS" if agree >= len(toks) - 1 and worst < 0.05 * max(spread, 1e-6) * 10 else "FAIL")
