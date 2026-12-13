# [ERGO-MED-V1] a mid-size random Ergo-layout model for speed tests on a small box (no reference run)
import json, os, sys, numpy as np, torch
from safetensors.torch import save_file
R = np.random.default_rng(3); D = sys.argv[1]
H, NH, KV, NL, E, K, FI, SI, DI, V = 2048, 16, 2, 4, 64, 8, 1024, 2048, 4096, 4096
C = dict(hidden_size=H, num_attention_heads=NH, num_key_value_heads=KV, head_dim=128, num_hidden_layers=NL, num_dense_blocks=1, num_experts=E,
         num_experts_per_tok=K, moe_intermediate_size=FI, intermediate_size=FI, shared_intermediate_size=SI, first_dense_intermediate_size=DI,
         vocab_size=V, local_attention_window=512, global_attention_every_n_layers=4, global_attention_scale=None, rms_norm_eps=1e-12,
         rope_theta=1e6, moe_routed_scaling_factor=8 ** 0.5, model_type="ergo")
bf = lambda a: torch.tensor(np.asarray(a, np.float32)).to(torch.bfloat16); f32 = lambda a: torch.tensor(np.asarray(a, np.float32))
T = {"tok_embeddings.weight": f32(R.standard_normal((V, H))), "output.weight": bf(R.standard_normal((V, H)) * .02), "norm.weight": f32(np.ones(H))}
for l in range(NL):
    p = "layers.%d." % l; T[p + "attention.wqkv.weight"] = bf(R.standard_normal(((NH + 2 * KV) * 128, H)) * .02); T[p + "attention.wo.weight"] = bf(R.standard_normal((H, NH * 128)) * .02)
    T[p + "attention.q_norm.weight"] = f32(np.ones(128)); T[p + "attention.k_norm.weight"] = f32(np.ones(128))
    for nm in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"): T[p + nm + ".weight"] = f32(np.ones(H))
    T[p + "post_attention_residual.scale"] = f32(np.zeros(H)); T[p + "post_ffn_residual.scale"] = f32(np.zeros(H))
    if l == 0: T[p + "feed_forward.up.weight"] = bf(R.standard_normal((DI, H)) * .02); T[p + "feed_forward.down.weight"] = bf(R.standard_normal((H, DI)) * .02); continue
    T[p + "feed_forward.gate_kernel"] = bf(R.standard_normal((H, E)) * .05); T[p + "feed_forward.router_bias"] = f32(np.zeros(E))
    T[p + "feed_forward.expert_output_norm.scale"] = f32(np.ones((E, H))); T[p + "feed_forward.shared_expert_output_norm.scale"] = f32(np.ones(H))
    T[p + "feed_forward.shared_up_proj"] = bf(R.standard_normal((H, SI)) * .02); T[p + "feed_forward.shared_down_proj"] = bf(R.standard_normal((SI, H)) * .02)
    T[p + "feed_forward.up_proj"] = torch.from_numpy(R.integers(0, 256, (E, FI, H // 2), dtype=np.uint8)); T[p + "feed_forward.up_proj_scale"] = torch.from_numpy(np.full((E, FI, H // 32), 120, np.uint8))
    T[p + "feed_forward.down_proj"] = torch.from_numpy(R.integers(0, 256, (E, H, FI // 2), dtype=np.uint8)); T[p + "feed_forward.down_proj_scale"] = torch.from_numpy(np.full((E, H, FI // 32), 120, np.uint8))
os.makedirs(D, exist_ok=True); fn = "model-00001-of-00001.safetensors"; save_file(T, os.path.join(D, fn), metadata={"format": "pt"})
json.dump(C, open(os.path.join(D, "config.json"), "w")); json.dump({"weight_map": {k: fn for k in T}}, open(os.path.join(D, "model.safetensors.index.json"), "w"))
