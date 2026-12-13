# Muse Glimmer 30B on CPUs (engine_glimmer)

Meta's Muse Glimmer 30B (dense, Apache 2.0, BF16 checkpoint `meta-models/Muse-Glimmer-30B`), text model only, run by our
own C engine built from `engines/beam/engine_beam.c`. Same loader, thread pool, per-memory-node int8 weights, asm int8 kernel,
batched passes, copy-draft speculation and notes cache.

## Files
- `engine_glimmer.c`: the engine. Build: `gcc -O3 -march=sapphirerapids -o engine_glimmer engine_glimmer.c ../beam/kernels.S -lm -lpthread`
- `ref_glimmer.py`: plain numpy reference written from transformers' `modeling_muse_glimmer.py`. Use it to check the engine layer by layer (`GLIM_LAYERS=n GLIM_DUMP=1`).
- `fetch_glim.py`: range-fetch chosen tensors from Hugging Face into one small safetensors file, for local checks.
- `stage-weights.yaml`: Cloud Build job that streams the checkpoint into `gs://YOUR_BUCKET/glimmer-bf16/`. It fetches only missing or wrong-size files, uses pipefail, and verifies sizes.
- `agent_glim.sh`: test-VM agent (`startup-script-url`). It loads the weights into a hugepage tmpfs, then runs `ctl/job-*.sh`.
- `eval_glim.py`, `run_eval_job_glim.sh`: the 12 fleet questions from `engines/beam/notes`, with and without the notes.

## Model math (from modeling_muse_glimmer.py)
- 6656 hidden, 52 layers, 32 query heads / 2 KV heads, head 128, MLP 19968 (SiLU), vocab 202048.
- Layer pattern: 3 sliding-window layers (window 2048, RoPE theta 5e5), then 1 full layer (NoPE).
- Embedding, then a weightless RMS norm.
- Each layer: `x += CN(attn(CN(x)))`, then `x += CN(mlp(CN(x)))`.
  - CN is a centred RMS norm, `(1+w)`.
  - eps 1e-5 before the attention and the MLP, 1e-8 after them.
- q and k: weightless RMS norm per head; q is then scaled by 3.87.
- The attention output is multiplied by `sigmoid(gate_proj(h))` elementwise.
- Final RMS norm (weight `w`), then the logits: `20*tanh(logits*0.19611613513818404/20)`.

## Results (17 Nov 2026, c3-standard-176 Spot, 88 threads, weights split over the 4 memory nodes)

| setting | weights read per token | one conversation | prompt reading |
|---|---|---|---|
| int8 (GLIM_Q8=1 GLIM_ASM=1 GLIM_NUMA=1) | 27.3 GB | 15.4 t/s (about 92% of the 457 GB/s memory speed) | 50 t/s |
| int8 + 4-bit MLP (add GLIM_Q4=1) | 18.9 GB | 19.4 t/s | 51 t/s |

- **Correctness**
  - The engine matched the numpy reference to 6 digits through 4 layers, including the first full-attention layer.
  - On the full model, int8 and exact BF16 give the same top tokens.
  - Answers were "Paris", a correct Rayleigh-scattering explanation, and a working code rewrite.
- **Copy-draft speculation** (GLIM_SPEC=4..7) gives exactly the same tokens.
  - Plain chats: 1.04 to 1.14× faster.
  - With the notes, 58 to 79% of drafts are accepted, giving about 17 to 21 t/s.
- **Notes test** (fleet notes as the system message, read once and cached; see `results-2026-11-17.txt`):

  | setting | with notes | without notes |
  |---|---|---|
  | int8 | 12/12 | 3/12 |
  | 4-bit MLP | 12/12 | 2/12 |

  Beam scored the same: 12/12 with notes, 3/12 without.
- **4-bit cost:** it is round-to-nearest with groups of 32. Answers stay correct, but the code rewrite became weaker: it kept the short variable names.
