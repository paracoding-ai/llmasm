# Muse Spark Open 816B-A42B on CPUs (engine_spark)

Meta's Muse Spark Open, text model only, from Red Hat's ungated 4-bit copy:
`RedHatAI/Muse-Spark-Open-816B-A42B-MXFP4xFP8` (Muse Model License).
- Experts: MXFP4 (E2M1 codes, one E8M0 scale per 32).
- Attention and expert projections: FP8 E4M3, with one BF16 scale per 128x128 block.
- Router: F32. Embedding and lm_head: BF16.

Meta's own NVFP4 copy is gated: it needs a license click-through with personal details and a Hugging Face token.

## Model math (from transformers' modeling_muse_spark.py)
- Size: 8192 hidden, 62 layers, 128 query / 16 KV heads, head dim 64.
- Layer pattern: sliding window 2048 with RoPE (theta 5e5); every layer with l % 4 == 1 is full attention (NoPE).
- Experts: 256 per layer, top 8, sigmoid router scaled by 0.1768, plus a correction bias.
- Experts work in a 4096-wide space: pre_expert_proj, then a centred norm. Each expert output gets an input-scaled norm.
- Mixing back: post_expert_proj, then an input-scaled norm. A residual gate per dimension:
  `alpha*x + beta*h`, with `beta = sigmoid(g/0.3)` and `alpha = sqrt(max(sigmoid(-g/0.3)*(1+beta), 1e-3))`.
- Attention: q and k get a weightless norm per head, q is scaled by 5.473, and the output gets a norm per head.
  Then a sigmoid gate, then o_proj. A weightless norm (eps 1e-8) follows.
- Logits: `20*tanh(0.1768*logits/20)`.

## Files
- `engine_spark.c`: the engine.
  - Same thread pool, per-memory-node row parts and batched passes as `engines/beam/engine_beam.c`; union of experts and copy-draft speculation are included.
  - FP8 trick: put the 7 magnitude bits under an fp16 exponent and the value is exactly E4M3/256, so the 256 goes into the scale.
  - `SPARK_CONSUME=1` deletes each weight file as soon as its rows are copied into per-node memory. The 453 GB of files and the 445 GB of copies do not fit in 704 GB together.
  - Prompts come from a jobs file, all in one process. The K/V of the prefix shared with the previous prompt is kept.
- `ref_spark.py`: plain numpy reference.
  - The engine matched it to 6 digits on layers 0 (sliding) and 1 (full), with the same 8 experts and the same router weights.
- `fetch_hf.py`: range-fetch chosen tensors into a small safetensors file, for local checks.
- `stage-weights.yaml`: Cloud Build copy into `gs://YOUR_BUCKET/spark-mxfp4/`.
  - It is resumable and only fetches files that are missing or the wrong size.
  - Use about 6 parallel streams. At 32-48 streams Hugging Face dropped long downloads and 13 files came out short; a rerun fixed them.
- `agent_spark.sh`, `spark_job1.sh`: test VM agent and the job.

## Results (18 Nov 2026, c3-standard-176 Spot, 88 threads, 4 memory nodes)
- Load: 423 GB of files into RAM in 60 s. Copied into per-node memory in 6.5 s, with 439 GB of files released.
- One conversation:
  - 10.3 tokens/s on a short chat.
  - 7.4-9.4 t/s at 2-3K tokens of context.
  - Prompt reading 20-22 t/s, in batches of 8.
- Per pass, from SPARK_PROF (ms): q/k/v/gate 24, o_proj 12, experts 28+17, projections 6+6, head 4, router 2. That is about 100 ms per token.
- Answers:
  - "Paris".
  - AIME 2026 I problem 1, solved correctly (277) both with the contest-math notes and without (reasoning medium).
  - Clean worked solutions.
- Copy-draft speculation: 32-36% of guesses accepted, about 1.2 tokens per pass.
