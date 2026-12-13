# engine_ergo — our own CPU engine for Amazon Ergo (1.1T MoE, MXFP4)

Amazon Ergo (Dec 2026, open weights, Amazon Ergo Open-Weights License): 64 layers, hidden 8192, 64/8 heads of 128, one dense layer
(relu², 32768), 63 MoE layers (256 experts top-8, sigmoid routing with a bias, routed scale √8, relu² experts of 4096 with a learned
RMSNorm per expert, a shared expert of 8192 with its own RMSNorm), sandwich norms with learned residual gates, 3 sliding (512, RoPE)
: 1 global (no position embedding) attention layers, q/k RMSNorm, vocab 262144. 1.1T parameters, 55B active per token.

| file | what |
|---|---|
| `engine_ergo.c` | loader (safetensors shards, streamed), repack, forward (batched prefill + decode), sampler, job protocol |
| `tiny_check.py` | correctness: a tiny random model with the real architecture, written in Ergo's MXFP4 layout and the Ergo-bf16 layout, run through the official transformers `ErgoForCausalLM` and through the engine |
| `gen_check.py` | greedy generation == argmax of the batched pass; prefix reuse (`keep`) gives the same tokens |
| `nib.py` | the MXFP4 layout checked against Amazon's BF16 release (low nibble = even input, rows = outputs, e8m0 bias 127) |
| `mirror.sh` | Hugging Face -> gs://YOUR_BUCKET/ergo/mxfp4 (streamed, 626 GB) |
| `agent_ergo.sh`, `launch.sh` | the Spot test box (c4d-highmem-384, 2 sockets, 3 TB, no public address, hard stop) and its GCS control channel |
| `ergo_run.py` | client on vmcp: tokenizer + chat template, jobs out, tokens back, qeval grading |

## Design
* Experts stay MXFP4 (4.25 bits): 16-row transposed tiles, nibbles -> (2·fp4 + 12) by VPSHUFB, VPDPBUSD against 15-bit activations
  (two int8 passes), the +12 offset removed with the activation block sum. The bf16 matrices (attention, shared expert, dense
  layer, LM head) become per-32 int8 with an f32 scale. About 41 GB is read per token (18 GB experts + 23 GB Q8).
* **Per-socket placement [NUMA-V1]:** every matrix is split by 16-row groups across the threads; each thread's share of every
  matrix lives in its own arena, mbind'ed to the node of its CPU and filled by that thread. Threads are dealt round-robin over the
  nodes (first hyperthreads first). A two-level barrier (per-node counter, then one global counter) keeps cross-socket traffic to
  one line per node.
* Batched prefill: 32 tokens per pass; tokens routed to the same expert share that expert's pass.

## Verified (vmcp, 1 Dec 2026)
* tiny model vs official transformers (fp32, same Q8 weights): top-1 39/40, logit error ≈ 0.003 (the one miss is a router near-tie);
  covers sliding window crossing, global layers, two prefill chunks.
* greedy decode == batched argmax; prefix reuse; two-node barrier (ERGO_FAKENODES=2).

## On the Spot box, 1 Dec 2026 (c4-highmem-192: 2 x Xeon 8581C, 4 SNC nodes, 1.5 TB; 52 min of Spot time in 5 runs)
* Load: 600 GB streamed from the bucket and repacked in 110 s.
* Next-token check on a known text: top-1 122/136, top-5 133/136.
* qeval `topo` (code, hidden tests): **pass**, 961 tokens. qeval `trailing` (math): **pass** (405), 575 tokens.
* Memory probe (each thread reads its own arena): 650 GB/s at 128 threads, 685 at 192, 718 at 192 with KS=2.
* Writing speed (topo prompt, greedy, 160 tokens), engine steps:

| engine | 96 thr | 128 thr | 192 thr |
|---|---|---|---|
| V1 (serial vector steps) | 9.20 | 9.52 | 7.15 (KS=2: 7.68) |
| PAR-V1 (vector steps on all threads, local router) | 10.33 | 9.92 | – |
| + BAR-V2 (per-node release flags: barrier 30 us -> 3.7 us) | – | **10.62** | – |

  At 10.6 t/s the matrix phases run at ~525 GB/s (probe: 650); the rest is ~13 ms per token of small steps and ~1,100 barriers.
  Both hyperthreads per core (192 threads) raise raw bandwidth but slow decoding (more barrier and small-step cost).
* Prompt reading: 52 t/s (AMX on the dense matmuls; experts still VPDPBUSD, 32-token batches).

## Prompt reading (prefill), 1-2 Dec 2026
* [PREFILL-V2] up to 1,024 tokens per pass (ERGO_PB, default 512; the agent runs 1,024): each expert's weights are read once per pass.
* [BF-V1] AMX-BF16 for batched matmuls: MXFP4 -> bf16 exactly (fp4 value, block exponent added to the bf16 exponent), Q8 -> bf16;
  each 16-row unit decoded once into L2, up to 64 tokens accumulate in fp32 tiles over the whole row (no per-32 epilogue).
  The int8-AMX version (AMX-V1, AMX-EXP-V1/V2) is kept (ERGO_BF=0) but gains little: MXFP4's per-32 scales force a float step
  after every small tile product.
* [ATT-AMX-V1] prompt attention on AMX-BF16 tiles: bf16 KV copies in tile order, S = Q.K^T, masked two-pass softmax, O = P.V.
* Decode is unchanged (15-bit integer path); prompt passes use bf16, like the transformers model in bf16.
* tiny model, max |logit| vs transformers: int path vs fp32 0.31 (38/40 top-1); bf16 matmuls vs transformers-bf16 0.36 (39/40).
* Spot (c4-highmem-192, 128 threads, 1,024-token passes): next-token check 122/136 (same as the integer path);
  4,096-token prompt **118 t/s** (was 56 at 512 tokens/pass with the old attention), 16,384-token prompt **113 t/s**;
  qeval `trailing` through the new prompt path: ANSWER 405, correct; decode 10.2 t/s.
  Per prompt token: experts 4.7 ms, o-proj 0.9, qkv 0.7, attention 0.2 (4K) / 0.7 (16K), small steps ~1.8.

## Prompt reading, round 2 (2 Dec 2026; Spot runs 8-10, 25 min)
* [PK-V1] activations for AMX in packed tile order (16 tokens x 32 values per KB); [BF-V2] 2x2 register blocking (two weight
  units x two token groups, 4 accumulators) - on the real box 109 vs 101 t/s without it; [BF-V3] experts with < 8 tokens stay on
  VPDPBUSD straight from MXFP4 (no decode); [ROUTER-AMX-V1] router on AMX-BF16 from its exact bf16 weights (0.41 -> 0.07 ms per
  prompt token); top-8 per token on all threads (0.21 -> 0.02 ms); [RINV-V1] per-token RMS factors reduced once and shared.
* `amxmb.c`: on this CPU one TDPBF16PS takes ~30 cycles; with two tile loads from L2 per multiply, ~100. The expert kernel is
  bound by tile loads + the MXFP4 -> bf16 decode (~100 cycles per 512 weights), not by the multiplies.
* 2,048-token passes were slower than 1,024 (buffers fall out of cache); default ERGO_PB is 1,024.
* Final build (run 10): next-token check 122/136 (unchanged); 4,096-token prompt **116 t/s**; 16,384-token prompt **111.6 t/s**;
  qeval `topo` through the new path: pass (717 tokens, decode 8.8 t/s at ~900 context).
  Per prompt token at 4K: experts 5.4 ms, combine 1.1, o-proj 0.6, relu2+quant 0.5, qkv 0.45, attention 0.18, rest ~0.5.
* Not explained yet: MoE combine 1.1 ms vs 0.5 in run 7; decode 8.8 t/s here vs 10.2 in run 7 at similar context.
