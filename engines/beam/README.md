# engine_beam: Reflection Beam 1.0 (501B total, 23B active) on plain x86 CPUs

Our own engine for the NVFP4 release of Beam (Apache 2.0). It reads the Hugging Face safetensors files directly
(no Python at run time), one token at a time, AVX-512 throughout.

| file | what |
|---|---|
| `engine_beam.c` | the engine (C + AVX-512 intrinsics): loader, attention (QK-norm, RoPE/NoPE, output gate, sliding window), group router, NVFP4 experts, softcap |
| `kernels.S` | hand-written assembly row kernels: int8 rows and NVFP4 rows (`BEAM_ASM=1`) |
| `ref_beam.py` | plain numpy reference of transformers' `modeling_beam.py`, the answer key for checks |
| `bw.c` | memory read-bandwidth probe (node-local pinned threads) |
| `agent.sh` | VM startup script that keeps the weights in RAM and runs job scripts dropped into the bucket (iterate without reloading 294 GB) |
| `appliance3.sh` | VM startup script for the measured run (weights from GCS into a 2 MB-page tmpfs, variants, results back to GCS) |
| `stage-weights.yaml` | Cloud Build job that streams the 294 GB weights from Hugging Face into our bucket |

Build: `gcc -O3 -march=sapphirerapids -fno-strict-aliasing -pthread -o engine_beam engine_beam.c kernels.S -lm`
Run: `engine_beam WEIGHTS_DIR THREADS NGEN tok1 tok2 ...` with `BEAM_NUMA=1 BEAM_Q8=1 BEAM_ASM=1` for the fast path.

## Checks
- Layers 0-5 against `ref_beam.py` on real weights: hidden state within ~0.05% (BF16 rounding), identical experts and router weights.
- Full model: "The capital of France is" -> " Paris" (then "The capital of Germany is Berlin."); chat "What is 17 * 23?" reasons to 391.
- Assembly kernels vs double precision: max relative error 4e-5 over 200 random rows.

## Measured, 17 Nov 2026, c3-standard-176 Spot (2 x Xeon 8481C, 704 GB, 4 NUMA nodes), 32 generated tokens
| variant | 88 threads | 176 threads |
|---|---|---|
| V0 baseline (interleaved RAM, 16-bit attention, C intrinsics) | 8.78 t/s | 6.95 |
| V1 + per-node layout (each matrix split by rows over the 4 NUMA nodes, threads pinned) | 14.11 | 12.94 |
| V2 + int8 attention/dense/lm_head (one fp32 scale per 128) | 17.34 | 15.23 |
| V3 + hand-written assembly kernels | **17.95** | 13.20 |
| chat prompt (57-token prompt, 63 generated), V3 | 18.10 | |

Node-local read bandwidth: 457 GB/s (88 threads). V3 reads ~14.4 GB per token, so ~258 GB/s effective (~56%).
Weights GCS -> RAM: 36 s. Per-node copy + int8 conversion at start: ~3 s.

## Tuning round 2, 17 Nov 2026 (one live c3-standard-176 Spot VM, weights kept in RAM, 64 generated tokens, 88 threads)
| build | change | t/s |
|---|---|---|
| v3 | (same as V3 above, longer run) | 20.35 |
| v4 | two-level barrier, gate/up/activation fused | 20.47 |
| v5 | vector RMS norm, RoPE table once per token, router read as BF16 (exact) | 20.66 |
| v8 | router copied per node; dynamic row chunks tried (slower, default off) | 20.90 |
| v11 | expert combine + norm sum inside the down step; per-head q/k norm, RoPE and KV write inside attention | **21.17** |

Tried and measured as no gain: next-step L2 prefetch (moves time between steps; memory is already saturated),
CLDEMOTE on hand-off vectors, per-node streaming copies of the broadcast vector (small qkvg gain only),
hot 512-bit spin while waiting, dynamic per-node row chunks (8-25% slower).

What the step profile (`BEAM_PROF=2`) shows per token (47 ms): the big weight reads run at 85-94% of the
457 GB/s node-local probe (qkvg 93%, exp_gu 91%, exp_d 85%, lm_head 94%, o_proj 71%). An empty step costs 3.3 us.
Remaining: single-thread work 3.7 ms, the router step 2.7 ms (5 us when warm: it is slow only when it starts cold
after the attention block), uneven finish ~10% inside steps. Bytes per token ~15.7 GB, so the ceiling at this
bandwidth is ~29 t/s for one sequence; the next large step is reading each weight once for several tokens
(speculative/draft verification or batching), not faster single-token kernels.

## Multi-token passes, 17 Nov 2026 (v13-v15)
- Batched forward (`BEAM_SPEC=K`): up to 8 tokens per pass, each weight row read once for all of them. Prompt reading
  22.8 -> 43 tokens/s. Token streams are identical to one-at-a-time decoding (checked by md5 on 127 tokens).
- Copy-draft verification (guesses copied from earlier text, adaptive, `BEAM_MING=2`): on short chats only 24-37% of guesses
  are right, and each guessed token pulls in its own experts (8 -> 15-21 experts per layer), so it is slower there; with
  the notes in the prompt 51-76% are right (answers quote the notes) and decode holds ~19-21 tokens/s.
- Router fix: the router is F32 in the checkpoint; it is now a per-node matrix like the rest (one-token decode 20.9 -> 21.5 t/s).

## Our notes inside the engine (BEAM-NOTES-V1)
`notes/fleet-notes.md` (2,019 tokens) is read once; `BEAM_KVSAVE`/`BEAM_KVLOAD` keep its attention cache (860 MB) in RAM and
restore it in 0.25 s per question (exact: same tokens, same positions). `notes/eval.py` builds prompts and grades answers.
| 12 fleet questions | correct | answer length | time per question |
|---|---|---|---|
| Beam alone | 3 / 12 | ran to the 400-token cap | ~21 s |
| Beam + our notes (cached) | **12 / 12** | 74-217 tokens | 4-11 s (notes cost 0.25 s, not 50 s) |

## AIME 2026 I problem 15, 18 Nov 2026 (v16)
`BEAM_TMAX=s` (new): if Beam is still in its analysis channel after `s` seconds, the engine writes
`<|end|><|start|>assistant<|channel|>final<|message|>` for it, and `BEAM_ANS` limits the answer that follows (default 2500).
Run: plain prompt (no notes), reasoning effort 256, 88 threads, `BEAM_SPEC=4 BEAM_MING=2`, think cap 1380 s, answer cap 2000,
30-minute hard cap (`job-aime-p15.sh`). The same setup as Muse Spark on this problem.
- 19,356 tokens in 27 min (12.0 t/s). The thought was closed at 23 min after 17,350 tokens.
- No answer: in the final channel it kept reasoning (about how loops along the top edge split the grid) and used up all
  2,000 answer tokens without writing `Answer:`. The correct answer is 83. For comparison, Gemma 26B answered 80 and Muse Spark answered 2.
- Copy-draft guessing was the wrong choice for long reasoning: only 25% of guesses were accepted, and each pass pulled in
  11.8 experts per layer, so decoding ran at 12 t/s instead of the ~21 t/s of one-token decoding. Next time, run long
  reasoning without `BEAM_SPEC`. That gives about 29K thinking tokens in 23 min instead of 17K.
