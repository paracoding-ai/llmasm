# engine_oss — our own engine for gpt-oss-120b

Runs OpenAI's gpt-oss-120b (MoE, 36 layers, 128 experts, top-4, MXFP4 experts, Q8_0 attention) on CPU, without the baseline in
the inference path. It is the default model server of the `llmasm-v2` image (`/etc/llmasm/engine`: `asm` | `baseline`).

| file | what |
|---|---|
| `engine_oss.c` | loader, tile repack, decode + batched-prefill forward passes, sampler, job protocol (stdin/stdout) |
| `../kernels/mx4.asm` | hand-written hot kernel: MXFP4 expert rows x 15-bit activations (AVX-512 VNNI + VBMI) |
| `server.py` | OpenAI-compatible `/v1/chat/completions` on 127.0.0.1:8080: the model's own chat template (jinja2), KV-cache prefix reuse, harmony channel / tool-call parsing |
| `tok.cpp` | tokenizer helper (vocab-only load through libllama; no weights) |
| `ref.py` | independent float64 numpy forward pass — the correctness reference |
| `oracle.py`, `check.py`, `bench.py`, `template_check.py` | capture the baseline ground truth, compare, speed bench, prompt/token identity check |

## How it works
* **Weights stay at native size.** Experts are MXFP4 (4.25 bits/weight). At load they are repacked into 16-row transposed
  tiles: one `VPDPBUSD` computes 16 rows x 4 inputs against a broadcast activation dword, so there are no horizontal sums.
  Nibbles become int8 with one `VPERMB` (64-entry table that repeats every 16, so no masks); per-row exponents are stored
  pre-decremented so `e << 23` is the float scale.
* **15-bit activations.** Activations are quantised per 32-block to a 15-bit integer split as `128*hi + lo`; both int8 halves
  are multiplied against the same weight bytes. The kernels are memory-bound, so the second pass is almost free, and the
  result is ~100x closer to exact arithmetic than 8-bit activations (see Verification).
* **Decode** splits every phase of every layer across all threads; weights stream from memory once per token, in order, with
  software prefetch. Measured 150–177 GB/s in every kernel on c4-standard-32 — the memory-bandwidth limit of the shape.
* **Prefill** is cache-blocked: each chunk of 4 row groups is applied to every token of the batch (512) while it is in
  cache; tokens routed to the same expert share that expert's pass.
* **KV cache** is f16, grouped per kv head (contiguous streams); sliding-window layers read the last 128 positions.
* **Threads** meet at a leader-driven barrier (each worker writes only its own cache line), sleep between requests.
  Memory is interleaved across NUMA nodes on multi-node shapes.

## Verification (c4-standard-32, Xeon 8581C)
* `ref.py` vs engine, next-token top-5 log-probabilities: **0.0003 – 0.0006** mean abs error (the baseline engine: 0.044 – 0.066).
* Prompt rendering and tokenisation identical to the baseline on 15 conversations (tools, tool round trips, 3 effort levels).
* Through the gateway with tools: 22/22 on the qeval set (the baseline run the same night: 21/22).

## Speed
| shape | engine | prompt t/s | generation t/s (2k ctx) | generation t/s (10k ctx) |
|---|---|---|---|---|
| c4-standard-32 | the baseline | 75 | 26.6 | 19 |
| c4-standard-32 | engine_oss | 248 | 41.2 | 36.0 |
| c4-standard-96 | the baseline (-t 96 --numa distribute) | 284 | 27 | – |
| c4-standard-96 | engine_oss (48 threads) | 507 | 71.9 | 61.1 |

Generation on c4-standard-32 is at the memory-bandwidth limit (about 3.4 GB of weights per token); more speed there means
fewer bytes per token or a shape with more memory channels — the engine scales with them, the baseline does not.

## Not done yet
* Our own BPE tokenizer (today: libllama, vocabulary only).
* LM-head sketch (4-bit pre-pass + exact re-score of candidates): about +9% generation.
* AMX int8 tiles for batched prefill (prefill is compute-bound); EAGLE-3 / lookup speculative decoding (experts dominate, so the ceiling is ~1.5x).
* Streaming responses from the gateway.

## AIME 2026 I problem 15 on the 176-core box, 18 Nov 2026 (`bigbox/`)
c3-standard-176 Spot VM (Xeon 8481C, 4 NUMA nodes), engine_oss built at ca801a4 with `-march=sapphirerapids`, 88 threads,
MAXP 131072, greedy, reasoning high, plain prompt (no notes). `bigbox/run_cap.py` [OSS-CAP-V1] adds a think cap without
changing the engine: after 23 min still in the analysis channel it sends SIGUSR1 (CANCEL-V1; the cache is kept) and continues
with `<|end|><|start|>assistant<|channel|>final<|message|>`. The weights load straight from the mirror bucket in 47 s, and the engine loads and repacks in 3.6 s.
- 34,307 thinking tokens in 23 min, the thought was closed, and it answered **12** at once. The correct answer is 83. On this
  problem Gemma 26B answered 80, Muse Spark 2, and Beam and Gemma at 256K gave no answer.
- Speed: 25-26 t/s for the whole run (the 2K-token marks went from 77 s to 82 s apart as the context grew to 34K). This is
  well below c4-standard-96 (72 t/s at 2K). On this shape the engine interleaves memory across 4 SNC nodes and does not
  keep each thread's rows on its own node. Per-node placement is the obvious next step for this shape.
