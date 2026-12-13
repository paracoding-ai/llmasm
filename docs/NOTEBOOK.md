> This is the lab notebook as it was kept, moved here from the top of the lab repository (then called asm-engine).
> File paths were updated to this repository's layout, and the engine we measured against is called "the baseline".
> The gateway, appliance image and service units it mentions are not part of this repository.

# paracoding (repository: asm-engine)

**Names.** The engine is **paracoding**: an x86-64 assembly inference engine. The engine with its in-RAM knowledge base,
gateway and tools attached is **paracoding-ai**. A model served by it is `paracoding-<model>`:

| name | model | engine binary | state |
|---|---|---|---|
| `paracoding-gpt120b` | gpt-oss-120b (MXFP4) | `build/paracoding-gpt120b` (= `engine_oss`) | in service |
| `paracoding-gpt20b` | gpt-oss-20b (MXFP4) | `build/paracoding-gpt20b` (= `engine_oss20`) | builds; see results/ for tests |
| `paracoding-gemma31b` | Gemma 4 31B (Q4_0) | `build/engine_gemma` | lab engine |
| `paracoding-nemotron120b` | Nemotron 3.5 Super 120B | (nemotron/) | lab work |

The gateway answers to `paracoding-gpt120b` and still accepts the older `llmasm-gpt-oss-120b`. Services (`llmasm-*`), paths
(`/opt/llmasm`) and settings (`LLMASM_*`) keep their names until they are renamed together with the control plane.

The rest of this file is the original lab notebook (Plan A).

An x86-64 assembly inference engine for open-weight LLMs on start/stop cloud CPUs. Plan: lake
`shared/asm/PLAN-A.md`. Everything here was measured on GCP **c4-standard-16 spot** (Xeon Platinum
8581C, Emerald Rapids, 8 cores / 16 threads, 60 GB) with DeepSeek-R1-Distill-Llama-8B Q4_K_M.

## The chip, as measured (not as marketed)

| what | number | how |
|---|---|---|
| ISA | AVX-512 F/BW/DQ/VL/VNNI/BF16/FP16/VBMI/VBMI2/BITALG/VPOPCNTDQ/IFMA, AMX-TILE/INT8/BF16, CLDEMOTE, MOVDIR64B | /proc/cpuinfo (no GFNI, no AMX-FP16, no WAITPKG) |
| caches | L1d 48 KB 12-way, L1i 32 KB, L2 2 MB 16-way per core, L3 260 MB visible (whole socket, shared with other tenants) | sysfs |
| DRAM read, 16 threads | **125-131 GB/s** | `kernels/rd.asm` + `bench/bw.c`, per-thread timing, 4 GB, 2 MB pages |
| DRAM read, 1 thread per core (8) | 71 GB/s, prefetch t0/t2 at any distance does not raise it | same |
| DRAM read, 1 thread | 19 GB/s (latency-bound) | same |
| L3-resident read (64-128 MB), 16 / 8 threads | 250 / 130 GB/s -- only ~2x DRAM | same |
| prefetchnta while streaming | **halves** bandwidth (47-70 GB/s) -- never use it for weights | same |
| 2 MB pages | +1-2% streaming; free, use them | same |
| AMX int8 TDPBSSD | **38.9 TOPS** (5.03/core = 1024 MAC/cycle at ~2.46 GHz, 16-cycle throughput); HT adds nothing | `bench/amx.c` |
| vCPU topology | CPU 2k and 2k+1 are hyperthreads of core k | lscpu |

### What that means
1. **Bandwidth comes from memory-level parallelism, not from the DRAM.** One thread per core caps at
   ~71 GB/s whatever you prefetch; both hyperthreads per core reach 125. Every streaming kernel must
   run on all 16 hardware threads.
2. **Dense instruction streams starve the memory system.** A kernel with ~60 uops per 144-byte block
   only keeps ~18 lines in flight inside the 512-entry ROB: latency-bound. Software prefetch
   (prefetcht0, 2-4 KB ahead) decouples memory parallelism from the ROB: our Q4_K kernel went
   82 -> 114 GB/s from three prefetch instructions per block.
3. **The 260 MB L3 is not a magic tier** (2x DRAM), but a whole small draft model, the KV cache and
   all activations fit in it.
4. **AMX is ~300x more compute than one decode stream needs.** It only pays when several tokens share
   each weight read (batching, speculative verification).

## Kernel 1: Q4_K x Q8_K matvec (`kernels/q4k.asm`)

Reads GGUF block_q4_K unchanged (no repack, zero extra bytes). Integer inner loop:
nibbles -> `vpmaddubsw` (u8 q x s8 x) -> `vpmaddwd` with 6-bit sub-block scales expanded by one
`vpermb` each (AVX-512 VBMI, zero-masked to int16) -> one `vcvtdq2ps` + one FMA per 256 weights.
Scale/min unpack runs in scalar registers (ports 1/6 stay free while 512-bit ops own 0/5).
Min term via precomputed per-sub-block activation sums.

| | result |
|---|---|
| correctness | 16,384 rows across 3 real tensors vs double reference: rel RMS error **3e-7** (float rounding) |
| all 192 Q4_K matrices of the model (3.36 GB), 16 threads, one spin-barrier per matrix | **114.3 GB/s = 29.4 ms per token** (91% of measured streaming peak) |
| same, no software prefetch | 82.5 GB/s |
| same, 8 threads (one per core) | 64.5 GB/s |
| the baseline's operator benchmark, MUL_MAT q4_K 4096x14336 n=1 (33 MB matrix, cache-resident) | 81.5 GB/s equivalent |
| the baseline end-to-end decode, all tensor types, `--repack 0` | 15.64 t/s (~72 GB/s average) |

Projection (not yet measured end to end): Q6_K tensors (1.26 GB) at the same rate + attention
-> ~41 ms/token -> **~24 t/s vs the baseline 15.6**.

## Kernel 2: Q6_K x Q8_K matvec (`kernels/q6k.asm`)

Reads GGUF block_q6_K unchanged. The 4+2-bit fields are rebuilt with `vpsllw`/`vpandd`/`vpternlogd` (imm 0xF8);
6-bit codes are used UNSIGNED in `vpmaddubsw` and the -32 offset is folded in exactly via per-16 activation
sums (`32*sum sc*bsum16` subtracted before the single float convert). Int8 scales are sign-extended and spread
with `vpermw`. Correctness: 136,448 rows (incl. the 128,256-row lm_head) vs double reference, rel RMS err 4.4e-7.

| per token, 16 threads | matrices | bytes | ms | GB/s |
|---|---|---|---|---|
| Q4_K | 192 | 3.360 GB | 30.16 | 111.4 |
| Q6_K | 33 | 1.257 GB | 11.13 | 112.9 |
| **all weights** | 225 | 4.616 GB | **40.74** | **113.3** |

## Engine v0 (`engines/llama8b/engine.c` + both kernels): end to end

C glue (SPMD over 16 threads, spin barriers, rows split per matvec): token_embd dequant lookup, RMSNorm,
Q8_K activation quantization shared by every matvec reading it, RoPE with llama3 rope_freqs, GQA attention
(32 q heads / 8 kv heads, f32 KV cache), SwiGLU, lm_head, greedy argmax. Prompt fed one token at a time.

Greedy output vs the baseline engine, prompt "The capital of France is Paris. The capital of Germany is":
- ours: " Berlin. The capital of Italy is Rome. The capital of Japan is Tokyo. The capital of South Korea is Seoul. The capital of the United States is Washington D.C. The capital of the United Kingdom is London. / / Okay, so I need to figure out the capitals of several countries. Let me start by recalling what I"
- the baseline: identical except "Washington**,** D.C." (one token: f16 vs f32 KV cache / summation order), then re-converges.

**Race -- same VM, same session, same model, 128 generated tokens:**

| | tokens/sec |
|---|---|
| **asm-engine v0** | **22.03, 21.70** |
| the baseline engine `--repack 0` (its fastest) | 15.44 |
| the baseline default (AMX repack) | 13.82 |

= **1.42x the baseline's best config, 1.58x its default.** The weight stream alone is 40.7 ms (24.5 t/s ceiling at
this bandwidth); the remaining ~4.5 ms/token is serial glue on thread 0 plus ~10 barriers per layer.

## Kernels 3-4: batched AMX (`amx/`) -- design pass in C + AMX intrinsics (tile ops are 1:1 instructions)

AMX needs one int8 grid per accumulation run; Q4_K has 8 sub-block scales per 256 weights. Re-gridding the exact
Q4_K values onto one int8 step per (row, 256-block) costs 0.7-1.3% relative error (`research/i8err.py`, checked
in-kernel vs exact Q4_K math). Kernel 3 decodes nibbles -> int8 per pass through a per-sub-block 16-entry
codebook (`vpshufb`); its decoder costs ~200 cycles per block and caps it at 7.8x. Kernel 4 packs weights ONCE
at load into AMX tile order (int8, 6.07 GB for the Q4_K part, packed in 0.26 s) and runs pure tile math with
2x2 register blocking (tile registers are not renamed: a reload waits for in-flight readers).

All 192 Q4_K matrices per pass, 16 threads (8 threads is exactly half: the limit is per-thread stalls, not the AMX unit):

| tokens per weight read | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| pass time (ms) | 87.7 | 128.0 | 218.7 | 410.9 | 891.4 |
| token-passes/s (batch-1 asm = 33) | 365 | 500 | 585 | **623** | 574 |
| speedup vs one token at a time | 11.0x | 15.1x | 17.7x | **18.8x** | 17.3x |

~19% of the measured 38.9 TOPS AMX peak: remaining limits are the per-(row,256) float rescale after every
4 TDPs and activation tiles re-read from L2/L3 at large B. For scale: the baseline prompt processing is 172 t/s
whole-model; this is ~623 token-passes/s on 73% of the model's bytes.

### Kernel 5 + hardware counters (session 8)

`kernels/q4kdec.asm`: Q4_K -> AMX int8 decoder in assembly (fixed-point codebooks for all 8 sub-blocks in 4 zmm
passes, one `vpshufb` per 64 weights straight into the A tiles): 21.5 ns/block vs 39.2 for the C decoder.
Kernel 5 runs the 2x2 AMX loop from NATIVE 4-bit Q4_K (half the bytes of kernel 4, no packed copy), 0.76-1.30%
vs exact Q4_K -- identical to kernel 4.

The VM was recreated with `--performance-monitoring-unit=standard` (enhanced is refused on c4-standard-16) and
profiled with `perf stat` (`exe.amx_busy`, `resource_stalls.sb`, `cycle_activity.*`, `l1d_pend_miss.fb_full`, TopdownL1).
Kernel 4 at B=256 BEFORE: AMX busy ~12% of core cycles, **store buffer full 37% of all cycles**, L1-miss stalls 22%,
fill buffers full 16%, 71% backend-bound. Cause: results written transposed, one 4-byte store per cache line at a
57 KB stride (a read-for-ownership miss each). Fix: outputs written [row][token], whole lines. AFTER:

| tokens per weight read | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|
| kernel 4, int8 packed: token-passes/s (x vs batch-1) | 418 (12.6x) | 642 (19.3x) | 852 (25.7x) | 1021 (30.8x) | **1059 (31.9x)** |
| kernel 5, asm decode from 4-bit: token-passes/s | 290 (8.7x) | 481 (14.5x) | 698 (21.0x) | 884 (26.7x) | 917 (27.7x) |

Store-buffer stalls 37% -> 20%; L1-miss stalls now the top item (activation tiles re-read from L2 at large B).

### Quality: perplexity (wikitext-2 test, ctx 512, 8 chunks, second half of each chunk scored -- the usual method)

| path | PPL | vs the baseline |
|---|---|---|
| the baseline engine | 14.8046 +/- 1.05 | -- |
| asm-engine exact path (batch-1 asm kernels, f32 KV) | 14.8651 | +0.41% |
| asm-engine AMX batched path (int8 re-grid, AMX lm_head) | 14.9707 | +1.12% |

The AMX path's int8 re-grid costs ~0.7% PPL vs our exact path; all three are inside the baseline's own error bar.
Scoring 4,096 tokens took 10.5 s on the AMX path vs 187 s on the exact path (`bench/pplrun.sh`, `engine1` modes 2/3).

### Engine v1 prefill and the AMX deep-dive (sessions 9-12)

**Prefill end to end (512-token prompt, same VM):** asm-engine **561.9 t/s** vs the baseline pp512 173.5 (default) /
157.3 (`--repack 0`) = **3.24x**. Path: Q6_K packed to AMX tile order too (6.98 GB int8 total, 0.7 s), token-major
AMX output written as whole lines, AVX-512 quantize + dword-gather VNNI layout, transposed key cache written in
whole lines (gathers), attention as 4-query-head x 16-key FMA blocks over the transposed cache, `vscalefps`-based
exp for softmax/SiLU, RoPE table. Phase times 1962 -> 911 ms: attention 987 -> 174, quantize+VNNI 144 -> 35,
rope+kv 225 -> 11, silu 77 -> 10, AMX matmuls 658 -> 653 (now 72%). Output tokens identical across every step.
Quality note: on a short prompt the AMX-prefilled continuation matches the exact path for 5 tokens, then takes a
different plausible route (int8 re-grid noise flips a close greedy choice). Perplexity not yet measured.

**Topology correction (important):** on c4-standard-16, vCPU k and k+8 are hyperthread siblings (thread_siblings_list
0,8 / 1,9 ...), NOT 2k/2k+1. Every earlier "8 threads = one per core" run was really 4 cores x 2 threads. Re-measured
with correct pinning: **one thread per core reads DRAM at 126 GB/s** (the "71 GB/s, hyperthreads required" finding was
wrong); the pure 2x2 AMX tile loop with L1 operands reaches **85% of peak (33 TOPS) on 8 cores**.

AMX microbenchmarks (`bench/amxsched*.c`): 2x2 schedule with tile loads from L1 = 100% of peak on 1 thread/core,
64% with 2 threads/core (hyperthreads hurt AMX); accumulator store+zero every 16 TDP costs ~16%; data pattern does
not throttle (random int8 = constant), but all-zero tiles run 33% faster (the TMUL skips zeros).

Cost breakdown of kernel 4 at B=512 on 8 real cores (548 ms; ablation knob AMX_ABL): float rescale 161 ms,
activation tiles from L2/L3 106, weight-tile stream 51, prefetch issue 38, tile stores 28, pure tile math 192.
Kernel 6 (RB=8 row-pair blocking per 256-block + rescale software-pipelined into the TDP stream): correct, but
only 506 ms (-8%): the compiler/in-order retirement still serialises the rescale behind AMX. Next: hand-written
asm for the tile loop with explicit interleaving, verified with exe.amx_busy.

### AMX ceiling ladder and kernels 7-8 (session 13)

Microbenchmarks (`bench/amxsched4.c`, `amxsched5.c`; 8 threads pinned to CPUs 0-7 = one per physical core):

| operand placement (2x2 schedule, store/zero every 16 TDP) | % of AMX peak |
|---|---|
| A and B tiles in L1, no rescale | 83-84% |
| + float rescale done after the stores (serial) | 53% |
| + rescale of the previous group interleaved 4 rows per K-chunk | **82-83%** (overlap works) |
| A from a 1 MB L2 buffer, B in L1 (+ interleaved rescale) | 70% |
| ... + prefetcht0 of the next 8 KB of A into L1 | 59% (the prefetch issue hurts) |
| A and B both from L2 | 49% |

Kernel 6 ablations explained its small gain: the interleave works, but its 512 KB accumulator lives in L2, so
every rescale is an L2 read-modify-write (171 ms). Kernel 7 reorders loops so the accumulator (RB x 4 KB) is in
L1, the activation tiles for one (256-block, token pair) are reused RB times from L1, and the weights for the
row-pair block (<= 1 MB, all K) stay in L2: correct (0.745-1.374% vs exact Q4_K), **498.6 ms at B=512 on 8
cores** (k4 548, k6 521) = ~32% of peak vs a ~70% ceiling for this operand placement. Kernel 8 (k7 + L1 prefetch
of the next row pair) 531 ms. The remaining 2x is not yet explained -> next: perf counters on k7 itself.

### Kernels 9-10 and what limits the real kernel (session 14)

perf on kernel 7 (CPUs 0-7, B=512): AMX busy 27% of cycles, **L1 fill buffers full 36%**, hottest instruction an
activation `tileloadd`. Kernel 9 (1x4 tile shape: one weight tile feeds 4 token tiles, half the L2-sourced tile
loads) and kernel 10 (weights re-laid as one sequential stream in kernel 7's visiting order) are correct but land
at the same ~500 ms / 31-33% of peak. Every matrix shape gives ~32% (ffn_gate 32, attn_q 32, attn_k 28, ffn_down 27):
it is the kernel, not imbalance. Kernel 7 ablations on ffn_gate: as-is 33%, activations forced to L1 38%,
**weights forced to L1 53%**, both 61% (microbench with the same tile code: 82%), no rescale 40%.
So: weight tiles sourced from L2 cost ~20 points more than the microbenchmark ladder predicts, and the kernel's own
bookkeeping (output gathers, accumulator RMW, prefetch issue, pointer math) costs ~20 more. Next: the tile loop and
its bookkeeping in hand-written assembly with explicit scheduling, measured against the 61% / 82% references.

### Speculative decoding (session 17) -- `engine1` modes 5/6

Prompt-lookup drafts (latest earlier occurrence of the last 3/2/1 tokens; up to 15 proposed tokens), verified in one
batched AMX pass; accept the agreeing prefix plus the model's own next token. Output is **identical** to plain AMX
greedy decoding on all three prompts (per-token-deterministic numerics). 128 generated tokens, same VM:

| prompt | tokens/pass | spec total (incl. prefill) | plain AMX greedy | batch-1 exact generation |
|---|---|---|---|---|
| repetitive capitals list (211 tok) | 1.05 | 13.9 s | 13.9 s | 21.9 t/s |
| wikitext (300 tok) | 1.17 | 13.0 s | 14.2 s | 21.6 t/s |
| C++ source (400 tok) | **1.86** | **8.8 s** | 14.4 s | 20.9 t/s |

Not yet a win for one user: the reasoning model's output (its own "Okay, so I need to..." thinking) rarely repeats the
context, and an AMX verification pass padded to 32 tokens costs ~110 ms vs 45 ms for one batch-1 token, so it needs
>= ~2.5 accepted tokens per pass. Needs (1) a real draft model and (2) a small-batch verifier (the 4-bit asm matvec
extended to 4-8 tokens per weight read: ~1.5-2x the cost of one token instead of ~2.5x).

### Precomputed-constant decoder + Q4P panels + kernel 14 (session 17)

`q4k_dec_group_pc`: per-(row,256) fixed-point codebook constants computed at load with the decoder's own float ops
(bit-identical tiles) -> 11.1 ns/block vs 21.5 (2x). Q4P layout: per (row group, 256-block) one record of nibbles |
constants | steps = 164 B per 256 weights, one sequential stream per row group. Kernel 14 (AMX fed by the asm decoder
from Q4P): 90.9 ms at B=32 / 121.3 at B=64 vs the int8 copy's 80-88 / 108, with **37% fewer bytes (3.83 vs 6.07 GB)**.
Parity, not yet a win, but it is the lower-memory way to run the AMX path.

### Serving v2 (session 17): small-count routing + tiled key cache

Key cache re-tiled as [layer][kv head][pos/16][dim][16] (16 positions x 128 dims contiguous) so attention reads are
sequential; <=2 streams decode on the batch-1 asm path instead of AMX padded to 32. Same VM, the baseline from session 16:

| streams | v1 t/s | **v2 t/s** | the baseline | v2 / the baseline |
|---|---|---|---|---|
| 1 | 8.5 | **22.5** | 12.3 | **1.83x** |
| 2 | -- | 22.3 | -- | -- |
| 8 | 64.0 | **70.0** | 62.0 | 1.13x |
| 16 | 112.6 | **130.7** | 103.0 | 1.27x |
| 32 | 195.8 | **227.7** | 129.9 | **1.75x** |

Attention per decode step at 32 streams 26.2 -> 17.3 ms; prompt phase 615-648 t/s. Stream 0's tokens identical on
the batch-1 and AMX paths for the first 16 tokens checked.

### Multi-user serving (session 16) -- `engine1` mode 4, same shape as the baseline's batched benchmark

N concurrent conversations, 128-token prompts, 64 greedy tokens each; per-stream KV caches; prompt phase batched
through AMX (up to 512 tokens per pass across streams); every decode step = one token per stream through the
batched AMX path (padded to 32) with AMX lm_head. Same VM, same session as the baseline:

| streams | asm-engine generation t/s (aggregate) | the baseline S_TG t/s | ratio | asm prompt t/s | the baseline S_PP t/s |
|---|---|---|---|---|---|
| 1 | 8.5 | 12.3 | 0.69x | 484 | 164 |
| 8 | 64.0 | 62.0 | 1.03x | 522 | 177 |
| 16 | 112.6 | 103.0 | 1.09x | 524 | 173 |
| **32** | **195.8** | **129.9** | **1.51x** | **545** | 174 |

Stream outputs are identical whether a stream runs alone or with 31 others (isolation verified on streams 0-2).
Decode step at 32 streams (165 ms): AMX matmuls 112.5 ms (int8 copy = 7 GB per step; 4-bit would be 37 ms floor),
attention 26.2, rope+kv 5.1, quantize 4.3, other ~3, lm_head ~14. Small stream counts pay for 32 (padding):
routing <=2 streams to the batch-1 asm path (22 t/s) is the obvious fix.

Kernel 12 (decode 4-bit -> int8 A tiles into an L1 double buffer with the asm decoder, AMX from L1): correct
(0.756-1.296%) but 114 ms vs k4's 84 ms at B=32: decode-bound (~53 cycles per 256-weight block) and not overlapped.
Needs a ~3x faster decoder -- precompute the per-(row,256) fixed-point codebook constants at load (+22% bytes,
vs +100% for the int8 copy) so the decoder skips the scalar unpack and float math.

### The plateau (session 15) -- why not hand-written asm for the AMX kernel

Full attribution on ffn_gate (kernel 7, % of 38.9 TOPS): baseline 33; no prefetch issue 34 (+1); no output
gathers 37 (+4); no float rescale 39 (+6); **weight tiles forced into L1 52 (+19)**; both operands in L1 60.
Tried against the dominant (memory-side) cost: TILELOADDT1 for weight tiles +3 pts (530 -> 494 ms over all
matrices); sequential panel layout (k10) 0; prefetching the whole next row-pair block into L2 spread across the
current block's 16 sweeps (k11) 0 (30-33%). Conclusion: instruction scheduling/bookkeeping is ~11 points in total;
the ~20-point loss is in how weight tiles move from L2 into the tile unit, which hand-scheduled assembly does not
change. The AMX GEMM stays at ~32% of peak (~500 ms for B=512 over all Q4_K matrices) until a different data-flow
idea (not a different instruction order) is found. Engine prefill remains 561.9 t/s (3.24x the baseline).

## Is the binary compressible? (`research/binent.py`)

| what | bits per weight |
|---|---|
| Q4_K codes, each of the 4 bit-planes | 0.9996-1.0000 of 1 (no plane is compressible) |
| Q4_K codes joint / given left neighbour / given the row above | 3.864 / 3.859 / 3.864 of 4 |
| published BF16 weights: sign / exponent / mantissa | 1.000 / **2.56-2.71 of 8** / 6.97 of 7 |
| published BF16, whole value | **10.49-10.64 of 16 -> 34% lossless** |

So: the 4-bit codes are already at their information content (no bit-plane, neighbour or cross-row structure).
The ORIGINAL weights compress 34% losslessly, almost all of it in the exponent (only ~30 of 256 exponents occur) --
a lossless "exact weights" tier (entropy-coded exponents -> assembly decoder -> AMX-BF16 tiles) would read 10.5
bits/weight instead of 16. Still 2.1x the bytes of Q4_K_M, so it is a quality tier, not a speed tier.

## Baseline findings that matter
- Its native build *does* use AMX: 4.49 GB of weights go to an "AMX" buffer (repack). That path
  gives prompt processing +12% (172 vs 154 t/s) and makes single-stream generation **11% slower**
  (13.93 vs 15.64 t/s). ~7% of the AMX peak measured above.
- Batched decode (the baseline's batched benchmark): 13.8 t/s @1 stream -> 134 aggregate @32, flattening at its
  ~174 t/s prompt-processing wall. its operator benchmark shows n=2 costs 1.9x n=1: no weight reuse.

## Next
1. Glue overhead (~4.5 ms/token): parallel RMSNorm/quantize, fewer barriers (fuse q/k/v+rope, gate/up+silu),
   CLDEMOTE on the shared activation and barrier lines.
2. Fast nibble->int8 decoder in assembly (target ~25 cycles/block, vs ~200 in C): integer fixed-point codebook
   (vpmullw/vpsraw/vpackswb) instead of 8 float LUT builds, so batched AMX runs from 4-bit storage (half the
   bytes and RAM of kernel 4) at B=16-64.
3. AMX batched kernel: weights tile-ordered, nibbles -> int8 via one `vpshufb`/`vpermb` per row
   (any 16-entry codebook per sub-block costs the same), `tileloadd` from L1 scratch, 2x2 register
   blocking (2 A x 2 B -> 4 accumulators), decode amortized over B tokens. Target: bandwidth floor
   up to ~64 tokens per weight read on 8 cores.
3. C reference / engine glue -> end-to-end tokens/sec vs the baseline on the same VM.

Layout: `kernels/` assembly, `bench/` harnesses and run scripts, `research/` entropy + SVD studies,
`cloud/` VM scripts, `results/` raw outputs.

## Nemotron 3.5 Super 120B-A12B (engine2, 2026-11-09)

c4-highmem-32 spot (16 cores / 32 threads, 248 GB, 136 GB/s DRAM). the baseline engine at its best setting (32 threads).
Model file S-mix.gguf: experts Q4_0 (from ggml-org), dense Mamba/shared Q4_K(+some Q6_K), attention Q8_0.

| 32 threads | prompt pp512 | generation (1 user) | wikitext ppl (8x512) |
|---|---|---|---|
| the baseline | 66.1 t/s | 12.84 t/s | 2.9509 |
| the baseline + MTP draft head | - | 12.3-14.7 t/s (code +14%, prose -5%) | - |
| **engine2** | **229.1 t/s (3.5x)**; pp2048 229.2 | **19.2 t/s (1.5x)** | **2.9453** (decode) / 2.9319 (batched) |
| **engine2 + MTP speculative (adaptive depth)** | - | **24.0-33.1 t/s (prose 24.0, code 29.1, gcloud 33.1; 1.9-2.6x the baseline)** | - |

Same-host prefill ladder (pp512): int8 VNNI 141.5 -> AMX bf16 229.1 t/s (1.62x). Kernel bench T=512: ssm_in 1.94 -> 4.96 TMAC/s,
MoE layer 49.1 -> 32.1 ms. 2048-token attention 1.31 s -> 0.39 s (blocked 16-query tiles). Spot restarts can land on a slower
host (one boot measured 175 GB/s read, another 136), so compare numbers only within one boot.

- Decode: 7.39 GB of weights per token, every weight stream at 124-137 GB/s (93% of the bandwidth ceiling).
- Prefill on AMX (Sapphire/Emerald Rapids): weight tiles dequantized once per 16 rows x 32 k into bf16 VNNI-pair B tiles and
  cached per L2-sized K slice; activations bf16 block-major (kills 8 KB-stride L1 set conflicts); TDPBF16PS accumulates the
  whole K in fp32. Row-group blocking keeps A in L2. Vectorized exp/silu/softmax/conv/gating (exp max err 3.7e-6).
  Compact Q4_K tiles (2368 B per 16 rows x 256 k) and a batched P6 lm-head for the speculative verify pass.
  All 32 hardware threads on the GEMMs (16 cost 30%: pp512 158.7 vs 229).
- Expert prefill (2026-11-09 pm): B tiles built with one zero-masked VPERMB per 16 lanes straight into pair order and one
  VCVTNE2PS2BF16 per tile row (bit-identical, 23-45% cheaper per tile); expert work units widened from 64 to 448 FFE columns
  so each token's 1024-wide down-projection output is accumulated 6x instead of 42x. Same boot: pp512 216.6 -> 225.0,
  pp2048 217.4 -> 225.7, greedy output identical, ppl 2.9350. Real-text expert phase 26.3 -> 23.7 ms/layer (memory floor
  ~9-12 ms); 2048-token chunks were tried and are slower per token (per-thread accumulators fall out of L2).
- Prefill: 16-row int8 VNNI tiles for every format (Q4_0, Q4_K, Q6_K, Q8_0, bf16 router), each unpacked once per 8 tokens; experts
  grouped by routed tokens with a deterministic cost-weighted split; output identical to token-by-token decode.
- MTP speculative decoding: NVIDIA's NextN head (mtp gguf, Q4_0) drafts K tokens; the batched path verifies; Mamba state is
  double-buffered and replayed for the accepted prefix; MTP KV refreshed with true hidden states. Draft acceptance 53-91%.
  K picked per pass from per-depth acceptance EMAs and a verify-cost model (75 ms + 20.5 ms per drafted token).
  Speculative output matches greedy decoding of the batched numerics; it can drift from the decode-path greedy at near-tie
  tokens (batch-composition-dependent float order), as in the baseline.
- Tool-calling test (through the baseline's server): correct 3-step gcloud list -> stop the right VM -> file work item.
  Bug-hunt test: thinking off gives a partial diagnosis in 18 s; thinking on looped for 12k tokens without answering.
