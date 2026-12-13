# llmasm

**From GPU to CPU, it'll be here faster than you think.**

Large language models on ordinary CPUs, with no GPU in the machine: hand-written x86-64 assembly kernels, an engine
per model family, OpenAI-compatible servers, a library of stored prompt state, an in-RAM knowledge base you can fill
with your own documents, a research model built on resonators, and the raw results behind every number.

This README is the full write-up. The same article, typeset, is on
[Paracoding Field Notes](https://paracoding.ai/blog-llmasm.html).

It is lab code that carried real work. It is not a product, it has no installer, and it ships no model
weights. [`docs/NOTEBOOK.md`](docs/NOTEBOOK.md) is the day-by-day record, including the things that were wrong.

## What is here

| folder | what it is | start with |
|---|---|---|
| [`kernels/`](kernels) | The hand-written assembly: weight-times-activation products for GGUF Q4_K, Q6_K, Q4_0 and MXFP4 weights, AMX tile kernels for reading prompts, attention kernels, the mixture-of-experts router, and the knowledge-base search kernels. About 3,600 lines of NASM. | [`kernels/README.md`](kernels/README.md) |
| [`engines/`](engines) | One engine per model family, each a single C file around the kernels: `llama8b/` (the first one), `gpt-oss/` (120B and 20B), `gemma/` (Gemma 4 31B, 26B A4B, E2B), `nemotron/`, and the very large models `beam/`, `glimmer/`, `spark/`, `ergo/`. | [`engines/README.md`](engines/README.md) |
| [`server/`](server) | OpenAI-compatible `/v1/chat/completions` servers that drive an engine: chat templates, tool calls, cached conversation state, draft-model writing, streaming. | [`server/README.md`](server/README.md) |
| [`kvlib/`](kvlib) | KVLIB: keep the finished math of a long prompt prefix (the attention state) and put it back in a fraction of a second instead of reading the prefix again. Spec, results and the gate tests. | [`kvlib/KVLIB-SPEC.md`](kvlib/KVLIB-SPEC.md) |
| [`kb/`](kb) | The knowledge base: load your own documents, search them by words, by exact keys and by meaning, from RAM. Includes a pack format with assembly search kernels that needs no database. | [`kb/README.md`](kb/README.md) |
| [`bench/`](bench) | Microbenchmarks: memory read bandwidth, AMX peak and scheduling ladders, cache studies, kernel harnesses. | [`bench/README.md`](bench/README.md) |
| [`results/`](results) | Raw outputs and result notes for the numbers quoted here and in the article. | [`results/README.md`](results/README.md) |
| [`cloud/`](cloud) | Scripts for running this on start/stop Spot VMs: fetching and mirroring weights, the VM safety stop. | [`cloud/README.md`](cloud/README.md) |
| [`wave/`](wave) | The wave model: a small language model whose memory is a bank of resonators, its C and assembly engine, and Gemma 3 270M run in the same wave form at up to 4,000 tokens per second on two cores. | [`wave/README.md`](wave/README.md) |
| [`research/`](research) | Small studies: can the 4-bit codes be compressed (no), can the original weights (yes, 34% losslessly), the cost of moving weights onto one int8 grid. | the files |
| [`docs/`](docs) | The lab notebook, the lookup-table kernel spec (LUT-V1), and the small-model-first serving design. | [`docs/NOTEBOOK.md`](docs/NOTEBOOK.md) |

## Contents

- [The one idea: a token is a read](#the-one-idea-a-token-is-a-read)
- [Measure the chip before believing anything about it](#measure-the-chip-before-believing-anything-about-it)
- [Phase 1: reach the ceiling](#phase-1-reach-the-ceiling)
- [Phase 2: share the read](#phase-2-share-the-read)
  - [A prompt is many tokens that can travel together](#a-prompt-is-many-tokens-that-can-travel-together)
  - [Many people at once is the same trick](#many-people-at-once-is-the-same-trick)
  - [Why the matrix unit never reaches its peak](#why-the-matrix-unit-never-reaches-its-peak)
- [Phase 3: lower the bytes](#phase-3-lower-the-bytes)
  - [Can the 4-bit weights be compressed? No.](#can-the-4-bit-weights-be-compressed-no)
  - [Fewer bytes for the matrix unit](#fewer-bytes-for-the-matrix-unit)
  - [Do not shrink the numbers going in](#do-not-shrink-the-numbers-going-in)
  - [Models that read only part of themselves](#models-that-read-only-part-of-themselves)
  - [Picking the output word without scoring every word](#picking-the-output-word-without-scoring-every-word)
  - [Two or three bits, with lookup tables](#two-or-three-bits-with-lookup-tables)
- [Phase 4: guess ahead, then check in one read](#phase-4-guess-ahead-then-check-in-one-read)
- [The engines that carried real work](#the-engines-that-carried-real-work)
  - [gpt-oss-120b](#gpt-oss-120b)
  - [Gemma 4](#gemma-4)
- [Do not redo the math: the KV library](#do-not-redo-the-math-the-kv-library)
- [Bigger than one memory bus](#bigger-than-one-memory-bus)
  - [Half a trillion parameters, four memory nodes](#half-a-trillion-parameters-four-memory-nodes)
  - [The opposite experiment: eight small machines](#the-opposite-experiment-eight-small-machines)
- [Your own knowledge, in RAM](#your-own-knowledge-in-ram)
- [The wave model](#the-wave-model)
- [What went wrong](#what-went-wrong)
- [Faster than you think](#faster-than-you-think)

---

Five weekends ago we rented an eight-core cloud CPU, loaded an 8-billion-parameter model, and asked how fast it could
possibly go. This is the record of what followed: about 3,600 lines of hand-written assembly, an engine for each
model family we cared about, a 120-billion-parameter model writing 36 tokens per second on 16 cores, a model with
more than a trillion parameters answering on a rented CPU box, and a long list of things that did not work. There
is no GPU anywhere in it.

It is also meant as an explanation. If you have never thought about why a language model is slow on a CPU, the
next section is all you need to follow the rest.

> **What this is and is not.** Everything here was measured by us on rented Google Cloud CPUs, mostly Spot VMs
> that existed only for the length of a test. Where a number was later corrected, we say so. "Baseline" always means
> the same thing: a widely used open-source C/C++ inference engine, run on the same machine with the same model
> file at its best thread setting. A CPU is still not faster than a good accelerator, and we show that measurement
> too. The claim is narrower: a CPU is much closer than its reputation, and the reasons are learnable.

## The one idea: a token is a read

A language model is a very large table of numbers, the **weights**. Text goes in as **tokens** (pieces of words).
To produce the next token, the model multiplies its current working numbers, the **activations**, through layer
after layer of weights. Every weight that takes part has to be fetched from memory, used once, and left behind.
Then the whole thing happens again for the next token.

So writing one token means reading the model once. An 8B model stored at 4 bits per weight is 4.6 GB. A CPU core
can do the arithmetic for that in a blink; what takes the time is moving 4.6 GB from RAM into the cores. The
speed of that movement is the machine's **memory bandwidth**, and it gives a hard ceiling:

```
tokens per second  <=  memory bandwidth  /  bytes read per token
```

![Writing one token means reading the model once: weights flow from RAM through the memory channels to the cores; tokens per second is at most memory speed divided by bytes read per token; four models with their bytes per token, memory speed, ceiling and measured speed.](docs/img/llmasm-token-read.svg)

*The whole article in one picture. The last column is one stream of plain text, before any trick that gets more than one token out of a read.*

This is why GPUs win. It is less that they multiply faster and more that their memory is built to be drained
quickly. The one accelerator VM we tried for comparison moves about 1.6 TB per second per chip; the 16-thread Xeon
we started on moves about 0.13 TB per second in total. What a CPU has instead is a lot of memory, cheaply, in
machines that are everywhere.

Once you accept the ceiling, there are only three things you can do about it, and every section below is one of
them:

1. **Reach the ceiling.** Read weights as fast as the memory can deliver them. Most software does not.
2. **Lower the bytes.** Read fewer bytes per token: smaller number formats, models that use only part of
   themselves for each token, cheaper ways to pick the output word.
3. **Share the read.** Get more than one token out of each pass over the weights: many prompt tokens at once,
   several guessed tokens at once, many conversations at once, or no read at all when the work was already done.

A few words used throughout:

- **Reading** is the model taking in a prompt (often called prefill). All the prompt's tokens are known up front.
- **Writing** is the model producing new tokens (decoding). Each token depends on the one before.
- **Quantization** stores each weight in fewer bits than the 16 it was trained with. Four bits is the common choice.
- **AVX-512** is the Xeon's 512-bit vector instruction set: one instruction works on 64 bytes at a time.
- **AMX**, the "matrix unit" below, is a newer block in Intel server CPUs that multiplies small matrices of 8-bit
  numbers (tiles of 16 rows by 64 bytes) in a single instruction.
- **Mixture of experts (MoE)** models keep many sub-networks per layer and route each token through a few of them,
  so most of the model is not read for any one token.

## Measure the chip before believing anything about it

The first day went to the machine itself: a Google Cloud c4-standard-16 Spot VM, a Xeon Platinum 8581C (Emerald
Rapids), 8 cores and 16 threads, 60 GB of RAM. We wrote a 50-line assembly loop that does nothing but read memory
([`kernels/rd.asm`](kernels/rd.asm)) and a harness around it ([`bench/bw.c`](bench/bw.c)), and a second probe for the matrix unit ([`bench/amx.c`](bench/amx.c)).

![The chip as measured: L1 48 KB and L2 2 MB per core, a 260 MB shared L3, 60 GB of RAM; memory read speed of 19 GB/s on one thread, 126 with one thread per core, 125 to 131 on all 16 threads, 47 to 70 with prefetchnta, 250 from L3; the matrix unit does 38.9 trillion 8-bit multiply-adds per second.](docs/img/llmasm-chip.svg)

*Our own probes on a rented 8-core Xeon. Every later kernel is judged against the blue bars.*

What it told us:

- **RAM delivers 125 to 131 GB per second to this VM**, and one thread alone gets only 19. A single thread is
  limited by how many memory requests it can have in flight, so bandwidth comes from parallelism.
- **`prefetchnta`, the instruction documented for streaming data, halved the speed** (47 to 70 GB/s). We never use
  it on weights. Plain `prefetcht0` a few KB ahead turned out to be the one that helps.
- **The big shared L3 cache (260 MB) is only about twice as fast as RAM.** It is not a magic tier. But a small
  helper model, the attention cache and all the activations fit in it, which matters later.
- **The matrix unit can do 38.9 trillion 8-bit multiply-adds per second.** One stream of tokens, fed at the speed
  of memory, uses about one three-hundredth of that. The arithmetic is not the limit; it is waiting for memory.
- 2 MB memory pages are worth 1 to 2 percent and cost nothing.

One of our early conclusions was wrong, and it is worth telling because it is an easy mistake. We reported that
one thread per core reached only 71 GB/s and that both hyperthreads of every core were needed to reach 125. Later
we found we had pinned threads to the wrong CPUs: on this VM, CPU k and CPU k+8 share a core, not CPU 2k and
2k+1, so "one per core" had really been two threads on each of four cores. Measured properly, **one thread per core
reads at 126 GB/s**, and a second thread on the same core makes real engines slower (gpt-oss-120b reads 544 tokens
per second with 16 threads on a 16-core box and 460 with 32). The notebook keeps both the mistake and the fix.

## Phase 1: reach the ceiling

The first target was a model small enough to iterate on: DeepSeek-R1-Distill-Llama-8B, one of the open models from
the Chinese labs, in the common GGUF Q4_K_M file. Per token it reads 4.6 GB: 192 matrices in the 4-bit format
Q4_K (3.36 GB) and 33 in the 6-bit format Q6_K (1.26 GB).

The obvious way to use quantized weights is to unpack them into a format the processor likes and then multiply.
That makes more bytes, and bytes are the cost. So the first kernel ([`kernels/q4k.asm`](kernels/q4k.asm)) reads the file's own blocks
exactly as they sit on disk and does the multiplication in integers.

![Kernel 1: one Q4_K block holds 256 four-bit weights in 144 bytes; the kernel splits codes, multiplies by activations with vpmaddubsw, applies the 6-bit scales with vpmaddwd, converts to float once per block, and prefetches 2 KB ahead; 82.5 GB/s without prefetch, 114.3 with, against 125 for the memory itself.](docs/img/llmasm-q4k.svg)

*Four steps per block, one float conversion per 256 weights, and three prefetch instructions that were worth 39 percent.*

Two things made it fast, and neither is clever arithmetic.

**Keep the loop thin.** A processor runs instructions out of order inside a window of about 500 of them. If each
block of weights takes many instructions, only a few blocks fit in the window, so only a few memory requests are in
flight at once and the loop waits on memory one small request at a time. Our first version kept about 18 cache
lines in flight and ran at 82 GB/s, well under what the memory could deliver.

**Ask for the weights before you need them.** Three `prefetcht0` instructions per block, pointing 2 KB ahead,
separate "how far ahead memory is fetched" from "how many instructions fit in the window". That one change took the
kernel from 82.5 to 114.3 GB/s, which is 91 percent of what the read-only probe gets doing no arithmetic at all.

A second kernel does the same for the 6-bit format ([`kernels/q6k.asm`](kernels/q6k.asm)). Both were checked row by row against
double-precision arithmetic (relative error around 3e-7 and 4e-7). Together they read all 4.6 GB in 40.7
milliseconds, a ceiling of 24.5 tokens per second on this machine.

Then came the plain C around them: token lookup, normalization, attention with its cache of earlier tokens, the
output layer. The first complete engine ([`engines/llama8b/engine.c`](engines/llama8b/engine.c)) wrote the same text as the baseline engine
except for one token where two candidates were nearly tied, and on the same VM, same session, same file:

| engine | tokens per second written |
|---|---|
| llmasm engine v0 | 22.0 |
| baseline, its fastest setting | 15.4 |
| baseline, default setting | 13.8 |

That is 90 percent of the ceiling. From here on, writing one token at a time could not get much faster on this
machine no matter what we did to the code. Everything after this is about the other two moves.

## Phase 2: share the read

### A prompt is many tokens that can travel together

When the model reads a prompt, every token is known in advance. Nothing forces us to drag the weights through
memory once per token. If 512 prompt tokens are processed together, each weight is read once and used 512 times,
and now there is finally enough arithmetic to keep the matrix unit busy.

![One read of the weights, many tokens: one token per read leaves the matrix unit idle, 512 tokens per read uses 16-row tiles; prompt reading speed 561.9 against 173.5 tokens per second for the 8B model, 425.5 against 94.4 for gpt-oss-120b, 738.9 against 156.3 for gpt-oss-20b.](docs/img/llmasm-batch.svg)

*Reading is where a CPU gains most: the tokens share the trip, and the matrix unit has work to do.*

Getting there took a detour through the number format. The matrix unit multiplies 8-bit integers that share one
scale, and Q4_K gives every 32 weights their own scale. We tried decoding to 8 bits on the fly (too slow: the
decoder cost 200 cycles per block) and then repacked the weights once at load onto a single 8-bit grid per row and
block, laid out in the order the tiles are consumed. That re-gridding changes the values slightly: 0.7 to 1.3
percent relative error, which showed up as 0.7 percent in perplexity, a standard measure of how well a model
predicts text, and inside the error bar of the measurement. It also doubles the bytes (6.07 GB against 3.36), which
is acceptable for reading because the bytes are now shared by hundreds of tokens.

With attention, normalization and the rest also rewritten for batches, the 8B engine read a 512-token prompt at
**561.9 tokens per second against the baseline's 173.5** on the same VM.

### Many people at once is the same trick

Thirty-two separate conversations, each writing its own next token, can share a weight read exactly as prompt
tokens do. With 32 streams the first engine wrote 227.7 tokens per second in total against the baseline's 129.9,
and a stream's text was identical whether it ran alone or beside 31 others (checked on three of the streams). With one or two streams it is
better to stay on the one-token kernel, so the engine routes by how many streams are active.

### Why the matrix unit never reaches its peak

The batched kernel was correct and three times faster than the baseline, and it was still using only a third of
the matrix unit. We spent several sessions finding out why, with small experiments that each remove one thing.

![Why the matrix unit never reaches its peak: 83 percent of peak with both operands in L1, 53 with a float rescale afterwards, 82 with the rescale woven in, 70 with weights from L2, 59 with prefetching, 49 with both from L2, and 32 percent for the real kernel over a whole model.](docs/img/llmasm-amx-ladder.svg)

*Each bar removes or adds one thing. The gap between a toy loop and a real model is mostly about where the weights are, not what order the instructions are in.*

Some of what the ladder taught us:

- The matrix unit's tile registers are not renamed the way ordinary registers are, so reloading one waits for
  everything still using it. A 2 by 2 schedule (two weight tiles, two token tiles, four results) avoids the wait.
- Converting results back to floating point after the tile work, as a separate step, cost a third of the peak.
  Weaving that conversion between tile operations got all of it back.
- With both hyperthreads of a core running tile code, throughput dropped to 64 percent. One thread per core.
- Tiles that are entirely zero run 33 percent faster. The unit skips zeros.
- The full accounting: instruction scheduling and bookkeeping together are worth about 11 points. About 20 points
  are lost in the path that moves weight tiles from the L2 cache into the matrix unit, and no instruction ordering
  changes that. We tried a different load instruction (+3 points), a sequential layout (0) and prefetching whole
  blocks (0).

So we stopped. The conclusion in the notebook reads: the remaining factor needs a different flow of data, not a
different order of instructions. Knowing where to stop was worth the time.

## Phase 3: lower the bytes

If the ceiling is bandwidth divided by bytes, the other lever is the bytes. We tried to pull it in several ways.
Most of them taught us something by failing.

### Can the 4-bit weights be compressed? No.

If the 4-bit codes had any pattern, a cheap decoder could read fewer bytes and expand them in cache. We measured
the information actually present ([`research/binent.py`](research/binent.py)):

| what | bits of information |
|---|---|
| each of the four bit-planes of the 4-bit codes | 0.9996 to 1.0000 of 1 |
| a 4-bit code, alone or given its neighbour or the row above | 3.86 of 4 |
| the original 16-bit weights as published | 10.5 to 10.6 of 16 |

The 4-bit codes are already at their information content. There is nothing to squeeze, by bit-plane, by
neighbour, or across rows. The original 16-bit weights, on the other hand, compress by 34 percent with no loss,
almost all of it in the exponent (about 30 of the 256 possible exponents ever occur). That would make a nice
"exact weights" tier, but it is still more than twice the bytes of the 4-bit file, so it is a quality option and
not a speed one.

### Fewer bytes for the matrix unit

The 8-bit copy that made prompt reading fast doubled the memory. We built a faster decoder in assembly
([`kernels/q4kdec.asm`](kernels/q4kdec.asm)), then one that uses constants computed once at load (twice as fast again, 11 against 21.5
nanoseconds per block), and a layout called Q4P that keeps weights at 4 bits and feeds the matrix unit through that
decoder. It reads 37 percent fewer bytes than the 8-bit copy and lands at the same speed. Parity, not a win, but
at half the RAM.

### Do not shrink the numbers going in

Everyone knows 8-bit weights lose a little accuracy. What we found, twice, in two different engines, is that the
loss mostly comes from rounding the **activations**, not the weights. Our gpt-oss engine keeps activations at 15
bits, split into a high byte and a low byte, and multiplies both halves against the same weight bytes. Because the
kernel is waiting on memory anyway, the second multiplication is almost free, and the result is about a hundred
times closer to exact arithmetic than 8-bit activations. Against an independent float64 reference written in plain
numpy, the engine's next-token probabilities differ by 0.0003 to 0.0006 on average; the baseline engine measured
0.044 to 0.066 on the same check.

### Models that read only part of themselves

The biggest reduction in bytes per token is not ours at all: it is the mixture-of-experts design. gpt-oss-120b
has 128 expert networks in each layer and sends each token through four of them. It is a 120B model that reads
about 3.4 GB per token, less than the dense 8B we started with. Gemma 4 31B is dense and reads 17.6 GB per pass;
its sibling, Gemma 4 26B A4B, has 128 experts per layer and uses 8, reads about 2.3 GB per pass, and on the same
box answers about three times faster end to end.

For an engine, experts change the shape of the work: which weights are needed is only known after a small router
runs for each token, so the kernels gather and scatter, and when a batch of prompt tokens is read, tokens that
chose the same expert share that expert's pass. The router of the 26B model is in assembly
(`moe_route_a` in [`kernels/gemma.asm`](kernels/gemma.asm)).

The same lever on a dense model: Muse Glimmer 30B at 8 bits is 27.3 GB per token and wrote 15.4 tokens per second
on the big box described below; with its MLP layers at 4 bits it is 18.9 GB and wrote 19.4.

### Picking the output word without scoring every word

The last layer scores every word in the vocabulary, and for Gemma that is 262,144 rows, 0.6 GB read for one
decision. Two cheaper routes are in the repository. The gpt-oss engine has an assembly "sketch" kernel: a cheap
first pass over the output layer and an exact re-score of the leaders. On the small model in the wave section we
went further: every word's row is also stored as 128 one-byte codes naming shared patterns, a coarse score is
128 table look-ups, and the best 256 candidates are scored exactly. It picks the same word as full scoring 99.83
percent of the time (100.00 with the best 1,024) and nearly triples one-stream writing speed on that model.

### Two or three bits, with lookup tables

At 2 or 3 bits per weight the arithmetic can become table look-ups: precompute all 16 possible sums of four
activations, and each group of four one-bit weights becomes an index into that table. [`docs/LUT-SPEC.md`](docs/LUT-SPEC.md) is our
design for it, with its ceiling worked out (2-bit weights plus a 4-bit output layer would read about 1.1 GB per
pass against 2.3 today, a ceiling of about 2.1 times) and a rule that the quality check comes before any kernel
work. This article has no result to report for it. One data point from the small model: at 8 bits nothing
measurable is lost, 6 bits costs 11 percent in perplexity, 5 bits 33 percent, and 4 bits is several times worse,
so the low-bit route will need better quantization than plain rounding.

## Phase 4: guess ahead, then check in one read

Writing is the stubborn case: each token depends on the previous one, so tokens cannot simply be batched. But
they can be **guessed**. If something cheap proposes the next few tokens, the big model can check all of them in
one pass over its weights, the same way it reads a prompt. Guesses that match what the big model would have
written are accepted; at the first mismatch, the big model's own token is used and guessing starts again. The text
is exactly what the big model would write alone. This is called speculative decoding.

![Guess several tokens, check them in one read: a small draft model proposes eight tokens at about 6 ms each, the big model verifies them in one pass of about 164 ms plus 4 ms per extra token, the matching prefix is kept; Gemma 4 31B writes 7.7 tokens per second alone, 18.0 with up to 4 guesses, 20.9 to 23.0 with up to 8, and 62.8 against 35.2 when rewriting a file with copied guesses.](docs/img/llmasm-draft.svg)

*A pass over the big model costs nearly the same whether it checks one token or eight. So the game is the quality of the guesses.*

We went through three sources of guesses.

**Guesses copied from the prompt.** The cheapest guess is "whatever followed these words last time". On the 8B
engine this gave 1.05 to 1.86 accepted tokens per pass, best on source code. A batched check cost about 110 ms
against 45 ms for one ordinary token, so it needed about 2.5 accepted tokens per pass to pay, and it did not get
there. Not a win.

**The model maker's own draft model.** Google publishes a small draft model for Gemma 4, and NVIDIA ships a draft
head for Nemotron. These guess well. Gemma 4 31B went from 7.7 tokens per second to 18.0 with up to four guesses
per pass (59 percent accepted, 3.35 tokens per pass) and to between 20.9 and 23.0 with up to eight. The generated
tokens were identical in every mode. Nemotron 120B went from 19.2 to between 24.0 and 33.1 depending on the text
(the baseline engine on the same box: 12.8), with the engine choosing how many guesses to make from running
acceptance rates and a cost model of 75 ms per pass plus 20.5 ms per guess.

**Copied guesses again, but only when they are free.** When a model is asked to return a file with one line
changed, most of its output repeats text it has just read. Turning on copied guesses for exactly that situation
took a 1,280-token file rewrite from 35.2 to 62.8 tokens per second, with identical output, and left an ordinary
answer where it was (26.0 and 25.5).

And one idea the measurements ruled out. Instead of a single line of guesses, check a small tree of alternatives.
An extra token in a pass costs 4.3 ms, so an extra branch pays only if it is accepted more than about 11 percent of
the time; the best candidate branch was accepted 7 percent of the time. The draft model's confidence does not say
where it will go wrong either: 55 of 90 misses happened at a stated confidence of 0.9 or more. A tree would have
made writing slower.

## The engines that carried real work

### gpt-oss-120b

[`engines/gpt-oss/engine_oss.c`](engines/gpt-oss/engine_oss.c) runs OpenAI's open-weight gpt-oss-120b and gpt-oss-20b. It keeps the experts at
their published 4.25 bits per weight, repacked once at load into 16-row tiles so that one instruction computes 16
rows against the activations with no horizontal sums. The hot kernel is 107 lines of assembly ([`kernels/mx4.asm`](kernels/mx4.asm)).
Every phase of every layer is split across all threads, and the weights stream from memory once per token, in
order, at 150 to 177 GB/s.

![gpt-oss-120b on 16 cores, time for a whole request: 16.9 against 63.8 seconds at a 5,165-token prompt, 65.5 against 272.8 at 19,915, 149.4 against 620.0 at 37,372; llmasm reads 425.5 and writes 36.4 tokens per second at the short prompt, the baseline 94.4 and 22.2.](docs/img/llmasm-results.svg)

*Real prompts, 200 tokens written, no GPU. The gap widens with prompt length because reading is where the read is shared.*

On a 48-core box of the same family the same engine read 507 and wrote 71.9 tokens per second. It scales with
memory channels, which is what the first section says it should do.

### Gemma 4

The Gemma engine ([`engines/gemma/engine_gemma.c`](engines/gemma/engine_gemma.c), one file for the 31B, the 26B A4B and the small E2B) is where
most of the later ideas landed. Some steps along the way, all on a 16-core box:

| step | reading a prompt, tokens per second |
|---|---|
| first working version, 1,010-token prompt | 37.9 |
| attention reordered and cache-blocked | 122.7 |
| attention moved onto the matrix unit | 131.7 |
| one thread per core in place of 32 threads | 160 to 173 |
| new loop order and assembly kernels | 233 to 239 |

Attention deserves a note. For short prompts the weights dominate, but attention compares every token with every
earlier token, so its cost grows with the square of the length. At 24,010 tokens the first version spent 297 of
468 seconds in attention. Moving it onto matrix-unit tiles cut that to 27 seconds and made reading speed almost
flat with length (131.7 tokens per second at 1,510 tokens, 125.2 at 24,010).

Memory for long conversations needed its own fix. The attention cache for 8,192 positions took 15 GB. Most Gemma
layers only look back over a fixed window, so those layers now keep a ring of 2,048 slots, and 32,768 positions
fit in 8.7 GB.

Two honest entries from the same stretch of work. An assembly version of the writing kernel is in the file, gives the same
tokens, and is 6 percent slower than what the compiler makes of the C loop, so it is switched off; we do not yet
know why. And using the idle second hyperthread of each core as a helper gained 5.5 percent at best and changed
the output at some settings, so it is off too.

A 16-core box with 117 GB holds three models at once: Gemma 4 26B writing 50 to 65 tokens per second, gpt-oss-20b
about 55, and Gemma 4 31B 16 to 18, answering small-model-first and escalating ([`docs/ESCALATION.md`](docs/ESCALATION.md)). Two models
writing at the same moment on different threads of the same cores produce about 1.45 times what either does alone.

## Do not redo the math: the KV library

An agent sends the same long preamble, instructions and tool descriptions, in front of every task. Reading 23,000
tokens takes about 50 seconds, and when two conversations alternate on one engine, each overwrites the other's
cached state and every turn pays again.

The state the model builds while reading a prompt (the keys and values of attention, per layer, per position) is
just data. KVLIB saves it at the end of a fixed prefix and at the end of each finished request, keyed by a hash of
the tokens, and puts back the longest stored prefix of a new request.

![Do the math for a long prompt once: without the library two alternating conversations each re-read 23,000 tokens for 50 seconds per turn; with it each prefix is read once and restored in about 0.2 seconds; reading time over 9 repeat requests falls from 389.5 to 75.3 seconds.](docs/img/llmasm-kvlib.svg)

*A snapshot is about 29 KB per position. Putting one back takes a fraction of a second, from RAM, with a spill to disk.*

The correctness gate was "same tokens after a restore as after a full read", and it caught something subtle. The
engine reads prompts in batches of 512 positions counted from where a job starts, and batching changes the last
bits of floating-point sums. Continuing from an arbitrary position produced different text from token 13 on one
prompt and token 76 on another. Nothing was wrong in the usual sense, but "same tokens" is the promise. So
snapshots are taken, and jobs continued, only at multiples of 512, which costs up to 511 re-read tokens per hit
and makes a restored prompt batch exactly like a fresh one. Spec, results and gate tests are in [`kvlib/`](kvlib).

## Bigger than one memory bus

### Half a trillion parameters, four memory nodes

The very large open models do not fit the picture of "a PC with a lot of RAM". We ran them on a 176-thread cloud
machine (two Xeon Platinum 8481C, 704 GB) that has four memory nodes, each with its own cores and its own RAM.
Reading from your own node is fast. Reading from another is not.

![Half a trillion parameters on CPUs: with memory spread evenly every thread reads from all four nodes, with each matrix split by rows per node every thread reads local memory; Beam went from 8.78 to 14.11, 17.34, 17.95 and 21.17 tokens per second; ceiling about 29; Muse Spark Open and Amazon Ergo also ran.](docs/img/llmasm-bigbox.svg)

*The first working engine ran at 8.78 tokens per second. Putting each row of each matrix on the node of the thread that reads it was the largest single step.*

Beam (501B parameters, 23B active per token) reads about 15.7 GB per token. Local memory speed on this machine is
457 GB/s across 88 threads, so one stream tops out near 29 tokens per second. The engine reached 21.2, with the
large weight reads running at 85 to 94 percent of the memory probe. What did not help is as useful to know:
prefetching the next step's weights (memory was already saturated), spinning instead of sleeping while waiting,
dynamic work splitting (8 to 25 percent slower).

The others, each with its own small engine and a numpy reference to check it against:

- **Muse Spark Open, 816B** (42B active): 423 GB of files into RAM in 60 seconds, 10.3 tokens per second in a
  short chat, 20 to 22 reading.
- **Amazon Ergo, 1.1 trillion parameters** (55B active), on a 192-thread box with 1.5 TB: 600 GB streamed from
  storage and repacked in 110 seconds, 10.6 tokens per second writing, 116 reading a 4,096-token prompt.
- **Gemma 4 26B, one server per memory node**: four servers of 22 cores each wrote 224 tokens per second in total,
  eight servers of 11 cores 293.

The lesson generalizes. Our gpt-oss engine, which spreads its memory evenly, wrote 25 tokens per second on this
176-thread machine and 72 on a smaller 48-core box. More cores did not help because the bytes were on the
wrong side.

### The opposite experiment: eight small machines

If the limit is one machine's memory bus, use eight buses. We split Gemma 4 31B eight ways, each part on its own
4-CPU Spot VM, with the machines exchanging small vectors over the private network about 120 times per token.

![One model across eight small machines: eight 4-CPU VMs each hold one eighth of every layer and exchange vectors about 120 times per token at 238 microseconds each; Gemma 4 31B writes 1.49 tokens per second on one 4-CPU machine, 7.68 on one 32-CPU machine, 10.39 on eight 4-CPU machines, and 27.8 on a TPU v6e-4 accelerator VM.](docs/img/llmasm-split.svg)

*Eight small machines read faster together than one large one. The accelerator is shown for scale, and it is still ahead of plain one-token writing.*

That last bar is the fair comparison we promised. With the draft model, the 16-core CPU box writes the same model
at 20 to 25 tokens per second, close to the accelerator's 27.8 for plain writing; the accelerator would gain from
the same trick. The point is not that the CPU wins. It is that the distance is a small factor, not orders of
magnitude.

## Your own knowledge, in RAM

A model that writes 30 tokens per second should not wait a second for a search. [`kb/`](kb) is the knowledge base the
models used as a tool: documents loaded from simple JSON-lines files, searched by words (BM25), by exact
identifiers (a function name, a command, an advisory number), and by meaning (sentence embeddings held as 8-bit
vectors), all from memory. There are two ways to run it: Postgres with its data directory in RAM, or a read-only
pack format of our own with compressed documents and a block-packed index, searched by three assembly kernels
([`kernels/kbkern.asm`](kernels/kbkern.asm)) that are checked bit for bit against a C reference. [`kb/README.md`](kb/README.md) shows how to load a folder
of your own documents and query it.

## The wave model

One line of work left transformers behind for a while. Attention gives a model its memory by letting each new word
look back at all the earlier ones, which is why long prompts get slow. We built a small model whose memory is a
bank of **resonators**, strings that each ring at their own rate and fade. Every incoming word plucks all of them,
and also decides how long each one holds its note. The cost of a word is the same at word ten and word ten
thousand.

![The wave model: attention looks back at every earlier word so work per word grows with length; a bank of resonators is plucked by each word and work per word stays constant; on WikiText-103 a 96-channel wave model scores 142 choices per word against 136 for a 128-wide transformer at similar size and speed.](docs/img/llmasm-wave.svg)

*Every value in the model is a wave: an amplitude and a phase per channel. Words go in as a chord of their letters and come out as three small choices.*

Where it stands: about even with a small transformer of the same size and speed on WikiText-103, not better (142
against 136 "choices per word", lower is better). It has its own C and assembly engine, checked word by word
against PyTorch. Things we tried and did not keep are listed in [`wave/README.md`](wave/README.md): Fourier mixing in place of dense
matrices was 15 to 180 times faster per step and worse at equal speed.

The same folder holds a second experiment that paid off sooner: taking Gemma 3 270M, weights unchanged, and running
it in that wave form with everything as bytes and attention on the matrix unit.

| Gemma 3 270M on two CPU cores | tokens per second |
|---|---|
| reference in 32-bit floats | 25 to 32 |
| our engine, one stream | 118 |
| 16 streams, in total | 1,300 to 1,440 |
| 64 streams, in total | 2,330 |
| 64 streams, scoring only the 65,536 commonest words | 4,027 |

And one small piece of fun: a disk image whose only job is to run that engine. The kernel starts a 25-line script,
the script starts the engine; no services, no login, no network. On a 4-CPU Spot VM the script was running 1.7
seconds after the kernel, and the first token was written at 8.4 seconds, most of that spent reading the weights
from disk ([`wave/os/`](wave/os)).

## What went wrong

A lab record that only lists wins is not one. These are in the repository next to the numbers they affect.

- **We pinned threads to the wrong CPUs** in the first sessions and drew a wrong conclusion about hyperthreads from it.
- **A correctness check compared two builds with the same fault.** For prompts over 512 tokens, one mode of the
  Gemma engine took its first generated token from the wrong row. Our "identical tokens" checks at 1,000 and 4,000
  tokens compared two builds that shared the bug, so they proved the arithmetic had not changed, not that the text
  was right. The fix and the corrected claim are in [`results/bench-2026-11-12-32cpu.md`](results/bench-2026-11-12-32cpu.md).
- **Batching changes the last bits.** Two correct paths can part ways at a near-tie between two tokens. We now
  say which paths were compared and where they part, in place of a blanket "identical".
- **Hand-written assembly is not automatically faster.** One of our kernels loses to the compiler by 6 percent.
- **The matrix unit plateau** stands at about a third of peak for real models.
- **Copy-based guessing, tree guessing, the second-hyperthread helper**: measured, not worth it, switched off.
- **Fast is not the same as right.** On one hard contest problem we gave to every large model, each one returned
  a wrong answer or none, after up to 34,000 tokens of reasoning. An engine can only make a model quicker.

## Faster than you think

On November 8 the fastest thing we could run on an 8-core CPU was an 8B model at 15 tokens per second. Five weekends
later a 16-core machine of the same family writes with a 120B model at more than twice that speed, reads prompts at
hundreds of tokens per second, and a single rented CPU box answers with a 1.1-trillion-parameter model. None of that needed new hardware.
It needed treating memory as the scarce thing and the arithmetic as nearly free, which is the reverse of how most
inference software for CPUs is organized.

The hardware is moving the same way. Server CPUs keep gaining memory channels and faster memory, and
the measurements here say an engine built around the read scales with exactly that. The models are moving too:
mixture-of-experts designs, published draft models and weights trained for 4 bits are all gifts to a machine whose problem is
bytes per token. We do not know when a CPU will be the ordinary place to run a large model. We do think it is
closer than its reputation, and now you can check our work.

---

## Build

    sudo apt-get install -y nasm build-essential
    make                 # kernels, engines, microbenchmarks -> build/
    ./build/bw 4096 16 0 0 1        # memory read bandwidth: MB, threads, prefetch mode, distance, 2 MB pages

`make` builds what the CPU can run. The assembly needs AVX-512 with VNNI and VBMI; most engines also need AMX
(Sapphire Rapids, Emerald Rapids or Granite Rapids Xeons; on Google Cloud the C3 and C4 families). AMD CPUs have no
AMX and can build only the first engine and the benchmarks.

What was checked from this layout: every target in the Makefile compiles and links with gcc 13.3 and nasm 2.16 on a
Xeon Platinum 8581C, `wave/engine` builds, and the knowledge-base kernels pass their bit-for-bit test against the C
reference (`kb/ref/kbkern_test.py`). The engines were developed and measured in the lab layout (see the notebook);
full model runs were not repeated after the files were moved into these folders.

## Run a model

Weights are not included. Each engine README names the exact file it reads and where it comes from. The shape of a run,
for Gemma 4 31B with Google's own 4-bit file (see `server/README.md` for the settings):

    make tok LLAMA=/path/to/llama.cpp     # tokenizer helper used by both servers (vocabulary only)
    cloud/fetch-model.sh google/gemma-4-31B-it-qat-q4_0-gguf gemma-4-31B_q4_0-it.gguf
    GEMMA_MODEL=/root/models/gemma-4-31B_q4_0-it.gguf GEMMA_ENGINE=$PWD/build/engine_gemma \
      LLMASM_BUILD=$PWD/build PORT=18300 python3 server/gemma_server.py
    curl -s 127.0.0.1:18300/v1/chat/completions -d '{"messages":[{"role":"user","content":"Hello"}]}'

Memory: an engine holds the whole model in RAM (measured resident sizes: Gemma 4 31B about 54 GB, Gemma 4 26B A4B
about 24 GB, gpt-oss-20b about 14 GB). Run scripts kept in the engine folders are records of how each number was produced on
our lab VMs; they assume those machines' paths.

## Licenses

The code in this repository is under the Apache License 2.0 (`LICENSE`). Model weights are not part of it and keep
their own licenses (Gemma terms, Apache 2.0 for gpt-oss, the NVIDIA, Meta and Amazon open-weight licenses and so on);
read each model's license before you use it. The gpt-oss tokenizer helper links libllama (MIT) for the vocabulary only.
