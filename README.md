# llmasm

Large language models on ordinary CPUs, with no GPU in the machine.

This repository holds what we built and measured while getting open-weight models (from an 8B distill up to models
with more than a trillion parameters) to run on Intel Xeon cloud CPUs: hand-written x86-64 assembly kernels, a small
engine per model family, OpenAI-compatible servers, an in-RAM knowledge base you can fill with your own documents,
a library of finished prompt state, a separate research model that uses resonators in place of attention, and the
raw results behind each number.

The long write-up, with diagrams: **[From GPU to CPU, it'll be here faster than you think](https://paracoding.ai/blog-llmasm.html)**.

It is lab code that carried real work for weeks. It is not a product, it has no installer, and it ships no model
weights. Read `docs/NOTEBOOK.md` for the day-by-day record, including the things that were wrong and the things that
did not work.

## What is here

| folder | what it is | start with |
|---|---|---|
| `kernels/` | The hand-written assembly: weight-times-activation products for GGUF Q4_K, Q6_K, Q4_0 and MXFP4 weights, AMX tile kernels for reading prompts, attention kernels, the mixture-of-experts router, and the knowledge-base search kernels. About 3,600 lines of NASM. | `kernels/README.md` |
| `engines/` | One engine per model family, each a single C file around the kernels: `llama8b/` (the first one), `gpt-oss/` (120B and 20B), `gemma/` (Gemma 4 31B, 26B A4B, E2B), `nemotron/`, and the very large models `beam/`, `glimmer/`, `spark/`, `ergo/`. | `engines/README.md` |
| `server/` | OpenAI-compatible `/v1/chat/completions` servers that drive an engine: chat templates, tool calls, cached conversation state, draft-model writing, streaming. | `server/README.md` |
| `kvlib/` | KVLIB: keep the finished math of a long prompt prefix (the attention state) and put it back in a fraction of a second instead of reading the prefix again. Spec, results and the gate tests. | `kvlib/KVLIB-SPEC.md` |
| `kb/` | The knowledge base: load your own documents, search them by words, by exact keys and by meaning, from RAM. Includes a pack format with assembly search kernels that needs no database. | `kb/README.md` |
| `bench/` | Microbenchmarks: memory read bandwidth, AMX peak and scheduling ladders, cache studies, kernel harnesses. | `bench/README.md` |
| `results/` | Raw outputs and result notes for the numbers quoted here and in the article. | `results/README.md` |
| `cloud/` | Scripts for running this on start/stop Spot VMs: fetching and mirroring weights, the VM safety stop. | `cloud/README.md` |
| `wave/` | The wave model: a small language model whose memory is a bank of resonators, its C and assembly engine, and Gemma 3 270M run in the same wave form at up to 4,000 tokens per second on two cores. | `wave/README.md` |
| `research/` | Small studies: can the 4-bit codes be compressed (no), can the original weights (yes, 34% losslessly), the cost of moving weights onto one int8 grid. | the files |
| `docs/` | The lab notebook, the lookup-table kernel spec (LUT-V1), and the small-model-first serving design. | `docs/NOTEBOOK.md` |

## The short version of what we learned

Writing one token means reading every weight the model uses for that token out of memory once. On a CPU that read,
not the arithmetic, is the limit. Everything in this repository is one of three moves against that limit:

1. **Read at the speed of the memory, not slower.** Kernels that take the weight file's own 4-bit format straight
   from RAM at 110 to 177 GB/s; the same kernel without software prefetch gets 82.
2. **Read fewer bytes per token.** Keep weights at their native 4 bits, never expand them in memory, use
   mixture-of-experts models that touch a fraction of their weights per token, and score the vocabulary in two steps.
3. **Get more than one token out of each read.** Reading a prompt in batches of 512 on the matrix unit (AMX),
   verifying several drafted tokens in one pass, serving many conversations from one pass, and not re-reading a
   prompt prefix at all when its state is already stored.

## Measured

Same box, same model file, each engine alone in memory; "baseline" is a widely used open-source C/C++ inference
engine at its best thread setting. Read = prompt tokens per second, write = generated tokens per second.

| model, box | prompt | llmasm read / write | baseline read / write | whole request |
|---|---|---|---|---|
| gpt-oss-120b, c4-standard-32 (16 cores) | 5,165 tokens | 425.5 / 36.4 | 94.4 / 22.2 | 16.9 s against 63.8 s |
| gpt-oss-120b, same | 37,372 tokens | 261.4 / 30.2 | 63.0 / 7.4 | 149.4 s against 620.0 s |
| gpt-oss-20b, same | 5,165 tokens | 738.9 / 59.7 | 156.3 / 28.0 | 10.4 s against 40.2 s |
| DeepSeek-R1-Distill-Llama-8B, c4-standard-16 (8 cores) | short | writes 22.0 | writes 15.4 | |

Gemma 4 31B on 16 cores reads 220 to 239 tokens per second and writes 20 to 25 with Google's draft model, the same
tokens as without it (7.7). Gemma 4 26B A4B reads 827 and writes 39 to 110. Sources: `results/bench-2026-11-12-32cpu.md`,
`results/bench-2026-11-12.md`, `docs/NOTEBOOK.md`. Corrections that were made along the way are recorded in the same files.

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
