# engines

One engine per model family. Each is a single C file that loads the published weight file, repacks what needs
repacking, and runs the forward pass on the kernels in `../kernels/`. They speak a line protocol on stdin and stdout
and are driven by the servers in `../server/` or by the small harnesses beside them.

| folder | model | weight file it reads | state |
|---|---|---|---|
| `llama8b/` | DeepSeek-R1-Distill-Llama-8B | GGUF Q4_K_M, unchanged | The first engine. `engine.c` is one token at a time on the Q4_K and Q6_K kernels; `engine1.c` adds batched prompt reading on AMX, many conversations at once, and the first speculative decoding. |
| `gpt-oss/` | OpenAI gpt-oss-120b and gpt-oss-20b (mixture of experts) | GGUF MXFP4 | The engine that carried daily work. Float64 reference (`ref.py`), checks, benchmarks, and the 176-core run. |
| `gemma/` | Google Gemma 4 31B (dense), 26B A4B (mixture of experts, `-DG26`), E2B (`-DE2B`) | Google's QAT Q4_0 GGUF and the MTP draft models | The most developed engine: AMX attention, draft-model writing, copied drafts, ring KV cache, conversation slots, the KV library. `bigbox/` runs one server per memory node on a 176-core machine. |
| `nemotron/` | NVIDIA Nemotron 3.5 Super 120B-A12B (Mamba and attention hybrid, mixture of experts) | mixed-precision GGUF | Lab engine (`engine2.c`): batched reading and speculative decoding with the model's own draft head. |
| `beam/` | Reflection Beam 1.0 (501B total, 23B active) | NVFP4 safetensors | Lab engine for a 4-node, 176-core box; per-memory-node weights. |
| `glimmer/` | Meta Muse Glimmer 30B (dense) | BF16 safetensors | Built from the Beam engine. |
| `spark/` | Meta Muse Spark Open 816B-A42B | MXFP4 and FP8 safetensors | Lab engine with a numpy reference. |
| `ergo/` | Amazon Ergo (1.1T parameters, 55B active) | MXFP4 safetensors | Lab engine with a tiny-model correctness check. |

How an engine is checked: an independent reference in plain numpy (float64) computes the same forward pass, and the
engine's next-token probabilities are compared with it; generated tokens are compared between the one-token path and
every batched or speculative path. Where two paths legitimately part at a near tie, the notes say so.
