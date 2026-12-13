# results

Raw outputs and result notes. Nothing here was edited for effect; where a later measurement corrected an earlier
one, both are kept and the correction is written next to the number.

| file | what |
|---|---|
| `bench-2026-11-12.md`, `bench-2026-11-12-raw.jsonl` | gpt-oss-120b and gpt-oss-20b against the baseline engine on a 24-thread box: real prompts of about 5k, 20k and 37k tokens, 200 generated tokens. |
| `bench-2026-11-12-32cpu.md`, `...-raw.jsonl` | The same on 32 threads, then the whole Gemma 4 story from those sessions: attention on AMX, the draft model, copied drafts, the assembly kernels, the 26B mixture-of-experts model, both models running at once. Includes the LASTROW-V1 correction. |
| `session2-raw.txt` ... `session14-k7-pmu-raw.txt` | The first engine, session by session: bandwidth, the Q4_K and Q6_K kernels, AMX batching, prefill, performance counters. |
| `serving-raw.txt`, `serving2-raw.txt` | Many conversations at once on the first engine. |
| `speculative-raw.txt` | Prompt-lookup speculative decoding. |
| `perplexity-wikitext2-raw.txt` | Quality of the exact path and the AMX path against the baseline. |

"Baseline" in these files is a widely used open-source C/C++ inference engine, run on the same box with the same
model file at its best thread setting. Labels were changed to "baseline"; numbers were not.
Other results sit beside the code they belong to (`engines/*/`, `kvlib/`, `wave/`).
