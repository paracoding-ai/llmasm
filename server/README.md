# server

OpenAI-compatible HTTP servers (`POST /v1/chat/completions`, `GET /v1/models`) in plain Python. Each starts one
engine process and talks to it over stdin and stdout.

| file | engine | what it adds |
|---|---|---|
| `gpt_oss_server.py` | `build/engine_oss` or `engine_oss20` | The model's own chat template (harmony), parsing of analysis, final and tool-call channels, reuse of the cached conversation so only the changed tail of a prompt is read, parked conversations in RAM and on disk. |
| `gemma_server.py` | `build/engine_gemma`, `engine_gemma26`, `engine_e2b` | Gemma chat template and tool calls, draft-model writing, copied drafts, a thinking budget, two conversation slots, streaming, cancel, and the KV library (`../kvlib/`). |

Both servers tokenize through a small helper, `build/oss_tok`, which links libllama for the vocabulary only:
`make tok LLAMA=/path/to/llama.cpp`.

Settings are environment variables read at the top of each file. The ones you need first:

| variable | meaning |
|---|---|
| `LLMASM_BUILD` | folder with the built engines (default `/opt/llmasm/repo/build`) |
| `LLMASM_MODEL` / `GEMMA_MODEL` | the weight file |
| `GEMMA_DRAFT` | the draft model file for Gemma (Google's `mtp-...` GGUF) |
| `LLMASM_ENGINE` / `GEMMA_ENGINE` | which engine binary to start |
| `LLMASM_THREADS` / `GEMMA_THREADS` | worker threads; the default is one per physical core, which measured faster than one per hyperthread |
| `LLMASM_CTX` / `GEMMA_CTX` | context length in tokens |
| `PORT` | listening port on 127.0.0.1 |

Both servers bind to localhost and have no authentication of their own. Put them behind something that does before
exposing them.

`tests/` holds the small scripts used to check a running Gemma server: slots, checkpoints, the ring cache, sessions,
copied drafts, several clients at once.
