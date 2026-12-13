# Gemma 4 on the big test box (c3-standard-176): one server per memory node

The production engine (`engines/gemma/engine_gemma.c`) and server (`server/gemma_server.py`) run unchanged. Each server's engine:
- has its threads pinned to its own cores (`CPU0`);
- has all its memory on its own NUMA node (`membind`, a set_mempolicy wrapper);
- has its own lock, port and KV library.

All the production tricks stay on: the MTP draft model, copied guesses, the KV library with the frozen prefix (notes), and the thinking budget.

## Files
- `start_gemma.sh K THREADS`: start K servers per memory node. Ports start at 18400. Env: ENGINE, MODEL, DRAFT, MEMPOL=i, THINK_MAX.
- `client.py`: AIME problems with and without the notes, sent to every server at once. It grades the answers and reports per-stream and total speed.
- `notes_math.md`: general contest-math notes. They were written without looking at the test problems, and items matching problem statements that had been glimpsed were removed.
- `agent_g26.sh`, `job-26b.sh`, `job-31b.sh`: test VM agent and jobs. The VM's base image lacks libgomp, which the tokenizer needs; the job installs it.
- `membind.c`: the NUMA wrapper.
- Engine change: the loader and repack threads now also start at `CPU0`. Production uses CPU0=0, so its behaviour is unchanged.

## Results (18 Nov 2026), AIME 2026 I problems 1-4, thinking budget 8000 (26B) / 4000 (31B)

| setup | per conversation | total | correct |
|---|---|---|---|
| 26B A4B, 4 servers x 22 cores | 67-75 t/s | 224 t/s | 4/4 |
| 26B A4B, 8 servers x 11 cores | 40-47 t/s | 293 t/s | 8/8 |
| 31B dense, 4 servers x 22 cores | 24-30 t/s | 76 t/s | 4/4 |

- For comparison, production (c4-highmem-4) writes 10-17 t/s.
- The notes did not change the score on these easy problems. On the 31B they made the thinking longer.
- One 31B server on 88 cores crashed at start: the engine's thread arrays hold 64.
