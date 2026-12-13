# KVLIB-V1 results (branch kv/kvlib, 15 Nov 2026)

Spec: kvlib/KVLIB-SPEC.md. Not deployed: `/opt/llmasm/repo` and the services are untouched; the lead deploys after the
speed gate.

## What was built
**Engine** (`engines/gemma/engine_gemma.c`, build: `nasm` q4k/q6k/gemma as in the Makefile, then
`gcc -O3 -march=native -mamx-tile -mamx-bf16 -mavx512bf16 -w -DG26 engines/gemma/engine_gemma.c build/q4k.o build/q6k.o build/gemma.o -o build/engine_gemma26 -lpthread -lm`).
New stdin commands (replies start with `K`; they run in the stdin thread and refuse with `busy` while a job of that slot
runs or waits):

| command | does | reply |
|---|---|---|
| `S slot n key [lo [fmt]]` | save positions 0..n-1 of the slot: global layers' K/V (+KT/VT) rows 0..n-1, the sliding-window ring for positions max(0,lo-1024)..n-1 (lo defaults to n; a load can continue from any keep in lo..n), the tokens | `K S key n lo bytes ms fnv src ram disk` (src `ring`, or `ck` when the ring had moved on and the slot's checkpoint at n gave it) |
| `L slot key` | put it back: the slot then holds exactly those n positions (NPS, HIST, ring bookkeeping, checkpoint validity) | `K L key n lo minkeep bytes ms ram\|disk ram disk` |
| `X key` | drop (RAM and file); a key starts with a letter, `X <number>` still cancels a job | `K X key ok\|none ram disk` |
| `W key` | write to `GEMMA_KVLIB_DIR` (default /var/lib/llmasm/kvlib) in a background thread and free the RAM; a later `L` reads it back | later `K W key ok\|fail\|skip bytes ms ram disk inram` |
| `KI`, `KZ slot`, `KC k1 k2` | list the store; (tests) zero a slot; compare two snapshots byte for byte | |

Store: mmap'd buffers (2 MB pages advised), byte accounting for RAM and disk. fmt 1 (default) stores only the bf16 tiles
(KT/VT) and rebuilds the float32 K/V from them on load; fmt 0 (`GEMMA_KVLIB_BF16=0`) stores float32 too.

Also in the engine: **RV[slot]**, the first position whose sliding-window ring entry is still right (ring_ok()). The old
check was only `NPOSW-keep <= KRING-SWAW`, and NPOSW is reset to keep by every job, so after going back twice (a long
branch, then a shorter one, then a keep below both) or after a checkpoint restore, a job could be accepted and read ring
entries that an older, longer branch had overwritten. Now the deep check, the checkpoint restore and S/L all go by RV.
And the "first token was the last" path clears MJ_act before printing D (S right after D could see the job as running).

**Server** (`server/gemma_server.py`, off unless `GEMMA_KVLIB=1`): after each finished request, snapshots of the fixed part
(`hist`) and of what the slot holds (continuable from this request's prompt end), keyed `k<fnv64><n>` of the tokens; the
engine's fnv of what it saved is checked against the server's. Before each job: the longest stored prefix of the new
prompt that is longer than what the slot can really continue from (mirror of the engine's RV/ring bookkeeping and the
checkpoint) by at least `GEMMA_KVLIB_GAIN` (256) is loaded and only the rest is sent. LRU by bytes: over
`GEMMA_KVLIB_GB` (8) of RAM the oldest go to disk (`W`), over `GEMMA_KVLIB_DISK_GB` (40) the oldest files are dropped.
A log line per hit / miss / save / spill (`kvlib: hit slot 0: put back 17539 positions (ram, 245.3 ms, 0.56 GB) for a
prompt of 18705; the slot could continue from 0: 17408 tokens not read again (3 hits, 47616 tokens in all)`). Other env:
`GEMMA_KVLIB_DIR`, `GEMMA_KVLIB_SLOTS` ("0"), `GEMMA_KVLIB_MIN` (1024), `GEMMA_KVLIB_SPAN` (4096, max positions a
conversation snapshot covers past its continuable start), `GEMMA_KVLIB_ALIGN` (512, below). Files of an earlier run are
deleted at start.

**Alignment (GEMMA_KVLIB_ALIGN=512).** The engine reads a prompt in batches of PB=512 positions counted from where the
job starts, and attention/expert batching changes the last bits: continuing a prompt in the slot at an arbitrary point
(today's "cached N" path, no library involved) wrote different tokens than reading it whole, from token 13 (22.6k
prompt) and token 76 (8.4k prompt) on. So snapshots start, and jobs after a load continue, at multiples of 512, and the
hist checkpoint is put at a multiple of 512 when the library is on: a job after a load is then batched exactly like a
full read and writes the same tokens. Cost: up to 511 more tokens read per hit (~1 s). `GEMMA_KVLIB_ALIGN=1` turns it off.

## Gate 1 (correctness): PASS
Run: `lab`-style harness `kvgate2.py` (in /srv/kv/kvlib-stage, results /srv/kv/kvlib-out/gate2/gate.json): engine
directly, greedy, 96 tokens written after each continuation, 3 prompts built from the repo docs (system = instructions +
reference, user = a task), slot zeroed (`KZ`) before each load.

| prompt (tokens, fixed part) | case | tokens |
|---|---|---|
| 22,685 / 22,642 | L f32 at 22,528 vs full read | same |
| | L bf16 at 22,528 vs full read | same |
| | L f32 / bf16 at 22,642 (unaligned) vs existing cache path at 22,642 | same / same |
| | span snapshot (n 22,941, continued at 22,528) vs full read | same |
| | snapshot taken from the checkpoint at 5,120 (ring had moved on), continued at 5,120 | same |
| | L f32 after another conversation (8.5k) ran in the slot | same |
| | existing cache path at 22,642, no load, vs full read | differs at token 13 (pre-existing) |
| 8,477 / 8,434 | L f32 / bf16 at 8,192 vs full read | same / same |
| | L f32 / bf16 at 8,434 vs existing cache path | same / same |
| | L f32 from disk (page cache dropped) vs full read | same |
| | existing cache path, no load, vs full read | differs at token 76 (pre-existing) |
| 2,241 / 2,198 | L f32 / bf16 at 2,048 vs full read; into slot 1 (ring 2,048) | same / same / same |

Byte-for-byte: a snapshot saved again right after loading it is identical to the original (`KC`: same) for f32 at 22.5k,
8.2k, 2k, bf16 at 2k, and after a disk round trip. Refusals as designed: keep 100 after a load at 22.5k -> `deep`; S at
3,072 when the ring has moved on and no checkpoint is there -> `stale`.

## Sizes and times (engine with 15 threads, prompt read ~450-500 tok/s)
| prefix | full read of the fixed part | f32: size, save, load | bf16 (default): size, save, load |
|---|---:|---|---|
| 22,528 | 50.8 s | 1.875 GB (87 KB/pos), 410-485 ms, 243 ms | 0.625 GB (29 KB/pos), 148 ms, 286 ms |
| 8,192 | 17.2 s | 1.055 GB (135 KB/pos), 251-264 ms, 136 ms | 0.36 GB, 85 ms, 154 ms |
| 2,048 | 4.3 s | 0.703 GB, 155 ms, 92 ms | 0.234 GB, 63 ms, 97 ms |

Per position: global layers 60 KB f32+bf16 (20 KB bf16 only) + a fixed ring part (1,024-1,088 positions x 600 KB =
0.63 GB f32, 0.21 GB bf16). Disk: 1.13 GB written in 332 ms (into the page cache), read back cold in 3.64 s (~310 MB/s
on this disk). bf16-only loads are a little slower than f32 (the float32 copies are rebuilt from the tiles) but a third
of the bytes, and the tokens are the same: ATT-AMX prompt reading, checking and the draft model read only the tiles.

## Server smoke test and the replay (gate 2 material)
`kvserve.py` (two own conversations, 8.6k / 10.5k, 3 turns each, alternating), test server on port 18391 with
`GEMMA_KVLIB=1`: prompt reading 121.4 s without the library -> 44.7 s with it; every second-turn request a hit
(8,192 / 10,240 tokens put back in ~0.2 s). Answers vs `GEMMA_KVLIB=0`: the first turn is the same, the later ones
differ, because without the library the fixed-part checkpoint splits every full read at the unaligned hist (the same
batching effect as above); see "Server-level equality" below for the aligned reference.

kv/kvreplay's replay (`cloud/kv_replay.py run --port 18391 --label after-kvlib`, 10 requests, 15.1k-23.1k tokens, A/B
alternating, same data as the "before" run): prompt reading **389.5 s -> 75.3 s** for the 9 warm requests (B1 is a
cold read either way: 34.3 s; the 8 after it 41.0 s in all), 143,872 of 190,832 prompt tokens put back, wall 132.9 s for
all 10 (before: 496.1 s of prompt reading for all 10). Rows: /srv/kv/kvlib-out/serve-run1/replay_after.jsonl. Store
after the run: 7.14 GB RAM in bf16 (12 snapshots), nothing spilled. Per hit ~0.2-0.27 s to load; the re-read part is
the new turn (1.2-2.4k tokens) plus up to 511 tokens lost to alignment.

### Server-level equality
Same smoke test, reference = `GEMMA_KVLIB=1` with `GEMMA_KVLIB_MIN=1000000000` (aligned checkpoint, nothing stored, every
alternating turn read in full) against the library on: **all 6 answers (thinking and content) the same**; prompt reading
120.2 s -> 44.0 s (/srv/kv/kvlib-out/serve2/). Scripts: kvlib/kvlib_gate1.py, kvlib/kvlib_serve.py, kvlib/kvlib_window.sh.

## Box windows (bench lock held each time; paracoding-gemma-fast stopped, started again, /health ok)
| window | stopped | started | /health ok | what |
|---|---|---|---|---|
| 1 | 03:42:37 | 03:47:47 | 03:47:52 | gate 1, first harness (found the batching effect) |
| 2 | 04:02:48 | 04:08:17 | 04:08:22 | gate 1 (kvlib_gate1.py) |
| 3 | 04:12:56 | 04:19:27 | 04:19:32 | server smoke test + kv/kvreplay replay on port 18391 |
| 4 | 04:20:49 | 04:24:58 | 04:25:03 | server-level equality (reference vs library) |

All times UTC, 15 Nov 2026.

## Worries
- The batching effect is real today: any "cached N" continuation (no library) already writes slightly different tokens
  than a full read. The library with ALIGN=512 reproduces a full read only if the snapshot's own rows were read from
  aligned starts; rows read by an unaligned continuation (e.g. a conversation continued in the slot) carry that
  continuation's batching. Aligning the ordinary cache path too would make all of it reproducible (costs <= 511 tokens
  per request); not done here.
- S/L run in the engine's stdin thread: a 0.6-1.9 GB copy (0.1-0.5 s) delays the next stdin line; a job of the other
  slot keeps running meanwhile (memory bandwidth shared). Disk reads (3.6 s for 1.1 GB cold) also block stdin.
- Snapshots are taken synchronously at the end of a request before the slot is released (~0.1-0.5 s added to every
  request with the library on).
- RAM: default 8 GB of snapshots on top of the ~34 GB engine; with bf16 a 23k-token conversation snapshot is ~0.6 GB,
  so ~13 fit. The engine's own RAM is unchanged.
- The `hist` checkpoint moves to a multiple of 512 when the library is on (a different split of the first read than
  today, by design).
- Slot 1 works (tested) but is off by default (`GEMMA_KVLIB_SLOTS=0`).
