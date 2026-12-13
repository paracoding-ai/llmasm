> Design note from the lab, kept as written. It mentions a gateway, services and agent rules of our own setup
> that are not part of this repository.

# KVLIB-V1: a library of finished prompt math (attention-state snapshots)

Owner: the operator, 14 Nov 2026: "if a prompt repeats a whole bunch in the beginning, we can have the math for that already done
and not redo it."

## Today
`server/gemma_server.py` drives the engine (`engines/gemma/engine_gemma.c -DG26`, binary build/engine_gemma26) through stdin lines
("J id slot keep maxgen ck nstop stops n toks"). Slot 0 is the one full slot (MAXP 32,768 positions; sliding-window
layers keep a ring of KRING 8,192 positions; global layers keep every position), slot 1 a small one (SIDEP 8,192,
ring 2,048). The engine keeps the attention state (K and V per layer, plus bf16 transposed copies KT/VT when ATTAMX)
of ONE conversation per slot. A request whose tokens share a prefix with what the slot holds reuses it ("cached N");
anything else re-reads from position 0 at ~450 tok/s (a 23k-token Flow Hood prompt = ~50 s). CKPT-V1 saves the
sliding-window ring at one position per slot ("ck"), so a new task can continue from the end of the fixed part.
The failure: two conversations that alternate (the advisor and a benchmark agent, or two Flow Hood agents) overwrite
each other's state in slot 0, and every turn re-reads everything (seen 14 Nov: "slot 0 cached 0, prompt 23259").

## Goal
Keep finished prompt state for several prefixes and put it back instead of re-reading:
- A snapshot = the state of slot s for positions [0, n): global layers' K/V rows 0..n-1 (and KT/VT if ATTAMX), the
  sliding-window layers' last SWAW positions before n (ring entries, like ck_copy), and n itself. Keyed by a hash of the
  token ids [0, n) computed by the server.
- Engine commands (new stdin lines, replies on stdout, same style as J/T/D/E): "S slot n key" save a snapshot of the
  slot's first n positions into the store; "L slot key" load it into the slot (then the slot holds exactly n positions
  of that prefix); "X key" drop it. Snapshots live in RAM (malloc'd, 2 MB aligned), with an optional spill to files in
  /var/lib/llmasm/kvlib/ (store in bf16 where the engine keeps float32, if exact enough - measure; float32 if not).
  Loading must be validated: after "L", continuing a prompt must produce the same tokens as a full re-read (test it).
- Server policy: snapshot at the end of the fixed part (`hist`: instructions + tools) and at the end of each finished
  request (the whole conversation so far), keyed by token hash; before a job, find the longest stored prefix of the new
  ids that is longer than what the slot already shares, load it, and send only the rest. LRU by bytes with a RAM budget
  (env GEMMA_KVLIB_GB, default 8) and a disk budget (GEMMA_KVLIB_DISK_GB, default 40). Only slot 0 (and slot 1 if cheap).
- Sizes (Gemma 4 26B A4B: 30 layers = 25 sliding (8 kv heads x 256) + 5 global (2 kv heads x 512)): global layers
  ~40 KB per position in float32 (+20 KB bf16 copies), sliding window ~0.6 GB for the last 1,024 positions. A 16k-token
  prefix is ~1.6 GB; reading it back from RAM takes well under a second, from disk a few seconds, vs ~36 s re-read.

## Gates
1. Correctness: same tokens after L+continue as after a full re-read (greedy, temperature 0), on 3 prompts of 2k-20k.
2. Speed: an alternating two-conversation replay (advisor-like and benchmark-like Flow Hood prompts, 15-25k tokens,
   5 turns each, interleaved): total prompt-read time before vs after.
3. Memory: the production engine stays within the box (58 GB; engine ~34 GB today); the RAM budget is honoured.
Deploy only after the gates pass and with the operator's OK (it restarts the Gemma engine).

## Rules for agents: as docs/LUT-SPEC.md section 4 (own worktree folder /srv/kv/<name> on branch kv/<name>, bench
lock /run/llmasm-bench.lock for timing runs and for stopping paracoding-gemma-fast, start it again right after).

## Results
See kvlib/KVLIB-RESULTS.md (15 Nov 2026, branch kv/kvlib): gate 1 passes (same tokens after a load as after a full read, 2.2k / 8.5k / 22.7k prompts, f32 and bf16); bf16-only snapshots are the default (29 KB/position + 0.21 GB, load 0.1-0.3 s); jobs after a load continue at multiples of 512 (GEMMA_KVLIB_ALIGN) so they are batched like a full read; the replay of kv/kvreplay read 75.3 s instead of 389.5 s for its 9 warm requests.
