# kernels

Hand-written x86-64 assembly (NASM syntax, System V calling convention). Each file is assembled on its own
(`nasm -f elf64`) and linked into the engines by the top-level Makefile. All of it needs AVX-512; the AMX kernels
need a Sapphire Rapids or newer Xeon.

| file | exported routines | what it does |
|---|---|---|
| `rd.asm` | `rd_plain`, `rd_pf_t0`, `rd_pf_nta`, `rd_pf_t2` | Streams memory as fast as the chip allows, with each prefetch flavour. The yardstick every other kernel is held against (`bench/bw.c`). |
| `q4k.asm` | `q4k_matvec` | GGUF Q4_K weights times quantised activations, reading the file's own blocks unchanged. Integer inner loop (`vpmaddubsw`, `vpmaddwd`, `vpermb`), one float convert per 256 weights, software prefetch 2 KB ahead. |
| `q6k.asm` | `q6k_matvec` | The same for Q6_K blocks (6-bit codes rebuilt with shifts and `vpternlogd`). |
| `q4kdec.asm` | `q4k_dec_group`, `q4k_dec_group_pc` | Turns 4-bit codes into int8 tiles for the matrix unit; the `_pc` form uses constants computed once at load and is twice as fast. |
| `mx4.asm` | `mx4_a16` | MXFP4 expert rows (gpt-oss) times 15-bit activations: 16 rows per `VPDPBUSD`, nibbles to int8 with one `VPERMB`, no horizontal sums. |
| `gen.asm` | `q8_a`, `sk_a`, `att_a` | Writing path of the gpt-oss engine: 8-bit projections, the output-layer sketch, attention over the stored keys. |
| `amx.asm` | `amx_unit_a`, `q8_amx_a`, `att_amx_a` | Reading path of the gpt-oss engine on AMX tiles: expert layers, projections and attention for a batch of prompt tokens. |
| `gemma.asm` | `bfbt4_a`, `bfdot_a`, `atdot_a`, `vnni4_a`, `vnni6_a`, `amxv_a`, `amax_a`, `moe_route_a`, `moe_logits_a`, `moe_pick_a` | The Gemma 4 engine: tile build and AMX-BF16 inner loop for reading, both tile loops of batched attention, one-token Q4_0 and output-layer products, the argmax scan, and the expert router of the 26B A4B model. `amxv_a` is written and correct but 6% slower than the compiled C loop, so it is off by default. |
| `kbkern.asm` | `kb_term`, `kb_topk`, `kb_i8dot` | Knowledge-base search: unpack and score posting blocks, pick the top k, int8 dot products over embeddings. Bit-for-bit equal to `kb/ref/kbkern_ref.c`. |

The very large models have their own small kernel file, `engines/beam/kernels.S` (GNU assembler), and the wave engine
has four in `wave/engine/`.

Rules these kernels follow, each learned by measurement (see `docs/NOTEBOOK.md`):

- Never use `prefetchnta` on weights that are being streamed: it halved read bandwidth. `prefetcht0` a few KB ahead
  took the Q4_K kernel from 82 to 114 GB/s.
- Keep the instruction stream thin. A kernel with many micro-operations per cache line keeps too few lines in flight
  and becomes latency-bound long before the memory is busy.
- Read the weight file's own layout when it is already good, and repack once at load when it is not. Never expand
  weights to a wider type in memory: the bytes are the cost.
- AMX tile registers are not renamed. Schedule 2 x 2 tiles so a reload never waits on a reader, and keep the float
  rescale interleaved with the tile stream.
