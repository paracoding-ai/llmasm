# bench: measuring the chip

Small programs that answer one question each. They are how the numbers in "The chip, as measured" in
`docs/NOTEBOOK.md` were taken.

| file | question |
|---|---|
| `bw.c` (+ `kernels/rd.asm`) | How fast can this machine read memory: by thread count, with each kind of software prefetch, with 4 KB or 2 MB pages, from DRAM or from cache. `./build/bw MB THREADS MODE DIST HUGEPAGES`, MODE 0 plain, 1 `prefetcht0`, 2 `prefetchnta`, 3 `prefetcht2`. |
| `hotcache.c` | Reads from cache-resident buffers, for comparison with DRAM. |
| `amx.c` | The peak of the matrix unit (AMX `TDPBSSD`) in operations per second. |
| `amxsched.c` ... `amxsched5.c` | The AMX ceiling ladder: how much of the peak survives each step from "both operands in L1" to "weights from L2 with a float rescale". |
| `q4kbench.c`, `wbench.c` | The Q4_K kernel, and the whole per-token weight stream (every Q4_K and Q6_K matrix), against the memory limit. Both need a model file. |
| `amx/` | The batched AMX kernels as first designed in C with intrinsics (kernels 3 to 14 in the notebook) and their harnesses. |
| `extract*.py` | Pull single tensors out of a GGUF file for the harnesses (needs the `gguf` Python package). |
| `*.sh` | The exact runs behind the notebook, as they were issued on the lab VM. They assume that VM's paths. |

Pin threads with care when you repeat these. On the 16-thread box, hyperthread siblings are CPU k and k+8, not 2k and
2k+1; an early set of "one thread per core" numbers in the notebook was taken with the wrong pinning and is corrected
there.
