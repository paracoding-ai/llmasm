# cloud: running on start/stop Spot VMs

Everything here was measured on Google Cloud Spot VMs that exist only while a test runs: C4 shapes (Xeon Platinum
8581C, Emerald Rapids) from 4 to 96 vCPUs, and a C3 176-vCPU shape (Xeon Platinum 8481C, four memory nodes) for the
very large models. No GPU in any of them.

| file | what |
|---|---|
| `fetch-model.sh` | `fetch-model.sh HF_REPO FILE`: copy a weight file to the VM, from your own bucket mirror in the same region when it has it, otherwise from Hugging Face. |
| `mirror-models.sh` | Put weight files into the bucket once, so a fresh VM loads a 60 GB model in under a minute instead of downloading it again. |
| `lab-startup.sh` | VM startup script with a safety stop: no test VM outlives ten hours. |

Set `BUCKET` to your own bucket. More machine-specific pieces live with the engines: `engines/gemma/bigbox/`
(one server per memory node on the 176-core machine), `engines/beam/` and `engines/ergo/` (staging several hundred
GB of weights into RAM), `wave/os/` (a disk image that boots straight into an engine), and `wave/tp/` and
`wave/netsplit/` (one model split across eight small VMs).

What we learned about the machines:

- Spot capacity for the big shapes comes and goes. Keep weights in a bucket in the same region and make the VM's
  startup script the whole job, so a preempted run costs only its own time.
- One thread per physical core. A second thread on the same core made both reading and writing slower on these Xeons.
- On a machine with several memory nodes, give each engine one node (its threads and its memory), and run one engine
  per node. One engine interleaved across four nodes wrote 25 tokens per second where a smaller one-node box wrote 72.
- Use 2 MB pages for the weights.
