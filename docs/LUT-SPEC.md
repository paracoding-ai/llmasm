> Design note from the lab, kept as written. It mentions a gateway, services and agent rules of our own setup
> that are not part of this repository.

# LUT-V1: lookup-table matrix math for writing (decode) on CPU

Owner: the operator, 14 Nov 2026: "do this one first ... spec it all out and fan out with up to 20 sub-agents".
Repo: asm-engine (GitLab root/asm-engine). Engine: `engines/gemma/engine_gemma.c` built with `-DG26` -> `build/engine_gemma26`,
served by `server/gemma_server.py` as `paracoding-gemma-fast` (port 18301). Model: `/var/lib/llmasm/models/gemma-4-26B_q4_0-it.gguf`.

## 1. Why, and the honest ceiling

Writing one token reads every weight it uses once: about 3.0 B active parameters (dense attention + dense MLP in 30 layers,
~1.57 B; 8 of 128 experts per layer, ~1.43 B) at Q4_0 (4.5 bits) = ~1.7 GB, plus the Q6_K output head (262,144 x 2,816,
0.61 GB) = ~2.3 GB per pass. A pass verifies up to KMAX draft tokens (MTP draft model), so the same bytes serve 1-8 tokens.
At 4 bits writing is mostly memory-bound, so a lookup-table (LUT) kernel cannot speed up Q4_0 much by itself. The win is:
**LUT kernels make 2-3-bit weights cheap to compute**, and 2-3-bit weights are fewer bytes per pass:

| weights | bits/weight (with scales) | bytes/pass (with Q6_K head) | ceiling vs today |
|---|---|---|---|
| Q4_0 today | 4.5 | ~2.3 GB | 1.0x |
| 3-bit, group 64 | ~3.25 | ~1.8 GB | ~1.3x |
| 2-bit, group 64 | ~2.25 | ~1.4 GB | ~1.65x |
| 2-bit + 4-bit head (LUT) | ~2.25 | ~1.1 GB | ~2.1x |

The ceiling only holds if (a) the kernel runs at memory speed at low bits, and (b) answer quality holds. (b) is the
go/no-go gate and is measured FIRST, before kernel work is integrated.

## 2. The technique (T-MAC style, bit-serial table lookup)

For y = W x with W quantized to b bits in groups: split W into b one-bit planes (W = sum_i 2^i W_i, plus zero/scale per
group). For each run of g=4 activations, precompute a table of all 16 sums of +-x over that run (int8 after quantizing x
per group, or int16). Each one-bit plane of 4 weights is then a 4-bit index into that table: one byte-shuffle
(vpshufb / vpermb on AVX-512, 64 lookups per instruction) replaces 4 multiply-adds. Accumulate per plane, shift by i,
apply group scale and zero. Tables are built once per activation vector (per token) and reused by every row of the
matrix, so their cost is O(K) while the lookups are O(rows x K / 4 x b). References: T-MAC (Microsoft Research, 2024,
"T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge"), LUT-GEMM, bitnet.cpp TL1/TL2 kernels.
The draft-verify pass has M = 1..8 tokens: tables per token; the kernel must handle M columns (weights read once).

## 3. Phases and gates

- P0 Baseline (measure, do not guess): bandwidth ceiling of this box (16 vCPU c4); time per writing pass split into
  dense projections, experts, output head, attention, other; at prompt 50 / 2k / 8k; KMAX 1 and 4. Effective GB/s of the
  current Q4_0 kernels (q4t_rows, vnni4_a, q6k_matvec).
- P1 Quality gate: candidate low-bit versions of the 26B (3-bit and 2-bit; per-group uniform scale+zero suits LUT
  exactly; K-quant / i-quant GGUFs from the baseline are the fast way to measure quality first). Measure with the baseline
  (the reference perplexity tool on the same text for every candidate, Q4_0 as the reference) and a 20-problem LiveCodeBench subset
  through the existing grader if time allows. GATE: a candidate whose perplexity is within ~3% of Q4_0 (3-bit) / ~8%
  (2-bit) goes on; worse ones are reported, not built.
- P2 Kernels: C reference (exact integer arithmetic, the oracle), then NASM AVX-512 kernels in the repo's style
  (`kernels/*.asm`, System V ABI, no libc): table build, LUT matvec for b = 2, 3, 4, M = 1..8 columns, row-group
  threading like `mv()`. Exhaustive tests against the reference (random shapes incl. K = 704, 2112, 2816, 4096; rows
  multiple of 16/64), then a microbench: GB/s of weight bytes read, vs the VNNI Q4_0 kernel on the same shape.
- P3 Engine: new tensor types (T_LUT2/T_LUT3/T_LUT4), an offline packer writing a sidecar file in the LUT layout (no
  load-time repack of 14 GB), loader, dispatch in `mvr`, the expert path (gathered experts), optional 4-bit LUT head.
  Behind `GEMMA_LUT=1` + a separate model path; the Q4_0 path stays the default.
- P4 End to end: writing tok/s (plain and with drafts) at 50/2k/8k prompts, same-token check against the reference
  implementation of the same quantization, quality re-check, then a report. Deploy only with the operator's OK.

## 4. Box rules for every agent (vmcp box, shared, production)

- Work only in your own folder `/srv/lut/<your-name>/` (a `git worktree` of `/opt/llmasm/repo` on branch
  `lut/<your-name>`). Never edit `/opt/llmasm/repo`, the gateway, the
  services, or another agent's folder. Commit to your branch; do not push to main (the lead integrates and pushes).
  Pushing your branch to origin is fine; never print the git remote URL (it holds a token): pipe push output through
  `sed -E 's#https?://[^ ]*#<remote>#g'`.
- CPU/RAM: the box has 16 vCPU / 58 GB; the production engine `paracoding-gemma-fast` holds ~34 GB. Anything that times
  something, uses more than 4 cores, or more than 6 GB RAM must hold the bench lock: `flock /run/llmasm-bench.lock <cmd>`.
  Stopping `paracoding-gemma-fast` (to free RAM/CPU for a quantization or an end-to-end run) is allowed only under the
  lock, and you must start it again (`systemctl start paracoding-gemma-fast`) as soon as you are done; say so in your report.
- Root shell is `mcp__Paracoding_AI__vmcp_sudo` (load it with ToolSearch). Each call times out at ~230 s: keep sleeps
  <= 175 s; run long jobs with `systemd-run --unit=lut-<name>-<job> --collect --quiet bash -c 'export HOME=/root; ...'`
  and poll. Never `pkill -f` a pattern that appears in your own command line.
- In sed/python replacement text, put comments on their own line (inline `# ...` has swallowed code before).
- No secrets: never read secret values (`gcloud secrets versions access`), never touch tokens or credentials.
- No new VMs, no public IPs, no GCP resource changes. Downloads: model weights only from Google or well-known
  quantizers of Google's Gemma 4 (e.g. Hugging Face: google/, unsloth/, bartowski/, ggml-org/); no weights of
  Chinese-origin models; do not run code downloaded from the internet except the baseline tools already on the box
  (`/opt/llmasm/the baseline/build/bin`). Disk: ~179 GB free; keep your files under 40 GB and delete scratch when done.
- Report: what you did, numbers measured (with the command), files/branch produced, what is left, and anything that
  surprised you. Claims must be measured, not assumed.
