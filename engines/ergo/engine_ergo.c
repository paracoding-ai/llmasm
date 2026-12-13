// engine_ergo.c -- Amazon Ergo (1.1T MoE: 64 layers, 256 experts top-8 + shared expert, MXFP4 experts) CPU engine. [ERGO-V1]
// Built from the engine_oss design: weights repacked at load into 16-row transposed tiles so one VPDPBUSD does 16 rows x 4
// inputs against a broadcast activation dword. Experts stay MXFP4 (4.25 bits); the bf16 matrices become per-32 int8 (Q8).
// Activations are 15-bit integers (128*h + l, two int8 passes). Needs AVX-512 F/BW/VNNI/VBMI (Zen 4/5, Sapphire Rapids+).
//
// [NUMA-V1] per-socket placement: every matrix is split by 16-row groups across the threads, and each thread's share of
// EVERY matrix lives in that thread's own arena, bound (mbind) to the node of the CPU the thread is pinned to and filled by
// that thread. At run time each thread only streams its own, node-local rows; only the small activation vectors cross.
//
// usage: engine_ergo MODEL_DIR THREADS      (MODEL_DIR: config.json, model.safetensors.index.json, the shards)
//   env ERGO_CONSUME=1   delete each shard after it is repacked (shards streamed into tmpfs by the agent)
//   env ERGO_CPUS=a,b,.. pin list (default: one thread per core first, then the second hyperthreads)
//   env ERGO_MAXP=n      context capacity (default 32768)
// stdin jobs (one per line):
//   G keep maxgen temp top_p seed n t1..tn  keep `keep` cached positions, feed n tokens, generate; -> "T id" ..., "D ..."
//   L keep n t1..tn                         feed n tokens; -> per position "P pos top1 logit1 id2 l2 .. (top 5)", then "D"
//   Q                                       quit
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <time.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <immintrin.h>
#include <signal.h>
static volatile sig_atomic_t STOPGEN; static void on_usr1(int s){ (void)s; STOPGEN = 1; }

static int H, NHQ, NKV, HD, NL, NE, TOPK, FI, SI, DI, V, WIN, NDENSE, GEVERY, QKVR;
static float EPS, RSCALE, RSF; static double THETA;
static long MAXP = 32768; static int NT = 32;
#define MAXB 1024         // [PREFILL-V2] most tokens per pass (runtime: ERGO_PB, default 256)
static int PB = 1024, GMIN = 4;
#define RING 2048           // sliding-layer KV ring (>= WIN + PB)
#define MAXT 512
static int PF = 4;          // software prefetch distance (tiles)
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void die(const char *m){ fprintf(stderr, "engine_ergo: %s\n", m); exit(1); }
static char *slurp(const char *p){ FILE *f = fopen(p, "rb"); if (!f) { perror(p); exit(1); } fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
  char *b = malloc(n + 1); if (fread(b, 1, n, f) != (size_t)n) die("short read"); b[n] = 0; fclose(f); return b; }
static double cfg(const char *js, const char *key, double def){ char pat[128]; snprintf(pat, 128, "\"%s\"", key); const char *p = strstr(js, pat);
  if (!p) return def; p = strchr(p + strlen(pat), ':'); if (!p) return def; p++; while (*p == ' ') p++; if (*p == 'n') return def; return strtod(p, 0); }
static float bf2f(uint16_t b){ uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static int RBF = 1; static float rbf(float x){ if (!RBF) return x; uint32_t u; memcpy(&u, &x, 4); u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000u; float f; memcpy(&f, &u, 4); return f; }

// ---------------- threads, barrier, NUMA
static int CPU[MAXT], NODE[MAXT]; static __thread int TID;
// [NUMA-V1] two-level barrier: threads meet on their node's counter (own cache line), the last of each node meets the others on
// one global counter. One cross-socket line per node per barrier instead of one per thread.
static int NNODE, NIX[MAXT], NCNT[64]; typedef struct { atomic_int c; char pad[60]; } padint; static padint BN[64], BF[64]; static atomic_int BG;
// [BAR-V2] arrival: per-node counter, then one global counter for the last of each node. Release: the very last thread writes one
// flag per node, and every thread spins on its own node's flag (was: all threads on one line, so the release had to reach every
// core of both sockets from one cache line: ~30 us per barrier at 128 threads).
static void barrier(void){ static __thread int ls = 0; ls ^= 1; int n = NIX[TID];
  if (atomic_fetch_add_explicit(&BN[n].c, 1, memory_order_acq_rel) == NCNT[n] - 1) { atomic_store_explicit(&BN[n].c, 0, memory_order_relaxed);
    if (atomic_fetch_add_explicit(&BG, 1, memory_order_acq_rel) == NNODE - 1) { atomic_store_explicit(&BG, 0, memory_order_relaxed);
      for (int k = 0; k < NNODE; k++) atomic_store_explicit(&BF[k].c, ls, memory_order_release); return; } }
  while (atomic_load_explicit(&BF[n].c, memory_order_acquire) != ls) _mm_pause(); }
static double BART; static void job_barbench(int t){ barrier(); double t0 = now(); for (int i = 0; i < 20000; i++) barrier(); if (t == 0) BART = (now() - t0) / 20000; }
static int cpu_node(int c){ char p[96]; for (int n = 0; n < 64; n++) { snprintf(p, 96, "/sys/devices/system/cpu/cpu%d/node%d", c, n); if (access(p, F_OK) == 0) return n; } return 0; }
static int first_sib(int c){ char p[128]; snprintf(p, 128, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c); FILE *f = fopen(p, "r"); int s = c; if (f) { if (fscanf(f, "%d", &s) != 1) s = c; fclose(f); } return s; }
static void pick_cpus(void){ const char *e = getenv("ERGO_CPUS"); int n = 0;
  if (e) { char *s = strdup(e), *t = strtok(s, ","); while (t && n < NT) { CPU[n++] = atoi(t); t = strtok(0, ","); } }
  else { int nc = sysconf(_SC_NPROCESSORS_ONLN), *lst[64], len[64] = {0}, pos[64] = {0}, nn = 0;   // per node: first hyperthreads, then the others;
    for (int d = 0; d < 64; d++) lst[d] = malloc(sizeof(int) * (nc + 1));                     // threads dealt round-robin over the nodes
    for (int pass = 0; pass < 2; pass++) for (int c = 0; c < nc; c++) if ((first_sib(c) == c) == (pass == 0)) { int d = cpu_node(c); lst[d][len[d]++] = c; if (d + 1 > nn) nn = d + 1; }
    while (n < NT) { int any = 0; for (int d = 0; d < nn && n < NT; d++) if (pos[d] < len[d]) { CPU[n++] = lst[d][pos[d]++]; any = 1; } if (!any) break; } }
  if (n < NT) die("not enough cpus for the thread count");
  int map[64]; for (int d = 0; d < 64; d++) map[d] = -1; NNODE = 0;
  int fake = getenv("ERGO_FAKENODES") ? atoi(getenv("ERGO_FAKENODES")) : 0;   // test hook: pretend CPUs alternate over `fake` nodes
  for (int t = 0; t < NT; t++) { NODE[t] = fake ? CPU[t] % fake : cpu_node(CPU[t]); if (map[NODE[t]] < 0) map[NODE[t]] = NNODE++; NIX[t] = map[NODE[t]]; NCNT[NIX[t]]++; } }
static void pin(int t){ cpu_set_t s; CPU_ZERO(&s); CPU_SET(CPU[t], &s); pthread_setaffinity_np(pthread_self(), sizeof s, &s); }
static void bind_node(void *p, long n, int node){ unsigned long mask[16] = {0}; mask[node / 64] |= 1UL << (node % 64);
  if (syscall(SYS_mbind, p, n, 2 /*MPOL_BIND*/, mask, 1024, 0) != 0 && node != 0) perror("mbind"); }

// ---------------- per-thread arenas and split matrices
static char *AR[MAXT]; static long ARSZ[MAXT], ARUSE[MAXT]; static int PASS;
typedef struct { int fmt, S; long rows, cols, nb, G; uint8_t **p; } mat;   // S: [KSPLIT-V1] each 16-row group split into S input ranges (MXFP4 only)
static int KS = 1;   // fmt 0 = Q8 (576 B tiles), 1 = MXFP4 (256 B nibbles + 16 B exps)
#define TQ8 576
static inline long gof(long G, int t){ return G * t / NT; }
static void mplan(mat *m, int fmt, long rows, long cols){
  m->fmt = fmt; m->rows = rows; m->cols = cols; m->nb = cols / 32; m->G = rows / 16; m->S = fmt ? KS : 1; if (rows % 16 || cols % 32 || m->nb % m->S) die("matrix shape");
  if (PASS == 1) m->p = malloc(sizeof(uint8_t *) * NT);
  for (int t = 0; t < NT; t++) { long U = m->G * m->S, ng = gof(U, t + 1) - gof(U, t), b = ng * (m->nb / m->S) * (fmt ? 272 : TQ8); b = (b + 4095) & ~4095L;
    if (PASS == 0) ARSZ[t] += b; else { m->p[t] = (uint8_t *)AR[t] + ARUSE[t]; ARUSE[t] += b; } } }

// ---------------- quantised activations: x ~ d * (128*h + l), |128h+l| <= 16191
typedef struct { int8_t *h, *l; float *d; int32_t *s; uint16_t *bf, *pk; long prow, pcols; } qa;   // pk/prow: [PK-V1] packed bf16 copy
static int FA8 = 0, A8P = 0, FBF = 0, BFP = 1, BFMIN = 8, R2 = 1;   // [BF-V1] FBF: batched passes also keep bf16 activations for the AMX-BF16 kernels   // [A8-V1] batched (prompt) passes: 8-bit activations, one integer pass; decode keeps 15-bit
static void qa_alloc(qa *a, long n){ a->h = aligned_alloc(64, n); a->l = aligned_alloc(64, n); a->d = malloc(n / 32 * 4); a->s = malloc(n / 32 * 4); a->bf = aligned_alloc(64, n * 2); }
static uint16_t *pk_pool(qa *a, int cnt, long rows, long n){ uint16_t *p = aligned_alloc(64, (rows + 16) * n * 2); memset(p, 0, (rows + 16) * n * 2);
  for (int k = 0; k < cnt; k++) { a[k].pk = p; a[k].prow = k; a[k].pcols = n; } return p; }
static void qa_pool(qa *a, int cnt, long n){ int8_t *h = aligned_alloc(64, (cnt + 16) * n), *l = aligned_alloc(64, (cnt + 16) * n); memset(h, 0, (cnt + 16) * n); memset(l, 0, (cnt + 16) * n);
  for (int k = 0; k < cnt; k++) { a[k].h = h + k * n; a[k].l = l + k * n; a[k].bf = 0; a[k].d = malloc(n / 32 * 4); a[k].s = malloc(n / 32 * 4); } }
static void quantb(const float *x, long b0, long b1, qa *a){ const __m512i r64 = _mm512_set1_epi32(64);
  if (FBF && a->pk) { uint16_t *base = a->pk + ((a->prow / 16) * (a->pcols / 32)) * 512 + (a->prow % 16) * 32;
    for (long b = b0; b < b1; b++) _mm512_store_si512(base + b * 512, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + b * 32 + 16), _mm512_loadu_ps(x + b * 32))); }
  if (FA8) { for (long b = b0; b < b1; b++) { __m512 v0 = _mm512_loadu_ps(x + b * 32), v1 = _mm512_loadu_ps(x + b * 32 + 16);
      float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1))); float id = amax != 0.f ? 127.f / amax : 0.f; __m512 iv = _mm512_set1_ps(id);
      __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, iv)), i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, iv));
      _mm_store_si128((__m128i *)(a->h + b * 32), _mm512_cvtepi32_epi8(i0)); _mm_store_si128((__m128i *)(a->h + b * 32 + 16), _mm512_cvtepi32_epi8(i1));
      a->s[b] = _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1)); a->d[b] = amax / 127.f; } return; }
  for (long b = b0; b < b1; b++) { __m512 v0 = _mm512_loadu_ps(x + b * 32), v1 = _mm512_loadu_ps(x + b * 32 + 16);
    float amax = _mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1))); float id = amax != 0.f ? 16191.f / amax : 0.f; __m512 iv = _mm512_set1_ps(id);
    __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, iv)), i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, iv));
    __m512i h0 = _mm512_srai_epi32(_mm512_add_epi32(i0, r64), 7), h1 = _mm512_srai_epi32(_mm512_add_epi32(i1, r64), 7);
    __m512i l0 = _mm512_sub_epi32(i0, _mm512_slli_epi32(h0, 7)), l1 = _mm512_sub_epi32(i1, _mm512_slli_epi32(h1, 7));
    _mm_store_si128((__m128i *)(a->h + b * 32), _mm512_cvtepi32_epi8(h0)); _mm_store_si128((__m128i *)(a->h + b * 32 + 16), _mm512_cvtepi32_epi8(h1));
    _mm_store_si128((__m128i *)(a->l + b * 32), _mm512_cvtepi32_epi8(l0)); _mm_store_si128((__m128i *)(a->l + b * 32 + 16), _mm512_cvtepi32_epi8(l1));
    a->s[b] = _mm512_reduce_add_epi32(_mm512_add_epi32(i0, i1)); a->d[b] = amax / 16191.f; } }
static void quant(const float *x, long n, qa *a){ quantb(x, 0, n / 32, a); }
static inline __m512i bc(const int8_t *p){ int32_t v; memcpy(&v, p, 4); return _mm512_set1_epi32(v); }

// ---------------- Q8 tiles (per 16-row group g, 32-input block b): 16 f32 row scales | 8 x 64 B: vector c, row i bytes 4i..4i+3 =
// (w_i[4c..4c+3] + 128) as u8. VPDPBUSD(u8 weights, s8 activations) then subtracts 128 * sum(activations of the block).
static void rp_q8(mat *m, int t, const uint16_t *src, int trans){   // src bf16: [rows][cols], or [cols][rows] when trans
  long G0 = gof(m->G, t), G1 = gof(m->G, t + 1), nb = m->nb, R = m->rows, C = m->cols;
  for (long g = G0; g < G1; g++) for (long b = 0; b < nb; b++) { uint8_t *tl = m->p[t] + ((g - G0) * nb + b) * TQ8; float w[16][32];
    for (int i = 0; i < 16; i++) for (int k = 0; k < 32; k++) { long r = g * 16 + i, c = b * 32 + k; w[i][k] = bf2f(trans ? src[c * R + r] : src[r * C + c]); }
    for (int i = 0; i < 16; i++) { float a = 0; for (int k = 0; k < 32; k++) a = fmaxf(a, fabsf(w[i][k])); float d = a / 127.f, id = a ? 127.f / a : 0;
      memcpy(tl + 4 * i, &d, 4);
      for (int k = 0; k < 32; k++) { int q = (int)nearbyintf(w[i][k] * id); if (q > 127) q = 127; if (q < -127) q = -127; tl[64 + 64 * (k / 4) + 4 * i + (k % 4)] = (uint8_t)(q + 128); } } } }

// ---------------- [AMX-V1] batched (prefill) Q8 matmuls on AMX tiles. A Q8 tile's 512 weight bytes are already an AMX B tile in VNNI
// order (8 rows = k-groups of 4, 64 B = 16 output rows x 4). Per 32-input block: TDPBSUD for the high and the low activation bytes
// (16 tokens x 16 rows), then the per-row x per-token scales in AVX-512. Decode (1 token) stays on VPDPBUSD: it is memory-bound.
static int AMX = 0, AMXMIN = 4; static __thread int TCFG;
typedef struct { uint8_t palette, start; uint8_t res[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((packed)) tilecfg;
static void amx_init(void){ if (getenv("ERGO_AMX") && !atoi(getenv("ERGO_AMX"))) return; unsigned a, b, c, d; __asm__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "a"(7), "c"(0));
  if (!((d >> 25) & 1)) { fprintf(stderr, "no AMX-INT8 on this CPU: prefill uses VPDPBUSD\n"); return; }
  if (syscall(SYS_arch_prctl, 0x1023 /*ARCH_REQ_XCOMP_PERM*/, 18 /*XTILEDATA*/)) { perror("arch_prctl(AMX)"); return; } AMX = 1; fprintf(stderr, "AMX on for batched matmuls\n"); }
static void tcfgid(int id){ if (TCFG == id) return; tilecfg c; memset(&c, 0, sizeof c); c.palette = 1;
  if (id == 1) { for (int i = 0; i < 2; i++) { c.rows[i] = 16; c.colsb[i] = 64; } for (int i = 2; i < 4; i++) { c.rows[i] = 16; c.colsb[i] = 32; } c.rows[4] = 8; c.colsb[4] = 64; }
  else if (id == 2 || id == 4) for (int i = 0; i < 8; i++) { c.rows[i] = 16; c.colsb[i] = 64; }   // bf16: C0-C3, A tmm4/5, B tmm6/7
  else { for (int i = 0; i < 6; i++) { c.rows[i] = 16; c.colsb[i] = 64; } c.rows[6] = 16; c.colsb[6] = 32; c.rows[7] = 8; c.colsb[7] = 64; }   // attention
  _tile_loadconfig(&c); TCFG = id; }
static void tcfg(void){ tcfgid(1); }
static void mm_q8_amx(const mat *m, int t, qa *const *A, int na, float *const *Y){ tcfg();
  long G0 = gof(m->G, t), G1 = gof(m->G, t + 1), nb = m->nb, C = m->cols; const uint8_t *base = m->p[t];
  int32_t ch[16][16] __attribute__((aligned(64))), cl[16][16] __attribute__((aligned(64))); float acc[MAXB][16] __attribute__((aligned(64)));
  for (long g = G0; g < G1; g++) { const uint8_t *row = base + (g - G0) * nb * TQ8; memset(acc, 0, sizeof(float) * 16 * na);
    for (long b = 0; b < nb; b++) { const uint8_t *tl = row + b * TQ8; if (PF) { const char *pf = (const char *)tl + PF * TQ8; for (int k = 0; k < 9; k++) _mm_prefetch(pf + 64 * k, _MM_HINT_T0); }
      _tile_loadd(4, tl + 64, 64); __m512 sc = _mm512_load_ps((const float *)tl);
      for (int a0 = 0; a0 < na; a0 += 16) { int an = na - a0 < 16 ? na - a0 : 16;
        _tile_zero(0); _tile_loadd(2, A[a0]->h + b * 32, C); _tile_dpbsud(0, 2, 4); _tile_stored(0, ch, 64);
        if (!FA8) { _tile_zero(1); _tile_loadd(3, A[a0]->l + b * 32, C); _tile_dpbsud(1, 3, 4); _tile_stored(1, cl, 64); }
        for (int j = 0; j < an; j++) { const qa *q = A[a0 + j];
          __m512i it = FA8 ? _mm512_sub_epi32(_mm512_load_si512(ch[j]), _mm512_set1_epi32(128 * q->s[b])) : _mm512_sub_epi32(_mm512_add_epi32(_mm512_slli_epi32(_mm512_load_si512(ch[j]), 7), _mm512_load_si512(cl[j])), _mm512_set1_epi32(128 * q->s[b]));
          _mm512_store_ps(acc[a0 + j], _mm512_fmadd_ps(_mm512_cvtepi32_ps(it), _mm512_mul_ps(sc, _mm512_set1_ps(q->d[b])), _mm512_load_ps(acc[a0 + j]))); } } }
    for (int j = 0; j < na; j++) _mm512_storeu_ps(Y[j] + g * 16, _mm512_load_ps(acc[j])); } }
static int contig(qa *const *A, int na, long n){ for (int j = 1; j < na; j++) if (A[j]->h != A[0]->h + j * n || A[j]->l != A[0]->l + j * n) return 0; return 1; }

// ---------------- [BF-V1] AMX-BF16 for batched passes. MXFP4 weights convert to bf16 exactly (fp4 value with the block exponent
// added to the bf16 exponent field), Q8 tiles to bf16 (q * row scale, rounded). Each 16-row unit is decoded once into a bf16
// VNNI-2 B tile per 32 inputs (L2), then up to 64 tokens at a time accumulate in fp32 tiles over the WHOLE row: no per-block
// integer epilogue. Activations: bf16 copies made by quantb. Same arithmetic class as the transformers model (bf16 x bf16 -> fp32).
static const uint16_t FP4BF[32] = {0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0, 0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0,
                                   0x0000, 0x3F00, 0x3F80, 0x3FC0, 0x4000, 0x4040, 0x4080, 0x40C0, 0x8000, 0xBF00, 0xBF80, 0xBFC0, 0xC000, 0xC040, 0xC080, 0xC0C0};
static inline void pairs_store(__m512i v0, __m512i v1, uint16_t *row0){   // v0: rows 0-7, v1: rows 8-15, word 4r+q -> B rows (q0,q1) and (q2,q3)
  const __m512i ie = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30), io = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31);
  _mm512_store_si512(row0, _mm512_permutex2var_epi32(v0, ie, v1)); _mm512_store_si512(row0 + 32, _mm512_permutex2var_epi32(v0, io, v1)); }
static inline void mx2bf(const uint8_t *tl, const uint8_t *ex16, uint16_t *bt){
  const __m512i lutw = _mm512_loadu_si512(FP4BF), m15 = _mm512_set1_epi8(15), s7 = _mm512_set1_epi16(7);
  static const uint16_t R0W[32] = {0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3,4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7}; __m512i r0 = _mm512_loadu_si512(R0W), r1 = _mm512_add_epi16(r0, _mm512_set1_epi16(8));
  __m512i e16 = _mm512_cvtepu8_epi16(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)ex16)));   // e' = e - 1
  __m512i ea = _mm512_slli_epi16(_mm512_sub_epi16(e16, _mm512_set1_epi16(126)), 7), E0 = _mm512_permutexvar_epi16(r0, ea), E1 = _mm512_permutexvar_epi16(r1, ea);
  __mmask32 z0 = _mm512_test_epi16_mask(_mm512_permutexvar_epi16(r0, e16), _mm512_permutexvar_epi16(r0, e16)), z1 = _mm512_test_epi16_mask(_mm512_permutexvar_epi16(r1, e16), _mm512_permutexvar_epi16(r1, e16));
  for (int c = 0; c < 4; c++) { __m512i w = _mm512_load_si512(tl + 64 * c);
    for (int hf = 0; hf < 2; hf++) { __m512i nb = hf ? _mm512_and_si512(_mm512_srli_epi16(w, 4), m15) : _mm512_and_si512(w, m15);
      __m512i a0 = _mm512_cvtepu8_epi16(_mm512_castsi512_si256(nb)), a1 = _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(nb, 1));
      __m512i v0 = _mm512_permutexvar_epi16(a0, lutw), v1 = _mm512_permutexvar_epi16(a1, lutw);
      v0 = _mm512_mask_add_epi16(v0, _mm512_test_epi16_mask(a0, s7) & z0, v0, E0); v1 = _mm512_mask_add_epi16(v1, _mm512_test_epi16_mask(a1, s7) & z1, v1, E1);
      v0 = _mm512_maskz_mov_epi16(z0, v0); v1 = _mm512_maskz_mov_epi16(z1, v1);
      pairs_store(v0, v1, bt + (hf ? 8 + 2 * c : 2 * c) * 32); } } }
static inline void q8tobf(const uint8_t *tl, uint16_t *bt){ __m512 sc = _mm512_load_ps((const float *)tl); const __m512i o128 = _mm512_set1_epi32(128);
  for (int c = 0; c < 8; c++) { __m512i w = _mm512_load_si512(tl + 64 + 64 * c); __m512 f[4];
    for (int p = 0; p < 4; p++) { __m512i i32 = _mm512_sub_epi32(_mm512_cvtepu8_epi32(_mm512_extracti32x4_epi32(w, p)), o128);
      __m512i ix = _mm512_setr_epi32(4*p,4*p,4*p,4*p, 4*p+1,4*p+1,4*p+1,4*p+1, 4*p+2,4*p+2,4*p+2,4*p+2, 4*p+3,4*p+3,4*p+3,4*p+3);
      f[p] = _mm512_mul_ps(_mm512_cvtepi32_ps(i32), _mm512_permutexvar_ps(ix, sc)); }
    pairs_store((__m512i)_mm512_cvtne2ps_pbh(f[1], f[0]), (__m512i)_mm512_cvtne2ps_pbh(f[3], f[2]), bt + 2 * c * 32); } }
static void bf_run(const uint16_t *BB, long nbp, long b0, qa *const *A, int na, long C, float *const *Y, long yoff){ tcfgid(2); float ct[16][16] __attribute__((aligned(64)));
  const uint16_t *pk = A[0]->pk; long rb = A[0]->prow / 16, nbc = C / 32;
  for (int a0 = 0; a0 < na; a0 += 64) { int nq = (na - a0 + 15) / 16; if (nq > 4) nq = 4;
    _tile_zero(0); if (nq > 1) _tile_zero(1); if (nq > 2) _tile_zero(2); if (nq > 3) _tile_zero(3);
    for (long bb = 0; bb < nbp; bb++) { _tile_loadd(5, BB + bb * 512, 64); long off = (b0 + bb) * 32;
      const uint16_t *ap = pk + ((rb + a0 / 16) * nbc + b0 + bb) * 512; (void)off;
      _tile_loadd(4, ap, 64); _tile_dpbf16ps(0, 4, 5);
      if (nq > 1) { _tile_loadd(4, ap + nbc * 512, 64); _tile_dpbf16ps(1, 4, 5); }
      if (nq > 2) { _tile_loadd(4, ap + 2 * nbc * 512, 64); _tile_dpbf16ps(2, 4, 5); }
      if (nq > 3) { _tile_loadd(4, ap + 3 * nbc * 512, 64); _tile_dpbf16ps(3, 4, 5); } }
    for (int q = 0; q < nq; q++) { if (q == 0) _tile_stored(0, ct, 64); else if (q == 1) _tile_stored(1, ct, 64); else if (q == 2) _tile_stored(2, ct, 64); else _tile_stored(3, ct, 64);
      int rows = na - a0 - 16 * q; if (rows > 16) rows = 16; for (int j = 0; j < rows; j++) _mm512_storeu_ps(Y[a0 + 16 * q + j] + yoff, _mm512_load_ps(ct[j])); } } }

// [BF-V2] 2x2 register blocking (Intel's AMX GEMM shape): two 16-row weight units x two 16-token groups -> four fp32 accumulators,
// two A tiles, two B tiles, so consecutive TDPBF16PS never wait on a tile register another one is still reading.
static void bf_run2(const uint16_t *B0, const uint16_t *B1, int two, long nbp, long b0, qa *const *A, int na, long C, float *const *Y, long yoff0, long yoff1){
  tcfgid(4); float ct[16][16] __attribute__((aligned(64))); const uint16_t *pk = A[0]->pk; long rb = A[0]->prow / 16, nbc = C / 32;
  for (int a0 = 0; a0 < na; a0 += 32) { int nq = na - a0 > 16 ? 2 : 1;
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    const uint16_t *ap = pk + ((rb + a0 / 16) * nbc + b0) * 512, *ap2 = ap + nbc * 512;
    if (two && nq == 2) for (long bb = 0; bb < nbp; bb++) { _tile_loadd(6, B0 + bb * 512, 64); _tile_loadd(4, ap + bb * 512, 64); _tile_loadd(7, B1 + bb * 512, 64); _tile_loadd(5, ap2 + bb * 512, 64);
        _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(2, 4, 7); _tile_dpbf16ps(1, 5, 6); _tile_dpbf16ps(3, 5, 7); }
    else if (two) for (long bb = 0; bb < nbp; bb++) { _tile_loadd(6, B0 + bb * 512, 64); _tile_loadd(4, ap + bb * 512, 64); _tile_loadd(7, B1 + bb * 512, 64); _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(2, 4, 7); }
    else if (nq == 2) for (long bb = 0; bb < nbp; bb++) { _tile_loadd(6, B0 + bb * 512, 64); _tile_loadd(4, ap + bb * 512, 64); _tile_loadd(5, ap2 + bb * 512, 64); _tile_dpbf16ps(0, 4, 6); _tile_dpbf16ps(1, 5, 6); }
    else for (long bb = 0; bb < nbp; bb += 2) { _tile_loadd(6, B0 + bb * 512, 64); _tile_loadd(4, ap + bb * 512, 64); _tile_dpbf16ps(0, 4, 6);
        if (bb + 1 < nbp) { _tile_loadd(7, B0 + (bb + 1) * 512, 64); _tile_loadd(5, ap + (bb + 1) * 512, 64); _tile_dpbf16ps(1, 5, 7); } }
    if (!two && nq == 1) { float c2[16][16] __attribute__((aligned(64))); _tile_stored(0, ct, 64); _tile_stored(1, c2, 64); int rows = na - a0 < 16 ? na - a0 : 16;
      for (int j = 0; j < rows; j++) _mm512_storeu_ps(Y[a0 + j] + yoff0, _mm512_add_ps(_mm512_load_ps(ct[j]), _mm512_load_ps(c2[j]))); continue; }
    for (int q = 0; q < 4; q++) { if (!two && q >= 2) break; if (q % 2 == 1 && nq < 2) continue;
      if (q == 0) _tile_stored(0, ct, 64); else if (q == 1) _tile_stored(1, ct, 64); else if (q == 2) _tile_stored(2, ct, 64); else _tile_stored(3, ct, 64);
      int c0 = a0 + 16 * (q % 2), rows = na - c0 < 16 ? na - c0 : 16; long yo = q < 2 ? yoff0 : yoff1;
      for (int j = 0; j < rows; j++) _mm512_storeu_ps(Y[c0 + j] + yo, _mm512_load_ps(ct[j])); } } }
static __thread uint16_t *BBF; static __thread uint64_t CYD, CYR; static uint64_t CYDT, CYRT;   // [BFPROF] decode / tile-run cycles (thread 0)
static void mm_q8_bf(const mat *m, int t, qa *const *A, int na, float *const *Y){ if (!BBF) BBF = aligned_alloc(64, 2200L * 1024);
  long G0 = gof(m->G, t), G1 = gof(m->G, t + 1), nb = m->nb; const uint8_t *base = m->p[t];
  if (!R2) { for (long g = G0; g < G1; g++) { const uint8_t *row = base + (g - G0) * nb * TQ8; for (long b = 0; b < nb; b++) q8tobf(row + b * TQ8, BBF + b * 512); bf_run(BBF, nb, 0, A, na, m->cols, Y, g * 16); } return; }
  for (long g = G0; g < G1; g += 2) { int two = g + 1 < G1; for (int k = 0; k <= two; k++) { const uint8_t *row = base + (g + k - G0) * nb * TQ8; for (long b = 0; b < nb; b++) q8tobf(row + b * TQ8, BBF + (k * nb + b) * 512); }
    bf_run2(BBF, BBF + nb * 512, two, nb, 0, A, na, m->cols, Y, g * 16, (g + 1) * 16); } }
static void mm_mx_bf(const mat *m, int t, qa *const *A, int na, float *const *Y, long pstr){ if (!BBF) BBF = aligned_alloc(64, 2200L * 1024);
  long S = m->S, U = m->G * S, u0 = gof(U, t), u1 = gof(U, t + 1), nbp = m->nb / S, nu = u1 - u0; const uint8_t *nib = m->p[t], *ex = nib + nu * nbp * 256;
  if (!R2) { for (long u = u0; u < u1; u++) { long g = u / S, p = u % S; for (long bb = 0; bb < nbp; bb++) { long ix = (u - u0) * nbp + bb; mx2bf(nib + ix * 256, ex + ix * 16, BBF + bb * 512); }
      bf_run(BBF, nbp, p * nbp, A, na, m->cols, Y, p * pstr + g * 16); } return; }
  for (long u = u0; u < u1; u += (S == 1 ? 2 : 1)) { long g = u / S, p = u % S; int two = S == 1 && u + 1 < u1; uint64_t c0 = __rdtsc();
    for (int k = 0; k <= two; k++) for (long bb = 0; bb < nbp; bb++) { long ix = (u + k - u0) * nbp + bb; mx2bf(nib + ix * 256, ex + ix * 16, BBF + (k * nbp + bb) * 512); }
    uint64_t c1 = __rdtsc(); bf_run2(BBF, BBF + nbp * 512, two, nbp, p * nbp, A, na, m->cols, Y, p * pstr + g * 16, p * pstr + (g + 1) * 16); CYD += c1 - c0; CYR += __rdtsc() - c1; } if (t == 0) { CYDT = CYD; CYRT = CYR; } }
static int contig_bf(qa *const *A, int na, long n){ if (!A[0]->pk || A[0]->pcols != n || A[0]->prow % 16) return 0; for (int j = 1; j < na; j++) if (A[j]->pk != A[0]->pk || A[j]->prow != A[0]->prow + j) return 0; return 1; }
static void mm_q8(const mat *m, int t, qa *const *A, int na, float *const *Y){
  if (FBF && na >= 1 && contig_bf(A, na, m->cols)) { mm_q8_bf(m, t, A, na, Y); return; }
  if (AMX && na >= AMXMIN && na <= MAXB && contig(A, na, m->cols)) { mm_q8_amx(m, t, A, na, Y); return; }
  long G0 = gof(m->G, t), G1 = gof(m->G, t + 1), nb = m->nb; const uint8_t *base = m->p[t];
  for (long g = G0; g < G1; g++) { const uint8_t *row = base + (g - G0) * nb * TQ8;
    for (int a0 = 0; a0 < na; a0 += 4) { int an = na - a0 < 4 ? na - a0 : 4; __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
      for (long b = 0; b < nb; b++) { const uint8_t *tl = row + b * TQ8; if (PF) { const char *pf = (const char *)tl + PF * TQ8; for (int k = 0; k < 9; k++) _mm_prefetch(pf + 64 * k, _MM_HINT_T0); }
        __m512 sc = _mm512_load_ps((const float *)tl); __m512i w[8]; for (int c = 0; c < 8; c++) w[c] = _mm512_load_si512(tl + 64 + 64 * c);
        for (int j = 0; j < an; j++) { const qa *q = A[a0 + j]; const int8_t *hh = q->h + b * 32, *ll = q->l + b * 32;
          __m512i h0 = _mm512_setzero_si512(), h1 = h0, l0 = h0, l1 = h0;
          if (FA8) for (int c = 0; c < 8; c += 2) { h0 = _mm512_dpbusd_epi32(h0, w[c], bc(hh + 4 * c)); h1 = _mm512_dpbusd_epi32(h1, w[c + 1], bc(hh + 4 * c + 4)); }
          else for (int c = 0; c < 8; c += 2) { h0 = _mm512_dpbusd_epi32(h0, w[c], bc(hh + 4 * c)); h1 = _mm512_dpbusd_epi32(h1, w[c + 1], bc(hh + 4 * c + 4));
                                           l0 = _mm512_dpbusd_epi32(l0, w[c], bc(ll + 4 * c)); l1 = _mm512_dpbusd_epi32(l1, w[c + 1], bc(ll + 4 * c + 4)); }
          __m512i it = FA8 ? _mm512_sub_epi32(_mm512_add_epi32(h0, h1), _mm512_set1_epi32(128 * q->s[b])) : _mm512_sub_epi32(_mm512_add_epi32(_mm512_slli_epi32(_mm512_add_epi32(h0, h1), 7), _mm512_add_epi32(l0, l1)), _mm512_set1_epi32(128 * q->s[b]));
          acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(it), _mm512_mul_ps(sc, _mm512_set1_ps(q->d[b])), acc[j]); } }
      for (int j = 0; j < an; j++) _mm512_storeu_ps(Y[a0 + j] + g * 16, acc[j]); } } }

// ---------------- MXFP4 tiles: nibbles [g][b][4 x 64 B] (vector c, row i bytes 4i..4i+3: low nibbles = inputs 4c.., high = 16+4c..),
// then exponents [g][b][16] stored as e-1 so (e' << 23) is the float 2^(e-128) = 0.5 * 2^(e-127) (the LUT holds 2*fp4 + 12).
static void rp_mx(mat *m, int t, const uint8_t *q, const uint8_t *s){   // q: [rows][cols/2] (low nibble = even input), s: [rows][cols/32] e8m0
  long S = m->S, U = m->G * S, u0 = gof(U, t), u1 = gof(U, t + 1), nb = m->nb, nbp = nb / S, nu = u1 - u0; uint8_t *nib = m->p[t], *ex = nib + nu * nbp * 256;
  for (long u = u0; u < u1; u++) { long g = u / S, p = u % S; for (long bb = 0; bb < nbp; bb++) { long b = p * nbp + bb, ix = (u - u0) * nbp + bb; uint8_t *tl = nib + ix * 256, *e = ex + ix * 16;
    for (int i = 0; i < 16; i++) { long r = g * 16 + i; const uint8_t *src = q + r * (m->cols / 2) + b * 16; uint8_t n[32];
      for (int j = 0; j < 16; j++) { n[2 * j] = src[j] & 15; n[2 * j + 1] = src[j] >> 4; }
      uint8_t ee = s[r * nb + b]; e[i] = ee ? ee - 1 : 0;
      for (int c = 0; c < 4; c++) for (int kk = 0; kk < 4; kk++) tl[64 * c + 4 * i + kk] = (uint8_t)(n[4 * c + kk] | (n[16 + 4 * c + kk] << 4)); } } } }
static void mm_mx_amx(const mat *m, int t, qa *const *A, int na, float *const *Y, long pstr);
static void mm_mx(const mat *m, int t, qa *const *A, int na, float *const *Y, long pstr){   // part p of row group g -> Y[j] + p*pstr + 16g
  if (FBF && na >= BFMIN && contig_bf(A, na, m->cols)) { mm_mx_bf(m, t, A, na, Y, pstr); return; }   // [BF-V3] few tokens: VNNI straight on MXFP4 (no decode)
  if (AMX && na >= AMXMIN && na <= MAXB * 16 && contig(A, na, m->cols)) { mm_mx_amx(m, t, A, na, Y, pstr); return; }
  long S = m->S, U = m->G * S, u0 = gof(U, t), u1 = gof(U, t + 1), nbp = m->nb / S, nu = u1 - u0; const uint8_t *nib = m->p[t], *ex = nib + nu * nbp * 256;
  const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0)), mk = _mm512_set1_epi8(15);
  for (long u = u0; u < u1; u++) { long g = u / S, p = u % S; for (int a0 = 0; a0 < na; a0 += 4) { int an = na - a0 < 4 ? na - a0 : 4;
    __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
    for (long bb = 0; bb < nbp; bb++) { long b = p * nbp + bb, ix = (u - u0) * nbp + bb; const uint8_t *tl = nib + ix * 256;
      if (PF) { const char *pf = (const char *)tl + PF * 256; _mm_prefetch(pf, _MM_HINT_T0); _mm_prefetch(pf + 64, _MM_HINT_T0); _mm_prefetch(pf + 128, _MM_HINT_T0); _mm_prefetch(pf + 192, _MM_HINT_T0); }
      __m512i lo[4], hi[4]; for (int c = 0; c < 4; c++) { __m512i w = _mm512_load_si512(tl + 64 * c);
        lo[c] = _mm512_shuffle_epi8(lut, _mm512_and_si512(w, mk)); hi[c] = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(w, 4), mk)); }
      __m512 sc = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(ex + ix * 16))), 23));
      for (int j = 0; j < an; j++) { const qa *q = A[a0 + j]; const int8_t *hh = q->h + b * 32, *ll = q->l + b * 32;
        __m512i h0 = _mm512_setzero_si512(), h1 = h0, l0 = h0, l1 = h0;
        if (FA8) for (int c = 0; c < 4; c++) { h0 = _mm512_dpbusd_epi32(h0, lo[c], bc(hh + 4 * c)); h1 = _mm512_dpbusd_epi32(h1, hi[c], bc(hh + 16 + 4 * c)); }
        else for (int c = 0; c < 4; c++) { h0 = _mm512_dpbusd_epi32(h0, lo[c], bc(hh + 4 * c)); h1 = _mm512_dpbusd_epi32(h1, hi[c], bc(hh + 16 + 4 * c));
                                       l0 = _mm512_dpbusd_epi32(l0, lo[c], bc(ll + 4 * c)); l1 = _mm512_dpbusd_epi32(l1, hi[c], bc(ll + 16 + 4 * c)); }
        __m512i it = FA8 ? _mm512_sub_epi32(_mm512_add_epi32(h0, h1), _mm512_set1_epi32(12 * q->s[b])) : _mm512_sub_epi32(_mm512_add_epi32(_mm512_slli_epi32(_mm512_add_epi32(h0, h1), 7), _mm512_add_epi32(l0, l1)), _mm512_set1_epi32(12 * q->s[b]));
        acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(it), _mm512_mul_ps(sc, _mm512_set1_ps(q->d[b])), acc[j]); } }
    for (int j = 0; j < an; j++) _mm512_storeu_ps(Y[a0 + j] + p * pstr + g * 16, acc[j]); } } }


// [AMX-EXP-V1] batched MXFP4 experts on AMX: the 4 nibble vectors of a tile decode (VPSHUFB) into the 8 rows of a VNNI B tile
// (low nibbles = k-groups 0-3, high = 4-7) in L1; the tokens routed to the expert sit in one contiguous gathered block (A tile).
// Same integer sums and the same per-block float epilogue as the VPDPBUSD path, so results are bit-identical.
static void mm_mx_amx(const mat *m, int t, qa *const *A, int na, float *const *Y, long pstr){ tcfg();
  // [AMX-EXP-V2] signed weights (2*fp4, TDPBSSD: no offset correction); each unit's tiles decoded once into L2 (BB) with their
  // scales (SB); then per 16 tokens all blocks run with the 16 accumulators kept in registers.
  static __thread uint8_t *BB; static __thread float *SB; if (!BB) { BB = aligned_alloc(64, 512L * 1024); SB = aligned_alloc(64, 64L * 1024); }
  long S = m->S, U = m->G * S, u0 = gof(U, t), u1 = gof(U, t + 1), nbp = m->nb / S, nu = u1 - u0, C = m->cols; const uint8_t *nib = m->p[t], *ex = nib + nu * nbp * 256;
  const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)), mk = _mm512_set1_epi8(15);
  int32_t ch[16][16] __attribute__((aligned(64))), cl[16][16] __attribute__((aligned(64)));
  for (long u = u0; u < u1; u++) { long g = u / S, p = u % S;
    for (long bb = 0; bb < nbp; bb++) { long ix = (u - u0) * nbp + bb; const uint8_t *tl = nib + ix * 256; uint8_t *bt = BB + bb * 512;
      for (int c = 0; c < 4; c++) { __m512i w = _mm512_load_si512(tl + 64 * c);
        _mm512_store_si512(bt + 64 * c, _mm512_shuffle_epi8(lut, _mm512_and_si512(w, mk))); _mm512_store_si512(bt + 256 + 64 * c, _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(w, 4), mk))); }
      _mm512_store_ps(SB + bb * 16, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)(ex + ix * 16))), 23))); }
    for (int a0 = 0; a0 < na; a0 += 16) { int an = na - a0 < 16 ? na - a0 : 16; __m512 acc[16]; for (int j = 0; j < 16; j++) acc[j] = _mm512_setzero_ps();
      const int8_t *ah = A[a0]->h, *al = A[a0]->l;
      for (long bb = 0; bb < nbp; bb++) { long b = p * nbp + bb;
        _tile_loadd(4, BB + bb * 512, 64); _tile_zero(0); _tile_loadd(2, ah + b * 32, C); _tile_dpbssd(0, 2, 4); _tile_stored(0, ch, 64);
        if (!FA8) { _tile_zero(1); _tile_loadd(3, al + b * 32, C); _tile_dpbssd(1, 3, 4); _tile_stored(1, cl, 64); } __m512 sc = _mm512_load_ps(SB + bb * 16);
        for (int j = 0; j < an; j++) { __m512i it = FA8 ? _mm512_load_si512(ch[j]) : _mm512_add_epi32(_mm512_slli_epi32(_mm512_load_si512(ch[j]), 7), _mm512_load_si512(cl[j]));
          acc[j] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(it), _mm512_mul_ps(sc, _mm512_set1_ps(A[a0 + j]->d[b])), acc[j]); } }
      for (int j = 0; j < an; j++) _mm512_storeu_ps(Y[a0 + j] + p * pstr + g * 16, acc[j]); } } }

// ---------------- model
typedef struct { mat qkv, o, up, dn, sup, sdn, *eup, *edn; float *rw, *rb; uint16_t *rwb, *rwt; float *en, *sn, *qn, *kn, *nin, *npa, *npf, *npff, *ga[2], *gr[2]; int dense, glob; } layer;
static layer *LY; static mat LM; static float *EMB, *NORMW;
static void plan(void){ for (int l = 0; l < NL; l++) { layer *y = &LY[l]; mplan(&y->qkv, 0, QKVR, H); mplan(&y->o, 0, H, NHQ * HD);
    if (y->dense) { mplan(&y->up, 0, DI, H); mplan(&y->dn, 0, H, DI); }
    else { mplan(&y->sup, 0, SI, H); mplan(&y->sdn, 0, H, SI); if (PASS == 0) { y->eup = calloc(NE, sizeof(mat)); y->edn = calloc(NE, sizeof(mat)); }
      for (int e = 0; e < NE; e++) { mplan(&y->eup[e], 1, FI, H); mplan(&y->edn[e], 1, H, FI); } } }
  mplan(&LM, 0, V, H); }

// ---------------- safetensors
typedef struct { char *hdr; uint8_t *base; long size; int fd; char path[512]; } stf;
static char *DIR, *IDX; static int CONSUME;
static void st_open(stf *f, const char *name){ snprintf(f->path, 512, "%s/%s", DIR, name); struct stat sb; double t0 = now(); int warned = 0;
  while (stat(f->path, &sb) != 0) { if (!warned && now() - t0 > 5) { fprintf(stderr, "waiting for %s\n", f->path); warned = 1; } usleep(200000); }
  f->fd = open(f->path, O_RDONLY); f->size = sb.st_size; f->base = mmap(0, f->size, PROT_READ, MAP_SHARED, f->fd, 0); if (f->base == MAP_FAILED) die("mmap shard");
  madvise(f->base, f->size, MADV_WILLNEED); uint64_t n; memcpy(&n, f->base, 8); f->hdr = malloc(n + 1); memcpy(f->hdr, f->base + 8, n); f->hdr[n] = 0; f->base += 8 + n; }
static void st_close(stf *f){ uint64_t n = strlen(f->hdr); munmap(f->base - 8 - n, f->size); close(f->fd); free(f->hdr); if (CONSUME) unlink(f->path); }
static void *st_get(stf *f, const char *name, long expect){ char pat[256]; snprintf(pat, 256, "\"%s\"", name); char *p = strstr(f->hdr, pat); if (!p) { fprintf(stderr, "tensor %s missing\n", name); exit(2); }
  char *o = strstr(p, "data_offsets"); long a, b; if (!o || sscanf(strchr(o, '[') + 1, "%ld , %ld", &a, &b) != 2) die("bad header");
  if (expect && b - a != expect) { fprintf(stderr, "tensor %s: %ld bytes, expected %ld\n", name, b - a, expect); exit(2); } return f->base + a; }
static const char *shard_of(const char *tensor){ static char out[256]; char pat[256]; snprintf(pat, 256, "\"%s\"", tensor); char *p = strstr(IDX, pat); if (!p) die("tensor not in index");
  p = strchr(p + strlen(pat), '"'); char *q = strchr(p + 1, '"'); memcpy(out, p + 1, q - p - 1); out[q - p - 1] = 0; return out; }
static float *f32cp(stf *f, const char *name, long n){ float *d = malloc(n * 4); memcpy(d, st_get(f, name, n * 4), n * 4); return d; }

// ---------------- jobs run by all threads
static void (*JOBFN)(int); static long JGEN, JDONE; static pthread_mutex_t JM = PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t JC = PTHREAD_COND_INITIALIZER, JD = PTHREAD_COND_INITIALIZER;
static void *worker(void *p){ int t = (int)(long)p; TID = t; pin(t); long seen = 0;
  for (;;) { pthread_mutex_lock(&JM); while (JGEN == seen) pthread_cond_wait(&JC, &JM); seen = JGEN; void (*fn)(int) = JOBFN; pthread_mutex_unlock(&JM);
    fn(t); pthread_mutex_lock(&JM); if (++JDONE == NT) pthread_cond_signal(&JD); pthread_mutex_unlock(&JM); } return 0; }
static void run_all(void (*fn)(int)){ pthread_mutex_lock(&JM); JOBFN = fn; JDONE = 0; JGEN++; pthread_cond_broadcast(&JC); while (JDONE < NT) pthread_cond_wait(&JD, &JM); pthread_mutex_unlock(&JM); }

// ---------------- loading
static stf LF; static int LL;   // shard being loaded; its layer (-1: embeddings/head)
static void alloc_arena(int t){ long n = ARSZ[t] + (64L << 20); AR[t] = mmap(0, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (AR[t] == MAP_FAILED) die("arena mmap"); madvise(AR[t], n, MADV_HUGEPAGE); if (!getenv("ERGO_FAKENODES")) bind_node(AR[t], n, NODE[t]); }
static void job_arena(int t){ alloc_arena(t); }
static void rw_copy(int t, int l, const uint16_t *gk);
static void job_load(int t){ char nm[160];
  if (LL < 0) { rp_q8(&LM, t, st_get(&LF, "output.weight", (long)V * H * 2), 0);
    const float *e = st_get(&LF, "tok_embeddings.weight", (long)V * H * 4); long r0 = (long)V * t / NT, r1 = (long)V * (t + 1) / NT; memcpy(EMB + r0 * H, e + r0 * H, (r1 - r0) * H * 4); return; }
  layer *y = &LY[LL]; int l = LL;
#define TN(s) (snprintf(nm, 160, "layers.%d." s, l), nm)
  rp_q8(&y->qkv, t, st_get(&LF, TN("attention.wqkv.weight"), (long)QKVR * H * 2), 0);
  rp_q8(&y->o, t, st_get(&LF, TN("attention.wo.weight"), (long)H * NHQ * HD * 2), 0);
  if (y->dense) { rp_q8(&y->up, t, st_get(&LF, TN("feed_forward.up.weight"), (long)DI * H * 2), 0); rp_q8(&y->dn, t, st_get(&LF, TN("feed_forward.down.weight"), (long)H * DI * 2), 0); return; }
  rp_q8(&y->sup, t, st_get(&LF, TN("feed_forward.shared_up_proj"), (long)H * SI * 2), 1);    // stored (in, out)
  rp_q8(&y->sdn, t, st_get(&LF, TN("feed_forward.shared_down_proj"), (long)SI * H * 2), 1);
  const uint8_t *uq = st_get(&LF, TN("feed_forward.up_proj"), (long)NE * FI * H / 2), *us = st_get(&LF, TN("feed_forward.up_proj_scale"), (long)NE * FI * H / 32);
  const uint8_t *dq = st_get(&LF, TN("feed_forward.down_proj"), (long)NE * H * FI / 2), *ds = st_get(&LF, TN("feed_forward.down_proj_scale"), (long)NE * H * FI / 32);
  rw_copy(t, l, st_get(&LF, TN("feed_forward.gate_kernel"), (long)H * NE * 2));
  for (int e = 0; e < NE; e++) { rp_mx(&y->eup[e], t, uq + (long)e * FI * H / 2, us + (long)e * FI * H / 32); rp_mx(&y->edn[e], t, dq + (long)e * H * FI / 2, ds + (long)e * H * FI / 32); }
#undef TN
}
static void load_small(int l){ layer *y = &LY[l]; char nm[160];
#define TN(s) (snprintf(nm, 160, "layers.%d." s, l), nm)
  y->qn = f32cp(&LF, TN("attention.q_norm.weight"), HD); y->kn = f32cp(&LF, TN("attention.k_norm.weight"), HD);
  y->nin = f32cp(&LF, TN("attention_norm.weight"), H); y->npa = f32cp(&LF, TN("post_attention_norm.weight"), H);
  y->npf = f32cp(&LF, TN("ffn_norm.weight"), H); y->npff = f32cp(&LF, TN("post_ffn_norm.weight"), H);
  for (int k = 0; k < 2; k++) { const float *g = st_get(&LF, k ? TN("post_ffn_residual.scale") : TN("post_attention_residual.scale"), H * 4); y->ga[k] = malloc(H * 4); y->gr[k] = malloc(H * 4);
    for (int i = 0; i < H; i++) { double w = g[i], b = 1 / (1 + exp(-w)), sp = w > 30 ? w : log1p(exp(w)); y->ga[k][i] = b; y->gr[k][i] = sqrt(1 + b) * exp(-0.5 * sp); } }
  if (!y->dense) { y->rb = f32cp(&LF, TN("feed_forward.router_bias"), NE); y->en = f32cp(&LF, TN("feed_forward.expert_output_norm.scale"), (long)NE * H);
    y->sn = f32cp(&LF, TN("feed_forward.shared_expert_output_norm.scale"), H); }
#undef TN
}

// ---------------- forward (all threads)
static float *X, *XN, *QKV, *ATT, *TMP, *HS, *HE, *HDN, *SO, *EO, *LOGIT, *RL, *KC, *VC, *SCR; static qa QX[MAXB], QA[MAXB], QS[MAXB], QD[MAXB], QE[MAXB * 16];
static int FN, FPOS, FLOGALL, SEL[MAXB][16], ECNT[1024], EITEM[1024][MAXB * 16]; static float WGT[MAXB][16]; static int TOKS[MAXB];
static int AE[1024], NAE, OFFE[1024], OFFP[1024], GATH; static uint16_t *PKG, *PKE; static qa QG[MAXB * 16]; static long PSHE, PSEO;   // partial-buffer strides (KSPLIT)   // active experts of the batch
static void rms(const float *x, const float *w, float *y, long n){ double s = 0; for (long i = 0; i < n; i++) s += (double)x[i] * x[i]; float r = 1.0 / sqrt(s / n + EPS);
  for (long i = 0; i < n; i++) y[i] = x[i] * r * (w ? w[i] : 1.f); }
static long *KOFF;   // per layer: first slot (global layers MAXP slots, sliding layers a RING)
// [ATT-AMX-V1] bf16 copies of the KV cache in AMX tile order, per 16 positions and kv head (4 KB each): K as 4 B tiles (32 dims:
// 16 dim-pair rows x 16 keys), V as 8 B tiles (16 dims: 8 key-pair rows x 16 dims). Prompt passes run attention on tiles:
// S = Q.K^T (bf16 -> fp32), masked softmax in AVX-512 (two passes: max, then exp), O = P.V on tiles. Decode keeps the fp32 path.
static uint16_t *KT, *VT, *QB; static int FATT = 0, ATTAMX = 1;
static inline uint16_t f2bf(float x){ uint32_t u; memcpy(&u, &x, 4); u += 0x7FFF + ((u >> 16) & 1); return u >> 16; }
static inline __m512 exp512(__m512 x){ x = _mm512_max_ps(x, _mm512_set1_ps(-87.f)); __m512 t = _mm512_mul_ps(x, _mm512_set1_ps(1.4426950408889634f));
  __m512 fi = _mm512_roundscale_ps(t, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC), f = _mm512_sub_ps(t, fi);
  __m512 p = _mm512_fmadd_ps(f, _mm512_set1_ps(1.3333558e-3f), _mm512_set1_ps(9.6181291e-3f)); p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.5504109e-2f));
  p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.4022651e-1f)); p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.9314718e-1f)); p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.f));
  return _mm512_scalef_ps(p, fi); }
static float *kvk(int l, long pos){ return KC + (KOFF[l] + (LY[l].glob ? pos : pos % RING)) * NKV * HD; }
static float *kvv(int l, long pos){ return VC + (KOFF[l] + (LY[l].glob ? pos : pos % RING)) * NKV * HD; }
static double IFQ[256]; static void rope(float *v, long pos){ for (int i = 0; i < HD / 2; i++) { double f = pos * IFQ[i], c = cos(f), s = sin(f); float a = v[2 * i], b = v[2 * i + 1];
    v[2 * i] = a * c - b * s; v[2 * i + 1] = b * c + a * s; } }
// [PROF-V1] wall time per phase, measured by thread 0 right after each barrier (so each phase includes waiting for its slowest thread)
static double PROF[20], PT; static int PROFON; static const char *PNAME[20] = {"embed+rope", "norm+quant", "qkv", "qk-norm+rope", "attention", "quant-att", "o-proj",
  "o-proj+post-attn", "dense-up", "dense-act", "dense-down", "dense-out", "router", "topk", "experts-up+shared-up", "relu2+quant", "experts-down+shared-down", "moe-combine", "final-norm", "lm-head"};
#define PH(k) do { if (t == 0 && PROFON) { double x_ = now(); PROF[k] += x_ - PT; PT = x_; } } while (0)
// [PAR-V1] decode overheads spread over all threads: every per-token vector step (norms, residual gates, MoE combine, relu²+quant)
// works on each thread's own slice of the vector; RMS norms meet through per-thread partial sums of squares (PSUM) at the next
// barrier; matmul outputs give their partial sums for free from the rows each thread produced. Router weights are bf16 rows owned
// (first-touched, so node-local) by the thread that scores them. Attention splits each head's positions over spare threads and
// merges the parts (running max / sum) in the next phase. RoPE angles: one table per token.
#define NPS 24
static float PSUM[MAXB][MAXT][NPS]; static float RC[MAXB][128], RS[MAXB][128]; static float *ATTP; static int APS = 1;
static inline float sumsq(const float *x, long i0, long i1){ __m512 s = _mm512_setzero_ps(); for (long i = i0; i < i1; i += 16) { __m512 v = _mm512_loadu_ps(x + i); s = _mm512_fmadd_ps(v, v, s); } return _mm512_reduce_add_ps(s); }
// [RINV-V1] batched passes: each token's RMS factors are reduced once (tokens dealt over the threads) and shared, instead of every
// thread re-summing all NT partials of every token (cross-socket reads of lines other threads just wrote).
static float RINV[MAXB][NPS]; static int BIGN;
#define PREP(v0, v1) do { if (BIGN) { for (int k_ = t; k_ < n; k_ += NT) for (int v_ = (v0); v_ < (v1); v_++) RINV[k_][v_] = rinv(k_, v_, H); barrier(); } } while (0)
#define RV(k, v) (BIGN ? RINV[k][v] : rinv(k, v, H))
static inline float rinv(int k, int v, long n){ double s = 0; for (int t = 0; t < NT; t++) s += PSUM[k][t][v]; return 1.0 / sqrt(s / n + EPS); }
static inline void rows_sumsq(const mat *m, int t, int k, const float *y, int v){ long r0 = gof(m->G, t) * 16, r1 = gof(m->G, t + 1) * 16; PSUM[k][t][v] = r1 > r0 ? sumsq(y, r0, r1) : 0; }
static void attn_tile(int l, int hh, int j0, int n, int t){ tcfgid(3); const layer *y = &LY[l]; int kv = hh / (NHQ / NKV), nr = n - j0 < 16 ? n - j0 : 16; (void)t;
  static __thread float *S, *O; static __thread uint16_t *P; if (!S) { S = aligned_alloc(64, 16 * 16 * 4); O = aligned_alloc(64, 16 * HD * 4); P = aligned_alloc(64, (MAXP / 16 + 4) * 512); }
  long qp0 = FPOS + j0, qp1 = qp0 + nr - 1, kst = y->glob ? 0 : (qp0 - WIN + 1 > 0 ? qp0 - WIN + 1 : 0), kb0 = kst / 16, kb1 = qp1 / 16;
  const uint16_t *Q = QB + ((long)hh * (MAXB + 16) + j0) * HD; float m[16], ls[16]; for (int j = 0; j < 16; j++) { m[j] = -1e30f; ls[j] = 0; }
  const __m512i lane = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); const __m512 scv = _mm512_set1_ps(RSCALE);
  for (int pass = 0; pass < 2; pass++) for (long kb = kb0; kb <= kb1; kb++) { long sb = (KOFF[l] + (y->glob ? kb * 16 : (kb * 16) % RING)) / 16; const uint16_t *kt = KT + ((long)sb * NKV + kv) * 2048;
      _tile_zero(0); for (int ch = 0; ch < 4; ch++) { _tile_loadd(4, Q + ch * 32, HD * 2); _tile_loadd(5, kt + ch * 512, 64); _tile_dpbf16ps(0, 4, 5); } _tile_stored(0, S, 64);
      __m512i kp = _mm512_add_epi32(_mm512_set1_epi32((int)(kb * 16)), lane); uint16_t *pr = P + (kb - kb0) * 256;
      for (int j = 0; j < 16; j++) { if (j >= nr) { if (pass) _mm256_store_si256((__m256i *)(pr + j * 16), _mm256_setzero_si256()); continue; }
        long qp = qp0 + j, lo = y->glob ? 0 : qp - WIN + 1; __mmask16 ok = _mm512_cmple_epi32_mask(kp, _mm512_set1_epi32((int)qp)) & _mm512_cmpge_epi32_mask(kp, _mm512_set1_epi32((int)lo));
        __m512 v = _mm512_mul_ps(_mm512_load_ps(S + j * 16), scv);
        if (!pass) { if (ok) { float mx = _mm512_mask_reduce_max_ps(ok, v); if (mx > m[j]) m[j] = mx; } }
        else { __m512 p = _mm512_maskz_mov_ps(ok, exp512(_mm512_sub_ps(v, _mm512_set1_ps(m[j])))); ls[j] += _mm512_reduce_add_ps(p);
          _mm256_store_si256((__m256i *)(pr + j * 16), (__m256i)_mm512_cvtneps_pbh(p)); } } }
  for (int half = 0; half < 2; half++) { _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    for (long kb = kb0; kb <= kb1; kb++) { long sb = (KOFF[l] + (y->glob ? kb * 16 : (kb * 16) % RING)) / 16; const uint16_t *vt = VT + ((long)sb * NKV + kv) * 2048 + half * 1024;
      _tile_loadd(6, P + (kb - kb0) * 256, 32);
      _tile_loadd(7, vt, 64); _tile_dpbf16ps(0, 6, 7); _tile_loadd(7, vt + 256, 64); _tile_dpbf16ps(1, 6, 7);
      _tile_loadd(7, vt + 512, 64); _tile_dpbf16ps(2, 6, 7); _tile_loadd(7, vt + 768, 64); _tile_dpbf16ps(3, 6, 7); }
    _tile_stored(0, O + half * 64, HD * 4); _tile_stored(1, O + half * 64 + 16, HD * 4); _tile_stored(2, O + half * 64 + 32, HD * 4); _tile_stored(3, O + half * 64 + 48, HD * 4); }
  for (int j = 0; j < nr; j++) { float inv = 1.f / ls[j], *o = ATT + (long)(j0 + j) * NHQ * HD + hh * HD; for (int d = 0; d < HD; d += 16) _mm512_storeu_ps(o + d, _mm512_mul_ps(_mm512_load_ps(O + j * HD + d), _mm512_set1_ps(inv))); } }
static void job_fwd(int t){ int n = FN; if (t == 0) PT = now(); FA8 = A8P && n >= GMIN; FBF = BFP && AMX && n >= GMIN; BIGN = n >= GMIN; FATT = ATTAMX && AMX && n >= GMIN; qa *A[MAXB * 16]; float *Y[MAXB * 16];
  const long hb = H / 32, hb0 = gof(hb, t), hb1 = gof(hb, t + 1), i0 = hb0 * 32, i1 = hb1 * 32;
  for (int k = 0; k < n; k++) { memcpy(X + (long)k * H + i0, EMB + (long)TOKS[k] * H + i0, (i1 - i0) * 4); PSUM[k][t][0] = sumsq(X + (long)k * H, i0, i1); }
  for (int it = t; it < n * (HD / 2); it += NT) { int k = it / (HD / 2), i = it % (HD / 2); double f = (FPOS + k) * IFQ[i]; RC[k][i] = cos(f); RS[k][i] = sin(f); }
  barrier(); PH(0);
  for (int l = 0; l < NL; l++) { layer *y = &LY[l];
    PREP(0, 1); for (int k = 0; k < n; k++) { float r = RV(k, 0), *x = X + (long)k * H, *xn = XN + (long)k * H; for (long i = i0; i < i1; i++) xn[i] = x[i] * r * y->nin[i]; quantb(xn, hb0, hb1, &QX[k]); }
    barrier(); PH(1);
    for (int k = 0; k < n; k++) { A[k] = &QX[k]; Y[k] = QKV + (long)k * QKVR; } mm_q8(&y->qkv, t, A, n, Y);
    barrier(); PH(2);
    for (int it = t; it < n * (NHQ + NKV); it += NT) { int k = it / (NHQ + NKV), hh = it % (NHQ + NKV); long pos = FPOS + k; float *q = QKV + (long)k * QKVR + hh * HD;
      rms(q, hh < NHQ ? y->qn : y->kn, q, HD);
      if (!y->glob) for (int i = 0; i < HD / 2; i++) { float a = q[2 * i], b = q[2 * i + 1], c = RC[k][i], s = RS[k][i]; q[2 * i] = a * c - b * s; q[2 * i + 1] = b * c + a * s; }
      if (hh >= NHQ) { int kv = hh - NHQ; const float *vv = QKV + (long)k * QKVR + (NHQ + NKV + kv) * HD; memcpy(kvk(l, pos) + kv * HD, q, HD * 4); memcpy(kvv(l, pos) + kv * HD, vv, HD * 4);
        if (AMX) { long slot = KOFF[l] + (y->glob ? pos : pos % RING); int c = slot % 16; uint16_t *kt = KT + ((slot / 16) * NKV + kv) * 2048, *vt = VT + ((slot / 16) * NKV + kv) * 2048;
          for (int d = 0; d < HD; d++) { kt[(d / 32) * 512 + ((d % 32) / 2) * 32 + c * 2 + (d % 2)] = f2bf(q[d]); vt[(d / 16) * 256 + (c / 2) * 32 + (d % 16) * 2 + (c % 2)] = f2bf(vv[d]); } } }
      else if (FATT) { uint16_t *qb = QB + ((long)hh * (MAXB + 16) + k) * HD; for (int d = 0; d < HD; d++) qb[d] = f2bf(q[d]); } }
    barrier(); PH(3);
    if (FATT) { int nqb = (n + 15) / 16; for (int it = t; it < NHQ * nqb; it += NT) attn_tile(l, it % NHQ, (it / NHQ) * 16, n, t); }
    else for (int it = t; it < n * NHQ * APS; it += NT) { int k = it / (NHQ * APS), hh = (it / APS) % NHQ, ps = it % APS, kv = hh / (NHQ / NKV); long pos = FPOS + k, p0 = y->glob ? 0 : (pos - WIN + 1 > 0 ? pos - WIN + 1 : 0);
      long len = pos - p0 + 1, j0 = p0 + len * ps / APS, j1 = p0 + len * (ps + 1) / APS; float *pp = ATTP + ((long)(k * NHQ + hh) * APS + ps) * (HD + 2), *o = pp + 2;
      const float *q = QKV + (long)k * QKVR + hh * HD; float *sc = SCR + (long)t * MAXP, mx = -1e30f; for (int d = 0; d < HD; d++) o[d] = 0;
      if (j1 <= j0) { pp[0] = -1e30f; pp[1] = 0; continue; }
      for (long j = j0; j < j1; j++) { const float *kk = kvk(l, j) + kv * HD; __m512 s = _mm512_setzero_ps(); for (int d = 0; d < HD; d += 16) s = _mm512_fmadd_ps(_mm512_loadu_ps(q + d), _mm512_loadu_ps(kk + d), s);
        float v = _mm512_reduce_add_ps(s) * RSCALE; sc[j - j0] = v; if (v > mx) mx = v; }
      double sum = 0; for (long j = j0; j < j1; j++) { float e = expf(sc[j - j0] - mx); sc[j - j0] = e; sum += e; }
      for (long j = j0; j < j1; j++) { const float *vv = kvv(l, j) + kv * HD; __m512 w = _mm512_set1_ps(sc[j - j0]);
        for (int d = 0; d < HD; d += 16) _mm512_storeu_ps(o + d, _mm512_fmadd_ps(w, _mm512_loadu_ps(vv + d), _mm512_loadu_ps(o + d))); }
      pp[0] = mx; pp[1] = sum; }
    barrier(); PH(4);
    { const long ab = (long)NHQ * HD / 32, a0 = gof(ab, t), a1 = gof(ab, t + 1);
      for (int k = 0; k < n; k++) { float *att = ATT + (long)k * NHQ * HD;
        if (!FATT) for (long b = a0; b < a1; b++) { int hh = b * 32 / HD, d0 = b * 32 % HD; const float *pp = ATTP + (long)(k * NHQ + hh) * APS * (HD + 2); float M = -1e30f; double L = 0;
          for (int ps = 0; ps < APS; ps++) if (pp[ps * (HD + 2)] > M) M = pp[ps * (HD + 2)];
          float o[32] = {0}; for (int ps = 0; ps < APS; ps++) { const float *q = pp + ps * (HD + 2); if (q[1] == 0) continue; float w = expf(q[0] - M); L += w * q[1]; for (int d = 0; d < 32; d++) o[d] += w * q[2 + d0 + d]; }
          float inv = 1.0 / L; for (int d = 0; d < 32; d++) att[b * 32 + d] = o[d] * inv; }
        quantb(att, a0, a1, &QA[k]); } }
    barrier(); PH(5);
    for (int k = 0; k < n; k++) { A[k] = &QA[k]; Y[k] = TMP + (long)k * H; } mm_q8(&y->o, t, A, n, Y); for (int k = 0; k < n; k++) rows_sumsq(&y->o, t, k, TMP + (long)k * H, 1);
    barrier();
    PREP(1, 2); for (int k = 0; k < n; k++) { float r = RV(k, 1), *x = X + (long)k * H, *a = TMP + (long)k * H; for (long i = i0; i < i1; i++) x[i] = y->ga[0][i] * (a[i] * r * y->npa[i]) + y->gr[0][i] * x[i]; PSUM[k][t][2] = sumsq(x, i0, i1); }
    barrier();
    PREP(2, 3); for (int k = 0; k < n; k++) { float r = RV(k, 2), *x = X + (long)k * H, *xn = XN + (long)k * H, *xb = TMP + (long)k * H;
      for (long i = i0; i < i1; i++) { xn[i] = x[i] * r * y->npf[i]; xb[i] = rbf(xn[i]); } quantb(xn, hb0, hb1, &QX[k]); }
    barrier(); PH(7);
    if (y->dense) { const long db = DI / 32, d0 = gof(db, t), d1 = gof(db, t + 1);
      for (int k = 0; k < n; k++) { A[k] = &QX[k]; Y[k] = HDN + (long)k * DI; } mm_q8(&y->up, t, A, n, Y);
      barrier(); PH(8);
      for (int k = 0; k < n; k++) { float *h = HDN + (long)k * DI; for (long i = d0 * 32; i < d1 * 32; i++) { float r = h[i] > 0 ? h[i] : 0; h[i] = r * r; } quantb(h, d0, d1, &QD[k]); }
      barrier(); PH(9);
      for (int k = 0; k < n; k++) { A[k] = &QD[k]; Y[k] = SO + (long)k * H; } mm_q8(&y->dn, t, A, n, Y); for (int k = 0; k < n; k++) rows_sumsq(&y->dn, t, k, SO + (long)k * H, 1);
      barrier(); PH(10);
      PREP(1, 2); for (int k = 0; k < n; k++) { float r = RV(k, 1), *x = X + (long)k * H, *m = SO + (long)k * H; for (long i = i0; i < i1; i++) x[i] = y->ga[1][i] * (m[i] * r * y->npff[i]) + y->gr[1][i] * x[i]; PSUM[k][t][0] = sumsq(x, i0, i1); }
      barrier(); PH(11); continue; }
    if (FBF && y->rwt) { int nsc = (n + 31) / 32; qa *Ar[MAXB]; float *Yr[MAXB]; for (int k = 0; k < n; k++) { Ar[k] = &QX[k]; Yr[k] = RL + (long)k * NE; }
      for (int it = t; it < (NE / 16) * nsc; it += NT) { int eg = it % (NE / 16), a0 = (it / (NE / 16)) * 32, na = n - a0 < 32 ? n - a0 : 32;
        bf_run2(y->rwt + (long)eg * (H / 32) * 512, 0, 0, H / 32, 0, Ar + a0, na, H, Yr + a0, eg * 16, 0); } }
    else { const int e0 = gof(NE, t), e1 = gof(NE, t + 1);
      for (int e = e0; e < e1; e++) { const uint16_t *w = y->rwb + (long)e * H;
        for (int k = 0; k < n; k++) { const float *xb = TMP + (long)k * H; __m512 s = _mm512_setzero_ps();
          for (int i = 0; i < H; i += 16) s = _mm512_fmadd_ps(_mm512_loadu_ps(xb + i), _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(w + i))), 16)), s);
          RL[(long)k * NE + e] = _mm512_reduce_add_ps(s); } } }
    barrier(); PH(12);
    for (int k = t; k < n; k += NT) { float sc[1024], b[1024]; for (int e = 0; e < NE; e++) { sc[e] = 1 / (1 + expf(-RL[(long)k * NE + e])); b[e] = sc[e] + y->rb[e]; }
      double sum = 0; for (int s = 0; s < TOPK; s++) { int be = -1; for (int e = 0; e < NE; e++) if (b[e] > -1e29f && (be < 0 || b[e] > b[be])) be = e; b[be] = -1e30f; SEL[k][s] = be; sum += sc[be]; }
      for (int s = 0; s < TOPK; s++) WGT[k][s] = sc[SEL[k][s]] / (sum + 1e-20) * RSF; }
    barrier();
    if (t == 0) { for (int a = 0; a < NAE; a++) ECNT[AE[a]] = 0; NAE = 0;
      for (int k = 0; k < n; k++) for (int s = 0; s < TOPK; s++) { int e = SEL[k][s]; if (!ECNT[e]) AE[NAE++] = e; EITEM[e][ECNT[e]++] = k * TOPK + s; }
      int r = 0, rp = 0; for (int a = 0; a < NAE; a++) { int e = AE[a]; OFFE[e] = r; OFFP[e] = rp; for (int j = 0; j < ECNT[e]; j++) { QG[r + j].prow = QE[r + j].prow = rp + j; } r += ECNT[e]; rp += (ECNT[e] + 15) & ~15; }
      GATH = AMX && n >= GMIN; }
    barrier(); PH(13);
    if (GATH) { int r = 0; for (int a = 0; a < NAE; a++) { int e = AE[a]; for (int j = 0; j < ECNT[e]; j++, r++) if (r % NT == t) { const qa *src = &QX[EITEM[e][j] / TOPK]; qa *d = &QG[r];
          if (FBF) { const uint16_t *sp = src->pk + (src->prow / 16) * (H / 32) * 512 + (src->prow % 16) * 32; uint16_t *dp = d->pk + (d->prow / 16) * (H / 32) * 512 + (d->prow % 16) * 32;
            for (long b = 0; b < H / 32; b++) _mm512_store_si512(dp + b * 512, _mm512_load_si512(sp + b * 512)); }
          else { memcpy(d->h, src->h, H); memcpy(d->l, src->l, H); memcpy(d->d, src->d, H / 32 * 4); memcpy(d->s, src->s, H / 32 * 4); } } }
      barrier(); }
    for (int k = 0; k < n; k++) { A[k] = &QX[k]; Y[k] = HS + (long)k * SI; } mm_q8(&y->sup, t, A, n, Y);
    for (int a = 0; a < NAE; a++) { int e = AE[a], c = ECNT[e]; for (int j = 0; j < c; j++) { A[j] = GATH && (!FBF || c >= BFMIN) ? &QG[OFFE[e] + j] : &QX[EITEM[e][j] / TOPK]; Y[j] = HE + (long)(OFFE[e] + j) * FI; } mm_mx(&y->eup[e], t, A, c, Y, PSHE); }
    barrier(); PH(14);
    { const long fb = FI / 32, f0 = gof(fb, t), f1 = gof(fb, t + 1), sb = SI / 32, s0 = gof(sb, t), s1 = gof(sb, t + 1);
      for (int k = 0; k < n; k++) { float *h = HS + (long)k * SI; for (long i = s0 * 32; i < s1 * 32; i++) { float r = h[i] > 0 ? h[i] : 0; h[i] = r * r; } quantb(h, s0, s1, &QS[k]);
      }
      for (int r = 0; r < n * TOPK; r++) { float *g = HE + (long)r * FI; for (long i = f0 * 32; i < f1 * 32; i++) { float v = g[i]; for (int p = 1; p < KS; p++) v += g[p * PSHE + i]; float q = v > 0 ? v : 0; g[i] = q * q; }
        quantb(g, f0, f1, &QE[r]); } }
    barrier(); PH(15);
    for (int k = 0; k < n; k++) { A[k] = &QS[k]; Y[k] = SO + (long)k * H; } mm_q8(&y->sdn, t, A, n, Y); for (int k = 0; k < n; k++) rows_sumsq(&y->sdn, t, k, SO + (long)k * H, 1);
    for (int a = 0; a < NAE; a++) { int e = AE[a], c = ECNT[e]; for (int j = 0; j < c; j++) { A[j] = &QE[OFFE[e] + j]; Y[j] = EO + (long)EITEM[e][j] * H; } mm_mx(&y->edn[e], t, A, c, Y, PSEO); }
    barrier(); PH(16);
    for (int k = 0; k < n; k++) for (int s = 0; s < TOPK; s++) { float *eo = EO + (long)(k * TOPK + s) * H; for (int p = 1; p < KS; p++) { const float *ep = eo + p * PSEO; for (long i = i0; i < i1; i++) eo[i] += ep[i]; }
      PSUM[k][t][3 + s] = sumsq(eo, i0, i1); }
    barrier();
    PREP(1, 3 + TOPK); for (int k = 0; k < n; k++) { float *m = SO + (long)k * H, rs = RV(k, 1); for (long i = i0; i < i1; i++) m[i] *= rs * y->sn[i];
      for (int s = 0; s < TOPK; s++) { const float *eo = EO + (long)(k * TOPK + s) * H, *en = y->en + (long)SEL[k][s] * H; float w = WGT[k][s] * RV(k, 3 + s); for (long i = i0; i < i1; i++) m[i] += w * eo[i] * en[i]; }
      PSUM[k][t][2] = sumsq(m, i0, i1); }
    barrier();
    PREP(2, 3); for (int k = 0; k < n; k++) { float r = RV(k, 2), *x = X + (long)k * H, *m = SO + (long)k * H; for (long i = i0; i < i1; i++) x[i] = y->ga[1][i] * (m[i] * r * y->npff[i]) + y->gr[1][i] * x[i]; PSUM[k][t][0] = sumsq(x, i0, i1); }
    barrier(); PH(17); }
  int k0 = FLOGALL ? 0 : n - 1;
  PREP(0, 1); for (int k = k0; k < n; k++) { float r = RV(k, 0), *x = X + (long)k * H, *xn = XN + (long)k * H; for (long i = i0; i < i1; i++) xn[i] = rbf(x[i] * r * NORMW[i]); quantb(xn, hb0, hb1, &QX[k]); }
  barrier(); PH(18);
  for (int k = k0; k < n; k++) { A[k - k0] = &QX[k]; Y[k - k0] = LOGIT + (long)(k - k0) * V; } mm_q8(&LM, t, A, n - k0, Y);
  barrier(); PH(19); }


// [BW-V1] memory probe: every thread streams its own (node-local) arena once; reports the aggregate read rate.
static double BWT; static void job_bw(int t){ const char *p = AR[t]; long n = ARUSE[t] & ~255L; __m512i acc = _mm512_setzero_si512(); barrier(); double t0 = now();
  for (long i = 0; i < n; i += 256) { acc = _mm512_xor_si512(acc, _mm512_load_si512(p + i)); acc = _mm512_xor_si512(acc, _mm512_load_si512(p + i + 64)); acc = _mm512_xor_si512(acc, _mm512_load_si512(p + i + 128)); acc = _mm512_xor_si512(acc, _mm512_load_si512(p + i + 192)); }
  volatile int sink = _mm512_reduce_add_epi32(acc); (void)sink; barrier(); if (t == 0) BWT = now() - t0; }
// ---------------- sampling and the job loop
static uint64_t RNG = 88172645463325252ULL; static long NPOS;
static double rnd(void){ RNG ^= RNG << 13; RNG ^= RNG >> 7; RNG ^= RNG << 17; return (RNG >> 11) * (1.0 / 9007199254740992.0); }
typedef struct { float p; int id; } cand; static cand *CB;
static int cmpc(const void *a, const void *b){ float x = ((const cand *)a)->p, y = ((const cand *)b)->p; return x < y ? 1 : x > y ? -1 : 0; }
static int sample(const float *lg, float temp, float topp){ int best = 0; for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i; if (temp <= 0) return best;
  float mx = lg[best]; int nc = 0; double sum = 0; for (int i = 0; i < V; i++) if (lg[i] >= mx - 30 * temp) { CB[nc].id = i; CB[nc].p = expf((lg[i] - mx) / temp); sum += CB[nc].p; nc++; }
  qsort(CB, nc, sizeof(cand), cmpc); double cut = topp * sum, acc = 0; int m = 0; while (m < nc) { acc += CB[m].p; m++; if (acc >= cut) break; }
  double r = rnd() * acc, a = 0; for (int i = 0; i < m; i++) { a += CB[i].p; if (r < a) return CB[i].id; } return CB[m - 1].id; }
static int EOS1 = 1, EOS2 = 248;
static double feed(const int *tok, int n, int logall){ double t0 = now();
  for (int i = 0; i < n; i += PB) { int c = n - i < PB ? n - i : PB; memcpy(TOKS, tok + i, c * 4); FN = c; FPOS = NPOS; FLOGALL = logall; run_all(job_fwd);
    if (logall) for (int k = 0; k < c; k++) { const float *lg = LOGIT + (long)k * V; int top[5]; for (int j = 0; j < 5; j++) top[j] = -1;
        for (int v = 0; v < V; v++) { int j = 5; while (j > 0 && (top[j - 1] < 0 || lg[v] > lg[top[j - 1]])) j--; if (j < 5) { for (int z = 4; z > j; z--) top[z] = top[z - 1]; top[j] = v; } }
        printf("P %ld", NPOS + k); for (int j = 0; j < 5; j++) printf(" %d %.5f", top[j], lg[top[j]]); printf("\n"); }
    NPOS += c; }
  return now() - t0; }

static void rw_copy(int t, int l, const uint16_t *gk){ layer *y = &LY[l];
  if (y->rwt) for (long u = t; u < (long)(NE / 16) * (H / 32); u += NT) { long eg = u / (H / 32), b = u % (H / 32); uint16_t *bt = y->rwt + u * 512;   // [ROUTER-AMX-V1]
    for (int kk = 0; kk < 16; kk++) for (int c = 0; c < 16; c++) for (int q = 0; q < 2; q++) bt[kk * 32 + c * 2 + q] = gk[(long)(b * 32 + 2 * kk + q) * NE + eg * 16 + c]; } for (int e = gof(NE, t); e < gof(NE, t + 1); e++) for (int i = 0; i < H; i++) y->rwb[(long)e * H + i] = gk[(long)i * NE + e]; }
int main(int argc, char **argv){
  if (argc < 3) { fprintf(stderr, "usage: engine_ergo MODEL_DIR THREADS\n"); return 1; }
  signal(SIGUSR1, on_usr1); amx_init(); if (getenv("ERGO_AMXMIN")) AMXMIN = atoi(getenv("ERGO_AMXMIN")); DIR = argv[1]; NT = atoi(argv[2]); if (NT < 1 || NT > MAXT) die("threads");
  CONSUME = getenv("ERGO_CONSUME") && atoi(getenv("ERGO_CONSUME")); if (getenv("ERGO_MAXP")) MAXP = atol(getenv("ERGO_MAXP")); if (getenv("ERGO_PF")) PF = atoi(getenv("ERGO_PF")); if (getenv("ERGO_PB")) PB = atoi(getenv("ERGO_PB")); if (PB < 1 || PB > MAXB) PB = MAXB; if (getenv("ERGO_GMIN")) GMIN = atoi(getenv("ERGO_GMIN")); if (getenv("ERGO_A8")) A8P = atoi(getenv("ERGO_A8")); if (getenv("ERGO_BF")) BFP = atoi(getenv("ERGO_BF")); if (getenv("ERGO_BFMIN")) BFMIN = atoi(getenv("ERGO_BFMIN")); if (getenv("ERGO_R2")) R2 = atoi(getenv("ERGO_R2")); if (getenv("ERGO_ATT")) ATTAMX = atoi(getenv("ERGO_ATT")); if (getenv("ERGO_KS")) KS = atoi(getenv("ERGO_KS")); if (getenv("ERGO_RBF")) RBF = atoi(getenv("ERGO_RBF"));
  char p[600]; snprintf(p, 600, "%s/config.json", DIR); char *js = slurp(p); snprintf(p, 600, "%s/model.safetensors.index.json", DIR); IDX = slurp(p);
  H = cfg(js, "hidden_size", 0); NHQ = cfg(js, "num_attention_heads", 0); NKV = cfg(js, "num_key_value_heads", 0); HD = H / NHQ; NL = cfg(js, "num_hidden_layers", 0);
  NE = cfg(js, "num_experts", 0); TOPK = cfg(js, "num_experts_per_tok", 0); FI = cfg(js, "moe_intermediate_size", 0); SI = cfg(js, "shared_intermediate_size", 0);
  DI = cfg(js, "first_dense_intermediate_size", 0); V = cfg(js, "vocab_size", 0); WIN = cfg(js, "local_attention_window", 512); NDENSE = cfg(js, "num_dense_blocks", 1);
  GEVERY = cfg(js, "global_attention_every_n_layers", 4); EPS = cfg(js, "rms_norm_eps", 1e-12); THETA = cfg(js, "rope_theta", 1e6); RSF = cfg(js, "moe_routed_scaling_factor", sqrt(8.0));
  if (cfg(js, "global_attention_scale", 0) != 0) die("global_attention_scale is not supported yet");
  for (int i = 0; i < HD / 2 && i < 256; i++) IFQ[i] = pow(THETA, -2.0 * i / HD);
  QKVR = (NHQ + 2 * NKV) * HD; RSCALE = 1.0 / sqrt((double)HD);
  if (TOPK > 16 || NE > 1024 || WIN + PB > RING || HD % 16 || H % 32) die("unsupported shape");
  if (getenv("ERGO_EOS")) sscanf(getenv("ERGO_EOS"), "%d,%d", &EOS1, &EOS2);
  fprintf(stderr, "ksplit=%d prefetch=%d\n", KS, PF); fprintf(stderr, "ergo: H=%d heads=%d/%d hd=%d layers=%d experts=%d top%d moe=%d shared=%d dense=%d vocab=%d window=%d threads=%d\n", H, NHQ, NKV, HD, NL, NE, TOPK, FI, SI, DI, V, WIN, NT);
  LY = calloc(NL, sizeof(layer)); for (int l = 0; l < NL; l++) { LY[l].dense = l < NDENSE; LY[l].glob = (l + 1) % GEVERY == 0; }
  pick_cpus(); { int nodes[64] = {0}; for (int t = 0; t < NT; t++) nodes[NODE[t]]++; fprintf(stderr, "threads per node:"); for (int n = 0; n < 64; n++) if (nodes[n]) fprintf(stderr, " n%d=%d", n, nodes[n]); fprintf(stderr, "\n"); }
  PASS = 0; plan(); long tot = 0; for (int t = 0; t < NT; t++) tot += ARSZ[t]; fprintf(stderr, "weights in arenas: %.1f GB (%.2f GB per thread)\n", tot / 1e9, tot / 1e9 / NT);
  pthread_t th; for (int t = 0; t < NT; t++) pthread_create(&th, 0, worker, (void *)(long)t);
  run_all(job_arena); PASS = 1; plan();
  long BH = (long)MAXB * H; X = malloc(BH * 4); XN = malloc(BH * 4); TMP = malloc(BH * 4); SO = malloc(BH * 4); QKV = malloc((long)MAXB * QKVR * 4); ATT = malloc((long)MAXB * NHQ * HD * 4);
  HS = malloc((long)MAXB * SI * 4); PSHE = (long)MAXB * TOPK * FI; PSEO = (long)MAXB * TOPK * H; HE = malloc(KS * PSHE * 4); HDN = malloc((long)MAXB * DI * 4); EO = malloc(KS * PSEO * 4);
  LOGIT = malloc((long)MAXB * V * 4); RL = malloc((long)MAXB * NE * 4); SCR = malloc((long)NT * MAXP * 4); CB = malloc((long)V * sizeof(cand));
  qa_pool(QX, MAXB, H); qa_pool(QA, MAXB, NHQ * HD); qa_pool(QS, MAXB, SI); qa_pool(QD, MAXB, DI);
  qa_pool(QE, MAXB * TOPK, FI); qa_pool(QG, MAXB * TOPK, H);
  pk_pool(QX, MAXB, MAXB, H); pk_pool(QA, MAXB, MAXB, NHQ * HD); pk_pool(QS, MAXB, MAXB, SI); pk_pool(QD, MAXB, MAXB, DI);
  PKE = pk_pool(QE, MAXB * TOPK, MAXB * TOPK + 16 * NE, FI); PKG = pk_pool(QG, MAXB * TOPK, MAXB * TOPK + 16 * NE, H);
  KOFF = malloc(NL * sizeof(long)); long slots = 0; for (int l = 0; l < NL; l++) { KOFF[l] = slots; slots += LY[l].glob ? MAXP : RING; }
  KC = mmap(0, slots * NKV * HD * 4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); VC = mmap(0, slots * NKV * HD * 4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  KT = mmap(0, slots * NKV * HD * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); VT = mmap(0, slots * NKV * HD * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  QB = aligned_alloc(64, (long)NHQ * (MAXB + 16) * HD * 2); memset(QB, 0, (long)NHQ * (MAXB + 16) * HD * 2);
  EMB = mmap(0, (long)V * H * 4, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (KC == MAP_FAILED || VC == MAP_FAILED || EMB == MAP_FAILED) die("buffers");
  for (int l = 0; l < NL; l++) if (!LY[l].dense) { LY[l].rwb = mmap(0, (long)NE * H * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); if (LY[l].rwb == MAP_FAILED) die("router"); if (AMX && NE % 16 == 0) LY[l].rwt = aligned_alloc(64, (long)NE * H * 2); }
  APS = NT / NHQ; if (APS < 1) APS = 1; if (APS > 8) APS = 8; ATTP = malloc((long)MAXB * NHQ * APS * (HD + 2) * 4);
  double t0 = now(); char cur[256] = "";
#define NEED(nm) do { const char *s_ = shard_of(nm); if (strcmp(cur, s_)) { if (cur[0]) st_close(&LF); st_open(&LF, s_); strcpy(cur, s_); } } while (0)
  NEED("output.weight"); LL = -1; run_all(job_load); NORMW = f32cp(&LF, "norm.weight", H);
  fprintf(stderr, "head + embeddings loaded, %.1f s\n", now() - t0);
  for (int l = 0; l < NL; l++) { char nm[96]; snprintf(nm, 96, "layers.%d.attention.wqkv.weight", l); NEED(nm); LL = l; run_all(job_load); load_small(l);
    if (l % 8 == 7 || l == NL - 1) fprintf(stderr, "layer %d loaded, %.1f s\n", l, now() - t0); }
  if (cur[0]) st_close(&LF);
  fprintf(stderr, "loaded in %.1f s\n", now() - t0); printf("READY\n"); fflush(stdout);
  char *line = 0; size_t cap = 0; int *tok = malloc(sizeof(int) * (MAXP + 16));
  while (getline(&line, &cap, stdin) > 0) { char *q = line;
    if (*q == 'Q') break;
    if (*q == 'Z') { for (int r = 0; r < 3; r++) { run_all(job_barbench); printf("Z barrier %.2f us\n", BART * 1e6); } printf("D 0 0 0 0 0\n"); fflush(stdout); continue; }
    if (*q == 'B') { long tot = 0; for (int t = 0; t < NT; t++) tot += ARUSE[t] & ~255L; for (int r = 0; r < 3; r++) { run_all(job_bw); printf("B %.1f GB in %.3f s = %.1f GB/s\n", tot / 1e9, BWT, tot / 1e9 / BWT); } fflush(stdout); printf("D 0 0 0 0 0\n"); fflush(stdout); continue; }
    if (*q == 'G' || *q == 'L') { int isG = *q == 'G'; q++; long keep = strtol(q, &q, 10); int maxgen = 0, n; double temp = 0, topp = 1; long seed = 0;
      if (isG) { maxgen = strtol(q, &q, 10); temp = strtod(q, &q); topp = strtod(q, &q); seed = strtol(q, &q, 10); }
      n = strtol(q, &q, 10); if (n < 0 || keep + n + maxgen > MAXP) { printf("E context full\n"); fflush(stdout); continue; }
      for (int i = 0; i < n; i++) tok[i] = strtol(q, &q, 10);
      if (keep < NPOS) NPOS = keep < 0 ? 0 : keep; long np0 = NPOS; if (seed) RNG = 88172645463325252ULL ^ (uint64_t)seed * 0x9E3779B97F4A7C15ULL;
      STOPGEN = 0; int pp_ = getenv("ERGO_PROFP") != 0; if (pp_) { memset(PROF, 0, sizeof PROF); PROFON = 1; }
      double tp = feed(tok, n, !isG), tg = 0; int ng = 0;
      if (pp_) { fprintf(stderr, "thread0 mx-bf16: decode %.1f Mcycles, tile runs %.1f Mcycles\n", CYDT / 1e6, CYRT / 1e6); PROFON = 0; fprintf(stderr, "prefill profile, ms per token (%d tokens):", n); for (int k = 0; k < 20; k++) if (PROF[k] > 0) fprintf(stderr, " %s %.3f", PNAME[k], PROF[k] * 1e3 / n); fprintf(stderr, "\n"); }
      if (isG && n > 0) { double t1 = now(); memset(PROF, 0, sizeof PROF); PROFON = 1;
        for (;;) { int nt = sample(LOGIT, temp, topp); printf("T %d\n", nt); fflush(stdout); ng++; if (nt == EOS1 || nt == EOS2 || ng >= maxgen || NPOS >= MAXP - 1 || STOPGEN) break; feed(&nt, 1, 0); }
        tg = now() - t1; PROFON = 0;
        if (ng > 1) { double sum = 0; for (int k = 0; k < 20; k++) sum += PROF[k]; fprintf(stderr, "decode profile, ms per token (%d tokens):", ng - 1);
          for (int k = 0; k < 20; k++) if (PROF[k] > 0) fprintf(stderr, " %s %.2f", PNAME[k], PROF[k] * 1e3 / (ng - 1)); fprintf(stderr, " | sum %.2f\n", sum * 1e3 / (ng - 1)); } }
      fprintf(stderr, "job: %ld prompt tokens in %.2f s (%.1f t/s), %d generated in %.2f s (%.2f t/s)\n", NPOS - np0 - (ng ? ng - 1 : 0), tp, (NPOS - np0 - (ng ? ng - 1 : 0)) / (tp > 0 ? tp : 1), ng, tg, ng / (tg > 0 ? tg : 1));
      printf("D %ld %d %d %.3f %.3f\n", NPOS, (int)(NPOS - np0 - (ng ? ng - 1 : 0)), ng, tp, tg); fflush(stdout); } }
  return 0; }
