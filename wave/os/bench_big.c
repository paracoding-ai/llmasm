/* What would this engine do on the big Gemma (27B)? A speed test on the 27B's exact matrix shapes, with made-up weights.

   No real weights are loaded and nothing is said about quality: this measures only how long one token's matrix work takes
   when 25.6 GB of byte weights (62 layers) and a 1.41 GB word table have to be pulled through the processor, with the
   same kernels gemmafast uses (64 byte pairs per instruction for one stream, the matrix unit for 16 and 64 streams).
   Per layer: 4096x5376, 2048x5376, 2048x5376, 5376x4096, 21504x5376, 21504x5376, 5376x21504. Attention itself is left out.

   Build: gcc -O3 -march=native -mamx-tile -mamx-int8 -fopenmp -static -w -o bench_big bench_big.c       Run: THREADS=2 ./bench_big
*/
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include <immintrin.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#define D 5376
#define FF 21504
#define NL 62
#define V 262144
static const int SH[7][2] = { {4096, D}, {2048, D}, {2048, D}, {D, 4096}, {FF, D}, {FF, D}, {D, FF} };
static uint8_t x[FF] __attribute__((aligned(64))); static uint8_t* xt; static volatile long used;
typedef struct { uint8_t palette, start, rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((aligned(64))) TileCfg; static TileCfg tcfg;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static int8_t* big(size_t n) { n = (n + (2u << 20) - 1) & ~((size_t)(2u << 20) - 1); int8_t* p = aligned_alloc(2u << 20, n); if (!p) { printf("out of memory\n"); exit(1); } madvise(p, n, MADV_HUGEPAGE);
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < n; i += 4096) memset(p + i, (int)((i >> 12) * 37 + 11), 4096);
    return p; }
static void one(const int8_t* q, int nout, int n) {            /* one stream: 64 byte pairs per instruction */
    long s = 0;
    #pragma omp parallel for schedule(static) reduction(+:s)
    for (int o = 0; o < nout; o++) { const int8_t* w = q + (size_t)o * n; __m512i a0 = _mm512_setzero_si512(), a1 = a0;
        for (int i = 0; i < n; i += 128) { a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512((const void*)(x + i)), _mm512_load_si512((const void*)(w + i))); a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512((const void*)(x + i + 64)), _mm512_load_si512((const void*)(w + i + 64))); }
        s += _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1)); }
    used += s; }
static void many(const int8_t* q, int nout, int n, int G) {     /* 16 x G streams: 16 rows x 16 streams x 64 bytes per instruction */
    #pragma omp parallel
    { _tile_loadconfig(&tcfg); int32_t ch[512] __attribute__((aligned(64))); long s = 0;
      #pragma omp for schedule(static)
      for (int o = 0; o < nout; o += 32) { const int8_t* w = q + (size_t)o * n;
          for (int g = 0; g < G; g++) { _tile_zero(2); _tile_zero(5);
              for (int c = 0; c < n / 64; c++) { _tile_loadd(0, w + 64 * c, n); _tile_loadd(3, w + (size_t)16 * n + 64 * c, n); _tile_loadd(1, xt + ((size_t)g * 7 + c) % 336 * 1024, 64); _tile_dpbsud(2, 0, 1); _tile_dpbsud(5, 3, 1); }
              _tile_stored(2, ch, 64); _tile_stored(5, ch + 256, 64); s += ch[5] + ch[300]; } }
      #pragma omp atomic
      used += s;
      _tile_release(); } }
int main(void) {
    int T = getenv("THREADS") ? atoi(getenv("THREADS")) : 2; omp_set_num_threads(T); size_t per = 0; for (int k = 0; k < 7; k++) per += (size_t)SH[k][0] * SH[k][1];
    double t0 = now(); int8_t* W = big(per * NL); int8_t* E = big((size_t)V * D); xt = (uint8_t*)big(336 * 1024); for (int i = 0; i < FF; i++) x[i] = (uint8_t)(i * 7 + 3);
    printf("%d threads; 27B shapes: %.1f GB of layer weights as bytes, %.2f GB word table (set up in %.0f s)\n", T, per * NL / 1e9, (double)V * D / 1e9, now() - t0); fflush(stdout);
    int amx = syscall(SYS_arch_prctl, 0x1023, 18) == 0; tcfg.palette = 1; for (int t = 0; t < 8; t++) { tcfg.colsb[t] = 64; tcfg.rows[t] = 16; }
    double tl = 1e9, tv = 1e9, th = 1e9;
    for (int it = 0; it < 3; it++) { double a = now(); const int8_t* p = W; for (int l = 0; l < NL; l++) for (int k = 0; k < 7; k++) { one(p, SH[k][0], SH[k][1]); p += (size_t)SH[k][0] * SH[k][1]; }
        double b = now(); one(E, V, D); double c = now(); one(E, 65536, D); double d = now(); if (b - a < tl) tl = b - a; if (c - b < tv) tv = c - b; if (d - c < th) th = d - c; }
    printf("1 stream: layers %.0f ms per token; word table: all words %.1f ms, hot set of 65,536 %.1f ms, roots about 1 ms\n", 1000 * tl, 1000 * tv, 1000 * th);
    printf("1 stream: %.2f tokens per second scoring all words, %.2f with the hot set, %.2f with roots\n", 1 / (tl + tv), 1 / (tl + th), 1 / (tl + 0.001)); fflush(stdout);
    if (amx) for (int G = 1; G <= 4; G *= 4) { double a = now(); const int8_t* p = W; for (int l = 0; l < NL; l++) for (int k = 0; k < 7; k++) { many(p, SH[k][0], SH[k][1], G); p += (size_t)SH[k][0] * SH[k][1]; }
        double b = now(); many(E, V, D, G); double c = now(); many(E, 65536, D, G); double d = now();
        printf("%d streams: layers %.2f s per pass, word table %.2f s (hot set %.2f s): %.1f tokens per second in total scoring all words, %.1f with the hot set\n", 16 * G, b - a, c - b, d - c, 16 * G / (c - a), 16 * G / (b - a + d - c)); fflush(stdout); }
    return 0; }
