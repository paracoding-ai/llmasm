/* What would the hybrid wave student buy in speed? A kernel benchmark, not the full engine.

   Both sides do the matrix work of one token with the same byte kernel gemmafast uses (64 byte pairs per instruction),
   on random weights of exactly the right shapes:
     Gemma layers 6-9:  per layer 1536x640, 640x1024, 4096x640, 640x2048, and a phase match of 4 heads against 512 stored keys
     hybrid student:    in 384x640; four passes of ONE wave layer (steering 384x384, five 192x192 complex mixes held as
                        384x384, a 192->384 and a 384->192 complex mix held as 768x384 and 384x768); out 640x384;
                        the attention stage (256x384, four 256x256, one match against 512 stored keys, 512x256, 256x512, 640x256)
   Before every token 256 MB of other memory is swept (untimed), as the rest of the model does in the real engine, so
   neither side gets to keep its weights in the fast memory between tokens for free.
   Left out on both sides: the small per-number work (norms, gates, exponentials).

   Build: gcc -O3 -march=native -fopenmp -w -o bench_student bench_student.c       Run: THREADS=2 ./bench_student
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <omp.h>
#include <immintrin.h>
#include <stdint.h>
typedef struct { int nout, nin; int8_t* q; } Mat;
static uint8_t x[4096] __attribute__((aligned(64))); static int y[8192]; static volatile long used;
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static Mat mk(int nout, int nin) { Mat m = { nout, nin, aligned_alloc(64, (size_t)nout * nin) }; for (size_t i = 0; i < (size_t)nout * nin; i++) m.q[i] = (int8_t)(rand() & 255); return m; }
static void apply(const Mat* m) { const int n = m->nin;
    #pragma omp parallel for schedule(static) if ((long)m->nout * n > 100000)
    for (int o = 0; o < m->nout; o++) { const int8_t* w = m->q + (size_t)o * n; __m512i a0 = _mm512_setzero_si512(), a1 = a0;
        for (int i = 0; i < n; i += 128) { a0 = _mm512_dpbusd_epi32(a0, _mm512_load_si512((const void*)(x + i)), _mm512_load_si512((const void*)(w + i))); a1 = _mm512_dpbusd_epi32(a1, _mm512_load_si512((const void*)(x + i + 64)), _mm512_load_si512((const void*)(w + i + 64))); }
        y[o] = _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1)); }
    long t = 0; for (int o = 0; o < m->nout; o++) t += y[o]; used += t; for (int i = 0; i < 64; i++) x[i] = (uint8_t)(x[i] + (t & 1)); }      /* the result is used, so the work cannot be skipped */
int main(void) {
    int T = getenv("THREADS") ? atoi(getenv("THREADS")) : 2, N = 300; omp_set_num_threads(T); for (int i = 0; i < 4096; i++) x[i] = rand() & 255;
    size_t SW = 256u << 20; uint8_t* sweep = malloc(SW); memset(sweep, 1, SW);
    Mat g[4][4], keys[5]; for (int l = 0; l < 4; l++) { g[l][0] = mk(1536, 640); g[l][1] = mk(640, 1024); g[l][2] = mk(4096, 640); g[l][3] = mk(640, 2048); keys[l] = mk(512 * 4, 256); } keys[4] = mk(512, 256);
    Mat sin_ = mk(384, 640), sG = mk(384, 384), sm[5], sW1 = mk(768, 384), sW2 = mk(384, 768), sout = mk(640, 384); for (int i = 0; i < 5; i++) sm[i] = mk(384, 384);
    Mat ab = mk(256, 384), aq[4], f1 = mk(512, 256), f2 = mk(256, 512), ao = mk(640, 256); for (int i = 0; i < 4; i++) aq[i] = mk(256, 256);
    double tg = 0, ts = 0; volatile long sink = 0;
    for (int it = 0; it < N; it++) {
        long s = 0; for (size_t i = 0; i < SW; i += 64) s += sweep[i]; sink += s;
        double t0 = now(); for (int l = 0; l < 4; l++) { for (int k = 0; k < 4; k++) apply(&g[l][k]); apply(&keys[l]); } tg += now() - t0;
        s = 0; for (size_t i = 0; i < SW; i += 64) s += sweep[i]; sink += s;
        t0 = now(); apply(&sin_); for (int p = 0; p < 4; p++) { apply(&sG); for (int i = 0; i < 5; i++) apply(&sm[i]); apply(&sW1); apply(&sW2); } apply(&sout);
        apply(&ab); for (int i = 0; i < 4; i++) apply(&aq[i]); apply(&keys[4]); apply(&f1); apply(&f2); apply(&ao); ts += now() - t0; }
    printf("%d thread(s): Gemma layers 6-9: %.3f ms per token;  hybrid student: %.3f ms per token;  %.1f times faster\n", T, 1000 * tg / N, 1000 * ts / N, tg / ts);
    return 0; }
