/* Attention read speed: every position vs an evolved picker (sketch scores for all positions, full read of the best 128).
   One key head shared by 4 query heads (Gemma 3 270M shape: head size 256), keys and values stored as 16-bit floats
   (512 bytes each), L layers of separate memory so the stored attention memory does not fit in the CPU cache.
   Picker = the 14-byte winner of pickevo: per key 96 sign bits of the key in its main directions + one 16-bit scale,
   scored with byte look-up tables; then exactly the first word, the last 32 and the best 128 by sketch are read in full.
   Build: gcc -O3 -march=native -fopenmp -o bench_pick bench_pick.c -lm      Run: ./bench_pick N [layers] [tokens]          */
#include <immintrin.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#define HD 256
#define NH 4
#define SB 12          /* sketch sign bytes per key (96 dims) */
#define KEEP 128
#define RECENT 32
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
typedef struct { _Float16 *k, *v; uint8_t *sg; _Float16 *ss; } Layer;
static float rnd(uint64_t *s) { *s = *s * 6364136223846793005ULL + 1442695040888963407ULL; return ((*s >> 40) / (float)(1 << 24)) * 2 - 1; }
static inline float dot16(const _Float16 *k, const float *q) {
    __m512 a = _mm512_setzero_ps();
    for (int i = 0; i < HD; i += 16) a = _mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(k + i))), _mm512_loadu_ps(q + i), a);
    return _mm512_reduce_add_ps(a);
}
static inline void axpy16(float w, const _Float16 *v, float *o) {
    __m512 ww = _mm512_set1_ps(w);
    for (int i = 0; i < HD; i += 16) _mm512_storeu_ps(o + i, _mm512_fmadd_ps(ww, _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(v + i))), _mm512_loadu_ps(o + i)));
}
/* full attention for 4 heads over positions idx[0..n) (or all 0..n if idx == NULL) */
static void attend(const Layer *L, const float *q, const int *idx, int n, float *out, float *sc) {
    for (int h = 0; h < NH; h++) {
        float mx = -1e30f;
        for (int j = 0; j < n; j++) { int p = idx ? idx[j] : j; float s = dot16(L->k + (size_t)p * HD, q + h * HD) * 0.0625f; sc[j] = s; if (s > mx) mx = s; }
        float z = 0; for (int j = 0; j < n; j++) { sc[j] = expf(sc[j] - mx); z += sc[j]; }
        float *o = out + h * HD; memset(o, 0, HD * 4);
        for (int j = 0; j < n; j++) { int p = idx ? idx[j] : j; axpy16(sc[j] / z, L->v + (size_t)p * HD, o); }
    }
}
static int cmpf(const void *a, const void *b) { float x = *(const float *)a, y = *(const float *)b; return (x < y) - (x > y); }
int main(int argc, char **argv) {
    int N = argc > 1 ? atoi(argv[1]) : 8192, NL = argc > 2 ? atoi(argv[2]) : 18, TOK = argc > 3 ? atoi(argv[3]) : 20; uint64_t s = 1;
    Layer *Ls = calloc(NL, sizeof(Layer));
    for (int l = 0; l < NL; l++) {
        Ls[l].k = aligned_alloc(64, (size_t)N * HD * 2); Ls[l].v = aligned_alloc(64, (size_t)N * HD * 2); Ls[l].sg = aligned_alloc(64, (size_t)N * SB); Ls[l].ss = aligned_alloc(64, (size_t)N * 2);
        for (size_t i = 0; i < (size_t)N * HD; i++) { Ls[l].k[i] = (_Float16)rnd(&s); Ls[l].v[i] = (_Float16)rnd(&s); }
        for (size_t p = 0; p < (size_t)N; p++) {           /* sketch: signs of the first 96 numbers (stand-in for the rotated key) + mean size */
            float a = 0; for (int i = 0; i < 96; i++) a += fabsf((float)Ls[l].k[p * HD + i]); Ls[l].ss[p] = (_Float16)(a / 96);
            for (int b = 0; b < SB; b++) { uint8_t v = 0; for (int t = 0; t < 8; t++) v |= ((float)Ls[l].k[p * HD + b * 8 + t] > 0) << t; Ls[l].sg[p * SB + b] = v; }
        }
    }
    float *q = aligned_alloc(64, NH * HD * 4), *out = aligned_alloc(64, NH * HD * 4), *sc = malloc((size_t)N * 4), *sk = malloc((size_t)N * 4), *tmp = malloc((size_t)N * 4);
    int *idx = malloc((KEEP + RECENT + 1) * sizeof(int)); static float lut[SB][256][NH] __attribute__((aligned(64)));
    for (int i = 0; i < NH * HD; i++) q[i] = rnd(&s);
    double tf = 0, tp = 0; volatile float sink = 0;
    for (int it = 0; it < TOK; it++) {
        double t0 = now();
        for (int l = 0; l < NL; l++) { attend(&Ls[l], q, NULL, N, out, sc); sink += out[0]; }
        double t1 = now();
        for (int l = 0; l < NL; l++) {
            const Layer *L = &Ls[l];
            for (int b = 0; b < SB; b++) for (int v = 0; v < 256; v++) for (int h = 0; h < NH; h++) { float a = 0; for (int t = 0; t < 8; t++) a += ((v >> t) & 1 ? 1 : -1) * q[h * HD + b * 8 + t]; lut[b][v][h] = a; }
            for (int p = 0; p < N; p++) {                    /* sketch score: best over the 4 heads */
                __m128 a = _mm_setzero_ps(); const uint8_t *g = L->sg + (size_t)p * SB;
                for (int b = 0; b < SB; b++) a = _mm_add_ps(a, _mm_load_ps(lut[b][g[b]]));
                a = _mm_mul_ps(a, _mm_set1_ps((float)L->ss[p])); a = _mm_max_ps(a, _mm_movehl_ps(a, a)); a = _mm_max_ss(a, _mm_shuffle_ps(a, a, 1)); sk[p] = _mm_cvtss_f32(a);
            }
            int lim = N - RECENT; memcpy(tmp, sk + 1, (size_t)(lim - 1) * 4);   /* threshold = 128th best sketch score among the middle */
            float th; { int lo = 0, hi = lim - 2, k = KEEP - 1; while (lo < hi) { float pv = tmp[(lo + hi) / 2]; int i = lo, j = hi; while (i <= j) { while (tmp[i] > pv) i++; while (tmp[j] < pv) j--; if (i <= j) { float x = tmp[i]; tmp[i] = tmp[j]; tmp[j] = x; i++; j--; } } if (k <= j) hi = j; else if (k >= i) lo = i; else break; } th = tmp[k]; }
            int n = 0; idx[n++] = 0; for (int p = 1; p < lim && n < KEEP + 1; p++) if (sk[p] >= th) idx[n++] = p;
            for (int p = lim; p < N; p++) idx[n++] = p;
            attend(L, q, idx, n, out, sc); sink += out[0];
        }
        double t2 = now(); if (it > 0) { tf += t1 - t0; tp += t2 - t1; }
    }
    int k = TOK - 1; double mb = (double)NL * N * 1024 / 1e6;
    printf("N=%d words, %d layers (%.0f MB of stored keys and values): read everything %.2f ms per word (%.1f GB/s);  evolved picker %.2f ms per word;  %.1fx faster\n",
           N, NL, mb, 1e3 * tf / k, mb / 1e3 / (tf / k), 1e3 * tp / k, tf / tp);
    (void)cmpf; return (int)(sink * 0);
}
