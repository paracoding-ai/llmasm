/* Learned Fourier (butterfly) mixing: the same passes as a fast Fourier transform, but every pair's 2x2 turn is a learned
   number. Same arithmetic as the Butterfly module in code/wavelib.py. n a power of two, at least 16. */
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct { int n, depth, n_out, nbig; float **big; float *small, *lr, *li, *tr, *ti; } Bfly;
void cmul512(const float*, const float*, const float*, const float*, float*, float*, long);
#ifdef USE_ASM
void gbfly512(float*, float*, float*, float*, const float*, long);
void small_gb(float*, float*, const float*, long);
#else
static void gbfly512(float* ar, float* ai, float* br, float* bi, const float* m, long h) {
    for (long j = 0; j < h; j++) { float a = ar[j], b = ai[j], c = br[j], d = bi[j];
        float m0r = m[j], m0i = m[h + j], m1r = m[2 * h + j], m1i = m[3 * h + j], m2r = m[4 * h + j], m2i = m[5 * h + j], m3r = m[6 * h + j], m3i = m[7 * h + j];
        ar[j] = m0r * a - m0i * b + m1r * c - m1i * d; ai[j] = m0r * b + m0i * a + m1r * d + m1i * c;
        br[j] = m2r * a - m2i * b + m3r * c - m3i * d; bi[j] = m2r * b + m2i * a + m3r * d + m3i * c; } }
static void small_gb(float* xr, float* xi, const float* tab, long n) {
    for (long s = 0; s < n; s += 16, tab += 256) for (int q = 0, h = 8; h >= 1; h /= 2, q++) { const float *P = tab + 64 * q; float yr[16], yi[16];
        for (int i = 0; i < 16; i++) { int p = i ^ h; yr[i] = P[i] * xr[s + i] - P[16 + i] * xi[s + i] + P[32 + i] * xr[s + p] - P[48 + i] * xi[s + p];
            yi[i] = P[i] * xi[s + i] + P[16 + i] * xr[s + i] + P[32 + i] * xi[s + p] + P[48 + i] * xr[s + p]; }
        memcpy(xr + s, yr, 64); memcpy(xi + s, yi, 64); } }
#endif
static float* bal(long n) { return (float*)aligned_alloc(64, ((n * sizeof(float) + 63) / 64) * 64); }
/* src: for each transform, for each pass (partners n/2, n/4, ... 1 apart): 4 * n/2 real parts then 4 * n/2 imaginary parts,
   each laid out [which of the four][block][position]. Then the last turn: n_out real, n_out imaginary (given separately). */
static Bfly* bfly_new(int n, int depth, int n_out, const float* src, const float* lr, const float* li) {
    Bfly* f = (Bfly*)calloc(1, sizeof(Bfly)); f->n = n; f->depth = depth; f->n_out = n_out; f->tr = bal(n); f->ti = bal(n); f->lr = bal(n_out); f->li = bal(n_out);
    memcpy(f->lr, lr, n_out * 4); memcpy(f->li, li, n_out * 4);
    int passes = 0; while ((1 << passes) < n) passes++; f->nbig = passes - 4; f->big = (float**)calloc(depth * (passes + 1), sizeof(float*)); f->small = bal((long)depth * n * 16);
    for (int t = 0; t < depth; t++) { int q = 0;
        for (int h = n / 2; h >= 1; h /= 2, q++) { const float *re = src, *im = src + 2 * n; src += 4 * n; int blocks = n / (2 * h);
            #define M(arr, k, b, j) arr[(long)(k) * (n / 2) + (long)(b) * h + (j)]
            if (h >= 16) { float* m = bal(4L * n); f->big[t * f->nbig + q] = m;
                for (int b = 0; b < blocks; b++) for (int k = 0; k < 4; k++) for (int j = 0; j < h; j++) { m[(long)b * 8 * h + (2 * k) * h + j] = M(re, k, b, j); m[(long)b * 8 * h + (2 * k + 1) * h + j] = M(im, k, b, j); } }
            else { int sq = q - f->nbig;
                for (int i = 0; i < n; i++) { int b = i / (2 * h), upper = (i / h) & 1, j = i % h; float* P = f->small + (long)t * n * 16 + (long)(i / 16) * 256 + 64 * sq; int l = i % 16;
                    /* lower partner: x' = m0*x + m1*partner ; upper partner: x' = m3*x + m2*partner */
                    P[l] = M(re, upper ? 3 : 0, b, j); P[16 + l] = M(im, upper ? 3 : 0, b, j); P[32 + l] = M(re, upper ? 2 : 1, b, j); P[48 + l] = M(im, upper ? 2 : 1, b, j); } }
            #undef M
        } }
    return f; }
static void bfly_apply(const Bfly* f, const float* xr, const float* xi, float* yr, float* yi) {
    int n = f->n; float *tr = f->tr, *ti = f->ti; memcpy(tr, xr, n * 4); memcpy(ti, xi, n * 4);
    for (int t = 0; t < f->depth; t++) { int q = 0;
        for (int h = n / 2; h >= 16; h /= 2, q++) { const float* m = f->big[t * f->nbig + q];
            for (int s = 0, b = 0; s < n; s += 2 * h, b++) gbfly512(tr + s, ti + s, tr + s + h, ti + s + h, m + (long)b * 8 * h, h); }
        small_gb(tr, ti, f->small + (long)t * n * 16, n); }
    cmul512(tr, ti, f->lr, f->li, yr, yi, f->n_out); }
