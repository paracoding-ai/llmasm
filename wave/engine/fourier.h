/* Fourier mixing: y = last * F(d[depth-1] * ... F(d[0] * x)), F = Fourier transform scaled by 1/sqrt(n).
   Same arithmetic as the Spectral module in code/wavelib.py. n is a power of two, at least 16; n_out a multiple of 16.
   The transforms alternate between two forms so the scrambled order one leaves is exactly what the next one wants;
   the learned turns that sit between them are stored already scrambled, so nothing is ever reordered at run time
   (except once at the very end when depth is odd). */
#include <stdlib.h>
#include <math.h>
typedef struct { int n, depth, n_out; float *wr, *wi, *tw; int *rev; float *dr, *di, *lr, *li; float *tr, *ti; } Fourier;
#ifdef USE_ASM
void bfly512(float*, float*, float*, float*, const float*, const float*, long);
void bfly512_dit(float*, float*, float*, float*, const float*, const float*, long);
void cmul512(const float*, const float*, const float*, const float*, float*, float*, long);
void small_dif(float*, float*, const float*, long);
void small_dit(float*, float*, const float*, long);
#else
static void bfly512(float* ar, float* ai, float* br, float* bi, const float* wr, const float* wi, long h) {
    for (long j = 0; j < h; j++) { float dr = ar[j] - br[j], di = ai[j] - bi[j]; ar[j] += br[j]; ai[j] += bi[j];
        br[j] = dr * wr[j] - di * wi[j]; bi[j] = dr * wi[j] + di * wr[j]; } }
static void bfly512_dit(float* ar, float* ai, float* br, float* bi, const float* wr, const float* wi, long h) {
    for (long j = 0; j < h; j++) { float tr = br[j] * wr[j] - bi[j] * wi[j], ti = br[j] * wi[j] + bi[j] * wr[j];
        br[j] = ar[j] - tr; bi[j] = ai[j] - ti; ar[j] += tr; ai[j] += ti; } }
static void cmul512(const float* xr, const float* xi, const float* dr, const float* di, float* yr, float* yi, long n) {
    for (long j = 0; j < n; j++) { float a = xr[j], b = xi[j]; yr[j] = a * dr[j] - b * di[j]; yi[j] = a * di[j] + b * dr[j]; } }
static void small_dif(float* xr, float* xi, const float* tw, long n) {
    for (long s = 0; s < n; s += 16) for (int q = 0, h = 8; h >= 1; h /= 2, q++) { const float *wr = tw + 32 * q, *wi = wr + 16;
        for (int i = 0; i < 16; i++) if (i & h) { int a = i - h; float dr = xr[s + a] - xr[s + i], di = xi[s + a] - xi[s + i];
            xr[s + a] += xr[s + i]; xi[s + a] += xi[s + i]; xr[s + i] = dr * wr[i] - di * wi[i]; xi[s + i] = dr * wi[i] + di * wr[i]; } } }
static void small_dit(float* xr, float* xi, const float* tw, long n) {
    for (long s = 0; s < n; s += 16) for (int q = 3, h = 1; h <= 8; h *= 2, q--) { const float *wr = tw + 32 * q, *wi = wr + 16;
        for (int i = 0; i < 16; i++) if (i & h) { int a = i - h; float tr = xr[s + i] * wr[i] - xi[s + i] * wi[i], ti = xr[s + i] * wi[i] + xi[s + i] * wr[i];
            xr[s + i] = xr[s + a] - tr; xi[s + i] = xi[s + a] - ti; xr[s + a] += tr; xi[s + a] += ti; } } }
#endif
static float* fal(long n) { return (float*)aligned_alloc(64, ((n * sizeof(float) + 63) / 64) * 64); }
static Fourier* fourier_new(int n, int depth, int n_out) {
    Fourier* f = (Fourier*)calloc(1, sizeof(Fourier)); f->n = n; f->depth = depth; f->n_out = n_out;
    f->wr = fal(n); f->wi = fal(n); f->tw = fal(128); f->rev = (int*)malloc(n * sizeof(int)); f->tr = fal(n); f->ti = fal(n);
    f->dr = fal((long)n * depth); f->di = fal((long)n * depth); f->lr = fal(n); f->li = fal(n);
    /* turns for the stage whose partners are h apart live at wr[h .. 2h) */
    for (int h = 1; h < n; h *= 2) for (int j = 0; j < h; j++) { double a = -M_PI * j / h; f->wr[h + j] = (float)cos(a); f->wi[h + j] = (float)sin(a); }
    for (int q = 0, h = 8; h >= 1; h /= 2, q++) for (int i = 0; i < 16; i++) { double a = -M_PI * (i % h) / h;
        f->tw[32 * q + i] = (i & h) ? (float)cos(a) : 1.0f; f->tw[32 * q + 16 + i] = (i & h) ? (float)sin(a) : 0.0f; }
    int bits = 0; while ((1 << bits) < n) bits++;
    for (int i = 0; i < n; i++) { int r = 0; for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b); f->rev[i] = r; }
    return f; }
/* load the learned numbers: d = depth*n turns in natural order, last = n_out. Scaling and scrambling are folded in here, once. */
static void fourier_set(Fourier* f, const float* dr, const float* di, const float* lr, const float* li) {
    int n = f->n; float sc = 1.0f / sqrtf((float)n);
    for (int k = 0; k < f->depth; k++) for (int i = 0; i < n; i++) { int src = (k & 1) ? f->rev[i] : i; float s = k ? sc : 1.0f;
        f->dr[(long)k * n + i] = dr[(long)k * n + src] * s; f->di[(long)k * n + i] = di[(long)k * n + src] * s; }
    for (int i = 0; i < f->n_out; i++) { f->lr[i] = lr[i] * sc; f->li[i] = li[i] * sc; } }
/* x has n entries (already zero-padded); y gets n_out entries */
static void fourier_apply(const Fourier* f, const float* xr, const float* xi, float* yr, float* yi) {
    int n = f->n; float *tr = f->tr, *ti = f->ti;
    for (int k = 0; k < f->depth; k++) {
        const float *dr = f->dr + (long)k * n, *di = f->di + (long)k * n;
        if (k == 0) cmul512(xr, xi, dr, di, tr, ti, n); else cmul512(tr, ti, dr, di, tr, ti, n);
        if (!(k & 1)) { for (int h = n / 2; h >= 16; h /= 2) for (int s = 0; s < n; s += 2 * h) bfly512(tr + s, ti + s, tr + s + h, ti + s + h, f->wr + h, f->wi + h, h);
            small_dif(tr, ti, f->tw, n); }
        else { small_dit(tr, ti, f->tw, n);
            for (int h = 16; h < n; h *= 2) for (int s = 0; s < n; s += 2 * h) bfly512_dit(tr + s, ti + s, tr + s + h, ti + s + h, f->wr + h, f->wi + h, h); } }
    if (f->depth & 1) { const int* rev = f->rev; for (int i = 0; i < f->n_out; i++) { int r = rev[i]; float a = tr[r], b = ti[r]; yr[i] = a * f->lr[i] - b * f->li[i]; yi[i] = a * f->li[i] + b * f->lr[i]; } }
    else cmul512(tr, ti, f->lr, f->li, yr, yi, f->n_out); }
