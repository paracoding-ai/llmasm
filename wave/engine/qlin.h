/* 8-bit matrix steps. A matrix is stored as signed bytes with one scale per output; the input wave is rounded to unsigned
   bytes just before use (scaled by its own largest value). The sums are whole numbers and are turned back into ordinary
   numbers at the end. Outputs must come in multiples of 16. */
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
typedef struct { int nin, nout, nin4, nblk; int8_t* W; float *osc, *corr; uint8_t* in; int32_t* acc; } QLin;
#ifdef USE_ASM
void qdot(const uint8_t* in, const int8_t* W, int32_t* acc, long nin4, long nblk);
#else
static void qdot(const uint8_t* in, const int8_t* W, int32_t* acc, long nin4, long nblk) {
    for (long b = 0; b < nblk; b++) for (int o = 0; o < 16; o++) { int32_t s = 0;
        for (long k = 0; k < nin4; k++) { const int8_t* w = W + (b * nin4 + k) * 64 + o * 4; const uint8_t* x = in + 4 * k; s += x[0] * w[0] + x[1] * w[1] + x[2] * w[2] + x[3] * w[3]; }
        acc[b * 16 + o] = s; } }
#endif
/* build from any matrix given as a function w(o, i) */
static QLin* qlin_new(int nin, int nout, float (*w)(void*, int, int), void* ctx) {
    QLin* q = (QLin*)calloc(1, sizeof(QLin)); q->nin = nin; q->nout = nout; q->nin4 = (nin + 3) / 4; q->nblk = nout / 16;
    q->W = (int8_t*)aligned_alloc(64, (size_t)q->nblk * q->nin4 * 64); memset(q->W, 0, (size_t)q->nblk * q->nin4 * 64);
    q->osc = (float*)malloc(nout * sizeof(float)); q->corr = (float*)malloc(nout * sizeof(float));
    q->in = (uint8_t*)aligned_alloc(64, ((size_t)q->nin4 * 4 + 63) / 64 * 64); memset(q->in, 128, (size_t)q->nin4 * 4); q->acc = (int32_t*)aligned_alloc(64, (size_t)q->nblk * 64);
    for (int o = 0; o < nout; o++) { float mx = 1e-20f; for (int i = 0; i < nin; i++) { float a = fabsf(w(ctx, o, i)); if (a > mx) mx = a; }
        float sc = mx / 127.0f; long sum = 0;
        for (int i = 0; i < nin; i++) { int v = (int)lrintf(w(ctx, o, i) / sc); q->W[((size_t)(o / 16) * q->nin4 + i / 4) * 64 + (o % 16) * 4 + i % 4] = (int8_t)v; sum += v; }
        q->osc[o] = sc; q->corr[o] = 128.0f * (float)sum; }      /* the input bytes are shifted up by 128; this takes that back out */
    return q; }
/* x: nin ordinary numbers; y: nout ordinary numbers */
static void qlin_apply(QLin* q, const float* x, float* y) {
    float mx = 1e-20f; for (int i = 0; i < q->nin; i++) { float a = fabsf(x[i]); if (a > mx) mx = a; }
    float sc = 127.0f / mx; for (int i = 0; i < q->nin; i++) q->in[i] = (uint8_t)((int)lrintf(x[i] * sc) + 128);
    qdot(q->in, q->W, q->acc, q->nin4, q->nblk);
    float inv = 1.0f / sc; for (int o = 0; o < q->nout; o++) y[o] = ((float)q->acc[o] - q->corr[o]) * q->osc[o] * inv; }
