/* Streaming engine for the slot-built wave model (second version).
   A word comes in as letters and is built into a wave: each letter's wave is turned by its slot's phase and the letters
   are summed into a chord. The chord plucks a bank of strings that ring and fade. The next word is walked out slot by
   slot: three small choices of a code symbol (or, in letter mode, one letter per slot).
   No word table is learned and no context window is re-read: the memory of the past is one complex number per string.
   Build with -DUSE_ASM to use the assembly kernel (cmatvec2.asm) for the matrix steps. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

enum { END = 0, UNK = 1, EOS = 2 };
typedef struct { float *r, *i; } Cx;
static void cmv(const float*, const float*, const float*, const float*, float*, float*, long, long);
#include <stdint.h>
#include <immintrin.h>
#include "fourier.h"
#include "butterfly.h"
/* a mixing step: either a dense complex matrix or a Fourier mix (turn every channel, transform, repeat) */
typedef struct { int four, nin, nout, n, turn; Cx M, pad; Fourier* f; Bfly* b; } Mx;
typedef struct { float *decay, *freq, *G, *Gb, *G2, *Gb2, *gb; Cx lam, st; Mx A, B, C, A2, B2, W1, W2, Gm, Gc; float* gbias; } Layer;
static int Ain, K, N, L, DEC, Pin, SEL, RICH, KIND, Aout, Pout, FOUR, FDEPTH, BFLY, BDEPTH, GCONJ, MASK, XF, TCTX, BINDK, CARRYK, GRANK, TOPK, size[64], base[64];
static Mx up, down; static Cx Cin, rin, chA, chB, D1, D2, D3, slotw, *dA, *dB, Cout, rout; static float *wbias, temp; static Layer* ly;
static char** word_of; static long ncodes;

void cmatvec2(const float*, const float*, const float*, const float*, float*, float*, long, long);
#ifndef USE_ASM
void cmatvec2(const float* xr, const float* xi, const float* Mr, const float* Mi, float* yr, float* yi, long rows, long cols) {
    memset(yr, 0, cols * sizeof(float)); memset(yi, 0, cols * sizeof(float));
    for (long i = 0; i < rows; i++) {
        float a = xr[i], b = xi[i]; const float *mr = Mr + i * cols, *mi = Mi + i * cols;
        for (long j = 0; j < cols; j++) { yr[j] += a * mr[j] - b * mi[j]; yi[j] += a * mi[j] + b * mr[j]; }
    }
}
#endif
#define MV(x, M, y, rows, cols) cmv((x).r, (x).i, (M).r, (M).i, (y).r, (y).i, rows, cols)

static float* fl(size_t n) { float* p = aligned_alloc(64, ((n * 4 + 63) / 64) * 64); memset(p, 0, n * 4); return p; }
static Cx cx(size_t n) { Cx c = { fl(n), fl(n) }; return c; }
static FILE* F;
static float* rd(size_t n) { float* p = fl(n); if (fread(p, 4, n, F) != n) { fprintf(stderr, "short model file\n"); exit(1); } return p; }
static Cx rdc(size_t n) { Cx c; c.r = rd(n); c.i = rd(n); return c; }
static Mx rdm(int nin, int nout, int part) {
    Mx m; memset(&m, 0, sizeof m); m.four = FOUR && (MASK & part); m.nin = nin; m.nout = nout;
    if (((part == 8 || part == 16) && BINDK) || (part == 32 && CARRYK)) { m.turn = 1; m.M = rdc(nin); return m; }   /* lean: a turn per channel, no matrix */
    if (!m.four) { m.M = rdc((size_t)nin * nout); return m; }
    int n = nin > nout ? nin : nout; m.n = n; m.pad = cx(n);
    if (BFLY) { int passes = 0; while ((1 << passes) < n) passes++;
        float *src = rd((size_t)4 * n * passes * BDEPTH), *lr = rd(nout), *li = rd(nout); m.b = bfly_new(n, BDEPTH, nout, src, lr, li); free(src); free(lr); free(li); return m; }
    m.f = fourier_new(n, FDEPTH, nout);
    float *dr = rd((size_t)n * FDEPTH), *di = rd((size_t)n * FDEPTH), *lr = rd(nout), *li = rd(nout); fourier_set(m.f, dr, di, lr, li);
    free(dr); free(di); free(lr); free(li); return m; }
static void mv(Cx x, const Mx* m, Cx y) {
    if (m->turn) { cmul512(x.r, x.i, m->M.r, m->M.i, y.r, y.i, m->nin); return; }
    if (!m->four) { cmv(x.r, x.i, m->M.r, m->M.i, y.r, y.i, m->nin, m->nout); return; }
    if (m->nin < m->n) { memcpy(m->pad.r, x.r, m->nin * 4); memcpy(m->pad.i, x.i, m->nin * 4); x = m->pad; }
    if (m->b) bfly_apply(m->b, x.r, x.i, y.r, y.i); else fourier_apply(m->f, x.r, x.i, y.r, y.i); }
static void norm(Cx z, int n) {
    float s = 0; for (int k = 0; k < n; k++) s += z.r[k] * z.r[k] + z.i[k] * z.i[k];
    s = 1.0f / sqrtf(s / n + 1e-8f); for (int k = 0; k < n; k++) { z.r[k] *= s; z.i[k] *= s; }
}
static void mul(Cx a, Cx b, int n) { for (int k = 0; k < n; k++) { float r = a.r[k] * b.r[k] - a.i[k] * b.i[k], i = a.r[k] * b.i[k] + a.i[k] * b.r[k]; a.r[k] = r; a.i[k] = i; } }
static void add(Cx a, Cx b, int n) { for (int k = 0; k < n; k++) { a.r[k] += b.r[k]; a.i[k] += b.i[k]; } }
static void cpy(Cx a, Cx b, int n) { memcpy(a.r, b.r, n * 4); memcpy(a.i, b.i, n * 4); }

#include "qlin.h"
/* QINT=1 in the environment: every dense matrix step runs in 8-bit whole-number arithmetic */
static int SPARSE = 0; static int STATS = 0; static long st_all, st_zero, st_c, st_cq;
static int QINT = 0; static struct { const float* key; QLin* q; } qtab[256]; static int nq = 0; static float *qx, *qy;
typedef struct { const float *Mr, *Mi; long rows, cols; } CMat;
/* a complex matrix as one real one: inputs [real parts, imaginary parts], outputs [real parts, imaginary parts] */
static float cmat_w(void* c, int o, int i) { CMat* m = (CMat*)c; int oj = o % m->cols, oim = o >= m->cols, ii = i % m->rows, iim = i >= m->rows;
    float mr = m->Mr[(size_t)ii * m->cols + oj], mi = m->Mi[(size_t)ii * m->cols + oj];
    return !oim ? (!iim ? mr : -mi) : (!iim ? mi : mr); }
static QLin* qfind(const float* key) { for (int i = 0; i < nq; i++) if (qtab[i].key == key) return qtab[i].q; return NULL; }
static void cmv(const float* xr, const float* xi, const float* Mr, const float* Mi, float* yr, float* yi, long rows, long cols) {
    if (!QINT) { cmatvec2(xr, xi, Mr, Mi, yr, yi, rows, cols); return; }
    QLin* q = qfind(Mr);
    if (!q) { CMat m = { Mr, Mi, rows, cols }; q = qlin_new(2 * rows, 2 * cols, cmat_w, &m); qtab[nq].key = Mr; qtab[nq++].q = q; }
    if (!qx) { qx = aligned_alloc(64, 65536); qy = aligned_alloc(64, 65536); }
    memcpy(qx, xr, rows * 4); memcpy(qx + rows, xi, rows * 4); qlin_apply(q, qx, qy); memcpy(yr, qy, cols * 4); memcpy(yi, qy + cols, cols * 4); }
typedef struct { const float* G; int n; } RMat;
static float rmat_w(void* c, int o, int i) { RMat* m = (RMat*)c; return m->G[(size_t)o * m->n + i]; }
/* ---- an ordinary transformer body, here only so its speed can be measured in the same engine ----
   It keeps the keys and values of every earlier word (the usual cache) and starts over when its window of TCTX words is full,
   which is the cheapest way a transformer can run. */
typedef struct { float *Win, *bin, *Wo, *bo, *W1, *b1, *W2, *b2, *n1w, *n1b, *n2w, *n2b, *kc, *vc; } XBlock;
static int XL; static XBlock* xb; static float *xpos, *xlnw, *xlnb, *xv, *xu, *xq, *xo, *xf4, *xatt; static int xt, XD;
static void lin(const float* W, const float* b, const float* x, float* y, int nout, int nin) {
    if (QINT) { QLin* q = qfind(W); if (!q) { RMat m = { W, nin }; q = qlin_new(nin, nout, rmat_w, &m); qtab[nq].key = W; qtab[nq++].q = q; }
        qlin_apply(q, x, y); for (int o = 0; o < nout; o++) y[o] += b[o]; return; }
    for (int o = 0; o < nout; o++) { const float* r = W + (size_t)o * nin; float s = b[o]; for (int k = 0; k < nin; k++) s += r[k] * x[k]; y[o] = s; } }
static void lnorm(const float* x, const float* w, const float* b, float* y, int n) {
    float m = 0, v = 0; for (int k = 0; k < n; k++) m += x[k]; m /= n; for (int k = 0; k < n; k++) v += (x[k] - m) * (x[k] - m); v = 1.0f / sqrtf(v / n + 1e-5f);
    for (int k = 0; k < n; k++) y[k] = (x[k] - m) * v * w[k] + b[k]; }
static void xf_load(void) {
    XL = L; XD = 2 * K; xpos = rd((size_t)TCTX * XD); xb = calloc(XL, sizeof(XBlock));
    for (int l = 0; l < L; l++) { XBlock* b = xb + l; b->Win = rd((size_t)3 * XD * XD); b->bin = rd(3 * XD); b->Wo = rd((size_t)XD * XD); b->bo = rd(XD);
        b->W1 = rd((size_t)4 * XD * XD); b->b1 = rd(4 * XD); b->W2 = rd((size_t)4 * XD * XD); b->b2 = rd(XD); b->n1w = rd(XD); b->n1b = rd(XD); b->n2w = rd(XD); b->n2b = rd(XD);
        b->kc = fl((size_t)TCTX * XD); b->vc = fl((size_t)TCTX * XD); }
    xlnw = rd(XD); xlnb = rd(XD); xv = fl(XD); xu = fl(XD); xq = fl(3 * XD); xo = fl(XD); xf4 = fl(4 * XD); xatt = fl(TCTX); }
static int XSTRIDE = 0; static float *xhist_r, *xhist_i; static long xseen = 0;
static void xf_core(Cx e, Cx h);
/* The transformer's window holds TCTX words. When it is full it either starts over empty (XSTRIDE = 0, cheapest), or keeps its
   most recent TCTX - XSTRIDE words by reading them again from scratch (better answers, more work). */
static void xf_step(Cx e, Cx h) {
    if (!xhist_r) { xhist_r = fl((size_t)TCTX * K); xhist_i = fl((size_t)TCTX * K); }
    if (xt == TCTX) { xt = 0;
        if (XSTRIDE > 0 && XSTRIDE < TCTX) { int keep = TCTX - XSTRIDE; Cx old, tmp = cx(K);
            for (int j = 0; j < keep; j++) { long idx = (xseen - keep + j) % TCTX; old.r = xhist_r + (size_t)idx * K; old.i = xhist_i + (size_t)idx * K; xf_core(old, tmp); }
            free(tmp.r); free(tmp.i); } }
    memcpy(xhist_r + (size_t)(xseen % TCTX) * K, e.r, K * 4); memcpy(xhist_i + (size_t)(xseen % TCTX) * K, e.i, K * 4); xseen++;
    xf_core(e, h); }
static void xf_core(Cx e, Cx h) {
    int d = XD, hd = d / 4; float sc = 1.0f / sqrtf((float)hd);
    for (int k = 0; k < K; k++) { xv[2 * k] = e.r[k] + xpos[(size_t)xt * d + 2 * k]; xv[2 * k + 1] = e.i[k] + xpos[(size_t)xt * d + 2 * k + 1]; }
    for (int l = 0; l < XL; l++) { XBlock* b = xb + l;
        lnorm(xv, b->n1w, b->n1b, xu, d); lin(b->Win, b->bin, xu, xq, 3 * d, d);
        memcpy(b->kc + (size_t)xt * d, xq + d, d * 4); memcpy(b->vc + (size_t)xt * d, xq + 2 * d, d * 4);
        for (int a = 0; a < 4; a++) { float mx = -1e30f;
            for (int j = 0; j <= xt; j++) { const float* kj = b->kc + (size_t)j * d + a * hd; float s = 0; for (int k = 0; k < hd; k++) s += xq[a * hd + k] * kj[k]; xatt[j] = s * sc; if (xatt[j] > mx) mx = xatt[j]; }
            float z = 0; for (int j = 0; j <= xt; j++) { xatt[j] = expf(xatt[j] - mx); z += xatt[j]; }
            for (int k = 0; k < hd; k++) xo[a * hd + k] = 0;
            for (int j = 0; j <= xt; j++) { const float* vj = b->vc + (size_t)j * d + a * hd; float wgt = xatt[j] / z; for (int k = 0; k < hd; k++) xo[a * hd + k] += wgt * vj[k]; } }
        lin(b->Wo, b->bo, xo, xu, d, d); for (int k = 0; k < d; k++) xv[k] += xu[k];
        lnorm(xv, b->n2w, b->n2b, xu, d); lin(b->W1, b->b1, xu, xf4, 4 * d, d); for (int k = 0; k < 4 * d; k++) if (xf4[k] < 0) xf4[k] = 0;
        lin(b->W2, b->b2, xf4, xu, d, 4 * d); for (int k = 0; k < d; k++) xv[k] += xu[k]; }
    lnorm(xv, xlnw, xlnb, xu, d); for (int k = 0; k < K; k++) { h.r[k] = xu[2 * k]; h.i[k] = xu[2 * k + 1]; }
    xt++; }

static void load(const char* path) {
    F = fopen(path, "rb"); if (!F) { perror(path); exit(1); }
    int h[23]; if (fread(h, 4, 23, F) != 23) exit(1); TOPK = h[22]; BINDK = h[19]; CARRYK = h[20]; GRANK = h[21]; XF = h[17]; TCTX = h[18]; FOUR = h[11]; FDEPTH = h[12]; BFLY = h[13]; BDEPTH = h[14]; GCONJ = h[15]; MASK = h[16];
    Ain = h[0]; K = h[1]; N = h[2]; L = h[3]; DEC = h[4]; Pin = h[5]; SEL = h[6]; RICH = h[7]; KIND = h[8]; Aout = h[9]; Pout = h[10];
    Cin = rdc((size_t)Ain * K); rin = rdc((size_t)Pin * K); chA = rdc((size_t)K * K); chB = rdc((size_t)K * K); if (XF) { xf_load(); L = 0; } else { up = rdm(K, N, 1); down = rdm(N, K, 2); }

    ly = calloc(L, sizeof(Layer));
    for (int l = 0; l < L; l++) {
        Layer* y = ly + l; y->decay = rd(N); y->freq = rd(N);
        if (SEL && FOUR && (MASK & 4)) { y->Gm = rdm(N, N, 4); if (GCONJ) { y->Gc = rdm(N, N, 4); y->gbias = rd(2 * N); } } else if (SEL && GRANK) { y->G = rd((size_t)GRANK * 2 * N); y->Gb = rd(GRANK); y->G2 = rd((size_t)2 * N * GRANK); y->Gb2 = rd(2 * N); }
        else if (SEL) { y->G = rd((size_t)4 * N * N); y->Gb = rd(2 * N); }
        y->A = rdm(N, N, 8); y->B = rdm(N, N, 8); y->C = rdm(N, N, 32);
        if (RICH) { y->A2 = rdm(N, N, 16); y->B2 = rdm(N, N, 16); y->W1 = rdm(N, 2 * N, 64); y->W2 = rdm(2 * N, N, 64); y->gb = rd(2 * N); }
        y->st = cx(N); y->lam = cx(N);
        for (int k = 0; k < N; k++) { float r = 1.0f / (1.0f + expf(-y->decay[k])); y->lam.r[k] = r * cosf(y->freq[k]); y->lam.i[k] = r * sinf(y->freq[k]); }
    }
    D1 = rdc((size_t)K * K); D2 = rdc((size_t)K * K); D3 = rdc((size_t)K * K); slotw = rdc((size_t)Pout * K);
    dA = calloc(DEC, sizeof(Cx)); dB = calloc(DEC, sizeof(Cx));
    for (int j = 0; j < DEC - 1; j++) { dA[j] = rdc((size_t)K * K); dB[j] = rdc((size_t)K * K); }
    wbias = rd(Aout); float* t = rd(1); temp = *t;
    if (KIND) {
        Cout = rdc((size_t)Aout * K); rout = rdc((size_t)Pout * K);
        if (fread(size, 4, Pout, F) != (size_t)Pout) exit(1);
        ncodes = 1; for (int p = 0; p < Pout; p++) { base[p] = p ? base[p - 1] + size[p - 1] : 0; ncodes *= size[p]; }
        char p2[2048]; snprintf(p2, sizeof p2, "%s.words", path); FILE* q = fopen(p2, "r"); if (!q) { perror(p2); exit(1); }
        word_of = calloc(ncodes, sizeof(char*)); char line[1024];
        while (fgets(line, sizeof line, q)) {
            long c = 0; char* s = line;
            for (int p = 0; p < Pout; p++) c = c * size[p] + strtol(s, &s, 10);
            while (*s == ' ') s++; s[strcspn(s, "\n")] = 0; word_of[c] = strdup(s);
        }
        fclose(q);
    } else { Cout = Cin; rout = rin; for (int p = 0; p < Pout; p++) { base[p] = 0; size[p] = Aout; } }
    fclose(F);
}

/* ---- quiet channels ----
   Before a mixing step only the TOPK strongest channels of the wave are kept. The step then does work only for those: each
   active channel adds its row of the matrix, scaled, into the result, and silent channels are never touched. */
static float qsel[4096]; static int act_c[4096], act_x[4096], act_o[4096], act_w[4096];
static float kth_largest(float* a, int n, int k) {           /* k-th largest of a[0..n); a is reordered */
    int lo = 0, hi = n - 1, want = k - 1;
    while (lo < hi) { float pv = a[(lo + hi) / 2]; int i = lo, j = hi;
        while (i <= j) { while (a[i] > pv) i++; while (a[j] < pv) j--; if (i <= j) { float t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; } }
        if (want <= j) hi = j; else if (want >= i) lo = i; else break; }
    return a[want]; }
static int active(Cx z, int n, int* idx) {                    /* -> how many channels stay; their positions go to idx. n is a multiple of 16 */
    int m = 0; const __m512i iota = _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15); __m512 zero = _mm512_setzero_ps();
    __m512 vmax = zero;
    for (int k = 0; k < n; k += 16) { __m512 r = _mm512_loadu_ps(z.r + k), i = _mm512_loadu_ps(z.i + k), a = _mm512_fmadd_ps(r, r, _mm512_mul_ps(i, i)); _mm512_storeu_ps(qsel + k, a); vmax = _mm512_max_ps(vmax, a); }
    float lo = 0;
    if (TOPK && TOPK < n) {
        /* find the strength of the TOPK-th strongest channel by halving a range, counting 16 channels per comparison */
        float hi = _mm512_reduce_max_ps(vmax);
        for (int it = 0; it < 30; it++) { float mid = 0.5f * (lo + hi); __m512 vm = _mm512_set1_ps(mid); int cnt = 0;
            for (int k = 0; k < n; k += 16) cnt += _mm_popcnt_u32(_mm512_cmp_ps_mask(_mm512_loadu_ps(qsel + k), vm, _CMP_GE_OQ));
            if (cnt >= TOPK) lo = mid; else hi = mid; } }
    __m512 vl = _mm512_set1_ps(lo);
    for (int k = 0; k < n; k += 16) { __m512 a = _mm512_loadu_ps(qsel + k); __mmask16 mk = _mm512_cmp_ps_mask(a, vl, _CMP_GE_OQ) & _mm512_cmp_ps_mask(a, zero, _CMP_GT_OQ);
        _mm512_mask_compressstoreu_epi32(idx + m, mk, _mm512_add_epi32(iota, _mm512_set1_epi32(k))); m += _mm_popcnt_u32(mk); }      /* pack the positions of the channels that stay */
    return m; }
static void smv(Cx x, const int* idx, int m, const Mx* q, Cx y) {
    if (q->turn) { memset(y.r, 0, q->nin * 4); memset(y.i, 0, q->nin * 4); for (int t = 0; t < m; t++) { int i = idx[t]; float a = x.r[i], b = x.i[i], c = q->M.r[i], d = q->M.i[i]; y.r[i] = a * c - b * d; y.i[i] = a * d + b * c; } return; }
    int no = q->nout; static float xa[4096], xb[4096]; static const float *rr[4096], *ri[4096];
    for (int t = 0; t < m; t++) { xa[t] = x.r[idx[t]]; xb[t] = x.i[idx[t]]; rr[t] = q->M.r + (size_t)idx[t] * no; ri[t] = q->M.i + (size_t)idx[t] * no; }
    int jb = 0;
    for (; jb + 32 <= no; jb += 32) {                           /* 32 outputs at a time; eight running sums stay in registers */
        __m512 r1 = _mm512_setzero_ps(), r2 = r1, i1 = r1, i2 = r1, s1 = r1, s2 = r1, j1 = r1, j2 = r1;
        for (int t = 0; t < m; t++) { __m512 va = _mm512_set1_ps(xa[t]), vb = _mm512_set1_ps(xb[t]);
            __m512 mr = _mm512_loadu_ps(rr[t] + jb), mi = _mm512_loadu_ps(ri[t] + jb), nr = _mm512_loadu_ps(rr[t] + jb + 16), ni = _mm512_loadu_ps(ri[t] + jb + 16);
            r1 = _mm512_fmadd_ps(va, mr, r1); r2 = _mm512_fnmadd_ps(vb, mi, r2); i1 = _mm512_fmadd_ps(va, mi, i1); i2 = _mm512_fmadd_ps(vb, mr, i2);
            s1 = _mm512_fmadd_ps(va, nr, s1); s2 = _mm512_fnmadd_ps(vb, ni, s2); j1 = _mm512_fmadd_ps(va, ni, j1); j2 = _mm512_fmadd_ps(vb, nr, j2); }
        _mm512_storeu_ps(y.r + jb, _mm512_add_ps(r1, r2)); _mm512_storeu_ps(y.i + jb, _mm512_add_ps(i1, i2));
        _mm512_storeu_ps(y.r + jb + 16, _mm512_add_ps(s1, s2)); _mm512_storeu_ps(y.i + jb + 16, _mm512_add_ps(j1, j2)); }
    for (; jb < no; jb += 16) {
        __m512 r1 = _mm512_setzero_ps(), r2 = r1, i1 = r1, i2 = r1;
        for (int t = 0; t < m; t++) { __m512 va = _mm512_set1_ps(xa[t]), vb = _mm512_set1_ps(xb[t]), mr = _mm512_loadu_ps(rr[t] + jb), mi = _mm512_loadu_ps(ri[t] + jb);
            r1 = _mm512_fmadd_ps(va, mr, r1); r2 = _mm512_fnmadd_ps(vb, mi, r2); i1 = _mm512_fmadd_ps(va, mi, i1); i2 = _mm512_fmadd_ps(vb, mr, i2); }
        _mm512_storeu_ps(y.r + jb, _mm512_add_ps(r1, r2)); _mm512_storeu_ps(y.i + jb, _mm512_add_ps(i1, i2)); } }
static Cx e, ta, tb, x, c, na, nb, nc, wide, h, d1, d3, pre, f, z; static float *gin, *g;
static void scratch(void) {
    e = cx(K); ta = cx(K); tb = cx(K); x = cx(N); c = cx(N); na = cx(N); nb = cx(N); nc = cx(N); wide = cx(2 * N);
    h = cx(K); d1 = cx(K); d3 = cx(K); pre = cx(K); f = cx(K); z = cx(K); gin = fl(2 * N); g = fl(2 * N);
}
static void sound(Cx acc, Cx C, Cx rot, int sym, int p) {            /* add one symbol's wave, turned by its slot's phase */
    const float *cr = C.r + (size_t)sym * K, *ci = C.i + (size_t)sym * K, *rr = rot.r + (size_t)p * K, *ri = rot.i + (size_t)p * K;
    for (int k = 0; k < K; k++) { acc.r[k] += cr[k] * rr[k] - ci[k] * ri[k]; acc.i[k] += cr[k] * ri[k] + ci[k] * rr[k]; }
}

/* hear one word: build its wave from its letters, pluck the strings, leave the context wave in h */
static void hear(const int* w, int len) {
    memset(e.r, 0, K * 4); memset(e.i, 0, K * 4);
    for (int p = 0; p < len; p++) sound(e, Cin, rin, w[p], p);
    norm(e, K); MV(e, chA, ta, K, K); MV(e, chB, tb, K, K); mul(ta, tb, K); norm(ta, K); add(e, ta, K); norm(e, K);
    if (XF) xf_step(e, h); else { mv(e, &up, x); norm(x, N);
    for (int l = 0; l < L; l++) {
        Layer* y = ly + l;
        if (SEL) {                                                    /* the word decides how each string fades and turns */
            if (y->Gm.four) { mv(x, &y->Gm, na); memcpy(g, na.r, N * 4); memcpy(g + N, na.i, N * 4);
                if (GCONJ) { for (int k = 0; k < N; k++) { nb.r[k] = x.r[k]; nb.i[k] = -x.i[k]; } mv(nb, &y->Gc, nc);
                    for (int k = 0; k < N; k++) { g[k] += nc.r[k] + y->gbias[k]; g[N + k] += nc.i[k] + y->gbias[N + k]; } } }
            else {
                for (int k = 0; k < N; k++) { gin[2 * k] = x.r[k]; gin[2 * k + 1] = x.i[k]; }
                if (GRANK) { float wst[256];                          /* steering through a narrow waist */
                    for (int o = 0; o < GRANK; o++) { const float* row = y->G + (size_t)o * 2 * N; float s = y->Gb[o]; for (int k = 0; k < 2 * N; k++) s += row[k] * gin[k]; wst[o] = s; }
                    for (int o = 0; o < 2 * N; o++) { const float* row = y->G2 + (size_t)o * GRANK; float s = y->Gb2[o]; for (int k = 0; k < GRANK; k++) s += row[k] * wst[k]; g[o] = s; } }
                else if (QINT) { QLin* q = qfind(y->G); if (!q) { RMat m = { y->G, 2 * N }; q = qlin_new(2 * N, 2 * N, rmat_w, &m); qtab[nq].key = y->G; qtab[nq++].q = q; }
                    qlin_apply(q, gin, g); for (int o = 0; o < 2 * N; o++) g[o] += y->Gb[o]; }
                else for (int o = 0; o < 2 * N; o++) { const float* row = y->G + (size_t)o * 2 * N; float s = y->Gb[o]; for (int k = 0; k < 2 * N; k++) s += row[k] * gin[k]; g[o] = s; }
            }
            { float *lr = y->lam.r, *li = y->lam.i; const float *dc = y->decay, *fq = y->freq; static float t1[4096], t2[4096];
              /* separate plain loops so the compiler can do 16 strings per instruction with its vector exp, cos and sin */
              for (int k = 0; k < N; k++) t1[k] = expf(-(dc[k] + g[k]));
              for (int k = 0; k < N; k++) t2[k] = fq[k] + g[N + k];
              for (int k = 0; k < N; k++) lr[k] = cosf(t2[k]);
              for (int k = 0; k < N; k++) li[k] = sinf(t2[k]);
              for (int k = 0; k < N; k++) { float r = 1.0f / (1.0f + t1[k]); lr[k] *= r; li[k] *= r; } }
        }
        for (int k = 0; k < N; k++) {                                 /* every string turns, fades, and is plucked */
            float r = y->st.r[k] * y->lam.r[k] - y->st.i[k] * y->lam.i[k] + x.r[k], i = y->st.r[k] * y->lam.i[k] + y->st.i[k] * y->lam.r[k] + x.i[k];
            y->st.r[k] = r; y->st.i[k] = i; c.r[k] = r; c.i[k] = i;
        }
        norm(c, N); int mc = 0, mx_ = 0; if (TOPK) { mc = active(c, N, act_c); mx_ = active(x, N, act_x); smv(c, act_c, mc, &y->A, na); smv(x, act_x, mx_, &y->B, nb); smv(c, act_c, mc, &y->C, nc); }
        else { mv(c, &y->A, na); mv(x, &y->B, nb); mv(c, &y->C, nc); }
        mul(na, nb, N); norm(na, N); add(x, na, N); add(x, nc, N);
        if (RICH) {                                                   /* the ringing strings bound with themselves, then a gated mixing step */
            if (TOPK) { smv(c, act_c, mc, &y->A2, na); smv(c, act_c, mc, &y->B2, nb); } else { mv(c, &y->A2, na); mv(c, &y->B2, nb); }
            mul(na, nb, N); norm(na, N); add(x, na, N); norm(x, N);
            if (TOPK) { int mo = active(x, N, act_o); smv(x, act_o, mo, &y->W1, wide); } else mv(x, &y->W1, wide);
            for (int k = 0; k < 2 * N; k++) { float a = sqrtf(wide.r[k] * wide.r[k] + wide.i[k] * wide.i[k] + 1e-8f), s = a + y->gb[k]; s = s > 0 ? s / a : 0; wide.r[k] *= s; wide.i[k] *= s; }
            if (STATS) { for (int k = 0; k < 2 * N; k++) { st_all++; if (wide.r[k] == 0 && wide.i[k] == 0) st_zero++; } for (int k = 0; k < N; k++) { float a = sqrtf(c.r[k] * c.r[k] + c.i[k] * c.i[k]); st_c++; if (a < 0.25f) st_cq++; } }
            if (TOPK) { int mw = active(wide, 2 * N, act_w); smv(wide, act_w, mw, &y->W2, na); add(x, na, N); }
            else if (SPARSE && !QINT && !y->W2.four && !y->W2.turn) {          /* only the channels the gate let through do any work */
                const float *Mr = y->W2.M.r, *Mi = y->W2.M.i; memset(na.r, 0, N * 4); memset(na.i, 0, N * 4);
                for (int i = 0; i < 2 * N; i++) { float a = wide.r[i], b = wide.i[i]; if (a == 0 && b == 0) continue; const float *mr = Mr + (size_t)i * N, *mi = Mi + (size_t)i * N;
                    for (int j = 0; j < N; j++) { na.r[j] += a * mr[j] - b * mi[j]; na.i[j] += a * mi[j] + b * mr[j]; } }
                add(x, na, N); }
            else { mv(wide, &y->W2, na); add(x, na, N); }
        }
        norm(x, N);
    }
    mv(x, &down, h); }
    norm(h, K); MV(h, D1, d1, K, K); MV(h, D3, d3, K, K);
    memset(pre.r, 0, K * 4); memset(pre.i, 0, K * 4);
}
/* scores for the symbols allowed in slot p, given the symbols already chosen (their chord is in pre) */
static void slot_scores(int p, float* out) {
    cpy(ta, pre, K); norm(ta, K); MV(ta, D2, f, K, K);
    for (int k = 0; k < K; k++) {
        float fr = f.r[k] + slotw.r[(size_t)p * K + k], fi = f.i[k] + slotw.i[(size_t)p * K + k];
        z.r[k] = d1.r[k] * fr - d1.i[k] * fi + d3.r[k]; z.i[k] = d1.r[k] * fi + d1.i[k] * fr + d3.i[k];
    }
    norm(z, K);
    for (int j = 0; j < DEC - 1; j++) { MV(z, dA[j], ta, K, K); MV(z, dB[j], tb, K, K); mul(ta, tb, K); norm(ta, K); add(z, ta, K); norm(z, K); }
    float sc = temp / sqrtf((float)K);
    for (int a = base[p]; a < base[p] + size[p]; a++) {
        const float *cr = Cout.r + (size_t)a * K, *ci = Cout.i + (size_t)a * K; float s = 0;
        for (int k = 0; k < K; k++) s += z.r[k] * cr[k] + z.i[k] * ci[k];
        out[a - base[p]] = s * sc + wbias[a];
    }
}
/* ---- memory as knowledge ----
   The context wave is turned into a short fingerprint (the signs of a few fixed random sums of its channels) and used as an
   address into a table of which word came next when the strings last rang like that, filled from the training text.
   Several tables with different fingerprints are averaged. At run time this costs a few sums and memory look-ups per word. */
#define MT 4
static int MNB = 24; static float* mproj; static double MLAM = 0;
typedef struct { uint32_t nk, np, *keys, *start, *words, *counts, *tot, *lead; } MTab; static MTab mtab[MT]; static int mem_on = 0;
static void mem_init(void) { mproj = fl((size_t)MT * 32 * 2 * K); unsigned s = 12345; for (size_t i = 0; i < (size_t)MT * 32 * 2 * K; i++) { s = s * 1664525u + 1013904223u; mproj[i] = (s >> 8) / 8388608.0f - 1.0f; } }
static void fingerprint(Cx hw, uint32_t* key) {
    for (int t = 0; t < MT; t++) { uint32_t k = 0;
        for (int b = 0; b < MNB; b++) { const float* p = mproj + ((size_t)t * 32 + b) * 2 * K; float d = 0; for (int c = 0; c < K; c++) d += p[c] * hw.r[c] + p[K + c] * hw.i[c]; if (d > 0) k |= 1u << b; }
        key[t] = k; } }
static void mem_load(const char* path) {
    FILE* q = fopen(path, "rb"); if (!q) { perror(path); exit(1); } int hd[2]; if (fread(hd, 4, 2, q) != 2 || hd[0] != MT) { fprintf(stderr, "bad table file\n"); exit(1); } MNB = hd[1];
    for (int t = 0; t < MT; t++) { MTab* m = mtab + t; if (fread(&m->nk, 4, 1, q) != 1 || fread(&m->np, 4, 1, q) != 1) exit(1);
        m->keys = malloc((size_t)m->nk * 4); m->start = malloc(((size_t)m->nk + 1) * 4); m->words = malloc((size_t)m->np * 4); m->counts = malloc((size_t)m->np * 4);
        if (fread(m->keys, 4, m->nk, q) != m->nk || fread(m->start, 4, (size_t)m->nk + 1, q) != (size_t)m->nk + 1 || fread(m->words, 4, m->np, q) != m->np || fread(m->counts, 4, m->np, q) != m->np) exit(1);
        /* two small aids so a look-up touches very little memory: how often each address was seen in all, and where the
           addresses that share their leading 16 bits begin */
        m->tot = malloc((size_t)m->nk * 4); for (uint32_t k = 0; k < m->nk; k++) { uint32_t t2 = 0; for (uint32_t i = m->start[k]; i < m->start[k + 1]; i++) t2 += m->counts[i]; m->tot[k] = t2; }
        int sh = MNB > 16 ? MNB - 16 : 0; m->lead = malloc(65537 * 4); uint32_t k = 0; for (uint32_t p = 0; p <= 65536; p++) { while (k < m->nk && (m->keys[k] >> sh) < p) k++; m->lead[p] = k; } }
    fclose(q); mem_on = 1; }
/* the share of times `word` came next at this address, averaged over the tables */
/* What the tables say about `word` at this address, and how much to trust it. Each table gives the share of times the word
   came next there; a table that has seen the address n times is trusted n / (n + MEMC), so a spot seen once counts for little
   and a spot seen hundreds of times counts fully. Returns the trust-weighted share; *trust gets the average trust (0 to 1). */
static double MEMC = 0;
static double mem_prob(const uint32_t* key, uint32_t word, double* trust) {
    double p = 0, wsum = 0; int sh = MNB > 16 ? MNB - 16 : 0;
    for (int t = 0; t < MT; t++) { MTab* m = mtab + t; uint32_t pre = key[t] >> sh; long lo = m->lead[pre], hi = (long)m->lead[pre + 1] - 1, at = -1;
        while (lo <= hi) { long md = (lo + hi) / 2; if (m->keys[md] == key[t]) { at = md; break; } if (m->keys[md] < key[t]) lo = md + 1; else hi = md - 1; }
        if (at < 0) continue; unsigned long got = 0;
        lo = m->start[at]; hi = (long)m->start[at + 1] - 1; while (lo <= hi) { long md = (lo + hi) / 2; if (m->words[md] == word) { got = m->counts[md]; break; } if (m->words[md] < word) lo = md + 1; else hi = md - 1; }
        double n = (double)m->tot[at], w = MEMC > 0 ? n / (n + MEMC) : 1.0; p += w * (double)got / n; wsum += w; }
    if (MEMC > 0) { *trust = wsum / MT; return wsum > 0 ? p / wsum : 0; }
    *trust = 1.0; return p / MT; }
/* ---- a second kind of address: the exact last few words ----
   The wave fingerprint says "the strings ring roughly like this", which follows the whole passage. These tables are addressed
   by exactly which words came last (1, 2 and 3 of them), which is sharper but only knows the immediate past. Each is trusted
   by how often its address was seen: share * n / (n + GC). They are applied after the wave tables, longest history last. */
#define NG 3
static MTab gtab[NG]; static int gram_on = 0; static double GLAM[NG] = {0.3, 0.5, 0.6}, GC = 4;
static uint32_t mix2(uint32_t a, uint32_t b) { return (a * 0x9E3779B1u) ^ (b * 0x85EBCA77u); }
static uint32_t mix3(uint32_t a, uint32_t b, uint32_t c) { return (mix2(a, b) * 0xC2B2AE3Du) ^ (c * 0x27D4EB2Fu); }
static void tab_read(MTab* m, FILE* q, int sh) {
    if (fread(&m->nk, 4, 1, q) != 1 || fread(&m->np, 4, 1, q) != 1) exit(1);
    m->keys = malloc((size_t)m->nk * 4); m->start = malloc(((size_t)m->nk + 1) * 4); m->words = malloc((size_t)m->np * 4); m->counts = malloc((size_t)m->np * 4);
    if (fread(m->keys, 4, m->nk, q) != m->nk || fread(m->start, 4, (size_t)m->nk + 1, q) != (size_t)m->nk + 1 || fread(m->words, 4, m->np, q) != m->np || fread(m->counts, 4, m->np, q) != m->np) exit(1);
    m->tot = malloc((size_t)m->nk * 4); for (uint32_t k = 0; k < m->nk; k++) { uint32_t t2 = 0; for (uint32_t i = m->start[k]; i < m->start[k + 1]; i++) t2 += m->counts[i]; m->tot[k] = t2; }
    m->lead = malloc(65537 * 4); uint32_t k = 0; for (uint32_t p = 0; p <= 65536; p++) { while (k < m->nk && (m->keys[k] >> sh) < p) k++; m->lead[p] = k; } }
/* -> how often `word` followed this address; *n gets how often the address was seen at all */
static unsigned long tab_look(const MTab* m, uint32_t key, int sh, uint32_t word, unsigned long* n) {
    uint32_t pre = key >> sh; long lo = m->lead[pre], hi = (long)m->lead[pre + 1] - 1, at = -1; *n = 0;
    while (lo <= hi) { long md = (lo + hi) / 2; if (m->keys[md] == key) { at = md; break; } if (m->keys[md] < key) lo = md + 1; else hi = md - 1; }
    if (at < 0) return 0; *n = m->tot[at]; lo = m->start[at]; hi = (long)m->start[at + 1] - 1;
    while (lo <= hi) { long md = (lo + hi) / 2; if (m->words[md] == word) return m->counts[md]; if (m->words[md] < word) lo = md + 1; else hi = md - 1; }
    return 0; }
static void gram_load(const char* path) {
    FILE* q = fopen(path, "rb"); if (!q) { perror(path); exit(1); } int ng; if (fread(&ng, 4, 1, q) != 1 || ng != NG) { fprintf(stderr, "bad word-history table file\n"); exit(1); }
    for (int g = 0; g < NG; g++) tab_read(gtab + g, q, 16);
    fclose(q); gram_on = 1;
    if (getenv("GLAM")) sscanf(getenv("GLAM"), "%lf,%lf,%lf", GLAM, GLAM + 1, GLAM + 2); if (getenv("GC")) GC = atof(getenv("GC")); }
/* ---- notes: learning by reading ----
   While the engine reads, it can write what it sees into a small table held in memory, addressed the same way as the
   last-words tables. From the next word on, those notes are consulted like any other memory. Nothing is trained: reading a
   page once is enough for its names and phrases to be expected when they come up again. */
#define NSLOT (1u << 22)
static struct { uint64_t key; uint32_t cnt; }* notes; static int LEARN = 0; static double NLAM[NG] = {0.2, 0.4, 0.6}, NC = 1;
static uint64_t nkey(int g, uint32_t a, uint32_t w) { uint64_t k = ((uint64_t)a << 32 | w) * 0x9E3779B97F4A7C15ull + (uint64_t)(g + 1) * 0xC2B2AE3D27D4EB4Full; k ^= k >> 29; return k | 1; }
static uint32_t* nslot(uint64_t k, int make) { uint32_t i = (uint32_t)(k >> 20) & (NSLOT - 1);
    for (;;) { if (notes[i].key == k) return &notes[i].cnt; if (!notes[i].key) { if (!make) return NULL; notes[i].key = k; return &notes[i].cnt; } i = (i + 1) & (NSLOT - 1); } }
static void note_add(int g, uint32_t a, uint32_t w) { (*nslot(nkey(g, a, w), 1))++; (*nslot(nkey(g, a, 0xFFFFFFFFu), 1))++; }
static unsigned long note_get(int g, uint32_t a, uint32_t w, unsigned long* n) { uint32_t* t = nslot(nkey(g, a, 0xFFFFFFFFu), 0); if (!t) { *n = 0; return 0; } *n = *t; uint32_t* c = nslot(nkey(g, a, w), 0); return c ? *c : 0; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

static char* lets; static int* off; static int nlet;
static void load_letters(const char* model) {
    char p[2048]; snprintf(p, sizeof p, "%s.letters", model); FILE* q = fopen(p, "rb"); if (!q) { perror(p); exit(1); }
    lets = calloc(1, 8192); size_t m = fread(lets, 1, 8191, q); fclose(q); off = malloc(4096 * sizeof(int));
    for (size_t i = 0; i < m; i++) if ((lets[i] & 0xC0) != 0x80) off[nlet++] = (int)i;
    off[nlet] = (int)m;
}
static int spell(const char* word, int* w) {
    if (!strcmp(word, "<unk>")) { w[0] = UNK; return 1; }
    if (!strcmp(word, "<eos>")) { w[0] = EOS; return 1; }
    int n = 0; size_t L0 = strlen(word);
    for (size_t i = 0; i < L0 && n < Pin - 1;) {
        size_t j = i + 1; while (j < L0 && (word[j] & 0xC0) == 0x80) j++;
        int id = UNK; for (int a = 0; a < nlet; a++) if ((size_t)(off[a + 1] - off[a]) == j - i && !memcmp(lets + off[a], word + i, j - i)) { id = a + 3; break; }
        w[n++] = id; i = j;
    }
    return n;
}
static float sample(float* sc, int n, float tmp, unsigned* s, int* pick) {   /* returns the cost in nats of the pick at temperature 1 */
    float mx = sc[0]; for (int a = 1; a < n; a++) if (sc[a] > mx) mx = sc[a];
    float z1 = 0, zt = 0; static float pr[4096];
    for (int a = 0; a < n; a++) { z1 += expf(sc[a] - mx); pr[a] = expf((sc[a] - mx) / tmp); zt += pr[a]; }
    *s = *s * 1664525u + 1013904223u; float u = (*s >> 8) / 16777216.0f * zt; int c0 = n - 1;
    for (int a = 0; a < n; a++) { u -= pr[a]; if (u <= 0) { c0 = a; break; } }
    *pick = c0; return mx + logf(z1) - sc[c0];
}

int main(int argc, char** argv) {
    if (argc < 3) { fprintf(stderr, "usage: waveengine model.bin check words.bin out.bin | eval words.bin [N] | gen N temperature seed word word ... | bench N\n"); return 2; }
    QINT = getenv("QINT") != NULL; STATS = getenv("STATS") != NULL; SPARSE = getenv("SPARSE") != NULL; load(argv[1]); scratch(); float* sc = malloc(4096 * 4); int w[64];
    if (!strcmp(argv[2], "check")) {      /* words.bin: count, then per word: length, letters, and (code mode) its code symbols */
        FILE* q = fopen(argv[3], "rb"); FILE* o = fopen(argv[4], "wb"); int n; if (fread(&n, 4, 1, q) != 1) return 1;
        int (*ws)[64] = malloc((size_t)n * sizeof *ws); int (*cs)[64] = malloc((size_t)n * sizeof *cs); int* ln = malloc(n * sizeof(int));
        for (int t = 0; t < n; t++) { if (fread(ln + t, 4, 1, q) != 1 || fread(ws[t], 4, ln[t], q) != (size_t)ln[t]) return 1; if (KIND && fread(cs[t], 4, Pout, q) != (size_t)Pout) return 1; }
        for (int t = 0; t + 1 < n; t++) {
            hear(ws[t], ln[t]); float nats = 0; int steps = KIND ? Pout : ln[t + 1] + 1;
            for (int p = 0; p < steps; p++) {
                slot_scores(p, sc); int tgt = KIND ? cs[t + 1][p] : (p < ln[t + 1] ? ws[t + 1][p] : END);
                float mx = sc[0]; for (int a = 1; a < size[p]; a++) if (sc[a] > mx) mx = sc[a];
                float zs = 0; for (int a = 0; a < size[p]; a++) zs += expf(sc[a] - mx);
                nats += mx + logf(zs) - sc[tgt - base[p]]; if (KIND || tgt != END) sound(pre, Cout, rout, tgt, p);
            }
            fwrite(&nats, 4, 1, o);
        }
        fclose(q); fclose(o); return 0;
    }
    if (!strcmp(argv[2], "memdump")) {    /* memdump words.bin out.bin [bits]: read a text straight through; write each word's fingerprints and the word that followed */
        if (argc > 5) MNB = atoi(argv[5]); mem_init();
        FILE* q = fopen(argv[3], "rb"); FILE* o = fopen(argv[4], "wb"); int n; if (fread(&n, 4, 1, q) != 1) return 1;
        int wl, ww[64], cc[64]; uint32_t rec[MT + 1]; double t0 = now();
        if (fread(&wl, 4, 1, q) != 1 || fread(ww, 4, wl, q) != (size_t)wl || fread(cc, 4, Pout, q) != (size_t)Pout) return 1;
        for (int t = 0; t + 1 < n; t++) {
            hear(ww, wl); fingerprint(h, rec);
            if (fread(&wl, 4, 1, q) != 1 || fread(ww, 4, wl, q) != (size_t)wl || fread(cc, 4, Pout, q) != (size_t)Pout) return 1;
            uint32_t code = 0; for (int p = 0; p < Pout; p++) code = code * size[p] + (cc[p] - base[p]); rec[MT] = code; fwrite(rec, 4, MT + 1, o);
        }
        fclose(o); fprintf(stderr, "%d words in %.0fs\n", n - 1, now() - t0); return 0;
    }
    if (!strcmp(argv[2], "eval")) {       /* eval words.bin [reset-every-N | stride]: read a long text straight through and score every next word */
        FILE* q = fopen(argv[3], "rb"); int n; if (fread(&n, 4, 1, q) != 1) return 1; int opt = argc > 4 ? atoi(argv[4]) : 0;
        int (*ws)[64] = malloc((size_t)n * sizeof *ws); int (*cs)[64] = malloc((size_t)n * sizeof *cs); int* ln = malloc(n * sizeof(int));
        for (int t = 0; t < n; t++) { if (fread(ln + t, 4, 1, q) != 1 || fread(ws[t], 4, ln[t], q) != (size_t)ln[t]) return 1; if (fread(cs[t], 4, Pout, q) != (size_t)Pout) return 1; }
        if (XF) XSTRIDE = opt; double tot = 0, t0 = now(); uint32_t mk[MT];
        if (getenv("GRAM")) gram_load(getenv("GRAM"));
        unsigned char* marks = NULL;      /* MARKS=file: one byte per word: 1 = score it, 2 = write it into the notes, 4 = a new article starts (notes are wiped) */
        if (getenv("MARKS")) { FILE* mf = fopen(getenv("MARKS"), "rb"); marks = malloc(n); if (!mf || fread(marks, 1, n, mf) != (size_t)n) { fprintf(stderr, "bad marks file\n"); exit(1); } fclose(mf);
            LEARN = getenv("LEARN") ? atoi(getenv("LEARN")) : 0; notes = calloc(NSLOT, sizeof *notes);
            if (getenv("NLAM")) sscanf(getenv("NLAM"), "%lf,%lf,%lf", NLAM, NLAM + 1, NLAM + 2); if (getenv("NC")) NC = atof(getenv("NC")); }
        long FROM = getenv("FROM") ? atol(getenv("FROM")) : 0, TO = getenv("TO") ? atol(getenv("TO")) : n; long scored = 0; uint32_t c1 = 0, c2 = 0, c3 = 0;
        if (getenv("MEM")) { mem_load(getenv("MEM")); mem_init(); MLAM = getenv("MEMLAM") ? atof(getenv("MEMLAM")) : 0.3; MEMC = getenv("MEMC") ? atof(getenv("MEMC")) : 0; }
        t0 = now();      /* loading the table is not part of the reading time */
        for (int t = 0; t + 1 < n; t++) {
            if (!XF && opt > 0 && t % opt == 0) for (int l = 0; l < L; l++) { memset(ly[l].st.r, 0, N * 4); memset(ly[l].st.i, 0, N * 4); }   /* strings start from silence */
            hear(ws[t], ln[t]); double wn = 0; uint32_t code = 0; if (mem_on) fingerprint(h, mk);
            c3 = c2; c2 = c1; c1 = 0; for (int p = 0; p < Pout; p++) c1 = c1 * size[p] + (cs[t][p] - base[p]);      /* the word just heard */
            for (int p = 0; p < Pout; p++) {
                slot_scores(p, sc); int tgt = cs[t + 1][p]; code = code * size[p] + (tgt - base[p]);
                float mx = sc[0]; for (int a = 1; a < size[p]; a++) if (sc[a] > mx) mx = sc[a];
                float zs = 0; for (int a = 0; a < size[p]; a++) zs += expf(sc[a] - mx);
                wn += mx + logf(zs) - sc[tgt - base[p]]; sound(pre, Cout, rout, tgt, p);
            }
            if (mem_on) { double tr, pt = mem_prob(mk, code, &tr), lam = MLAM * tr; wn = -log((1 - lam) * exp(-wn) + lam * pt); }      /* blend the model's answer with the table's */
            uint32_t gk[NG] = { c1, mix2(c1, c2), mix3(c1, c2, c3) };
            if (marks && (marks[t + 1] & 4)) memset(notes, 0, NSLOT * sizeof *notes);
            if (gram_on) { double pm = exp(-wn);
                for (int g = 0; g < NG; g++) { if (t < g) break; unsigned long nn, got = tab_look(gtab + g, gk[g], 16, code, &nn); if (!nn) continue;
                    double lam = GLAM[g] * (double)nn / ((double)nn + GC); pm = (1 - lam) * pm + lam * (double)got / (double)nn; }
                wn = -log(pm); }
            if (LEARN) { double pm = exp(-wn);                                   /* the notes taken so far, longest history last */
                for (int g = 0; g < NG; g++) { if (t < g) break; unsigned long nn, got = note_get(g, gk[g], code, &nn); if (!nn) continue;
                    double lam = NLAM[g] * (double)nn / ((double)nn + NC); pm = (1 - lam) * pm + lam * (double)got / (double)nn; }
                wn = -log(pm); }
            if (LEARN && marks && (marks[t + 1] & 2)) for (int g = 0; g < NG && g <= t; g++) note_add(g, gk[g], code);      /* write down what was just read */
            if (t >= FROM && t < TO && (!marks || (marks[t + 1] & 1))) { tot += wn; scored++; }
        }
        double dt = now() - t0, bits = tot / (scored ? scored : 1) / log(2.0);
        if (STATS && st_all) printf("gated channels silent: %.1f%%   ringing strings below a quarter of average strength: %.1f%%\n", 100.0 * st_zero / st_all, 100.0 * st_cq / st_c);
        printf("%ld words: %.3f bits per word, %.1f choices per word, %.0f words per second\n", scored, bits, pow(2.0, bits), (n - 1) / dt);
        return 0;
    }
    int gen = !strcmp(argv[2], "gen"); long n = atol(argv[3]); float tmp = gen && argc > 4 ? atof(argv[4]) : 0.8f; unsigned s = gen && argc > 5 ? atoi(argv[5]) : 1;
    load_letters(argv[1]); int len = 1; w[0] = EOS;
    if (gen) for (int a = 6; a < argc; a++) { len = spell(argv[a], w); printf("%s ", argv[a]); if (a + 1 < argc) hear(w, len); }
    double t0 = now(); long choices = 0; double nats = 0;
    for (long i = 0; i < n; i++) {
        hear(w, len); const char* word = "<unk>";
        if (KIND) {                                                   /* walk the next word's code: one small choice per slot */
            long code = 0; int c0;
            for (int p = 0; p < Pout; p++) { slot_scores(p, sc); nats += sample(sc, size[p], tmp, &s, &c0); choices++; code = code * size[p] + c0; sound(pre, Cout, rout, base[p] + c0, p); }
            if (word_of[code]) word = word_of[code];
            len = spell(word, w);
        } else {                                                      /* letter mode: spell the next word, one slot per letter */
            len = 0; int c0;
            for (int p = 0; p < Pout - 1; p++) {
                slot_scores(p, sc); nats += sample(sc, Aout, tmp, &s, &c0); choices++;
                if (c0 == END) break;
                w[len++] = c0; sound(pre, Cout, rout, c0, p);
                if (c0 == UNK || c0 == EOS) break;
            }
            if (!len) { w[0] = UNK; len = 1; }
        }
        if (gen) {
            if (KIND) { if (!strcmp(word, "<eos>")) fputc('\n', stdout); else printf("%s ", word); }
            else if (w[0] == UNK) fputs("<unk> ", stdout); else if (w[0] == EOS) fputc('\n', stdout);
            else { for (int p = 0; p < len; p++) fwrite(lets + off[w[p] - 3], 1, off[w[p] - 2] - off[w[p] - 3], stdout); fputc(' ', stdout); }
        }
    }
    double dt = now() - t0;
    fprintf(stderr, "\n%ld words (%ld slot choices) in %.3fs = %.0f words/s, %.1f microseconds per word\n", n, choices, dt, n / dt, dt / n * 1e6);
    return 0;
}
