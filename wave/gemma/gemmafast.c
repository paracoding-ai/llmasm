/* Gemma 3 run as waves, built for speed on an ordinary processor. Same model and same wave form of attention as
   gemmawave.c (which stays the exact reference); this file is the fast engine.

   What makes it fast:
   1. Every matrix is held as bytes (one scale per output row) and multiplied 64 byte pairs per instruction.
   2. The stored key waves are bytes too, so a phase match against one stored word is four instructions.
   3. Only the stored words that ring are mixed in: a head's match strengths are worked out for every stored word,
      but values are only read for the words whose share is at least THETA (0 = all of them, exact).
   4. Several streams of text go through the model in the same pass (STREAMS=n). The cost of a pass is mostly the
      time to pull the weights through the processor's memory; with n streams that is paid once, not n times.
   5. Large pages for the weights, so the processor spends less time looking up where memory is.

   Usage: gemmafast model.gw eval tokens.bin              bits per token and tokens per second (every stream reads the same text)
          gemmafast model.gw gen prompt.bin N out.bin     hear the prompt, then write N more tokens per stream
   HOT=n ORDER=vocab_order.npy scores only the n commonest words (same quality on text like the text the ranking was made
   from; words outside the set cannot be written).
   ROOTS=g270.roots [ROOTM=256]: the vocabulary step from one-byte codes (vocab_roots.py), the best ROOTM words then scored
   exactly. In eval this is a check mode (timed, then compared with scoring every word); gen uses it alone.
   Environment: STREAMS=1|2|4|8|16|32|48|64  THREADS=n (default 2)  THETA=share  TEMP=t (0 = always the likeliest word)  SEED=n  KEYF=1 (keys as floats)
   NOAMX=1 keeps to the ordinary byte instruction when several streams are run.
   Build: gcc -O3 -march=native -mamx-tile -mamx-int8 -ffast-math -fopenmp -w -o gemmafast gemmafast.c -lm
*/
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <immintrin.h>
#include <stdint.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#define MAXB 64
typedef struct { int nout, nin; int8_t* q; float *wsc, *corr, *f; int32_t* ic; } Mat;
typedef struct { int global; float *inw, *qn, *kn, *postw, *prew, *ffw, *rate; Mat Mqkv, Mo, Mgu, Md; } Layer;
typedef struct { int8_t *kq, *vq; float *ksc, *kcorr, *kf, *val, *vsc; } Store;        /* one stream's stored words in one layer: key waves (bytes), their scales, and what each word offers */
typedef struct { float* sc; uint8_t *qu, *qt, *whi, *wlo, *ta, *tb; int32_t *chi, *clo; int* lid; float* lvl; long kept, seen; char pad[64]; } Scratch;
static int L, D, H, HD, FF, V, WIN, HC, B = 1, MAXT = 4096, KEYF = 0, NT = 2;
#define SCW (MAXT + 64)
#define WW (MAXT + 128)
static int VALF = 0;      /* VALF=1: mix the stored values as floats, word by word (exact; also the path THETA uses) */
static float THETA = 0, TEMP = 0;
static int XF = 0, BLOCK = 0; static int QLEV = 127, CLIPQ = 0;      /* QBITS=b: round weights to b bits instead of 8 (a test of what fewer bits would cost); CLIPQ=n: try n scales per row and keep the best */
static Layer* ly; static Store* st; static Scratch* th; static float *emb, *finw; static Mat Memb; static FILE* F;
static int HOT = 0, NV, *hotid, *tokpos;      /* HOT=n ORDER=file: score only the n commonest words (ranking from vocab_hot.py); NV: rows scored; row <-> word maps */
static float *X, *HB, *QKV, *ATT, *AB, *GU, *MB, *LG, *cs, *sn, inv[MAXB]; static uint8_t *xq, *xl; static int PREC = 1;       /* PREC=0: incoming numbers as single bytes (a little faster, a little less exact) */

static void* big(size_t bytes) { size_t n = (bytes + (2u << 20) - 1) & ~((size_t)(2u << 20) - 1); void* p = aligned_alloc(2u << 20, n); if (!p) { fprintf(stderr, "out of memory\n"); exit(1); } madvise(p, n, MADV_HUGEPAGE); return p; }
static float* fl(size_t n) { float* p = aligned_alloc(64, ((n * 4 + 63) / 64) * 64); if (!p) { fprintf(stderr, "out of memory\n"); exit(1); } memset(p, 0, n * 4); return p; }
static void rdto(float* p, size_t n) { if (fread(p, 4, n, F) != n) { fprintf(stderr, "model file too short\n"); exit(1); } }
static float* rd(size_t n) { float* p = fl(n); rdto(p, n); return p; }
static void pages(void) { FILE* f = fopen("/proc/self/smaps_rollup", "r"); char ln[256]; if (!f) return; while (fgets(ln, 256, f)) if (!strncmp(ln, "AnonHugePages", 13) || !strncmp(ln, "Rss:", 4)) fputs(ln, stderr); fclose(f); }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* e to the x, 16 at a time */
static inline __m512 exp512(__m512 x) {
    x = _mm512_max_ps(_mm512_min_ps(x, _mm512_set1_ps(87.0f)), _mm512_set1_ps(-87.0f));
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504089f)), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693145751953125f), x); r = _mm512_fnmadd_ps(n, _mm512_set1_ps(1.42860682030941723212e-6f), r);
    __m512 p = _mm512_set1_ps(1.0f / 720); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 120)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 24)); p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f / 6));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5f)); p = _mm512_fmadd_ps(p, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    return _mm512_scalef_ps(p, n); }
static inline float dotf(const float* a, const float* b, int n) { __m512 s0 = _mm512_setzero_ps(), s1 = s0; for (int i = 0; i < n; i += 32) { s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0); s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1); } return _mm512_reduce_add_ps(_mm512_add_ps(s0, s1)); }

/* a matrix as bytes: each output row rounded to 255 levels with its own scale */
static Mat mk(const float* W, int nout, int nin) {
    Mat m = { nout, nin, big((size_t)nout * nin), fl(nout), fl(nout) };
    m.ic = aligned_alloc(64, (((size_t)nout * 4 + 63) / 64) * 64);
    if (BLOCK) {       /* test only: a scale for every BLOCK numbers of a row rather than one per row; kept as floats so the cost in quality can be measured before the fast form is written */
        m.f = big((size_t)nout * nin * 4);
        #pragma omp parallel for schedule(static)
        for (size_t k = 0; k < (size_t)nout * nin / BLOCK; k++) { const float* r = W + k * BLOCK; float* d = m.f + k * BLOCK; float mx = 1e-20f; for (int i = 0; i < BLOCK; i++) { float a = fabsf(r[i]); if (a > mx) mx = a; }
            float sc = mx / (float)QLEV, isc = 1.0f / sc; for (int i = 0; i < BLOCK; i++) d[i] = floorf(r[i] * isc + 0.5f) * sc; } }
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < nout; o++) { const float* r = W + (size_t)o * nin; float mx = 1e-20f; for (int i = 0; i < nin; i++) { float a = fabsf(r[i]); if (a > mx) mx = a; }
        float sc = mx / (float)QLEV;
        if (CLIPQ) { float be = 1e30f;          /* pick the row's scale that loses least: the largest few numbers may be cut short so the many small ones are kept finer */
            for (int k = 0; k < CLIPQ; k++) { float c = mx * (1.0f - (float)k / (float)(CLIPQ + 2)) / (float)QLEV, ic = 1.0f / c, e = 0;
                for (int i = 0; i < nin; i++) { float v = floorf(r[i] * ic + 0.5f); v = v > QLEV ? QLEV : v < -QLEV ? -QLEV : v; float d = r[i] - v * c; e += d * d; }
                if (e < be) { be = e; sc = c; } } }
        float isc = 1.0f / sc; long sum = 0; int8_t* qr = m.q + (size_t)o * nin; for (int i = 0; i < nin; i++) { int v = (int)floorf(r[i] * isc + 0.5f); v = v > QLEV ? QLEV : v < -QLEV ? -QLEV : v; qr[i] = (int8_t)v; sum += v; }
        m.wsc[o] = sc; m.corr[o] = 128.0f * (float)sum; m.ic[o] = (int32_t)(128 * sum); }
    return m; }
/* Y = W x for NB streams at once. Each row of W is pulled through the processor once and multiplied into every stream. */
#define ROWS(NB, U) static void rows##NB(const Mat* m, float* Y, int ys) { const int n = m->nin; \
    _Pragma("omp parallel for schedule(static) if ((long)m->nout * n > 100000)") \
    for (int o = 0; o < m->nout; o++) { const int8_t* w = m->q + (size_t)o * n; __m512i acc[NB][U]; \
        for (int b = 0; b < NB; b++) for (int k = 0; k < U; k++) acc[b][k] = _mm512_setzero_si512(); \
        for (int i = 0; i < n; i += 64 * U) for (int k = 0; k < U; k++) { __m512i wv = _mm512_load_si512((const void*)(w + i + 64 * k)); \
            for (int b = 0; b < NB; b++) acc[b][k] = _mm512_dpbusd_epi32(acc[b][k], _mm512_load_si512((const void*)(xq + (size_t)b * n + i + 64 * k)), wv); } \
        float cw = m->corr[o], ws = m->wsc[o]; \
        for (int b = 0; b < NB; b++) { __m512i t = acc[b][0]; for (int k = 1; k < U; k++) t = _mm512_add_epi32(t, acc[b][k]); Y[(size_t)b * ys + o] = ((float)_mm512_reduce_add_epi32(t) - cw) * ws * inv[b]; } } }
ROWS(1, 2) ROWS(2, 2) ROWS(4, 2) ROWS(8, 2) ROWS(16, 1)
/* the same with the incoming numbers held to 16 bits, as a high byte and a low byte: each row is still pulled through once, and multiplied into both */
#define ROWSP(NB) static void rowsp##NB(const Mat* m, float* Y, int ys) { const int n = m->nin; \
    _Pragma("omp parallel for schedule(static) if ((long)m->nout * n > 100000)") \
    for (int o = 0; o < m->nout; o++) { const int8_t* w = m->q + (size_t)o * n; __m512i ah[NB], al[NB]; \
        for (int b = 0; b < NB; b++) ah[b] = al[b] = _mm512_setzero_si512(); \
        for (int i = 0; i < n; i += 64) { __m512i wv = _mm512_load_si512((const void*)(w + i)); \
            for (int b = 0; b < NB; b++) { ah[b] = _mm512_dpbusd_epi32(ah[b], _mm512_load_si512((const void*)(xq + (size_t)b * n + i)), wv); al[b] = _mm512_dpbusd_epi32(al[b], _mm512_load_si512((const void*)(xl + (size_t)b * n + i)), wv); } } \
        double cw = m->corr[o]; float ws = m->wsc[o]; \
        for (int b = 0; b < NB; b++) Y[(size_t)b * ys + o] = (float)(256.0 * ((double)_mm512_reduce_add_epi32(ah[b]) - cw) + (double)_mm512_reduce_add_epi32(al[b])) * ws * inv[b]; } }
ROWSP(1) ROWSP(2) ROWSP(4) ROWSP(8) ROWSP(16)
/* round each stream's incoming numbers to bytes: one byte each, or a high and a low byte (16 bits) */
static void quant(const float* Xin, int xs, int n, int prec) {
    #pragma omp parallel for schedule(static) if (B >= 8)
    for (int b = 0; b < B; b++) { const float* x = Xin + (size_t)b * xs; float mx = 1e-20f; for (int i = 0; i < n; i++) { float a = fabsf(x[i]); if (a > mx) mx = a; }
        uint8_t *dh = xq + (size_t)b * n, *dl = xl + (size_t)b * n;
        if (prec) { float sc = 32767.0f / mx; inv[b] = 1.0f / sc; for (int i = 0; i < n; i++) { int v = (int)(x[i] * sc + 32768.5f); dh[i] = (uint8_t)(v >> 8); dl[i] = (uint8_t)(v & 255); } }
        else { float sc = 127.0f / mx; inv[b] = 1.0f / sc; for (int i = 0; i < n; i++) dh[i] = (uint8_t)(int)(x[i] * sc + 128.5f); } } }

/* The matrix unit of the processor (AMX). One instruction multiplies a block of 16 weight rows x 64 bytes into 16 streams
   x 64 bytes: 16,384 byte products, against 64 for the ordinary byte instruction. With several streams the weights are
   still pulled through memory once per pass, and this is what multiplies them into every stream at little extra cost.
   The streams' bytes are laid out the way the instruction wants them: for each run of 64 inputs, 16 rows of 4 bytes per stream. */
static int AMX = 0, AMXOK = 0; static uint8_t *xth, *xtl; static float* TT;      /* AMXOK: the system lets us use the matrix unit; AMX: used for the matrices (several streams) */
typedef struct { uint8_t palette, start, rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((aligned(64))) TileCfg; static TileCfg tcfg;
static int PFD = 0;       /* how many blocks of 16 rows ahead the weights are asked for */
/* turn a 16 x 16 block of 32-bit values on its side */
static inline void tr16(__m512i* r) { __m512i t[16];
    for (int i = 0; i < 8; i++) { t[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]); t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]); }
    for (int i = 0; i < 4; i++) { r[4 * i] = _mm512_unpacklo_epi64(t[4 * i], t[4 * i + 2]); r[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i], t[4 * i + 2]); r[4 * i + 2] = _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]); r[4 * i + 3] = _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]); }
    for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) { t[8 * i + j] = _mm512_shuffle_i32x4(r[8 * i + j], r[8 * i + 4 + j], 0x88); t[8 * i + 4 + j] = _mm512_shuffle_i32x4(r[8 * i + j], r[8 * i + 4 + j], 0xdd); }
    for (int j = 0; j < 8; j++) { r[j] = _mm512_shuffle_i32x4(t[j], t[8 + j], 0x88); r[8 + j] = _mm512_shuffle_i32x4(t[j], t[8 + j], 0xdd); } }
static void arrange(const uint8_t* src, uint8_t* dst, int n) {         /* streams are laid out 16 at a time; group g starts at dst + g * n * 16 */
    for (int g = 0; g * 16 < B; g++) for (int c = 0; c < n / 64; c++) { __m512i r[16]; for (int j = 0; j < 16; j++) r[j] = g * 16 + j < B ? _mm512_load_si512((const void*)(src + (size_t)(g * 16 + j) * n + 64 * c)) : _mm512_setzero_si512();
        tr16(r); for (int k = 0; k < 16; k++) _mm512_store_si512((void*)(dst + (size_t)g * n * 16 + (size_t)c * 1024 + 64 * k), r[k]); } }
/* two blocks of 16 rows at a time, so that the processor always has independent sums to work on */
#define TILES(prec, xh, xl_) { _tile_zero(2); _tile_zero(5); if (prec) { _tile_zero(6); _tile_zero(7); } \
    for (int c = 0; c < nc; c++) { _tile_loadd(0, w + 64 * c, n); _tile_loadd(3, w + (size_t)16 * n + 64 * c, n); _tile_loadd(1, (xh) + 1024 * c, 64); _tile_dpbsud(2, 0, 1); _tile_dpbsud(5, 3, 1); \
        if (prec) { _tile_loadd(4, (xl_) + 1024 * c, 64); _tile_dpbsud(6, 0, 4); _tile_dpbsud(7, 3, 4); } } \
    _tile_stored(2, ch, 64); _tile_stored(5, ch + 256, 64); if (prec) { _tile_stored(6, cl, 64); _tile_stored(7, cl + 256, 64); } }
#define ROWV(r) ({ __m512 v = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_load_si512((const void*)(ch + 16 * (r))), _mm512_set1_epi32(m->ic[o + (r)]))); \
    if (prec) v = _mm512_fmadd_ps(v, _mm512_set1_ps(256.0f), _mm512_cvtepi32_ps(_mm512_load_si512((const void*)(cl + 16 * (r))))); \
    _mm512_mul_ps(v, _mm512_mul_ps(_mm512_set1_ps(m->wsc[o + (r)]), invv)); })
static void amx_rows(const Mat* m, int prec, float* Y, int ys) {
    const int n = m->nin, nc = n / 64, G = (B + 15) / 16;
    #pragma omp parallel
    { _tile_loadconfig(&tcfg); int32_t ch[512] __attribute__((aligned(64))), cl[512] __attribute__((aligned(64)));
      #pragma omp for schedule(static)
      for (int o = 0; o < m->nout; o += 32) { const int8_t* w = m->q + (size_t)o * n;
          for (int gs = 0; gs < G; gs++) { __m512 invv = _mm512_loadu_ps(inv + 16 * gs); int nb = B - 16 * gs < 16 ? B - 16 * gs : 16; TILES(prec, xth + (size_t)gs * n * 16, xtl + (size_t)gs * n * 16)
              for (int g = 0; g < 32; g += 16) { __m512i vv[16]; for (int r = 0; r < 16; r++) vv[r] = _mm512_castps_si512(ROWV(g + r));
                  tr16(vv); for (int b2 = 0; b2 < nb; b2++) _mm512_storeu_ps(Y + (size_t)(16 * gs + b2) * ys + o + g, _mm512_castsi512_ps(vv[b2])); } } }
      _tile_release(); } }
static void apply(const Mat* m, const float* Xin, int xs, float* Y, int ys) {
    int n = m->nin;
    if (XF) {          /* test only: the incoming numbers at full precision against the byte weights, to see which side the rounding loss comes from */
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < m->nout; o++) { const int8_t* w = m->q + (size_t)o * n; for (int b = 0; b < B; b++) { const float* x = Xin + (size_t)b * xs; __m512 s = _mm512_setzero_ps();
            if (m->f) { Y[(size_t)b * ys + o] = dotf(m->f + (size_t)o * n, x, n); continue; }
            for (int i = 0; i < n; i += 16) s = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_load_si128((const void*)(w + i)))), _mm512_loadu_ps(x + i), s);
            Y[(size_t)b * ys + o] = _mm512_reduce_add_ps(s) * m->wsc[o]; } }
        return; }
    quant(Xin, xs, n, PREC);
    if (AMX && B > 1) { arrange(xq, xth, n); if (PREC) arrange(xl, xtl, n); amx_rows(m, PREC, Y, ys); return; }
    if (PREC) switch (B) { case 1: rowsp1(m, Y, ys); break; case 2: rowsp2(m, Y, ys); break; case 4: rowsp4(m, Y, ys); break; case 8: rowsp8(m, Y, ys); break; default: rowsp16(m, Y, ys); }
    else switch (B) { case 1: rows1(m, Y, ys); break; case 2: rows2(m, Y, ys); break; case 4: rows4(m, Y, ys); break; case 8: rows8(m, Y, ys); break; default: rows16(m, Y, ys); } }
static void rms(const float* x, const float* w, float* y, int n) { float s = 0; for (int i = 0; i < n; i++) s += x[i] * x[i]; s = 1.0f / sqrtf(s / n + 1e-6f); for (int i = 0; i < n; i++) y[i] = x[i] * s * w[i]; }

static void load(const char* path) {
    F = fopen(path, "rb"); if (!F) { perror(path); exit(1); } int h[8]; if (fread(h, 4, 8, F) != 8 || h[0] != 0x47574156) { fprintf(stderr, "not a model file\n"); exit(1); }
    L = h[1]; D = h[2]; H = h[3]; HD = h[4]; FF = h[5]; V = h[6]; WIN = h[7]; HC = HD / 2; ly = calloc(L, sizeof(Layer));
    for (int l = 0; l < L; l++) if (fread(&ly[l].global, 4, 1, F) != 1) exit(1);
    emb = big((size_t)V * D * 4); rdto(emb, (size_t)V * D); NV = V;
    if (HOT) {         /* the hot set: the commonest words, moved together so that only they are read when scoring */
        FILE* of = fopen(getenv("ORDER") ? getenv("ORDER") : "vocab_order.npy", "rb"); unsigned char hd[10]; if (!of || fread(hd, 1, 10, of) != 10) { fprintf(stderr, "HOT needs ORDER=ranking file (vocab_hot.py writes it)\n"); exit(1); }
        fseek(of, 10 + hd[8] + 256 * hd[9], SEEK_SET); NV = HOT & ~31; hotid = malloc(NV * 4); tokpos = malloc(V * 4); for (int i = 0; i < V; i++) tokpos[i] = -1;
        float* tmp = big((size_t)NV * D * 4); int k = 0, id;
        while (k < NV && fread(&id, 4, 1, of) == 1) if (id >= 0 && id < V) { hotid[k] = id; tokpos[id] = k; memcpy(tmp + (size_t)k * D, emb + (size_t)id * D, D * 4); k++; }
        fclose(of); if (k < NV) { fprintf(stderr, "ranking file too short\n"); exit(1); } Memb = mk(tmp, NV, D); free(tmp); }
    else Memb = mk(emb, V, D);
    float* t = fl((size_t)2 * FF * D);
    for (int l = 0; l < L; l++) { Layer* y = ly + l;
        y->inw = rd(D); rdto(t, (size_t)(H + 2) * HD * D); y->Mqkv = mk(t, (H + 2) * HD, D); rdto(t, (size_t)D * H * HD); y->Mo = mk(t, D, H * HD); y->qn = rd(HD); y->kn = rd(HD);
        y->postw = rd(D); y->prew = rd(D); rdto(t, (size_t)2 * FF * D); y->Mgu = mk(t, 2 * FF, D); rdto(t, (size_t)D * FF); y->Md = mk(t, D, FF); y->ffw = rd(D);
        y->rate = fl(HC); double base = y->global ? 1000000.0 : 10000.0; for (int c = 0; c < HC; c++) y->rate[c] = (float)pow(base, -2.0 * c / HD); }
    finw = rd(D); fclose(F); free(t);
    st = calloc((size_t)B * L, sizeof(Store));
    int needf = !(AMXOK && HD == 256 && !KEYF && !VALF && THETA <= 0);       /* the float copy of the stored values is only kept when something will read it */
    for (int i = 0; i < B * L; i++) { st[i].kq = aligned_alloc(64, (size_t)(MAXT + 16) * HD); memset(st[i].kq, 0, (size_t)(MAXT + 16) * HD); st[i].ksc = fl(MAXT + 16); st[i].kcorr = fl(MAXT + 16); st[i].val = needf ? fl((size_t)MAXT * HD) : NULL; st[i].vq = aligned_alloc(64, (size_t)(MAXT + 64) * HD); memset(st[i].vq, 0, (size_t)(MAXT + 64) * HD); st[i].vsc = fl(MAXT + 16); if (KEYF) st[i].kf = fl((size_t)MAXT * HD); }
    th = calloc(NT, sizeof(Scratch)); for (int i = 0; i < NT; i++) { th[i].sc = fl((size_t)H * SCW); th[i].qu = aligned_alloc(64, 16 * 256); th[i].qt = aligned_alloc(64, 4096); th[i].whi = aligned_alloc(64, (size_t)H * WW); th[i].wlo = aligned_alloc(64, (size_t)H * WW); th[i].ta = aligned_alloc(64, 1024); th[i].tb = aligned_alloc(64, 1024); memset(th[i].ta, 0, 1024); memset(th[i].tb, 0, 1024); th[i].chi = aligned_alloc(64, 16384); th[i].clo = aligned_alloc(64, 16384); }
    if (HD != 256 || 2 * H > 16) AMXOK = AMX = 0;
    X = fl((size_t)B * D); HB = fl((size_t)B * D); QKV = fl((size_t)B * (H + 2) * HD); ATT = fl((size_t)B * H * HD); AB = fl((size_t)B * D); GU = fl((size_t)B * 2 * FF); MB = fl((size_t)B * D); LG = AMX ? NULL : big((size_t)B * V * 4);
    cs = fl(2 * HC); sn = fl(2 * HC); xq = aligned_alloc(64, MAXB * 2048); xl = aligned_alloc(64, MAXB * 2048); }

/* turn scores into shares: sc[j] = e^(score - best score); returns their total */
static float soft(float* sc, int n) {
    float mx = -1e30f; for (int j = 0; j < n; j++) if (sc[j] > mx) mx = sc[j];
    __m512 zv = _mm512_setzero_ps(), mv = _mm512_set1_ps(mx);
    for (int j = 0; j < n; j += 16) { __mmask16 km = n - j >= 16 ? 0xFFFF : (__mmask16)((1u << (n - j)) - 1); __m512 e = exp512(_mm512_sub_ps(_mm512_maskz_loadu_ps(km, sc + j), mv)); _mm512_mask_storeu_ps(sc + j, km, e); zv = _mm512_add_ps(zv, _mm512_maskz_mov_ps(km, e)); }
    return _mm512_reduce_add_ps(zv); }
/* one head's phase match against every stored key wave of its stream, turned into shares: sc[j] = e^(score - best score); returns their total */
static float scan(const Layer* y, const Store* s, float* qh, int from, int n, float* sc, uint8_t* qu) {
    float qw[512] __attribute__((aligned(64))), scale = 1.0f / sqrtf((float)HD); rms(qh, y->qn, qh, HD);
    for (int c = 0; c < HC; c++) { float re = qh[c], im = qh[c + HC]; qw[c] = re * cs[c] - im * sn[c]; qw[c + HC] = im * cs[c] + re * sn[c]; }
    if (KEYF) for (int j = 0; j < n; j++) sc[j] = dotf(qw, s->kf + (size_t)(from + j) * HD, HD) * scale;
    else { float mx = 1e-20f; for (int c = 0; c < HD; c++) { float a = fabsf(qw[c]); if (a > mx) mx = a; }
        float qs = 127.0f / mx, fac = scale / qs; for (int c = 0; c < HD; c++) qu[c] = (uint8_t)(int)(qw[c] * qs + 128.5f);
        __m512i q0 = _mm512_load_si512((const void*)qu), q1 = _mm512_load_si512((const void*)(qu + 64)), q2 = _mm512_load_si512((const void*)(qu + 128)), q3 = _mm512_load_si512((const void*)(qu + 192));
        const int8_t* k = s->kq + (size_t)from * HD; const float *kc = s->kcorr + from, *ks = s->ksc + from;
        for (int j = 0; j < n; j++, k += 256) { __m512i a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q0, _mm512_load_si512((const void*)k)); __m512i a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q1, _mm512_load_si512((const void*)(k + 64)));
            a0 = _mm512_dpbusd_epi32(a0, q2, _mm512_load_si512((const void*)(k + 128))); a1 = _mm512_dpbusd_epi32(a1, q3, _mm512_load_si512((const void*)(k + 192)));
            sc[j] = ((float)_mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1)) - kc[j]) * ks[j] * fac; } }
    return soft(sc, n); }
/* the same for all the heads of one stream at once, with the matrix unit: 16 stored words against every head per instruction */
static void scan_amx(const Layer* y, const Store* s, float* q4, int from, int n, Scratch* w, float* zs) {
    float qw[512] __attribute__((aligned(64))), scale = 1.0f / sqrtf((float)HD), fac[16]; int32_t ch[512] __attribute__((aligned(64)));
    for (int hd = 0; hd < H; hd++) { float* qh = q4 + hd * HD; uint8_t* qu = w->qu + hd * 256; rms(qh, y->qn, qh, HD); float mx = 1e-20f;
        for (int c = 0; c < HC; c++) { float re = qh[c], im = qh[c + HC]; qw[c] = re * cs[c] - im * sn[c]; qw[c + HC] = im * cs[c] + re * sn[c]; }
        for (int c = 0; c < HD; c++) { float a = fabsf(qw[c]); if (a > mx) mx = a; }
        float qs = 127.0f / mx; fac[hd] = scale / qs; for (int c = 0; c < HD; c++) qu[c] = (uint8_t)(int)(qw[c] * qs + 128.5f); }
    for (int c = 0; c < 4; c++) { __m512i r[16]; for (int j = 0; j < 16; j++) r[j] = j < H ? _mm512_load_si512((const void*)(w->qu + j * 256 + 64 * c)) : _mm512_setzero_si512();
        tr16(r); for (int k = 0; k < 16; k++) _mm512_store_si512((void*)(w->qt + c * 1024 + 64 * k), r[k]); }
    _tile_loadconfig(&tcfg); const int8_t* k = s->kq + (size_t)from * HD; const float *kc = s->kcorr + from, *ks = s->ksc + from;
    for (int j = 0; j < n; j += 16, k += 16 * 256) {
        _tile_zero(2); _tile_zero(3); _tile_loadd(0, k, 256); _tile_loadd(1, w->qt, 64); _tile_dpbsud(2, 0, 1); _tile_loadd(4, k + 64, 256); _tile_loadd(5, w->qt + 1024, 64); _tile_dpbsud(3, 4, 5);
        _tile_loadd(0, k + 128, 256); _tile_loadd(1, w->qt + 2048, 64); _tile_dpbsud(2, 0, 1); _tile_loadd(4, k + 192, 256); _tile_loadd(5, w->qt + 3072, 64); _tile_dpbsud(3, 4, 5);
        _tile_stored(2, ch, 64); _tile_stored(3, ch + 256, 64); __m512i r[16]; for (int i = 0; i < 16; i++) r[i] = _mm512_add_epi32(_mm512_load_si512((const void*)(ch + 16 * i)), _mm512_load_si512((const void*)(ch + 256 + 16 * i))); tr16(r);
        __m512 kcv = _mm512_loadu_ps(kc + j), ksv = _mm512_loadu_ps(ks + j);
        for (int hd = 0; hd < H; hd++) _mm512_storeu_ps(w->sc + (size_t)hd * SCW + j, _mm512_mul_ps(_mm512_mul_ps(_mm512_sub_ps(_mm512_cvtepi32_ps(r[hd]), kcv), ksv), _mm512_set1_ps(fac[hd]))); }
    _tile_release();
    for (int hd = 0; hd < H; hd++) zs[hd] = soft(w->sc + (size_t)hd * SCW, n); }
/* add to one head's output what the ringing words j0..j1 offer; returns how many rang */
static inline int mixin(const float* p, const float* vb, int j0, int j1, float cut, float* oh, float* kept) {
    __m512 o[16]; for (int c = 0; c < 16; c++) o[c] = _mm512_loadu_ps(oh + 16 * c); int nk = 0; float kp = 0;
    for (int j = j0; j < j1; j++) if (p[j] >= cut) { __m512 wv = _mm512_set1_ps(p[j]); const float* vj = vb + (size_t)j * HD; kp += p[j]; nk++; for (int c = 0; c < 16; c++) o[c] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(vj + 16 * c), o[c]); }
    for (int c = 0; c < 16; c++) _mm512_storeu_ps(oh + 16 * c, o[c]); *kept += kp; return nk; }
/* Mixing with the matrix unit. Each head's shares (times each word's scale) are held to 16 bits as a high and a low
   byte; the stored values are bytes. One instruction then mixes 64 stored words into 16 numbers of every head's output. */
static void mix_amx(const Store* s, Scratch* w, int from, int n, const float* zs, float* ob) {
    int base = from & ~63, off = from - base, nt = (off + n + 63) / 64; float mh[16]; const float* vs = s->vsc + from;
    for (int hd = 0; hd < H; hd++) { const float* p = w->sc + (size_t)hd * SCW; uint8_t *hi = w->whi + (size_t)hd * WW, *lo = w->wlo + (size_t)hd * WW; __m512 mv = _mm512_setzero_ps();
        for (int j = 0; j < n; j += 16) { __mmask16 km = n - j >= 16 ? 0xFFFF : (__mmask16)((1u << (n - j)) - 1); mv = _mm512_max_ps(mv, _mm512_mul_ps(_mm512_maskz_loadu_ps(km, p + j), _mm512_maskz_loadu_ps(km, vs + j))); }
        float M = _mm512_reduce_max_ps(mv); mh[hd] = M; __m512 kv = _mm512_set1_ps(65535.0f / M); memset(hi, 0, (size_t)nt * 64); memset(lo, 0, (size_t)nt * 64);
        for (int j = 0; j < n; j += 16) { __mmask16 km = n - j >= 16 ? 0xFFFF : (__mmask16)((1u << (n - j)) - 1);
            __m512i u = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_mul_ps(_mm512_maskz_loadu_ps(km, p + j), _mm512_maskz_loadu_ps(km, vs + j)), kv));
            _mm_mask_storeu_epi8(hi + off + j, km, _mm512_cvtepi32_epi8(_mm512_srli_epi32(u, 8))); _mm_mask_storeu_epi8(lo + off + j, km, _mm512_cvtepi32_epi8(_mm512_and_si512(u, _mm512_set1_epi32(255)))); } }
    /* the high bytes of every head's shares sit in the first rows of the block and the low bytes in the next rows, so one instruction does both */
    _tile_loadconfig(&tcfg); memset(w->chi, 0, 16384);
    for (int t = 0; t < nt; t++) { for (int hd = 0; hd < H; hd++) { memcpy(w->ta + hd * 64, w->whi + (size_t)hd * WW + 64 * t, 64); memcpy(w->ta + (H + hd) * 64, w->wlo + (size_t)hd * WW + 64 * t, 64); }
        _tile_loadd(0, w->ta, 64); const int8_t* v = s->vq + (size_t)(base + 64 * t) * HD;
        for (int e = 0; e < 16; e += 2) { _tile_loadd(2, v + 64 * e, 1024); _tile_loadd(3, w->chi + 256 * e, 64); _tile_dpbusd(3, 0, 2); _tile_stored(3, w->chi + 256 * e, 64);
            _tile_loadd(4, v + 64 * e + 64, 1024); _tile_loadd(5, w->chi + 256 * e + 256, 64); _tile_dpbusd(5, 0, 4); _tile_stored(5, w->chi + 256 * e + 256, 64); } }
    _tile_release();
    for (int hd = 0; hd < H; hd++) { __m512 f = _mm512_set1_ps(mh[hd] / 65535.0f / zs[hd]);
        for (int e = 0; e < 16; e++) _mm512_storeu_ps(ob + hd * HD + 16 * e, _mm512_mul_ps(f, _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512((const void*)(w->chi + 256 * e + 16 * hd))), _mm512_set1_ps(256.0f), _mm512_cvtepi32_ps(_mm512_load_si512((const void*)(w->chi + 256 * e + 16 * (H + hd))))))); } }
/* one stream's attention in one layer: match every head against the stored key waves, then mix in what the ringing words offer */
static void attend(const Layer* y, int l, int b, int from, int n, int QS) { Store* s = st + (size_t)b * L + l; Scratch* w = th + omp_get_thread_num(); float cut[16], kept[16], zs[16]; float* ob = ATT + (size_t)b * H * HD; memset(ob, 0, (size_t)H * HD * 4); int nk = 0;
            if (AMXOK && !KEYF) scan_amx(y, s, QKV + (size_t)b * QS, from, n, w, zs); else for (int hd = 0; hd < H; hd++) zs[hd] = scan(y, s, QKV + (size_t)b * QS + hd * HD, from, n, w->sc + (size_t)hd * SCW, w->qu);
            if (AMXOK && !KEYF && !VALF && THETA <= 0) { mix_amx(s, w, from, n, zs, ob); w->kept += (long)n * H; w->seen += (long)n * H; return; }
            for (int hd = 0; hd < H; hd++) { cut[hd] = THETA * zs[hd]; kept[hd] = 0; }
            if (B == 1) {          /* a single stream: one core per head */
                #pragma omp parallel for schedule(static) reduction(+:nk)
                for (int hd = 0; hd < H; hd++) nk += mixin(w->sc + (size_t)hd * SCW, s->val + (size_t)from * HD, 0, n, cut[hd], ob + hd * HD, kept + hd); }
            else for (int j0 = 0; j0 < n; j0 += 32) { int j1 = j0 + 32 < n ? j0 + 32 : n; for (int hd = 0; hd < H; hd++) nk += mixin(w->sc + (size_t)hd * SCW, s->val + (size_t)from * HD, j0, j1, cut[hd], ob + hd * HD, kept + hd); }
            for (int hd = 0; hd < H; hd++) { float ik = 1.0f / kept[hd]; float* oh = ob + hd * HD; for (int c = 0; c < HD; c++) oh[c] *= ik; }
            w->kept += nk; w->seen += (long)n * H; }
/* every stream hears one token at position pos; leaves each stream's final state in X */
static double tmat, tatt, tvoc;
static void hear(const int* tok, int pos) {
    float es = sqrtf((float)D); double t0 = now();
    for (int b = 0; b < B; b++) { const float* e = emb + (size_t)tok[b] * D; float* x = X + (size_t)b * D; for (int i = 0; i < D; i++) x[i] = e[i] * es; }
    int QS = (H + 2) * HD;
    for (int l = 0; l < L; l++) { Layer* y = ly + l;
        #pragma omp parallel for schedule(static) if (B >= 8)
        for (int b = 0; b < B; b++) rms(X + (size_t)b * D, y->inw, HB + (size_t)b * D, D);
        apply(&y->Mqkv, HB, D, QKV, QS); double t1 = now(); tmat += t1 - t0;
        for (int c = 0; c < HC; c++) { float ph = (float)pos * y->rate[c]; cs[c] = cosf(ph); sn[c] = sinf(ph); }      /* the phase every oscillator has reached at this word */
        /* each stream stores its key: a bank of oscillators frozen at the phase it arrives with, kept as bytes */
        #pragma omp parallel for schedule(static) if (B >= 8)
        for (int b = 0; b < B; b++) { Store* s = st + (size_t)b * L + l; float* kk = QKV + (size_t)b * QS + H * HD; float kw[512]; rms(kk, y->kn, kk, HD);
            float mx = 1e-20f; for (int c = 0; c < HC; c++) { float re = kk[c], im = kk[c + HC]; kw[c] = re * cs[c] - im * sn[c]; kw[c + HC] = im * cs[c] + re * sn[c]; }
            for (int c = 0; c < HD; c++) { float a = fabsf(kw[c]); if (a > mx) mx = a; }
            float sc = mx / 127.0f, isc = 1.0f / sc; long sum = 0; int8_t* kq = s->kq + (size_t)pos * HD; for (int c = 0; c < HD; c++) { int v = (int)floorf(kw[c] * isc + 0.5f); kq[c] = (int8_t)v; sum += v; }
            s->ksc[pos] = sc; s->kcorr[pos] = 128.0f * (float)sum; if (KEYF) memcpy(s->kf + (size_t)pos * HD, kw, HD * 4);
            if (s->val) memcpy(s->val + (size_t)pos * HD, kk + HD, HD * 4);
            /* what the word offers, as bytes too, laid out four words side by side for the matrix unit */
            { const float* v = kk + HD; float vm = 1e-20f; for (int c = 0; c < HD; c++) { float a = fabsf(v[c]); if (a > vm) vm = a; }
              float vs = vm / 127.0f, ivs = 1.0f / vs; int8_t* d = s->vq + (size_t)(pos >> 2) * 4 * HD + (pos & 3); for (int c = 0; c < HD; c++) d[4 * c] = (int8_t)(int)floorf(v[c] * ivs + 0.5f); s->vsc[pos] = vs; } }
        int from = (!y->global && pos >= WIN) ? pos - WIN + 1 : 0, n = pos - from + 1;
        if (B == 1) attend(y, l, 0, from, n, QS);
        else {          /* several streams: one core per stream */
            #pragma omp parallel for schedule(static)
            for (int b = 0; b < B; b++) attend(y, l, b, from, n, QS); }
        double t2 = now(); tatt += t2 - t1;
        apply(&y->Mo, ATT, H * HD, AB, D);
        #pragma omp parallel for schedule(static) if (B >= 8)
        for (int b = 0; b < B; b++) { float *a = AB + (size_t)b * D, *x = X + (size_t)b * D; rms(a, y->postw, a, D); for (int i = 0; i < D; i++) x[i] += a[i]; rms(x, y->prew, HB + (size_t)b * D, D); }
        /* the mixing block: two projections of the stream, one gated, multiplied together, projected back */
        apply(&y->Mgu, HB, D, GU, 2 * FF);
        #pragma omp parallel for schedule(static) if (B >= 8)
        for (int b = 0; b < B; b++) { float *g = GU + (size_t)b * 2 * FF, *u = g + FF;
            for (int i = 0; i < FF; i += 16) { __m512 t = _mm512_loadu_ps(g + i); __m512 in = _mm512_mul_ps(_mm512_set1_ps(2 * 0.7978845608f), _mm512_fmadd_ps(_mm512_set1_ps(0.044715f), _mm512_mul_ps(t, _mm512_mul_ps(t, t)), t));
                __m512 tanh1 = _mm512_sub_ps(_mm512_set1_ps(2.0f), _mm512_div_ps(_mm512_set1_ps(2.0f), _mm512_add_ps(exp512(in), _mm512_set1_ps(1.0f))));      /* 1 + tanh */
                _mm512_storeu_ps(g + i, _mm512_mul_ps(_mm512_mul_ps(_mm512_set1_ps(0.5f), _mm512_mul_ps(t, tanh1)), _mm512_loadu_ps(u + i))); } }
        apply(&y->Md, GU, 2 * FF, MB, D);
        #pragma omp parallel for schedule(static) if (B >= 8)
        for (int b = 0; b < B; b++) { float *m = MB + (size_t)b * D, *x = X + (size_t)b * D; rms(m, y->ffw, m, D); for (int i = 0; i < D; i++) x[i] += m[i]; }
        t0 = now(); tmat += t0 - t2; }
    for (int b = 0; b < B; b++) rms(X + (size_t)b * D, finw, X + (size_t)b * D, D); }

/* Score every word of the vocabulary for every stream. top[b] is the likeliest word, lmx[b] its score, lz[b] the log
   of the total over all words. With the matrix unit the scores are never written out: the largest, the total and the
   likely candidates are picked up as the rows go by. */
static int top[MAXB]; static float lmx[MAXB]; static double lz[MAXB];
static int VPREC = 0, NOZ = 0, vprec;      /* VPREC: 1 = 16-bit incoming numbers for the vocabulary step too (default: single bytes there, which costs 0.2%); NOZ: skip the total, when only the likeliest words are wanted */
#define CAP 4096
static int *cid, cn[MAXB]; static float* cvl;
static float word(int b, int id) {          /* one word's score for one stream */
    if (HOT) { id = tokpos[id]; if (id < 0) return -1e30f; }          /* a word outside the hot set */
    if (!(AMX && B > 1)) return LG[(size_t)b * NV + id];
    const int8_t* w = Memb.q + (size_t)id * D; const uint8_t *hi = xq + (size_t)b * D, *lo = xl + (size_t)b * D; long a = 0, l = 0;
    for (int i = 0; i < D; i++) { a += (long)w[i] * hi[i]; if (vprec) l += (long)w[i] * lo[i]; }
    a -= Memb.ic[id]; return (vprec ? (float)(256.0 * (double)a + (double)l) : (float)a) * Memb.wsc[id] * inv[b]; }
static void vocab_amx(int prec) {
    const Mat* m = &Memb; const int n = D, nc = n / 64, G = (B + 15) / 16; float cutw = 5.0f * TEMP;
    float gm[MAXB]; int gi[MAXB]; double gz[MAXB]; for (int b = 0; b < MAXB; b++) { gm[b] = -1e30f; gi[b] = 0; gz[b] = 0; cn[b] = 0; }
    #pragma omp parallel
    { _tile_loadconfig(&tcfg); int32_t ch[512] __attribute__((aligned(64))), cl[512] __attribute__((aligned(64))); Scratch* sw = th + omp_get_thread_num(); int* lid = sw->lid; float* lvl = sw->lvl;
      __m512 mxv[4], zacc[4]; __m512i mxi[4]; double zt[MAXB] = {0}; int cnt = 0, lc[MAXB] = {0}; float tmp[16] __attribute__((aligned(64)));
      for (int g = 0; g < 4; g++) { mxv[g] = _mm512_set1_ps(-1e30f); zacc[g] = _mm512_setzero_ps(); mxi[g] = _mm512_setzero_si512(); }
      #pragma omp for schedule(static) nowait
      for (int o = 0; o < m->nout; o += 32) { const int8_t* w = m->q + (size_t)o * n;
          for (int gs = 0; gs < G; gs++) { __m512 invv = _mm512_loadu_ps(inv + 16 * gs); int nb = B - 16 * gs < 16 ? B - 16 * gs : 16; __mmask16 live = (__mmask16)((1u << nb) - 1); TILES(prec, xth + (size_t)gs * n * 16, xtl + (size_t)gs * n * 16)
              for (int r = 0; r < 32; r++) { __m512 v = ROWV(r); __mmask16 k = _mm512_cmp_ps_mask(v, mxv[gs], _CMP_GT_OQ); mxv[gs] = _mm512_mask_mov_ps(mxv[gs], k, v); mxi[gs] = _mm512_mask_mov_epi32(mxi[gs], k, _mm512_set1_epi32(o + r));
                  if (!NOZ) zacc[gs] = _mm512_add_ps(zacc[gs], exp512(v));
                  if (TEMP > 0) { __mmask16 c = _mm512_cmp_ps_mask(v, _mm512_sub_ps(mxv[gs], _mm512_set1_ps(cutw)), _CMP_GE_OQ) & live;
                      if (c) { _mm512_store_ps(tmp, v); float mt[16] __attribute__((aligned(64))); _mm512_store_ps(mt, mxv[gs]);
                          while (c) { int j0 = __builtin_ctz(c), j = 16 * gs + j0; c &= c - 1;
                              if (lc[j] == CAP) { int kk = 0; for (int i = 0; i < CAP; i++) if (lvl[j * CAP + i] >= mt[j0] - cutw) { lid[j * CAP + kk] = lid[j * CAP + i]; lvl[j * CAP + kk] = lvl[j * CAP + i]; kk++; } lc[j] = kk; }      /* full: drop the ones that have fallen out of range */
                              if (lc[j] < CAP) { lid[j * CAP + lc[j]] = o + r; lvl[j * CAP + lc[j]] = tmp[j0]; lc[j]++; } } } } } }
          if (!NOZ && ++cnt == 16) { for (int gs = 0; gs < G; gs++) { _mm512_store_ps(tmp, zacc[gs]); for (int j = 0; j < 16; j++) zt[16 * gs + j] += tmp[j]; zacc[gs] = _mm512_setzero_ps(); } cnt = 0; } }
      float mv[MAXB] __attribute__((aligned(64))); int mi[MAXB] __attribute__((aligned(64)));
      for (int gs = 0; gs < G; gs++) { _mm512_store_ps(tmp, zacc[gs]); for (int j = 0; j < 16; j++) zt[16 * gs + j] += tmp[j]; _mm512_store_ps(mv + 16 * gs, mxv[gs]); _mm512_store_si512((void*)(mi + 16 * gs), mxi[gs]); }
      #pragma omp critical
      { for (int b = 0; b < B; b++) { if (mv[b] > gm[b] || (mv[b] == gm[b] && mi[b] < gi[b])) { gm[b] = mv[b]; gi[b] = mi[b]; } gz[b] += zt[b];
            for (int i = 0; i < lc[b] && cn[b] < 2 * CAP; i++) { cid[b * 2 * CAP + cn[b]] = lid[b * CAP + i]; cvl[b * 2 * CAP + cn[b]] = lvl[b * CAP + i]; cn[b]++; } } }
      _tile_release(); }
    for (int b = 0; b < B; b++) { top[b] = gi[b]; lmx[b] = gm[b]; lz[b] = NOZ ? 0 : log(gz[b]); } }
static double in_or(double lzc, float wl, const int* c, int n, int id) { for (int i = 0; i < n; i++) if (c[i] == id) return lzc; double m = lzc > wl ? lzc : wl; return m + log(exp(lzc - m) + exp((double)wl - m)); }     /* total over the candidates, plus the true word if it was not one */
/* Roots (ROOTS=file from vocab_roots.py). Every word's row is also held as RS one-byte codes, each naming one of 256 shared
   root patterns for its group of numbers. For the current state the score of every root pattern is worked out once (RS x 256
   small sums) and rounded to bytes; a word's coarse score is then the sum of RS table look-ups, 64 words per instruction,
   reading RS bytes per word and not 640. The RM best words by coarse score are then scored exactly from their full rows. */
static int ROOTS = 0, RS, RD, RM = 256, FULLV = 0, RV; static float *rbook, *rtab; static uint8_t *rcodes, *rq8; static uint16_t* rsc; static int* rhist;
static void roots_load(const char* path) {
    FILE* f = fopen(path, "rb"); int h[3]; if (!f || fread(h, 4, 3, f) != 3 || h[2] != V || h[0] * h[1] != D) { fprintf(stderr, "ROOTS file does not fit this model\n"); exit(1); }
    RS = h[0]; RD = h[1]; rbook = fl((size_t)RS * 256 * RD); if (fread(rbook, 4, (size_t)RS * 256 * RD, f) != (size_t)RS * 256 * RD) exit(1);
    rcodes = big((size_t)V * RS); if (fread(rcodes, 1, (size_t)V * RS, f) != (size_t)V * RS) exit(1); fclose(f); RV = V;
    if (HOT) {          /* with the hot set: only the hot words' codes, in hot order */
        uint8_t* hc = big((size_t)NV * RS); for (int r = 0; r < NV; r++) { int id = hotid[r]; for (int s2 = 0; s2 < RS; s2++) hc[(size_t)(r / 64) * RS * 64 + s2 * 64 + r % 64] = rcodes[(size_t)(id / 64) * RS * 64 + s2 * 64 + id % 64]; }
        free(rcodes); rcodes = hc; RV = NV; }
    rtab = fl((size_t)RS * 256); rq8 = aligned_alloc(64, (size_t)RS * 256); rsc = aligned_alloc(64, (size_t)V * 2); rhist = malloc(65536 * 4); ROOTS = 1; }
static void roots_vocab(void) {
    quant(X, D, D, 0);
    for (int b = 0; b < B; b++) { const float* x = X + (size_t)b * D; float rng = 1e-20f, mn[512];
        for (int s = 0; s < RS; s++) { float lo = 1e30f, hi = -1e30f; const float* bk = rbook + (size_t)s * 256 * RD; for (int c = 0; c < 256; c++) { float t = 0; for (int k = 0; k < RD; k++) t += x[s * RD + k] * bk[c * RD + k]; rtab[s * 256 + c] = t; if (t < lo) lo = t; if (t > hi) hi = t; }
            mn[s] = lo; if (hi - lo > rng) rng = hi - lo; }
        float idl = 255.0f / rng; for (int s = 0; s < RS; s++) for (int c = 0; c < 256; c++) rq8[s * 256 + c] = (uint8_t)(int)((rtab[s * 256 + c] - mn[s]) * idl + 0.5f);
        #pragma omp parallel for schedule(static)
        for (int blk = 0; blk < RV / 64; blk++) { const uint8_t* cb = rcodes + (size_t)blk * RS * 64; __m512i a0 = _mm512_setzero_si512(), a1 = a0;
            for (int s = 0; s < RS; s++) { __m512i idx = _mm512_load_si512((const void*)(cb + s * 64)); const uint8_t* t = rq8 + s * 256;
                __m512i lo = _mm512_permutex2var_epi8(_mm512_load_si512((const void*)t), idx, _mm512_load_si512((const void*)(t + 64))), hi = _mm512_permutex2var_epi8(_mm512_load_si512((const void*)(t + 128)), idx, _mm512_load_si512((const void*)(t + 192)));
                __m512i r = _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), lo, hi);
                a0 = _mm512_add_epi16(a0, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(r))); a1 = _mm512_add_epi16(a1, _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(r, 1))); }
            _mm512_store_si512((void*)(rsc + (size_t)blk * 64), a0); _mm512_store_si512((void*)(rsc + (size_t)blk * 64 + 32), a1); }
        /* the coarse score that the RM-th best word reaches: halve the range 16 times, counting 32 words per instruction */
        int lo = 0, hi = 65535;
        while (lo < hi) { int mid = (lo + hi + 1) / 2; long c = 0; __m512i mv = _mm512_set1_epi16((short)mid);
            #pragma omp parallel for schedule(static) reduction(+:c)
            for (int w = 0; w < RV; w += 32) c += __builtin_popcount(_mm512_cmpge_epu16_mask(_mm512_load_si512((const void*)(rsc + w)), mv));
            if (c >= RM) lo = mid; else hi = mid - 1; }
        int cut = lo;
        const uint8_t* xb = xq + (size_t)b * D; float mx = -1e30f; int bi = 0, nc = 0; double z = 0;
        __m512i cv = _mm512_set1_epi16((short)cut);
        for (int w0 = 0; w0 < RV && nc < 2 * CAP; w0 += 32) for (unsigned km = _mm512_cmpge_epu16_mask(_mm512_load_si512((const void*)(rsc + w0)), cv); km && nc < 2 * CAP; km &= km - 1) { int w = w0 + __builtin_ctz(km); const int8_t* r = Memb.q + (size_t)w * D; __m512i a = _mm512_setzero_si512();
            for (int i = 0; i < D; i += 64) a = _mm512_dpbusd_epi32(a, _mm512_load_si512((const void*)(xb + i)), _mm512_load_si512((const void*)(r + i)));
            float l = (float)(_mm512_reduce_add_epi32(a) - Memb.ic[w]) * Memb.wsc[w] * inv[b]; cid[b * 2 * CAP + nc] = w; cvl[b * 2 * CAP + nc] = l; nc++; if (l > mx) { mx = l; bi = w; } }
        for (int i = 0; i < nc; i++) z += exp((double)(cvl[b * 2 * CAP + i] - mx));
        cn[b] = nc; top[b] = bi; lmx[b] = mx; lz[b] = (double)mx + log(z); } }
static void vocab(void) {
    double t0 = now(); vprec = VPREC;
    if (ROOTS && !FULLV) { roots_vocab(); tvoc += now() - t0; return; }
    if (AMX && B > 1) { quant(X, D, D, vprec); arrange(xq, xth, D); if (vprec) arrange(xl, xtl, D); vocab_amx(vprec); tvoc += now() - t0; return; }
    int sp = PREC; PREC = vprec; apply(&Memb, X, D, LG, NV); PREC = sp;
    for (int b = 0; b < B; b++) { const float* lg = LG + (size_t)b * NV; float mx = -1e30f; int bi = 0;
        #pragma omp parallel
        { float m = -1e30f; int mi = 0;
          #pragma omp for schedule(static) nowait
          for (int t = 0; t < NV; t++) if (lg[t] > m) { m = lg[t]; mi = t; }
          #pragma omp critical
          if (m > mx || (m == mx && mi < bi)) { mx = m; bi = mi; } }
        double z = NOZ ? 1 : 0;
        if (!NOZ)
        #pragma omp parallel for schedule(static) reduction(+:z)
        for (int t = 0; t < NV; t += 16) z += (double)_mm512_reduce_add_ps(exp512(_mm512_sub_ps(_mm512_loadu_ps(lg + t), _mm512_set1_ps(mx))));
        top[b] = bi; lmx[b] = mx; lz[b] = (double)mx + log(z); }
    tvoc += now() - t0; }

static uint64_t rng[MAXB];
static double rnd(int b) { uint64_t x = rng[b]; x ^= x << 13; x ^= x >> 7; x ^= x << 17; rng[b] = x; return (double)(x >> 11) / 9007199254740992.0; }
static int pick(int b) {         /* the next word for stream b: the likeliest, or drawn by chance among the likely ones when TEMP > 0 */
#define WORD(r) (HOT ? hotid[r] : (r))
    if (TEMP <= 0) return WORD(top[b]);
    float lo = lmx[b] - 5.0f * TEMP; double z = 0; static int cand[2 * CAP]; static double cw[2 * CAP]; int nc = 0;
    if ((AMX && B > 1) || ROOTS) { for (int i = 0; i < cn[b]; i++) if (cvl[b * 2 * CAP + i] >= lo) { cand[nc] = cid[b * 2 * CAP + i]; cw[nc] = exp((double)(cvl[b * 2 * CAP + i] - lmx[b]) / TEMP); z += cw[nc]; nc++; } }
    else { const float* lg = LG + (size_t)b * NV; for (int t = 0; t < NV && nc < 2 * CAP; t++) if (lg[t] >= lo) { cand[nc] = t; cw[nc] = exp((double)(lg[t] - lmx[b]) / TEMP); z += cw[nc]; nc++; } }
    if (!nc) return WORD(top[b]);
    double r = rnd(b) * z; for (int i = 0; i < nc; i++) { r -= cw[i]; if (r <= 0) return WORD(cand[i]); } return WORD(cand[nc - 1]); }

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: gemmafast model.gw eval tokens.bin | gen prompt.bin N out.bin\n"); return 1; }
    if (getenv("STREAMS")) B = atoi(getenv("STREAMS")); if (B != 1 && B != 2 && B != 4 && B != 8 && B != 16 && B != 32 && B != 48 && B != 64) { fprintf(stderr, "STREAMS must be 1, 2, 4, 8, 16, 32, 48 or 64\n"); return 1; }
    if (getenv("THREADS")) NT = atoi(getenv("THREADS")); omp_set_num_threads(NT); omp_set_dynamic(0);
    if (getenv("THETA")) THETA = (float)atof(getenv("THETA")); if (getenv("TEMP")) TEMP = (float)atof(getenv("TEMP")); KEYF = getenv("KEYF") != NULL; if (getenv("HOT")) HOT = atoi(getenv("HOT")); XF = getenv("XF") != NULL; if (getenv("VPREC")) VPREC = atoi(getenv("VPREC")); if (getenv("PREC")) PREC = atoi(getenv("PREC")); if (getenv("BLOCK")) BLOCK = atoi(getenv("BLOCK")); if (getenv("QBITS")) QLEV = (1 << (atoi(getenv("QBITS")) - 1)) - 1; if (getenv("CLIPQ")) CLIPQ = atoi(getenv("CLIPQ")); if (getenv("MAXT")) MAXT = atoi(getenv("MAXT")); if (getenv("PFD")) PFD = atoi(getenv("PFD")); VALF = getenv("VALF") != NULL;
    uint64_t seed = getenv("SEED") ? (uint64_t)atoll(getenv("SEED")) : 1; for (int b = 0; b < MAXB; b++) { rng[b] = (seed + b) * 0x9E3779B97F4A7C15ull + 88172645463325252ull; rnd(b); rnd(b); }
    for (int b = 0; b < MAXB; b++) inv[b] = 1.0f;
    if (!getenv("NOAMX") && syscall(SYS_arch_prctl, 0x1023, 18) == 0) { AMXOK = 1; AMX = B > 1; tcfg.palette = 1; for (int t = 0; t < 8; t++) { tcfg.colsb[t] = 64; tcfg.rows[t] = 16; } }      /* ask the system for the matrix unit */
    double tl = now(); load(argv[1]); tl = now() - tl;
    if (getenv("ROOTM")) RM = atoi(getenv("ROOTM")); if (getenv("ROOTS")) roots_load(getenv("ROOTS"));
    xth = aligned_alloc(64, MAXB * 2048); xtl = aligned_alloc(64, MAXB * 2048); cid = malloc(MAXB * 2 * CAP * 4); cvl = malloc(MAXB * 2 * CAP * 4);
    if (TEMP > 0) for (int i = 0; i < NT; i++) { th[i].lid = malloc(MAXB * CAP * 4); th[i].lvl = malloc(MAXB * CAP * 4); }
    if (B > 16 && !AMX) { fprintf(stderr, "more than 16 streams needs the matrix unit\n"); return 1; }
    FILE* q2 = fopen(argv[3], "rb"); int n; if (!q2 || fread(&n, 4, 1, q2) != 1) return 1; int* ids = malloc(n * 4); if (fread(ids, 4, n, q2) != (size_t)n) return 1; fclose(q2);
    int tok[MAXB];
    if (!strcmp(argv[2], "eval")) {
        if (n > MAXT) n = MAXT; double tot[MAXB] = {0}, t0 = now(), troot = 0, rtot = 0, rlz = 0; long outside = 0, ragree = 0, rin = 0, rcand = 0; int rtop = 0;
        FILE* dx = getenv("DUMPX") ? fopen(getenv("DUMPX"), "wb") : NULL;      /* DUMPX=file: write each final state (used to measure the screening basis) */
        for (int t = 0; t + 1 < n; t++) { for (int b = 0; b < B; b++) tok[b] = ids[t]; hear(tok, t); if (dx) fwrite(X, 4, D, dx);
            if (ROOTS) {          /* check mode: the roots step is timed and then compared with scoring every word */
                double r0 = now(); roots_vocab(); troot += now() - r0; int nx = HOT ? tokpos[ids[t + 1]] : ids[t + 1], in = 0; for (int i = 0; i < cn[0]; i++) if (cid[i] == nx) in = 1; rin += in; rtop = top[0]; rlz = lz[0]; rcand += cn[0]; FULLV = 1; }
            vocab();
            if (ROOTS) { ragree += rtop == top[0]; float wl = word(0, ids[t + 1]); if (wl < -1e29f) rtot += 13.8155; else rtot += (in_or(rlz, wl, cid, cn[0], HOT ? tokpos[ids[t + 1]] : ids[t + 1])) - (double)wl; }
            for (int b = 0; b < B; b++) { float wl = word(b, ids[t + 1]); if (wl < -1e29f) { tot[b] += 13.8155; if (!b) outside++; } else tot[b] += lz[b] - (double)wl; }       /* a true word outside the hot set is charged as one chance in a million */ }
        if (dx) fclose(dx);
        double dt = now() - t0, bits = tot[0] / (n - 1) / log(2.0), sp = 0; for (int b = 1; b < B; b++) { double d = fabs(tot[b] - tot[0]) / (n - 1); if (d > sp) sp = d; }
        long kept = 0, seen = 0; for (int i = 0; i < NT; i++) { kept += th[i].kept; seen += th[i].seen; }
        printf("%d tokens x %d streams%s: %.3f bits per token, %.2f choices per token\n", n - 1, B, AMX ? " (matrix unit)" : "", bits, pow(2.0, bits));
        printf("speed: %.1f tokens per second per stream, %.1f in total  (per pass: %.2f ms matrices, %.2f ms attention, %.2f ms vocabulary; model loaded in %.1f s)\n", (n - 1) / dt, (double)B * (n - 1) / dt, 1000 * tmat / (n - 1), 1000 * tatt / (n - 1), 1000 * tvoc / (n - 1), tl);
        printf("attention: %.1f%% of stored words were mixed in (%.1f of %.1f per head on average)\n", 100.0 * kept / seen, (double)kept / ((double)(n - 1) * L * H * B), (double)seen / ((double)(n - 1) * L * H * B));
        if (HOT) printf("hot set: %d of %d words scored; the true next word was outside it %ld times of %d (%.2f%%)\n", NV, V, outside, n - 1, 100.0 * outside / (n - 1));
        if (ROOTS) printf("roots (%d codes per word, best %d checked exactly): %.2f ms per token in place of the vocabulary step; same first choice as scoring every word %.2f%% of the time; true next word among the candidates %.2f%%; choices per token from the candidates alone %.2f (%.0f candidates on average)\n", RS, RM, 1000 * troot / (n - 1), 100.0 * ragree / (n - 1), 100.0 * rin / (n - 1), exp(rtot / (n - 1)), (double)rcand / (n - 1));
        if (getenv("PAGES")) pages();
        if (B > 1) printf("largest difference between streams: %.2e nats per token\n", sp);
        return 0; }
    if (!strcmp(argv[2], "gen") && argc >= 6) {
        int N = atoi(argv[4]); if (n + N > MAXT) N = MAXT - n; int* out = malloc((size_t)B * N * 4); double t0 = now();
        for (int t = 0; t < n; t++) { for (int b = 0; b < B; b++) tok[b] = ids[t]; hear(tok, t); }
        double t1 = now(); tmat = tatt = tvoc = 0; NOZ = 1;
        for (int t = 0; t < N; t++) { vocab(); for (int b = 0; b < B; b++) { tok[b] = pick(b); out[(size_t)b * N + t] = tok[b]; } hear(tok, n + t); }
        double t2 = now(); FILE* of = fopen(argv[5], "wb"); int hdr[2] = { B, N }; fwrite(hdr, 4, 2, of); fwrite(out, 4, (size_t)B * N, of); fclose(of);
        printf("prompt: %d tokens heard at %.1f tokens per second per stream\n", n, n / (t1 - t0));
        printf("wrote %d tokens x %d streams: %.1f tokens per second per stream, %.1f in total  (per pass: %.2f ms matrices, %.2f ms attention, %.2f ms vocabulary)\n", N, B, N / (t2 - t1), (double)B * N / (t2 - t1), 1000 * tmat / N, 1000 * tatt / N, 1000 * tvoc / N);
        return 0; }
    fprintf(stderr, "unknown mode\n"); return 1; }
