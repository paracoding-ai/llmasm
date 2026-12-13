/* Gemma 3 run as waves. The model's own weights are used unchanged; this file only changes how they are run.

   Attention. Gemma marks where a word sits by turning pairs of numbers through an angle that grows with position, each
   pair at its own rate. A pair of numbers turning at a fixed rate is an oscillator, so every key the model stores is a
   bank of 128 oscillators frozen at the phase they had when the word arrived, and a query is the same bank at the phase
   of the current word. The attention score between them is how well the two banks are in phase. Here the keys are kept
   exactly that way, as a store of waves (real part, imaginary part), and scoring is a phase match.

   Mixing blocks. Each block makes two projections of the stream, passes one through a gate and multiplies them: a
   binding of the stream with itself. The product is then projected back.

   Nothing here is approximate: the output must agree with the reference implementation to rounding error (mode `check`).

   Strings (optional, SHARP=k PAT=file). A head's attention is mostly a few strong phase matches plus a faint spread over
   the recent past. With SHARP=k only the k strongest matches are kept exactly. The rest of the head's attention is
   handed to strings: the last 64 words are weighted by the head's own measured pattern over distance, and everything
   older is carried by one fading string per head, a running sum that is turned down a little and topped up with the
   newest value at every word. The patterns are measured by this engine from the model's own behaviour (mode `learn`);
   no weight is changed.

   Usage: gemmawave model.gw check tokens.bin ref.bin      compare each next-token cost with the reference
          gemmawave model.gw eval tokens.bin                bits per token and tokens per second
          gemmawave model.gw learn tokens.bin patterns.bin  measure each head's pattern over distance and write it
   Environment: SHARP=k PAT=patterns.bin  strings for all but the k strongest matches;  THREADS=n
*/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <omp.h>
#include <immintrin.h>
#include <stdint.h>

typedef struct { int nout, nin; const float* W; int8_t* q; float *wsc, *corr; } Mat;
static int L, D, H, HD, FF, V, WIN, HC;         /* layers, stream width, heads, numbers per head, block width, vocabulary, local window, oscillators per head */
typedef struct { int global; float *inw, *Wq, *Wk, *Wv, *Wo, *qn, *kn, *postw, *prew, *Wg, *Wu, *Wd, *ffw, *rate;
                 float *kr, *ki, *val;           /* kr, ki: the stored key waves; val: what each stored word offers */
                 float *fir, *rho, *amp, *beta;  /* per head: pattern over the last RECENT words, fade rate and strength of the string, share for the start token */
                 Mat Mq, Mk, Mv, Mo, Mg, Mu, Md; float *str, *mass;              /* per head: the fading string (a running sum of old values) and how much weight it stands for */
                 double *plag, *pbos; long pn; } Layer;
#define RECENT 64
#define PLAG 512
static int SHARP = 0, LEARN = 0;
static Layer* ly; static float *emb, *finw; static Mat Memb; static int MAXT = 4096;
static FILE* F;
static float* fl(size_t n) { float* p = aligned_alloc(64, ((n * 4 + 63) / 64) * 64); if (!p) { fprintf(stderr, "out of memory\n"); exit(1); } return p; }
static float* rd(size_t n) { float* p = fl(n); if (fread(p, 4, n, F) != n) { fprintf(stderr, "model file too short\n"); exit(1); } return p; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }

/* y = W x, W stored one output row after another; 16 numbers per instruction, four running sums, rows shared between cores */
static inline float dot(const float* a, const float* b, int n) {
    __m512 s0 = _mm512_setzero_ps(), s1 = s0, s2 = s0, s3 = s0; int i = 0;
    for (; i + 64 <= n; i += 64) { s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0); s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2); s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3); }
    for (; i + 16 <= n; i += 16) s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    float s = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3))); for (; i < n; i++) s += a[i] * b[i]; return s; }
static void mat(const float* W, const float* x, float* y, int nout, int nin) {
    #pragma omp parallel for schedule(static) if ((long)nout * nin > 100000)
    for (int o = 0; o < nout; o++) y[o] = dot(W + (size_t)o * nin, x, nin); }
/* 8-bit mode (QINT=1). Every matrix is held as signed bytes with one scale per output row, a quarter of the memory. The
   incoming vector is rounded to unsigned bytes once (scaled by its own largest value). One instruction then multiplies
   64 byte pairs and adds them into 16 running sums. The whole model is then about 270 MB to pass over per token, not
   1,070 MB, which is what sets the speed, since reading memory is the slow part. */
static int QINT = 0, QLEV = 127; static uint8_t* xq;      /* QLEV: steps each side of zero (127 = 8-bit; QBITS=4 tries 7, to see what 4-bit weights would cost) */
static Mat mk(const float* W, int nout, int nin) {
    Mat m = { nout, nin, W, NULL, NULL, NULL }; if (!QINT) return m;
    m.q = aligned_alloc(64, (((size_t)nout * nin + 63) / 64) * 64); m.wsc = fl(nout); m.corr = fl(nout);
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < nout; o++) { const float* r = W + (size_t)o * nin; float mx = 1e-20f; for (int i = 0; i < nin; i++) { float a = fabsf(r[i]); if (a > mx) mx = a; }
        float sc = mx / (float)QLEV; long sum = 0; int8_t* qr = m.q + (size_t)o * nin; float isc = 1.0f / sc; for (int i = 0; i < nin; i++) { int v = (int)floorf(r[i] * isc + 0.5f); qr[i] = (int8_t)v; sum += v; }      /* explicit round to nearest */
        m.wsc[o] = sc; m.corr[o] = 128.0f * (float)sum; }
    return m; }
static inline int qdot8(const uint8_t* x, const int8_t* w, int n) {
    __m512i a0 = _mm512_setzero_si512(), a1 = a0; int i = 0;
    for (; i + 128 <= n; i += 128) { a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(x + i), _mm512_loadu_si512(w + i)); a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(x + i + 64), _mm512_loadu_si512(w + i + 64)); }
    for (; i < n; i += 64) a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(x + i), _mm512_loadu_si512(w + i));
    return _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1)); }
static void apply(const Mat* m, const float* x, float* y) {
    if (!QINT) { mat(m->W, x, y, m->nout, m->nin); return; }
    int n = m->nin; float mx = 1e-20f; for (int i = 0; i < n; i++) { float a = fabsf(x[i]); if (a > mx) mx = a; }
    float sc = 127.0f / mx, inv = 1.0f / sc; for (int i = 0; i < n; i++) xq[i] = (uint8_t)(int)(x[i] * sc + 128.5f);
    #pragma omp parallel for schedule(static) if ((long)m->nout * n > 100000)
    for (int o = 0; o < m->nout; o++) y[o] = ((float)qdot8(xq, m->q + (size_t)o * n, n) - m->corr[o]) * m->wsc[o] * inv; }
/* scale to unit average strength, then a learned gain per channel (the file stores 1 + weight) */
static void rms(const float* x, const float* w, float* y, int n) {
    float s = 0; for (int i = 0; i < n; i++) s += x[i] * x[i]; s = 1.0f / sqrtf(s / n + 1e-6f); for (int i = 0; i < n; i++) y[i] = x[i] * s * w[i]; }

static void load(const char* path) {
    F = fopen(path, "rb"); if (!F) { perror(path); exit(1); } int h[8]; if (fread(h, 4, 8, F) != 8 || h[0] != 0x47574156) { fprintf(stderr, "not a model file\n"); exit(1); }
    L = h[1]; D = h[2]; H = h[3]; HD = h[4]; FF = h[5]; V = h[6]; WIN = h[7]; HC = HD / 2; ly = calloc(L, sizeof(Layer));
    for (int l = 0; l < L; l++) if (fread(&ly[l].global, 4, 1, F) != 1) exit(1);
    emb = rd((size_t)V * D);
    for (int l = 0; l < L; l++) { Layer* y = ly + l;
        y->inw = rd(D); y->Wq = rd((size_t)H * HD * D); y->Wk = rd((size_t)HD * D); y->Wv = rd((size_t)HD * D); y->Wo = rd((size_t)D * H * HD); y->qn = rd(HD); y->kn = rd(HD);
        y->postw = rd(D); y->prew = rd(D); y->Wg = rd((size_t)FF * D); y->Wu = rd((size_t)FF * D); y->Wd = rd((size_t)D * FF); y->ffw = rd(D);
        y->Mq = mk(y->Wq, H * HD, D); y->Mk = mk(y->Wk, HD, D); y->Mv = mk(y->Wv, HD, D); y->Mo = mk(y->Wo, D, H * HD); y->Mg = mk(y->Wg, FF, D); y->Mu = mk(y->Wu, FF, D); y->Md = mk(y->Wd, D, FF);
        if (QINT) { free(y->Wq); free(y->Wk); free(y->Wv); free(y->Wo); free(y->Wg); free(y->Wu); free(y->Wd); }
        /* how fast each oscillator turns per word: local layers and whole-text layers use different scales */
        y->rate = fl(HC); double base = y->global ? 1000000.0 : 10000.0; for (int c = 0; c < HC; c++) y->rate[c] = (float)pow(base, -2.0 * c / HD);
        y->kr = fl((size_t)MAXT * HC); y->ki = fl((size_t)MAXT * HC); y->val = fl((size_t)MAXT * HD);
        y->str = fl((size_t)H * HD); memset(y->str, 0, (size_t)H * HD * 4); y->mass = calloc(H, 4); y->plag = calloc((size_t)H * PLAG, 8); y->pbos = calloc(H, 8); }
    finw = rd(D); fclose(F); Memb = mk(emb, V, D); }

static float *x, *hh, *q, *kk, *vv, *att, *o4, *a, *g, *u, *m, *sc, *cs, *sn, *qr, *qi, *sel, *bg;
static float kth_largest(float* v, int n, int k) {           /* k-th largest of v[0..n); v is reordered */
    int lo = 0, hi = n - 1, want = k - 1;
    while (lo < hi) { float pv = v[(lo + hi) / 2]; int i = lo, j = hi;
        while (i <= j) { while (v[i] > pv) i++; while (v[j] < pv) j--; if (i <= j) { float t = v[i]; v[i] = v[j]; v[j] = t; i++; j--; } }
        if (want <= j) hi = j; else if (want >= i) lo = i; else break; }
    return v[want]; }
static void scratch(void) { x = fl(D); hh = fl(D); q = fl(H * HD); kk = fl(HD); vv = fl(HD); att = fl(H * HD); o4 = fl(HD); a = fl(D); g = fl(FF); u = fl(FF); m = fl(D); sc = fl(MAXT); cs = fl(HC); sn = fl(HC); qr = fl(HC); qi = fl(HC); sel = fl(MAXT); bg = fl(HD); }

/* read one token at position pos; leaves the final stream in x */
static void hear(int token, int pos) {
    float es = sqrtf((float)D); const float* e = emb + (size_t)token * D; for (int i = 0; i < D; i++) x[i] = e[i] * es;
    for (int l = 0; l < L; l++) { Layer* y = ly + l;
        rms(x, y->inw, hh, D); apply(&y->Mq, hh, q); apply(&y->Mk, hh, kk); apply(&y->Mv, hh, vv);
        for (int c = 0; c < HC; c++) { float ph = (float)pos * y->rate[c]; cs[c] = cosf(ph); sn[c] = sinf(ph); }      /* the phase every oscillator has reached at this word */
        /* the key: a bank of oscillators, stored at the phase it arrives with */
        rms(kk, y->kn, kk, HD); float *kr = y->kr + (size_t)pos * HC, *ki = y->ki + (size_t)pos * HC;
        for (int c = 0; c < HC; c++) { float re = kk[c], im = kk[c + HC]; kr[c] = re * cs[c] - im * sn[c]; ki[c] = im * cs[c] + re * sn[c]; }
        memcpy(y->val + (size_t)pos * HD, vv, HD * 4);
        int from = (!y->global && pos >= WIN) ? pos - WIN + 1 : 0; float scale = 1.0f / sqrtf((float)HD);
        for (int hd = 0; hd < H; hd++) { float* qh = q + hd * HD; rms(qh, y->qn, qh, HD);
            for (int c = 0; c < HC; c++) { float re = qh[c], im = qh[c + HC]; qr[c] = re * cs[c] - im * sn[c]; qi[c] = im * cs[c] + re * sn[c]; }
            /* phase match against every stored key wave: how well the two banks line up */
            float mx = -1e30f;
            for (int j = from; j <= pos; j++) { const float *jr = y->kr + (size_t)j * HC, *ji = y->ki + (size_t)j * HC; float s = 0; for (int c = 0; c < HC; c++) s += qr[c] * jr[c] + qi[c] * ji[c]; s *= scale; sc[j] = s; if (s > mx) mx = s; }
            float z = 0; for (int j = from; j <= pos; j++) { sc[j] = expf(sc[j] - mx); z += sc[j]; }
            float* oh = att + hd * HD; memset(oh, 0, HD * 4); float iz = 1.0f / z;
            if (LEARN) { for (int j = from > 1 ? from : 1; j <= pos; j++) if (pos - j < PLAG) y->plag[(size_t)hd * PLAG + pos - j] += sc[j] * iz; if (from == 0 && pos >= RECENT) y->pbos[hd] += sc[0] * iz; }
            if (!SHARP || pos - from + 1 <= SHARP) {
                for (int j = from; j <= pos; j++) { float w = sc[j] * iz; const float* vj = y->val + (size_t)j * HD; for (int c = 0; c < HD; c++) oh[c] += w * vj[c]; } }
            else {
                /* the SHARP strongest phase matches, exactly */
                int n = pos - from + 1; memcpy(sel, sc + from, n * 4); float th = kth_largest(sel, n, SHARP), kept = 0;
                for (int j = from; j <= pos; j++) if (sc[j] >= th) { float w = sc[j] * iz; kept += w; const float* vj = y->val + (size_t)j * HD; for (int c = 0; c < HD; c++) oh[c] += w * vj[c]; }
                /* everything else: the head's pattern over the last RECENT words, the fading string for older ones, and the start token */
                const float* fir = y->fir + hd * RECENT; float bm = 0; memset(bg, 0, HD * 4);
                for (int lag = 0; lag < RECENT && pos - lag >= 1 && pos - lag >= from; lag++) { float w = fir[lag]; bm += w; const float* vj = y->val + (size_t)(pos - lag) * HD; for (int c = 0; c < HD; c++) bg[c] += w * vj[c]; }
                const float* st = y->str + hd * HD; for (int c = 0; c < HD; c++) bg[c] += st[c]; bm += y->mass[hd];
                if (from == 0) { float w = y->beta[hd]; bm += w; const float* v0 = y->val; for (int c = 0; c < HD; c++) bg[c] += w * v0[c]; }
                float r = bm > 1e-9f ? (1.0f - kept) / bm : 0; for (int c = 0; c < HD; c++) oh[c] += r * bg[c]; } }
        if (SHARP && pos >= RECENT) {                                /* the value that has just left the recent window joins every head's string */
            const float* vo = y->val + (size_t)(pos - RECENT + 1) * HD;
            if (pos - RECENT + 1 >= 1) for (int hd = 0; hd < H; hd++) { float r = y->rho[hd], am = y->amp[hd]; float* st = y->str + hd * HD; for (int c = 0; c < HD; c++) st[c] = r * st[c] + am * vo[c]; y->mass[hd] = r * y->mass[hd] + am; } }
        apply(&y->Mo, att, a); rms(a, y->postw, a, D); for (int i = 0; i < D; i++) x[i] += a[i];
        /* the mixing block: two projections of the stream, one gated, multiplied together, projected back */
        rms(x, y->prew, hh, D); apply(&y->Mg, hh, g); apply(&y->Mu, hh, u);
        for (int i = 0; i < FF; i++) { float t = g[i]; g[i] = 0.5f * t * (1.0f + tanhf(0.7978845608f * (t + 0.044715f * t * t * t))) * u[i]; }
        apply(&y->Md, g, m); rms(m, y->ffw, m, D); for (int i = 0; i < D; i++) x[i] += m[i]; }
    rms(x, finw, x, D); }

/* cost in nats of `next` being the following token, given the stream left by hear() */
static float* lg; static int best;
static double cost(int next) {
    if (!lg) lg = fl(V);
    apply(&Memb, x, lg);
    float mx = lg[0]; best = 0; for (int t = 1; t < V; t++) if (lg[t] > mx) { mx = lg[t]; best = t; }
    double z = 0;
    #pragma omp parallel for schedule(static) reduction(+:z)
    for (int t = 0; t < V; t++) z += exp((double)(lg[t] - mx));
    return (double)mx + log(z) - (double)lg[next]; }

int main(int argc, char** argv) {
    if (argc < 4) { fprintf(stderr, "usage: gemmawave model.gw check tokens.bin ref.bin | eval tokens.bin\n"); return 1; }
    if (getenv("THREADS")) omp_set_num_threads(atoi(getenv("THREADS")));
    QINT = getenv("QINT") != NULL; if (getenv("QBITS")) QLEV = (1 << (atoi(getenv("QBITS")) - 1)) - 1; xq = aligned_alloc(64, 4096);
    load(argv[1]); scratch(); LEARN = !strcmp(argv[2], "learn"); SHARP = getenv("SHARP") ? atoi(getenv("SHARP")) : 0;
    if (SHARP) { FILE* pf = fopen(getenv("PAT") ? getenv("PAT") : "patterns.bin", "rb"); if (!pf) { fprintf(stderr, "SHARP needs PAT=patterns file (make one with mode learn)\n"); return 1; }
        for (int l = 0; l < L; l++) { Layer* y = ly + l; y->fir = fl(H * RECENT); y->rho = fl(H); y->amp = fl(H); y->beta = fl(H);
            if (fread(y->fir, 4, H * RECENT, pf) != (size_t)H * RECENT || fread(y->rho, 4, H, pf) != (size_t)H || fread(y->amp, 4, H, pf) != (size_t)H || fread(y->beta, 4, H, pf) != (size_t)H) return 1; }
        fclose(pf); }
    FILE* q2 = fopen(argv[3], "rb"); int n; if (!q2 || fread(&n, 4, 1, q2) != 1) return 1; int* ids = malloc(n * 4); if (fread(ids, 4, n, q2) != (size_t)n) return 1; fclose(q2);
    if (n > MAXT) n = MAXT;
    float* ref = NULL; if (!strcmp(argv[2], "check")) { FILE* r = fopen(argv[4], "rb"); ref = malloc(n * 4); if (!r || fread(ref, 4, n - 1, r) != (size_t)(n - 1)) return 1; fclose(r); }
    double tot = 0, worst = 0, t0 = now();
    double th = 0, tc = 0;
    for (int t = 0; t + 1 < n; t++) { double ta = now(); hear(ids[t], t); double tb = now(); double c = cost(ids[t + 1]); th += tb - ta; tc += now() - tb; tot += c; if (ref) { double d = fabs(c - ref[t]); if (d > worst) worst = d; } }
    if (LEARN) {      /* turn what was seen into each head's pattern: exact shares for the last RECENT words, one fading string for the rest */
        FILE* pf = fopen(argv[4], "wb");
        for (int l = 0; l < L; l++) { Layer* y = ly + l; float fir[RECENT], rho[16], amp[16], beta[16];
            for (int hd = 0; hd < H; hd++) { const double* p = y->plag + (size_t)hd * PLAG; double tm = 0, tl = 0;
                for (int lag = 0; lag < RECENT; lag++) fir[lag] = (float)(p[lag] / (double)(n - 1 - lag));
                for (int lag = RECENT; lag < PLAG; lag++) { double w = p[lag] / (double)(n - 1 - lag); tm += w; tl += w * (lag - RECENT); }
                double mu = tm > 0 ? tl / tm : 0; rho[hd] = (float)(mu / (1 + mu)); amp[hd] = (float)(tm * (1 - rho[hd])); beta[hd] = (float)(y->pbos[hd] / (double)(n - 1 - RECENT));
                fwrite(fir, 4, RECENT, pf); }
            fwrite(rho, 4, H, pf); fwrite(amp, 4, H, pf); fwrite(beta, 4, H, pf); }
        fclose(pf); printf("patterns written to %s\n", argv[4]); }
    double dt = now() - t0, bits = tot / (n - 1) / log(2.0);
    if (ref) printf("largest difference from the reference: %.2e nats per token (average token costs %.2f nats)\n", worst, tot / (n - 1));
    printf("%d tokens: %.3f bits per token, %.2f choices per token, %.1f tokens per second  (per token: %.1f ms in the layers, %.1f ms scoring the vocabulary)\n", n - 1, bits, pow(2.0, bits), (n - 1) / dt, 1000 * th / (n - 1), 1000 * tc / (n - 1));
    return 0; }
