// engine2.c -- Nemotron-H MoE (Nemotron 3.5 Super 120B-A12B) CPU inference, batch-1 decode.
// Mamba-2 + LatentMoE (512 experts, top-22, sigmoid gating) + shared expert + NoPE GQA attention.
// Reads the GGUF directly into 2 MB-page anonymous memory. Weight types: F32, Q4_0, Q8_0, Q4_K, Q6_K, BF16 (attn only).
// Q4_K / Q6_K use the hand-written asm kernels (q4k.asm / q6k.asm); Q4_0 / Q8_0 use AVX-512 VNNI intrinsics.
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
#include <immintrin.h>

void q4k_matvec(const uint8_t*,const int8_t*,const int16_t*,const float*,float*,long,long);
void q6k_matvec(const uint8_t*,const int8_t*,const int16_t*,const float*,float*,long,long);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static inline float h2f(uint16_t h){ return _cvtsh_ss(h); }
static inline float bf2f(uint16_t h){ uint32_t u=(uint32_t)h<<16; float f; memcpy(&f,&u,4); return f; }

// ---------------- model constants (checked against the GGUF at load)
#define NL 88
#define D 4096
#define VOCAB 131072
#define NEXP 512
#define TOPK 22
#define LAT 1024
#define FFE 2688
#define FFS 5376
#define DIN 8192          // mamba d_inner
#define NSH 128           // mamba heads
#define SHD 64            // mamba head dim
#define NG 8              // mamba groups
#define DS 128            // mamba state size
#define CONVC (DIN+2*NG*DS)   // 10240 conv channels
#define DINP (2*DIN+2*NG*DS+NSH) // 18560
#define NH 32
#define NKV 2
#define HD 128
#define MAXP 4096
static float EPS=1e-5f, WSCALE=5.0f;

enum { T_F32=0, T_F16=1, T_Q4_0=2, T_Q8_0=8, T_Q4_K=12, T_Q6_K=14, T_BF16=30, T_Q4R=100, T_Q8R=101, T_Q4TR=102, T_Q4TK=103 };
typedef struct { const uint8_t*p; int type; long K, rows; long rowbytes; } mat;   // y[rows] = W[rows][K] . x[K]
static long rowbytes(int t,long K){ switch(t){ case T_F32:return 4*K; case T_F16: case T_BF16:return 2*K; case T_Q4_0: case T_Q4R: case T_Q4TR: case T_Q4TK:return K/32*18; case T_Q8_0: case T_Q8R:return K/32*34;
  case T_Q4_K:return K/256*144; case T_Q6_K:return K/256*210; } fprintf(stderr,"type %d unsupported\n",t); exit(3); }

// ---------------- GGUF
typedef struct { char name[96]; int nd; long ne[4]; int type; long off; } tinfo;
static tinfo *TI; static long NTI; static uint8_t *DATA; static long DATASZ;
static uint8_t *FB; static long FBN, FBP;   // header buffer
static uint64_t rdu(int n){ uint64_t v=0; memcpy(&v,FB+FBP,n); FBP+=n; return v; }
static void rdstr(char*out,int cap){ long n=rdu(8); if(out){ int m=n<cap-1?n:cap-1; memcpy(out,FB+FBP,m); out[m]=0; } FBP+=n; }
static long KV_BOS=-1, KV_EOS=-1; static int KV_ADDBOS=-1;
static void skipval(int t,const char*key){ int sz[]={1,1,2,2,4,4,4,1,0,0,8,8,8};
  if(t==8){ rdstr(0,0); return; }
  if(t==9){ int at=rdu(4); long n=rdu(8); for(long i=0;i<n;i++) skipval(at,0); return; }
  long v=rdu(sz[t]);
  if(key){ if(!strcmp(key,"tokenizer.ggml.bos_token_id")) KV_BOS=v; if(!strcmp(key,"tokenizer.ggml.eos_token_id")) KV_EOS=v; if(!strcmp(key,"tokenizer.ggml.add_bos_token")) KV_ADDBOS=v; } }
static void* LTHREAD(void*a);
static int LFD; static long LCH=64L<<20, LNCH; static atomic_long LNEXT; static long LDATAOFF;
static void load_gguf(const char*path,int nthreads){
  LFD=open(path,O_RDONLY); if(LFD<0){perror(path);exit(1);}
  FBN=64L<<20; FB=malloc(FBN); long got=pread(LFD,FB,FBN,0); if(got<1024){fprintf(stderr,"short\n");exit(1);} FBP=0;
  if(memcmp(FB,"GGUF",4)){fprintf(stderr,"not gguf\n");exit(1);} FBP=4; rdu(4); NTI=rdu(8); long nkv=rdu(8);
  long align=32;
  for(long i=0;i<nkv;i++){ char key[256]; rdstr(key,256); int t=rdu(4);
    if(!strcmp(key,"general.alignment")){ align=rdu(4); continue; } skipval(t,key); }
  TI=calloc(NTI,sizeof(tinfo)); long maxend=0;
  for(long i=0;i<NTI;i++){ rdstr(TI[i].name,96); TI[i].nd=rdu(4); for(int d=0;d<4;d++)TI[i].ne[d]=1; for(int d=0;d<TI[i].nd;d++) TI[i].ne[d]=rdu(8); TI[i].type=rdu(4); TI[i].off=rdu(8); }
  LDATAOFF=(FBP+align-1)/align*align;
  for(long i=0;i<NTI;i++){ long n=1; for(int d=1;d<4;d++) n*=TI[i].ne[d]; long end=TI[i].off+n*rowbytes(TI[i].type,TI[i].ne[0]); if(end>maxend)maxend=end; }
  DATASZ=maxend; long alloc=(DATASZ+(2L<<20)-1)&~((2L<<20)-1);
  DATA=mmap(0,alloc,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); if(DATA==MAP_FAILED){perror("mmap");exit(1);}
  madvise(DATA,alloc,MADV_HUGEPAGE);
  LNCH=(DATASZ+LCH-1)/LCH; atomic_store(&LNEXT,0); pthread_t th[64];
  for(int t=0;t<nthreads;t++) pthread_create(&th[t],0,LTHREAD,(void*)(long)t);
  for(int t=0;t<nthreads;t++) pthread_join(th[t],0);
  close(LFD);
}
static void* LTHREAD(void*a){ cpu_set_t s;CPU_ZERO(&s);CPU_SET((int)(long)a,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  for(;;){ long c=atomic_fetch_add(&LNEXT,1); if(c>=LNCH)break; long o=c*LCH,n=DATASZ-o<LCH?DATASZ-o:LCH; long d=0;
    while(d<n){ long r=pread(LFD,DATA+o+d,n-d,LDATAOFF+o+d); if(r<=0){perror("pread");exit(1);} d+=r; } } return 0; }
static tinfo* find(const char*n){ for(long i=0;i<NTI;i++) if(!strcmp(TI[i].name,n)) return &TI[i]; return 0; }
static tinfo* need(const char*n){ tinfo*t=find(n); if(!t){fprintf(stderr,"missing tensor %s\n",n);exit(4);} return t; }
static mat M(const char*n){ tinfo*t=need(n); mat m={DATA+t->off,t->type,t->ne[0],t->ne[1],rowbytes(t->type,t->ne[0])}; return m; }
static mat Mexp(const char*n,int e){ tinfo*t=need(n); long rb=rowbytes(t->type,t->ne[0]); mat m={DATA+t->off+(long)e*t->ne[1]*rb,t->type,t->ne[0],t->ne[1],rb}; return m; }
static float* F(const char*n){ tinfo*t=need(n); if(t->type!=T_F32){fprintf(stderr,"%s not f32\n",n);exit(4);} return (float*)(DATA+t->off); }

// ---------------- activations
// one quantized copy of an input vector, in every format a consumer might need
typedef struct {
  long K;
  // Q8_K style (per 256): for asm Q4_K / Q6_K kernels
  int8_t *xq, *xp; int16_t *bs32, *bs16; float *dk;
  // Q8_0 style (per 32): natural order for Q8_0 kernel; pair-permuted + offset for Q4_0 kernel
  int8_t *q0, *p0; int32_t *xo, *xon, *bs0; float *d0;
  const float *xf;    // float copy (router / bf16 kernels)
} act;
static void act_alloc(act*a,long K){ a->K=K; long nb=(K+255)/256;
  a->xq=aligned_alloc(64,nb*256); a->xp=aligned_alloc(64,nb*256); a->bs32=aligned_alloc(64,nb*8*2+64); a->bs16=aligned_alloc(64,nb*16*2+64); a->dk=aligned_alloc(64,nb*4+64);
  a->q0=aligned_alloc(64,K+64); a->p0=aligned_alloc(64,K+64); a->xo=aligned_alloc(64,K+64); a->xon=aligned_alloc(64,K+64); a->bs0=aligned_alloc(64,K/32*4+64); a->d0=aligned_alloc(64,K/32*4+64); }
// Q8_K quantize blocks [b0,b1)
static void quantK(act*a,const float*x,long b0,long b1){ for(long b=b0;b<b1;b++){ float am=0; for(int i=0;i<256;i++){float v=fabsf(x[b*256+i]); if(v>am)am=v;}
  float d=am/127.f,id=d?1.f/d:0; a->dk[b]=d; int8_t*q=a->xq+b*256; for(int i=0;i<256;i++){int v=(int)lrintf(x[b*256+i]*id); q[i]=v>127?127:v<-127?-127:v;}
  for(int k=0;k<8;k++){int s=0;for(int i=0;i<32;i++)s+=q[32*k+i]; a->bs32[b*8+k]=s;}
  for(int k=0;k<16;k++){int s=0;for(int i=0;i<16;i++)s+=q[16*k+i]; a->bs16[b*16+k]=s;}
  int8_t*o=a->xp+b*256; memcpy(o,q,32);memcpy(o+32,q+64,32);memcpy(o+64,q+32,32);memcpy(o+96,q+96,32);
  memcpy(o+128,q+128,32);memcpy(o+160,q+192,32);memcpy(o+192,q+160,32);memcpy(o+224,q+224,32);}}
// Q8_0 quantize pairs of 32-blocks [p0,p1) (64 values each)
static void quant0(act*a,const float*x,long p0,long p1){ for(long p=p0;p<p1;p++) for(int h=0;h<2;h++){ long b=2*p+h; float am=0;
    for(int i=0;i<32;i++){float v=fabsf(x[b*32+i]); if(v>am)am=v;} float d=am/127.f,id=d?1.f/d:0; a->d0[b]=d;
    int sb=0; for(int i=0;i<32;i++){int v=(int)lrintf(x[b*32+i]*id); v=v>127?127:v<-127?-127:v; a->q0[b*32+i]=v; sb+=v;} a->bs0[b]=sb; }
  for(long p=p0;p<p1;p++){ const int8_t*q=a->q0+64*p; int8_t*o=a->p0+64*p;
    memcpy(o,q,16); memcpy(o+16,q+32,16); memcpy(o+32,q+16,16); memcpy(o+48,q+48,16);
    for(int l=0;l<16;l++){ int s=o[4*l]+o[4*l+1]+o[4*l+2]+o[4*l+3]; a->xo[16*p+l]=-8*s; }
    for(int l=0;l<16;l++){ int s=q[4*l]+q[4*l+1]+q[4*l+2]+q[4*l+3]; a->xon[16*p+l]=-8*s; } } }
// quantize the slice [lo,hi) of x (in units of 256 values) into both formats as needed
static void prep(act*a,const float*x,long K,int needK,int need0,int tid,int nt){ a->K=K; a->xf=x;
  if(needK){ long nb=K/256; quantK(a,x,nb*tid/nt,nb*(tid+1)/nt); }
  if(need0){ long np=K/64; quant0(a,x,np*tid/nt,np*(tid+1)/nt); } }

// ---------------- matvec kernels: rows [r0,r1) of m, writing y[r - r0] (y already offset by caller)
static inline float hsum(__m512 v){ return _mm512_reduce_add_ps(v); }
static void mv_q40(const mat*m,const act*a,float*y,long r0,long r1){ long np=m->K/64;
  const __m256i mk=_mm256_set1_epi8(0xF);
  long r=r0;
  for(;r+2<=r1;r+=2){ const uint8_t*w0=m->p+r*m->rowbytes,*w1=w0+m->rowbytes; __m512 c0=_mm512_setzero_ps(),c1=_mm512_setzero_ps();
    for(long p=0;p<np;p++){ __m512i xp=_mm512_load_si512(a->p0+64*p), xo=_mm512_load_si512(a->xo+16*p); float dxa=a->d0[2*p],dxb=a->d0[2*p+1];
      const uint8_t*b0=w0+36*p,*b1=w1+36*p;
      __m256i y0=_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(b0+2))),_mm_loadu_si128((const __m128i*)(b0+20)),1);
      __m256i y1=_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(b1+2))),_mm_loadu_si128((const __m128i*)(b1+20)),1);
      __m512i z0=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(y0,mk)),_mm256_and_si256(_mm256_srli_epi16(y0,4),mk),1);
      __m512i z1=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(y1,mk)),_mm256_and_si256(_mm256_srli_epi16(y1,4),mk),1);
      __m512i t0=_mm512_dpbusd_epi32(xo,z0,xp), t1=_mm512_dpbusd_epi32(xo,z1,xp);
      __m512 s0=_mm512_mask_blend_ps(0xF0F0,_mm512_set1_ps(h2f(*(const uint16_t*)b0)*dxa),_mm512_set1_ps(h2f(*(const uint16_t*)(b0+18))*dxb));
      __m512 s1=_mm512_mask_blend_ps(0xF0F0,_mm512_set1_ps(h2f(*(const uint16_t*)b1)*dxa),_mm512_set1_ps(h2f(*(const uint16_t*)(b1+18))*dxb));
      c0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(t0),s0,c0); c1=_mm512_fmadd_ps(_mm512_cvtepi32_ps(t1),s1,c1); }
    y[r-r0]=hsum(c0); y[r+1-r0]=hsum(c1); }
  for(;r<r1;r++){ const uint8_t*w0=m->p+r*m->rowbytes; __m512 c0=_mm512_setzero_ps();
    for(long p=0;p<np;p++){ __m512i xp=_mm512_load_si512(a->p0+64*p), xo=_mm512_load_si512(a->xo+16*p); const uint8_t*b0=w0+36*p;
      __m256i y0=_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_loadu_si128((const __m128i*)(b0+2))),_mm_loadu_si128((const __m128i*)(b0+20)),1);
      __m512i z0=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(y0,mk)),_mm256_and_si256(_mm256_srli_epi16(y0,4),mk),1);
      __m512i t0=_mm512_dpbusd_epi32(xo,z0,xp);
      __m512 s0=_mm512_mask_blend_ps(0xF0F0,_mm512_set1_ps(h2f(*(const uint16_t*)b0)*a->d0[2*p]),_mm512_set1_ps(h2f(*(const uint16_t*)(b0+18))*a->d0[2*p+1]));
      c0=_mm512_fmadd_ps(_mm512_cvtepi32_ps(t0),s0,c0); }
    y[r-r0]=hsum(c0); } }
static void mv_q80(const mat*m,const act*a,float*y,long r0,long r1){ long np=m->K/64; const __m512i zero=_mm512_setzero_si512();
  for(long r=r0;r<r1;r++){ const uint8_t*w=m->p+r*m->rowbytes; __m512 c=_mm512_setzero_ps();
    for(long p=0;p<np;p++){ const uint8_t*b=w+68*p;
      __m512i z=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_loadu_si256((const __m256i*)(b+2))),_mm256_loadu_si256((const __m256i*)(b+36)),1);
      __m512i x=_mm512_load_si512(a->q0+64*p);
      __mmask64 ng=_mm512_movepi8_mask(z); __m512i xs=_mm512_mask_sub_epi8(x,ng,zero,x); __m512i t=_mm512_dpbusd_epi32(zero,_mm512_abs_epi8(z),xs);
      __m512 s=_mm512_mask_blend_ps(0xFF00,_mm512_set1_ps(h2f(*(const uint16_t*)b)*a->d0[2*p]),_mm512_set1_ps(h2f(*(const uint16_t*)(b+34))*a->d0[2*p+1]));
      c=_mm512_fmadd_ps(_mm512_cvtepi32_ps(t),s,c); }
    y[r-r0]=hsum(c); } }
static void mv_f32(const mat*m,const act*a,float*y,long r0,long r1){ for(long r=r0;r<r1;r++){ const float*w=(const float*)(m->p+r*m->rowbytes); __m512 c=_mm512_setzero_ps();
    for(long k=0;k<m->K;k+=16) c=_mm512_fmadd_ps(_mm512_loadu_ps(w+k),_mm512_loadu_ps(a->xf+k),c); y[r-r0]=hsum(c); } }
static void mv_bf16(const mat*m,const act*a,float*y,long r0,long r1){ for(long r=r0;r<r1;r++){ const uint16_t*w=(const uint16_t*)(m->p+r*m->rowbytes); __m512 c=_mm512_setzero_ps();
    for(long k=0;k<m->K;k+=16){ __m512 wf=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w+k))),16)); c=_mm512_fmadd_ps(wf,_mm512_loadu_ps(a->xf+k),c); } y[r-r0]=hsum(c); } }
// ---------------- Q4T: 16-row tiled Q4_0 (built once at load). Tile = [16 x f16 row scales][4 x 64 B]: chunk c byte 4i+kk = qs_row_i[4c+kk]
// (low nibble = k 4c+kk, high nibble = k 16+4c+kk). One dpbusd computes 16 rows x 4 k with a broadcast activation dword: no horizontal sums.
// T_Q4TR order: [rowgroup][block]  (row-slice friendly)   T_Q4TK order: [blockpair][rowgroup][2 blocks] (column-slice friendly)
static void q4t_fill(uint8_t*t,const uint8_t*src,long nb,long r0,long b){ for(int i=0;i<16;i++){ const uint8_t*blk=src+(r0+i)*nb*18+b*18; memcpy(t+2*i,blk,2); for(int c=0;c<4;c++) memcpy(t+32+64*c+4*i,blk+2+4*c,4); } }
static void repack_q4t(uint8_t*m,long R,long K,int kmajor,uint8_t*tmp){ long nb=K/32;
  if(!kmajor){ for(long rg=0;rg<R/16;rg++){ memcpy(tmp,m+rg*16*nb*18,16*nb*18); for(long b=0;b<nb;b++) q4t_fill(m+(rg*nb+b)*288,tmp,nb,0,b); } }
  else { memcpy(tmp,m,R*nb*18); for(long bp=0;bp<nb/2;bp++) for(long rg=0;rg<R/16;rg++) for(int bb=0;bb<2;bb++) q4t_fill(m+((bp*(R/16)+rg)*2+bb)*288,tmp,nb,rg*16,2*bp+bb); } }
// row groups [g0,g1) of a T_Q4TR matrix with nb blocks per row; activation q (int8, per-32 scale d, block sums s)
static void q4t_rows(const uint8_t*m,long nb,const int8_t*q,const int32_t*s,const float*d,float*y,long g0,long g1){ const __m512i mk=_mm512_set1_epi8(0xF); const int32_t*q32=(const int32_t*)q;
  for(long g=g0;g<g1;g+=4){ int ng=g1-g<4?(int)(g1-g):4; __m512 acc[4]; const uint8_t*T[4]; for(int i=0;i<4;i++){ acc[i]=_mm512_setzero_ps(); T[i]=m+(g+(i<ng?i:0))*nb*288; }
    for(long b=0;b<nb;b++){ __m512i x[8]; for(int j=0;j<8;j++) x[j]=_mm512_set1_epi32(q32[b*8+j]); __m512i off=_mm512_set1_epi32(8*s[b]); __m512 dxv=_mm512_set1_ps(d[b]);
      for(int i=0;i<4;i++){ const uint8_t*t=T[i]+b*288; _mm_prefetch((const char*)(t+4*288),_MM_HINT_T0); _mm_prefetch((const char*)(t+4*288+128),_MM_HINT_T0); _mm_prefetch((const char*)(t+4*288+256),_MM_HINT_T0);
        __m512i t0=_mm512_setzero_si512(),t1=_mm512_setzero_si512();
        for(int c=0;c<4;c++){ __m512i w=_mm512_loadu_si512(t+32+64*c); t0=_mm512_dpbusd_epi32(t0,_mm512_and_si512(w,mk),x[c]); t1=_mm512_dpbusd_epi32(t1,_mm512_and_si512(_mm512_srli_epi16(w,4),mk),x[4+c]); }
        __m512i tt=_mm512_sub_epi32(_mm512_add_epi32(t0,t1),off);
        acc[i]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(tt),_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t)),dxv),acc[i]); } }
    for(int i=0;i<ng;i++) _mm512_storeu_ps(y+(g+i)*16,acc[i]); } }
// column slice (block pair bp) of a T_Q4TK matrix with R rows: yacc[r] += w * sum_k W[r][64bp+k] h[k]   (h = 2 quantized blocks)
static void q4t_slice(const uint8_t*m,long R,long bp,const int8_t*q,const int32_t*s,const float*d,float w,float*yacc){ const __m512i mk=_mm512_set1_epi8(0xF); const int32_t*q32=(const int32_t*)q;
  const uint8_t*base=m+bp*(R/16)*2*288; __m512i x[16]; for(int j=0;j<16;j++) x[j]=_mm512_set1_epi32(q32[j]); __m512i off0=_mm512_set1_epi32(8*s[0]),off1=_mm512_set1_epi32(8*s[1]);
  __m512 d0=_mm512_set1_ps(d[0]*w), d1=_mm512_set1_ps(d[1]*w);
  for(long rg=0;rg<R/16;rg++){ const uint8_t*t=base+rg*576; _mm_prefetch((const char*)(t+2304),_MM_HINT_T0); _mm_prefetch((const char*)(t+2304+192),_MM_HINT_T0); _mm_prefetch((const char*)(t+2304+384),_MM_HINT_T0);
    __m512i a0=_mm512_setzero_si512(),a1=_mm512_setzero_si512(),b0=_mm512_setzero_si512(),b1=_mm512_setzero_si512();
    for(int c=0;c<4;c++){ __m512i w0=_mm512_loadu_si512(t+32+64*c), w1=_mm512_loadu_si512(t+288+32+64*c);
      a0=_mm512_dpbusd_epi32(a0,_mm512_and_si512(w0,mk),x[c]); a1=_mm512_dpbusd_epi32(a1,_mm512_and_si512(_mm512_srli_epi16(w0,4),mk),x[4+c]);
      b0=_mm512_dpbusd_epi32(b0,_mm512_and_si512(w1,mk),x[8+c]); b1=_mm512_dpbusd_epi32(b1,_mm512_and_si512(_mm512_srli_epi16(w1,4),mk),x[12+c]); }
    __m512 ya=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_add_epi32(a0,a1),off0)),_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t)),d0));
    __m512 yb=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_add_epi32(b0,b1),off1)),_mm512_mul_ps(_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(t+288))),d1));
    _mm512_storeu_ps(yacc+rg*16,_mm512_add_ps(_mm512_loadu_ps(yacc+rg*16),_mm512_add_ps(ya,yb))); } }
// ---------------- repacked layouts (built once at load, same byte size as the GGUF blocks)
// Q4R row: [nb f16 scales][nb/2 x 32 B]: byte j of pair p = A[j] | B[j]<<4 (A = block 2p, B = block 2p+1, values 0..15, w = (v-8)*d)
// Q8R row: [nb f16 scales][K int8]
static const int IDXP[8][16] __attribute__((aligned(64))) = {
 {0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1},{2,2,2,2,2,2,2,2,3,3,3,3,3,3,3,3},{4,4,4,4,4,4,4,4,5,5,5,5,5,5,5,5},{6,6,6,6,6,6,6,6,7,7,7,7,7,7,7,7},
 {8,8,8,8,8,8,8,8,9,9,9,9,9,9,9,9},{10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11},{12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13},{14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15}};
static void repack_row(uint8_t*row,long K,int type,uint8_t*tmp){ long nb=K/32;
  if(type==T_Q4_0){ memcpy(tmp,row,nb*18); uint16_t*sc=(uint16_t*)row; uint8_t*q=row+nb*2;
    for(long b=0;b<nb;b++) memcpy(sc+b,tmp+18*b,2);
    for(long p=0;p<nb/2;p++){ const uint8_t*A=tmp+18*(2*p)+2,*B=tmp+18*(2*p+1)+2; uint8_t*o=q+32*p;
      for(int j=0;j<32;j++){ int a=j<16?(A[j]&15):(A[j-16]>>4), b=j<16?(B[j]&15):(B[j-16]>>4); o[j]=(uint8_t)(a|(b<<4)); } } }
  else { memcpy(tmp,row,nb*34); uint16_t*sc=(uint16_t*)row; uint8_t*q=row+nb*2; for(long b=0;b<nb;b++){ memcpy(sc+b,tmp+34*b,2); memcpy(q+32*b,tmp+34*b+2,32); } } }
#define RG 4
static void mv_q4r(const mat*m,const act*a,float*y,long r0,long r1){ long nb=m->K/32; const __m512i mk=_mm512_set1_epi8(0xF);
  for(long r=r0;r<r1;r+=RG){ int nr=r1-r<RG?(int)(r1-r):RG; const uint16_t*sc[RG]; const uint8_t*q[RG]; __m512 acc[RG];
    for(int i=0;i<RG;i++){ long rr=r+(i<nr?i:0); sc[i]=(const uint16_t*)(m->p+rr*m->rowbytes); q[i]=m->p+rr*m->rowbytes+nb*2; acc[i]=_mm512_setzero_ps(); }
    for(long g=0;g<nb;g+=16){ int nblk=nb-g<16?(int)(nb-g):16; __mmask16 mk16=(__mmask16)((1u<<nblk)-1); __m512 dxv=_mm512_maskz_loadu_ps(mk16,a->d0+g); __m512 S[RG];
      for(int i=0;i<RG;i++) S[i]=_mm512_mul_ps(_mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mk16,sc[i]+g)),dxv);
      for(int j=0;j<nblk/2;j++){ long p=g/2+j; __m512i xv=_mm512_load_si512(a->q0+64*p), xo=_mm512_load_si512(a->xon+16*p); __m512i idx=_mm512_load_si512(IDXP[j]);
        for(int i=0;i<RG;i++){ __m512i w=_mm512_broadcast_i64x4(_mm256_loadu_si256((const __m256i*)(q[i]+32*p))); w=_mm512_mask_srli_epi16(w,0xFFFF0000u,w,4); w=_mm512_and_si512(w,mk);
          __m512i t=_mm512_dpbusd_epi32(xo,w,xv); acc[i]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(t),_mm512_permutexvar_ps(idx,S[i]),acc[i]); } } }
    for(int i=0;i<nr;i++) y[r+i-r0]=hsum(acc[i]); } }
static void mv_q8r(const mat*m,const act*a,float*y,long r0,long r1){ long nb=m->K/32; const __m512i zero=_mm512_setzero_si512();
  for(long r=r0;r<r1;r+=RG){ int nr=r1-r<RG?(int)(r1-r):RG; const uint16_t*sc[RG]; const int8_t*q[RG]; __m512 acc[RG];
    for(int i=0;i<RG;i++){ long rr=r+(i<nr?i:0); sc[i]=(const uint16_t*)(m->p+rr*m->rowbytes); q[i]=(const int8_t*)(m->p+rr*m->rowbytes+nb*2); acc[i]=_mm512_setzero_ps(); }
    for(long g=0;g<nb;g+=16){ int nblk=nb-g<16?(int)(nb-g):16; __mmask16 mk16=(__mmask16)((1u<<nblk)-1); __m512 dxv=_mm512_maskz_loadu_ps(mk16,a->d0+g); __m512 S[RG];
      for(int i=0;i<RG;i++) S[i]=_mm512_mul_ps(_mm512_cvtph_ps(_mm256_maskz_loadu_epi16(mk16,sc[i]+g)),dxv);
      for(int j=0;j<nblk/2;j++){ long p=g/2+j; __m512i xv=_mm512_load_si512(a->q0+64*p); __m512i idx=_mm512_load_si512(IDXP[j]);
        for(int i=0;i<RG;i++){ __m512i z=_mm512_loadu_si512(q[i]+64*p); __mmask64 ng=_mm512_movepi8_mask(z); __m512i xs=_mm512_mask_sub_epi8(xv,ng,zero,xv);
          __m512i t=_mm512_dpbusd_epi32(zero,_mm512_abs_epi8(z),xs); acc[i]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(t),_mm512_permutexvar_ps(idx,S[i]),acc[i]); } } }
    for(int i=0;i<nr;i++) y[r+i-r0]=hsum(acc[i]); } }
static atomic_long RPN; static long RPTOT;
static void* repack_thread(void*arg){ int t=(int)(long)arg; cpu_set_t s;CPU_ZERO(&s);CPU_SET(t,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s); uint8_t tmp[65536]; uint8_t*big=malloc(16L<<20);
  for(;;){ long i=atomic_fetch_add(&RPN,1); if(i>=NTI) break; tinfo*ti=&TI[i]; if(ti->type!=T_Q4_0&&ti->type!=T_Q8_0) continue;
    long rows=ti->ne[1]*ti->ne[2]*ti->ne[3], rb=rowbytes(ti->type,ti->ne[0]);
    if(ti->type==T_Q4_0){ long R=ti->ne[1], mb=R*rb; int km=strstr(ti->name,"ffn_down_exps")!=0; for(long e=0;e<ti->ne[2];e++) repack_q4t(DATA+ti->off+e*mb,R,ti->ne[0],km,big); }
    else for(long r=0;r<rows;r++) repack_row(DATA+ti->off+r*rb,ti->ne[0],ti->type,tmp); }
  free(big); return 0; }
static void repack_all(int nt){ atomic_store(&RPN,0); pthread_t th[64]; for(int t=0;t<nt;t++) pthread_create(&th[t],0,repack_thread,(void*)(long)t); for(int t=0;t<nt;t++) pthread_join(th[t],0);
  for(long i=0;i<NTI;i++){ if(TI[i].type==T_Q4_0) TI[i].type=strstr(TI[i].name,"ffn_down_exps")?T_Q4TK:T_Q4TR; else if(TI[i].type==T_Q8_0) TI[i].type=T_Q8R; } }
static int needK(int t){ return t==T_Q4_K||t==T_Q6_K; }
static int need0(int t){ return t==T_Q4_0||t==T_Q8_0||t==T_Q4R||t==T_Q8R||t==T_Q4TR; }
// y receives rows [r0,r1): y[r] (absolute index)
static void mvr(const mat*m,const act*a,float*y,long r0,long r1){ if(r1<=r0) return;
  switch(m->type){
    case T_Q4_K: q4k_matvec(m->p+r0*m->rowbytes,a->xp,a->bs32,a->dk,y+r0,r1-r0,m->K/256); break;
    case T_Q6_K: q6k_matvec(m->p+r0*m->rowbytes,a->xq,a->bs16,a->dk,y+r0,r1-r0,m->K/256); break;
    case T_Q4_0: mv_q40(m,a,y+r0,r0,r1); break;
    case T_Q8_0: mv_q80(m,a,y+r0,r0,r1); break;
    case T_Q4R: mv_q4r(m,a,y+r0,r0,r1); break;
    case T_Q4TR: q4t_rows(m->p,m->K/32,a->q0,a->bs0,a->d0,y,r0/16,r1/16); break;
    case T_Q8R: mv_q8r(m,a,y+r0,r0,r1); break;
    case T_F32:  mv_f32(m,a,y+r0,r0,r1); break;
    case T_BF16: mv_bf16(m,a,y+r0,r0,r1); break;
    default: fprintf(stderr,"mv type %d\n",m->type); exit(3); } }
// this thread's share of all rows (row granularity g)
static void mv(const mat*m,const act*a,float*y,int tid,int nt){ if(m->type==T_Q4TR){ long g=m->rows/16; mvr(m,a,y,16*(g*tid/nt),16*(g*(tid+1)/nt)); return; } long u=m->rows; mvr(m,a,y,u*tid/nt,u*(tid+1)/nt); }

// ---------------- weights
typedef struct { int kind; float*norm;
  mat ssm_in, ssm_out; float *conv_w,*conv_b,*A,*Dp,*dt_b,*ssm_norm;            // M
  mat q,k,v,o;                                                                // A
  mat router, lat_dn, lat_up, up_sh, dn_sh; float *probs_b; tinfo *up_e,*dn_e; const uint8_t *up_base,*dn_base;// E
} layer_t;
static layer_t L[NL]; static mat OUTW; static float*ONORM; static tinfo*TEMB;
static void bind_model(){ char n[128];
  tinfo*hc=need("blk.0.attn_norm.weight"); (void)hc;
  for(int l=0;l<NL;l++){ layer_t*y=&L[l]; sprintf(n,"blk.%d.attn_norm.weight",l); y->norm=F(n);
    sprintf(n,"blk.%d.ssm_in.weight",l); if(find(n)){ y->kind='M'; y->ssm_in=M(n);
      sprintf(n,"blk.%d.ssm_out.weight",l); y->ssm_out=M(n); sprintf(n,"blk.%d.ssm_conv1d.weight",l); y->conv_w=F(n); sprintf(n,"blk.%d.ssm_conv1d.bias",l); y->conv_b=F(n);
      sprintf(n,"blk.%d.ssm_a",l); y->A=F(n); sprintf(n,"blk.%d.ssm_d",l); y->Dp=F(n); sprintf(n,"blk.%d.ssm_dt.bias",l); y->dt_b=F(n); sprintf(n,"blk.%d.ssm_norm.weight",l); y->ssm_norm=F(n);
      if(y->ssm_in.rows!=DINP||y->ssm_in.K!=D||y->ssm_out.K!=DIN){fprintf(stderr,"mamba dims\n");exit(4);} continue; }
    sprintf(n,"blk.%d.attn_q.weight",l); if(find(n)){ y->kind='A'; y->q=M(n); sprintf(n,"blk.%d.attn_k.weight",l); y->k=M(n); sprintf(n,"blk.%d.attn_v.weight",l); y->v=M(n); sprintf(n,"blk.%d.attn_output.weight",l); y->o=M(n);
      if(y->q.rows!=NH*HD||y->k.rows!=NKV*HD){fprintf(stderr,"attn dims\n");exit(4);} continue; }
    y->kind='E'; sprintf(n,"blk.%d.ffn_gate_inp.weight",l); y->router=M(n); sprintf(n,"blk.%d.exp_probs_b.bias",l); y->probs_b=F(n);
    sprintf(n,"blk.%d.ffn_latent_down.weight",l); y->lat_dn=M(n); sprintf(n,"blk.%d.ffn_latent_up.weight",l); y->lat_up=M(n);
    sprintf(n,"blk.%d.ffn_up_shexp.weight",l); y->up_sh=M(n); sprintf(n,"blk.%d.ffn_down_shexp.weight",l); y->dn_sh=M(n);
    sprintf(n,"blk.%d.ffn_up_exps.weight",l); y->up_e=need(n); sprintf(n,"blk.%d.ffn_down_exps.weight",l); y->dn_e=need(n); y->up_base=DATA+y->up_e->off; y->dn_base=DATA+y->dn_e->off;
    if(y->up_e->ne[0]!=LAT||y->up_e->ne[1]!=FFE||y->up_e->ne[2]!=NEXP||y->dn_e->ne[0]!=FFE||y->router.rows!=NEXP||y->up_sh.rows!=FFS){fprintf(stderr,"moe dims l%d\n",l);exit(4);}
    if(y->up_e->type!=T_Q4TR||y->dn_e->type!=T_Q4TK){fprintf(stderr,"experts must be Q4_0 (got %d)\n",y->up_e->type);exit(4);} }
  if(!getenv("ROUTER32")) for(int l=0;l<NL;l++) if(L[l].kind=='E' && L[l].router.type==T_F32){ mat*r=&L[l].router; long n=r->rows*r->K; uint16_t*b=aligned_alloc(64,2*n); const uint32_t*f=(const uint32_t*)r->p;
      for(long i=0;i<n;i++){ uint32_t u=f[i]; u+=0x7FFF+((u>>16)&1); b[i]=u>>16; } r->p=(const uint8_t*)b; r->type=T_BF16; r->rowbytes=2*r->K; }
  OUTW=M("output.weight"); ONORM=F("output_norm.weight"); TEMB=need("token_embd.weight"); }

// ---------------- threads
static int NT; static atomic_int bc,bg;
static struct { _Atomic int v; char pad[60]; } ARRV[64] __attribute__((aligned(64))); static _Atomic int RELV __attribute__((aligned(64))); static __thread int TID, MYGEN;
static int BAR_OLD=0;
static void barrier(){ if(BAR_OLD){ int g=atomic_load_explicit(&bg,memory_order_acquire); if(atomic_fetch_add(&bc,1)==NT-1){atomic_store(&bc,0);atomic_fetch_add(&bg,1);} else while(atomic_load_explicit(&bg,memory_order_acquire)==g) _mm_pause(); return; }
  int g=++MYGEN; atomic_store_explicit(&ARRV[TID].v,g,memory_order_release);
  if(TID==0){ for(int t=1;t<NT;t++) while(atomic_load_explicit(&ARRV[t].v,memory_order_acquire)<g) _mm_pause(); atomic_store_explicit(&RELV,g,memory_order_release); }
  else while(atomic_load_explicit(&RELV,memory_order_acquire)<g) _mm_pause(); }

// ---------------- state
static float X[D] __attribute__((aligned(64))), XN[D] __attribute__((aligned(64))), BUF[DINP] __attribute__((aligned(64))), Y8[DIN] __attribute__((aligned(64)));
static float LOGITS[VOCAB] __attribute__((aligned(64)));
static float *CONVS[NL], *SSMS[NL];
#define SPECT 8
static float *CONVB[NL][2], *SSMB[NL][2]; static int CURB=0, SPECREC=0, SPECHOLD=0;     // double-buffered Mamba state (prefill reads CURB, writes CURB^1)
static float *RAWX[NL], *POSTX[NL], *DTS[NL], *DAS[NL];   // per Mamba layer, per verify row: raw conv input, post-conv xBC, dt, dA       // conv state [CONVC][3], ssm state [NSH][SHD][DS]
static float *KC[NL+1], *VC[NL+1];            // [MAXP][NKV*HD]
static float QV[NH*HD] __attribute__((aligned(64))), ATT[NH*HD] __attribute__((aligned(64)));
static float RL[NEXP], LATV[LAT] __attribute__((aligned(64))), HSH[FFS] __attribute__((aligned(64))), SHO[D] __attribute__((aligned(64)));
static float *HE;                         // [TOPK][FFE] expert hidden
static float YE[TOPK][LAT] __attribute__((aligned(64))), MOEL[LAT] __attribute__((aligned(64))), MOEU[D] __attribute__((aligned(64)));
static act AX, AY, AL, AH[TOPK], AS, AM;    // input acts: x-norm, mamba y, latent, expert hidden, shared hidden, moe latent
static float GSS[64];
static double PT[8];                      // per-kind time (thread 0)
static int SEL[64][TOPK]; static float SELW[64][TOPK];

static void rmsnorm_slice(float*o,const float*x,const float*w,int n,int tid,int nt,float*scratch){ // computes full sum redundantly (cheap), writes slice
  double s=0; for(int i=0;i<n;i++) s+=(double)x[i]*x[i]; float r=1.f/sqrtf((float)(s/n)+EPS); int a=n*tid/nt,b=n*(tid+1)/nt; for(int i=a;i<b;i++) o[i]=x[i]*r*w[i]; (void)scratch; }
static inline float siluf(float v){ return v/(1.f+expf(-v)); }
static inline float softplusf(float v){ return v>20.f?v:log1pf(expf(v)); }
// 16-lane exp: 2^(x log2e) = scalef(poly(r), n), r = (t-n) ln2, degree-6 Taylor (|r| <= 0.347, rel err ~1e-7)
static inline __m512 vexp(__m512 x){ x=_mm512_max_ps(_mm512_min_ps(x,_mm512_set1_ps(88.f)),_mm512_set1_ps(-88.f));
  __m512 t=_mm512_mul_ps(x,_mm512_set1_ps(1.4426950408889634f)); __m512 n=_mm512_roundscale_ps(t,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
  __m512 r=_mm512_mul_ps(_mm512_sub_ps(t,n),_mm512_set1_ps(0.6931471805599453f));
  __m512 p=_mm512_set1_ps(1.f/720); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/120)); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/24)); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/6));
  p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(0.5f)); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f)); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f)); return _mm512_scalef_ps(p,n); }
static inline __m512 vsilu(__m512 x){ return _mm512_div_ps(x,_mm512_add_ps(_mm512_set1_ps(1.f),vexp(_mm512_sub_ps(_mm512_setzero_ps(),x)))); }

static void embed(int tok){ const uint8_t*row=DATA+TEMB->off+(long)tok*rowbytes(TEMB->type,D);
  if(TEMB->type==T_Q8_0){ for(int b=0;b<D/32;b++){ const uint8_t*blk=row+34*b; float d=h2f(*(const uint16_t*)blk); for(int i=0;i<32;i++) X[b*32+i]=d*(int8_t)blk[2+i]; } }
  else if(TEMB->type==T_Q8R){ const uint16_t*sc=(const uint16_t*)row; const int8_t*q=(const int8_t*)(row+D/32*2); for(int i=0;i<D;i++) X[i]=h2f(sc[i/32])*q[i]; }
  else if(TEMB->type==T_BF16){ for(int i=0;i<D;i++) X[i]=bf2f(((const uint16_t*)row)[i]); }
  else if(TEMB->type==T_F32){ memcpy(X,row,4*D); }
  else { fprintf(stderr,"embd type %d\n",TEMB->type); exit(3); } }

static void layer_mamba(layer_t*y,int l,int pos,int tid){ (void)pos;
  rmsnorm_slice(XN,X,y->norm,D,tid,NT,0); barrier();
  prep(&AX,XN,D,needK(y->ssm_in.type),need0(y->ssm_in.type),tid,NT); barrier();
  mv(&y->ssm_in,&AX,BUF,tid,NT); barrier();
  // conv over xBC channels (+ state update), silu
  float*xbc=BUF+DIN, *cs=CONVS[l];
  { int nv=CONVC/16, a=16*(nv*tid/NT), b=16*(nv*(tid+1)/NT);
    const __m512i i3=_mm512_mullo_epi32(_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),_mm512_set1_epi32(3)), i4=_mm512_slli_epi32(_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),2);
    for(int c=a;c<b;c+=16){ float*s=cs+3*c; const float*wp=y->conv_w+4*c; __m512 s0=_mm512_i32gather_ps(i3,s,4),s1=_mm512_i32gather_ps(i3,s+1,4),s2=_mm512_i32gather_ps(i3,s+2,4), in=_mm512_loadu_ps(xbc+c);
      __m512 o=_mm512_fmadd_ps(in,_mm512_i32gather_ps(i4,wp+3,4),_mm512_fmadd_ps(s2,_mm512_i32gather_ps(i4,wp+2,4),_mm512_fmadd_ps(s1,_mm512_i32gather_ps(i4,wp+1,4),_mm512_fmadd_ps(s0,_mm512_i32gather_ps(i4,wp,4),_mm512_loadu_ps(y->conv_b+c)))));
      _mm512_i32scatter_ps(s,i3,s1,4); _mm512_i32scatter_ps(s+1,i3,s2,4); _mm512_i32scatter_ps(s+2,i3,in,4); _mm512_storeu_ps(xbc+c,vsilu(o)); } }
  barrier();
  // scan: thread owns heads [h0,h1)
  { int h0=NSH*tid/NT,h1=NSH*(tid+1)/NT; const float*xs=xbc,*Bv=xbc+DIN,*Cv=xbc+DIN+NG*DS,*dtv=BUF+2*DIN+2*NG*DS,*z=BUF; double ss=0;
    for(int h=h0;h<h1;h++){ float dt=softplusf(dtv[h]+y->dt_b[h]); float dA=expf(dt*y->A[h]); int g=h/(NSH/NG); const float*B=Bv+g*DS,*C=Cv+g*DS; float*S=SSMS[l]+(long)h*SHD*DS;
      __m512 vB[8],vC[8]; for(int j=0;j<8;j++){ vB[j]=_mm512_loadu_ps(B+16*j); vC[j]=_mm512_loadu_ps(C+16*j); } __m512 vdA=_mm512_set1_ps(dA);
      float sz[SHD] __attribute__((aligned(64))); for(int j=0;j<SHD;j+=16) _mm512_store_ps(sz+j,vsilu(_mm512_loadu_ps(z+h*SHD+j)));
      for(int i=0;i<SHD;i++){ int ii=h*SHD+i; float xv=xs[ii]; __m512 xdt=_mm512_set1_ps(xv*dt); __m512 acc=_mm512_setzero_ps(); float*s=S+i*DS;
        for(int j=0;j<8;j++){ __m512 sv=_mm512_fmadd_ps(_mm512_load_ps(s+16*j),vdA,_mm512_mul_ps(vB[j],xdt)); _mm512_store_ps(s+16*j,sv); acc=_mm512_fmadd_ps(sv,vC[j],acc); }
        float yv=hsum(acc)+xv*y->Dp[h]; yv*=sz[i]; Y8[ii]=yv; ss+=(double)yv*yv; } }
    GSS[tid]=(float)ss; }
  barrier();
  // grouped rms norm (group = 1024 dims = 16 heads); thread slice is within one group when NT divides 128 & NT>=8
  { int a=DIN*tid/NT,b=DIN*(tid+1)/NT;
    for(int i=a;i<b;i++){ int g=i/(DIN/NG); (void)g; }
    // compute group sums from per-thread partials: thread t covers heads [NSH*t/NT, NSH*(t+1)/NT)
    for(int i=a;i<b;){ int g=i/(DIN/NG); double s=0; for(int t=0;t<NT;t++){ int ha=NSH*t/NT, hb=NSH*(t+1)/NT; if(ha/(NSH/NG)==g && (hb-1)/(NSH/NG)==g) s+=GSS[t]; }
      float r=1.f/sqrtf((float)(s/(DIN/NG))+EPS); int e=(g+1)*(DIN/NG); if(e>b)e=b; for(;i<e;i++) Y8[i]*=r*y->ssm_norm[i]; } }
  barrier();
  prep(&AY,Y8,DIN,needK(y->ssm_out.type),need0(y->ssm_out.type),tid,NT); barrier();
  { long r0=D*tid/NT,r1=D*(tid+1)/NT; mvr(&y->ssm_out,&AY,XN,r0,r1); for(long i=r0;i<r1;i++) X[i]+=XN[i]; }
  barrier(); }

static void layer_attn(layer_t*y,int l,int pos,int tid){
  rmsnorm_slice(XN,X,y->norm,D,tid,NT,0); barrier();
  prep(&AX,XN,D,needK(y->q.type),need0(y->q.type),tid,NT); barrier();
  mv(&y->q,&AX,QV,tid,NT); mv(&y->k,&AX,KC[l]+(long)pos*NKV*HD,tid,NT); mv(&y->v,&AX,VC[l]+(long)pos*NKV*HD,tid,NT); barrier();
  { int h0=NH*tid/NT,h1=NH*(tid+1)/NT; float sc=1.f/sqrtf((float)HD); static __thread float*S; if(!S) S=aligned_alloc(64,4*MAXP);
    for(int h=h0;h<h1;h++){ int g=h/(NH/NKV); const float*q=QV+h*HD; float mx=-1e30f;
      for(int p=0;p<=pos;p++){ const float*k=KC[l]+(long)p*NKV*HD+g*HD; __m512 a=_mm512_setzero_ps(); for(int i=0;i<HD;i+=16) a=_mm512_fmadd_ps(_mm512_loadu_ps(q+i),_mm512_loadu_ps(k+i),a); S[p]=hsum(a)*sc; if(S[p]>mx)mx=S[p]; }
      float se=0; { __m512 vm=_mm512_set1_ps(mx), acc=_mm512_setzero_ps(); int np=pos+1, p=0; for(;p+16<=np;p+=16){ __m512 e=vexp(_mm512_sub_ps(_mm512_loadu_ps(S+p),vm)); _mm512_storeu_ps(S+p,e); acc=_mm512_add_ps(acc,e); } se=hsum(acc); for(;p<np;p++){ S[p]=expf(S[p]-mx); se+=S[p]; } } float inv=1.f/se;
      __m512 o[8]; for(int j=0;j<8;j++) o[j]=_mm512_setzero_ps();
      for(int p=0;p<=pos;p++){ const float*v=VC[l]+(long)p*NKV*HD+g*HD; __m512 w=_mm512_set1_ps(S[p]*inv); for(int j=0;j<8;j++) o[j]=_mm512_fmadd_ps(w,_mm512_loadu_ps(v+16*j),o[j]); }
      for(int j=0;j<8;j++) _mm512_storeu_ps(ATT+h*HD+16*j,o[j]); } }
  barrier();
  prep(&AY,ATT,NH*HD,needK(y->o.type),need0(y->o.type),tid,NT); barrier();
  { long r0=D*tid/NT,r1=D*(tid+1)/NT; mvr(&y->o,&AY,XN,r0,r1); for(long i=r0;i<r1;i++) X[i]+=XN[i]; }
  barrier(); }

static void topk_sel(const float*logit,const float*bias,int*sel,float*w){ float pr[NEXP],sc[NEXP]; for(int e=0;e<NEXP;e++){ pr[e]=1.f/(1.f+expf(-logit[e])); sc[e]=pr[e]+bias[e]; }
  for(int k=0;k<TOPK;k++){ int b=-1; float bv=-1e30f; for(int e=0;e<NEXP;e++) if(sc[e]>bv){bv=sc[e];b=e;} sel[k]=b; w[k]=pr[b]; sc[b]=-1e30f; }
  float s=0; for(int k=0;k<TOPK;k++) s+=w[k]; if(s<6.103515625e-5f) s=6.103515625e-5f; for(int k=0;k<TOPK;k++) w[k]=w[k]/s*WSCALE; }

static float YP[64][LAT] __attribute__((aligned(64)));
static void experts_phase(layer_t*y,int tid,const int*sel,const float*selw){ const int U=FFE/64; long nu=(long)TOPK*U, u0=nu*tid/NT,u1=nu*(tid+1)/NT;
  float*yp=YP[tid]; memset(yp,0,4*LAT); long mbu=(long)FFE*rowbytes(T_Q4_0,LAT), mbd=(long)LAT*rowbytes(T_Q4_0,FFE);
  float h[64] __attribute__((aligned(64))); int8_t hq[64] __attribute__((aligned(64))); int32_t hs[2]; float hd[2];
  for(long u=u0;u<u1;u++){ int k=u/U, c=u%U; int e=sel[k];
    const uint8_t*up=y->up_base+(long)e*mbu; q4t_rows(up,LAT/32,AL.q0,AL.bs0,AL.d0,h-64*c,4*c,4*c+4);
    for(int b=0;b<2;b++){ float am=0; for(int i=0;i<32;i++){ float v=h[32*b+i]>0?h[32*b+i]:0; v*=v; h[32*b+i]=v; if(v>am)am=v; } float d=am/127.f,id=d?1.f/d:0; hd[b]=d; int sb=0;
      for(int i=0;i<32;i++){ int v=(int)lrintf(h[32*b+i]*id); v=v>127?127:v; hq[32*b+i]=v; sb+=v; } hs[b]=sb; }
    q4t_slice(y->dn_base+(long)e*mbd,LAT,c,hq,hs,hd,selw[k],yp); } }
static void layer_moe(layer_t*y,int l,int pos,int tid){ (void)pos; (void)l;
  rmsnorm_slice(XN,X,y->norm,D,tid,NT,0); barrier();
  int nK=needK(y->lat_dn.type)|needK(y->up_sh.type), n0=need0(y->lat_dn.type)|need0(y->up_sh.type);
  prep(&AX,XN,D,nK,n0,tid,NT); barrier();
  // P1: router (f32), latent down, shared up
  mv(&y->router,&AX,RL,tid,NT); mv(&y->lat_dn,&AX,LATV,tid,NT); mv(&y->up_sh,&AX,HSH,tid,NT); barrier();
  // P1b: relu^2 + quantize shared hidden and latent; every thread selects experts (identical result)
  { int a=FFS*tid/NT,b=FFS*(tid+1)/NT; for(int i=a;i<b;i++){ float v=HSH[i]>0?HSH[i]:0; HSH[i]=v*v; } }
  topk_sel(RL,y->probs_b,SEL[tid],SELW[tid]);
  barrier();
  prep(&AL,LATV,LAT,0,1,tid,NT); prep(&AS,HSH,FFS,needK(y->dn_sh.type),need0(y->dn_sh.type),tid,NT); barrier();
  // P2: fused experts (up -> relu^2 -> quantize -> down slice, per 64 hidden units) + shared down
  experts_phase(y,tid,SEL[tid],SELW[tid]); mv(&y->dn_sh,&AS,SHO,tid,NT);
  barrier();
  // P4: reduce per-thread partials into the latent
  { int a=LAT*tid/NT,b=LAT*(tid+1)/NT; for(int j=a;j<b;j++){ float s=0; for(int t=0;t<NT;t++) s+=YP[t][j]; MOEL[j]=s; } }
  barrier();
  prep(&AM,MOEL,LAT,needK(y->lat_up.type),need0(y->lat_up.type),tid,NT); barrier();
  // P5: latent up + shared + residual
  { long r0=D*tid/NT,r1=D*(tid+1)/NT; mvr(&y->lat_up,&AM,MOEU,r0,r1); for(long i=r0;i<r1;i++) X[i]+=MOEU[i]+SHO[i]; }
  barrier(); }

static void forward(int tok,int pos,int tid,int want_logits){
  if(tid==0) embed(tok); barrier();
  for(int l=0;l<NL;l++){ double t0=tid==0?now():0; layer_t*y=&L[l];
    if(y->kind=='M') layer_mamba(y,l,pos,tid); else if(y->kind=='A') layer_attn(y,l,pos,tid); else layer_moe(y,l,pos,tid);
    if(tid==0) PT[y->kind=='M'?0:y->kind=='A'?1:2]+=now()-t0; }
  if(!want_logits) return;
  double t0=tid==0?now():0;
  rmsnorm_slice(XN,X,ONORM,D,tid,NT,0); barrier(); prep(&AX,XN,D,needK(OUTW.type),need0(OUTW.type),tid,NT); barrier();
  mv(&OUTW,&AX,LOGITS,tid,NT); barrier();
  if(tid==0) PT[3]+=now()-t0; }

// ---------------- driver
// =====================================================================================================================
// Batched prefill: T prompt tokens per pass. Weights are 16-row tiles; one unpacked tile serves 8 tokens (int8 VNNI).
// Tile formats (all: 16 rows x 32 k):
//   P4  = Q4TR tile  [16 f16 scale][256 B nibbles]                 w = (q-8)*s          (latent, expert up)
//   P4K = Q4TK tile  same bytes, k-major tile order                                    (expert down)
//   P4M = from Q4_K, compact: per (rowgroup, 256-superblock) 64 B header [16 d f16][16 dmin f16] + 8 tiles of
//         [16 sc u8][16 m u8][256 B nibbles]; s = d*sc, m = dmin*m computed on the fly (0.578 B/weight)   w = q*s - m
//   P8  = from Q8_0  [16 f16 scale][512 B u8 = w^0x80]              w = (u-128)*s        (attention)
//   router: bf16, [rg][k][16 rows]
// nibble/byte convention: chunk c (64 B), row i, kk: value index 4c+kk (low nibble) and 16+4c+kk (high nibble); P8 chunk c = k 4c..4c+3.
// =====================================================================================================================
enum { P4=1, P4K=2, P4M=3, P8=4, P6=5 };   // P6 = from Q6_K: [16 f32 scale k0-15][16 f32 scale k16-31][512 B u8 q (0..63)], w = s*(q-32)
#ifndef PB
#define PB 512
#endif
#define UWMAX 42
static int UW=7;   // expert work unit = UW x 64 FFE columns (UW divides 42)
typedef struct { int T; long K; int8_t*q; float*d; int32_t*s; int32_t*s16; float*xf; uint16_t*xb; int TP; } actb;   // xb: bf16 copy, block-major [K/32][TP][32]   // q [T][K], d,s [T][K/32], s16 [T][K/16]
static void actb_alloc(actb*a,int T,long K){ a->T=T; a->K=K; a->q=aligned_alloc(64,(long)(T+16)*K+64); memset(a->q,0,(long)(T+16)*K+64); a->d=aligned_alloc(64,4L*T*(K/32)+64); a->s=aligned_alloc(64,4L*T*(K/32)+64); a->s16=aligned_alloc(64,4L*T*(K/16)+64); a->TP=T+16; a->xb=aligned_alloc(64,2L*(T+16)*K+64); memset(a->xb,0,2L*(T+16)*K+64); }
static void actb_quant(actb*a,const float*x,long ldx,long K,int t0,int t1){ a->K=K; a->xf=(float*)x; long nb=K/32;
  for(int t=t0;t<t1;t++){ const float*xr=x+(long)t*ldx; int8_t*q=a->q+(long)t*K; uint16_t*xbr=a->xb+(long)t*K;
    (void)xbr; for(long k=0;k<K;k+=32) _mm512_store_si512(a->xb+((k/32)*(long)a->TP+t)*32,(__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(xr+k+16),_mm512_loadu_ps(xr+k)));
    for(long b=0;b<nb;b++){ __m512 v0=_mm512_loadu_ps(xr+32*b), v1=_mm512_loadu_ps(xr+32*b+16); float am=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0),_mm512_abs_ps(v1)));
      float d=am/127.f,id=d?1.f/d:0; __m512 vid=_mm512_set1_ps(id); const __m512i lo=_mm512_set1_epi32(-127), hi=_mm512_set1_epi32(127);
      __m512i q0=_mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v0,vid)),lo),hi), q1=_mm512_min_epi32(_mm512_max_epi32(_mm512_cvtps_epi32(_mm512_mul_ps(v1,vid)),lo),hi);
      _mm_storeu_si128((__m128i*)(q+32*b),_mm512_cvtsepi32_epi8(q0)); _mm_storeu_si128((__m128i*)(q+32*b+16),_mm512_cvtsepi32_epi8(q1));
      int h0=_mm512_reduce_add_epi32(q0), h1=_mm512_reduce_add_epi32(q1); a->d[(long)t*nb+b]=d; a->s[(long)t*nb+b]=h0+h1;
      a->s16[(long)t*2*nb+2*b]=h0; a->s16[(long)t*2*nb+2*b+1]=h1; } } }
static inline void p4m_scales(const uint8_t*t,long b,__m512*sc,__m512*mn){ const uint8_t*h=t-64-(b&7)*288;
  __m512 d=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)h)), dm=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(h+32)));
  *sc=_mm512_mul_ps(d,_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)t)))); *mn=_mm512_mul_ps(dm,_mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(t+16))))); }
static inline const uint8_t* tile_at(int fmt,const uint8_t*p,long R,long nb,long rg,long b){
  switch(fmt){ case P4: return p+(rg*nb+b)*288; case P4K: return p+(((b>>1)*(R/16)+rg)*2+(b&1))*288; case P4M: return p+(rg*(nb/8)+(b>>3))*2368+64+(b&7)*288; case P6: return p+(rg*nb+b)*640; default: return p+(rg*nb+b)*544; } }
// Y[yrow(i)][(rg-rgbase)*16 .. +16] (+)= tw[i] * sum_{b in [b0,b1)} tile(rg,b) . X[xrow(i)] blocks (b - xb0)
static void gemm_t(int fmt,const uint8_t*p,long R,long K,long rg0,long rg1,long rgbase,long b0,long b1,long xb0,const actb*X,const int*xrows,const int*yrows,int n,
                   float*Y,long ldy,int accum,const float*tw){
  const __m512i mk=_mm512_set1_epi8(0xF); long nb=K/32, xnb=X->K/32;
  for(long rg=rg0;rg<rg1;rg++) for(int i0=0;i0<n;i0+=8){ int nj=n-i0<8?n-i0:8; __m512 acc[8]; for(int j=0;j<8;j++) acc[j]=_mm512_setzero_ps();
      const int32_t*xq[8]; const float*xd[8]; const int32_t*xs[8]; const int32_t*xh[8];
      for(int j=0;j<8;j++){ int r=xrows?xrows[i0+(j<nj?j:0)]:i0+(j<nj?j:0); xq[j]=(const int32_t*)(X->q+(long)r*X->K); xd[j]=X->d+(long)r*xnb; xs[j]=X->s+(long)r*xnb; xh[j]=X->s16+(long)r*2*xnb; }
      for(long b=b0;b<b1;b++){ const uint8_t*t=tile_at(fmt,p,R,nb,rg,b); long xb=b-xb0; __m512i W[8]; __m512 sc,mn=_mm512_setzero_ps();
        if(fmt==P8){ for(int c=0;c<8;c++) W[c]=_mm512_loadu_si512(t+32+64*c); sc=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t)); }
        else if(fmt==P6){ for(int c=0;c<8;c++) W[c]=_mm512_loadu_si512(t+128+64*c); sc=_mm512_loadu_ps((const float*)t); mn=_mm512_loadu_ps((const float*)t+16); }
        else { const uint8_t*nib=t+32; for(int c=0;c<4;c++){ __m512i w=_mm512_loadu_si512(nib+64*c); W[c]=_mm512_and_si512(w,mk); W[4+c]=_mm512_and_si512(_mm512_srli_epi16(w,4),mk); }
          if(fmt==P4M) p4m_scales(t,b,&sc,&mn); else sc=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t)); }
        for(int j=0;j<nj;j++){ const int32_t*x=xq[j]+xb*8; __m512i d0=_mm512_setzero_si512(),d1=_mm512_setzero_si512();
          d0=_mm512_dpbusd_epi32(d0,W[0],_mm512_set1_epi32(x[0])); d1=_mm512_dpbusd_epi32(d1,W[4],_mm512_set1_epi32(x[4]));
          d0=_mm512_dpbusd_epi32(d0,W[1],_mm512_set1_epi32(x[1])); d1=_mm512_dpbusd_epi32(d1,W[5],_mm512_set1_epi32(x[5]));
          d0=_mm512_dpbusd_epi32(d0,W[2],_mm512_set1_epi32(x[2])); d1=_mm512_dpbusd_epi32(d1,W[6],_mm512_set1_epi32(x[6]));
          d0=_mm512_dpbusd_epi32(d0,W[3],_mm512_set1_epi32(x[3])); d1=_mm512_dpbusd_epi32(d1,W[7],_mm512_set1_epi32(x[7]));
          __m512i dd=_mm512_add_epi32(d0,d1); float dx=xd[j][xb]; int sx=xs[j][xb];
          if(fmt==P6){ __m512 ga=_mm512_cvtepi32_ps(_mm512_sub_epi32(d0,_mm512_set1_epi32(32*xh[j][2*xb]))), gb=_mm512_cvtepi32_ps(_mm512_sub_epi32(d1,_mm512_set1_epi32(32*xh[j][2*xb+1])));
            __m512 vdx=_mm512_set1_ps(dx); acc[j]=_mm512_fmadd_ps(_mm512_mul_ps(ga,vdx),sc,acc[j]); acc[j]=_mm512_fmadd_ps(_mm512_mul_ps(gb,vdx),mn,acc[j]); }
          else if(fmt==P4M){ __m512 g=_mm512_mul_ps(_mm512_cvtepi32_ps(dd),_mm512_set1_ps(dx)); acc[j]=_mm512_fmadd_ps(g,sc,acc[j]); acc[j]=_mm512_fnmadd_ps(mn,_mm512_set1_ps(dx*(float)sx),acc[j]); }
          else { int off=fmt==P8?128*sx:8*sx; __m512 g=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(dd,_mm512_set1_epi32(off))),_mm512_set1_ps(dx)); acc[j]=_mm512_fmadd_ps(g,sc,acc[j]); } } }
      for(int j=0;j<nj;j++){ long yr=yrows?yrows[i0+j]:i0+j; float*y=Y+yr*ldy+(rg-rgbase)*16;
        if(accum){ __m512 a=tw?_mm512_mul_ps(acc[j],_mm512_set1_ps(tw[i0+j])):acc[j]; _mm512_storeu_ps(y,_mm512_add_ps(_mm512_loadu_ps(y),a)); } else _mm512_storeu_ps(y,acc[j]); } } }
// router: bf16 tiles [rg][k][16], float activations
static void gemm_rt(const uint16_t*p,long K,long rg0,long rg1,const float*X,long ldx,int T,float*Y,long ldy){
  for(long rg=rg0;rg<rg1;rg++) for(int t0=0;t0<T;t0+=8){ int nj=T-t0<8?T-t0:8; __m512 acc[8]; for(int j=0;j<8;j++) acc[j]=_mm512_setzero_ps(); const uint16_t*w=p+rg*K*16;
    for(long k=0;k<K;k++){ __m512 wf=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w+16*k))),16));
      for(int j=0;j<nj;j++) acc[j]=_mm512_fmadd_ps(wf,_mm512_set1_ps(X[(long)(t0+j)*ldx+k]),acc[j]); }
    for(int j=0;j<nj;j++) _mm512_storeu_ps(Y+(long)(t0+j)*ldy+rg*16,acc[j]); } }

// =====================================================================================================================
// AMX prefill GEMM. Y[token][row] = sum_b dx[t][b] * (scale/min math) * (A_t . B_rows) per 32-k block, exact block math.
//   A tile = activations, signed int8, 16 tokens x 32 k (row-major, loaded straight from the actb rows)
//   B tile = weights, unsigned bytes in VNNI order: 8 rows (k-groups of 4) x 16 weight rows x 4 = our P4/P8/P6 chunk layout
//   TDPBSUD C[token][row] += A(s8) . B(u8); C is rescaled per block into float accumulators (per-block scales stay exact).
// Tiles: 0,1 = C ping/pong (16x64B)   2,3 = A k32 (16x32B)   4 = B k32 (8x64B)   5 = A k16 (16x16B)   6 = B k16 (4x64B)   7 = C k16b
// =====================================================================================================================
#include <sys/syscall.h>
typedef struct __attribute__((packed,aligned(64))) { uint8_t palette, start; uint8_t rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } tilecfg_t;
static int AMX_OK=0, AMXT=64;
static void amx_perm(){ if(syscall(SYS_arch_prctl,0x1023,18)==0) AMX_OK=1; }
static void amx_cfg(){ tilecfg_t c; memset(&c,0,sizeof c); c.palette=1;
  c.rows[0]=16; c.colsb[0]=64; c.rows[1]=16; c.colsb[1]=64; c.rows[2]=16; c.colsb[2]=32; c.rows[3]=16; c.colsb[3]=32;
  c.rows[4]=8; c.colsb[4]=64; c.rows[5]=16; c.colsb[5]=16; c.rows[6]=4; c.colsb[6]=64; c.rows[7]=16; c.colsb[7]=64; _tile_loadconfig(&c); }
#define AMXCH 128
static void gemm_amx(int fmt,const uint8_t*p,long R,long K,long rg0,long rg1,long rgbase,long b0,long b1,long xb0,const actb*X,const int*xrows,const int*yrows,int n,
                     float*Y,long ldy,int accum,const float*tw){
  static __thread uint8_t*AG; static __thread float*ACC; static __thread int32_t*CB; static __thread uint8_t*BB;
  if(!AG){ AG=aligned_alloc(64,(AMXCH+16)*8192L); ACC=aligned_alloc(64,4L*AMXCH*16); CB=aligned_alloc(64,4L*3*256); BB=aligned_alloc(64,1024); }
  const __m512i mk=_mm512_set1_epi8(0xF); long nb=K/32, xnb=X->K/32;
  for(int i0=0;i0<n;i0+=AMXCH){ int nc=n-i0<AMXCH?n-i0:AMXCH, ntg=(nc+15)/16; const uint8_t*Ab; long As;
    if(xrows){ long w=(b1-b0)*32; for(int j=0;j<nc;j++) memcpy(AG+(long)j*w,X->q+(long)xrows[i0+j]*X->K+(b0-xb0)*32,w); Ab=AG; As=w; }
    else { Ab=(const uint8_t*)X->q+(long)i0*X->K+(b0-xb0)*32; As=X->K; }
    for(long rg=rg0;rg<rg1;rg++){ memset(ACC,0,4L*nc*16);
      for(long b=b0;b<b1;b++){ const uint8_t*t=tile_at(fmt,p,R,nb,rg,b); long xb=b-xb0; const uint8_t*Ablk=Ab+(b-b0)*32;
        if(fmt==P6){ // two k16 halves with their own scales, offset 32
          __m512 sA=_mm512_loadu_ps((const float*)t), sB=_mm512_loadu_ps((const float*)t+16);
          for(int g=0;g<ntg;g++){ _tile_zero(0); _tile_zero(7); _tile_loadd(5,Ablk+(long)g*16*As,As); _tile_loadd(6,t+128,64); _tile_dpbsud(0,5,6);
            _tile_loadd(5,Ablk+(long)g*16*As+16,As); _tile_loadd(6,t+128+256,64); _tile_dpbsud(7,5,6); _tile_stored(0,CB,64); _tile_stored(7,CB+256,64);
            int nj=nc-g*16<16?nc-g*16:16;
            for(int j=0;j<nj;j++){ int r=i0+g*16+j, xr=xrows?xrows[r]:r; float dx=X->d[(long)xr*xnb+xb]; const int32_t*h=X->s16+(long)xr*2*xnb+2*xb;
              __m512 fa=_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_load_si512(CB+16*j)),_mm512_set1_ps(32.f*h[0]));
              __m512 fb=_mm512_sub_ps(_mm512_cvtepi32_ps(_mm512_load_si512(CB+256+16*j)),_mm512_set1_ps(32.f*h[1]));
              float*a=ACC+(g*16+j)*16; __m512 v=_mm512_fmadd_ps(fa,sA,_mm512_mul_ps(fb,sB)); _mm512_store_ps(a,_mm512_fmadd_ps(v,_mm512_set1_ps(dx),_mm512_load_ps(a))); } }
          continue; }
        const uint8_t*Bp; __m512 sc,mn=_mm512_setzero_ps();
        if(fmt==P8){ Bp=t+32; sc=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t)); }
        else { const uint8_t*nib=t+32;
          for(int c=0;c<4;c++){ __m512i w=_mm512_loadu_si512(nib+64*c); _mm512_store_si512(BB+64*c,_mm512_and_si512(w,mk)); _mm512_store_si512(BB+256+64*c,_mm512_and_si512(_mm512_srli_epi16(w,4),mk)); }
          Bp=BB; if(fmt==P4M) p4m_scales(t,b,&sc,&mn); else sc=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t)); }
        _tile_loadd(4,Bp,64);
        float off=fmt==P8?128.f:8.f;
        for(int g=0;g<ntg;g+=2){ int two=g+1<ntg;
          _tile_zero(0); _tile_loadd(2,Ablk+(long)g*16*As,As); _tile_dpbsud(0,2,4);
          if(two){ _tile_zero(1); _tile_loadd(3,Ablk+(long)(g+1)*16*As,As); _tile_dpbsud(1,3,4); }
          _tile_stored(0,CB,64); if(two) _tile_stored(1,CB+256,64);
          for(int gg=0;gg<1+two;gg++){ int gi=g+gg, nj=nc-gi*16<16?nc-gi*16:16; const int32_t*cb=CB+256*gg;
            for(int j=0;j<nj;j++){ int r=i0+gi*16+j, xr=xrows?xrows[r]:r; float dx=X->d[(long)xr*xnb+xb]; float sx=(float)X->s[(long)xr*xnb+xb];
              __m512 f=_mm512_cvtepi32_ps(_mm512_load_si512(cb+16*j)); float*a=ACC+(gi*16+j)*16; __m512 acc=_mm512_load_ps(a);
              if(fmt==P4M){ acc=_mm512_fmadd_ps(_mm512_mul_ps(f,_mm512_set1_ps(dx)),sc,acc); acc=_mm512_fnmadd_ps(mn,_mm512_set1_ps(dx*sx),acc); }
              else acc=_mm512_fmadd_ps(_mm512_fmsub_ps(f,_mm512_set1_ps(dx),_mm512_set1_ps(off*sx*dx)),sc,acc);
              _mm512_store_ps(a,acc); } } } }
      for(int j=0;j<nc;j++){ long yr=yrows?yrows[i0+j]:i0+j; float*y=Y+yr*ldy+(rg-rgbase)*16; __m512 a=_mm512_load_ps(ACC+j*16);
        if(accum){ if(tw) a=_mm512_mul_ps(a,_mm512_set1_ps(tw[i0+j])); _mm512_storeu_ps(y,_mm512_add_ps(_mm512_loadu_ps(y),a)); } else _mm512_storeu_ps(y,a); } } } }
// =====================================================================================================================
// AMX-BF16 prefill GEMM: weights dequantized tile by tile to bf16 (scale/min applied, RNE) in the VNNI-pair B layout,
// activations converted to bf16, TDPBF16PS accumulates the whole K in fp32 (no per-block rescale).
// Tiles: 0..3 = C for 4 token groups (16 tokens x 16 rows fp32), 4,6 = A (16 tokens x 32 bf16), 5 = B (16 k-pairs x 16 rows x 2)
// =====================================================================================================================
static int GATHERGEN;   // bumped once per MoE layer: invalidates the per-thread gather cache
static void amx_cfg_bf(){ tilecfg_t c; memset(&c,0,sizeof c); c.palette=1; for(int i=0;i<8;i++){ c.rows[i]=16; c.colsb[i]=64; } _tile_loadconfig(&c); }
static int BT3=1;   // NOBT3=1 selects the v2 tile build
static const short PIL[32] __attribute__((aligned(64)))={0,32,1,33,2,34,3,35,4,36,5,37,6,38,7,39,8,40,9,41,10,42,11,43,12,44,13,45,14,46,15,47};
static inline __m512i bfpair(__m512 a,__m512 b){ __m512i ia=_mm512_castsi256_si512((__m256i)_mm512_cvtneps_pbh(a)), ib=_mm512_castsi256_si512((__m256i)_mm512_cvtneps_pbh(b));
  return _mm512_permutex2var_epi16(ia,_mm512_load_si512(PIL),ib); }
// build the 1 KB bf16 B tile for tile (rg,b) into BB
static inline void bf_btile(int fmt,const uint8_t*t,uint16_t*BB,long b){
  const __m512i mk=_mm512_set1_epi8(0xF), m8=_mm512_set1_epi32(0xFF); __m512i G[8]; __m512 s0,s1,o0,o1;
  if(fmt==P8){ for(int c=0;c<8;c++) G[c]=_mm512_loadu_si512(t+32+64*c); s0=s1=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t)); o0=o1=_mm512_mul_ps(s0,_mm512_set1_ps(128.f)); }
  else if(fmt==P6){ for(int c=0;c<8;c++) G[c]=_mm512_loadu_si512(t+128+64*c); s0=_mm512_loadu_ps((const float*)t); s1=_mm512_loadu_ps((const float*)t+16); o0=_mm512_mul_ps(s0,_mm512_set1_ps(32.f)); o1=_mm512_mul_ps(s1,_mm512_set1_ps(32.f)); }
  else { const uint8_t*nib=t+32; for(int c=0;c<4;c++){ __m512i w=_mm512_loadu_si512(nib+64*c); G[c]=_mm512_and_si512(w,mk); G[4+c]=_mm512_and_si512(_mm512_srli_epi16(w,4),mk); }
    if(fmt==P4M){ p4m_scales(t,b,&s0,&o0); s1=s0; o1=o0; } else { s0=s1=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t)); o0=o1=_mm512_mul_ps(s0,_mm512_set1_ps(8.f)); } }
  for(int j=0;j<8;j++){ __m512 s=j<4?s0:s1, o=j<4?o0:o1; __m512i g=G[j];
    __m512 w0=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(g,m8)),s,o), w1=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(g,8),m8)),s,o);
    __m512 w2=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_and_si512(_mm512_srli_epi32(g,16),m8)),s,o), w3=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_srli_epi32(g,24)),s,o);
    _mm512_store_si512(BB+32*(2*j),bfpair(w0,w1)); _mm512_store_si512(BB+32*(2*j+1),bfpair(w2,w3)); } }
// v3 tile build: each output tile row m = k-pair (2m,2m+1) is 32 bf16 = rows 0..15 x 2.  The bytes for rows 0..7 / 8..15 are
// gathered with one zero-masked VPERMB each straight into int32 lanes in pair order, converted, scaled, and packed with one
// VCVTNE2PS2BF16. Same float math as bf_btile (cvt, fmsub, RNE) so the tiles are bit-identical.
static const uint8_t BTIX[4][64] __attribute__((aligned(64)))={
 {0,0,0,0,1,0,0,0,4,0,0,0,5,0,0,0,8,0,0,0,9,0,0,0,12,0,0,0,13,0,0,0,16,0,0,0,17,0,0,0,20,0,0,0,21,0,0,0,24,0,0,0,25,0,0,0,28,0,0,0,29,0,0,0},
 {32,0,0,0,33,0,0,0,36,0,0,0,37,0,0,0,40,0,0,0,41,0,0,0,44,0,0,0,45,0,0,0,48,0,0,0,49,0,0,0,52,0,0,0,53,0,0,0,56,0,0,0,57,0,0,0,60,0,0,0,61,0,0,0},
 {2,0,0,0,3,0,0,0,6,0,0,0,7,0,0,0,10,0,0,0,11,0,0,0,14,0,0,0,15,0,0,0,18,0,0,0,19,0,0,0,22,0,0,0,23,0,0,0,26,0,0,0,27,0,0,0,30,0,0,0,31,0,0,0},
 {34,0,0,0,35,0,0,0,38,0,0,0,39,0,0,0,42,0,0,0,43,0,0,0,46,0,0,0,47,0,0,0,50,0,0,0,51,0,0,0,54,0,0,0,55,0,0,0,58,0,0,0,59,0,0,0,62,0,0,0,63,0,0,0}};
static const int SPLO[16] __attribute__((aligned(64)))={0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7}, SPHI[16] __attribute__((aligned(64)))={8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15};
static inline void bf_btile3(int fmt,const uint8_t*t,uint16_t*BB,long b){
  const __m512i mk=_mm512_set1_epi8(0xF); __m512i G[8]; __m512 s0,s1,o0,o1; const __mmask64 M=0x1111111111111111ULL;
  if(fmt==P8){ for(int c=0;c<8;c++) G[c]=_mm512_loadu_si512(t+32+64*c); s0=s1=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t)); o0=o1=_mm512_mul_ps(s0,_mm512_set1_ps(128.f)); }
  else if(fmt==P6){ for(int c=0;c<8;c++) G[c]=_mm512_loadu_si512(t+128+64*c); s0=_mm512_loadu_ps((const float*)t); s1=_mm512_loadu_ps((const float*)t+16); o0=_mm512_mul_ps(s0,_mm512_set1_ps(32.f)); o1=_mm512_mul_ps(s1,_mm512_set1_ps(32.f)); }
  else { const uint8_t*nib=t+32; for(int c=0;c<4;c++){ __m512i w=_mm512_loadu_si512(nib+64*c); G[c]=_mm512_and_si512(w,mk); G[4+c]=_mm512_and_si512(_mm512_srli_epi16(w,4),mk); }
    if(fmt==P4M){ p4m_scales(t,b,&s0,&o0); s1=s0; o1=o0; } else { s0=s1=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t)); o0=o1=_mm512_mul_ps(s0,_mm512_set1_ps(8.f)); } }
  const __m512i plo=_mm512_load_si512(SPLO), phi=_mm512_load_si512(SPHI);
  __m512 sl0=_mm512_permutexvar_ps(plo,s0), sh0=_mm512_permutexvar_ps(phi,s0), ol0=_mm512_permutexvar_ps(plo,o0), oh0=_mm512_permutexvar_ps(phi,o0);
  __m512 sl1=sl0, sh1=sh0, ol1=ol0, oh1=oh0;
  if(fmt==P6){ sl1=_mm512_permutexvar_ps(plo,s1); sh1=_mm512_permutexvar_ps(phi,s1); ol1=_mm512_permutexvar_ps(plo,o1); oh1=_mm512_permutexvar_ps(phi,o1); }
  const __m512i x0=_mm512_load_si512(BTIX[0]), x1=_mm512_load_si512(BTIX[1]), x2=_mm512_load_si512(BTIX[2]), x3=_mm512_load_si512(BTIX[3]);
  for(int j=0;j<8;j++){ __m512i g=G[j]; __m512 sl=j<4?sl0:sl1, sh=j<4?sh0:sh1, ol=j<4?ol0:ol1, oh=j<4?oh0:oh1;
    __m512 a0=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_maskz_permutexvar_epi8(M,x0,g)),sl,ol), a1=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_maskz_permutexvar_epi8(M,x1,g)),sh,oh);
    __m512 c0=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_maskz_permutexvar_epi8(M,x2,g)),sl,ol), c1=_mm512_fmsub_ps(_mm512_cvtepi32_ps(_mm512_maskz_permutexvar_epi8(M,x3,g)),sh,oh);
    _mm512_store_si512(BB+32*(2*j),(__m512i)_mm512_cvtne2ps_pbh(a1,a0)); _mm512_store_si512(BB+32*(2*j+1),(__m512i)_mm512_cvtne2ps_pbh(c1,c0)); } }
// v2: B tiles for a row group are built once into an L2-resident cache and reused by every token chunk;
// activations come pre-converted to bf16 (actb.xb); tiles 0..4 = C (80 tokens), 5,6 = A ping-pong, 7 = B.
#define BFCH 80
static void gemm_bf(int fmt,const uint8_t*p,long R,long K,long rg0,long rg1,long rgbase,long b0,long b1,long xb0,const actb*X,const int*xrows,const int*yrows,int n,
                    float*Y,long ldy,int accum,const float*tw){
  static __thread uint16_t*BC,*AG; static __thread float*CB,*CP;
  if(!BC){ BC=aligned_alloc(64,1024L*1024); AG=aligned_alloc(64,2L*(PB+16)*1024+4096); memset(AG,0,2L*(PB+16)*1024+4096); CB=aligned_alloc(64,4L*5*256); CP=aligned_alloc(64,4L*8*((PB+BFCH)/16)*256); }
  long nb=K/32, nbk=b1-b0; const uint16_t*Ab; long BS;   // A block-major: block bb at Ab+bb*BS*32, token rows of 64 B
  static __thread const int*LXR; static __thread const actb*LXX; static __thread int LXN; static __thread long LXB0,LXB1,LXXB; static __thread int LXG;
  if(xrows && xrows==LXR && X==LXX && n==LXN && b0==LXB0 && b1==LXB1 && xb0==LXXB && LXG==GATHERGEN){ Ab=AG; BS=((n+15)/16)*16; }
  else if(xrows){ LXG=GATHERGEN; LXR=xrows; LXX=X; LXN=n; LXB0=b0; LXB1=b1; LXXB=xb0; int np=((n+15)/16)*16; for(long bb=0;bb<nbk;bb++){ uint16_t*dst=AG+bb*np*32; const uint16_t*src=X->xb+(bb+b0-xb0)*(long)X->TP*32;
      for(int j=0;j<n;j++) _mm512_store_si512(dst+j*32,_mm512_load_si512(src+(long)xrows[j]*32)); for(int j=n;j<np;j++) _mm512_store_si512(dst+j*32,_mm512_setzero_si512()); } Ab=AG; BS=np; }
  else { LXR=0; Ab=X->xb+(b0-xb0)*(long)X->TP*32; BS=X->TP; }
  // cache blocking: B tiles for RB row groups x one K slice (<= 128 blocks) live in L2; token chunks stream through;
  // partial C tiles are parked in CP between K slices.
  long KSB=nbk<=128?nbk:(nbk+1)/2; if(KSB>128) KSB=128; long RB=512/KSB; if(RB<1) RB=1; if(RB>8) RB=8;
  for(long rgb=rg0;rgb<rg1;rgb+=RB){ long re=rgb+RB<rg1?rgb+RB:rg1;
    for(long ks=0;ks<nbk;ks+=KSB){ long ke=ks+KSB<nbk?ks+KSB:nbk, nks=ke-ks; int first=ks==0, last=ke==nbk;
      for(long rg=rgb;rg<re;rg++) for(long b=ks;b<ke;b++) (BT3?bf_btile3:bf_btile)(fmt,tile_at(fmt,p,R,nb,rg,b+b0),BC+((rg-rgb)*KSB+(b-ks))*512,b+b0);
      for(int i0=0;i0<n;i0+=BFCH){ int nc=n-i0<BFCH?n-i0:BFCH, ng=(nc+15)/16;
        for(long rg=rgb;rg<re;rg++){ const uint16_t*Bt=BC+(rg-rgb)*KSB*512; float*cp=CP+(((rg-rgb)*((PB+BFCH)/16))+i0/16)*256;
          if(first){ _tile_zero(0); if(ng>1)_tile_zero(1); if(ng>2)_tile_zero(2); if(ng>3)_tile_zero(3); if(ng>4)_tile_zero(4); }
          else { _tile_loadd(0,cp,64); if(ng>1)_tile_loadd(1,cp+256,64); if(ng>2)_tile_loadd(2,cp+512,64); if(ng>3)_tile_loadd(3,cp+768,64); if(ng>4)_tile_loadd(4,cp+1024,64); }
          for(long b=0;b<nks;b++){ _tile_loadd(7,Bt+b*512,64); const uint16_t*a=Ab+((b+ks)*BS+i0)*32;
            _tile_loadd(5,a,64); _tile_dpbf16ps(0,5,7);
            if(ng>1){ _tile_loadd(6,a+512,64); _tile_dpbf16ps(1,6,7); }
            if(ng>2){ _tile_loadd(5,a+1024,64); _tile_dpbf16ps(2,5,7); }
            if(ng>3){ _tile_loadd(6,a+1536,64); _tile_dpbf16ps(3,6,7); }
            if(ng>4){ _tile_loadd(5,a+2048,64); _tile_dpbf16ps(4,5,7); } }
          float*cs=last?CB:cp;
          _tile_stored(0,cs,64); if(ng>1)_tile_stored(1,cs+256,64); if(ng>2)_tile_stored(2,cs+512,64); if(ng>3)_tile_stored(3,cs+768,64); if(ng>4)_tile_stored(4,cs+1024,64);
          if(last) for(int j=0;j<nc;j++){ int r=i0+j; long yr=yrows?yrows[r]:r; float*y=Y+yr*ldy+(rg-rgbase)*16; __m512 v=_mm512_load_ps(CB+16*j);
            if(accum){ if(tw) v=_mm512_mul_ps(v,_mm512_set1_ps(tw[r])); _mm512_storeu_ps(y,_mm512_add_ps(_mm512_loadu_ps(y),v)); } else _mm512_storeu_ps(y,v); } } } } } }
static int USEAMX=0, AMXMIN=16;   // 0 off, 1 int8 tiles (exact block math), 2 bf16 tiles; batches below AMXMIN rows use VNNI
static void gemm_x(int fmt,const uint8_t*p,long R,long K,long rg0,long rg1,long rgbase,long b0,long b1,long xb0,const actb*X,const int*xrows,const int*yrows,int n,float*Y,long ldy,int accum,const float*tw){
  if(USEAMX==2 && n>=AMXMIN) gemm_bf(fmt,p,R,K,rg0,rg1,rgbase,b0,b1,xb0,X,xrows,yrows,n,Y,ldy,accum,tw); else if(USEAMX==1 && n>=AMXMIN) gemm_amx(fmt,p,R,K,rg0,rg1,rgbase,b0,b1,xb0,X,xrows,yrows,n,Y,ldy,accum,tw); else gemm_t(fmt,p,R,K,rg0,rg1,rgbase,b0,b1,xb0,X,xrows,yrows,n,Y,ldy,accum,tw); }
// ---------------- prefill tile copies (built at load)
typedef struct { int fmt; const uint8_t*p; long R,K; } ptile;
typedef struct { ptile in,out,q,k,v,o,upsh,dnsh,latdn,latup; const uint16_t*router; } play_t;
static play_t PL[NL];
static inline void q4k_get(const uint8_t*blk,int j,float*s,float*m){ const uint8_t*q=blk+4; int sc,mm;
  if(j<4){ sc=q[j]&63; mm=q[j+4]&63; } else { sc=(q[j+4]&0xF)|((q[j-4]>>6)<<4); mm=(q[j+4]>>4)|((q[j]>>6)<<4); }
  *s=h2f(*(const uint16_t*)blk)*sc; *m=h2f(*(const uint16_t*)(blk+2))*mm; }
static ptile build_p4m(const mat*m){ long R=m->rows,K=m->K,nb=K/32,nsb=K/256; uint8_t*o=aligned_alloc(64,(R/16)*nsb*2368+64);
  for(long rg=0;rg<R/16;rg++) for(long sb=0;sb<nsb;sb++){ uint8_t*h=o+(rg*nsb+sb)*2368;
    for(int i=0;i<16;i++){ const uint8_t*blk=m->p+(rg*16+i)*m->rowbytes+sb*144; memcpy(h+2*i,blk,2); memcpy(h+32+2*i,blk+2,2); const uint8_t*q=blk+4;
      for(int j=0;j<8;j++){ uint8_t*t=h+64+j*288; int sc,mm; if(j<4){ sc=q[j]&63; mm=q[j+4]&63; } else { sc=(q[j+4]&0xF)|((q[j-4]>>6)<<4); mm=(q[j+4]>>4)|((q[j]>>6)<<4); }
        t[i]=(uint8_t)sc; t[16+i]=(uint8_t)mm; const uint8_t*qs=blk+16+32*(j/2); int hi=j&1; uint8_t v[32]; for(int l=0;l<32;l++) v[l]=hi?(qs[l]>>4):(qs[l]&15);
        for(int c=0;c<4;c++) for(int kk=0;kk<4;kk++) t[32+64*c+4*i+kk]=(uint8_t)(v[4*c+kk]|(v[16+4*c+kk]<<4)); } } }
  (void)nb; ptile r={P4M,o,R,K}; return r; }
static ptile build_p8(const mat*m){ long R=m->rows,K=m->K,nb=K/32; uint8_t*o=aligned_alloc(64,(R/16)*nb*544+64);   // from Q8R rows: [nb f16][K int8]
  for(long rg=0;rg<R/16;rg++) for(long b=0;b<nb;b++){ uint8_t*t=o+(rg*nb+b)*544;
    for(int i=0;i<16;i++){ const uint8_t*row=m->p+(rg*16+i)*m->rowbytes; memcpy(t+2*i,row+2*b,2); const int8_t*q=(const int8_t*)(row+nb*2)+32*b;
      for(int c=0;c<8;c++) for(int kk=0;kk<4;kk++) t[32+64*c+4*i+kk]=(uint8_t)(q[4*c+kk]^0x80); } }
  ptile r={P8,o,R,K}; return r; }
static void build_p6_into(const mat*m,uint8_t*o,long rg0,long rg1){ long K=m->K,nb=K/32; uint8_t*qv=malloc(K); float*sv=malloc(4*(K/16));
  for(long rg=rg0;rg<rg1;rg++) for(int i=0;i<16;i++){ const uint8_t*row=m->p+(rg*16+i)*m->rowbytes;
    for(long sb=0;sb<K/256;sb++){ const uint8_t*blk=row+sb*210; const uint8_t*ql=blk,*qh=blk+128; const int8_t*scs=(const int8_t*)(blk+192); float d=h2f(*(const uint16_t*)(blk+208));
      for(int n=0;n<2;n++) for(int l=0;l<32;l++){ const uint8_t*L_=ql+64*n,*H_=qh+32*n; long e0=sb*256+128*n+l;
        qv[e0]=(L_[l]&15)|(((H_[l]>>0)&3)<<4); qv[e0+32]=(L_[l+32]&15)|(((H_[l]>>2)&3)<<4); qv[e0+64]=(L_[l]>>4)|(((H_[l]>>4)&3)<<4); qv[e0+96]=(L_[l+32]>>4)|(((H_[l]>>6)&3)<<4); }
      for(int j=0;j<16;j++) sv[sb*16+j]=d*scs[j]; }
    for(long b=0;b<nb;b++){ uint8_t*t=o+(rg*nb+b)*640; ((float*)t)[i]=sv[2*b]; ((float*)t)[16+i]=sv[2*b+1]; for(int c=0;c<8;c++) for(int kk=0;kk<4;kk++) t[128+64*c+4*i+kk]=qv[32*b+4*c+kk]; } }
  free(qv); free(sv); }
static ptile build_p6(const mat*m){ long R=m->rows,K=m->K,nb=K/32; uint8_t*o=aligned_alloc(64,(R/16)*nb*640+64); build_p6_into(m,o,0,R/16); ptile r={P6,o,R,K}; return r; }
static ptile POUT; static atomic_long POUTN;
static void* pout_thread(void*a){ (void)a; for(;;){ long g=atomic_fetch_add(&POUTN,64); if(g>=OUTW.rows/16) break; long e=g+64<OUTW.rows/16?g+64:OUTW.rows/16; build_p6_into(&OUTW,(uint8_t*)POUT.p,g,e); } return 0; }
static const uint16_t* build_router(const mat*m){ long R=m->rows,K=m->K; uint16_t*o=aligned_alloc(64,2*R*K+64); const uint16_t*w=(const uint16_t*)m->p;
  for(long rg=0;rg<R/16;rg++) for(long k=0;k<K;k++) for(int i=0;i<16;i++) o[(rg*K+k)*16+i]=w[(rg*16+i)*K+k]; return o; }
static ptile tile_of(const mat*m){ ptile r={0,m->p,m->rows,m->K};
  if(m->type==T_Q4_K) return build_p4m(m); if(m->type==T_Q8R) return build_p8(m); if(m->type==T_Q6_K) return build_p6(m); if(m->type==T_Q4TR){ r.fmt=P4; return r; }
  fprintf(stderr,"prefill: no tile format for type %d\n",m->type); exit(6); }
static atomic_int PLN;
static void* pl_thread(void*a){ int t=(int)(long)a; cpu_set_t s;CPU_ZERO(&s);CPU_SET(t,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  for(;;){ int l=atomic_fetch_add(&PLN,1); if(l>=NL) break; layer_t*y=&L[l]; play_t*q=&PL[l];
    if(y->kind=='M'){ q->in=tile_of(&y->ssm_in); q->out=tile_of(&y->ssm_out); }
    else if(y->kind=='A'){ q->q=tile_of(&y->q); q->k=tile_of(&y->k); q->v=tile_of(&y->v); q->o=tile_of(&y->o); }
    else { q->upsh=tile_of(&y->up_sh); q->dnsh=tile_of(&y->dn_sh); q->latdn=tile_of(&y->lat_dn); q->latup=tile_of(&y->lat_up);
      if(y->router.type!=T_BF16){ fprintf(stderr,"prefill needs bf16 router\n"); exit(6); } q->router=build_router(&y->router); } }
  return 0; }
static void build_prefill(int nt){ atomic_store(&PLN,0); pthread_t th[64]; for(int t=0;t<nt;t++) pthread_create(&th[t],0,pl_thread,(void*)(long)t); for(int t=0;t<nt;t++) pthread_join(th[t],0);
  if(OUTW.type==T_Q6_K){ long R=OUTW.rows,nb=OUTW.K/32; POUT.fmt=P6; POUT.R=R; POUT.K=OUTW.K; POUT.p=aligned_alloc(64,(R/16)*nb*640+64); atomic_store(&POUTN,0);
    for(int t=0;t<nt;t++) pthread_create(&th[t],0,pout_thread,0); for(int t=0;t<nt;t++) pthread_join(th[t],0); } }

// ---------------- batched layer state
static float *XB,*XNB,*BUFB,*Y8B,*QB,*ATTB,*RLB,*LATB,*HSB,*SHOB,*MOELB,*MOEUB,*GSSB,*SELWB,*MOEBT,*HLOC; static int *SELB,*ECNT,*EOFF,*ELIST,*UNITE; static float*EW;
static actb AXB,AYB,ALB,ASB,AMB,HQB[64]; static long *UCUM; static int NUNIT; static atomic_int UNEXT; static int IDN[PB];
static void prefill_alloc(){ long T=PB; XB=aligned_alloc(64,4*T*D); XNB=aligned_alloc(64,4*T*D); BUFB=aligned_alloc(64,4*T*DINP); Y8B=aligned_alloc(64,4*T*DIN);
  QB=aligned_alloc(64,4*T*NH*HD); ATTB=aligned_alloc(64,4*T*NH*HD); RLB=aligned_alloc(64,4*T*NEXP); LATB=aligned_alloc(64,4*T*LAT); HSB=aligned_alloc(64,4*T*FFS);
  SHOB=aligned_alloc(64,4*T*D); MOELB=aligned_alloc(64,4*T*LAT); MOEUB=aligned_alloc(64,4*T*D); GSSB=aligned_alloc(64,4*T*64); SELWB=aligned_alloc(64,4*T*TOPK);
  SELB=aligned_alloc(64,4*T*TOPK); MOEBT=aligned_alloc(64,4L*64*T*LAT); HLOC=aligned_alloc(64,4L*64*T*64*UWMAX); ECNT=calloc(NEXP+1,4); EOFF=calloc(NEXP+1,4);
  ELIST=aligned_alloc(64,4*T*TOPK); EW=aligned_alloc(64,4*T*TOPK); UNITE=aligned_alloc(64,4*NEXP*(FFE/64)); UCUM=aligned_alloc(64,8L*(NEXP*(FFE/64)+1));
  actb_alloc(&AXB,PB,D); actb_alloc(&AYB,PB,DIN); actb_alloc(&ALB,PB,LAT); actb_alloc(&ASB,PB,FFS); actb_alloc(&AMB,PB,LAT); for(int t=0;t<64;t++) actb_alloc(&HQB[t],PB,64*UWMAX);
  for(int i=0;i<PB;i++) IDN[i]=i; }
static void rms_rows(float*o,const float*x,const float*w,int T,int tid){ int a=T*tid/NT,b=T*(tid+1)/NT;
  for(int t=a;t<b;t++){ const float*xr=x+(long)t*D; float*orow=o+(long)t*D; double s=0; for(int i=0;i<D;i++) s+=(double)xr[i]*xr[i]; float r=1.f/sqrtf((float)(s/D)+EPS); for(int i=0;i<D;i++) orow[i]=xr[i]*r*w[i]; } }
static void quant_rows(actb*a,const float*x,long ldx,long K,int T,int tid){ actb_quant(a,x,ldx,K,T*tid/NT,T*(tid+1)/NT); }
static void gemm_split(const ptile*w,const actb*X,int T,float*Y,long ldy,int accum,int tid){ int W=USEAMX?AMXT:NT; if(tid>=W) return; long G=w->R/16; gemm_x(w->fmt,w->p,w->R,w->K,G*tid/W,G*(tid+1)/W,0,0,w->K/32,0,X,0,0,T,Y,ldy,accum,0); }

static void pf_mamba(layer_t*y,play_t*q,int l,int T,int tid){
  rms_rows(XNB,XB,y->norm,T,tid); barrier(); quant_rows(&AXB,XNB,D,D,T,tid); barrier();
  gemm_split(&q->in,&AXB,T,BUFB,DINP,0,tid); barrier();
  { int nv=CONVC/16, a=16*(nv*tid/NT), b=16*(nv*(tid+1)/NT); const float*cs=CONVB[l][CURB]; float*cw=CONVB[l][CURB^1];
    const __m512i i3=_mm512_mullo_epi32(_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),_mm512_set1_epi32(3)), i4=_mm512_slli_epi32(_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15),2);
    for(int c=a;c<b;c+=16){ __m512 s0=_mm512_i32gather_ps(i3,cs+3*c,4),s1=_mm512_i32gather_ps(i3,cs+3*c+1,4),s2=_mm512_i32gather_ps(i3,cs+3*c+2,4);
      const float*wp=y->conv_w+4*c; __m512 w0=_mm512_i32gather_ps(i4,wp,4),w1=_mm512_i32gather_ps(i4,wp+1,4),w2=_mm512_i32gather_ps(i4,wp+2,4),w3=_mm512_i32gather_ps(i4,wp+3,4),bb=_mm512_loadu_ps(y->conv_b+c);
      for(int t=0;t<T;t++){ float*p=BUFB+(long)t*DINP+DIN+c; __m512 in=_mm512_loadu_ps(p);
        __m512 o=_mm512_fmadd_ps(in,w3,_mm512_fmadd_ps(s2,w2,_mm512_fmadd_ps(s1,w1,_mm512_fmadd_ps(s0,w0,bb)))); s0=s1; s1=s2; s2=in; __m512 so=vsilu(o); _mm512_storeu_ps(p,so);
        if(SPECREC&&t<SPECT){ _mm512_storeu_ps(RAWX[l]+(long)t*CONVC+c,in); _mm512_storeu_ps(POSTX[l]+(long)t*CONVC+c,so); } }
      _mm512_i32scatter_ps(cw+3*c,i3,s0,4); _mm512_i32scatter_ps(cw+3*c+1,i3,s1,4); _mm512_i32scatter_ps(cw+3*c+2,i3,s2,4); } }
  barrier();
  { int h0=NSH*tid/NT,h1=NSH*(tid+1)/NT;
    for(int t=0;t<T;t++){ const float*row=BUFB+(long)t*DINP; const float*xs=row+DIN,*Bv=row+DIN+DIN,*Cv=row+DIN+DIN+NG*DS,*dtv=row+2*DIN+2*NG*DS,*z=row; double ss=0;
      for(int h=h0;h<h1;h++){ float dt=softplusf(dtv[h]+y->dt_b[h]); float dA=expf(dt*y->A[h]); if(SPECREC&&t<SPECT){ DTS[l][t*NSH+h]=dt; DAS[l][t*NSH+h]=dA; } int g=h/(NSH/NG); const float*B=Bv+g*DS,*C=Cv+g*DS; const float*Si=(t==0?SSMB[l][CURB]:SSMB[l][CURB^1])+(long)h*SHD*DS; float*S=SSMB[l][CURB^1]+(long)h*SHD*DS;
        __m512 vB[8],vC[8]; for(int j=0;j<8;j++){ vB[j]=_mm512_loadu_ps(B+16*j); vC[j]=_mm512_loadu_ps(C+16*j); } __m512 vdA=_mm512_set1_ps(dA);
        float sz[SHD] __attribute__((aligned(64))); for(int j=0;j<SHD;j+=16) _mm512_store_ps(sz+j,vsilu(_mm512_loadu_ps(z+h*SHD+j)));
        for(int i=0;i<SHD;i++){ int ii=h*SHD+i; float xv=xs[ii]; __m512 xdt=_mm512_set1_ps(xv*dt); __m512 acc=_mm512_setzero_ps(); float*s=S+i*DS;
          for(int j=0;j<8;j++){ __m512 sv=_mm512_fmadd_ps(_mm512_load_ps(Si+i*DS+16*j),vdA,_mm512_mul_ps(vB[j],xdt)); _mm512_store_ps(s+16*j,sv); acc=_mm512_fmadd_ps(sv,vC[j],acc); }
          float yv=hsum(acc)+xv*y->Dp[h]; yv*=sz[i]; Y8B[(long)t*DIN+ii]=yv; ss+=(double)yv*yv; } }
      GSSB[t*64+tid]=(float)ss; } }
  barrier();
  { int a=T*tid/NT,b=T*(tid+1)/NT; for(int t=a;t<b;t++) for(int g=0;g<NG;g++){ double s=0; for(int u=0;u<NT;u++){ int ha=NSH*u/NT; if(ha/(NSH/NG)==g) s+=GSSB[t*64+u]; }
      float r=1.f/sqrtf((float)(s/(DIN/NG))+EPS); float*yr=Y8B+(long)t*DIN+g*(DIN/NG); const float*w=y->ssm_norm+g*(DIN/NG); for(int i=0;i<DIN/NG;i++) yr[i]*=r*w[i]; } }
  barrier(); quant_rows(&AYB,Y8B,DIN,DIN,T,tid); barrier();
  gemm_split(&q->out,&AYB,T,XB,D,1,tid); barrier(); }

static void pf_attn(layer_t*y,play_t*q,int l,int T,int pos0,int tid){ (void)y;
  rms_rows(XNB,XB,y->norm,T,tid); barrier(); quant_rows(&AXB,XNB,D,D,T,tid); barrier();
  gemm_split(&q->q,&AXB,T,QB,NH*HD,0,tid); gemm_split(&q->k,&AXB,T,KC[l]+(long)pos0*NKV*HD,NKV*HD,0,tid); gemm_split(&q->v,&AXB,T,VC[l]+(long)pos0*NKV*HD,NKV*HD,0,tid); barrier();
  // blocked causal attention: 16 queries per block; q block transposed so one FMA scores a key against all 16 queries;
  // K/V are read once per query block instead of once per query.
  { int h0=NH*tid/NT,h1=NH*(tid+1)/NT; float sc=1.f/sqrtf((float)HD);
    static __thread float*SB,*QT,*OB; if(!SB){ SB=aligned_alloc(64,4L*16*(MAXP+16)); QT=aligned_alloc(64,4L*HD*16); OB=aligned_alloc(64,4L*16*HD); }
    for(int h=h0;h<h1;h++){ int g=h/(NH/NKV);
      for(int t0=0;t0<T;t0+=16){ int nq=T-t0<16?T-t0:16, pmax=pos0+t0+nq-1;
        for(int i=0;i<HD;i++) for(int j=0;j<16;j++) QT[i*16+j]=j<nq?QB[(long)(t0+j)*NH*HD+h*HD+i]*sc:0.f;
        __m512 vmx=_mm512_set1_ps(-1e30f); const __m512i lane=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15);
        for(int p=0;p<=pmax;p++){ const float*k=KC[l]+(long)p*NKV*HD+g*HD; __m512 a0=_mm512_setzero_ps(),a1=_mm512_setzero_ps();
          for(int i=0;i<HD;i+=2){ a0=_mm512_fmadd_ps(_mm512_set1_ps(k[i]),_mm512_load_ps(QT+i*16),a0); a1=_mm512_fmadd_ps(_mm512_set1_ps(k[i+1]),_mm512_load_ps(QT+(i+1)*16),a1); }
          __m512 sv=_mm512_add_ps(a0,a1); int lim=p-pos0-t0; // query j sees position p iff p <= pos0+t0+j  <=>  j >= lim
          __mmask16 ok=_mm512_cmpge_epi32_mask(lane,_mm512_set1_epi32(lim)); sv=_mm512_mask_blend_ps(ok,_mm512_set1_ps(-1e30f),sv);
          _mm512_store_ps(SB+(long)p*16,sv); vmx=_mm512_max_ps(vmx,sv); }
        __m512 vs=_mm512_setzero_ps(); for(int p=0;p<=pmax;p++){ __m512 e=vexp(_mm512_sub_ps(_mm512_load_ps(SB+(long)p*16),vmx)); _mm512_store_ps(SB+(long)p*16,e); vs=_mm512_add_ps(vs,e); }
        float inv[16] __attribute__((aligned(64))); _mm512_store_ps(inv,_mm512_div_ps(_mm512_set1_ps(1.f),vs));
        memset(OB,0,4L*16*HD);
        for(int p=0;p<=pmax;p++){ const float*v=VC[l]+(long)p*NKV*HD+g*HD; __m512 vv[8]; for(int m=0;m<8;m++) vv[m]=_mm512_loadu_ps(v+16*m); const float*w=SB+(long)p*16;
          int jlo=p-pos0-t0; if(jlo<0) jlo=0;
          for(int j=jlo;j<nq;j++){ __m512 wj=_mm512_set1_ps(w[j]); float*o=OB+j*HD; for(int m=0;m<8;m++) _mm512_store_ps(o+16*m,_mm512_fmadd_ps(wj,vv[m],_mm512_load_ps(o+16*m))); } }
        for(int j=0;j<nq;j++){ __m512 iv=_mm512_set1_ps(inv[j]); for(int m=0;m<8;m++) _mm512_storeu_ps(ATTB+(long)(t0+j)*NH*HD+h*HD+16*m,_mm512_mul_ps(iv,_mm512_load_ps(OB+j*HD+16*m))); } } } }
  barrier(); quant_rows(&AYB,ATTB,NH*HD,NH*HD,T,tid); barrier();
  gemm_split(&q->o,&AYB,T,XB,D,1,tid); barrier(); }

static double PFM[8];
static void pf_moe(layer_t*y,play_t*q,int T,int tid){ double tq=tid==0?now():0;
#define PFMARK(i) if(tid==0){ double tn=now(); PFM[i]+=tn-tq; tq=tn; }
  rms_rows(XNB,XB,y->norm,T,tid); barrier(); quant_rows(&AXB,XNB,D,D,T,tid); barrier();
  { long G=NEXP/16; gemm_rt(q->router,D,G*tid/NT,G*(tid+1)/NT,XNB,D,T,RLB,NEXP); }
  PFMARK(0) gemm_split(&q->latdn,&AXB,T,LATB,LAT,0,tid); gemm_split(&q->upsh,&AXB,T,HSB,FFS,0,tid); barrier(); PFMARK(1)
  { int a=T*tid/NT,b=T*(tid+1)/NT; for(int t=a;t<b;t++){ topk_sel(RLB+(long)t*NEXP,y->probs_b,SELB+t*TOPK,SELWB+t*TOPK); float*h=HSB+(long)t*FFS; for(int i=0;i<FFS;i++){ float v=h[i]>0?h[i]:0; h[i]=v*v; } } }
  quant_rows(&ALB,LATB,LAT,LAT,T,tid); quant_rows(&ASB,HSB,FFS,FFS,T,tid);
  memset(MOEBT+(long)tid*PB*LAT,0,4L*T*LAT);
  barrier();
  if(tid==0){ memset(ECNT,0,4*(NEXP+1)); for(int i=0;i<T*TOPK;i++) ECNT[SELB[i]]++; EOFF[0]=0; for(int e=0;e<NEXP;e++) EOFF[e+1]=EOFF[e]+ECNT[e];
    static int fill[NEXP]; memcpy(fill,EOFF,4*NEXP); for(int t=0;t<T;t++) for(int k=0;k<TOPK;k++){ int e=SELB[t*TOPK+k]; ELIST[fill[e]]=t; EW[fill[e]]=SELWB[t*TOPK+k]; fill[e]++; }
    GATHERGEN++; NUNIT=0; UCUM[0]=0; for(int e=0;e<NEXP;e++) if(ECNT[e]) for(int c=0;c<FFE/64;c+=UW){ UNITE[NUNIT]=e*64+c; UCUM[NUNIT+1]=UCUM[NUNIT]+(long)UW*(6+ECNT[e]); NUNIT++; } atomic_store(&UNEXT,0); }
  barrier(); PFMARK(2)
  { long mbu=(long)FFE*rowbytes(T_Q4_0,LAT), mbd=(long)LAT*rowbytes(T_Q4_0,FFE); float*H=HLOC+(long)tid*PB*64*UWMAX; const int HW=64*UW; actb*HQ=&HQB[tid]; float*YT=MOEBT+(long)tid*PB*LAT;
    int W=USEAMX?AMXT:NT; long C=UCUM[NUNIT], c0=tid<W?C*tid/W:C, c1=tid<W?C*(tid+1)/W:C; int ua=0; while(ua<NUNIT && UCUM[ua]<c0) ua++; int ub=ua; while(ub<NUNIT && UCUM[ub]<c1) ub++;
    for(int u=ua;u<ub;u++){ int e=UNITE[u]/64, c=UNITE[u]%64; int n=ECNT[e]; const int*tl=ELIST+EOFF[e]; const float*wl=EW+EOFF[e];
      gemm_x(P4,y->up_base+(long)e*mbu,FFE,LAT,4*c,4*c+4*UW,4*c,0,LAT/32,0,&ALB,tl,0,n,H,HW,0,0);
      for(int i=0;i<n*HW;i++){ float v=H[i]>0?H[i]:0; H[i]=v*v; } actb_quant(HQ,H,HW,HW,0,n);
      gemm_x(P4K,y->dn_base+(long)e*mbd,LAT,FFE,0,LAT/16,0,2*c,2*c+2*UW,2*c,HQ,0,tl,n,YT,LAT,1,wl); }
    PFMARK(3) gemm_split(&q->dnsh,&ASB,T,SHOB,D,0,tid); }
  barrier(); PFMARK(4)
  { long n=(long)T*LAT, a=n*tid/NT,b=n*(tid+1)/NT; for(long i=a;i<b;i++){ float s=0; for(int u=0;u<NT;u++) s+=MOEBT[(long)u*PB*LAT+i]; MOELB[i]=s; } }
  barrier(); quant_rows(&AMB,MOELB,LAT,LAT,T,tid); barrier();
  PFMARK(5) gemm_split(&q->latup,&AMB,T,MOEUB,D,0,tid); barrier(); PFMARK(6)
  { int a=T*tid/NT,b=T*(tid+1)/NT; for(long i=(long)a*D;i<(long)b*D;i++) XB[i]+=MOEUB[i]+SHOB[i]; }
  barrier(); }

static double PFT[4];
// MODE 8: prefill kernel bench (T tokens): ssm_in GEMM, ssm_out GEMM, one MoE expert phase, per-phase timing
static void pfbench(int tid){ int T=PB; if(tid==0){ for(long i=0;i<(long)T*D;i++) XNB[i]=sinf(i*0.001f); for(long i=0;i<(long)T*DIN;i++) Y8B[i]=cosf(i*0.0007f); } barrier();
  quant_rows(&AXB,XNB,D,D,T,tid); quant_rows(&AYB,Y8B,DIN,DIN,T,tid); barrier();
  int lm=-1,le=-1; for(int l=0;l<NL;l++){ if(L[l].kind=='M'&&lm<0) lm=l; if(L[l].kind=='E'&&le<0) le=l; }
  for(int rep=0;rep<3;rep++){ double t0=now(); gemm_split(&PL[lm].in,&AXB,T,BUFB,DINP,0,tid); barrier(); double t1=now(); gemm_split(&PL[lm].out,&AYB,T,XB,D,0,tid); barrier(); double t2=now();
    pf_moe(&L[le],&PL[le],T,tid); double t3=now();
    if(tid==0 && rep==2){ double m1=(double)T*DINP*D, m2=(double)T*D*DIN; printf("PFB T=%d ssm_in %.1f ms (%.2f TMAC/s)  ssm_out %.1f ms (%.2f TMAC/s)  moe layer %.1f ms [router %.1f, latdn+upsh %.1f, topk/quant/route %.1f, experts %.1f, dnsh %.1f, reduce %.1f, latup %.1f]\n",T,(t1-t0)*1e3,m1/(t1-t0)/1e12,(t2-t1)*1e3,m2/(t2-t1)/1e12,(t3-t2)*1e3,PFM[0]*1e3/3,PFM[1]*1e3/3,PFM[2]*1e3/3,PFM[3]*1e3/3,PFM[4]*1e3/3,PFM[5]*1e3/3,PFM[6]*1e3/3); } } }
// run T tokens at positions pos0..pos0+T-1; leaves the residual of the last token in X (decode buffer) and logits in LOGITS
static void prefill(const int*toks,int T,int pos0,int tid,int want_logits){
  if(tid==0) for(int t=0;t<T;t++){ embed(toks[t]); memcpy(XB+(long)t*D,X,4*D); }
  barrier();
  for(int l=0;l<NL;l++){ double t0=tid==0?now():0; layer_t*y=&L[l];
    if(y->kind=='M') pf_mamba(y,&PL[l],l,T,tid); else if(y->kind=='A') pf_attn(y,&PL[l],l,T,pos0,tid); else pf_moe(y,&PL[l],T,tid);
    if(tid==0) PFT[y->kind=='M'?0:y->kind=='A'?1:2]+=now()-t0; }
  if(tid==0){ if(!SPECHOLD){ CURB^=1; for(int l=0;l<NL;l++) if(L[l].kind=='M'){ CONVS[l]=CONVB[l][CURB]; SSMS[l]=SSMB[l][CURB]; } } memcpy(X,XB+(long)(T-1)*D,4*D); } barrier();
  if(want_logits){ rmsnorm_slice(XN,X,ONORM,D,tid,NT,0); barrier(); prep(&AX,XN,D,needK(OUTW.type),need0(OUTW.type),tid,NT); barrier(); mv(&OUTW,&AX,LOGITS,tid,NT); barrier(); } }
// logits for token t of the last prefill batch (ppl mode)
static void logits_of(int t,int tid){ if(tid==0) memcpy(X,XB+(long)t*D,4*D); barrier(); rmsnorm_slice(XN,X,ONORM,D,tid,NT,0); barrier(); prep(&AX,XN,D,needK(OUTW.type),need0(OUTW.type),tid,NT); barrier(); mv(&OUTW,&AX,LOGITS,tid,NT); barrier(); }

static int USEPF=1;
static int PROMPT[16384],NP,NGEN,MODE,OUTTOK[4096]; static double T_PROMPT,T_GEN; static int NCHUNK=4, BOS=1;
static double NLL_SUM; static long NLL_N;
// =====================================================================================================================
// MTP speculative decoding (Nemotron NextN head: eh_proj(enorm(embed(tok)) ++ hnorm(h)) -> NoPE attn -> LatentMoE -> LayerNorm -> lm head)
// Verification runs the drafted tokens through the batched prefill path; Mamba state is double-buffered and replayed
// for the accepted prefix when a draft is rejected.
// =====================================================================================================================
static void spec_alloc(){ for(int l=0;l<NL;l++) if(L[l].kind=='M'){ RAWX[l]=aligned_alloc(64,4L*SPECT*CONVC); POSTX[l]=aligned_alloc(64,4L*SPECT*CONVC); DTS[l]=aligned_alloc(64,4L*SPECT*NSH); DAS[l]=aligned_alloc(64,4L*SPECT*NSH); } }
static void set_cur(){ for(int l=0;l<NL;l++) if(L[l].kind=='M'){ CONVS[l]=CONVB[l][CURB]; SSMS[l]=SSMB[l][CURB]; } }
// rebuild the "new" state buffers from the "old" ones over the first n rows of the last verify batch
static void mamba_replay(int n,int tid){
  for(int l=0;l<NL;l++){ if(L[l].kind!='M') continue; layer_t*y=&L[l];
    { int a=CONVC*tid/NT,b=CONVC*(tid+1)/NT; const float*o=CONVB[l][CURB]; float*w=CONVB[l][CURB^1];
      for(int c=a;c<b;c++){ float s[3+SPECT]; s[0]=o[3*c]; s[1]=o[3*c+1]; s[2]=o[3*c+2]; for(int t=0;t<n;t++) s[3+t]=RAWX[l][(long)t*CONVC+c]; w[3*c]=s[n]; w[3*c+1]=s[n+1]; w[3*c+2]=s[n+2]; } }
    { int h0=NSH*tid/NT,h1=NSH*(tid+1)/NT;
      for(int h=h0;h<h1;h++){ int g=h/(NSH/NG); const float*So=SSMB[l][CURB]+(long)h*SHD*DS; float*Sn=SSMB[l][CURB^1]+(long)h*SHD*DS;
        for(int i=0;i<SHD;i++){ __m512 s[8]; for(int j=0;j<8;j++) s[j]=_mm512_load_ps(So+i*DS+16*j);
          for(int t=0;t<n;t++){ const float*px=POSTX[l]+(long)t*CONVC; float dt=DTS[l][t*NSH+h]; __m512 vdA=_mm512_set1_ps(DAS[l][t*NSH+h]); __m512 xdt=_mm512_set1_ps(px[h*SHD+i]*dt); const float*B=px+DIN+g*DS;
            for(int j=0;j<8;j++) s[j]=_mm512_fmadd_ps(s[j],vdA,_mm512_mul_ps(_mm512_loadu_ps(B+16*j),xdt)); }
          for(int j=0;j<8;j++) _mm512_store_ps(Sn+i*DS+16*j,s[j]); } } } (void)y; }
}
// ---------------- MTP head
static layer_t LMA, LME; static mat MEH, MOUTW; static float *MENORM,*MHNORM,*MSHN; static int HAVE_MTP=0;
static float CAT[2*D] __attribute__((aligned(64))), MH[D] __attribute__((aligned(64))), DLOG[VOCAB] __attribute__((aligned(64))), HZ[D] __attribute__((aligned(64)));
static void load_mtp(const char*path,int nt){
  tinfo*TI0=TI; long NTI0=NTI; uint8_t*DATA0=DATA; long DS0=DATASZ; long b0=KV_BOS,e0=KV_EOS; int a0=KV_ADDBOS;
  load_gguf(path,nt); repack_all(nt); char n[128]; int bi=-1;
  for(int i=0;i<200;i++){ sprintf(n,"blk.%d.nextn.eh_proj.weight",i); if(find(n)){ bi=i; break; } } if(bi<0){ fprintf(stderr,"no nextn block in %s\n",path); exit(7); }
#define MT(s) (sprintf(n,"blk.%d." s,bi),n)
  MEH=M(MT("nextn.eh_proj.weight")); MENORM=F(MT("nextn.enorm.weight")); MHNORM=F(MT("nextn.hnorm.weight")); MSHN=F(MT("nextn.shared_head_norm.weight")); MOUTW=M("output.weight");
  LMA.kind='A'; LMA.norm=F(MT("attn_norm.weight")); LMA.q=M(MT("attn_q.weight")); LMA.k=M(MT("attn_k.weight")); LMA.v=M(MT("attn_v.weight")); LMA.o=M(MT("attn_output.weight"));
  LME.kind='E'; LME.norm=F(MT("post_attention_norm.weight")); LME.router=M(MT("ffn_gate_inp.weight")); LME.probs_b=F(MT("exp_probs_b.bias"));
  LME.lat_dn=M(MT("ffn_latent_down.weight")); LME.lat_up=M(MT("ffn_latent_up.weight")); LME.up_sh=M(MT("ffn_up_shexp.weight")); LME.dn_sh=M(MT("ffn_down_shexp.weight"));
  LME.up_e=need(MT("ffn_up_exps.weight")); LME.dn_e=need(MT("ffn_down_exps.weight")); LME.up_base=DATA+LME.up_e->off; LME.dn_base=DATA+LME.dn_e->off;
#undef MT
  printf("MTP head: blk.%d, eh_proj type %d, router type %d, experts %d/%d, output type %d\n",bi,MEH.type,LME.router.type,LME.up_e->type,LME.dn_e->type,MOUTW.type);
  TI=TI0; NTI=NTI0; DATA=DATA0; DATASZ=DS0; KV_BOS=b0; KV_EOS=e0; KV_ADDBOS=a0;
  KC[NL]=aligned_alloc(64,4L*MAXP*NKV*HD); VC[NL]=aligned_alloc(64,4L*MAXP*NKV*HD); HAVE_MTP=1; }
static void rmsn(float*o,const float*x,const float*w){ double s=0; for(int i=0;i<D;i++) s+=(double)x[i]*x[i]; float r=1.f/sqrtf((float)(s/D)+EPS); for(int i=0;i<D;i++) o[i]=x[i]*r*w[i]; }
// one MTP step: token tok at position pos, conditioned on main-model hidden h (output-normed) of position pos-1
static void mtp_layer(int tok,const float*h,int pos,int tid,int want_logits){
  if(tid==0){ embed(tok); rmsn(CAT,X,MENORM); rmsn(CAT+D,h,MHNORM); } barrier();
  prep(&AY,CAT,2*D,needK(MEH.type),need0(MEH.type),tid,NT); barrier();
  mv(&MEH,&AY,X,tid,NT); barrier();
  layer_attn(&LMA,NL,pos,tid); layer_moe(&LME,NL,pos,tid);
  if(tid==0){ double m=0,v=0; for(int i=0;i<D;i++) m+=X[i]; m/=D; for(int i=0;i<D;i++){ double d=X[i]-m; v+=d*d; } v/=D; float r=1.f/sqrtf((float)v+EPS); for(int i=0;i<D;i++) MH[i]=(float)(X[i]-m)*r*MSHN[i]; }
  barrier();
  if(want_logits){ prep(&AX,MH,D,needK(MOUTW.type),need0(MOUTW.type),tid,NT); barrier(); mv(&MOUTW,&AX,DLOG,tid,NT); barrier(); } }
static int argmaxv(const float*v){ int b=0; for(int i=1;i<VOCAB;i++) if(v[i]>v[b]) b=i; return b; }
static int SPECK=1, SPECAD=0, SPECMAXK=4; static double PACC[SPECT]={0.8,0.8,0.8,0.8,0.8,0.8,0.8,0.8}, SPC0=75.0, SPC1=20.5; static long SP_KSUM; static long SP_PASS, SP_DRAFT, SP_ACC; static double SP_TD, SP_TV, SP_TR, SP_TM;
static float *LOGB, *HB;    // [SPECT][VOCAB], [SPECT][D]
static float HMAIN[D] __attribute__((aligned(64))), HCUR[D] __attribute__((aligned(64)));
static void speculate_mtp(int tid){
  static int y0,p,n,DR[SPECT],BT[SPECT],ACC,c,tcur;
  // prompt (<= PB tokens) through batched prefill
  prefill(PROMPT,NP,0,tid,1);
  if(tid==0){ memcpy(HMAIN,XN,4*D); y0=argmaxv(LOGITS); n=0; OUTTOK[n++]=y0; p=NP; }
  barrier();
  // fill the MTP KV for the prompt: position q uses (token q, h of q-1)
  { double t0=now(); for(int q=0;q<NP;q++){ if(tid==0){ if(q==0) memset(HZ,0,sizeof HZ); else rmsn(HZ,XB+(long)(q-1)*D,ONORM); } barrier(); mtp_layer(PROMPT[q],HZ,q,tid,0); }
    if(tid==0) SP_TM+=now()-t0; }
  barrier(); double tg0=now();
  while(n<NGEN){ double t0=tid==0?now():0;
    if(tid==0){ memcpy(HCUR,HMAIN,4*D); tcur=y0; } barrier();
    for(int i=0;i<SPECK;i++){ mtp_layer(tcur,HCUR,p+i,tid,1); if(tid==0){ DR[i]=argmaxv(DLOG); memcpy(HCUR,MH,4*D); tcur=DR[i]; } barrier(); }
    if(tid==0){ SP_TD+=now()-t0; t0=now(); BT[0]=y0; for(int i=0;i<SPECK;i++) BT[i+1]=DR[i]; SPECREC=1; SPECHOLD=1; } barrier();
    prefill(BT,SPECK+1,p,tid,0);
    if(POUT.p){ rms_rows(XNB,XB,ONORM,SPECK+1,tid); barrier(); quant_rows(&AXB,XNB,D,D,SPECK+1,tid); barrier(); gemm_split(&POUT,&AXB,SPECK+1,LOGB,VOCAB,0,tid); barrier();
      if(tid==0) memcpy(HB,XNB,4L*(SPECK+1)*D); barrier(); }
    else for(int r=0;r<=SPECK;r++){ logits_of(r,tid); if(tid==0){ memcpy(LOGB+(long)r*VOCAB,LOGITS,4L*VOCAB); memcpy(HB+(long)r*D,XN,4*D); } barrier(); }
    if(tid==0){ ACC=0; while(ACC<SPECK && argmaxv(LOGB+(long)ACC*VOCAB)==DR[ACC]) ACC++; c=argmaxv(LOGB+(long)ACC*VOCAB); SP_TV+=now()-t0; t0=now(); }
    barrier();
    if(ACC<SPECK) mamba_replay(ACC+1,tid);
    barrier(); if(tid==0){ CURB^=1; set_cur(); SPECREC=0; SPECHOLD=0; } barrier();
    for(int i=1;i<=ACC;i++) mtp_layer(DR[i-1],HB+(long)(i-1)*D,p+i,tid,0);
    if(tid==0){ for(int i=0;i<ACC && n<4096;i++) OUTTOK[n++]=DR[i]; if(n<4096) OUTTOK[n++]=c; memcpy(HMAIN,HB+(long)ACC*D,4*D); y0=c; p+=ACC+1; SP_PASS++; SP_DRAFT+=SPECK; SP_ACC+=ACC; SP_KSUM+=SPECK; SP_TR+=now()-t0;
      if(SPECAD){ // per-depth acceptance EMA, then pick K maximizing expected tokens per unit of verify cost
        for(int i=0;i<SPECK;i++){ if(i<ACC) PACC[i]=0.9*PACC[i]+0.1; else if(i==ACC){ PACC[i]=0.9*PACC[i]; break; } }
        double best=0; int bk=1; for(int k=1;k<=SPECMAXK;k++){ double e=1,pr=1; for(int i=0;i<k;i++){ pr*=PACC[i]; e+=pr; } double r=e/(SPC0+SPC1*k); if(r>best){ best=r; bk=k; } } SPECK=bk; } }
    barrier(); }
  if(tid==0) T_GEN=now()-tg0; }

static double nll_of(const float*lg,int target){ float mx=lg[0]; for(int i=1;i<VOCAB;i++) if(lg[i]>mx)mx=lg[i]; double se=0; for(int i=0;i<VOCAB;i++) se+=exp((double)lg[i]-mx); return log(se)+mx-lg[target]; }
static void reset_state(int tid){ if(tid==0){ for(int l=0;l<NL;l++){ if(CONVS[l]) memset(CONVS[l],0,4L*CONVC*3); if(SSMS[l]) memset(SSMS[l],0,4L*NSH*SHD*DS); } } barrier(); }
// ---- MODE 5: per-op-class bandwidth microbenchmark (inserted before run())
static void mbench(int tid){ static float R[DINP]; if(tid==0){ for(int i=0;i<DINP;i++) R[i]=sinf(i*0.37f); for(int k=0;k<TOPK;k++) SEL[0][k]=(k*37)%NEXP; } barrier();
  prep(&AX,R,D,1,1,tid,NT); prep(&AY,R,DIN,1,1,tid,NT); prep(&AL,R,LAT,0,1,tid,NT); prep(&AS,R,FFS,1,1,tid,NT); for(int k=0;k<TOPK;k++) prep(&AH[k],R,FFE,0,1,tid,NT); barrier();
  const char*nm[]={"ssm_in","ssm_out","router","lat_dn","lat_up","up_sh","dn_sh","experts","-","attn_qkvo","output"};
  for(int c=0;c<11;c++){ long by=0; barrier(); double t0=now();
    for(int rep=0;rep<3;rep++) for(int l=0;l<NL;l++){ layer_t*y=&L[l]; mat*ms[4]={0}; const act*as=&AX; int n=0;
      if(c==0&&y->kind=='M'){ms[n++]=&y->ssm_in;} if(c==1&&y->kind=='M'){ms[n++]=&y->ssm_out; as=&AY;}
      if(c==2&&y->kind=='E')ms[n++]=&y->router; if(c==3&&y->kind=='E')ms[n++]=&y->lat_dn; if(c==4&&y->kind=='E'){ms[n++]=&y->lat_up; as=&AL;}
      if(c==5&&y->kind=='E')ms[n++]=&y->up_sh; if(c==6&&y->kind=='E'){ms[n++]=&y->dn_sh; as=&AS;}
      if(c==9&&y->kind=='A'){ms[n++]=&y->q;ms[n++]=&y->k;ms[n++]=&y->v;ms[n++]=&y->o;}
      if(c==10&&l==0){ms[n++]=&OUTW;}
      for(int i=0;i<n;i++){ mv(ms[i],as,BUF,tid,NT); by+=ms[i]->rows*ms[i]->rowbytes; }
      if(c==7&&y->kind=='E'){ static float W1[TOPK]; for(int k=0;k<TOPK;k++) W1[k]=1.f; experts_phase(y,tid,SEL[0],W1); by+=(long)TOPK*(FFE*rowbytes(T_Q4_0,LAT)+LAT*rowbytes(T_Q4_0,FFE)); }
      if(0){ int up=c==7; tinfo*t=up?y->up_e:y->dn_e; long K=up?LAT:FFE, R=up?FFE:LAT, rb=rowbytes(T_Q4_0,K); long nr=(long)TOPK*R, a=nr*tid/NT,b=nr*(tid+1)/NT;
        for(long i=a;i<b;){ int k=i/R; long r=i%R,e=R; if((long)k*R+e>b) e=b-(long)k*R; mat me={DATA+t->off+(long)SEL[0][k]*R*rb,t->type,K,R,rb}; mvr(&me,up?&AL:&AH[k],HE,r,e); i=(long)k*R+e; }
        by+=(long)TOPK*R*rb; }
      barrier(); }
    if(tid==0){ double dt=now()-t0; printf("MB %-10s %7.1f MB/token  %6.2f ms/token  %6.1f GB/s\n",nm[c],by/3e6,dt*1e3/3,by/dt/1e9); } } }
static void* run(void*p){ int tid=(int)(long)p; TID=tid; if(USEAMX==2) amx_cfg_bf(); else if(USEAMX) amx_cfg(); cpu_set_t s;CPU_ZERO(&s);CPU_SET(tid,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  barrier(); double t0=now();
  if(MODE==5){ mbench(tid); return 0; }
  if(MODE==7){ speculate_mtp(tid); return 0; }
  if(MODE==8){ pfbench(tid); return 0; }
  if(MODE==3){ const int C=512; static int chunk[512];
    for(int ch=0;ch<NCHUNK;ch++){ if(tid==0){ memcpy(chunk,PROMPT+ch*C,sizeof chunk); if(BOS>=0) chunk[0]=BOS; } reset_state(tid);
      if(USEPF){ prefill(chunk,C,0,tid,0); for(int t=C/2;t<C-1;t++){ logits_of(t,tid); if(tid==0){ NLL_SUM+=nll_of(LOGITS,chunk[t+1]); NLL_N++; } barrier(); } }
      else for(int t=0;t<C-1;t++){ forward(chunk[t],t,tid,t>=C/2); if(tid==0 && t>=C/2){ NLL_SUM+=nll_of(LOGITS,chunk[t+1]); NLL_N++; } barrier(); }
      if(tid==0) printf("chunk %d: running PPL %.4f (%ld scored tokens) %.1fs\n",ch+1,exp(NLL_SUM/NLL_N),NLL_N,now()-t0); barrier(); }
    return 0; }
  if(USEPF){ for(int i=0;i<NP;i+=PB){ int n=NP-i<PB?NP-i:PB; prefill(PROMPT+i,n,i,tid,i+n==NP); } } else for(int i=0;i<NP;i++) forward(PROMPT[i],i,tid,i==NP-1);
  if(tid==0){ T_PROMPT=now()-t0; memset(PT,0,sizeof PT); } barrier(); t0=now();
  for(int g=0;g<NGEN;g++){ if(tid==0){ int best=0; for(int i=1;i<VOCAB;i++) if(LOGITS[i]>LOGITS[best])best=i; OUTTOK[g]=best; } barrier();
    if(g<NGEN-1){ if(getenv("PFGEN")) prefill(OUTTOK+g,1,NP+g,tid,1); else forward(OUTTOK[g],NP+g,tid,1); } }
  if(tid==0) T_GEN=now()-t0; return 0; }

int main(int c,char**v){ setvbuf(stdout,0,_IONBF,0);
  if(c<5){ fprintf(stderr,"usage: engine2 model.gguf threads ngen mode(0 gen,3 ppl) [nchunk] tokens...\n"); return 1; }
  BAR_OLD=getenv("BAROLD")!=0; const char*path=v[1]; NT=atoi(v[2]); NGEN=atoi(v[3]); MODE=atoi(v[4]); int ai=5; if(MODE==3) NCHUNK=atoi(v[ai++]);
  for(int i=ai;i<c;i++) PROMPT[NP++]=atoi(v[i]);
  if(NSH%NT || NSH/NT>NSH/NG){ fprintf(stderr,"threads must divide %d and be >= %d\n",NSH,NG); return 1; }
  double tl=now(); load_gguf(path,NT); printf("loaded %.1f GB in %.1fs (bos=%ld eos=%ld add_bos=%d)\n",DATASZ/1e9,now()-tl,KV_BOS,KV_EOS,KV_ADDBOS);
  if(KV_ADDBOS==0) BOS=-1; else if(KV_BOS>=0) BOS=KV_BOS;
  { double tr=now(); repack_all(NT); printf("repacked Q4_0/Q8_0 in %.1fs\n",now()-tr); }
  bind_model();
  { long by=0; for(int l=0;l<NL;l++){ layer_t*y=&L[l]; if(y->kind=='M') by+=y->ssm_in.rows*y->ssm_in.rowbytes+y->ssm_out.rows*y->ssm_out.rowbytes;
      else if(y->kind=='A') by+=y->q.rows*y->q.rowbytes+y->k.rows*y->k.rowbytes*2+y->o.rows*y->o.rowbytes;
      else by+=y->router.rows*y->router.rowbytes+y->lat_dn.rows*y->lat_dn.rowbytes+y->lat_up.rows*y->lat_up.rowbytes+y->up_sh.rows*y->up_sh.rowbytes+y->dn_sh.rows*y->dn_sh.rowbytes
             +(long)TOPK*(FFE*rowbytes(T_Q4_0,LAT)+LAT*rowbytes(T_Q4_0,FFE)); }
    by+=OUTW.rows*OUTW.rowbytes; printf("weight bytes touched per token: %.2f GB (ceiling at 136 GB/s: %.1f t/s)\n",by/1e9,136e9/by); }
  for(int l=0;l<NL;l++){ if(L[l].kind=='M'){ for(int b=0;b<2;b++){ CONVB[l][b]=aligned_alloc(64,4L*CONVC*3); SSMB[l][b]=aligned_alloc(64,4L*NSH*SHD*DS); memset(CONVB[l][b],0,4L*CONVC*3); memset(SSMB[l][b],0,4L*NSH*SHD*DS); } CONVS[l]=CONVB[l][0]; SSMS[l]=SSMB[l][0]; }
    if(L[l].kind=='A'){ KC[l]=aligned_alloc(64,4L*MAXP*NKV*HD); VC[l]=aligned_alloc(64,4L*MAXP*NKV*HD); } }
  act_alloc(&AX,D); act_alloc(&AY,DIN); act_alloc(&AL,LAT); act_alloc(&AS,FFS); act_alloc(&AM,LAT); for(int k=0;k<TOPK;k++) act_alloc(&AH[k],FFE);
  HE=aligned_alloc(64,4L*TOPK*FFE);
  if(MODE==7){ if(getenv("SPECK")) SPECK=atoi(getenv("SPECK")); else SPECK=3; SPECAD=getenv("SPECFIX")==0; if(getenv("SPECMAX")) SPECMAXK=atoi(getenv("SPECMAX")); if(SPECMAXK>SPECT-1) SPECMAXK=SPECT-1; if(getenv("SPC0")) SPC0=atof(getenv("SPC0")); if(getenv("SPC1")) SPC1=atof(getenv("SPC1")); if(SPECK<1)SPECK=1; if(SPECK>SPECT-1)SPECK=SPECT-1; LOGB=aligned_alloc(64,4L*SPECT*VOCAB); HB=aligned_alloc(64,4L*SPECT*D); spec_alloc();
    load_mtp(getenv("MTP")?getenv("MTP"):"/root/models/S-mtp-Q4_0.gguf",NT); if(NP>PB){ fprintf(stderr,"spec mode: prompt must be <= %d tokens\n",PB); return 1; } }
  amx_perm(); USEAMX=AMX_OK && !getenv("NOAMX") ? (getenv("AMXI8")?1:2) : 0; if(getenv("AMXT")) AMXT=atoi(getenv("AMXT")); if(getenv("NOBT3")) BT3=0; if(getenv("UW")) UW=atoi(getenv("UW")); if(UW<1||UW>UWMAX||42%UW) UW=7; if(getenv("AMXMIN")) AMXMIN=atoi(getenv("AMXMIN")); if(AMXT>NT) AMXT=NT; printf("AMX %s (%d GEMM threads)\n",USEAMX==2?"bf16":USEAMX?"int8":"off",USEAMX?AMXT:NT);
  USEPF=getenv("NOPF")==0; if(USEPF){ double tb=now(); build_prefill(NT); prefill_alloc(); printf("prefill tiles built in %.1fs\n",now()-tb); }
  if(MODE==0 && BOS>=0 && NP>0 && PROMPT[0]!=BOS){ memmove(PROMPT+1,PROMPT,4L*NP); PROMPT[0]=BOS; NP++; }
  pthread_t th[64]; for(int t=0;t<NT;t++) pthread_create(&th[t],0,run,(void*)(long)t); for(int t=0;t<NT;t++) pthread_join(th[t],0);
  if(MODE==5||MODE==8) return 0;
  if(MODE==3){ printf("FINAL PPL %.4f over %ld tokens\n",exp(NLL_SUM/NLL_N),NLL_N); return 0; }
  if(MODE==7){ long gen=SP_PASS+SP_ACC; printf("SPEC K=%d%s (avg %.2f): %ld tokens in %.2fs = %.2f t/s; passes %ld, accepted %ld/%ld drafts (%.1f%%), %.2f tokens/pass [draft %.2fs verify %.2fs replay+mtp-refresh %.2fs; mtp prompt fill %.2fs]\n",
      SPECK,SPECAD?" adaptive":"",(double)SP_KSUM/(SP_PASS?SP_PASS:1),gen,T_GEN,gen/T_GEN,SP_PASS,SP_ACC,SP_DRAFT,100.0*SP_ACC/(SP_DRAFT?SP_DRAFT:1),(double)gen/(SP_PASS?SP_PASS:1),SP_TD,SP_TV,SP_TR,SP_TM);
    printf("OUT"); for(int g=0;g<NGEN;g++) printf(" %d",OUTTOK[g]); printf("\n"); return 0; }
  printf("prompt %d tokens in %.2fs (%.2f t/s)  [prefill: mamba %.2fs attn %.2fs moe %.2fs]\n",NP,T_PROMPT,NP/T_PROMPT,PFT[0],PFT[1],PFT[2]);
  if(getenv("PFMV")) printf("moe phases (s, all layers): router %.3f latdn+upsh %.3f topk/quant/route %.3f experts %.3f dnsh+wait %.3f reduce %.3f latup %.3f\n",PFM[0],PFM[1],PFM[2],PFM[3],PFM[4],PFM[5],PFM[6]);
  printf("generated %d tokens in %.2fs: %.2f t/s  [mamba %.1f ms, attn %.1f ms, moe %.1f ms, out %.1f ms per token]\n",NGEN,T_GEN,(NGEN-1)/T_GEN,
    PT[0]*1e3/(NGEN-1),PT[1]*1e3/(NGEN-1),PT[2]*1e3/(NGEN-1),PT[3]*1e3/(NGEN-1));
  printf("OUT"); for(int g=0;g<NGEN;g++) printf(" %d",OUTTOK[g]); printf("\n"); return 0; }
