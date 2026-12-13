// engine_oss.c -- gpt-oss-120b (OpenAI, MoE: 36 layers, 128 experts top-4, MXFP4 experts, Q8_0 attention) CPU inference engine.
// Weights are repacked at load into 16-row transposed tiles so one VPDPBUSD computes 16 rows x 4 inputs with a broadcast
// activation dword (no horizontal sums). Experts stay at their native 4.25 bits/weight (MXFP4 nibbles -> int8 by VPSHUFB).
// Protocol on stdin (one job per line), tokens streamed on stdout:
//   G keep maxgen temp top_p top_k min_p seed nprobs n t1..tn   keep the first `keep` cached positions, feed n tokens, then generate
//   -> "T id" per generated token (+ "L id lp ..." when nprobs>0), then "D npos nprompt ngen tprompt tgen"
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
#include <sys/syscall.h>
#include <dirent.h>

#ifndef NL
#define NL 36          // gpt-oss-120b; build with -DNL=24 -DNE=32 for gpt-oss-20b (same width, heads and formats)
#endif
#define D 2880
#define NB 90            // D/32 blocks
#define RG 180           // D/16 row groups
#define VOCAB 201088
#define NH 64
#define NKV 8
#define HD 64
#define QD 4096          // NH*HD
#define KD 512           // NKV*HD
#ifndef NE
#define NE 128
#endif
#define TOPK 4
#define SWA 128
#define MXE (RG*NB*16L)  // exponent bytes per expert matrix
#define MXN (RG*NB*256L) // nibble bytes per expert matrix
static long MAXP=65536; static int NT=32; static float EPS=1e-5f;
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void* big(long n){ n=(n+(2L<<20)-1)&~((2L<<20)-1); void*p=mmap(0,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); if(p==MAP_FAILED){perror("mmap");exit(1);} madvise(p,n,MADV_HUGEPAGE); return p; }

// ---------------- GGUF
typedef struct { char name[96]; int nd; long ne[4]; int type; long off; } tinfo;
static tinfo *TI; static long NTI, DOFF; static int FD; static uint8_t *FB; static long FBP;
static uint64_t rdu(int n){ uint64_t v=0; memcpy(&v,FB+FBP,n); FBP+=n; return v; }
static void rdstr(char*out,int cap){ long n=rdu(8); if(out){ int m=n<cap-1?n:cap-1; memcpy(out,FB+FBP,m); out[m]=0; } FBP+=n; }
static void skipval(int t){ static const int sz[]={1,1,2,2,4,4,4,1,0,0,8,8,8}; if(t==8){ rdstr(0,0); return; } if(t==9){ int at=rdu(4); long n=rdu(8); for(long i=0;i<n;i++) skipval(at); return; } FBP+=sz[t]; }
static void gguf_open(const char*path){ FD=open(path,O_RDONLY); if(FD<0){perror(path);exit(1);} long n=96L<<20; FB=malloc(n); if(pread(FD,FB,n,0)<1024){fprintf(stderr,"short read\n");exit(1);}
  if(memcmp(FB,"GGUF",4)){fprintf(stderr,"not gguf\n");exit(1);} FBP=4; rdu(4); NTI=rdu(8); long nkv=rdu(8), align=32;
  for(long i=0;i<nkv;i++){ char key[256]; rdstr(key,256); int t=rdu(4); if(!strcmp(key,"general.alignment")){ align=rdu(4); continue; } skipval(t); }
  TI=calloc(NTI,sizeof(tinfo));
  for(long i=0;i<NTI;i++){ rdstr(TI[i].name,96); TI[i].nd=rdu(4); for(int d=0;d<4;d++)TI[i].ne[d]=1; for(int d=0;d<TI[i].nd;d++) TI[i].ne[d]=rdu(8); TI[i].type=rdu(4); TI[i].off=rdu(8); }
  DOFF=(FBP+align-1)/align*align; free(FB); }
static tinfo* tfind(const char*name){ for(long i=0;i<NTI;i++) if(!strcmp(TI[i].name,name)) return &TI[i]; fprintf(stderr,"tensor %s missing\n",name); exit(2); }
static void pread_all(void*dst,long n,long off){ long g=0; while(g<n){ long r=pread(FD,(char*)dst+g,n-g,off+g); if(r<=0){perror("pread");exit(1);} g+=r; } }
static void* tload(const char*fmt,int l,long expect_bytes){ char nm[128]; snprintf(nm,128,fmt,l); tinfo*t=tfind(nm); void*p=aligned_alloc(64,(expect_bytes+63)&~63L); pread_all(p,expect_bytes,DOFF+t->off); return p; }

static int F16Q, PFM=6, PFQ=3, A16=1, PBMIN=2, USEASM=1;   // emulate llama.cpp f16 queries; prefetch distances (tiles); 15-bit activations (two int8 passes)
// ---------------- quantised activation (same scheme as ggml Q8_0: per 32-block scale, int8)
typedef struct { int8_t q[QD] __attribute__((aligned(64))); uint8_t u[QD] __attribute__((aligned(64))); int8_t q2[QD] __attribute__((aligned(64))); uint8_t u2[QD] __attribute__((aligned(64))); float d[QD/32]; int32_t s[QD/32]; } qact;
static void quant(const float*x,long n,qact*a){
  if(A16){ const __m512i r64=_mm512_set1_epi32(64);
    for(long b=0;b<n/32;b++){ __m512 v0=_mm512_loadu_ps(x+b*32),v1=_mm512_loadu_ps(x+b*32+16);
      float amax=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0),_mm512_abs_ps(v1))); float d=amax/16191.f, id=amax!=0.f?16191.f/amax:0.f; __m512 idv=_mm512_set1_ps(id);
      __m512i i0=_mm512_cvtps_epi32(_mm512_mul_ps(v0,idv)), i1=_mm512_cvtps_epi32(_mm512_mul_ps(v1,idv));
      __m512i h0=_mm512_srai_epi32(_mm512_add_epi32(i0,r64),7), h1=_mm512_srai_epi32(_mm512_add_epi32(i1,r64),7), l0=_mm512_sub_epi32(i0,_mm512_slli_epi32(h0,7)), l1=_mm512_sub_epi32(i1,_mm512_slli_epi32(h1,7));
      _mm_store_si128((__m128i*)(a->q+b*32),_mm512_cvtepi32_epi8(h0)); _mm_store_si128((__m128i*)(a->q+b*32+16),_mm512_cvtepi32_epi8(h1));
      _mm_store_si128((__m128i*)(a->q2+b*32),_mm512_cvtepi32_epi8(l0)); _mm_store_si128((__m128i*)(a->q2+b*32+16),_mm512_cvtepi32_epi8(l1));
      a->s[b]=_mm512_reduce_add_epi32(_mm512_add_epi32(i0,i1)); a->d[b]=d; }
    for(long i=0;i<n;i+=64){ _mm512_store_si512(a->u+i,_mm512_xor_si512(_mm512_load_si512(a->q+i),_mm512_set1_epi8((char)0x80))); _mm512_store_si512(a->u2+i,_mm512_xor_si512(_mm512_load_si512(a->q2+i),_mm512_set1_epi8((char)0x80))); }
    return; }
  for(long b=0;b<n/32;b++){ __m512 v0=_mm512_loadu_ps(x+b*32),v1=_mm512_loadu_ps(x+b*32+16);
    float amax=_mm512_reduce_max_ps(_mm512_max_ps(_mm512_abs_ps(v0),_mm512_abs_ps(v1))); float d=amax/127.f, id=amax!=0.f?127.f/amax:0.f; __m512 idv=_mm512_set1_ps(id);
    __m512i i0=_mm512_cvtps_epi32(_mm512_mul_ps(v0,idv)), i1=_mm512_cvtps_epi32(_mm512_mul_ps(v1,idv));
    _mm_store_si128((__m128i*)(a->q+b*32),_mm512_cvtepi32_epi8(i0)); _mm_store_si128((__m128i*)(a->q+b*32+16),_mm512_cvtepi32_epi8(i1));
    a->s[b]=_mm512_reduce_add_epi32(_mm512_add_epi32(i0,i1)); a->d[b]=_cvtsh_ss(_cvtss_sh(d,0)); }
  for(long i=0;i<n;i+=64) _mm512_store_si512(a->u+i,_mm512_xor_si512(_mm512_load_si512(a->q+i),_mm512_set1_epi8((char)0x80))); }

// ---------------- Q8_0 tiles: per (rowgroup,block) 576 B = 16 f16 scales | 16 i16 row sums | 8x64 B weights (vector c: row i bytes 4i.. = w_i[4c..4c+3])
static void repack_q8(uint8_t*dst,const uint8_t*src,long rows,long nb){
  for(long g=0;g<rows/16;g++) for(long b=0;b<nb;b++){ uint8_t*t=dst+(g*nb+b)*576;
    for(int i=0;i<16;i++){ const uint8_t*blk=src+((g*16+i)*nb+b)*34; memcpy(t+2*i,blk,2); int16_t ws=0; for(int k=0;k<32;k++) ws+=(int8_t)blk[2+k]; memcpy(t+32+2*i,&ws,2);
      for(int c=0;c<8;c++) memcpy(t+64+64*c+4*i,blk+2+4*c,4); } } }
void q8_a(const uint8_t*m,long nb,const void*a,float*y,long g0,long g1,int a16,int pfq);   // kernels/gen.asm; the C below is the reference (NOASM=1)
static void q8_rows(const uint8_t*m,long nb,const qact*a,float*y,long g0,long g1){ if(USEASM){ q8_a(m,nb,a,y,g0,g1,A16,PFQ); return; }
  const int32_t*u32=(const int32_t*)a->u,*v32=(const int32_t*)a->u2;
  for(long g=g0;g<g1;g+=4){ int ng=g1-g<4?(int)(g1-g):4; __m512 acc[4]; const uint8_t*T[4]; for(int i=0;i<4;i++){ acc[i]=_mm512_setzero_ps(); T[i]=m+(g+(i<ng?i:0))*nb*576; }
    for(long b=0;b<nb;b++){ __m512i x[8]; for(int j=0;j<8;j++) x[j]=_mm512_set1_epi32(u32[b*8+j]); __m512 dv=_mm512_set1_ps(a->d[b]);
      if(A16){ __m512i z[8]; for(int j=0;j<8;j++) z[j]=_mm512_set1_epi32(v32[b*8+j]);
        for(int i=0;i<4;i++){ const uint8_t*t=T[i]+b*576; __m512i t0=_mm512_setzero_si512(),t1=t0,t2=t0,t3=t0;
          if(PFQ){ const char*pf=(const char*)t+PFQ*576L; for(int k=0;k<9;k++) _mm_prefetch(pf+64*k,_MM_HINT_T0); }
          for(int c=0;c<4;c++){ __m512i w0=_mm512_load_si512(t+64+128*c),w1=_mm512_load_si512(t+128+128*c);
            t0=_mm512_dpbusd_epi32(t0,x[2*c],w0); t1=_mm512_dpbusd_epi32(t1,x[2*c+1],w1); t2=_mm512_dpbusd_epi32(t2,z[2*c],w0); t3=_mm512_dpbusd_epi32(t3,z[2*c+1],w1); }
          __m512i ws=_mm512_cvtepi16_epi32(_mm256_load_si256((const __m256i*)(t+32)));   // (128*hi+lo) with hi=uh-128, lo=ul-128  ->  128*dp_h + dp_l - 128*129*ws
          __m512i tt=_mm512_sub_epi32(_mm512_add_epi32(_mm512_slli_epi32(_mm512_add_epi32(t0,t1),7),_mm512_add_epi32(t2,t3)),_mm512_mullo_epi32(ws,_mm512_set1_epi32(128*129)));
          acc[i]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(tt),_mm512_mul_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i*)t)),dv),acc[i]); }
        continue; }
      for(int i=0;i<4;i++){ const uint8_t*t=T[i]+b*576; __m512i t0=_mm512_setzero_si512(),t1=_mm512_setzero_si512();
        if(PFQ){ const char*pf=(const char*)t+PFQ*576L; for(int k=0;k<9;k++) _mm_prefetch(pf+64*k,_MM_HINT_T0); }
        for(int c=0;c<4;c++){ t0=_mm512_dpbusd_epi32(t0,x[2*c],_mm512_load_si512(t+64+128*c)); t1=_mm512_dpbusd_epi32(t1,x[2*c+1],_mm512_load_si512(t+128+128*c)); }
        __m512i tt=_mm512_sub_epi32(_mm512_add_epi32(t0,t1),_mm512_slli_epi32(_mm512_cvtepi16_epi32(_mm256_load_si256((const __m256i*)(t+32))),7));
        acc[i]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(tt),_mm512_mul_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i*)t)),dv),acc[i]); } }
    for(int i=0;i<ng;i++) _mm512_storeu_ps(y+(g+i)*16,acc[i]); } }

// ---------------- MXFP4 tiles: exponents [rg][b][16] and nibbles [rg][b][4x64 B] (vector c: row i bytes 4i.. = qs_i[4c..4c+3];
// low nibbles are inputs 4c.., high nibbles inputs 16+4c..). value = k[nibble] * 2^(e-128), k = {0,1,2,3,4,6,8,12,-0,-1,...}
static void repack_mx(uint8_t*ex,uint8_t*nib,const uint8_t*src){
  for(long g=0;g<RG;g++) for(long b=0;b<NB;b++){ uint8_t*e=ex+(g*NB+b)*16,*t=nib+(g*NB+b)*256;
    for(int i=0;i<16;i++){ const uint8_t*blk=src+((g*16+i)*NB+b)*17; e[i]=blk[0]?blk[0]-1:0; for(int c=0;c<4;c++) memcpy(t+64*c+4*i,blk+1+4*c,4); } } }
void mx4_a16(const uint8_t*ex,const uint8_t*nib,const void*a,float*y,long groups,long pf_bytes);   // kernels/mx4.asm
_Static_assert(__builtin_offsetof(qact,q2)==8192 && __builtin_offsetof(qact,d)==16384 && __builtin_offsetof(qact,s)==16896,"qact layout is known to mx4.asm");
static void mx_rows(const uint8_t*ex,const uint8_t*nib,const qact*a,float*y,long g0,long g1){ const int32_t*q32=(const int32_t*)a->q,*r32=(const int32_t*)a->q2;
  if(A16&&USEASM){ long n4=(g1-g0)/4; if(n4) mx4_a16(ex+g0*NB*16,nib+g0*NB*256,a,y+g0*16,n4,PFM*256L); g0+=4*n4; if(g0>=g1) return; }
  const __m512i mk=_mm512_set1_epi8(15), lut=_mm512_broadcast_i32x4(_mm_setr_epi8(12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0));
  for(long g=g0;g<g1;g+=4){ int ng=g1-g<4?(int)(g1-g):4; __m512 acc[4]; const uint8_t*N[4],*E[4]; for(int i=0;i<4;i++){ long gg=g+(i<ng?i:0); acc[i]=_mm512_setzero_ps(); N[i]=nib+gg*NB*256; E[i]=ex+gg*NB*16; }
    for(long b=0;b<NB;b++){ __m512i x[8]; for(int j=0;j<8;j++) x[j]=_mm512_set1_epi32(q32[b*8+j]); __m512i off=_mm512_set1_epi32(12*a->s[b]); __m512 dv=_mm512_set1_ps(a->d[b]);
      if(A16){ __m512i z[8]; for(int j=0;j<8;j++) z[j]=_mm512_set1_epi32(r32[b*8+j]);
        for(int i=0;i<4;i++){ const uint8_t*t=N[i]+b*256; __m512i t0=_mm512_setzero_si512(),t1=t0,t2=t0,t3=t0;
          if(PFM){ const char*pf=(const char*)t+PFM*256L; _mm_prefetch(pf,_MM_HINT_T0); _mm_prefetch(pf+64,_MM_HINT_T0); _mm_prefetch(pf+128,_MM_HINT_T0); _mm_prefetch(pf+192,_MM_HINT_T0); }
          for(int c=0;c<4;c++){ __m512i w=_mm512_load_si512(t+64*c), wl=_mm512_permutexvar_epi8(w,lut), wh=_mm512_permutexvar_epi8(_mm512_srli_epi16(w,4),lut);   // VPERMB reads index bits 0-5; the table repeats every 16
            t0=_mm512_dpbusd_epi32(t0,wl,x[c]); t1=_mm512_dpbusd_epi32(t1,wh,x[4+c]); t2=_mm512_dpbusd_epi32(t2,wl,z[c]); t3=_mm512_dpbusd_epi32(t3,wh,z[4+c]); }
          __m512i tt=_mm512_sub_epi32(_mm512_add_epi32(_mm512_slli_epi32(_mm512_add_epi32(t0,t1),7),_mm512_add_epi32(t2,t3)),off);   // s[b] already holds sum(128*hi+lo)
          acc[i]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(tt),_mm512_mul_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(E[i]+b*16))),23)),dv),acc[i]); }
        continue; }
      for(int i=0;i<4;i++){ const uint8_t*t=N[i]+b*256; __m512i t0=_mm512_setzero_si512(),t1=_mm512_setzero_si512();
        if(PFM){ const char*pf=(const char*)t+PFM*256L; _mm_prefetch(pf,_MM_HINT_T0); _mm_prefetch(pf+64,_MM_HINT_T0); _mm_prefetch(pf+128,_MM_HINT_T0); _mm_prefetch(pf+192,_MM_HINT_T0); }
        for(int c=0;c<4;c++){ __m512i w=_mm512_load_si512(t+64*c);
          t0=_mm512_dpbusd_epi32(t0,_mm512_shuffle_epi8(lut,_mm512_and_si512(w,mk)),x[c]);
          t1=_mm512_dpbusd_epi32(t1,_mm512_shuffle_epi8(lut,_mm512_and_si512(_mm512_srli_epi16(w,4),mk)),x[4+c]); }
        __m512i tt=_mm512_sub_epi32(_mm512_add_epi32(t0,t1),off);
        __m512 sc=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu8_epi32(_mm_load_si128((const __m128i*)(E[i]+b*16))),23));
        acc[i]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(tt),_mm512_mul_ps(sc,dv),acc[i]); } }
    for(int i=0;i<ng;i++) _mm512_storeu_ps(y+(g+i)*16,acc[i]); } }

// ---------------- LM-head sketch: a 4-bit copy of the Q8 output matrix (w4 = round(w/16), stored +8) in the same transposed
// nibble layout as the experts. One cheap pass over it (326 MB instead of 651 MB) finds every token that can matter for
// sampling; only those get exact logits from the row-major Q8 rows.
static void repack_sketch(uint8_t*sc,uint8_t*nib,const uint8_t*src,long rows,long nb){
  for(long g=0;g<rows/16;g++) for(long b=0;b<nb;b++){ uint8_t*h=sc+(g*nb+b)*32,*t=nib+(g*nb+b)*256;
    for(int i=0;i<16;i++){ const uint8_t*blk=src+((g*16+i)*nb+b)*34; memcpy(h+2*i,blk,2); uint8_t n[32];
      for(int k=0;k<32;k++){ int w=((int8_t)blk[2+k]+8)>>4; if(w>7) w=7; n[k]=(uint8_t)(w+8); }
      for(int c=0;c<4;c++) for(int kk=0;kk<4;kk++) t[64*c+4*i+kk]=(uint8_t)(n[4*c+kk]|(n[16+4*c+kk]<<4)); } } }
static int32_t SHI[NB];   // per-block sum of the hi activation bytes
void sk_a(const uint8_t*sc,const uint8_t*nib,const void*a,const int32_t*SHI,float*y,long g0,long g1,int a16,int pfm);   // kernels/gen.asm; C reference below
static void sk_rows(const uint8_t*sc,const uint8_t*nib,const qact*a,const int32_t*SHI,float*y,long g0,long g1){ if(USEASM){ sk_a(sc,nib,a,SHI,y,g0,g1,A16,PFM); return; }
  const int32_t*q32=(const int32_t*)a->q; const float f=A16?2048.f:16.f;
  const __m512i idt=_mm512_broadcast_i32x4(_mm_setr_epi8(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
  for(long g=g0;g<g1;g+=4){ int ng=g1-g<4?(int)(g1-g):4; __m512 acc[4]; const uint8_t*N[4],*S[4]; for(int i=0;i<4;i++){ long gg=g+(i<ng?i:0); acc[i]=_mm512_setzero_ps(); N[i]=nib+gg*NB*256; S[i]=sc+gg*NB*32; }
    for(long b=0;b<NB;b++){ __m512i x[8]; for(int j=0;j<8;j++) x[j]=_mm512_set1_epi32(q32[b*8+j]); __m512i off=_mm512_set1_epi32(8*SHI[b]); __m512 dv=_mm512_set1_ps(a->d[b]*f);
      for(int i=0;i<4;i++){ const uint8_t*t=N[i]+b*256; __m512i t0=_mm512_setzero_si512(),t1=t0;
        if(PFM){ const char*pf=(const char*)t+PFM*256L; _mm_prefetch(pf,_MM_HINT_T0); _mm_prefetch(pf+64,_MM_HINT_T0); _mm_prefetch(pf+128,_MM_HINT_T0); _mm_prefetch(pf+192,_MM_HINT_T0); }
        for(int c=0;c<4;c++){ __m512i w=_mm512_load_si512(t+64*c); t0=_mm512_dpbusd_epi32(t0,_mm512_permutexvar_epi8(w,idt),x[c]); t1=_mm512_dpbusd_epi32(t1,_mm512_permutexvar_epi8(_mm512_srli_epi16(w,4),idt),x[4+c]); }
        acc[i]=_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_add_epi32(t0,t1),off)),_mm512_mul_ps(_mm512_cvtph_ps(_mm256_load_si256((const __m256i*)(S[i]+b*32))),dv),acc[i]); } }
    for(int i=0;i<ng;i++) _mm512_storeu_ps(y+(g+i)*16,acc[i]); } }
static float exact_row(const uint8_t*raw,int r,const qact*a){ const uint8_t*p=raw+(long)r*NB*34; float s=0;
  for(int b=0;b<NB;b++){ uint16_t h; memcpy(&h,p+b*34,2); __m512i w=_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(p+b*34+2)));
    int sh=_mm512_reduce_add_epi32(_mm512_madd_epi16(w,_mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i*)(a->q+b*32)))));
    if(A16){ int sl=_mm512_reduce_add_epi32(_mm512_madd_epi16(w,_mm512_cvtepi8_epi16(_mm256_load_si256((const __m256i*)(a->q2+b*32))))); s+=_cvtsh_ss(h)*a->d[b]*(float)(128*sh+sl); }
    else s+=_cvtsh_ss(h)*a->d[b]*(float)sh; }
  return s; }

// ---------------- model
typedef struct { float *attn_norm,*post_norm,*qb,*kb,*vb,*ob,*sinks,*gi_w,*gi_b,*bias[3]; uint8_t *qkv,*o,*ex[3],*nib[3]; } layer;   // [0]=gate [1]=up [2]=down
static layer LY[NL]; static uint8_t *EMB,*HEAD,*HEADRAW,*HSC,*HNB; static float *OUTNORM;
static const char*MXNAME[3]={"blk.%d.ffn_gate_exps.weight","blk.%d.ffn_up_exps.weight","blk.%d.ffn_down_exps.weight"};
static atomic_long LNEXT; static long MXOFF[NL][3];
static int FDD=-1;
static void* mx_loader(void*a){ long EB=RG*16*NB*17L; uint8_t*tmp=aligned_alloc(4096,EB+8192);
  for(;;){ long j=atomic_fetch_add(&LNEXT,1); if(j>=(long)NL*3*NE) break; int l=j/(3*NE), m=(j/NE)%3, e=j%NE;
    long off=MXOFF[l][m]+e*EB, o0=off&~4095L, len=((off+EB-o0)+4095)&~4095L; const uint8_t*src=tmp+(off-o0);
    if(FDD>=0){ long g=0; while(g<len){ long r=pread(FDD,tmp+g,len-g,o0+g); if(r<=0) break; g+=r; } if(g<off+EB-o0){ fprintf(stderr,"direct read failed\n"); exit(1); } } else { pread_all(tmp,EB,off); src=tmp; }
    repack_mx(LY[l].ex[m]+e*MXE,LY[l].nib[m]+e*MXN,src); }
  free(tmp); return 0; }
static void* q8tiles(const char*fmt,int l,long rows,long nb,uint8_t*dst){ uint8_t*src=tload(fmt,l,rows*nb*34); if(!dst) dst=big(rows/16*nb*576); repack_q8(dst,src,rows,nb); free(src); return dst; }
static void load_model(const char*path){ gguf_open(path); double t0=now();
  { tinfo*t=tfind("blk.0.ffn_gate_exps.weight"); if(t->ne[0]!=D||t->ne[1]!=D||t->ne[2]!=NE||tfind("token_embd.weight")->ne[1]!=VOCAB){ fprintf(stderr,"unexpected model shape\n"); exit(2); } }
  EMB=tload("token_embd.weight",0,(long)VOCAB*NB*34); OUTNORM=tload("output_norm.weight",0,4L*D);
  HEADRAW=tload("output.weight",0,(long)VOCAB*NB*34); HEAD=big(VOCAB/16*NB*576L); repack_q8(HEAD,HEADRAW,VOCAB,NB);
  HSC=big(VOCAB/16*NB*32L); HNB=big(VOCAB/16*NB*256L); repack_sketch(HSC,HNB,HEADRAW,VOCAB,NB);
  uint8_t*EXA=big((long)NL*3*NE*MXE), *NIBA=big((long)NL*3*NE*MXN);
  for(int l=0;l<NL;l++){ layer*L=&LY[l];
    L->attn_norm=tload("blk.%d.attn_norm.weight",l,4L*D); L->post_norm=tload("blk.%d.post_attention_norm.weight",l,4L*D);
    L->qb=tload("blk.%d.attn_q.bias",l,4L*QD); L->kb=tload("blk.%d.attn_k.bias",l,4L*KD); L->vb=tload("blk.%d.attn_v.bias",l,4L*KD); L->ob=tload("blk.%d.attn_output.bias",l,4L*D);
    L->sinks=tload("blk.%d.attn_sinks.weight",l,4L*NH); L->gi_w=tload("blk.%d.ffn_gate_inp.weight",l,4L*D*NE); L->gi_b=tload("blk.%d.ffn_gate_inp.bias",l,4L*NE);
    L->bias[0]=tload("blk.%d.ffn_gate_exps.bias",l,4L*D*NE); L->bias[1]=tload("blk.%d.ffn_up_exps.bias",l,4L*D*NE); L->bias[2]=tload("blk.%d.ffn_down_exps.bias",l,4L*D*NE);
    L->qkv=big((QD+2*KD)/16*NB*576L); q8tiles("blk.%d.attn_q.weight",l,QD,NB,L->qkv); q8tiles("blk.%d.attn_k.weight",l,KD,NB,L->qkv+QD/16*NB*576L); q8tiles("blk.%d.attn_v.weight",l,KD,NB,L->qkv+(QD+KD)/16*NB*576L);
    L->o=q8tiles("blk.%d.attn_output.weight",l,D,QD/32,0);
    for(int m=0;m<3;m++){ char nm[128]; snprintf(nm,128,MXNAME[m],l); MXOFF[l][m]=DOFF+tfind(nm)->off; L->ex[m]=EXA+((long)l*3+m)*NE*MXE; L->nib[m]=NIBA+((long)l*3+m)*NE*MXN; } }
  fprintf(stderr,"attention + head loaded in %.1fs\n",now()-t0); if(!getenv("NODIRECT")) FDD=open(path,O_RDONLY|O_DIRECT); atomic_store(&LNEXT,0); pthread_t th[256]; for(int t=0;t<NT;t++) pthread_create(&th[t],0,mx_loader,0); for(int t=0;t<NT;t++) pthread_join(th[t],0);
  fprintf(stderr,"model loaded + repacked in %.1fs\n",now()-t0); }

// ---------------- math helpers
static inline __m512 exp512(__m512 x){ x=_mm512_min_ps(_mm512_max_ps(x,_mm512_set1_ps(-87.f)),_mm512_set1_ps(88.f));
  __m512 n=_mm512_roundscale_ps(_mm512_mul_ps(x,_mm512_set1_ps(1.44269504f)),0); __m512 r=_mm512_fnmadd_ps(n,_mm512_set1_ps(0.693145751953125f),x); r=_mm512_fnmadd_ps(n,_mm512_set1_ps(1.42860682e-6f),r);
  __m512 p=_mm512_set1_ps(1.f/720); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/120)); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/24)); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/6)); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(0.5f));
  p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f)); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f)); return _mm512_scalef_ps(p,n); }
static void rmsnorm(const float*x,const float*w,float*y){ __m512d a0=_mm512_setzero_pd(),a1=_mm512_setzero_pd(); for(int i=0;i<D;i+=16){ __m512d u=_mm512_cvtps_pd(_mm256_loadu_ps(x+i)),w2=_mm512_cvtps_pd(_mm256_loadu_ps(x+i+8)); a0=_mm512_fmadd_pd(u,u,a0); a1=_mm512_fmadd_pd(w2,w2,a1); } double ss=_mm512_reduce_add_pd(_mm512_add_pd(a0,a1)); float sc=1.f/sqrtf((float)(ss/D)+EPS); for(int i=0;i<D;i++) y[i]=x[i]*sc*w[i]; }
#define LDH(p) _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(p)))
static inline float dot64(const float*a,const uint16_t*b){ __m512 s=_mm512_mul_ps(_mm512_loadu_ps(a),LDH(b)); s=_mm512_fmadd_ps(_mm512_loadu_ps(a+16),LDH(b+16),s);
  s=_mm512_fmadd_ps(_mm512_loadu_ps(a+32),LDH(b+32),s); s=_mm512_fmadd_ps(_mm512_loadu_ps(a+48),LDH(b+48),s); return _mm512_reduce_add_ps(s); }
static float RFREQ[32], RMS;   // YaRN (factor 32, original context 4096, base 150000), NEOX pairing (i, i+32)
static void rope_init(void){ float base=150000.f, fs=1.f/32, lo=floorf(64*logf(4096.f/(32.f*2*M_PI))/(2*logf(base))), hi=ceilf(64*logf(4096.f/(1.f*2*M_PI))/(2*logf(base)));
  if(lo<0)lo=0; if(hi>63)hi=63; for(int i=0;i<32;i++){ float y=(i-lo)/fmaxf(0.001f,hi-lo), ramp=1-fminf(1,fmaxf(0,y)); RFREQ[i]=powf(base,-2.f*i/64)*(fs*(1-ramp)+ramp); }
  RMS=1.f+0.1f*logf(32.f); if(getenv("RDEBUG")) fprintf(stderr,"rope lo %.0f hi %.0f mscale %.4f\n",lo,hi,RMS); }
static void rope(float*x,int nheads,const float*cs,const float*sn){ for(int h=0;h<nheads;h++){ float*p=x+h*64; for(int i=0;i<32;i++){ float a=p[i],b=p[i+32]; p[i]=a*cs[i]-b*sn[i]; p[i+32]=a*sn[i]+b*cs[i]; } } }

// ---------------- shared forward state
// Barrier that scales to many threads: each worker writes only its own cache line; thread 0 waits for all of them, then
// publishes the next generation on a line the workers only read (no contended read-modify-write).
static __thread int TID; static struct { atomic_int v; char pad[60]; } BDONE[256] __attribute__((aligned(64))); static struct { atomic_int v; char pad[60]; } BGO __attribute__((aligned(64)));
static inline void barrier(void){ int g=atomic_load_explicit(&BGO.v,memory_order_acquire);
  if(TID){ atomic_store_explicit(&BDONE[TID].v,g+1,memory_order_release); while(atomic_load_explicit(&BGO.v,memory_order_acquire)==g) _mm_pause(); }
  else { for(int t=1;t<NT;t++) while(atomic_load_explicit(&BDONE[t].v,memory_order_acquire)!=g+1) _mm_pause(); atomic_store_explicit(&BGO.v,g+1,memory_order_release); } }
#define AL64 __attribute__((aligned(64)))
static float X[D] AL64,XN[D] AL64,QKV[QD+2*KD] AL64,AO[QD] AL64,OUT[D] AL64,FI[D] AL64,GU[TOPK][2][D] AL64,ACT[TOPK][D] AL64,DN[TOPK][D] AL64,SW[TOPK],INV[NH],LG[NE] AL64;
static float PART[256][8][64] AL64; static qact QA,QB,QE[TOPK]; static int SEL[TOPK];
static uint16_t *KC[NL],*VC[NL]; static float *SC,*LOGITS; static double PT[8];
enum { P_QKV, P_ATT, P_O, P_GU, P_DN, P_HEAD, P_SER };
#define TICK(k) if(tid==0){ t1=now(); PT[k]+=t1-t0; t0=t1; }
#define CVTH(x) _mm512_cvtps_ph(x,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC)

static void embed(int tok,float*x){ const uint8_t*r=EMB+(long)tok*NB*34; for(int b=0;b<NB;b++){ uint16_t h; memcpy(&h,r+b*34,2); float d=_cvtsh_ss(h); for(int k=0;k<32;k++) x[b*32+k]=d*(int8_t)r[b*34+2+k]; } }
static void rope_cs(int pos,float*cs,float*sn){ for(int i=0;i<32;i++){ float th=pos*RFREQ[i]; cs[i]=cosf(th)*RMS; sn[i]=sinf(th)*RMS; } }
// KV8EMU=1: round every cached key and value to what an 8-bit cache would hold (per 32 values: int8 x one f16 scale, as
// ggml Q8_0), still stored as f16 - the accuracy of an 8-bit cache without its kernels. For measurements only.
static int KV8EMU;
static inline void kv8emu(float*x){ for(int b=0;b<64;b+=32){ float am=0; for(int i=0;i<32;i++){ float a=fabsf(x[b+i]); if(a>am) am=a; }
    float d=_cvtsh_ss(_cvtss_sh(am/127.f,0)), id=d>0?1.f/d:0; for(int i=0;i<32;i++){ float q=rintf(x[b+i]*id); if(q>127) q=127; if(q<-127) q=-127; x[b+i]=q*d; } } }
// add biases, rotate Q and K, store K and V (f16) for this position
static void qkv_finish(const layer*L,int l,float*qkv,int pos,const float*cs,const float*sn){ for(int i=0;i<QD;i++) qkv[i]+=L->qb[i]; for(int i=0;i<KD;i++){ qkv[QD+i]+=L->kb[i]; qkv[QD+KD+i]+=L->vb[i]; }
  rope(qkv,NH,cs,sn); rope(qkv+QD,NKV,cs,sn);
  if(F16Q) for(int i=0;i<QD;i+=16) _mm512_storeu_ps(qkv+i,_mm512_cvtph_ps(CVTH(_mm512_loadu_ps(qkv+i))));
  if(KV8EMU) for(int g=0;g<NKV;g++){ if(KV8EMU!=2) kv8emu(qkv+QD+g*64); if(KV8EMU!=3) kv8emu(qkv+QD+KD+g*64); }   // 1 both, 2 values only, 3 keys only
  for(int g=0;g<NKV;g++) for(int i=0;i<64;i+=16){   // KV cache is grouped per kv head: [head][position][64], so each attention thread reads one contiguous stream
    uint16_t kt[16] AL64; _mm256_store_si256((__m256i*)kt,CVTH(_mm512_loadu_ps(qkv+QD+g*64+i))); uint16_t*kb=KC[l]+((long)g*MAXP+(pos&~15))*64+(pos&15);   // K: [16 positions][64 dims][position in the 16]
    for(int d=0;d<16;d++) kb[(i+d)*16]=kt[d];
    _mm256_storeu_si256((__m256i*)(VC[l]+((long)g*MAXP+pos)*64+i),CVTH(_mm512_loadu_ps(qkv+QD+KD+g*64+i))); } }
// softmax over n scores plus the sink (kept in the denominator only); scores are replaced by exp(s-max), returns 1/denominator
static float softmax_sink(float*s,int n,float sink){ float M=sink; for(int j=0;j<n;j++) if(s[j]>M) M=s[j];
  __m512 sum=_mm512_setzero_ps(), Mv=_mm512_set1_ps(M); int j=0; for(;j+16<=n;j+=16){ __m512 e=exp512(_mm512_sub_ps(_mm512_loadu_ps(s+j),Mv)); _mm512_storeu_ps(s+j,e); sum=_mm512_add_ps(sum,e); }
  float ss=_mm512_reduce_add_ps(sum); for(;j<n;j++){ s[j]=expf(s[j]-M); ss+=s[j]; } return 1.f/(ss+expf(sink-M)); }
// out[4 heads][64] += sum_j p[head][j] * V[j]   (4 heads of one kv group; sc points at the first head's scores, stride between heads)
static void vsum4(const uint16_t*v,long vstride,const float*sc,long stride,int j0,int j1,__m512 a[4][4]){
  for(int j=j0;j<j1;j++){ const uint16_t*p=v+(long)j*vstride; __m512 v0=LDH(p),v1=LDH(p+16),v2=LDH(p+32),v3=LDH(p+48);
    for(int i=0;i<4;i++){ __m512 w=_mm512_set1_ps(sc[i*stride+j]); a[i][0]=_mm512_fmadd_ps(w,v0,a[i][0]); a[i][1]=_mm512_fmadd_ps(w,v1,a[i][1]); a[i][2]=_mm512_fmadd_ps(w,v2,a[i][2]); a[i][3]=_mm512_fmadd_ps(w,v3,a[i][3]); } } }
// Attention over a long conversation is a memory problem: 128 bytes of K and V per position, kv group and layer (at 30,000
// positions over 1 GB per token on the 120b model). The running form below keeps it to one pass: positions are taken in
// blocks, the 8 heads of a kv group carry m = largest score so far (starting at the sink), sum = sum of exp(score-m) and
// acc = sum of exp(score-m)*V, rescaled whenever m grows. Scores stay in the cache, K and V are read once and in order,
// and for a batch every token of a slice reuses a block while it is cached.
#define ABLK 1024
#define ASL 128
typedef struct { float m[8],sum[8]; float acc[8][64]; } __attribute__((aligned(64))) attst;
static attst ATD[256]; static attst *ATB[256];
static inline void att_init(attst*S,const float*sink){ for(int h=0;h<8;h++){ S->m[h]=sink[h]; S->sum[h]=0; } memset(S->acc,0,sizeof S->acc); }
// K is kept 16 positions at a time with the 64 dimensions side by side ([16 positions][dim][position]), so the scores of 16
// positions for the 8 heads are 64 x 8 multiply-adds with no horizontal sums. Kg, Vg = this kv group's K and V; a = first
// position; sc = scratch of 8 rows of ASTR floats.
#define ASTR (ABLK+32)
void att_a(void*S,const float*q,const uint16_t*Kg,const uint16_t*Vg,int a,int n,float*scr);   // kernels/gen.asm; C reference below
static void att_block(attst*S,const float*q,const uint16_t*Kg,const uint16_t*Vg,int a,int n,float*scr){
  if(USEASM){ att_a(S,q,Kg,Vg,a,n,scr); return; }
  float*sc=scr+16; const uint16_t*V=Vg+(long)a*64; const __m512 eighth=_mm512_set1_ps(0.125f);
  for(int v0=a&~15;v0<a+n;v0+=16){ const uint16_t*kb=Kg+(long)v0*64; __m512 sa[8],sb[8]; for(int h=0;h<8;h++) sa[h]=sb[h]=_mm512_setzero_ps();
    for(int d=0;d<64;d+=2){ __m512 k0=LDH(kb+d*16), k1=LDH(kb+d*16+16);   // two running sums per head (even and odd dimensions): shorter chains, less rounding
      for(int h=0;h<8;h++){ sa[h]=_mm512_fmadd_ps(k0,_mm512_set1_ps(q[h*64+d]),sa[h]); sb[h]=_mm512_fmadd_ps(k1,_mm512_set1_ps(q[h*64+d+1]),sb[h]); } }
    float*o=sc+(v0-a);   // positions before a land in the 16 floats of padding in front of each row
    for(int h=0;h<8;h++) _mm512_storeu_ps(o+h*ASTR,_mm512_mul_ps(_mm512_add_ps(sa[h],sb[h]),eighth)); }
  int nv=n&~15; __mmask16 tail=(__mmask16)((1u<<(n&15))-1);
  for(int hh=0;hh<8;hh++){ float*s=sc+hh*ASTR; __m512 mx=_mm512_set1_ps(-3e38f); int j=0;
    for(;j<nv;j+=16) mx=_mm512_max_ps(mx,_mm512_loadu_ps(s+j));
    if(tail) mx=_mm512_mask_max_ps(mx,tail,mx,_mm512_loadu_ps(s+j));
    float M=_mm512_reduce_max_ps(mx);
    if(M>S->m[hh]){ float f=expf(S->m[hh]-M); __m512 fv=_mm512_set1_ps(f); S->sum[hh]*=f; S->m[hh]=M; for(int i=0;i<64;i+=16) _mm512_storeu_ps(S->acc[hh]+i,_mm512_mul_ps(_mm512_loadu_ps(S->acc[hh]+i),fv)); }
    __m512 Mv=_mm512_set1_ps(S->m[hh]), sum=_mm512_setzero_ps();
    for(j=0;j<nv;j+=16){ __m512 e=exp512(_mm512_sub_ps(_mm512_loadu_ps(s+j),Mv)); _mm512_storeu_ps(s+j,e); sum=_mm512_add_ps(sum,e); }
    if(tail){ __m512 e=_mm512_maskz_mov_ps(tail,exp512(_mm512_sub_ps(_mm512_loadu_ps(s+j),Mv))); _mm512_storeu_ps(s+j,e); sum=_mm512_add_ps(sum,e); }
    S->sum[hh]+=_mm512_reduce_add_ps(sum); }
  for(int half=0;half<2;half++){ __m512 w[4][4]; for(int i=0;i<4;i++) for(int x=0;x<4;x++) w[i][x]=_mm512_loadu_ps(S->acc[half*4+i]+16*x);
    vsum4(V,64,sc+(long)half*4*ASTR,ASTR,0,n,w);
    for(int i=0;i<4;i++) for(int x=0;x<4;x++) _mm512_storeu_ps(S->acc[half*4+i]+16*x,w[i][x]); } }
static void route(const layer*L,const float*xn,float*lg,int e0,int e1){ for(int e=e0;e<e1;e+=4){ const float*w=L->gi_w+(long)e*D; __m512 a[8]; for(int k=0;k<8;k++) a[k]=_mm512_setzero_ps();
    for(int i=0;i<D;i+=32){ __m512 x0=_mm512_loadu_ps(xn+i),x1=_mm512_loadu_ps(xn+i+16); for(int k=0;k<4;k++){ a[k]=_mm512_fmadd_ps(_mm512_loadu_ps(w+k*D+i),x0,a[k]); a[4+k]=_mm512_fmadd_ps(_mm512_loadu_ps(w+k*D+i+16),x1,a[4+k]); } }
    for(int k=0;k<4;k++) lg[e+k]=_mm512_reduce_add_ps(_mm512_add_ps(a[k],a[4+k]))+L->gi_b[e+k]; } }
// Expert skipping (an approximation, off by default): XK = most experts used per token (4 = the model as trained),
// XW = drop an expert whose routing weight is below this. The experts kept are re-weighted to sum to 1.
// XSTAT=1 collects routing statistics while writing (printed by the S command).
static int XK=TOPK, XSTAT; static float XW=0.f;
static double RS_W[TOPK], RS_N, RS_KEEP, RS_OVL; static long RS_LOW[4], RS_USE[NL][NE]; static int RS_PREV[NL][TOPK];
static int topk(float*lg,int*sel,float*sw,int statl){ float sl[TOPK]; for(int k=0;k<TOPK;k++){ int b=0; for(int e=1;e<NE;e++) if(lg[e]>lg[b]) b=e; sel[k]=b; sl[k]=lg[b]; lg[b]=-1e30f; }
  float den=0; for(int k=0;k<TOPK;k++){ sw[k]=expf(sl[k]-sl[0]); den+=sw[k]; } for(int k=0;k<TOPK;k++) sw[k]/=den;
  if(XSTAT&&statl>=0){ RS_N++; for(int k=0;k<TOPK;k++){ RS_W[k]+=sw[k]; RS_USE[statl][sel[k]]++; for(int j=0;j<TOPK;j++) if(RS_N>NL&&RS_PREV[statl][j]==sel[k]) RS_OVL++; }
    static const float th[4]={0.02f,0.05f,0.10f,0.15f}; for(int i=0;i<4;i++) if(sw[TOPK-1]<th[i]) RS_LOW[i]++; for(int k=0;k<TOPK;k++) RS_PREV[statl][k]=sel[k]; }
  int keep=1; while(keep<XK&&keep<TOPK&&sw[keep]>=XW) keep++;
  if(keep<TOPK){ den=0; for(int k=0;k<keep;k++) den+=sw[k]; for(int k=0;k<TOPK;k++) sw[k]=k<keep?sw[k]/den:0.f; }
  if(XSTAT&&statl>=0) RS_KEEP+=keep;
  return keep; }
static int KEEP=TOPK, KEEPB[512];
static void swiglu(const float*g,const float*u,const float*gb,const float*ub,float*out){ const __m512 lim=_mm512_set1_ps(7.f),one=_mm512_set1_ps(1.f),al=_mm512_set1_ps(-1.702f);
  for(int i=0;i<D;i+=16){ __m512 x=_mm512_min_ps(_mm512_add_ps(_mm512_loadu_ps(g+i),_mm512_loadu_ps(gb+i)),lim);
    __m512 y=_mm512_max_ps(_mm512_min_ps(_mm512_add_ps(_mm512_loadu_ps(u+i),_mm512_loadu_ps(ub+i)),lim),_mm512_set1_ps(-7.f));
    _mm512_storeu_ps(out+i,_mm512_mul_ps(_mm512_div_ps(x,_mm512_add_ps(one,exp512(_mm512_mul_ps(al,x)))),_mm512_add_ps(y,one))); } }
static void combine(const layer*L,const float*fi,const float(*dn)[D],const int*sel,const float*sw,float*x){ for(int i=0;i<D;i+=16){ __m512 a=_mm512_loadu_ps(fi+i);
    for(int s=0;s<TOPK;s++) a=_mm512_fmadd_ps(_mm512_set1_ps(sw[s]),_mm512_add_ps(_mm512_loadu_ps(dn[s]+i),_mm512_loadu_ps(L->bias[2]+(long)sel[s]*D+i)),a); _mm512_storeu_ps(x+i,a); } }
#include <signal.h>
// [CANCEL-V1] SIGUSR1 ends the generation in progress after the current token (the job finishes normally with what it has).
// The server sends it when the caller has gone away, so nobody waits behind up to 16,384 tokens written for no one.
static volatile sig_atomic_t CANCEL; static void on_cancel(int sig){ (void)sig; CANCEL=1; }
static int *JTOK, JN, JKEEP, JMAX, JNPROBS, JTOPK, NEXT, DONE; static float JTEMP, JTOPP, JMINP; static uint64_t RNG; static long NPOS;
#define CMAX 4096
static int SKETCH,FULLF,NCAND=-1,CAND[CMAX],USESK=1,SKCHECK; static float SKM=2.0f,*APX,*LFULL; static double SKS[6];   // SKM: safety margin (nats) for the sketch error
static void head(const float*x,int tid){ double t0=0,t1; if(tid==0){ t0=now(); rmsnorm(x,OUTNORM,XN); quant(XN,D,&QA);
    SKETCH=USESK && JNPROBS==0 && (JTEMP<=0 || (JMINP>0 && JTOPP>=1.f)); NCAND=-1;
    if(SKETCH) for(int b=0;b<NB;b++){ int v=0; for(int k=0;k<32;k++) v+=QA.q[b*32+k]; SHI[b]=v; } } barrier();
  long n=VOCAB/16;
  if(!SKETCH){ q8_rows(HEAD,NB,&QA,LOGITS,n*tid/NT,n*(tid+1)/NT); barrier(); TICK(P_HEAD) return; }
  sk_rows(HSC,HNB,&QA,SHI,APX,n*tid/NT,n*(tid+1)/NT); barrier();
  if(tid==0){ float mx=APX[0]; for(int i=1;i<VOCAB;i++) if(APX[i]>mx) mx=APX[i];
    float thr=mx-(2*SKM+(JTEMP>0?logf(1.f/JMINP):0.f)); int nc=0; for(int i=0;i<VOCAB&&nc<=CMAX;i++) if(APX[i]>=thr){ if(nc<CMAX) CAND[nc]=i; nc++; }
    FULLF=nc>CMAX; NCAND=FULLF?-1:nc; } barrier();
  if(FULLF) q8_rows(HEAD,NB,&QA,LOGITS,n*tid/NT,n*(tid+1)/NT); else for(int i=(long)NCAND*tid/NT;i<(long)NCAND*(tid+1)/NT;i++) LOGITS[CAND[i]]=exact_row(HEADRAW,CAND[i],&QA);
  barrier(); TICK(P_HEAD)
  if(SKCHECK){ q8_rows(HEAD,NB,&QA,LFULL,n*tid/NT,n*(tid+1)/NT); barrier();   // debug: compare with the full head
    if(tid==0){ int best=0; double se=0,me=0; for(int i=0;i<VOCAB;i++){ if(LFULL[i]>LFULL[best]) best=i; double e=fabs((double)APX[i]-LFULL[i]); se+=e*e; if(e>me) me=e; }
      int miss=0,need=0; float cut=LFULL[best]-(JTEMP>0?logf(1.f/JMINP):0.f); for(int i=0;i<VOCAB;i++) if(LFULL[i]>=cut){ need++; int in=0; for(int k=0;k<NCAND;k++) if(CAND[k]==i){ in=1; if(fabsf(LOGITS[i]-LFULL[i])>1e-3f*fabsf(LFULL[i])+1e-3f) miss++; } if(!in&&!FULLF) miss++; }
      SKS[0]+=1; SKS[1]+=se/VOCAB; if(me>SKS[2]) SKS[2]=me; SKS[3]+=miss; SKS[4]+=NCAND<0?VOCAB:NCAND; SKS[5]+=need; } barrier(); } }

// ---------------- one token (decode): every phase is split across all threads, weights stream from memory once
static void forward(int tok,int pos,int tid,int want_logits){
  double t0=0,t1; static float RCOS[32],RSIN[32]; if(tid==0){ t0=now(); embed(tok,X); rope_cs(pos,RCOS,RSIN); }
  const int CH=NT/8>0?NT/8:1;
  for(int l=0;l<NL;l++){ layer*L=&LY[l];
    if(tid==0){ rmsnorm(X,L->attn_norm,XN); quant(XN,D,&QA); } TICK(P_SER) barrier();
    { long n=(QD+2*KD)/16; q8_rows(L->qkv,NB,&QA,QKV,n*tid/NT,n*(tid+1)/NT); } barrier(); TICK(P_QKV)
    int lo=(l%2==0 && pos>=SWA)?pos-SWA+1:0, n=pos-lo+1;
    if(tid==0) qkv_finish(L,l,QKV,pos,RCOS,RSIN); barrier();
    int g=tid%8, c=tid/8, j0=lo+(long)n*c/CH, j1=lo+(long)n*(c+1)/CH; if(c>=CH) j0=j1=0;
    if(c<CH){ attst*S=&ATD[tid]; float sc[8*ASTR] AL64; att_init(S,L->sinks+g*8);   // this thread: one kv group, one stretch of positions, scores never leave the cache
      for(int j=j0;j<j1;j+=ABLK) att_block(S,QKV+g*8*64,KC[l]+(long)g*MAXP*64,VC[l]+(long)g*MAXP*64,j,j1-j<ABLK?j1-j:ABLK,sc); } barrier();
    if(tid==0){ for(int h=0;h<NH;h++){ int g2=h/8, hh=h%8; float M=L->sinks[h], *o=AO+h*64; memset(o,0,256);   // join the stretches: each carries its own largest score
        for(int cc=0;cc<CH;cc++) if(ATD[cc*8+g2].m[hh]>M) M=ATD[cc*8+g2].m[hh];
        float tot=expf(L->sinks[h]-M);
        for(int cc=0;cc<CH;cc++){ const attst*S=&ATD[cc*8+g2]; float f=expf(S->m[hh]-M); tot+=f*S->sum[hh]; for(int i=0;i<64;i++) o[i]+=f*S->acc[hh][i]; }
        tot=1.f/tot; for(int i=0;i<64;i++) o[i]*=tot; }
      quant(AO,QD,&QB); } barrier(); TICK(P_ATT)
    q8_rows(L->o,QD/32,&QB,OUT,(long)RG*tid/NT,(long)RG*(tid+1)/NT); barrier(); TICK(P_O)
    if(tid==0){ for(int i=0;i<D;i++) FI[i]=X[i]+OUT[i]+L->ob[i]; rmsnorm(FI,L->post_norm,XN); quant(XN,D,&QA); } barrier();
    route(L,XN,LG,(NE/4*tid/NT)*4,(NE/4*(tid+1)/NT)*4); barrier();
    if(tid==0) KEEP=topk(LG,SEL,SW,l); TICK(P_SER) barrier();
    { long U=KEEP*2*RG, u0=U*tid/NT, u1=U*(tid+1)/NT; for(long u=u0;u<u1;){ int s=u/(2*RG), m=(u/RG)%2; long r0=u%RG, r1=RG; if(u-r0+RG>u1) r1=u1-(u-r0);
        mx_rows(L->ex[m]+SEL[s]*MXE,L->nib[m]+SEL[s]*MXN,&QA,GU[s][m],r0,r1); u+=r1-r0; } } barrier(); TICK(P_GU)
    if(tid<KEEP){ int s=tid; swiglu(GU[s][0],GU[s][1],L->bias[0]+(long)SEL[s]*D,L->bias[1]+(long)SEL[s]*D,ACT[s]); quant(ACT[s],D,&QE[s]); } barrier();
    { long U=KEEP*RG, u0=U*tid/NT, u1=U*(tid+1)/NT; for(long u=u0;u<u1;){ int s=u/RG; long r0=u%RG, r1=RG; if(u-r0+RG>u1) r1=u1-(u-r0);
        mx_rows(L->ex[2]+SEL[s]*MXE,L->nib[2]+SEL[s]*MXN,&QE[s],DN[s],r0,r1); u+=r1-r0; } } barrier(); TICK(P_DN)
    if(tid==0) combine(L,FI,DN,SEL,SW,X);
  }
  if(want_logits){ TICK(P_SER) head(X,tid); }
}

// ---------------- a batch of tokens (prompt): each chunk of 4 row groups is applied to every token while it is in cache, so
// the weights are read from memory once per batch; expert matrices are shared by the tokens routed to the same expert.
#ifndef BMAX
#define BMAX 2048   // tokens per prompt batch: every batch streams the experts once, so bigger batches read the weights less often
#endif
static int PB=BMAX;   // prompt batch size (tokens per batched forward)
static float (*XB)[D],(*QKVB)[QD+2*KD],(*AOB)[QD],(*OUTB)[D],(*FIB)[D],(*GUB)[TOPK][2][D],(*DNB)[TOPK][D],SWB[BMAX][TOPK]; static int SELB[BMAX][TOPK];
static qact *QAB,*QBB,*QEB; static atomic_long WQ[4]; static int UE[NE],NU,CNT[NE]; static uint16_t LIST[NE][BMAX]; static float *SCT[256];
// [AMX-MOE-V1] Prompt reading on AMX: each expert's tokens are gathered into one bf16 matrix and multiplied 16 tokens x 16
// rows x 32 inputs per TDPBF16PS. The bf16 weight tiles are built from the MXFP4 nibbles on the fly and are EXACT (an MXFP4
// weight is k*2^(e-127) with k in {0,+-1,2,3,4,6,8,12}); AMX=2 (default) splits each activation into bf16 hi + bf16 lo and runs two
// TDPBF16PS, fp32 sums: measured max relative error 1-4e-7 against a double reference, vs 2-5e-5 for the VNNI A16 path (AMX=1, hi only: ~1e-3);
// experts that got fewer than AMXMIN tokens of the batch stay on the VNNI path.
// AMX=2 default (bf16 hi+lo, more exact than the VNNI A16 path); AMX=1 hi only; AMX=0 VNNI. No AMX on the CPU -> VNNI
static int AMX=2, AMXMIN=4; static uint16_t *XNB,*AE,*AE2,*XNL,*AEL,*AEL2; static int OFFE[NE], SLOT[BMAX*TOPK];
static uint16_t *AOH,*AOL;
static void batch_alloc(void){ XB=big(sizeof(*XB)*BMAX); QKVB=big(sizeof(*QKVB)*BMAX); AOB=big(sizeof(*AOB)*BMAX); OUTB=big(sizeof(*OUTB)*BMAX); FIB=big(sizeof(*FIB)*BMAX);
  GUB=big(sizeof(*GUB)*BMAX); DNB=big(sizeof(*DNB)*BMAX); QAB=big(sizeof(qact)*BMAX); QBB=big(sizeof(qact)*BMAX); QEB=big(sizeof(qact)*BMAX*TOPK); XNB=big(2L*BMAX*D); AE=big(2L*(BMAX*TOPK+16)*D); AE2=big(2L*(BMAX*TOPK+16)*D); XNL=big(2L*BMAX*D); AEL=big(2L*(BMAX*TOPK+16)*D); AEL2=big(2L*(BMAX*TOPK+16)*D); AOH=big(2L*BMAX*QD); AOL=big(2L*BMAX*QD); }
// Where each token of a batch lives. A batch is either consecutive tokens of one conversation (reading a prompt) or one
// token from each of several STREAMS that share the conversation so far and are written in the same pass. For slot t:
// DP = length of the shared part (positions 0..DP-1), DB0 = first position of the token's own run, DJ = its index in that
// run. It is stored at DB0+DJ, its logical position (rotation, sliding window) is DP+DJ, and it attends to the shared
// part plus its own run up to itself. A plain prompt is the case DP=0, DB0=0, DJ=position.
static int DP[BMAX],DB0[BMAX],DJ[BMAX];
typedef struct __attribute__((packed,aligned(64))) { uint8_t palette, start; uint8_t rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } amx_cfg_t;
static __thread int AMXCFG; static __thread uint16_t *BTB;
static void amx_thread(void){ if(AMXCFG) return; amx_cfg_t c; memset(&c,0,sizeof c); c.palette=1; for(int i=0;i<8;i++){ c.rows[i]=16; c.colsb[i]=64; } _tile_loadconfig(&c); AMXCFG=1;
  BTB=aligned_alloc(64,4L*NB*1024); }
static inline void tobf(const float*x,uint16_t*y,int n){ for(int i=0;i<n;i+=16) _mm256_storeu_si256((__m256i*)(y+i),(__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(x+i))); }
// x = hi + lo, both bf16 (lo = bf16(x - hi)): two TDPBF16PS give ~16-bit activations. l==0: hi only.
static inline void tobf2(const float*x,uint16_t*h,uint16_t*l,int n){ for(int i=0;i<n;i+=16){ __m512 v=_mm512_loadu_ps(x+i); __m256i hb=(__m256i)_mm512_cvtneps_pbh(v); _mm256_storeu_si256((__m256i*)(h+i),hb);
    if(l){ __m512 hf=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hb),16)); _mm256_storeu_si256((__m256i*)(l+i),(__m256i)_mm512_cvtneps_pbh(_mm512_sub_ps(v,hf))); } } }
// one 16-row x 32-input MXFP4 block (exponents E[16], nibbles T[256], layout of repack_mx) -> the 1 KB bf16 B tile for
// TDPBF16PS: tile row kp holds inputs 2kp,2kp+1 of rows 0..15 as 32 words (row i at words 2i,2i+1).
static inline void mx_btile(const uint8_t*E,const uint8_t*T,uint16_t*B){
  static const uint16_t KB[32] AL64={0,0x3F80,0x4000,0x4040,0x4080,0x40C0,0x4100,0x4140,0x8000,0xBF80,0xC000,0xC040,0xC080,0xC0C0,0xC100,0xC140,
                                     0,0x3F80,0x4000,0x4040,0x4080,0x40C0,0x4100,0x4140,0x8000,0xBF80,0xC000,0xC040,0xC080,0xC0C0,0xC100,0xC140};
  static const uint16_t DUP[32] AL64={0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15};
  static const uint8_t PB[64] AL64={0,1,4,5,8,9,12,13,16,17,20,21,24,25,28,29,32,33,36,37,40,41,44,45,48,49,52,53,56,57,60,61,
                                    2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31,34,35,38,39,42,43,46,47,50,51,54,55,58,59,62,63};
  const __m512i kb=_mm512_load_si512(KB), pb=_mm512_load_si512(PB), m7=_mm512_set1_epi16(0x7FFF);
  __m512i ed=_mm512_permutexvar_epi16(_mm512_load_si512(DUP),_mm512_castsi256_si512(_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)E))));
  __mmask32 ez=_mm512_test_epi16_mask(ed,ed); __m512i ew=_mm512_slli_epi16(_mm512_sub_epi16(ed,_mm512_set1_epi16(127)),7);
  for(int c=0;c<4;c++){ __m512i v=_mm512_permutexvar_epi8(pb,_mm512_load_si512(T+64*c));
    __m512i w0=_mm512_cvtepu8_epi16(_mm512_castsi512_si256(v)), w1=_mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(v,1));
    __m512i r[4]={_mm512_permutexvar_epi16(w0,kb),_mm512_permutexvar_epi16(w1,kb),_mm512_permutexvar_epi16(_mm512_srli_epi16(w0,4),kb),_mm512_permutexvar_epi16(_mm512_srli_epi16(w1,4),kb)};
    const int kp[4]={2*c,2*c+1,8+2*c,9+2*c};
    for(int j=0;j<4;j++) _mm512_store_si512(B+kp[j]*32,_mm512_maskz_add_epi16(_mm512_test_epi16_mask(r[j],m7)&ez,r[j],ew)); } }
// rows 16*g0 .. 16*g0+63 of one expert matrix for cnt tokens (A: cnt bf16 rows of D, contiguous) -> dst[k][16*g0 ..]
void amx_unit_a(const uint8_t*ex,const uint8_t*nib,const uint16_t*A,const uint16_t*AL,int cnt,int g0,float*const*dst,uint16_t*btb);   // kernels/amx.asm; the C below is the reference (NOASM=1)
static void amx_unit(const uint8_t*ex,const uint8_t*nib,const uint16_t*A,const uint16_t*AL,int cnt,int g0,float*const*dst){
  amx_thread(); if(USEASM){ amx_unit_a(ex,nib,A,AL,cnt,g0,dst,BTB); return; }
  float tmp[4][256] AL64;
  for(int r=0;r<4;r++) for(int b=0;b<NB;b++){ long g=g0+r; mx_btile(ex+(g*NB+b)*16,nib+(g*NB+b)*256,BTB+((long)r*NB+b)*512); }
  for(int t0=0;t0<cnt;t0+=16){ const uint16_t*a=A+(long)t0*D,*al=AL?AL+(long)t0*D:0;
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    if(al) for(int b=0;b<NB;b++){ _tile_loadd(4,a+b*32,2*D); _tile_loadd(7,al+b*32,2*D);
      _tile_loadd(5,BTB+(0L*NB+b)*512,64); _tile_dpbf16ps(0,4,5); _tile_dpbf16ps(0,7,5); _tile_loadd(6,BTB+(1L*NB+b)*512,64); _tile_dpbf16ps(1,4,6); _tile_dpbf16ps(1,7,6);
      _tile_loadd(5,BTB+(2L*NB+b)*512,64); _tile_dpbf16ps(2,4,5); _tile_dpbf16ps(2,7,5); _tile_loadd(6,BTB+(3L*NB+b)*512,64); _tile_dpbf16ps(3,4,6); _tile_dpbf16ps(3,7,6); }
    else for(int b=0;b<NB;b++){ _tile_loadd(4,a+b*32,2*D);
      _tile_loadd(5,BTB+(0L*NB+b)*512,64); _tile_dpbf16ps(0,4,5); _tile_loadd(6,BTB+(1L*NB+b)*512,64); _tile_dpbf16ps(1,4,6);
      _tile_loadd(5,BTB+(2L*NB+b)*512,64); _tile_dpbf16ps(2,4,5); _tile_loadd(6,BTB+(3L*NB+b)*512,64); _tile_dpbf16ps(3,4,6); }
    _tile_stored(0,tmp[0],64); _tile_stored(1,tmp[1],64); _tile_stored(2,tmp[2],64); _tile_stored(3,tmp[3],64);
    int nr=cnt-t0<16?cnt-t0:16; for(int m=0;m<nr;m++) for(int r=0;r<4;r++) memcpy(dst[t0+m]+(g0+r)*16,tmp[r]+m*16,64); } }
static void amx_offsets(void){ int o=0; for(int i=0;i<NU;i++){ int e=UE[i]; OFFE[e]=o; for(int k=0;k<CNT[e];k++) SLOT[LIST[e][k]]=o+k; o+=CNT[e]; } }
static void amx_gather(int n,int tid){ for(long u=(long)n*TOPK*tid/NT;u<(long)n*TOPK*(tid+1)/NT;u++){ int t=u/TOPK, s=u%TOPK; if(s>=KEEPB[t]) continue; memcpy(AE+(long)SLOT[t*4+s]*D,XNB+(long)t*D,2L*D); if(AMX>1) memcpy(AEL+(long)SLOT[t*4+s]*D,XNL+(long)t*D,2L*D); } }
// [AMX-ATT-V1] Prompt attention on AMX. A thread's slice of tokens (one kv group) is taken 16 tokens x 1 head per row tile.
// For each block of ABLK positions, K and V are turned once into bf16 B tiles, hi + lo (EXACT: an f16 value has 11
// significant bits, hi keeps 8 and lo the rest); queries and probabilities are split into bf16 hi + lo as well. Scores =
// Qh.Kh + Qh.Kl + Ql.Kh, values = Ph.Vh + Ph.Vl + Pl.Vh, all in fp32 tiles; the running softmax (max, sum, rescale) is the
// one of att_block. Used for plain prompt slices (no shared part); AATT=0 turns it off, ATTCHK=1 runs both and compares.
static int AATT=1, ATTCHK=0, ATTPL=1; static float *ACHK[256]; static atomic_int ACHKN;
typedef struct { float m[16], s[16]; float o[16][64]; } __attribute__((aligned(64))) arow_t;
static __thread uint16_t *KTB,*VTB; static __thread arow_t *ART;
static const uint16_t ILI[32] AL64={0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23,8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31};
static inline void f16x32_hilo(__m512i w,uint16_t*hi,uint16_t*lo){
  __m512 a=_mm512_cvtph_ps(_mm512_castsi512_si256(w)), b=_mm512_cvtph_ps(_mm512_extracti64x4_epi64(w,1));
  __m512i h=(__m512i)_mm512_cvtne2ps_pbh(b,a);
  __m512 ah=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(h)),16)), bh=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(h,1)),16));
  _mm512_store_si512(hi,h); _mm512_store_si512(lo,(__m512i)_mm512_cvtne2ps_pbh(_mm512_sub_ps(b,bh),_mm512_sub_ps(a,ah))); }
void att_amx_a(const void*P);
static void att_amx(int l,int g,int u0,int u1,const int*BS,const int*MB,int lo,int hi,const float*sink,float*ob){
  amx_thread(); if(!KTB){ KTB=aligned_alloc(64,(ABLK/16)*4*1024L); VTB=aligned_alloc(64,(ABLK/32)*8*1024L); ART=aligned_alloc(64,sizeof(arow_t)*(ASL/16)*8); }
  const uint16_t*Kg=KC[l]+(long)g*MAXP*64,*Vg=VC[l]+(long)g*MAXP*64; const __m512i il=_mm512_load_si512(ILI); int nt=u1-u0, ntt=(nt+15)/16;
  if(USEASM){ struct { const uint16_t*Kg,*Vg; const int*BS,*MB; const float*sink; float*ob; const float*qkv; float*aob; uint16_t*ktb,*vtb; void*art; int u0,u1,lo,hi,g,attpl; } P={Kg,Vg,BS,MB,sink,ob,(const float*)QKVB,(float*)AOB,KTB,VTB,ART,u0,u1,lo,hi,g,ATTPL};
    att_amx_a(&P); return; }   // kernels/amx.asm; the C below is the reference (NOASM=1)
  for(int x=0;x<ntt*8;x++){ arow_t*R=&ART[x]; for(int r=0;r<16;r++){ R->m[r]=sink[x%8]; R->s[r]=0; } memset(R->o,0,sizeof R->o); }
  uint16_t QH[16*64] AL64,QL[16*64] AL64,PH[16*64] AL64,PL[16*64] AL64; float SC[16*64] AL64,T[256] AL64;
  for(int b0=lo&~31;b0<hi;b0+=ABLK){ int b1=b0+ABLK<hi?b0+ABLK:hi, nc=(b1-b0+15)/16, ng=(b1-b0+31)/32;
    for(int ci=0;ci<nc;ci++){ const uint16_t*kb=Kg+(long)(b0+ci*16)*64;
      for(int hf=0;hf<2;hf++){ uint16_t*th=KTB+(ci*2+hf)*1024L,*tl=th+512;
        for(int kp=0;kp<16;kp++) f16x32_hilo(_mm512_permutexvar_epi16(il,_mm512_loadu_si512(kb+(32*hf+2*kp)*16)),th+kp*32,tl+kp*32); } }
    for(int pg=0;pg<ng;pg++) for(int dc=0;dc<4;dc++){ uint16_t*th=VTB+(pg*4+dc)*1024L,*tl=th+512;
      for(int kp=0;kp<16;kp++){ int p=b0+pg*32+2*kp; __m256i a=p<b1?_mm256_loadu_si256((const __m256i*)(Vg+(long)p*64+dc*16)):_mm256_setzero_si256(), c=p+1<b1?_mm256_loadu_si256((const __m256i*)(Vg+(long)(p+1)*64+dc*16)):_mm256_setzero_si256();
        f16x32_hilo(_mm512_permutexvar_epi16(il,_mm512_inserti64x4(_mm512_castsi256_si512(a),c,1)),th+kp*32,tl+kp*32); } }
    for(int tt=0;tt<ntt;tt++){ int r0=u0+tt*16, nr=u1-r0<16?u1-r0:16, LO[16],HI[16], rl=0x7fffffff, rh=0;
      for(int r=0;r<16;r++){ if(r<nr){ int i=r0+r-u0; LO[r]=BS[i]; HI[r]=BS[i]+MB[i]; if(LO[r]<rl) rl=LO[r]; if(HI[r]>rh) rh=HI[r]; } else { LO[r]=HI[r]=0; } }
      int a=rl>b0?rl:b0, e=rh<b1?rh:b1; if(a>=e) continue;
      for(int h=0;h<8;h++){ arow_t*R=&ART[tt*8+h];
        for(int r=0;r<16;r++) tobf2(QKVB[r0+(r<nr?r:0)]+(g*8+h)*64,QH+r*64,QL+r*64,64);
        for(int c0=(a-b0)&~63;b0+c0<e;c0+=64){ int cn=(e-(b0+c0)+15)/16; if(cn>4) cn=4; int pbase=b0+c0;
          for(int cc=0;cc<cn;cc++){ int ci=c0/16+cc; const uint16_t*kh=KTB+(ci*2)*1024L; _tile_zero(0);
            _tile_loadd(1,QH,128); _tile_loadd(2,QL,128); _tile_loadd(3,kh,64); _tile_loadd(4,kh+512,64); _tile_dpbf16ps(0,1,3); _tile_dpbf16ps(0,1,4); _tile_dpbf16ps(0,2,3);
            _tile_loadd(1,QH+32,128); _tile_loadd(2,QL+32,128); _tile_loadd(3,kh+1024,64); _tile_loadd(4,kh+1536,64); _tile_dpbf16ps(0,1,3); _tile_dpbf16ps(0,1,4); _tile_dpbf16ps(0,2,3);
            _tile_stored(0,T,64); for(int r=0;r<16;r++) _mm512_store_ps(SC+r*64+cc*16,_mm512_load_ps(T+r*16)); }
          for(int r=0;r<16;r++){ float*sr=SC+r*64; if(r>=nr){ memset(sr,0,256); continue; } __m512 mx=_mm512_set1_ps(-3e38f); __mmask16 mk[4];
            for(int cc=0;cc<4;cc++){ int p0=pbase+cc*16, l0=LO[r]-p0, h0=HI[r]-p0; unsigned m=0; if(cc<cn){ if(l0<0) l0=0; if(h0>16) h0=16; if(l0<h0) m=(h0>=16?0xFFFFu:((1u<<h0)-1))&~((1u<<l0)-1); }
              mk[cc]=(__mmask16)m; __m512 v=_mm512_maskz_mul_ps(mk[cc],_mm512_load_ps(sr+cc*16),_mm512_set1_ps(0.125f)); _mm512_store_ps(sr+cc*16,v); mx=_mm512_mask_max_ps(mx,mk[cc],mx,v); }
            float M=_mm512_reduce_max_ps(mx);
            if(M>R->m[r]){ __m512 f=_mm512_set1_ps(expf(R->m[r]-M)); R->s[r]*=expf(R->m[r]-M); R->m[r]=M; for(int x=0;x<64;x+=16) _mm512_store_ps(R->o[r]+x,_mm512_mul_ps(_mm512_load_ps(R->o[r]+x),f)); }
            __m512 Mv=_mm512_set1_ps(R->m[r]), sum=_mm512_setzero_ps();
            for(int cc=0;cc<4;cc++){ __m512 ex=_mm512_maskz_mov_ps(mk[cc],exp512(_mm512_sub_ps(_mm512_load_ps(sr+cc*16),Mv))); _mm512_store_ps(sr+cc*16,ex); sum=_mm512_add_ps(sum,ex); }
            R->s[r]+=_mm512_reduce_add_ps(sum); }
          tobf2(SC,PH,ATTPL?PL:0,16*64);
          int pg0=c0/32, npg=(cn*16+31)/32;
          for(int dc=0;dc<4;dc++){ _tile_zero(0);
            for(int pp=0;pp<npg;pp++){ const uint16_t*vh=VTB+((pg0+pp)*4+dc)*1024L; _tile_loadd(1,PH+pp*32,128); _tile_loadd(3,vh,64); _tile_loadd(4,vh+512,64); _tile_dpbf16ps(0,1,3); _tile_dpbf16ps(0,1,4);
              if(ATTPL){ _tile_loadd(2,PL+pp*32,128); _tile_dpbf16ps(0,2,3); } }
            _tile_stored(0,T,64); for(int r=0;r<nr;r++) _mm512_store_ps(R->o[r]+dc*16,_mm512_add_ps(_mm512_load_ps(R->o[r]+dc*16),_mm512_load_ps(T+r*16))); } } } } }
  for(int x=0;x<ntt*8;x++){ arow_t*R=&ART[x]; int tt=x/8,h=x%8,r0=u0+tt*16,nr=u1-r0<16?u1-r0:16;
    for(int r=0;r<nr;r++){ __m512 inv=_mm512_set1_ps(1.f/(R->s[r]+expf(sink[h]-R->m[r]))); float*d=(ob?ob+(long)(r0+r-u0)*QD:AOB[r0+r])+(g*8+h)*64;
      for(int y=0;y<64;y+=16) _mm512_storeu_ps(d+y,_mm512_mul_ps(_mm512_load_ps(R->o[r]+y),inv)); } } }
static void att_cmp(int l,int g,int u0,int u1,int tid){ double mx=0,er=0; const float*ob=ACHK[tid];
  for(int t=u0;t<u1;t++) for(int k=0;k<8*64;k++){ double v=AOB[t][g*512+k], w=ob[(long)(t-u0)*QD+g*512+k]; if(fabs(v)>mx) mx=fabs(v); if(fabs(v-w)>er) er=fabs(v-w); }
  if(atomic_fetch_add(&ACHKN,1)%(ATTCHK>0?ATTCHK:1)==0) fprintf(stderr,"ATTCHK layer %d group %d tokens %d-%d: max|out| %.4g max err %.3g (%.2e rel)\n",l,g,u0,u1,mx,er,er/(mx>0?mx:1)); }
// [AMX-DENSE-V1] The attention projections (qkv in, o out; Q8 weights) of a prompt batch on AMX. A Q8 weight q*d (int8 x f16)
// is exact in fp32; its bf16 hi + lo split keeps 16 of its at most 18 significant bits. B tiles for 64 rows are built once per
// batch and used by every 16-token tile; sums = Ah.Wh + Ah.Wl + Al.Wh in fp32. ADENSE=0 turns it off, ADCHK=N checks layers < N.
static int ADENSE=1, ADCHK=0; static __thread uint16_t *QTB;
static inline void q8_btile(const uint8_t*t,uint16_t*B){
  static const uint8_t PB[64] AL64={0,1,4,5,8,9,12,13,16,17,20,21,24,25,28,29,32,33,36,37,40,41,44,45,48,49,52,53,56,57,60,61,
                                    2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31,34,35,38,39,42,43,46,47,50,51,54,55,58,59,62,63};
  static const int32_t DA[16] AL64={0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7}, DB[16] AL64={8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15};
  const __m512 sv=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)t)); const __m512 da=_mm512_permutexvar_ps(_mm512_load_si512(DA),sv), db=_mm512_permutexvar_ps(_mm512_load_si512(DB),sv);
  const __m512i pb=_mm512_load_si512(PB);
  for(int c=0;c<8;c++){ __m512i v=_mm512_permutexvar_epi8(pb,_mm512_load_si512(t+64+64*c));
    for(int hh=0;hh<2;hh++){ __m512i w=_mm512_cvtepi8_epi16(hh?_mm512_extracti64x4_epi64(v,1):_mm512_castsi512_si256(v));
      __m512 fa=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(w))),da), fb=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(w,1))),db);
      __m512i h=(__m512i)_mm512_cvtne2ps_pbh(fb,fa); int kp=2*c+hh;
      __m512 ah=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_castsi512_si256(h)),16)), bh=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64(h,1)),16));
      _mm512_store_si512(B+kp*32,h); _mm512_store_si512(B+512+kp*32,(__m512i)_mm512_cvtne2ps_pbh(_mm512_sub_ps(fb,bh),_mm512_sub_ps(fa,ah))); } } }
// rows 16*g0 .. 16*g0+63 of a Q8 matrix (nb blocks of 32 inputs) for n tokens: Y[t*ys + row] = sum_k W[row][k] * (AH+AL)[t][k]
void q8_amx_a(const uint8_t*m,long nb,const uint16_t*AH,const uint16_t*AL,int K,int n,int g0,float*Y,long ys,uint16_t*qtb);   // kernels/amx.asm; C reference below
static void q8_amx(const uint8_t*m,long nb,const uint16_t*AH,const uint16_t*AL,int K,int n,int g0,float*Y,long ys){
  amx_thread(); if(!QTB) QTB=aligned_alloc(64,4L*128*2048); if(USEASM){ q8_amx_a(m,nb,AH,AL,K,n,g0,Y,ys,QTB); return; }
  float tmp[4][256] AL64;
  for(int r=0;r<4;r++) for(long b=0;b<nb;b++) q8_btile(m+((long)(g0+r)*nb+b)*576,QTB+((long)r*nb+b)*1024);
  const long R1=nb*1024;
  for(int t0=0;t0<n;t0+=16){ const uint16_t*ah=AH+(long)t0*K,*al=AL+(long)t0*K;
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
    for(long b=0;b<nb;b++){ const uint16_t*bt=QTB+b*1024; _tile_loadd(4,ah+b*32,2*K); _tile_loadd(5,al+b*32,2*K);
      _tile_loadd(6,bt,64); _tile_loadd(7,bt+512,64); _tile_dpbf16ps(0,4,6); _tile_dpbf16ps(0,4,7); _tile_dpbf16ps(0,5,6); bt+=R1;
      _tile_loadd(6,bt,64); _tile_loadd(7,bt+512,64); _tile_dpbf16ps(1,4,6); _tile_dpbf16ps(1,4,7); _tile_dpbf16ps(1,5,6); bt+=R1;
      _tile_loadd(6,bt,64); _tile_loadd(7,bt+512,64); _tile_dpbf16ps(2,4,6); _tile_dpbf16ps(2,4,7); _tile_dpbf16ps(2,5,6); bt+=R1;
      _tile_loadd(6,bt,64); _tile_loadd(7,bt+512,64); _tile_dpbf16ps(3,4,6); _tile_dpbf16ps(3,4,7); _tile_dpbf16ps(3,5,6); }
    _tile_stored(0,tmp[0],64); _tile_stored(1,tmp[1],64); _tile_stored(2,tmp[2],64); _tile_stored(3,tmp[3],64);
    int nr=n-t0<16?n-t0:16; for(int mm=0;mm<nr;mm++) for(int r=0;r<4;r++) memcpy(Y+(long)(t0+mm)*ys+(g0+r)*16,tmp[r]+mm*16,64); } }
static void q8_chk(const char*what,int l,const uint8_t*m,long nb,const qact*a,const uint16_t*AH,const uint16_t*AL,const float*yamx){
  float yy[64*4] AL64; q8_rows(m,nb,a,yy,0,4); double ev=0,ea=0,mx=0;
  for(int r=0;r<64;r++){ int g=r/16,i=r%16; double ref=0;
    for(long b=0;b<nb;b++){ const uint8_t*t=m+((long)g*nb+b)*576; double d=_cvtsh_ss(((const uint16_t*)t)[i]);
      for(int k=0;k<32;k++){ int8_t q=(int8_t)t[64+64*(k/4)+4*i+k%4]; union{uint32_t u; float f;} x,z; x.u=(uint32_t)AH[b*32+k]<<16; z.u=(uint32_t)AL[b*32+k]<<16; ref+=q*d*((double)x.f+z.f); } }
    if(fabs(ref)>mx) mx=fabs(ref); if(fabs(yy[r]-ref)>ev) ev=fabs(yy[r]-ref); if(fabs(yamx[r]-ref)>ea) ea=fabs(yamx[r]-ref); }
  fprintf(stderr,"ADCHK %s layer %d: max|y| %.4g  VNNI max err %.3g (%.2e rel)  AMX max err %.3g (%.2e rel)\n",what,l,mx,ev,ev/mx,ea,ea/mx); }
static void forward_desc(const int*tok,int n,int tid){
  double t0=0,t1; if(tid==0) t0=now(); int ta=(long)n*tid/NT, tb=(long)n*(tid+1)/NT; float xn[D] AL64; const int CH=NT/8;
  if(!SCT[tid]) SCT[tid]=big(4L*8*MAXP);
  for(int t=ta;t<tb;t++) embed(tok[t],XB[t]);
  for(int l=0;l<NL;l++){ layer*L=&LY[l];
    for(int t=ta;t<tb;t++){ rmsnorm(XB[t],L->attn_norm,xn); quant(xn,D,&QAB[t]); if(ADENSE) tobf2(xn,XNB+(long)t*D,XNL+(long)t*D,D); }
    if(tid==0) for(int k=0;k<4;k++) atomic_store(&WQ[k],0);
    TICK(P_SER) barrier();
    for(;;){ long u=atomic_fetch_add(&WQ[0],1); if(u>=(QD+2*KD)/64) break;
      if(ADENSE&&n>=16){ q8_amx(L->qkv,NB,XNB,XNL,D,n,4*u,QKVB[0],QD+2*KD); if(ADCHK&&l<ADCHK&&u==0) q8_chk("qkv",l,L->qkv,NB,&QAB[0],XNB,XNL,QKVB[0]); }
      else for(int t=0;t<n;t++) q8_rows(L->qkv,NB,&QAB[t],QKVB[t],4*u,4*u+4); } barrier(); TICK(P_QKV)
    for(int t=ta;t<tb;t++){ float cs[32],sn[32]; rope_cs(DP[t]+DJ[t],cs,sn); qkv_finish(L,l,QKVB[t],DB0[t]+DJ[t],cs,sn); } barrier();
    { // attention. A thread takes one kv group and a slice of the batch's tokens; positions are walked in blocks, and every
      // token of the slice uses a block while it is in cache - K and V come from memory once per slice, not once per token.
      int g=tid%8, c=tid/8, ts=(long)n*c/CH, te=(long)n*(c+1)/CH; float sc[8*ASTR] AL64; int AS[ASL],MA[ASL],BS[ASL],MB[ASL];
      if(!ATB[tid]) ATB[tid]=big(sizeof(attst)*ASL);
      attst*S=ATB[tid];
      for(int u0=ts;u0<te;u0+=ASL){ int u1=u0+ASL<te?u0+ASL:te, lo=0x7fffffff, hi=0, lo2=0x7fffffff, hi2=0;
        for(int t=u0;t<u1;t++){ int i=t-u0, mB=DJ[t]+1, bs=DB0[t], mA=DP[t], as=0;
          if(l%2==0){ if(mB>=SWA){ bs=DB0[t]+DJ[t]-SWA+1; mB=SWA; mA=0; } else { if(mA>SWA-mB) mA=SWA-mB; as=DP[t]-mA; } }   // sliding window: the last SWA logical positions
          AS[i]=as; MA[i]=mA; BS[i]=bs; MB[i]=mB; att_init(&S[i],L->sinks+g*8);
          if(mA){ if(as<lo) lo=as; if(as+mA>hi) hi=as+mA; } if(bs<lo2) lo2=bs; if(bs+mB>hi2) hi2=bs+mB; }
        if(AATT&&hi==0){ if(ATTCHK&&!ACHK[tid]) ACHK[tid]=big(4L*ASL*QD); att_amx(l,g,u0,u1,BS,MB,lo2,hi2,L->sinks+g*8,ATTCHK?ACHK[tid]:0); if(!ATTCHK) continue; }
        for(int seg=0;seg<2;seg++){ int a0=seg?lo2:lo, a1=seg?hi2:hi;   // the shared part, then the tokens' own runs
          for(int p=a0;p<a1;p+=ABLK) for(int t=u0;t<u1;t++){ int i=t-u0, s0=seg?BS[i]:AS[i], s1=s0+(seg?MB[i]:MA[i]), a=p>s0?p:s0, b=p+ABLK<s1?p+ABLK:s1;
            if(a<b) att_block(&S[i],QKVB[t]+g*8*64,KC[l]+(long)g*MAXP*64,VC[l]+(long)g*MAXP*64,a,b-a,sc); } }
        for(int t=u0;t<u1;t++){ const attst*q=&S[t-u0]; for(int hh=0;hh<8;hh++){ __m512 inv=_mm512_set1_ps(1.f/(q->sum[hh]+expf(L->sinks[g*8+hh]-q->m[hh])));
            for(int x=0;x<64;x+=16) _mm512_storeu_ps(AOB[t]+(g*8+hh)*64+x,_mm512_mul_ps(_mm512_loadu_ps(q->acc[hh]+x),inv)); } }
        if(ATTCHK&&AATT&&hi==0) att_cmp(l,g,u0,u1,tid); } }
    barrier();
    for(int t=ta;t<tb;t++){ quant(AOB[t],QD,&QBB[t]); if(ADENSE) tobf2(AOB[t],AOH+(long)t*QD,AOL+(long)t*QD,QD); } barrier(); TICK(P_ATT)
    for(;;){ long u=atomic_fetch_add(&WQ[1],1); if(u>=RG/4) break;
      if(ADENSE&&n>=16){ q8_amx(L->o,QD/32,AOH,AOL,QD,n,4*u,OUTB[0],D); if(ADCHK&&l<ADCHK&&u==0) q8_chk("o",l,L->o,QD/32,&QBB[0],AOH,AOL,OUTB[0]); }
      else for(int t=0;t<n;t++) q8_rows(L->o,QD/32,&QBB[t],OUTB[t],4*u,4*u+4); } barrier(); TICK(P_O)
    for(int t=ta;t<tb;t++){ float lg[NE] AL64; for(int i=0;i<D;i++) FIB[t][i]=XB[t][i]+OUTB[t][i]+L->ob[i]; rmsnorm(FIB[t],L->post_norm,xn); quant(xn,D,&QAB[t]); if(AMX) tobf2(xn,XNB+(long)t*D,AMX>1?XNL+(long)t*D:0,D); route(L,xn,lg,0,NE); KEEPB[t]=topk(lg,SELB[t],SWB[t],-1); }
    barrier();
    if(tid==0){ memset(CNT,0,sizeof CNT); NU=0; for(int t=0;t<n;t++) for(int s=0;s<KEEPB[t];s++){ int e=SELB[t][s]; if(!CNT[e]) UE[NU++]=e; LIST[e][CNT[e]++]=(uint16_t)(t*4+s); } if(AMX) amx_offsets(); } TICK(P_SER) barrier(); if(AMX){ amx_gather(n,tid); barrier(); }
    for(;;){ long u=atomic_fetch_add(&WQ[2],1); if(u>=(long)NU*2*(RG/4)) break; int e=UE[u/(2*(RG/4))], m=(u/(RG/4))%2, c=u%(RG/4);
      if(AMX&&CNT[e]>=AMXMIN){ float*dst[BMAX]; for(int k=0;k<CNT[e];k++) dst[k]=GUB[LIST[e][k]>>2][LIST[e][k]&3][m]; amx_unit(L->ex[m]+e*MXE,L->nib[m]+e*MXN,AE+(long)OFFE[e]*D,AMX>1?AEL+(long)OFFE[e]*D:0,CNT[e],4*c,dst); continue; }
      for(int k=0;k<CNT[e];k++){ int t=LIST[e][k]>>2, s=LIST[e][k]&3; mx_rows(L->ex[m]+e*MXE,L->nib[m]+e*MXN,&QAB[t],GUB[t][s][m],4*c,4*c+4); } } barrier(); TICK(P_GU)
    for(long u=(long)n*TOPK*tid/NT;u<(long)n*TOPK*(tid+1)/NT;u++){ int t=u/TOPK, s=u%TOPK, e=SELB[t][s]; if(s>=KEEPB[t]) continue; swiglu(GUB[t][s][0],GUB[t][s][1],L->bias[0]+(long)e*D,L->bias[1]+(long)e*D,GUB[t][s][0]); quant(GUB[t][s][0],D,&QEB[t*TOPK+s]); if(AMX) tobf2(GUB[t][s][0],AE2+(long)SLOT[t*4+s]*D,AMX>1?AEL2+(long)SLOT[t*4+s]*D:0,D); } barrier();
    for(;;){ long u=atomic_fetch_add(&WQ[3],1); if(u>=(long)NU*(RG/4)) break; int e=UE[u/(RG/4)], c=u%(RG/4);
      if(AMX&&CNT[e]>=AMXMIN){ float*dst[BMAX]; for(int k=0;k<CNT[e];k++) dst[k]=DNB[LIST[e][k]>>2][LIST[e][k]&3]; amx_unit(L->ex[2]+e*MXE,L->nib[2]+e*MXN,AE2+(long)OFFE[e]*D,AMX>1?AEL2+(long)OFFE[e]*D:0,CNT[e],4*c,dst); continue; }
      for(int k=0;k<CNT[e];k++){ int t=LIST[e][k]>>2, s=LIST[e][k]&3; mx_rows(L->ex[2]+e*MXE,L->nib[2]+e*MXN,&QEB[t*TOPK+s],DNB[t][s],4*c,4*c+4); } } barrier(); TICK(P_DN)
    for(int t=ta;t<tb;t++) combine(L,FIB[t],DNB[t],SELB[t],SWB[t],XB[t]);
  }
  TICK(P_SER) barrier();
}

// consecutive tokens of one run: n tokens starting at index j0 of a run that begins at b0, after a shared part of length sp
static void forward_run(const int*tok,int n,int sp,int b0,int j0,int tid){ for(int t=(long)n*tid/NT;t<(long)n*(tid+1)/NT;t++){ DP[t]=sp; DB0[t]=b0; DJ[t]=j0+t; } forward_desc(tok,n,tid); }
static void forward_batch(const int*tok,int n,int pos0,int tid){ forward_run(tok,n,0,0,pos0,tid); }

// ---------------- jobs
static pthread_mutex_t JM=PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t JC=PTHREAD_COND_INITIALIZER; static long JGEN;
static int is_stop(int t){ return t==200002||t==200012||t==199999; }
static double rnd(void){ RNG^=RNG<<13; RNG^=RNG>>7; RNG^=RNG<<17; return (RNG>>11)*(1.0/9007199254740992.0); }
typedef struct { float p; int id; } cand; static int cmpc(const void*a,const void*b){ float x=((const cand*)a)->p,y=((const cand*)b)->p; return x<y?1:x>y?-1:0; }
static int pick(void){ const int nn=NCAND<0?VOCAB:NCAND;
#define ID(i) (NCAND<0?(i):CAND[i])
  int best=ID(0); for(int i=1;i<nn;i++) if(LOGITS[ID(i)]>LOGITS[best]) best=ID(i);
  if(JNPROBS>0){ double se=0; for(int i=0;i<VOCAB;i++) se+=exp((double)LOGITS[i]-LOGITS[best]); double lse=log(se)+LOGITS[best]; int used[8]; printf("L");
    for(int k=0;k<JNPROBS&&k<8;k++){ int b=-1; for(int i=0;i<VOCAB;i++){ int skip=0; for(int q=0;q<k;q++) if(used[q]==i) skip=1; if(!skip&&(b<0||LOGITS[i]>LOGITS[b])) b=i; } used[k]=b; printf(" %d %.4f",b,LOGITS[b]-lse); } printf("\n"); }
  if(JTEMP<=0) return best;
  static cand C[256]; int K=JTOPK>0&&JTOPK<256?JTOPK:255, nc=0; float mx=LOGITS[best];
  for(int ii=0;ii<nn;ii++){ int i=ID(ii); float v=LOGITS[i]; if(nc<K||v>C[nc-1].p){ int j=nc<K?nc++:K-1; while(j>0&&C[j-1].p<v){ C[j]=C[j-1]; j--; } C[j].p=v; C[j].id=i; } }   // top-k by logit, sorted
  double sum=0; for(int i=0;i<nc;i++){ C[i].p=expf(C[i].p-mx); sum+=C[i].p; }
  if(JTOPP<1.f){ double acc=0; int k=0; while(k<nc){ acc+=C[k].p; k++; if(acc>=JTOPP*sum) break; } nc=k; }
  if(JMINP>0){ int k=1; while(k<nc&&C[k].p>=JMINP*C[0].p) k++; nc=k; }
  sum=0; for(int i=0;i<nc;i++){ C[i].p=powf(C[i].p,1.f/JTEMP); sum+=C[i].p; }
  double r=rnd()*sum, acc=0; for(int i=0;i<nc;i++){ acc+=C[i].p; if(acc>=r) return C[i].id; } return C[nc-1].id; }
static void run_job(int tid){ static double t0,t1; static int ngen; barrier();
  if(tid==0){ t0=now(); ngen=0; }
  for(int i=0;i<JN;){ int nb=JN-i<PB?JN-i:PB; if(nb<PBMIN){ forward(JTOK[i],JKEEP+i,tid,i==JN-1); i++; } else { forward_batch(JTOK+i,nb,JKEEP+i,tid); i+=nb; if(i==JN) head(XB[nb-1],tid); } }
  if(tid==0) t1=now();
  for(int g=0;;g++){ if(tid==0){ DONE=0; if(g>=JMAX||CANCEL) DONE=1; else { NEXT=pick(); printf("T %d\n",NEXT); fflush(stdout); ngen++; if(is_stop(NEXT)||g+1>=JMAX||CANCEL||JKEEP+JN+g>=MAXP-1) DONE=1; } }
    barrier(); if(DONE) break; forward(NEXT,JKEEP+JN+g,tid,1); }
  if(tid==0){ NPOS=JKEEP+JN+(ngen>0?ngen-1:0); double t2=now(); printf("D %ld %d %d %.3f %.3f\n",NPOS,JN,ngen,t1-t0,t2-t1); fflush(stdout); } }
// ---------------- several streams of one conversation, written in the same pass (job M)
// The shared conversation is positions [0,MSP). Stream s owns [MSP+s*MR, MSP+(s+1)*MR): first its opening tokens, then
// what it writes. Each step feeds one token per live stream through the model together, so every expert's weights are
// read once per step and used by all the streams that chose it.
#define MSMAX 64
static int JMULTI,MS,MSP,MR,MMAX,MCNT; static int *MTOKS[MSMAX],MLEN[MSMAX],MGEN[MSMAX],MACT[MSMAX],MLAST[MSMAX],MIDX[MSMAX],MBTOK[MSMAX];
// Next-token step for all live streams at once: the 4-bit sketch of the output matrix is read ONCE, in chunks that stay in
// cache while every stream's vector is multiplied against them; then each stream's few candidates are re-scored exactly.
static float *APXM[MSMAX]; static qact *QHM; static int32_t SHIM[MSMAX][NB]; static int MSK;
static void head_multi(int n,int tid){ float xn[D] AL64;
  for(int i=(long)n*tid/NT;i<(long)n*(tid+1)/NT;i++){ rmsnorm(XB[i],OUTNORM,xn); quant(xn,D,&QHM[i]); for(int b=0;b<NB;b++){ int v=0; for(int k=0;k<32;k++) v+=QHM[i].q[b*32+k]; SHIM[i][b]=v; } }
  if(tid==0) atomic_store(&WQ[0],0);
  barrier();
  const long G=VOCAB/16, CH=8; for(;;){ long u=atomic_fetch_add(&WQ[0],1); if(u*CH>=G) break; long g1=(u+1)*CH<G?(u+1)*CH:G; for(int i=0;i<n;i++) sk_rows(HSC,HNB,&QHM[i],SHIM[i],APXM[i],u*CH,g1); }
  barrier(); }
static void head_finish(int i,int tid){ long n=VOCAB/16;   // leaves LOGITS / CAND / NCAND as head() does, for pick()
  if(tid==0){ const float*apx=APXM[i]; float mx=apx[0]; for(int k=1;k<VOCAB;k++) if(apx[k]>mx) mx=apx[k];
    float thr=mx-(2*SKM+(JTEMP>0?logf(1.f/JMINP):0.f)); int nc=0; for(int k=0;k<VOCAB&&nc<=CMAX;k++) if(apx[k]>=thr){ if(nc<CMAX) CAND[nc]=k; nc++; }
    FULLF=nc>CMAX; NCAND=FULLF?-1:nc; } barrier();
  if(FULLF) q8_rows(HEAD,NB,&QHM[i],LOGITS,n*tid/NT,n*(tid+1)/NT); else for(int k=(long)NCAND*tid/NT;k<(long)NCAND*(tid+1)/NT;k++) LOGITS[CAND[k]]=exact_row(HEADRAW,CAND[k],&QHM[i]);
  barrier(); }
static void run_multi(int tid){ static double t0,t1; barrier();
  if(tid==0) t0=now();
  for(int s=0;s<MS;s++){ int n=MLEN[s], b0=MSP+s*MR;   // opening tokens of each stream, then its first token
    for(int i=0;i<n;){ int nb=n-i<PB?n-i:PB; forward_run(MTOKS[s]+i,nb,MSP,b0,i,tid); i+=nb; if(i==n) head(XB[nb-1],tid); }
    if(tid==0){ int tk=pick(); MLAST[s]=tk; MGEN[s]=1; printf("T %d %d\n",s,tk); MACT[s]=!(is_stop(tk)||MMAX<=1||n+1>=MR); }
    barrier(); }
  if(tid==0){ t1=now(); fflush(stdout); }
  for(;;){
    if(tid==0){ MCNT=0; for(int s=0;s<MS;s++) if(MACT[s]){ int c=MCNT++; MIDX[c]=s; MBTOK[c]=MLAST[s]; DP[c]=MSP; DB0[c]=MSP+s*MR; DJ[c]=MLEN[s]+MGEN[s]-1; } }
    barrier(); if(!MCNT) break;
    forward_desc(MBTOK,MCNT,tid);
    if(MSK) head_multi(MCNT,tid);
    for(int i=0;i<MCNT;i++){ if(MSK) head_finish(i,tid); else head(XB[i],tid);
      if(tid==0){ int s=MIDX[i], tk=pick(); MLAST[s]=tk; MGEN[s]++; printf("T %d %d\n",s,tk); if(is_stop(tk)||MGEN[s]>=MMAX||MLEN[s]+MGEN[s]>=MR) MACT[s]=0; }
      barrier(); }
    if(tid==0) fflush(stdout); }
  if(tid==0){ NPOS=MSP; int tot=0; for(int s=0;s<MS;s++) tot+=MGEN[s]; double t2=now(); printf("D %d %d %.3f %.3f\n",MS,tot,t1-t0,t2-t1); fflush(stdout); } }
static void pin(int tid){ TID=tid; cpu_set_t s; CPU_ZERO(&s); CPU_SET(tid,&s); pthread_setaffinity_np(pthread_self(),sizeof s,&s); }
static void* worker(void*p){ int tid=(int)(long)p; pin(tid); long seen=0; for(;;){ pthread_mutex_lock(&JM); while(JGEN==seen) pthread_cond_wait(&JC,&JM); seen=JGEN; pthread_mutex_unlock(&JM); if(JMULTI) run_multi(tid); else run_job(tid); } return 0; }
#define SNMAX 32
static uint8_t*SNB[SNMAX]; static long SNN[SNMAX];
int main(int c,char**v){ if(c<3){ fprintf(stderr,"usage: engine_oss model.gguf threads\n"); return 1; } NT=atoi(v[2]); if(NT<8||NT>256||NT%8){ fprintf(stderr,"threads must be a multiple of 8 between 8 and 256\n"); return 1; } if(getenv("MAXP")) MAXP=atol(getenv("MAXP")); MAXP=(MAXP+15)&~15L;
  F16Q=getenv("F16Q")!=0; if(getenv("A16")) A16=atoi(getenv("A16")); if(getenv("NOASM")) USEASM=0; if(getenv("KV8EMU")) KV8EMU=atoi(getenv("KV8EMU")); if(getenv("PFM")) PFM=atoi(getenv("PFM")); if(getenv("PFQ")) PFQ=atoi(getenv("PFQ"));
  { int nodes=0; DIR*d=opendir("/sys/devices/system/node"); struct dirent*e; if(d){ while((e=readdir(d))) if(!strncmp(e->d_name,"node",4)&&e->d_name[4]>='0'&&e->d_name[4]<='9') nodes++; closedir(d); }
    if(nodes>1&&!getenv("NONUMA")){ unsigned long mask=(1UL<<nodes)-1; long r=syscall(SYS_set_mempolicy,3/*MPOL_INTERLEAVE*/,&mask,sizeof(mask)*8); fprintf(stderr,"%d NUMA nodes: interleaving memory (%s)\n",nodes,r?"failed":"ok"); } }
  load_model(v[1]); rope_init(); for(int l=0;l<NL;l++){ KC[l]=big(2L*MAXP*KD); VC[l]=big(2L*MAXP*KD); } SC=big(4L*NH*MAXP); LOGITS=big(4L*VOCAB); APX=big(4L*VOCAB); LFULL=big(4L*VOCAB);
  if(getenv("XK")) XK=atoi(getenv("XK")); if(XK<1) XK=1; if(XK>TOPK) XK=TOPK; if(getenv("XW")) XW=atof(getenv("XW")); if(getenv("XSTAT")) XSTAT=1; if(XK<TOPK||XW>0) fprintf(stderr,"expert skipping on: at most %d experts, weight >= %.3f\n",XK,XW);
  if(getenv("NOSKETCH")) USESK=0; if(getenv("SKCHECK")) SKCHECK=1; if(getenv("SKM")) SKM=atof(getenv("SKM")); batch_alloc(); if(getenv("PBMIN")) PBMIN=atoi(getenv("PBMIN")); if(getenv("PB")) PB=atoi(getenv("PB")); if(PB>BMAX) PB=BMAX; if(PB<1) PB=1; JTOK=malloc(4L*MAXP);
  if(getenv("AMX")) AMX=atoi(getenv("AMX")); if(getenv("AMXMIN")) AMXMIN=atoi(getenv("AMXMIN"));
  if(getenv("ADENSE")) ADENSE=atoi(getenv("ADENSE")); if(getenv("ADCHK")) ADCHK=atoi(getenv("ADCHK")); if(getenv("AATT")) AATT=atoi(getenv("AATT")); if(getenv("ATTCHK")) ATTCHK=atoi(getenv("ATTCHK")); if(getenv("ATTPL")) ATTPL=atoi(getenv("ATTPL"));
  if((AMX||AATT||ADENSE)&&syscall(SYS_arch_prctl,0x1023,18)){ ADENSE=0; fprintf(stderr,"AMX not available here: using VNNI\n"); AMX=0; AATT=0; } if(ADENSE) fprintf(stderr,"AMX prompt projections (qkv, o) on\n"); if(AATT) fprintf(stderr,"AMX prompt attention on%s\n",ATTCHK?" (checking against the AVX-512 path)":""); if(AMX) fprintf(stderr,"AMX prompt path on (experts with >= %d tokens)\n",AMXMIN);
  pin(0); pthread_t th[256]; for(int t=1;t<NT;t++) pthread_create(&th[t],0,worker,(void*)(long)t);
  printf("READY\n"); fflush(stdout); char*line=0; size_t cap=0;
  signal(SIGUSR1,on_cancel);
  while(getline(&line,&cap,stdin)>0){ char*p=line; if(*p=='Q') break;
    if(*p=='S'){ double tot=0; for(int k=0;k<7;k++) tot+=PT[k]; printf("PROF qkv %.3f att %.3f o %.3f gate/up %.3f down %.3f head %.3f serial %.3f total %.3f\n",PT[0],PT[1],PT[2],PT[3],PT[4],PT[5],PT[6],tot); memset(PT,0,sizeof PT);
      if(SKCHECK&&SKS[0]>0){ printf("SKETCH tokens %.0f rms err %.4f max err %.3f misses %.0f avg candidates %.1f avg needed %.1f\n",SKS[0],sqrt(SKS[1]/SKS[0]),SKS[2],SKS[3],SKS[4]/SKS[0],SKS[5]/SKS[0]); memset(SKS,0,sizeof SKS); }
      if(XSTAT&&RS_N>0){ double top1=0,top2=0; for(int l=0;l<NL;l++){ long a=0,b=0; for(int e=0;e<NE;e++){ long v=RS_USE[l][e]; if(v>a){ b=a; a=v; } else if(v>b) b=v; } top1+=a; top2+=b; }
        printf("ROUTE tokens %.0f mean weight by rank %.3f %.3f %.3f %.3f | 4th weight <0.02 %.1f%% <0.05 %.1f%% <0.10 %.1f%% <0.15 %.1f%% | experts kept %.2f | most-used expert of a layer chosen for %.1f%% of tokens, second %.1f%% | experts shared with previous token %.2f of 4\n",
          RS_N/NL,RS_W[0]/RS_N,RS_W[1]/RS_N,RS_W[2]/RS_N,RS_W[3]/RS_N,100.*RS_LOW[0]/RS_N,100.*RS_LOW[1]/RS_N,100.*RS_LOW[2]/RS_N,100.*RS_LOW[3]/RS_N,RS_KEEP/RS_N,100.*top1/RS_N,100.*top2/RS_N,RS_OVL/(RS_N-NL)); }
      fflush(stdout); continue; }
    if(*p=='W'||*p=='R'||*p=='F'){ char c=*p++; int id=strtol(p,&p,10); long n=strtol(p,&p,10);   // conversation snapshots: W id n = save the first n cached positions, R id = load one back, F id = drop it
      if(id<0||id>=SNMAX){ printf("E bad snapshot id\n"); fflush(stdout); continue; }
      if(c=='W'){ if(n<1||n>NPOS){ printf("E bad snapshot length %ld (cached %ld)\n",n,NPOS); fflush(stdout); continue; }
        free(SNB[id]); SNB[id]=0; SNN[id]=0; size_t per=(size_t)((n+15)&~15L)*128; uint8_t*b=malloc(per*NKV*2*NL+64); if(!b){ printf("E no memory for snapshot\n"); fflush(stdout); continue; }
        uint8_t*q=b; for(int l=0;l<NL;l++) for(int g=0;g<NKV;g++){ memcpy(q,KC[l]+(long)g*MAXP*64,per); q+=per; memcpy(q,VC[l]+(long)g*MAXP*64,per); q+=per; }
        SNB[id]=b; SNN[id]=n; printf("W %ld\n",n); }
      else if(c=='R'){ if(!SNB[id]){ printf("E empty snapshot\n"); fflush(stdout); continue; }
        n=SNN[id]; size_t per=(size_t)((n+15)&~15L)*128; const uint8_t*q=SNB[id]; for(int l=0;l<NL;l++) for(int g=0;g<NKV;g++){ memcpy(KC[l]+(long)g*MAXP*64,q,per); q+=per; memcpy(VC[l]+(long)g*MAXP*64,q,per); q+=per; }
        NPOS=n; printf("R %ld\n",n); }
      else { free(SNB[id]); SNB[id]=0; SNN[id]=0; printf("F\n"); }
      fflush(stdout); continue; }
    if(*p=='P'||*p=='L'){ char c=*p++; while(*p==' ') p++; char path[512]; int k=0; while(*p&&*p!=' '&&*p!='\n'&&k<511) path[k++]=*p++; path[k]=0; long n=strtol(p,&p,10);
      // prompt snapshots on disk: P path n = write the first n cached positions to a file, L path = load one back. A long fixed
      // prompt is then read from disk in a second after a restart instead of being evaluated again (minutes).
      const long MAGIC=0x32564B4D53414C4CL; size_t per;
      if(c=='P'){ if(n<1||n>NPOS){ printf("E bad snapshot length %ld (cached %ld)\n",n,NPOS); fflush(stdout); continue; }
        FILE*f=fopen(path,"wb"); if(!f){ printf("E cannot write %s\n",path); fflush(stdout); continue; }
        long hd[4]={MAGIC,NL,NKV,n}; per=(size_t)((n+15)&~15L)*128; int ok=fwrite(hd,sizeof hd,1,f)==1;
        for(int l=0;l<NL&&ok;l++) for(int g=0;g<NKV&&ok;g++) ok=fwrite(KC[l]+(long)g*MAXP*64,1,per,f)==per&&fwrite(VC[l]+(long)g*MAXP*64,1,per,f)==per;
        ok=(fclose(f)==0)&&ok; if(!ok){ remove(path); printf("E write failed %s\n",path); } else printf("P %ld\n",n); }
      else { FILE*f=fopen(path,"rb"); long hd[4]={0,0,0,0};
        if(!f||fread(hd,sizeof hd,1,f)!=1||hd[0]!=MAGIC||hd[1]!=NL||hd[2]!=NKV||hd[3]<1||hd[3]>=MAXP-1){ if(f) fclose(f); printf("E cannot load %s\n",path); fflush(stdout); continue; }
        n=hd[3]; per=(size_t)((n+15)&~15L)*128; int ok=1;
        for(int l=0;l<NL&&ok;l++) for(int g=0;g<NKV&&ok;g++) ok=fread(KC[l]+(long)g*MAXP*64,1,per,f)==per&&fread(VC[l]+(long)g*MAXP*64,1,per,f)==per;
        fclose(f); if(!ok){ NPOS=0; printf("E short file %s\n",path); } else { NPOS=n; printf("L %ld\n",n); } }
      fflush(stdout); continue; }
    if(*p=='M'){ p++;   // M shared region maxgen temp top_p top_k min_p seed streams  then for each stream: n tok...
      MSP=strtol(p,&p,10); MR=strtol(p,&p,10); MMAX=strtol(p,&p,10); JTEMP=strtof(p,&p); JTOPP=strtof(p,&p); JTOPK=strtol(p,&p,10); JMINP=strtof(p,&p); RNG=strtoull(p,&p,10)*0x9E3779B97F4A7C15ULL+0x2545F4914F6CDD1DULL; MS=strtol(p,&p,10); JNPROBS=0;
      if(MS<1||MS>MSMAX||MSP<0||MSP>NPOS||MR<2||(long)MSP+(long)MS*MR>=MAXP||MMAX<1){ printf("E bad multi job (shared %d, cached %ld, %d streams of %d, context %ld)\n",MSP,NPOS,MS,MR,MAXP); fflush(stdout); continue; }
      int bad=0,*q=JTOK; for(int s=0;s<MS&&!bad;s++){ int n=strtol(p,&p,10); if(n<1||n>=MR){ bad=1; break; } MTOKS[s]=q; MLEN[s]=n; MGEN[s]=0; MACT[s]=0; for(int i=0;i<n;i++) *q++=strtol(p,&p,10); }
      if(bad){ printf("E bad multi job (a stream's opening tokens must number 1..region-1)\n"); fflush(stdout); continue; }
      MSK=USESK&&(JTEMP<=0||(JMINP>0&&JTOPP>=1.f)); if(!QHM){ QHM=big(sizeof(qact)*MSMAX); for(int i=0;i<MSMAX;i++) APXM[i]=big(4L*VOCAB); }
      JMULTI=1; pthread_mutex_lock(&JM); JGEN++; pthread_cond_broadcast(&JC); pthread_mutex_unlock(&JM); run_multi(0); JMULTI=0; continue; }
    if(*p!='G') continue; p++; JKEEP=strtol(p,&p,10); JMAX=strtol(p,&p,10); JTEMP=strtof(p,&p); JTOPP=strtof(p,&p); JTOPK=strtol(p,&p,10); JMINP=strtof(p,&p); RNG=strtoull(p,&p,10)*0x9E3779B97F4A7C15ULL+0x2545F4914F6CDD1DULL; JNPROBS=strtol(p,&p,10); JN=strtol(p,&p,10);
    if(JKEEP>NPOS||JN<1||JKEEP+JN>=MAXP){ printf("E bad job (keep %d, cached %ld, n %d)\n",JKEEP,NPOS,JN); fflush(stdout); continue; }
    for(int i=0;i<JN;i++) JTOK[i]=strtol(p,&p,10);
    CANCEL=0; pthread_mutex_lock(&JM); JGEN++; pthread_cond_broadcast(&JC); pthread_mutex_unlock(&JM); run_job(0); }
  return 0; }
