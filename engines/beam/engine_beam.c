// engine_beam.c - Reflection Beam 1.0 (501B total, 23B active; NVFP4 experts, BF16 rest) on x86 CPUs with AVX-512 + BF16.
// [BEAM-V1] 17 Nov 2026, operator: "do Beam in assembly as an appliance ... on the smallest bare-metal Spot box".
// Reads the Hugging Face safetensors files in place (mmap; put them on a hugepage tmpfs for 2 MB pages), one token at a time.
// Math follows transformers' modeling_beam.py: sandwich RMSNorms, QK-norm, RoPE (theta 1e4) on sliding layers (window 512),
// NoPE + scalable-softmax query scale (1+(p+1)/2048)^0.1 on full layers, sigmoid output gate with per-head bias,
// depth-scaled residuals, layers 0-2 dense SwiGLU, 3-51 MoE (256 experts, 8 used, sigmoid router with correction bias,
// 8 groups / top 4, normalized weights, x2.5), final norm, lm_head, logit softcap 30.
// [BEAM-V2] BEAM_Q8=1: BF16 matrices (attention, dense MLP, lm_head) re-stored as int8 with one fp32 scale per 128 weights.
//           BEAM_ASM=1: hand-written AVX-512 row kernels (kernels.S) for int8 and NVFP4 rows.
//           BEAM_NUMA=1: every weight matrix copied into per-socket memory, first half of the rows on node 0, second on node 1;
//           threads pinned per node and each node's threads only read their node's half. (BEAM_FAKE_NODES/BEAM_NOCOPY for testing.)
// usage: engine_beam DIR NT NGEN tok1 tok2 ...      env: BEAM_LAYERS=n (stop after n layers, print stats), BEAM_DUMP=1,
//        BEAM_MAXP=positions (default 8192), BEAM_SERVE=1 (read "G ngen nstop s.. n t.." jobs on stdin, stream "T id")
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <fcntl.h>
#include <unistd.h>
#include <dirent.h>
#include <time.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <immintrin.h>
#include <stdarg.h>

#define D 5120
#define NH 48
#define NKV 8
#define HD 128
#define QD (NH*HD)
#define KVD (NKV*HD)
#define FFD 20480
#define FFE 2560
#define NE 256
#define TOPK 8
#define NGRP 8
#define TOPG 4
#define NL 52
#define VOCAB 151936
#define SWA 512
#define SOFTCAP 30.0f
#define RSCALE 2.5f
#define EPS 1e-6f
static int full_layer(int l){ return (l%6)==5; }   /* layer_types: 5 sliding then 1 full, repeated */
static int dense_layer(int l){ return l<3; }

static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static void die(const char*m){ fprintf(stderr,"engine_beam: %s\n",m); exit(1); }

/* ---------------------------------------------------------------- safetensors registry */
enum { T_BF16, T_F32, T_F8, T_U8, T_OTHER };
typedef struct { char*name; int dt; int nd; long sh[4]; const uint8_t*p; long nb; } tens;
static tens*TS; static long NTS, CTS; static long*HT; static long HTN;
static uint64_t fnv(const char*s){ uint64_t h=1469598103934665603ULL; while(*s){ h^=(uint8_t)*s++; h*=1099511628211ULL; } return h; }
static void ht_add(long i){ uint64_t h=fnv(TS[i].name)&(HTN-1); while(HT[h]>=0) h=(h+1)&(HTN-1); HT[h]=i; }
static const tens* T_(const char*name){ uint64_t h=fnv(name)&(HTN-1); while(HT[h]>=0){ if(!strcmp(TS[HT[h]].name,name)) return &TS[HT[h]]; h=(h+1)&(HTN-1); } return 0; }
static const tens* TQ(const char*fmt,...){ char b[256]; va_list a; va_start(a,fmt); vsnprintf(b,sizeof b,fmt,a); va_end(a); const tens*t=T_(b); if(!t){ fprintf(stderr,"missing tensor %s\n",b); exit(1);} return t; }

static int dtcode(const char*s,int n){ if(n==4&&!memcmp(s,"BF16",4)) return T_BF16; if(n==3&&!memcmp(s,"F32",3)) return T_F32;
  if(n==7&&!memcmp(s,"F8_E4M3",7)) return T_F8; if(n==2&&!memcmp(s,"U8",2)) return T_U8; return T_OTHER; }
static void add_file(const char*path){
  int fd=open(path,O_RDONLY); if(fd<0){ perror(path); exit(1); } struct stat st; fstat(fd,&st);
  const uint8_t*m=mmap(0,st.st_size,PROT_READ,MAP_SHARED|(getenv("BEAM_POPULATE")?MAP_POPULATE:0),fd,0); if(m==MAP_FAILED){ perror("mmap"); exit(1); }
  madvise((void*)m,st.st_size,MADV_HUGEPAGE); close(fd);
  uint64_t hl; memcpy(&hl,m,8); const char*h=(const char*)m+8, *e=h+hl; const uint8_t*data=m+8+hl;
  const char*q=h;
  while(q<e){
    const char*k=memchr(q,'"',e-q); if(!k) break; k++; const char*ke=memchr(k,'"',e-k); if(!ke) break;
    const char*ob=memchr(ke,'{',e-ke); if(!ob) break; const char*oe=memchr(ob,'}',e-ob); if(!oe) break;
    if(!(ke-k==12 && !memcmp(k,"__metadata__",12))){
      if(NTS==CTS){ CTS=CTS?CTS*2:65536; TS=realloc(TS,CTS*sizeof(tens)); }
      tens*t=&TS[NTS]; memset(t,0,sizeof *t); t->name=strndup(k,ke-k);
      const char*d=strstr(ob,"\"dtype\""); if(d&&d<oe){ d=strchr(d+7,'"')+1; const char*de=strchr(d,'"'); t->dt=dtcode(d,de-d); }
      const char*s=strstr(ob,"\"shape\""); if(s&&s<oe){ s=strchr(s,'[')+1; while(*s!=']'){ while(*s==' '||*s==',') s++; if(*s==']') break; t->sh[t->nd++]=strtol(s,(char**)&s,10); } }
      const char*o=strstr(ob,"\"data_offsets\""); if(o&&o<oe){ o=strchr(o,'[')+1; long a=strtol(o,(char**)&o,10); while(*o==' '||*o==',') o++; long b=strtol(o,0,10); t->p=data+a; t->nb=b-a; }
      NTS++;
    }
    q=oe+1;
  }
}
static int cmpstr(const void*a,const void*b){ return strcmp(*(char*const*)a,*(char*const*)b); }
static void load_dir(const char*dir){
  DIR*dd=opendir(dir); if(!dd){ perror(dir); exit(1); } struct dirent*de; char**names=0; int n=0;
  while((de=readdir(dd))){ size_t l=strlen(de->d_name); if(l>12 && !strcmp(de->d_name+l-12,".safetensors")){ names=realloc(names,(n+1)*sizeof*names); names[n++]=strdup(de->d_name); } }
  closedir(dd); qsort(names,n,sizeof*names,cmpstr);
  double t0=now(); for(int i=0;i<n;i++){ char p[4096]; snprintf(p,sizeof p,"%s/%s",dir,names[i]); add_file(p); }
  HTN=1; while(HTN<NTS*2) HTN<<=1; HT=malloc(HTN*sizeof(long)); for(long i=0;i<HTN;i++) HT[i]=-1; for(long i=0;i<NTS;i++) ht_add(i);
  fprintf(stderr,"loaded %d files, %ld tensors in %.1fs\n",n,NTS,now()-t0);
}

/* ---------------------------------------------------------------- number formats */
static float F8[256];        /* float8 e4m3fn -> float */
static float E2M1[16]={0,0.5f,1,1.5f,2,3,4,6,-0.f,-0.5f,-1,-1.5f,-2,-3,-4,-6};
static void init_luts(void){ for(int i=0;i<256;i++){ int s=i>>7, e=(i>>3)&15, m=i&7; float v;
    if(e==15&&m==7) v=NAN; else if(e==0) v=ldexpf(m/8.0f,-6); else v=ldexpf(1+m/8.0f,e-7); F8[i]=s?-v:v; } }
static inline float bf2f(uint16_t b){ uint32_t u=(uint32_t)b<<16; float f; memcpy(&f,&u,4); return f; }
static void tof32(const tens*t,float*out,long n){ if(t->dt==T_BF16){ const uint16_t*s=(const uint16_t*)t->p; for(long i=0;i<n;i++) out[i]=bf2f(s[i]); }
  else if(t->dt==T_F32) memcpy(out,t->p,4*n); else die("tof32: unexpected dtype"); }

/* ---------------------------------------------------------------- thread pool */
#define MAXN 4
static int PINCPU[512]; static int NN=1, TNODE[512], TLI[512], NTN[8], NCPU[8]; static int CPUS[8][1024];
static int NT; static void (*JOB)(int); static atomic_int QUIT;
/* [BEAM-V4] two-level barrier: threads count in on their own node's counter (own cache line), the last one per node
   counts in globally, the last node flips the generation. One-level (BEAM_FLATBAR=1) = the v3 behaviour. */
typedef struct { _Alignas(64) atomic_int v; char pad[60]; } aline;
static aline NCNT[8], GCNT, GGEN, JOBGEN; static int FLATBAR;
/* [BEAM-V10] hot spin: waiting threads keep issuing a 512-bit FMA (on zeros) instead of PAUSE, so the core stays in its
   AVX-512 power state and the next step does not start with a slow license ramp. BEAM_HOTSPIN=0 = PAUSE. */
static int HOTSPIN=0;
static inline void spin1(void){ if(HOTSPIN) __asm__ volatile("vxorps %%zmm31,%%zmm31,%%zmm31\n\tvfmadd231ps %%zmm31,%%zmm31,%%zmm31\n\tvfmadd231ps %%zmm31,%%zmm31,%%zmm31" ::: "xmm31"); else _mm_pause(); }
static aline CUR[32][MAXN];
static void barrier(int tid){ int g=atomic_load_explicit(&GGEN.v,memory_order_acquire);
  if(FLATBAR){ if(atomic_fetch_add(&GCNT.v,1)==NT-1){ atomic_store(&GCNT.v,0); atomic_fetch_add(&GGEN.v,1); return; } }
  else { int s=TNODE[tid]; if(atomic_fetch_add(&NCNT[s].v,1)==NTN[s]-1){ atomic_store(&NCNT[s].v,0);
      if(atomic_fetch_add(&GCNT.v,1)==NN-1){ atomic_store(&GCNT.v,0); atomic_fetch_add(&GGEN.v,1); return; } } }
  while(atomic_load_explicit(&GGEN.v,memory_order_acquire)==g) spin1(); }
static int PROF; static double PT[32]; static long PCN[32];
/* [BEAM-V7] PROF=2: per-thread start/finish times inside each step (TSC), to tell slow wake-up from stragglers from slow reads */
static uint64_t TS0, TSS[512], TSF[512]; static double SD[32], SFA[32], SFM[32], SFMIN[32]; static double TSC_NS; static const char*PNAME[32]={"qkvg","attn","oproj","dense_gu","dense_d","router","exp_gu","exp_act","exp_d","head","copy","","","","","","b_qkvg","b_kprep","b_attn","b_oproj","b_dense_gu","b_dense_d","b_router","b_exp_gu","b_exp_d","b_head"};
static void pin_self(int tid){ if(PINCPU[tid]<0) return; cpu_set_t s; CPU_ZERO(&s); CPU_SET(PINCPU[tid],&s); pthread_setaffinity_np(pthread_self(),sizeof s,&s); }
static int parse_list(const char*s,int*out){ int n=0; while(*s && *s!='\n'){ int a=strtol(s,(char**)&s,10), b=a; if(*s=='-'){ s++; b=strtol(s,(char**)&s,10); } for(int i=a;i<=b && n<1024;i++) out[n++]=i; if(*s==',') s++; else break; } return n; }
/* node layout: threads 0..NT-1 split into NN contiguous groups; thread li of node s is pinned to the li-th CPU of that node
   (sysfs lists physical cores before their hyperthread siblings, so the first threads land on separate cores). */
static void setup_nodes(int numa){
  int nc=(int)sysconf(_SC_NPROCESSORS_ONLN), fake=getenv("BEAM_FAKE_NODES")?atoi(getenv("BEAM_FAKE_NODES")):0;
  if(fake>1){ NN=fake; for(int s=0;s<NN;s++){ NCPU[s]=0; for(int c=s*nc/NN;c<(s+1)*nc/NN;c++) CPUS[s][NCPU[s]++]=c; } }
  else { NN=0; for(int s=0;s<8;s++){ char p[96],b[8192]; snprintf(p,sizeof p,"/sys/devices/system/node/node%d/cpulist",s); FILE*f=fopen(p,"r"); if(!f) break;
      if(fgets(b,sizeof b,f)) NCPU[NN]=parse_list(b,CPUS[NN]); fclose(f); if(NCPU[NN]>0) NN++; }
    if(NN<1){ NN=1; NCPU[0]=nc; for(int c=0;c<nc;c++) CPUS[0][c]=c; } }
  if(!numa){ int all=0; int tmp[2048]; for(int s=0;s<NN;s++) for(int i=0;i<NCPU[s];i++) tmp[all++]=CPUS[s][i]; NN=1; NCPU[0]=all<1024?all:1024; for(int i=0;i<NCPU[0];i++) CPUS[0][i]=tmp[i]; }
  if(NN>MAXN) NN=MAXN;
  for(int s=0;s<NN;s++){ int a=s*NT/NN, b=(s+1)*NT/NN; NTN[s]=b-a; for(int t=a;t<b;t++){ TNODE[t]=s; TLI[t]=t-a; } }
  int pin=numa||getenv("BEAM_PIN");
  for(int t=0;t<NT;t++){ int s=TNODE[t]; PINCPU[t]= pin ? CPUS[s][TLI[t]%NCPU[s]] : -1; }
  fprintf(stderr,"nodes %d:",NN); for(int s=0;s<NN;s++) fprintf(stderr," node%d %d cpus %d threads",s,NCPU[s],NTN[s]); fprintf(stderr," pinned %s\n",pin?"yes":"no"); }
static void* worker(void*a){ int tid=(int)(long)a; pin_self(tid);
  int seen=0; for(;;){ while(atomic_load_explicit(&JOBGEN.v,memory_order_acquire)==seen) spin1(); seen=atomic_load(&JOBGEN.v); if(atomic_load(&QUIT)) return 0; if(PROF>1){ TSS[tid]=__rdtsc(); JOB(tid); TSF[tid]=__rdtsc(); } else JOB(tid); barrier(tid); } }
static double now(void);
static const int NSLOT[32]={4,0,1,1,1,1,8,0,8,1,0,0,0,0,0,0};
static void runp(void (*f)(int),int id){ double t0=PROF?now():0; JOB=f;
  for(int sl=0;sl<NSLOT[id];sl++) for(int s=0;s<NN;s++) atomic_store_explicit(&CUR[sl][s].v,0,memory_order_relaxed); if(PROF>1) TS0=__rdtsc(); atomic_fetch_add_explicit(&JOBGEN.v,1,memory_order_release);
  if(PROF>1){ TSS[0]=__rdtsc(); f(0); TSF[0]=__rdtsc(); } else f(0); barrier(0);
  if(PROF){ PT[id]+=now()-t0; PCN[id]++; }
  if(PROF>1){ double sd=0,fa=0,fm=0,fmin=1e30; for(int t=0;t<NT;t++){ double s_=(double)(int64_t)(TSS[t]-TS0), f_=(double)(int64_t)(TSF[t]-TS0); sd+=s_; fa+=f_; if(f_>fm) fm=f_; if(f_<fmin) fmin=f_; }
    SD[id]+=sd/NT*TSC_NS; SFA[id]+=fa/NT*TSC_NS; SFM[id]+=fm*TSC_NS; SFMIN[id]+=fmin*TSC_NS; } }
#define run(f) runp(f,P_##f)
enum { P_j_qkvg, P_j_attn, P_j_oproj, P_j_dense_gu, P_j_dense_d, P_j_router, P_j_exp_gu, P_j_exp_act, P_j_exp_d, P_j_head, P_j_copy, P_j_reptouch };
static void split(long n,int tid,long*a,long*b){ *a=n*tid/NT; *b=n*(tid+1)/NT; }

/* ---------------------------------------------------------------- kernels */
/* BF16 matrix [rows][cols] times f32 vector: x is first rounded to bf16 (as transformers does in bf16). cols % 32 == 0. */
static uint16_t XB[FFD] __attribute__((aligned(64)));
static void x_to_bf16(const float*x,int n){ for(int i=0;i<n;i+=32){ __m512 a=_mm512_loadu_ps(x+i), b=_mm512_loadu_ps(x+i+16);
    __m512bh r=_mm512_cvtne2ps_pbh(b,a); _mm512_storeu_si512((void*)(XB+i),(__m512i)r); } }
static inline float dot_bf16(const uint16_t*w,int n){ __m512 acc=_mm512_setzero_ps(), acc2=_mm512_setzero_ps(); int i=0;
  for(;i+64<=n;i+=64){ acc=_mm512_dpbf16_ps(acc,(__m512bh)_mm512_loadu_si512(w+i),(__m512bh)_mm512_loadu_si512(XB+i)); acc2=_mm512_dpbf16_ps(acc2,(__m512bh)_mm512_loadu_si512(w+i+32),(__m512bh)_mm512_loadu_si512(XB+i+32)); }
  for(;i<n;i+=32) acc=_mm512_dpbf16_ps(acc,(__m512bh)_mm512_loadu_si512(w+i),(__m512bh)_mm512_loadu_si512(XB+i));
  return _mm512_reduce_add_ps(_mm512_add_ps(acc,acc2)); }
static inline float dot_f32(const float*w,const float*x,int n){ __m512 acc=_mm512_setzero_ps(); for(int i=0;i<n;i+=16) acc=_mm512_fmadd_ps(_mm512_loadu_ps(w+i),_mm512_loadu_ps(x+i),acc); return _mm512_reduce_add_ps(acc); }
/* NVFP4 row: codes [cols/2] (low nibble = even element), scales e4m3 [cols/16]; XE/XO = even/odd elements of x */
static inline float dot_nvfp4(const uint8_t*c,const uint8_t*sc,const float*XE,const float*XO,int cols){
  const __m512 lut=_mm512_loadu_ps(E2M1); const __m512i m15=_mm512_set1_epi32(15); __m512 acc=_mm512_setzero_ps();
  for(int b=0;b<cols;b+=32){ __m512i e=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(c+b/2)));
    __m512 lo=_mm512_permutexvar_ps(_mm512_and_si512(e,m15),lut), hi=_mm512_permutexvar_ps(_mm512_srli_epi32(e,4),lut);
    __m512 t=_mm512_fmadd_ps(hi,_mm512_loadu_ps(XO+b/2),_mm512_mul_ps(lo,_mm512_loadu_ps(XE+b/2)));
    __m512 s=_mm512_mask_blend_ps(0xFF00,_mm512_set1_ps(F8[sc[b/16]]),_mm512_set1_ps(F8[sc[b/16+1]]));
    acc=_mm512_fmadd_ps(t,s,acc); }
  return _mm512_reduce_add_ps(acc); }
#define QG 128
static inline float dot_q8(const int8_t*w,const float*sc,const float*x,int cols){ __m512 acc=_mm512_setzero_ps();
  for(int g=0;g<cols;g+=QG){ __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
    for(int i=0;i<QG;i+=32){ __m512 w0=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w+g+i)))), w1=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w+g+i+16))));
      a0=_mm512_fmadd_ps(w0,_mm512_loadu_ps(x+g+i),a0); a1=_mm512_fmadd_ps(w1,_mm512_loadu_ps(x+g+i+16),a1); }
    acc=_mm512_fmadd_ps(_mm512_add_ps(a0,a1),_mm512_set1_ps(sc[g/QG]),acc); }
  return _mm512_reduce_add_ps(acc); }
extern float beam_dot_q8(const int8_t*w,const float*sc,const float*x,long cols);
extern float beam_dot_nvfp4(const uint8_t*c,const uint8_t*sc,const float*xe,const float*xo,long cols,const float*f8lut);
static int USE_ASM, USE_Q8, USE_NUMA;
/* a weight matrix in np row parts: rows [rb[h],rb[h+1]) live at w[h]/s[h] (one part per memory node) */
enum { K_BF16, K_Q8, K_FP4, K_BF16F, K_F32 };
typedef struct { int kind, rows, cols, np; int rb[MAXN+1]; const uint8_t *w[MAXN], *s[MAXN]; float s2; } mat;
static long rowbytes(int k,int cols){ return k==K_F32?4L*cols : (k==K_BF16||k==K_BF16F)?2L*cols : k==K_Q8?(long)cols : cols/2; }
static long scalebytes(int k,int cols){ return (k==K_BF16||k==K_BF16F||k==K_F32)?0 : k==K_Q8?4L*(cols/QG) : cols/16; }
static inline const uint8_t* mrow(const mat*m,long r,const uint8_t**sc){ int h=0; while(r>=m->rb[h+1]) h++; long rr=r-m->rb[h];
  *sc = m->s[h] ? m->s[h]+rr*scalebytes(m->kind,m->cols) : 0; return m->w[h]+rr*rowbytes(m->kind,m->cols); }
static inline float dot_bf16w(const uint16_t*w,const float*x,int n);
static inline float dot_f32(const float*w,const float*x,int n);
/* dense row dot: x is fp32; for BF16 rows the caller has also put x into XB */
static inline float mdot(const mat*m,long r,const float*x){ const uint8_t*sc; const uint8_t*w=mrow(m,r,&sc);
  if(m->kind==K_BF16) return dot_bf16((const uint16_t*)w,m->cols);
  if(m->kind==K_BF16F) return dot_bf16w((const uint16_t*)w,x,m->cols);
  if(m->kind==K_F32) return dot_f32((const float*)w,x,m->cols);
  return USE_ASM ? beam_dot_q8((const int8_t*)w,(const float*)sc,x,m->cols) : dot_q8((const int8_t*)w,(const float*)sc,x,m->cols); }
static inline float fdot(const mat*m,long r,const float*xe,const float*xo){ const uint8_t*sc; const uint8_t*w=mrow(m,r,&sc);
  return (USE_ASM ? beam_dot_nvfp4(w,sc,xe,xo,m->cols,F8) : dot_nvfp4(w,sc,xe,xo,m->cols))*m->s2; }
/* which rows of m this thread computes: its node's half (when the matrix is split), shared among that node's threads */
static inline void msplit(const mat*m,int tid,long*a,long*b){
  if(NN>1 && m->np==NN){ int s=TNODE[tid]; long lo=m->rb[s], n=m->rb[s+1]-lo; *a=lo+n*TLI[tid]/NTN[s]; *b=lo+n*(TLI[tid]+1)/NTN[s]; }
  else split(m->rows,tid,a,b); }
static mat mk(const tens*t,const tens*sc,const tens*s2,int rows,int cols){ mat m; memset(&m,0,sizeof m); m.rows=rows; m.cols=cols; m.np=1; m.rb[0]=0; m.rb[1]=rows; m.w[0]=t->p; m.s2=1;
  if(t->dt==T_BF16){ m.kind=K_BF16; if(t->nb!=2L*rows*cols) die("bf16 matrix size mismatch"); }
  else if(t->dt==T_U8){ m.kind=K_FP4; if(t->nb!=(long)rows*cols/2||!sc||sc->nb!=(long)rows*cols/16) die("nvfp4 matrix size mismatch"); m.s[0]=sc->p; tof32(s2,&m.s2,1); }
  else die("unsupported matrix dtype"); return m; }
static void rmsnorm(float*o,const float*x,const float*w,int n){ __m512d a0=_mm512_setzero_pd(), a1=_mm512_setzero_pd();   /* [BEAM-V5] AVX-512, double sums */
  for(int i=0;i<n;i+=16){ __m512 v=_mm512_loadu_ps(x+i); __m512d lo=_mm512_cvtps_pd(_mm512_castps512_ps256(v)), hi=_mm512_cvtps_pd(_mm512_extractf32x8_ps(v,1)); a0=_mm512_fmadd_pd(lo,lo,a0); a1=_mm512_fmadd_pd(hi,hi,a1); }
  double ss=_mm512_reduce_add_pd(_mm512_add_pd(a0,a1)); __m512 rv=_mm512_set1_ps(1.0f/sqrtf((float)(ss/n)+EPS));
  for(int i=0;i<n;i+=16) _mm512_storeu_ps(o+i,_mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x+i),rv),_mm512_loadu_ps(w+i))); }
/* router: BF16 weights widened exactly to fp32 in registers (half the bytes of the v4 fp32 copy, same products) */
static inline float dot_bf16w(const uint16_t*w,const float*x,int n){ __m512 a0=_mm512_setzero_ps(), a1=_mm512_setzero_ps();
  for(int i=0;i<n;i+=32){ __m512 w0=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w+i))),16));
    __m512 w1=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w+i+16))),16));
    a0=_mm512_fmadd_ps(w0,_mm512_loadu_ps(x+i),a0); a1=_mm512_fmadd_ps(w1,_mm512_loadu_ps(x+i+16),a1); }
  return _mm512_reduce_add_ps(_mm512_add_ps(a0,a1)); }

/* ---------------------------------------------------------------- model */
typedef struct { mat q,k,v,o,g; float gb[NH]; float in_n[D], pa_n[D], pf_n[D], pff_n[D], qn[HD], kn[HD];
  mat mg,mu,md;                           /* dense SwiGLU (layers 0-2) */
  const float*rw32; const uint16_t*rw16;  /* router weight [NE][D]: fp32 copy, or the BF16 original */ float rbias[NE];
  mat rt;                                 /* [BEAM-V8] router as a K_BF16F matrix (node-local copy, exact fp32 products) */
  mat ex[NE][3];                          /* experts: gate, up, down (NVFP4) */ } layer;
static int RTR16=1; static long PFB=0;
/* [BEAM-V6] CLDEMOTE: after a thread writes a vector that the other threads read next, push those lines from its private
   L1/L2 to the shared L3 so 88 readers do not all snoop one core. Hint only (a NOP where unsupported). BEAM_DEMOTE=0 turns off. */
static int DEMOTE=1;
static inline void demote(const void*p,long n){ if(!DEMOTE||n<=0) return; const char*c=(const char*)((uintptr_t)p&~63UL), *e=(const char*)p+n; for(;c<e;c+=64) _cldemote((void*)c); }
static layer*LY; static const uint16_t*EMB; static mat LMH; static float NORM[D];
static int MAXP=8192, NLRUN=NL;
static float *KC,*VC;   /* [NL][MAXP][KVD] */
static float INVF[HD/2];
static void bind(void){
  LY=calloc(NL,sizeof(layer)); EMB=(const uint16_t*)TQ("model.embed_tokens.weight")->p; LMH=mk(TQ("lm_head.weight"),0,0,VOCAB,D); tof32(TQ("model.norm.weight"),NORM,D);
  for(int l=0;l<NLRUN;l++){ layer*y=&LY[l]; const char*P="model.layers.%d.";
    char pre[64]; snprintf(pre,sizeof pre,P,l);
#define NM(s) TQ("%s" s,pre)
    y->q=mk(NM("self_attn.q_proj.weight"),0,0,QD,D); y->k=mk(NM("self_attn.k_proj.weight"),0,0,KVD,D); y->v=mk(NM("self_attn.v_proj.weight"),0,0,KVD,D);
    y->o=mk(NM("self_attn.o_proj.weight"),0,0,D,QD); y->g=mk(NM("self_attn.gate_proj.weight"),0,0,QD,D); tof32(NM("self_attn.gate_bias"),y->gb,NH);
    tof32(NM("input_layernorm.weight"),y->in_n,D); tof32(NM("post_attention_layernorm.weight"),y->pa_n,D); tof32(NM("pre_feedforward_layernorm.weight"),y->pf_n,D);
    tof32(NM("post_feedforward_layernorm.weight"),y->pff_n,D); tof32(NM("self_attn.q_norm.weight"),y->qn,HD); tof32(NM("self_attn.k_norm.weight"),y->kn,HD);
    if(NM("self_attn.q_proj.weight")->dt!=T_BF16) die("attention weights are not BF16");
    if(dense_layer(l)){ y->mg=mk(NM("mlp.gate_proj.weight"),0,0,FFD,D); y->mu=mk(NM("mlp.up_proj.weight"),0,0,FFD,D); y->md=mk(NM("mlp.down_proj.weight"),0,0,D,FFD); }
    else { const tens*r=NM("mlp.gate.weight"); /* [BEAM-SPEC-V1 fix] the router is F32 in the checkpoint: make it a K_F32 matrix (relocated per node like the rest) */
      if(r->dt==T_F32){ mat m; memset(&m,0,sizeof m); m.kind=K_F32; m.rows=NE; m.cols=D; m.np=1; m.rb[1]=NE; m.w[0]=r->p; m.s2=1; if(r->nb!=4L*NE*D) die("router size"); y->rt=m; y->rw32=(const float*)r->p; } else
      if(r->dt==T_BF16 && RTR16){ y->rw16=(const uint16_t*)r->p; y->rt=mk(r,0,0,NE,D); y->rt.kind=K_BF16F; } else { float*rw=malloc(4L*NE*D); tof32(r,rw,(long)NE*D); y->rw32=rw; }  /* router runs in fp32, as transformers does */ tof32(NM("mlp.gate.e_score_correction_bias"),y->rbias,NE);
      const char*mn[3]={"gate_proj","up_proj","down_proj"};
      for(int e=0;e<NE;e++) for(int j=0;j<3;j++){ char b[160]; snprintf(b,sizeof b,"%smlp.experts.%d.%s.",pre,e,mn[j]);
        const tens*w=TQ("%sweight",b), *s=TQ("%sweight_scale",b), *s2=TQ("%sweight_scale_2",b);
        if(w->dt!=T_U8||s->dt!=T_F8) die("expert weights are not NVFP4 (U8 codes + F8 scales)");
        y->ex[e][j]=j<2?mk(w,s,s2,FFE,D):mk(w,s,s2,D,FFE); } }
#undef NM
  }
  for(int i=0;i<HD/2;i++) INVF[i]=powf(10000.0f,-2.0f*i/HD);
  KC=calloc((long)NLRUN*MAXP*KVD,4); VC=calloc((long)NLRUN*MAXP*KVD,4); if(!KC||!VC) die("KV cache allocation failed");
}

/* ---------------------------------------------------------------- relocation: per-node arenas, int8 conversion */
typedef struct { uint8_t*dst; const uint8_t*src; long n; int q8rows, cols; float*dsc; } task;
static task*TK[MAXN]; static long NTK[MAXN], CTK[MAXN];
static uint8_t*AR[MAXN]; static long ARU[MAXN], ARS[MAXN]; static long RELOC_BYTES;
static uint8_t* aalloc(int s,long n){ long o=(ARU[s]+63)&~63L; ARU[s]=o+n; if(ARU[s]>ARS[s]) die("arena full"); return AR[s]+o; }
static void addtask(int s,task t){ if(NTK[s]==CTK[s]){ CTK[s]=CTK[s]?CTK[s]*2:4096; TK[s]=realloc(TK[s],CTK[s]*sizeof(task)); } TK[s][NTK[s]++]=t; }
static void relocate(mat*m,int to_q8){
  int parts=USE_NUMA?NN:1;
  int kind=(to_q8&&m->kind==K_BF16)?K_Q8:m->kind;
  long srb=rowbytes(m->kind,m->cols), ssb=scalebytes(m->kind,m->cols), drb=rowbytes(kind,m->cols), dsb=scalebytes(kind,m->cols);
  mat n=*m; n.kind=kind; n.np=parts; for(int h=0;h<=parts;h++) n.rb[h]=(int)((long)m->rows*h/parts);
  if(getenv("BEAM_NOCOPY") && kind==m->kind){ for(int h=0;h<parts;h++){ n.w[h]=m->w[0]+(long)n.rb[h]*srb; n.s[h]=m->s[0]?m->s[0]+(long)n.rb[h]*ssb:0; } *m=n; return; }  /* test: split without copying */
  for(int h=0;h<parts;h++){ int r0=n.rb[h], r1=n.rb[h+1], nr=r1-r0; int s=h;
    uint8_t*dw=aalloc(s,drb*nr), *ds=dsb?aalloc(s,dsb*nr):0; n.w[h]=dw; n.s[h]=ds; RELOC_BYTES+=drb*nr+dsb*nr;
    long cr=(4L<<20)/srb; if(cr<1) cr=1;
    for(long r=r0;r<r1;r+=cr){ long e=r+cr<r1?r+cr:r1;
      if(kind==K_Q8 && m->kind==K_BF16) addtask(s,(task){dw+(r-r0)*drb, m->w[0]+r*srb, 0, (int)(e-r), m->cols, (float*)(ds+(r-r0)*dsb)});
      else { addtask(s,(task){dw+(r-r0)*drb, m->w[0]+r*srb, (e-r)*srb, 0,0,0}); if(ssb) addtask(s,(task){ds+(r-r0)*dsb, m->s[0]+r*ssb, (e-r)*ssb, 0,0,0}); } } }
  *m=n; }
static void q8_rows(const task*t){ const uint16_t*src=(const uint16_t*)t->src; int8_t*dst=(int8_t*)t->dst;
  for(int r=0;r<t->q8rows;r++) for(int g=0;g<t->cols;g+=QG){ const uint16_t*w=src+(long)r*t->cols+g; float amax=0;
      for(int i=0;i<QG;i++){ float a=fabsf(bf2f(w[i])); if(a>amax) amax=a; }
      float sc=amax/127.0f, inv=amax>0?127.0f/amax:0; t->dsc[(long)r*(t->cols/QG)+g/QG]=sc;
      for(int i=0;i<QG;i++){ long q=lrintf(bf2f(w[i])*inv); if(q>127) q=127; if(q<-127) q=-127; dst[(long)r*t->cols+g+i]=(int8_t)q; } } }
static void j_copy(int tid){ int s=TNODE[tid]; if(s>=MAXN) return; int li=TLI[tid], nt=NTN[s];
  for(long i=li;i<NTK[s];i+=nt){ const task*t=&TK[s][i]; if(t->q8rows) q8_rows(t); else memcpy(t->dst,t->src,t->n); } }
static void relocate_all(void){
  if(!USE_Q8 && !USE_NUMA) return;
  long total=0; for(long i=0;i<NTS;i++) total+=TS[i].nb;
  int parts=USE_NUMA?NN:1;
  for(int s=0;s<parts;s++){ ARS[s]=total/parts+(8L<<30); AR[s]=mmap(0,ARS[s],PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);
    if(AR[s]==MAP_FAILED) die("arena mmap failed"); madvise(AR[s],ARS[s],MADV_HUGEPAGE); }
  double t0=now();
  if(NLRUN==NL) relocate(&LMH,USE_Q8);
  for(int l=0;l<NLRUN;l++){ layer*y=&LY[l];
    relocate(&y->q,USE_Q8); relocate(&y->k,USE_Q8); relocate(&y->v,USE_Q8); relocate(&y->o,USE_Q8); relocate(&y->g,USE_Q8);
    if(dense_layer(l)){ relocate(&y->mg,USE_Q8); relocate(&y->mu,USE_Q8); relocate(&y->md,USE_Q8); }
    else if(USE_NUMA && y->rt.w[0]) relocate(&y->rt,0);
    if(!dense_layer(l) && USE_NUMA) for(int e=0;e<NE;e++) for(int j=0;j<3;j++) relocate(&y->ex[e][j],0); }
  run(j_copy);
  fprintf(stderr,"relocated %.1f GB (%s%s) in %.1fs\n",RELOC_BYTES/1e9,USE_Q8?"int8 ":"",USE_NUMA?"per-node":"single arena",now()-t0); }

/* ---------------------------------------------------------------- forward (one token) */
static float X[D], H[D], Q[QD], K[KVD], V[KVD], G[QD], ATT[QD], A[D], M[D], L0[VOCAB];
static float DH[FFD], DU[FFD], ER[NE];
static int SEL[TOPK]; static float SW[TOPK];
static float EG[TOPK][FFE], EU[TOPK][FFE], EXE[TOPK][FFE/2], EXO[TOPK][FFE/2], ED[TOPK][D], HXE[D/2], HXO[D/2];
static int CL, CP;   /* current layer, position */
static float RCg[HD/2], RSg[HD/2]; static aline PSS_[512]; static int INATT=1;   /* [BEAM-V11] */
static double TMOE, TATT, TDENSE, THEAD;
/* jobs */
/* [BEAM-V9] per-node copies of the vectors the main thread hands to every thread (H, HXE, HXO). Written with streaming
   stores straight to memory homed on each node, so each node's threads read their own copy instead of all 88 threads
   pulling the same lines through node 0. BEAM_REPL=0 turns off. */
typedef struct { float H[D]; float XE[D/2]; float XO[D/2]; } bcast;
static bcast*REP[MAXN]; static int USE_REPL=1;
static void j_reptouch(int tid){ if(TLI[tid]==0 && TNODE[tid]<MAXN){ int s=TNODE[tid]; REP[s]=mmap(0,sizeof(bcast)+4096,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); memset(REP[s],0,sizeof(bcast)); } }
static inline const float* Hx(int tid){ return USE_REPL?REP[TNODE[tid]]->H:H; }
static inline const float* XEx(int tid){ return USE_REPL?REP[TNODE[tid]]->XE:HXE; }
static inline const float* XOx(int tid){ return USE_REPL?REP[TNODE[tid]]->XO:HXO; }
static void stream_copy(float*dst,const float*src,int n){ for(int i=0;i<n;i+=16) _mm512_stream_ps(dst+i,_mm512_loadu_ps(src+i)); }
static void publish_H(int with_split){ if(!USE_REPL) return;
  for(int s=0;s<NN;s++){ stream_copy(REP[s]->H,H,D); if(with_split){ stream_copy(REP[s]->XE,HXE,D/2); stream_copy(REP[s]->XO,HXO,D/2); } }
  _mm_sfence(); }
/* [BEAM-V5] next-step prefetch: a thread that has finished its rows pulls the first PFB bytes of its rows for the next step into L2 */
static void pf_mat(const mat*m,int tid,long*budget){ long a,b; msplit(m,tid,&a,&b); long rb=rowbytes(m->kind,m->cols), sb=scalebytes(m->kind,m->cols);
  for(long r=a;r<b && *budget>0;r++){ const uint8_t*sc; const uint8_t*w=mrow(m,r,&sc);
    for(long o=0;o<rb;o+=64) _mm_prefetch((const char*)w+o,_MM_HINT_T1); if(sc) for(long o=0;o<sb;o+=64) _mm_prefetch((const char*)sc+o,_MM_HINT_T1); *budget-=rb+sb; } }
static long PFRB=0;   /* [BEAM-V12] router-only prefetch budget (BEAM_PFR, KB): pull this thread's router rows into L2 at the end of o_proj */
static void pf_router(const layer*y,int tid){ if(!PFRB) return; if(y->rt.w[0]){ long bud=PFRB; pf_mat(&y->rt,tid,&bud); return; } if(!y->rw16) return; long a,b; split(NE,tid,&a,&b);
  for(long e=a;e<b;e++) for(long o=0;o<2L*D;o+=64) _mm_prefetch((const char*)(y->rw16+e*D)+o,_MM_HINT_T1); }
static void pf_next_layer(int tid){ if(!PFB) return; long bud=PFB; if(CL+1<NLRUN){ layer*n=&LY[CL+1]; pf_mat(&n->q,tid,&bud); pf_mat(&n->k,tid,&bud); pf_mat(&n->v,tid,&bud); pf_mat(&n->g,tid,&bud); } else if(NLRUN==NL) pf_mat(&LMH,tid,&bud); }
/* [BEAM-V8] dynamic rows: the threads of a node take CH-row chunks of that node's part from a per-node counter
   (one counter per matrix slot of the step, reset before the step), so fast threads take more and nobody waits on a straggler. */
static int DYN=0, CH=8;
static inline int dyn_next(const mat*m,int slot,int tid,long*a,long*b,long*k){
  if(!DYN){ if(*k) return 0; *k=1; msplit(m,tid,a,b); return *a<*b; }
  int split=(NN>1 && m->np==NN); int s=split?TNODE[tid]:0; long lo=split?m->rb[s]:0, hi=split?m->rb[s+1]:m->rows;
  long c=atomic_fetch_add_explicit(&CUR[slot][s].v,CH,memory_order_relaxed); if(lo+c>=hi) return 0; *a=lo+c; *b=lo+c+CH<hi?lo+c+CH:hi; return 1; }
static void mrun2(const mat*m,int slot,int tid,const float*x,float*out){ long a,b,k=0; while(dyn_next(m,slot,tid,&a,&b,&k)){ for(long r=a;r<b;r++) out[r]=mdot(m,r,x); demote(out+a,(b-a)*4); } }
static void mrun(const mat*m,int tid,const float*x,float*out){ long a,b; msplit(m,tid,&a,&b); for(long r=a;r<b;r++) out[r]=mdot(m,r,x); demote(out+a,(b-a)*4); }
static void j_qkvg(int tid){ layer*y=&LY[CL]; const float*h=Hx(tid); mrun2(&y->q,0,tid,h,Q); mrun2(&y->k,1,tid,h,K); mrun2(&y->v,2,tid,h,V); mrun2(&y->g,3,tid,h,G);
  if(PFB){ long bud=PFB; pf_mat(&y->o,tid,&bud); } }
static void rope_vec(float*v){ for(int i=0;i<HD/2;i++){ float c=RCg[i], s=RSg[i], a=v[i], b=v[i+HD/2]; v[i]=a*c-b*s; v[i+HD/2]=b*c+a*s; } }
static void j_attn(int tid){ long a,b; split(NH,tid,&a,&b); int full=full_layer(CL); int p0=full?0:(CP-SWA+1>0?CP-SWA+1:0);
  static __thread float*sc; if(!sc) sc=malloc(4L*MAXP); const float sca=1.0f/sqrtf((float)HD); layer*y=&LY[CL];
  float qbuf[HD] __attribute__((aligned(64))), kcur[HD] __attribute__((aligned(64)));
  for(long h=a;h<b;h++){ int kv=h/(NH/NKV); const float*q=Q+h*HD; const float*vcur=V+kv*HD; float mx=-1e30f;
    if(INATT){ /* [BEAM-V11] this thread prepares its own head: q/k RMS norm, RoPE (sliding) or the NoPE query scale (full) */
      rmsnorm(qbuf,Q+h*HD,y->qn,HD); rmsnorm(kcur,K+kv*HD,y->kn,HD);
      if(full){ float qs=expf(0.1f*log1pf((CP+1)/2048.0f)); for(int i=0;i<HD;i++) qbuf[i]*=qs; } else { rope_vec(qbuf); rope_vec(kcur); }
      if(h%(NH/NKV)==0){ memcpy(KC+(((long)CL*MAXP+CP)*KVD)+kv*HD,kcur,4*HD); memcpy(VC+(((long)CL*MAXP+CP)*KVD)+kv*HD,vcur,4*HD); }
      q=qbuf; }
    for(int p=p0;p<=CP;p++){ const float*k=(INATT&&p==CP)?kcur:KC+(((long)CL*MAXP+p)*KVD)+kv*HD; float s=dot_f32(q,k,HD)*sca; sc[p]=s; if(s>mx) mx=s; }
    double sum=0; for(int p=p0;p<=CP;p++){ sc[p]=expf(sc[p]-mx); sum+=sc[p]; } float inv=1.0f/(float)sum;
    float o[HD]; memset(o,0,sizeof o);
    for(int p=p0;p<=CP;p++){ const float*v=(INATT&&p==CP)?vcur:VC+(((long)CL*MAXP+p)*KVD)+kv*HD; float w=sc[p]*inv; for(int i=0;i<HD;i++) o[i]+=w*v[i]; }
    float gb=LY[CL].gb[h]; for(int i=0;i<HD;i++){ float g=G[h*HD+i]+gb; ATT[h*HD+i]=o[i]/(1.0f+expf(-g)); } demote(ATT+h*HD,HD*4); } }
static void j_oproj(int tid){ layer*y=&LY[CL]; mrun2(&y->o,0,tid,ATT,A);
  if(dense_layer(CL)){ if(PFB){ long bud=PFB; pf_mat(&y->mg,tid,&bud); pf_mat(&y->mu,tid,&bud); } } else pf_router(y,tid); }
static int FUSE=1;
static void j_dense_gu(int tid){ layer*y=&LY[CL]; long a,b,k=0;   /* gate and up rows of a chunk on the same thread, activation right away */
  const float*h=Hx(tid); while(dyn_next(&y->mg,0,tid,&a,&b,&k)){ for(long r=a;r<b;r++){ float g=mdot(&y->mg,r,h), u=mdot(&y->mu,r,h); DH[r]=(g/(1.0f+expf(-g)))*u; } demote(DH+a,(b-a)*4); }
  if(PFB){ long bud=PFB; pf_mat(&y->md,tid,&bud); } }
static void j_dense_d(int tid){ layer*y=&LY[CL]; mrun2(&y->md,0,tid,DH,M); pf_next_layer(tid); }
static void j_router(int tid){ layer*y=&LY[CL]; if(y->rt.w[0]){ mrun2(&y->rt,0,tid,Hx(tid),ER); return; } long a,b; split(NE,tid,&a,&b); for(long e=a;e<b;e++) ER[e]=y->rw16?dot_bf16w(y->rw16+e*D,H,D):dot_f32(y->rw32+e*D,H,D); demote(ER+a,(b-a)*4); }
static void j_exp_gu(int tid){ layer*y=&LY[CL];
  const float*xe=XEx(tid), *xo=XOx(tid);
  for(int k=0;k<TOPK;k++){ const mat*mg=&y->ex[SEL[k]][0], *mu=&y->ex[SEL[k]][1]; long a,b,kk=0;
    while(dyn_next(mg,k,tid,&a,&b,&kk)){ for(long i=a;i<b;i++){ float g=fdot(mg,i,xe,xo), u=fdot(mu,i,xe,xo); float act=(g/(1.0f+expf(-g)))*u; if(i&1) EXO[k][i>>1]=act; else EXE[k][i>>1]=act; }
      demote(EXE[k]+(a>>1),((b-a)/2+1)*4); demote(EXO[k]+(a>>1),((b-a)/2+1)*4); } }
  if(PFB){ long bud=PFB; for(int k=0;k<TOPK;k++) pf_mat(&y->ex[SEL[k]][2],tid,&bud); } }
static void j_exp_act(int tid){ long a,b; split((long)TOPK*FFE,tid,&a,&b);
  for(long r=a;r<b;r++){ int k=r/FFE, i=r%FFE; float g=EG[k][i]; float act=(g/(1.0f+expf(-g)))*EU[k][i];
    if(i&1) EXO[k][i>>1]=act; else EXE[k][i>>1]=act; } }
static void j_exp_d(int tid){ layer*y=&LY[CL];
  if(!DYN){ /* [BEAM-V11] each thread owns the same rows of all 8 down matrices: weight, sum and scale them here */
    long a,b; msplit(&y->ex[SEL[0]][2],tid,&a,&b); float acc[D] __attribute__((aligned(64)));
    for(long r=a;r<b;r++) acc[r-a]=0;
    for(int k=0;k<TOPK;k++){ const mat*m=&y->ex[SEL[k]][2]; float w=SW[k]; for(long r=a;r<b;r++) acc[r-a]+=w*fdot(m,r,EXE[k],EXO[k]); }
    double ss=0; for(long r=a;r<b;r++){ float v=acc[r-a]*RSCALE; M[r]=v; ss+=(double)v*v; } demote(M+a,(b-a)*4);
    *(double*)&PSS_[tid]=ss; pf_next_layer(tid); return; }
  for(int k=0;k<TOPK;k++){ const mat*m=&y->ex[SEL[k]][2]; long a,b,kk=0; while(dyn_next(m,k,tid,&a,&b,&kk)){ for(long r=a;r<b;r++) ED[k][r]=fdot(m,r,EXE[k],EXO[k]); demote(ED[k]+a,(b-a)*4); } }
  pf_next_layer(tid); }
static void j_noop(int tid){ (void)tid; }
static void j_head(int tid){ mrun2(&LMH,0,tid,Hx(tid),L0); }

static void stats(const char*tag,int l,const float*v,int n){ double s=0,s2=0; for(int i=0;i<n;i++){ s+=v[i]; s2+=(double)v[i]*v[i]; }
  printf("S %s %d sum %.6e rms %.6e v0 %.6e v1 %.6e v2 %.6e v3 %.6e\n",tag,l,s,sqrt(s2/n),v[0],v[1],v[2],v[3]); }
static void route(layer*y){
  float sc[NE], ch[NE]; for(int e=0;e<NE;e++){ sc[e]=1.0f/(1.0f+expf(-ER[e])); ch[e]=sc[e]+y->rbias[e]; }
  float gs[NGRP]; int per=NE/NGRP; for(int g=0;g<NGRP;g++){ float a=-1e30f,b=-1e30f; for(int i=0;i<per;i++){ float v=ch[g*per+i]; if(v>a){ b=a; a=v; } else if(v>b) b=v; } gs[g]=a+b; }
  int gsel[NGRP]={0}; for(int t=0;t<TOPG;t++){ int bi=-1; for(int g=0;g<NGRP;g++) if(!gsel[g] && (bi<0||gs[g]>gs[bi])) bi=g; gsel[bi]=1; }
  int used[NE]={0}; for(int t=0;t<TOPK;t++){ int bi=-1; for(int e=0;e<NE;e++) if(gsel[e/per] && !used[e] && (bi<0||ch[e]>ch[bi])) bi=e; used[bi]=1; SEL[t]=bi; SW[t]=sc[bi]; }
  float s=0; for(int t=0;t<TOPK;t++) s+=SW[t]; for(int t=0;t<TOPK;t++) SW[t]/=(s+1e-20f); }
static int forward(int tok,int pos,int want_logits){
  CP=pos; const uint16_t*e=EMB+(long)tok*D; for(int i=0;i<D;i++) X[i]=bf2f(e[i]);
  float RC[HD/2], RS[HD/2]; for(int i=0;i<HD/2;i++){ float ang=pos*INVF[i]; RC[i]=cosf(ang); RS[i]=sinf(ang); RCg[i]=RC[i]; RSg[i]=RS[i]; }
  const int needxb=!USE_Q8;
  int dump=getenv("BEAM_DUMP")!=0;
  for(int l=0;l<NLRUN;l++){ CL=l; layer*y=&LY[l]; double t0=now();
    rmsnorm(H,X,y->in_n,D); demote(H,D*4); publish_H(0); if(needxb) x_to_bf16(H,D); run(j_qkvg);
    if(!INATT){ for(int h=0;h<NH;h++) rmsnorm(Q+h*HD,Q+h*HD,y->qn,HD); for(int h=0;h<NKV;h++) rmsnorm(K+h*HD,K+h*HD,y->kn,HD);
    if(full_layer(l)){ float qs=expf(0.1f*log1pf((pos+1)/2048.0f)); for(int i=0;i<QD;i++) Q[i]*=qs; }
    else { for(int i=0;i<HD/2;i++){ float c=RC[i], s=RS[i];
        for(int h=0;h<NH;h++){ float*q=Q+h*HD; float a=q[i], b=q[i+HD/2]; q[i]=a*c-b*s; q[i+HD/2]=b*c+a*s; }
        for(int h=0;h<NKV;h++){ float*k=K+h*HD; float a=k[i], b=k[i+HD/2]; k[i]=a*c-b*s; k[i+HD/2]=b*c+a*s; } } }
    memcpy(KC+((long)l*MAXP+pos)*KVD,K,4*KVD); memcpy(VC+((long)l*MAXP+pos)*KVD,V,4*KVD);
    demote(Q,QD*4); demote(KC+((long)l*MAXP+pos)*KVD,KVD*4); demote(VC+((long)l*MAXP+pos)*KVD,KVD*4); }
    run(j_attn); if(needxb) x_to_bf16(ATT,QD); run(j_oproj);
    rmsnorm(A,A,y->pa_n,D); { float ia=2.0f*(l+1); float hs=1.0f/sqrtf(ia), rs=sqrtf((ia-1)/ia); for(int i=0;i<D;i++) X[i]=A[i]*hs+X[i]*rs; }
    TATT+=now()-t0; t0=now();
    rmsnorm(H,X,y->pf_n,D); demote(H,D*4);
    if(dense_layer(l)){ publish_H(0); if(needxb) x_to_bf16(H,D); run(j_dense_gu); if(!FUSE) for(int i=0;i<FFD;i++){ float g=DH[i]; DH[i]=(g/(1.0f+expf(-g)))*DU[i]; } if(needxb) x_to_bf16(DH,FFD); run(j_dense_d); TDENSE+=now()-t0; }
    else { for(int i=0;i<D/2;i++){ HXE[i]=H[2*i]; HXO[i]=H[2*i+1]; } publish_H(1); run(j_router); route(y);
      if(dump && want_logits){ printf("E %d",l); for(int k=0;k<TOPK;k++) printf(" %d",SEL[k]); for(int k=0;k<TOPK;k++) printf(" %.4f",SW[k]); printf("\n"); }
      demote(HXE,D*2); demote(HXO,D*2);
      run(j_exp_gu); if(!FUSE) run(j_exp_act); run(j_exp_d);
      if(!DYN){ double ss=0; for(int t=0;t<NT;t++) ss+=*(double*)&PSS_[t]; __m512 rv=_mm512_set1_ps(1.0f/sqrtf((float)(ss/D)+EPS)); float im=2.0f*(l+1)+1; float hs=1.0f/sqrtf(im), rs=sqrtf((im-1)/im);
        __m512 vh=_mm512_set1_ps(hs), vr=_mm512_set1_ps(rs);
        for(int i=0;i<D;i+=16){ __m512 m=_mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(M+i),rv),_mm512_loadu_ps(y->pff_n+i)); _mm512_storeu_ps(X+i,_mm512_fmadd_ps(m,vh,_mm512_mul_ps(_mm512_loadu_ps(X+i),vr))); }
        TMOE+=now()-t0; if(dump && want_logits) stats("x",l,X,D); continue; }
      for(int i=0;i<D;i+=16){ __m512 s=_mm512_setzero_ps(); for(int k=0;k<TOPK;k++) s=_mm512_fmadd_ps(_mm512_set1_ps(SW[k]),_mm512_loadu_ps(ED[k]+i),s); _mm512_storeu_ps(M+i,_mm512_mul_ps(s,_mm512_set1_ps(RSCALE))); } TMOE+=now()-t0; }
    rmsnorm(M,M,y->pff_n,D); { float im=2.0f*(l+1)+1; float hs=1.0f/sqrtf(im), rs=sqrtf((im-1)/im); for(int i=0;i<D;i++) X[i]=M[i]*hs+X[i]*rs; }
    if(dump && want_logits) stats("x",l,X,D);
  }
  if(NLRUN<NL) return -1;
  if(!want_logits) return -1;
  double t0=now(); rmsnorm(H,X,NORM,D); demote(H,D*4); publish_H(0); if(needxb) x_to_bf16(H,D); run(j_head); THEAD+=now()-t0;
  int best=0; for(int i=1;i<VOCAB;i++) if(L0[i]>L0[best]) best=i;
  return best; }
/* ======================================================================================================
   [BEAM-SPEC-V1] batched forward: up to NB tokens per pass, each weight row read once for all of them.
   Used for prompt prefill (chunks of NB) and for draft verification (the model's next token + up to NB-1
   guesses copied from earlier text). Requires the int8 path (BEAM_Q8=1). Each token's arithmetic is the
   same whatever the batch size, so draft verification gives exactly the same tokens as one-at-a-time.
   ====================================================================================================== */
#define NB 8
static int BN, BPOS, BWANT;
static float BX[NB][D], BH[NB][D], BQ[NB][QD], BK[NB][KVD], BV[NB][KVD], BG[NB][QD], BATT[NB][QD], BA[NB][D], BM[NB][D], BER[NB][NE];
static float BXE[NB][D/2], BXO[NB][D/2], BDH[NB][FFD], BEXE[NB][TOPK][FFE/2], BEXO[NB][TOPK][FFE/2], BL[NB][VOCAB];
static float BRC[NB][HD/2], BRS[NB][HD/2];
static int BSEL[NB][TOPK]; static float BSW[NB][TOPK];
static int UE[NE], UN, UNT[NE], UT[NE][NB], UK[NE][NB];       /* union of the experts the batch's tokens chose */
static double PSSB[512][NB];
static long UNION_SUM, UNION_LAYERS;
/* multi-vector kernels: one pass over a weight row, N dot products (N specialised at compile time) */
static inline __attribute__((always_inline)) void q8_multi(const int8_t*w,const float*sc,const float*const*xs,const int N,int cols,float*out){
  __m512 acc[NB]; for(int t=0;t<N;t++) acc[t]=_mm512_setzero_ps();
  for(int g=0;g<cols;g+=QG){ __m512 p[NB]; for(int t=0;t<N;t++) p[t]=_mm512_setzero_ps();
    for(int i=0;i<QG;i+=16){ __m512 wv=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w+g+i))));
      for(int t=0;t<N;t++) p[t]=_mm512_fmadd_ps(wv,_mm512_loadu_ps(xs[t]+g+i),p[t]); }
    __m512 s=_mm512_set1_ps(sc[g/QG]); for(int t=0;t<N;t++) acc[t]=_mm512_fmadd_ps(p[t],s,acc[t]); }
  for(int t=0;t<N;t++) out[t]=_mm512_reduce_add_ps(acc[t]); }
static inline __attribute__((always_inline)) void bf_multi(const uint16_t*w,const float*const*xs,const int N,int cols,float*out){
  __m512 acc[NB]; for(int t=0;t<N;t++) acc[t]=_mm512_setzero_ps();
  for(int i=0;i<cols;i+=16){ __m512 wv=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w+i))),16));
    for(int t=0;t<N;t++) acc[t]=_mm512_fmadd_ps(wv,_mm512_loadu_ps(xs[t]+i),acc[t]); }
  for(int t=0;t<N;t++) out[t]=_mm512_reduce_add_ps(acc[t]); }
static inline __attribute__((always_inline)) void f4_multi(const uint8_t*c,const uint8_t*s8,const float*const*xe,const float*const*xo,const int N,int cols,float s2,float*out){
  const __m512 lut=_mm512_loadu_ps(E2M1); const __m512i m15=_mm512_set1_epi32(15); __m512 acc[NB]; for(int t=0;t<N;t++) acc[t]=_mm512_setzero_ps();
  for(int b=0;b<cols;b+=32){ __m512i e=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(c+b/2)));
    __m512 s=_mm512_mask_blend_ps(0xFF00,_mm512_set1_ps(F8[s8[b/16]]),_mm512_set1_ps(F8[s8[b/16+1]]));
    __m512 lo=_mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(e,m15),lut),s), hi=_mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(e,4),lut),s);
    for(int t=0;t<N;t++) acc[t]=_mm512_fmadd_ps(hi,_mm512_loadu_ps(xo[t]+b/2),_mm512_fmadd_ps(lo,_mm512_loadu_ps(xe[t]+b/2),acc[t])); }
  for(int t=0;t<N;t++) out[t]=_mm512_reduce_add_ps(acc[t])*s2; }
static inline __attribute__((always_inline)) void f32_multi(const float*w,const float*const*xs,const int N,int cols,float*out){
  __m512 acc[NB]; for(int t=0;t<N;t++) acc[t]=_mm512_setzero_ps();
  for(int i=0;i<cols;i+=16){ __m512 wv=_mm512_loadu_ps(w+i); for(int t=0;t<N;t++) acc[t]=_mm512_fmadd_ps(wv,_mm512_loadu_ps(xs[t]+i),acc[t]); }
  for(int t=0;t<N;t++) out[t]=_mm512_reduce_add_ps(acc[t]); }
#define NSW(F,...) switch(N){ case 1: F(__VA_ARGS__,1,cols,out); break; case 2: F(__VA_ARGS__,2,cols,out); break; case 3: F(__VA_ARGS__,3,cols,out); break; case 4: F(__VA_ARGS__,4,cols,out); break; \
  case 5: F(__VA_ARGS__,5,cols,out); break; case 6: F(__VA_ARGS__,6,cols,out); break; case 7: F(__VA_ARGS__,7,cols,out); break; default: F(__VA_ARGS__,8,cols,out); }
static void q8_n(const int8_t*w,const float*sc,const float*const*xs,int N,int cols,float*out){ NSW(q8_multi,w,sc,xs) }
static void bf_n(const uint16_t*w,const float*const*xs,int N,int cols,float*out){ NSW(bf_multi,w,xs) }
static void f32_n(const float*w,const float*const*xs,int N,int cols,float*out){ NSW(f32_multi,w,xs) }
static void f4_n(const uint8_t*c,const uint8_t*s8,const float*const*xe,const float*const*xo,int N,int cols,float s2,float*out){
  switch(N){ case 1: f4_multi(c,s8,xe,xo,1,cols,s2,out); break; case 2: f4_multi(c,s8,xe,xo,2,cols,s2,out); break; case 3: f4_multi(c,s8,xe,xo,3,cols,s2,out); break; case 4: f4_multi(c,s8,xe,xo,4,cols,s2,out); break;
    case 5: f4_multi(c,s8,xe,xo,5,cols,s2,out); break; case 6: f4_multi(c,s8,xe,xo,6,cols,s2,out); break; case 7: f4_multi(c,s8,xe,xo,7,cols,s2,out); break; default: f4_multi(c,s8,xe,xo,8,cols,s2,out); } }
/* dense rows of m times BN inputs (int8 or exact-BF16 rows) */
static void mrun_b(const mat*m,int tid,const float*const*xs,float*out0,long ostride){ long a,b; msplit(m,tid,&a,&b); float o[NB];
  for(long r=a;r<b;r++){ const uint8_t*sc; const uint8_t*w=mrow(m,r,&sc);
    if(m->kind==K_Q8) q8_n((const int8_t*)w,(const float*)sc,xs,BN,m->cols,o); else if(m->kind==K_BF16F) bf_n((const uint16_t*)w,xs,BN,m->cols,o); else if(m->kind==K_F32) f32_n((const float*)w,xs,BN,m->cols,o); else die("batched path needs int8 / exact-BF16 rows (BEAM_Q8=1)");
    for(int t=0;t<BN;t++) out0[t*ostride+r]=o[t]; } }
static const float* BHP[NB]; static const float* BATTP[NB]; static const float* BDHP[NB];
static void jb_qkvg(int tid){ layer*y=&LY[CL]; mrun_b(&y->q,tid,BHP,&BQ[0][0],QD); mrun_b(&y->k,tid,BHP,&BK[0][0],KVD); mrun_b(&y->v,tid,BHP,&BV[0][0],KVD); mrun_b(&y->g,tid,BHP,&BG[0][0],QD); }
static void rope_tok(float*v,int t){ for(int i=0;i<HD/2;i++){ float c=BRC[t][i], s=BRS[t][i], a=v[i], b=v[i+HD/2]; v[i]=a*c-b*s; v[i+HD/2]=b*c+a*s; } }
static void jb_kprep(int tid){ long a,b; split((long)BN*NKV,tid,&a,&b); layer*y=&LY[CL]; int full=full_layer(CL);   /* K norm + RoPE, K/V into the cache for every batch position */
  for(long it=a;it<b;it++){ int t=it/NKV, kv=it%NKV; float k[HD] __attribute__((aligned(64))); rmsnorm(k,BK[t]+kv*HD,y->kn,HD); if(!full) rope_tok(k,t);
    memcpy(KC+(((long)CL*MAXP+BPOS+t)*KVD)+kv*HD,k,4*HD); memcpy(VC+(((long)CL*MAXP+BPOS+t)*KVD)+kv*HD,BV[t]+kv*HD,4*HD); } }
static void jb_attn(int tid){ long a,b; split((long)BN*NH,tid,&a,&b); layer*y=&LY[CL]; int full=full_layer(CL); const float sca=1.0f/sqrtf((float)HD);
  static __thread float*sc; if(!sc) sc=malloc(4L*MAXP);
  for(long it=a;it<b;it++){ int t=it/NH, h=it%NH, kv=h/(NH/NKV), pos=BPOS+t, p0=full?0:(pos-SWA+1>0?pos-SWA+1:0);
    float q[HD] __attribute__((aligned(64))); rmsnorm(q,BQ[t]+h*HD,y->qn,HD);
    if(full){ float qs=expf(0.1f*log1pf((pos+1)/2048.0f)); for(int i=0;i<HD;i++) q[i]*=qs; } else rope_tok(q,t);
    float mx=-1e30f; for(int p=p0;p<=pos;p++){ float s=dot_f32(q,KC+(((long)CL*MAXP+p)*KVD)+kv*HD,HD)*sca; sc[p]=s; if(s>mx) mx=s; }
    double sum=0; for(int p=p0;p<=pos;p++){ sc[p]=expf(sc[p]-mx); sum+=sc[p]; } float inv=1.0f/(float)sum; float o[HD]; memset(o,0,sizeof o);
    for(int p=p0;p<=pos;p++){ const float*v=VC+(((long)CL*MAXP+p)*KVD)+kv*HD; float w=sc[p]*inv; for(int i=0;i<HD;i++) o[i]+=w*v[i]; }
    float gb=y->gb[h]; for(int i=0;i<HD;i++){ float g=BG[t][h*HD+i]+gb; BATT[t][h*HD+i]=o[i]/(1.0f+expf(-g)); } } }
static void jb_oproj(int tid){ layer*y=&LY[CL]; mrun_b(&y->o,tid,BATTP,&BA[0][0],D); }
static void jb_router(int tid){ layer*y=&LY[CL]; mrun_b(&y->rt,tid,BHP,&BER[0][0],NE); }
static void jb_dense_gu(int tid){ layer*y=&LY[CL]; long a,b; msplit(&y->mg,tid,&a,&b); float g[NB],u[NB];
  for(long r=a;r<b;r++){ const uint8_t*s1; const uint8_t*w1=mrow(&y->mg,r,&s1); const uint8_t*s2; const uint8_t*w2=mrow(&y->mu,r,&s2);
    q8_n((const int8_t*)w1,(const float*)s1,BHP,BN,D,g); q8_n((const int8_t*)w2,(const float*)s2,BHP,BN,D,u);
    for(int t=0;t<BN;t++) BDH[t][r]=(g[t]/(1.0f+expf(-g[t])))*u[t]; } }
static void jb_dense_d(int tid){ layer*y=&LY[CL]; mrun_b(&y->md,tid,BDHP,&BM[0][0],D); }
static void jb_exp_gu(int tid){ layer*y=&LY[CL];
  for(int u=0;u<UN;u++){ const mat*mg=&y->ex[UE[u]][0], *mu=&y->ex[UE[u]][1]; int m=UNT[u]; const float*xe[NB], *xo[NB];
    for(int j=0;j<m;j++){ xe[j]=BXE[UT[u][j]]; xo[j]=BXO[UT[u][j]]; }
    long a,b; msplit(mg,tid,&a,&b); float g[NB], uu[NB];
    for(long i=a;i<b;i++){ const uint8_t*s1; const uint8_t*w1=mrow(mg,i,&s1); const uint8_t*s2; const uint8_t*w2=mrow(mu,i,&s2);
      f4_n(w1,s1,xe,xo,m,D,mg->s2,g); f4_n(w2,s2,xe,xo,m,D,mu->s2,uu);
      for(int j=0;j<m;j++){ int t=UT[u][j], k=UK[u][j]; float act=(g[j]/(1.0f+expf(-g[j])))*uu[j]; if(i&1) BEXO[t][k][i>>1]=act; else BEXE[t][k][i>>1]=act; } } } }
static void jb_exp_d(int tid){ layer*y=&LY[CL]; long a,b; msplit(&y->ex[UE[0]][2],tid,&a,&b); long nr=b-a;
  float*acc=calloc((size_t)NB*(nr>0?nr:1),4); float d[NB];
  for(int u=0;u<UN;u++){ const mat*m=&y->ex[UE[u]][2]; int mm=UNT[u]; const float*xe[NB], *xo[NB]; float w[NB]; int tt[NB];
    for(int j=0;j<mm;j++){ int t=UT[u][j], k=UK[u][j]; xe[j]=BEXE[t][k]; xo[j]=BEXO[t][k]; w[j]=BSW[t][k]; tt[j]=t; }
    for(long r=a;r<b;r++){ const uint8_t*sc; const uint8_t*wr=mrow(m,r,&sc); f4_n(wr,sc,xe,xo,mm,FFE,m->s2,d); for(int j=0;j<mm;j++) acc[tt[j]*nr+(r-a)]+=w[j]*d[j]; } }
  for(int t=0;t<BN;t++){ double ss=0; for(long r=a;r<b;r++){ float v=acc[t*nr+(r-a)]*RSCALE; BM[t][r]=v; ss+=(double)v*v; } PSSB[tid][t]=ss; }
  free(acc); }
static void jb_head(int tid){ mrun_b(&LMH,tid,BHP,&BL[0][0],VOCAB); }
static void route_b(layer*y,const float*er,int*sel,float*swo){
  float sc[NE], ch[NE]; for(int e=0;e<NE;e++){ sc[e]=1.0f/(1.0f+expf(-er[e])); ch[e]=sc[e]+y->rbias[e]; }
  float gs[NGRP]; int per=NE/NGRP; for(int g=0;g<NGRP;g++){ float a=-1e30f,b=-1e30f; for(int i=0;i<per;i++){ float v=ch[g*per+i]; if(v>a){ b=a; a=v; } else if(v>b) b=v; } gs[g]=a+b; }
  int gsel[NGRP]={0}; for(int t=0;t<TOPG;t++){ int bi=-1; for(int g=0;g<NGRP;g++) if(!gsel[g] && (bi<0||gs[g]>gs[bi])) bi=g; gsel[bi]=1; }
  int used[NE]={0}; for(int t=0;t<TOPK;t++){ int bi=-1; for(int e=0;e<NE;e++) if(gsel[e/per] && !used[e] && (bi<0||ch[e]>ch[bi])) bi=e; used[bi]=1; sel[t]=bi; swo[t]=sc[bi]; }
  float s=0; for(int t=0;t<TOPK;t++) s+=swo[t]; for(int t=0;t<TOPK;t++) swo[t]/=(s+1e-20f); }
static void resid(float*x,const float*m,const float*w,double ss,int l,int second){   /* x = norm(m)*w * 1/sqrt(i) + x*sqrt((i-1)/i) */
  float r=1.0f/sqrtf((float)(ss/D)+EPS); float i=2.0f*(l+1)+(second?1:0); float hs=1.0f/sqrtf(i), rs=sqrtf((i-1)/i);
  for(int j=0;j<D;j++) x[j]=m[j]*r*w[j]*hs+x[j]*rs; }
static double sumsq(const float*v,int n){ double s=0; for(int i=0;i<n;i++) s+=(double)v[i]*v[i]; return s; }
static void forward_batch(const int*toks,int n,int pos,int want){
  BN=n; BPOS=pos; BWANT=want; int dump=getenv("BEAM_DUMP")!=0;
  for(int t=0;t<n;t++){ const uint16_t*e=EMB+(long)toks[t]*D; for(int i=0;i<D;i++) BX[t][i]=bf2f(e[i]); BHP[t]=BH[t]; BATTP[t]=BATT[t]; BDHP[t]=BDH[t];
    for(int i=0;i<HD/2;i++){ float ang=(pos+t)*INVF[i]; BRC[t][i]=cosf(ang); BRS[t][i]=sinf(ang); } }
  for(int l=0;l<NLRUN;l++){ CL=l; layer*y=&LY[l];
    for(int t=0;t<n;t++) rmsnorm(BH[t],BX[t],y->in_n,D);
    runp(jb_qkvg,16); runp(jb_kprep,17); runp(jb_attn,18); runp(jb_oproj,19);
    for(int t=0;t<n;t++) resid(BX[t],BA[t],y->pa_n,sumsq(BA[t],D),l,0);
    for(int t=0;t<n;t++) rmsnorm(BH[t],BX[t],y->pf_n,D);
    if(dense_layer(l)){ runp(jb_dense_gu,20); runp(jb_dense_d,21); for(int t=0;t<n;t++) resid(BX[t],BM[t],y->pff_n,sumsq(BM[t],D),l,1); }
    else { runp(jb_router,22);
      static int UIDX[NE]; for(int e=0;e<NE;e++) UIDX[e]=-1; UN=0;
      for(int t=0;t<n;t++){ route_b(y,BER[t],BSEL[t],BSW[t]); for(int i=0;i<D/2;i++){ BXE[t][i]=BH[t][2*i]; BXO[t][i]=BH[t][2*i+1]; }
        for(int k=0;k<TOPK;k++){ int e=BSEL[t][k]; int u=UIDX[e]; if(u<0){ u=UIDX[e]=UN++; UE[u]=e; UNT[u]=0; } UT[u][UNT[u]]=t; UK[u][UNT[u]]=k; UNT[u]++; } }
      UNION_SUM+=UN; UNION_LAYERS++;
      if(dump && want) { int t=n-1; printf("E %d",l); for(int k=0;k<TOPK;k++) printf(" %d",BSEL[t][k]); for(int k=0;k<TOPK;k++) printf(" %.4f",BSW[t][k]); printf("\n"); }
      runp(jb_exp_gu,23); runp(jb_exp_d,24);
      for(int t=0;t<n;t++){ double ss=0; for(int th=0;th<NT;th++) ss+=PSSB[th][t]; resid(BX[t],BM[t],y->pff_n,ss,l,1); } }
    if(dump && want) stats("x",l,BX[n-1],D); }
  if(NLRUN<NL || !want) return;
  for(int t=0;t<n;t++) rmsnorm(BH[t],BX[t],NORM,D);
  runp(jb_head,25); }
static int argmax_b(int t){ int best=0; for(int i=1;i<VOCAB;i++) if(BL[t][i]>BL[t][best]) best=i; return best; }
/* copy draft: the most recent earlier place where the last g tokens (g = 3, 2, 1) occurred; propose what followed */
static int MING=1;
static int draft(const int*h,int L,int K,int*out){ for(int g=3;g>=MING;g--){ if(L<g+1) continue;
    for(int j=L-g-1;j>=0;j--){ int ok=1; for(int i=0;i<g;i++) if(h[j+i]!=h[L-g+i]){ ok=0; break; } if(!ok) continue;
      int n=0; for(int i=j+g;i<L && n<K;i++) out[n++]=h[i]; if(n>0) return n; } } return 0; }

static void topk_print(int k){ int idx[16]; float val[16]; int n=0; for(int i=0;i<VOCAB;i++){ float v=tanhf(L0[i]/SOFTCAP)*SOFTCAP; if(n<k||v>val[n-1]){ int j=n<k?n++:k-1; while(j>0&&val[j-1]<v){ val[j]=val[j-1]; idx[j]=idx[j-1]; j--; } val[j]=v; idx[j]=i; } }
  printf("TOP"); for(int j=0;j<n;j++) printf(" %d:%.4f",idx[j],val[j]); printf("\n"); }

int main(int c,char**v){
  setvbuf(stdout,0,_IONBF,0);
  if(c<4){ fprintf(stderr,"usage: engine_beam DIR NT NGEN tok...\n"); return 1; }
  init_luts(); NT=atoi(v[2]); int ngen=atoi(v[3]); if(NT<1) NT=1;
  if(getenv("BEAM_MAXP")) MAXP=atoi(getenv("BEAM_MAXP")); if(getenv("BEAM_LAYERS")) NLRUN=atoi(getenv("BEAM_LAYERS"));
  USE_ASM=getenv("BEAM_ASM")&&atoi(getenv("BEAM_ASM")); USE_Q8=getenv("BEAM_Q8")&&atoi(getenv("BEAM_Q8")); USE_NUMA=getenv("BEAM_NUMA")&&atoi(getenv("BEAM_NUMA"));
  if(NT>512) NT=512;
  FLATBAR=getenv("BEAM_FLATBAR")&&atoi(getenv("BEAM_FLATBAR")); FUSE=1; PROF=getenv("BEAM_PROF")?atoi(getenv("BEAM_PROF")):0;
  { double t=now(); uint64_t c=__rdtsc(); while(now()-t<0.05); TSC_NS=(now()-t)*1e9/(double)(__rdtsc()-c); }
  if(getenv("BEAM_RTR16")) RTR16=atoi(getenv("BEAM_RTR16")); if(getenv("BEAM_PF")) PFB=atol(getenv("BEAM_PF"))<<10; if(getenv("BEAM_DEMOTE")) DEMOTE=atoi(getenv("BEAM_DEMOTE")); if(getenv("BEAM_DYN")) DYN=atoi(getenv("BEAM_DYN")); if(getenv("BEAM_HOTSPIN")) HOTSPIN=atoi(getenv("BEAM_HOTSPIN")); if(getenv("BEAM_INATT")) INATT=atoi(getenv("BEAM_INATT")); if(getenv("BEAM_PFR")) PFRB=atol(getenv("BEAM_PFR"))<<10; if(getenv("BEAM_CH")) CH=atoi(getenv("BEAM_CH"));
  fprintf(stderr,"engine_beam v16: threads %d, int8 %s, asm %s, per-node %s\n",NT,USE_Q8?"on":"off",USE_ASM?"on":"off",USE_NUMA?"on":"off");
  setup_nodes(USE_NUMA);
  pthread_t th[512]; for(int t=1;t<NT;t++) pthread_create(&th[t],0,worker,(void*)(long)t);
  pin_self(0);
  if(getenv("BEAM_BARTEST")){ int n=20000; double t=now(); for(int i=0;i<n;i++) runp(j_noop,15); printf("empty step: %.2f us (%d threads, %s barrier)\n",(now()-t)/n*1e6,NT,FLATBAR?"flat":"two-level"); return 0; }
  if(getenv("BEAM_REPL")) USE_REPL=atoi(getenv("BEAM_REPL")); if(!USE_NUMA) USE_REPL=0; if(USE_REPL) run(j_reptouch);
  load_dir(v[1]); double tb=now(); bind(); fprintf(stderr,"bound %d layers in %.1fs\n",NLRUN,now()-tb);
  relocate_all();
  int np=c-4; int*toks=malloc(sizeof(int)*(np+ngen+1)); for(int i=0;i<np;i++) toks[i]=atoi(v[4+i]);
  if(np<1) die("give at least one prompt token");
  int SPEC=getenv("BEAM_SPEC")?atoi(getenv("BEAM_SPEC")):-1; if(SPEC>NB-1) SPEC=NB-1;
  if(SPEC>=0){ if(!USE_Q8) die("BEAM_SPEC needs BEAM_Q8=1");
    /* [BEAM-NOTES-V1] frozen notes prefix: BEAM_KVLOAD=file restores the attention cache (K and V, every layer) for the
       first P prompt tokens (checked token by token against the prompt), so a notes block is read once, not per question.
       BEAM_KVSAVE=file with BEAM_KVLEN=P writes that cache after the prompt has been read. Exact: the prefix tokens and
       their positions are the same, so their K/V are the same. */
    double t0=now(); int pos=0, start=0;
    if(getenv("BEAM_KVLOAD")){ FILE*f=fopen(getenv("BEAM_KVLOAD"),"rb"); if(!f) die("cannot open BEAM_KVLOAD");
      int hd[4]; if(fread(hd,4,4,f)!=4||hd[0]!=0x4B564231||hd[2]!=NLRUN||hd[3]!=KVD) die("bad KV file"); int P=hd[1];
      if(P>=np) die("prompt must be longer than the saved prefix"); if(P>MAXP) die("prefix longer than BEAM_MAXP");
      int*pt=malloc(4L*P); if(fread(pt,4,P,f)!=(size_t)P) die("short KV file"); for(int i=0;i<P;i++) if(pt[i]!=toks[i]) die("prompt does not start with the saved prefix");
      for(int l=0;l<NLRUN;l++){ if(fread(KC+(long)l*MAXP*KVD,4,(size_t)P*KVD,f)!=(size_t)P*KVD||fread(VC+(long)l*MAXP*KVD,4,(size_t)P*KVD,f)!=(size_t)P*KVD) die("short KV file"); }
      fclose(f); free(pt); start=pos=P; fprintf(stderr,"loaded notes cache: %d tokens in %.2fs\n",P,now()-t0); }
    for(int i=start;i<np;i+=NB){ int n=np-i<NB?np-i:NB; forward_batch(toks+i,n,pos,i+n==np); pos+=n; }
    if(getenv("BEAM_KVSAVE")){ int P=getenv("BEAM_KVLEN")?atoi(getenv("BEAM_KVLEN")):np; if(P>np) P=np; FILE*f=fopen(getenv("BEAM_KVSAVE"),"wb"); if(!f) die("cannot write BEAM_KVSAVE");
      int hd[4]={0x4B564231,P,NLRUN,KVD}; fwrite(hd,4,4,f); fwrite(toks,4,P,f);
      for(int l=0;l<NLRUN;l++){ fwrite(KC+(long)l*MAXP*KVD,4,(size_t)P*KVD,f); fwrite(VC+(long)l*MAXP*KVD,4,(size_t)P*KVD,f); }
      fclose(f); fprintf(stderr,"saved notes cache: %d tokens\n",P); }
    double tp=now()-t0; if(NLRUN<NL){ printf("done: %d prompt tokens (batched) through %d layers in %.2fs\n",np,NLRUN,tp); return 0; }
    int last=(np-1)%NB; memcpy(L0,BL[last],sizeof(float)*VOCAB); topk_print(10); int y=argmax_b(last);
    printf("prompt %d tokens (%d new) in %.2fs (%.2f t/s, batched %d)\nT %d\n",np,np-start,tp,(np-start)/tp,NB,y);
    int*hist=malloc(sizeof(int)*(np+ngen+NB+8)); memcpy(hist,toks,sizeof(int)*np); int L=np; hist[L++]=y;
    memset(PT,0,sizeof PT); memset(PCN,0,sizeof PCN); UNION_SUM=UNION_LAYERS=0;
    double tg=now(); int ng=0, passes=0, drafted=0, accepted=0;
    /* [BEAM-V16] BEAM_TMAX=seconds: if still thinking (no final channel yet) when the time is up, close the thought for it
       ("<|end|><|start|>assistant<|channel|>final<|message|>") so it answers from what it has; BEAM_ANS = tokens left for that answer */
    double TMAX=getenv("BEAM_TMAX")?atof(getenv("BEAM_TMAX")):0; int ANS=getenv("BEAM_ANS")?atoi(getenv("BEAM_ANS")):2500, answering=0, forced=0;
    static const int FORCE[6]={151670,151669,77091,151672,11822,151671};
    /* [BEAM-SPEC-V2] adaptive: guesses only on a match of >= MING tokens; the guess length grows by one after a fully
       accepted pass and drops to 1 after a pass with nothing accepted. Stops at the end-of-answer tokens. */
    if(getenv("BEAM_MING")) MING=atoi(getenv("BEAM_MING")); int kcur=SPEC, adapt=getenv("BEAM_ADAPT")?atoi(getenv("BEAM_ADAPT")):1, eos=0;
    while(ng<ngen-1 && pos+NB<MAXP && !eos){
      if(TMAX>0 && !answering && now()-tg>TMAX){
        int b[7]; b[0]=y; for(int i=0;i<6;i++) b[1+i]=FORCE[i]; forward_batch(b,7,pos,1); passes++; pos+=7;
        for(int i=0;i<6;i++){ printf("T %d\n",FORCE[i]); hist[L++]=FORCE[i]; ng++; }
        y=argmax_b(6); printf("T %d\n",y); hist[L++]=y; ng++; answering=1; forced=1; if(ngen-ng>ANS) ngen=ng+ANS; if(y==151674||y==151675) eos=1;
        printf("FORCED thought closed after %.0fs\n",now()-tg); fflush(stdout); continue; }
      int d[NB]; int kd=SPEC?draft(hist,L,adapt?kcur:SPEC,d):0; int b[NB]; b[0]=y; for(int i=0;i<kd;i++) b[1+i]=d[i];
      forward_batch(b,1+kd,pos,1); passes++; drafted+=kd;
      int acc=0; while(acc<kd && argmax_b(acc)==d[acc]) acc++;
      for(int i=0;i<acc && ng<ngen-1;i++){ printf("T %d\n",d[i]); hist[L++]=d[i]; ng++; if(d[i]==11822 && hist[L-2]==151672) answering=1; if(d[i]==151674||d[i]==151675){ eos=1; acc=i+1; break; } }
      accepted+=acc; pos+=1+acc; if(ng>=ngen-1||eos) break;
      if(kd){ if(acc==kd && kcur<SPEC) kcur++; else if(acc==0) kcur=1; }
      y=argmax_b(acc); printf("T %d\n",y); hist[L++]=y; ng++; if(y==11822 && hist[L-2]==151672) answering=1; if(y==151674||y==151675) eos=1; }
    double tw=now()-tg; if(forced) printf("(the thought was closed by the time limit)\n");
    printf("gen %d tokens in %.2fs (%.2f t/s) | %d passes, %.2f tokens/pass, drafts %d accepted %d (%.0f%%), experts per MoE layer %.1f (one token: 8)\n",
      ng,tw,ng/tw,passes,(double)ng/passes,drafted,accepted,drafted?100.0*accepted/drafted:0,UNION_LAYERS?(double)UNION_SUM/UNION_LAYERS:0);
    if(PROF){ printf("PROF per pass (us):"); for(int i=16;i<32;i++) if(PCN[i]) printf(" %s %.0f",PNAME[i],PT[i]/passes*1e6); printf("\n"); }
    atomic_store(&QUIT,1); atomic_fetch_add(&JOBGEN.v,1); return 0; }
  double t0=now(); int y=-1;
  for(int i=0;i<np;i++) y=forward(toks[i],i,i==np-1);
  double tp=now()-t0;
  if(NLRUN<NL){ printf("done: %d prompt tokens through %d layers in %.2fs\n",np,NLRUN,tp); return 0; }
  topk_print(10);
  printf("prompt %d tokens in %.2fs (%.2f t/s)\nT %d\n",np,tp,np/tp,y);
  TMOE=TATT=TDENSE=THEAD=0; memset(PT,0,sizeof PT); memset(PCN,0,sizeof PCN); memset(SD,0,sizeof SD); memset(SFA,0,sizeof SFA); memset(SFM,0,sizeof SFM); memset(SFMIN,0,sizeof SFMIN); double tg=now(); int pos=np; int ng=0;
  for(int g=1;g<ngen && pos<MAXP;g++){ y=forward(y,pos++,1); printf("T %d\n",y); ng++; }
  if(getenv("BEAM_RBENCH")){ /* [BEAM-V11] router step alone, repeated on layer 3: warm cost vs the in-model cost */
    CL=3; int n=2000; double t=now(); for(int i=0;i<n;i++) runp(j_router,14); double w=(now()-t)/n*1e6;
    t=now(); for(int i=0;i<n;i++){ run(j_exp_d); runp(j_router,14); } double c=(now()-t)/n*1e6; t=now(); for(int i=0;i<n;i++) run(j_exp_d); double d=(now()-t)/n*1e6;
    printf("RBENCH router warm %.1f us; after an expert-down step %.1f us (down alone %.1f)\n",w,c-d,d); }
  double tw=now()-tg; if(ng) printf("gen %d tokens in %.2fs (%.2f t/s) [attn %.2fs dense %.2fs moe %.2fs head %.2fs]\n",ng,tw,ng/tw,TATT,TDENSE,TMOE,THEAD);
  if(PROF>1 && ng){ printf("STEP (us per call): name calls | mean start, earliest finish, mean finish, last finish, wall\n");
    for(int i=0;i<32;i++) if(PCN[i]) printf("STEP %-8s %4ld | %6.1f %6.1f %6.1f %6.1f %6.1f\n",PNAME[i],PCN[i],SD[i]/PCN[i]/1e3,SFMIN[i]/PCN[i]/1e3,SFA[i]/PCN[i]/1e3,SFM[i]/PCN[i]/1e3,PT[i]/PCN[i]*1e6); }
  if(PROF && ng){ double tot=0; printf("PROF per token (us):"); for(int i=0;i<32;i++) if(PCN[i]){ printf(" %s %.0f (%ld/tok)",PNAME[i],PT[i]/ng*1e6,PCN[i]/ng); tot+=PT[i]; }
    printf(" | parallel %.0f serial %.0f total %.0f\n",tot/ng*1e6,(tw-tot)/ng*1e6,tw/ng*1e6); }
  atomic_store(&QUIT,1); atomic_fetch_add(&JOBGEN.v,1); return 0; }
