// engine_glimmer.c - Meta Muse Glimmer 30B (dense, BF16 checkpoint, Apache 2.0) text model on x86 CPUs with AVX-512.
// [GLIM-V2] GLIM_Q4=1: MLP weights (75% of the bytes per token) re-stored as 4-bit, groups of 32 with an fp32 scale.
// [GLIM-V1] 17 Nov 2026. Built from engine_beam.c (same loader, thread pool, per-node int8 relocation, asm int8 kernel,
// batched passes, copy-draft speculation, notes KV cache). Math follows transformers' modeling_muse_glimmer.py:
//   embedding lookup, then a weightless RMS norm (eps 1e-5)
//   52 layers: 3 sliding-window (2048, RoPE theta 5e5) then 1 full (NoPE), repeated
//   x' = x + CN_pa(attn(CN_in(x)));  x'' = x' + CN_pff(mlp(CN_pf(x')))      CN = x*rsqrt(mean(x^2)+eps)*(1+w)
//        eps 1e-5 for the input and pre-feedforward norms, 1e-8 for the post-attention and post-feedforward norms
//   attention: 32 query heads, 2 KV heads, head 128; q,k = weightless RMS norm per head (eps 1e-5), q *= 3.87;
//              scores * 1/sqrt(128); output * sigmoid(gate_proj(h)) elementwise, then o_proj
//   MLP: SiLU(gate) * up -> down (19968)
//   final: RMS norm with weight (eps 1e-5), lm_head, logits = 20*tanh(logits*0.19611613513818404/20)
// usage: engine_glimmer DIR NT NGEN tok1 tok2 ...
// env: GLIM_Q8=1 (int8 weights, one scale per 128), GLIM_ASM=1 (kernels.S for single-token int8 rows), GLIM_NUMA=1,
//      GLIM_LAYERS=n (stop after n layers, print stats), GLIM_DUMP=1, GLIM_MAXP, GLIM_SPEC=K (copy-draft guesses),
//      GLIM_MING, GLIM_ADAPT, GLIM_KVSAVE/GLIM_KVLEN/GLIM_KVLOAD (notes cache), GLIM_PROF=1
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

#define D 6656
#define NH 32
#define NKV 2
#define HD 128
#define QD (NH*HD)
#define KVD (NKV*HD)
#define FFD 19968
#define NL 52
#define VOCAB 202048
#define SWA 2048
#define SOFTCAP 20.0f
#define OUTMUL 0.19611613513818404f
#define QKSCALE 3.87f
#define EPS 1e-5f
#define PEPS 1e-8f
#define ROPE_THETA 500000.0f
static int full_layer(int l){ return (l%4)==3; }   /* layer_types: 3 sliding then 1 full (NoPE), repeated */
static int EOS1=200001, EOS2=200008;

static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static void die(const char*m){ fprintf(stderr,"engine_glimmer: %s\n",m); exit(1); }
static int envi(const char*k,int d){ const char*v=getenv(k); return v?atoi(v):d; }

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
  const uint8_t*m=mmap(0,st.st_size,PROT_READ,MAP_SHARED|(getenv("GLIM_POPULATE")?MAP_POPULATE:0),fd,0); if(m==MAP_FAILED){ perror("mmap"); exit(1); }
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
static inline float bf2f(uint16_t b){ uint32_t u=(uint32_t)b<<16; float f; memcpy(&f,&u,4); return f; }
static void tof32(const tens*t,float*out,long n){ if(t->dt==T_BF16){ const uint16_t*s=(const uint16_t*)t->p; for(long i=0;i<n;i++) out[i]=bf2f(s[i]); }
  else if(t->dt==T_F32) memcpy(out,t->p,4*n); else die("tof32: unexpected dtype"); }

/* ---------------------------------------------------------------- thread pool (as engine_beam v15) */
#define MAXN 4
static int PINCPU[512]; static int NN=1, TNODE[512], TLI[512], NTN[8], NCPU[8]; static int CPUS[8][1024];
static int NT; static void (*JOB)(int); static atomic_int QUIT;
typedef struct { _Alignas(64) atomic_int v; char pad[60]; } aline;
static aline NCNT[8], GCNT, GGEN, JOBGEN;
static void barrier(int tid){ int g=atomic_load_explicit(&GGEN.v,memory_order_acquire);
  int s=TNODE[tid]; if(atomic_fetch_add(&NCNT[s].v,1)==NTN[s]-1){ atomic_store(&NCNT[s].v,0);
    if(atomic_fetch_add(&GCNT.v,1)==NN-1){ atomic_store(&GCNT.v,0); atomic_fetch_add(&GGEN.v,1); return; } }
  while(atomic_load_explicit(&GGEN.v,memory_order_acquire)==g) _mm_pause(); }
static int PROF; static double PT[32]; static long PCN[32];
static const char*PNAME[32]={"qkvg","kprep","attn","oproj","mlp_gu","mlp_d","head","copy"};
static void pin_self(int tid){ if(PINCPU[tid]<0) return; cpu_set_t s; CPU_ZERO(&s); CPU_SET(PINCPU[tid],&s); pthread_setaffinity_np(pthread_self(),sizeof s,&s); }
static int parse_list(const char*s,int*out){ int n=0; while(*s && *s!='\n'){ int a=strtol(s,(char**)&s,10), b=a; if(*s=='-'){ s++; b=strtol(s,(char**)&s,10); } for(int i=a;i<=b && n<1024;i++) out[n++]=i; if(*s==',') s++; else break; } return n; }
static void setup_nodes(int numa){
  int nc=(int)sysconf(_SC_NPROCESSORS_ONLN);
  NN=0; for(int s=0;s<8;s++){ char p[96],b[8192]; snprintf(p,sizeof p,"/sys/devices/system/node/node%d/cpulist",s); FILE*f=fopen(p,"r"); if(!f) break;
    if(fgets(b,sizeof b,f)) NCPU[NN]=parse_list(b,CPUS[NN]); fclose(f); if(NCPU[NN]>0) NN++; }
  if(NN<1){ NN=1; NCPU[0]=nc; for(int c=0;c<nc;c++) CPUS[0][c]=c; }
  if(!numa){ int all=0; int tmp[2048]; for(int s=0;s<NN;s++) for(int i=0;i<NCPU[s];i++) tmp[all++]=CPUS[s][i]; NN=1; NCPU[0]=all<1024?all:1024; for(int i=0;i<NCPU[0];i++) CPUS[0][i]=tmp[i]; }
  if(NN>MAXN) NN=MAXN;
  for(int s=0;s<NN;s++){ int a=s*NT/NN, b=(s+1)*NT/NN; NTN[s]=b-a; for(int t=a;t<b;t++){ TNODE[t]=s; TLI[t]=t-a; } }
  int pin=numa||getenv("GLIM_PIN");
  for(int t=0;t<NT;t++){ int s=TNODE[t]; PINCPU[t]= pin ? CPUS[s][TLI[t]%NCPU[s]] : -1; }
  fprintf(stderr,"nodes %d:",NN); for(int s=0;s<NN;s++) fprintf(stderr," node%d %d cpus %d threads",s,NCPU[s],NTN[s]); fprintf(stderr," pinned %s\n",pin?"yes":"no"); }
static void* worker(void*a){ int tid=(int)(long)a; pin_self(tid);
  int seen=0; for(;;){ while(atomic_load_explicit(&JOBGEN.v,memory_order_acquire)==seen) _mm_pause(); seen=atomic_load(&JOBGEN.v); if(atomic_load(&QUIT)) return 0; JOB(tid); barrier(tid); } }
static void runp(void (*f)(int),int id){ double t0=PROF?now():0; JOB=f; atomic_fetch_add_explicit(&JOBGEN.v,1,memory_order_release); f(0); barrier(0);
  if(PROF){ PT[id]+=now()-t0; PCN[id]++; } }
static void split(long n,int tid,long*a,long*b){ *a=n*tid/NT; *b=n*(tid+1)/NT; }

/* ---------------------------------------------------------------- matrices and kernels */
#define QG 128
extern float beam_dot_q8(const int8_t*w,const float*sc,const float*x,long cols);
static int USE_ASM, USE_Q8, USE_NUMA, USE_Q4;
enum { K_BF16, K_Q8, K_Q4 };
/* [GLIM-V2] K_Q4: 4-bit weights for the MLP (GLIM_Q4=1): groups of 32, one fp32 scale each, symmetric -7..7 stored +8;
   in each 16-byte group the low nibbles hold elements 0..15 and the high nibbles 16..31 */
#define G4 32
typedef struct { int kind, rows, cols, np; int rb[MAXN+1]; const uint8_t *w[MAXN], *s[MAXN]; } mat;
static long rowbytes(int k,int cols){ return k==K_BF16?2L*cols:k==K_Q4?cols/2:(long)cols; }
static long scalebytes(int k,int cols){ return k==K_Q8?4L*(cols/QG):k==K_Q4?4L*(cols/G4):0; }
static inline const uint8_t* mrow(const mat*m,long r,const uint8_t**sc){ int h=0; while(r>=m->rb[h+1]) h++; long rr=r-m->rb[h];
  *sc = m->s[h] ? m->s[h]+rr*scalebytes(m->kind,m->cols) : 0; return m->w[h]+rr*rowbytes(m->kind,m->cols); }
static inline void msplit(const mat*m,int tid,long*a,long*b){
  if(NN>1 && m->np==NN){ int s=TNODE[tid]; long lo=m->rb[s], n=m->rb[s+1]-lo; *a=lo+n*TLI[tid]/NTN[s]; *b=lo+n*(TLI[tid]+1)/NTN[s]; }
  else split(m->rows,tid,a,b); }
static mat mk(const tens*t,int rows,int cols){ mat m; memset(&m,0,sizeof m); m.rows=rows; m.cols=cols; m.np=1; m.rb[0]=0; m.rb[1]=rows; m.w[0]=t->p;
  if(t->dt!=T_BF16) die("expected a BF16 matrix"); if(t->nb!=2L*rows*cols){ fprintf(stderr,"shape: %ld bytes vs %d x %d\n",t->nb,rows,cols); die("matrix size mismatch"); }
  m.kind=K_BF16; return m; }
/* RMS norm in double sums: o = x * (mean(x^2)+eps)^-0.5 * w (w = 0 means no weight) */
static void rmsnorm(float*o,const float*x,const float*w,int n,float eps){ __m512d a0=_mm512_setzero_pd(), a1=_mm512_setzero_pd();
  for(int i=0;i<n;i+=16){ __m512 v=_mm512_loadu_ps(x+i); __m512d lo=_mm512_cvtps_pd(_mm512_castps512_ps256(v)), hi=_mm512_cvtps_pd(_mm512_extractf32x8_ps(v,1)); a0=_mm512_fmadd_pd(lo,lo,a0); a1=_mm512_fmadd_pd(hi,hi,a1); }
  double ss=_mm512_reduce_add_pd(_mm512_add_pd(a0,a1)); __m512 rv=_mm512_set1_ps((float)(1.0/sqrt(ss/n+eps)));
  if(w) for(int i=0;i<n;i+=16) _mm512_storeu_ps(o+i,_mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x+i),rv),_mm512_loadu_ps(w+i)));
  else for(int i=0;i<n;i+=16) _mm512_storeu_ps(o+i,_mm512_mul_ps(_mm512_loadu_ps(x+i),rv)); }
static inline float dot_f32(const float*w,const float*x,int n){ __m512 acc=_mm512_setzero_ps(); for(int i=0;i<n;i+=16) acc=_mm512_fmadd_ps(_mm512_loadu_ps(w+i),_mm512_loadu_ps(x+i),acc); return _mm512_reduce_add_ps(acc); }

/* ---------------------------------------------------------------- model */
typedef struct { mat q,k,v,o,g, mg,mu,md; float in_n[D], pa_n[D], pf_n[D], pff_n[D]; } layer;   /* norm weights stored as 1+w */
static layer*LY; static const uint16_t*EMB; static mat LMH; static float NORM[D]; static int HAVE_HEAD;
static int MAXP=8192, NLRUN=NL;
static float *KC,*VC;   /* [NL][MAXP][KVD] */
static float INVF[HD/2];
static void onep(const tens*t,float*o){ tof32(t,o,D); for(int i=0;i<D;i++) o[i]+=1.0f; }
static void bind(void){
  LY=calloc(NL,sizeof(layer)); const tens*e=TQ("model.language_model.embed_tokens.weight"); if(e->dt!=T_BF16||e->nb!=2L*VOCAB*D) die("embedding shape");
  EMB=(const uint16_t*)e->p;
  HAVE_HEAD = NLRUN==NL; if(HAVE_HEAD){ LMH=mk(TQ("lm_head.weight"),VOCAB,D); tof32(TQ("model.language_model.norm.weight"),NORM,D); }
  for(int l=0;l<NLRUN;l++){ layer*y=&LY[l]; char pre[64]; snprintf(pre,sizeof pre,"model.language_model.layers.%d.",l);
#define NM(s) TQ("%s" s,pre)
    y->q=mk(NM("self_attn.q_proj.weight"),QD,D); y->k=mk(NM("self_attn.k_proj.weight"),KVD,D); y->v=mk(NM("self_attn.v_proj.weight"),KVD,D);
    y->o=mk(NM("self_attn.o_proj.weight"),D,QD); y->g=mk(NM("self_attn.gate_proj.weight"),QD,D);
    y->mg=mk(NM("mlp.gate_proj.weight"),FFD,D); y->mu=mk(NM("mlp.up_proj.weight"),FFD,D); y->md=mk(NM("mlp.down_proj.weight"),D,FFD);
    onep(NM("input_layernorm.weight"),y->in_n); onep(NM("post_attention_layernorm.weight"),y->pa_n);
    onep(NM("pre_feedforward_layernorm.weight"),y->pf_n); onep(NM("post_feedforward_layernorm.weight"),y->pff_n);
#undef NM
  }
  for(int i=0;i<HD/2;i++) INVF[i]=(float)pow((double)ROPE_THETA,-2.0*i/HD);
  KC=calloc((long)NLRUN*MAXP*KVD,4); VC=calloc((long)NLRUN*MAXP*KVD,4); if(!KC||!VC) die("KV cache allocation failed");
}

/* ---------------------------------------------------------------- relocation: per-node arenas, int8 conversion */
typedef struct { uint8_t*dst; const uint8_t*src; long n; int q8rows, cols; float*dsc; } task;
static task*TK[MAXN]; static long NTK[MAXN], CTK[MAXN];
static uint8_t*AR[MAXN]; static long ARU[MAXN], ARS[MAXN]; static long RELOC_BYTES;
static uint8_t* aalloc(int s,long n){ long o=(ARU[s]+63)&~63L; ARU[s]=o+n; if(ARU[s]>ARS[s]) die("arena full"); return AR[s]+o; }
static void addtask(int s,task t){ if(NTK[s]==CTK[s]){ CTK[s]=CTK[s]?CTK[s]*2:4096; TK[s]=realloc(TK[s],CTK[s]*sizeof(task)); } TK[s][NTK[s]++]=t; }
static void relocate(mat*m,int to){   /* to: K_BF16 (copy), K_Q8 or K_Q4 */
  int parts=USE_NUMA?NN:1; int kind=m->kind==K_BF16?to:m->kind;
  long srb=rowbytes(m->kind,m->cols), drb=rowbytes(kind,m->cols), dsb=scalebytes(kind,m->cols);
  mat n=*m; n.kind=kind; n.np=parts; for(int h=0;h<=parts;h++) n.rb[h]=(int)((long)m->rows*h/parts);
  for(int h=0;h<parts;h++){ int r0=n.rb[h], r1=n.rb[h+1], nr=r1-r0;
    uint8_t*dw=aalloc(h,drb*nr), *ds=dsb?aalloc(h,dsb*nr):0; n.w[h]=dw; n.s[h]=ds; RELOC_BYTES+=drb*nr+dsb*nr;
    long cr=(4L<<20)/srb; if(cr<1) cr=1;
    for(long r=r0;r<r1;r+=cr){ long e=r+cr<r1?r+cr:r1;
      if(kind==K_Q8||kind==K_Q4) addtask(h,(task){dw+(r-r0)*drb, m->w[0]+r*srb, kind, (int)(e-r), m->cols, (float*)(ds+(r-r0)*dsb)});
      else addtask(h,(task){dw+(r-r0)*drb, m->w[0]+r*srb, (e-r)*srb, 0,0,0}); } }
  *m=n; }
static void q8_rows(const task*t){ const uint16_t*src=(const uint16_t*)t->src; int8_t*dst=(int8_t*)t->dst;
  for(int r=0;r<t->q8rows;r++) for(int g=0;g<t->cols;g+=QG){ const uint16_t*w=src+(long)r*t->cols+g; float amax=0;
      for(int i=0;i<QG;i++){ float a=fabsf(bf2f(w[i])); if(a>amax) amax=a; }
      float sc=amax/127.0f, inv=amax>0?127.0f/amax:0; t->dsc[(long)r*(t->cols/QG)+g/QG]=sc;
      for(int i=0;i<QG;i++){ long q=lrintf(bf2f(w[i])*inv); if(q>127) q=127; if(q<-127) q=-127; dst[(long)r*t->cols+g+i]=(int8_t)q; } } }
static void q4_rows(const task*t){ const uint16_t*src=(const uint16_t*)t->src; uint8_t*dst=(uint8_t*)t->dst;
  for(int r=0;r<t->q8rows;r++) for(int g=0;g<t->cols;g+=G4){ const uint16_t*w=src+(long)r*t->cols+g; float amax=0;
      for(int i=0;i<G4;i++){ float a=fabsf(bf2f(w[i])); if(a>amax) amax=a; }
      float sc=amax/7.0f, inv=amax>0?7.0f/amax:0; t->dsc[(long)r*(t->cols/G4)+g/G4]=sc; uint8_t*o=dst+(long)r*(t->cols/2)+g/2;
      for(int i=0;i<16;i++){ long a=lrintf(bf2f(w[i])*inv), b=lrintf(bf2f(w[i+16])*inv); if(a>7) a=7; if(a<-7) a=-7; if(b>7) b=7; if(b<-7) b=-7; o[i]=(uint8_t)((a+8)|((b+8)<<4)); } } }
static void j_copy(int tid){ int s=TNODE[tid]; int li=TLI[tid], nt=NTN[s];
  for(long i=li;i<NTK[s];i+=nt){ const task*t=&TK[s][i]; if(t->q8rows){ if(t->n==K_Q4) q4_rows(t); else q8_rows(t); } else memcpy(t->dst,t->src,t->n); } }
static void relocate_all(void){
  if(!USE_Q8 && !USE_NUMA && !USE_Q4) return;
  long total=0; for(int l=0;l<NLRUN;l++){ total+=(long)(2*QD+2*KVD)*D+(long)D*QD+3L*FFD*D; } if(HAVE_HEAD) total+=(long)VOCAB*D;
  total=total*(USE_Q8?1:2)+total/16;
  int parts=USE_NUMA?NN:1;
  for(int s=0;s<parts;s++){ ARS[s]=total/parts+(1L<<30); AR[s]=mmap(0,ARS[s],PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);
    if(AR[s]==MAP_FAILED) die("arena mmap failed"); madvise(AR[s],ARS[s],MADV_HUGEPAGE); }
  double t0=now();
  if(HAVE_HEAD) relocate(&LMH,USE_Q8?K_Q8:K_BF16);
  int K8=USE_Q8?K_Q8:K_BF16;
  for(int l=0;l<NLRUN;l++){ layer*y=&LY[l]; mat*ms[8]={&y->q,&y->k,&y->v,&y->o,&y->g,&y->mg,&y->mu,&y->md}; for(int i=0;i<8;i++) relocate(ms[i],(i>=5&&USE_Q4)?K_Q4:K8); }
  runp(j_copy,7);
  fprintf(stderr,"relocated %.1f GB (%s%s%s) in %.1fs\n",RELOC_BYTES/1e9,USE_Q8?"int8 ":"",USE_Q4?"4-bit MLP ":"",USE_NUMA?"per-node":"single arena",now()-t0); }

/* ---------------------------------------------------------------- batched forward: up to NB tokens per pass */
#define NB 8
static int BN, BPOS, CL;
static float BX[NB][D], BH[NB][D], BQ[NB][QD], BK[NB][KVD], BV[NB][KVD], BG[NB][QD], BATT[NB][QD], BA[NB][D], BM[NB][D], BDH[NB][FFD];
static float BRC[NB][HD/2], BRS[NB][HD/2]; static float*BL;   /* [NB][VOCAB] */
static const float* BHP[NB]; static const float* BATTP[NB]; static const float* BDHP[NB];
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
static inline __attribute__((always_inline)) void q4_multi(const uint8_t*w,const float*sc,const float*const*xs,const int N,int cols,float*out){
  __m512 acc[NB]; for(int t=0;t<N;t++) acc[t]=_mm512_setzero_ps(); const __m512i m15=_mm512_set1_epi32(15), e8=_mm512_set1_epi32(8);
  for(int g=0;g<cols;g+=G4){ __m512i e=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(w+g/2)));
    __m512 s=_mm512_set1_ps(sc[g/G4]);
    __m512 lo=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_and_si512(e,m15),e8)),s), hi=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_srli_epi32(e,4),e8)),s);
    for(int t=0;t<N;t++) acc[t]=_mm512_fmadd_ps(hi,_mm512_loadu_ps(xs[t]+g+16),_mm512_fmadd_ps(lo,_mm512_loadu_ps(xs[t]+g),acc[t])); }
  for(int t=0;t<N;t++) out[t]=_mm512_reduce_add_ps(acc[t]); }
#define NSW(F,...) switch(N){ case 1: F(__VA_ARGS__,1,cols,out); break; case 2: F(__VA_ARGS__,2,cols,out); break; case 3: F(__VA_ARGS__,3,cols,out); break; case 4: F(__VA_ARGS__,4,cols,out); break; \
  case 5: F(__VA_ARGS__,5,cols,out); break; case 6: F(__VA_ARGS__,6,cols,out); break; case 7: F(__VA_ARGS__,7,cols,out); break; default: F(__VA_ARGS__,8,cols,out); }
static void q8_n(const int8_t*w,const float*sc,const float*const*xs,int N,int cols,float*out){ NSW(q8_multi,w,sc,xs) }
static void bf_n(const uint16_t*w,const float*const*xs,int N,int cols,float*out){ NSW(bf_multi,w,xs) }
static void q4_n(const uint8_t*w,const float*sc,const float*const*xs,int N,int cols,float*out){ NSW(q4_multi,w,sc,xs) }
/* one weight row times BN inputs */
static inline void rowdot(const mat*m,long r,const float*const*xs,float*o){ const uint8_t*sc; const uint8_t*w=mrow(m,r,&sc);
  if(m->kind==K_Q8){ if(BN==1 && USE_ASM) o[0]=beam_dot_q8((const int8_t*)w,(const float*)sc,xs[0],m->cols); else q8_n((const int8_t*)w,(const float*)sc,xs,BN,m->cols,o); }
  else if(m->kind==K_Q4) q4_n(w,(const float*)sc,xs,BN,m->cols,o);
  else bf_n((const uint16_t*)w,xs,BN,m->cols,o); }
static void mrun_b(const mat*m,int tid,const float*const*xs,float*out0,long ostride){ long a,b; msplit(m,tid,&a,&b); float o[NB];
  for(long r=a;r<b;r++){ rowdot(m,r,xs,o); for(int t=0;t<BN;t++) out0[t*ostride+r]=o[t]; } }
static void jb_qkvg(int tid){ layer*y=&LY[CL]; mrun_b(&y->q,tid,BHP,&BQ[0][0],QD); mrun_b(&y->k,tid,BHP,&BK[0][0],KVD); mrun_b(&y->v,tid,BHP,&BV[0][0],KVD); mrun_b(&y->g,tid,BHP,&BG[0][0],QD); }
static void rope_tok(float*v,int t){ for(int i=0;i<HD/2;i++){ float c=BRC[t][i], s=BRS[t][i], a=v[i], b=v[i+HD/2]; v[i]=a*c-b*s; v[i+HD/2]=b*c+a*s; } }
static void jb_kprep(int tid){ long a,b; split((long)BN*NKV,tid,&a,&b); int full=full_layer(CL);   /* K norm + RoPE; K and V into the cache */
  for(long it=a;it<b;it++){ int t=it/NKV, kv=it%NKV; float k[HD] __attribute__((aligned(64))); rmsnorm(k,BK[t]+kv*HD,0,HD,EPS); if(!full) rope_tok(k,t);
    memcpy(KC+(((long)CL*MAXP+BPOS+t)*KVD)+kv*HD,k,4*HD); memcpy(VC+(((long)CL*MAXP+BPOS+t)*KVD)+kv*HD,BV[t]+kv*HD,4*HD); } }
static void jb_attn(int tid){ long a,b; split((long)BN*NH,tid,&a,&b); int full=full_layer(CL); const float sca=1.0f/sqrtf((float)HD);
  static __thread float*sc; if(!sc) sc=malloc(4L*MAXP);
  for(long it=a;it<b;it++){ int t=it/NH, h=it%NH, kv=h/(NH/NKV), pos=BPOS+t, p0=full?0:(pos-SWA+1>0?pos-SWA+1:0);
    float q[HD] __attribute__((aligned(64))); rmsnorm(q,BQ[t]+h*HD,0,HD,EPS); for(int i=0;i<HD;i++) q[i]*=QKSCALE; if(!full) rope_tok(q,t);
    float mx=-1e30f; for(int p=p0;p<=pos;p++){ float s=dot_f32(q,KC+(((long)CL*MAXP+p)*KVD)+kv*HD,HD)*sca; sc[p]=s; if(s>mx) mx=s; }
    double sum=0; for(int p=p0;p<=pos;p++){ sc[p]=expf(sc[p]-mx); sum+=sc[p]; } float inv=1.0f/(float)sum;
    __m512 o[HD/16]; for(int j=0;j<HD/16;j++) o[j]=_mm512_setzero_ps();
    for(int p=p0;p<=pos;p++){ const float*v=VC+(((long)CL*MAXP+p)*KVD)+kv*HD; __m512 w=_mm512_set1_ps(sc[p]*inv); for(int j=0;j<HD/16;j++) o[j]=_mm512_fmadd_ps(w,_mm512_loadu_ps(v+16*j),o[j]); }
    float ov[HD] __attribute__((aligned(64))); for(int j=0;j<HD/16;j++) _mm512_storeu_ps(ov+16*j,o[j]);
    for(int i=0;i<HD;i++){ float g=BG[t][h*HD+i]; BATT[t][h*HD+i]=ov[i]/(1.0f+expf(-g)); } } }
static void jb_oproj(int tid){ layer*y=&LY[CL]; mrun_b(&y->o,tid,BATTP,&BA[0][0],D); }
static void jb_mlp_gu(int tid){ layer*y=&LY[CL]; long a,b; msplit(&y->mg,tid,&a,&b); float g[NB],u[NB];
  for(long r=a;r<b;r++){ rowdot(&y->mg,r,BHP,g); rowdot(&y->mu,r,BHP,u); for(int t=0;t<BN;t++) BDH[t][r]=(g[t]/(1.0f+expf(-g[t])))*u[t]; } }
static void jb_mlp_d(int tid){ layer*y=&LY[CL]; mrun_b(&y->md,tid,BDHP,&BM[0][0],D); }
static void jb_head(int tid){ mrun_b(&LMH,tid,BHP,BL,VOCAB); }
static void stats(const char*tag,int l,const float*v,int n){ double s=0,s2=0; for(int i=0;i<n;i++){ s+=v[i]; s2+=(double)v[i]*v[i]; }
  printf("S %s %d sum %.6e rms %.6e v0 %.6e v1 %.6e v2 %.6e v3 %.6e\n",tag,l,s,sqrt(s2/n),v[0],v[1],v[2],v[3]); }
/* x += centered_norm(m) */
static void cresid(float*x,const float*m,const float*w1p,float eps){ float tmp[D] __attribute__((aligned(64))); rmsnorm(tmp,m,w1p,D,eps); for(int j=0;j<D;j++) x[j]+=tmp[j]; }
static void forward_batch(const int*toks,int n,int pos,int want){
  BN=n; BPOS=pos; int dump=getenv("GLIM_DUMP")!=0;
  for(int t=0;t<n;t++){ const uint16_t*e=EMB+(long)toks[t]*D; for(int i=0;i<D;i++) BX[t][i]=bf2f(e[i]); rmsnorm(BX[t],BX[t],0,D,EPS);
    BHP[t]=BH[t]; BATTP[t]=BATT[t]; BDHP[t]=BDH[t];
    for(int i=0;i<HD/2;i++){ double ang=(double)(pos+t)*INVF[i]; BRC[t][i]=(float)cos(ang); BRS[t][i]=(float)sin(ang); } }
  if(dump && want) stats("emb",-1,BX[n-1],D);
  for(int l=0;l<NLRUN;l++){ CL=l; layer*y=&LY[l];
    for(int t=0;t<n;t++) rmsnorm(BH[t],BX[t],y->in_n,D,EPS);
    runp(jb_qkvg,0); runp(jb_kprep,1); runp(jb_attn,2); runp(jb_oproj,3);
    for(int t=0;t<n;t++) cresid(BX[t],BA[t],y->pa_n,PEPS);
    for(int t=0;t<n;t++) rmsnorm(BH[t],BX[t],y->pf_n,D,EPS);
    runp(jb_mlp_gu,4); runp(jb_mlp_d,5);
    for(int t=0;t<n;t++) cresid(BX[t],BM[t],y->pff_n,PEPS);
    if(dump && want) stats("x",l,BX[n-1],D); }
  if(!HAVE_HEAD || !want) return;
  for(int t=0;t<n;t++) rmsnorm(BH[t],BX[t],NORM,D,EPS);
  runp(jb_head,6); }
static int argmax_b(int t){ const float*L=BL+(long)t*VOCAB; int best=0; for(int i=1;i<VOCAB;i++) if(L[i]>L[best]) best=i; return best; }
static float capped(float v){ return SOFTCAP*tanhf(v*OUTMUL/SOFTCAP); }
static void topk_print(int t,int k){ const float*L=BL+(long)t*VOCAB; int idx[16]; float val[16]; int n=0;
  for(int i=0;i<VOCAB;i++){ float v=capped(L[i]); if(n<k||v>val[n-1]){ int j=n<k?n++:k-1; while(j>0&&val[j-1]<v){ val[j]=val[j-1]; idx[j]=idx[j-1]; j--; } val[j]=v; idx[j]=i; } }
  printf("TOP"); for(int j=0;j<n;j++) printf(" %d:%.4f",idx[j],val[j]); printf("\n"); }
/* copy draft: the most recent earlier place where the last g tokens (g = 3, 2, 1) occurred; propose what followed */
static int MING=1;
static int draft(const int*h,int L,int K,int*out){ for(int g=3;g>=MING;g--){ if(L<g+1) continue;
    for(int j=L-g-1;j>=0;j--){ int ok=1; for(int i=0;i<g;i++) if(h[j+i]!=h[L-g+i]){ ok=0; break; } if(!ok) continue;
      int n=0; for(int i=j+g;i<L && n<K;i++) out[n++]=h[i]; if(n>0) return n; } } return 0; }
static int is_eos(int t){ return t==EOS1||t==EOS2; }

int main(int c,char**v){
  setvbuf(stdout,0,_IONBF,0);
  if(c<4){ fprintf(stderr,"usage: engine_glimmer DIR NT NGEN tok...\n"); return 1; }
  NT=atoi(v[2]); int ngen=atoi(v[3]); if(NT<1) NT=1; if(NT>512) NT=512;
  MAXP=envi("GLIM_MAXP",8192); NLRUN=envi("GLIM_LAYERS",NL); if(NLRUN>NL) NLRUN=NL;
  USE_ASM=envi("GLIM_ASM",0); USE_Q8=envi("GLIM_Q8",0); USE_NUMA=envi("GLIM_NUMA",0); USE_Q4=envi("GLIM_Q4",0); PROF=envi("GLIM_PROF",0);
  fprintf(stderr,"engine_glimmer v2: threads %d, int8 %s, 4-bit MLP %s, asm %s, per-node %s\n",NT,USE_Q8?"on":"off",USE_Q4?"on":"off",USE_ASM?"on":"off",USE_NUMA?"on":"off");
  setup_nodes(USE_NUMA);
  pthread_t th[512]; for(int t=1;t<NT;t++) pthread_create(&th[t],0,worker,(void*)(long)t);
  pin_self(0);
  load_dir(v[1]); double tb=now(); bind(); fprintf(stderr,"bound %d layers in %.1fs\n",NLRUN,now()-tb);
  relocate_all();
  BL=malloc(sizeof(float)*NB*(long)VOCAB);
  int np=c-4; if(np<1) die("give at least one prompt token");
  int*toks=malloc(sizeof(int)*(np+ngen+1)); for(int i=0;i<np;i++) toks[i]=atoi(v[4+i]);
  int SPEC=envi("GLIM_SPEC",0); if(SPEC>NB-1) SPEC=NB-1; if(SPEC<0) SPEC=0;
  /* notes cache: GLIM_KVLOAD restores K/V for a saved prompt prefix (checked token by token); GLIM_KVSAVE + GLIM_KVLEN writes one */
  double t0=now(); int pos=0, start=0;
  if(getenv("GLIM_KVLOAD")){ FILE*f=fopen(getenv("GLIM_KVLOAD"),"rb"); if(!f) die("cannot open GLIM_KVLOAD");
    int hd[4]; if(fread(hd,4,4,f)!=4||hd[0]!=0x4B564731||hd[2]!=NLRUN||hd[3]!=KVD) die("bad KV file"); int P=hd[1];
    if(P>=np) die("prompt must be longer than the saved prefix"); if(P>MAXP) die("prefix longer than GLIM_MAXP");
    int*pt=malloc(4L*P); if(fread(pt,4,P,f)!=(size_t)P) die("short KV file"); for(int i=0;i<P;i++) if(pt[i]!=toks[i]) die("prompt does not start with the saved prefix");
    for(int l=0;l<NLRUN;l++){ if(fread(KC+(long)l*MAXP*KVD,4,(size_t)P*KVD,f)!=(size_t)P*KVD||fread(VC+(long)l*MAXP*KVD,4,(size_t)P*KVD,f)!=(size_t)P*KVD) die("short KV file"); }
    fclose(f); free(pt); start=pos=P; fprintf(stderr,"loaded notes cache: %d tokens in %.2fs\n",P,now()-t0); }
  if(np>MAXP-NB-ngen) die("prompt too long for GLIM_MAXP");
  for(int i=start;i<np;i+=NB){ int n=np-i<NB?np-i:NB; forward_batch(toks+i,n,pos,i+n==np); pos+=n; }
  if(getenv("GLIM_KVSAVE")){ int P=envi("GLIM_KVLEN",np); if(P>np) P=np; FILE*f=fopen(getenv("GLIM_KVSAVE"),"wb"); if(!f) die("cannot write GLIM_KVSAVE");
    int hd[4]={0x4B564731,P,NLRUN,KVD}; fwrite(hd,4,4,f); fwrite(toks,4,P,f);
    for(int l=0;l<NLRUN;l++){ fwrite(KC+(long)l*MAXP*KVD,4,(size_t)P*KVD,f); fwrite(VC+(long)l*MAXP*KVD,4,(size_t)P*KVD,f); }
    fclose(f); fprintf(stderr,"saved notes cache: %d tokens\n",P); }
  double tp=now()-t0; if(!HAVE_HEAD){ printf("done: %d prompt tokens through %d layers in %.2fs\n",np,NLRUN,tp); return 0; }
  int last=(np-start-1)%NB; topk_print(last,10); int y=argmax_b(last);
  printf("prompt %d tokens (%d new) in %.2fs (%.2f t/s, batched %d)\nT %d\n",np,np-start,tp,(np-start)/tp,NB,y);
  int*hist=malloc(sizeof(int)*(np+ngen+NB+8)); memcpy(hist,toks,sizeof(int)*np); int L=np; hist[L++]=y;
  memset(PT,0,sizeof PT); memset(PCN,0,sizeof PCN);
  double tg=now(); int ng=0, passes=0, drafted=0, accepted=0, eos=is_eos(y);
  MING=envi("GLIM_MING",1); int kcur=SPEC, adapt=envi("GLIM_ADAPT",1);
  while(ng<ngen-1 && pos+NB<MAXP && !eos){ int d[NB]; int kd=SPEC?draft(hist,L,adapt?kcur:SPEC,d):0; int b[NB]; b[0]=y; for(int i=0;i<kd;i++) b[1+i]=d[i];
    forward_batch(b,1+kd,pos,1); passes++; drafted+=kd;
    int acc=0; while(acc<kd && argmax_b(acc)==d[acc]) acc++;
    for(int i=0;i<acc && ng<ngen-1;i++){ printf("T %d\n",d[i]); hist[L++]=d[i]; ng++; if(is_eos(d[i])){ eos=1; acc=i+1; break; } }
    accepted+=acc; pos+=1+acc; if(ng>=ngen-1||eos) break;
    if(kd){ if(acc==kd && kcur<SPEC) kcur++; else if(acc==0) kcur=1; }
    y=argmax_b(acc); printf("T %d\n",y); hist[L++]=y; ng++; if(is_eos(y)) eos=1; }
  double tw=now()-tg;
  printf("gen %d tokens in %.2fs (%.2f t/s) | %d passes, %.2f tokens/pass, drafts %d accepted %d (%.0f%%)\n",
    ng,tw,ng/tw,passes,passes?(double)ng/passes:0,drafted,accepted,drafted?100.0*accepted/drafted:0);
  if(PROF&&passes){ printf("PROF per pass (us):"); for(int i=0;i<8;i++) if(PCN[i]) printf(" %s %.0f",PNAME[i],PT[i]/passes*1e6); printf("\n"); }
  atomic_store(&QUIT,1); atomic_fetch_add(&JOBGEN.v,1); return 0; }
