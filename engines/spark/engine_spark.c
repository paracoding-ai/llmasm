// engine_spark.c - Meta Muse Spark Open 816B-A42B (text model) on x86 CPUs with AVX-512, from Red Hat's checkpoint
// RedHatAI/Muse-Spark-Open-816B-A42B-MXFP4xFP8: experts in MXFP4 (E2M1 codes, one E8M0 scale per 32), attention and the
// expert projections in FP8 E4M3 with one BF16 scale per 128x128 block, router F32, embedding and lm_head BF16.
// [SPARK-V1] 18 Nov 2026. Built from engine_glimmer.c / engine_beam.c (thread pool, per-node row parts, batched passes,
// union of experts, copy-draft speculation). Math follows transformers' modeling_muse_spark.py:
//   x = rms(embed)                                       (weightless, eps 1e-5)
//   per layer: h = CN(x)  q,k,v,g = W h   q = rms_head(q)*5.473, k = rms_head(k); RoPE (theta 5e5) on sliding layers
//              (window 2048), NoPE on full layers (l % 4 == 1); o = rms_head(attn) * sigmoid(g); a = rms(Wo o, 1e-8)
//              x = alpha1*x + beta1*a                    (residual gate: w = gate/0.3, beta = sigmoid(w),
//                                                          alpha = sqrt(max(sigmoid(-w)*(1+beta), 1e-3)))
//              h = CN(x); router: sigmoid(0.17677*Wr h) + bias -> top 8, weights normalised
//              z = CN(Wpre h) (4096); each expert: d = Wd(silu(Wg z)*Wu z); d = ISN(d) (scale by 1+w, then rms, 1e-8)
//              m = Wpost sum_k w_k d_k; m = ISN(m); x = alpha2*x + beta2*m
//   final: rms(x)*w (eps 1e-5), lm_head, logits = 20*tanh(0.17677*logits/20)
//   CN(v) = rms(v)*(1+w) (eps 1e-5)
// usage: engine_spark DIR NT JOBS       JOBS: one prompt per line "NGEN tok tok ...", run in order in one process
//        (the K/V of the part a prompt shares with the previous one is kept).
// env: SPARK_NUMA=1 (row parts per memory node), SPARK_CONSUME=1 (delete each weight file once copied: the copies and
//      the files do not fit in RAM together), SPARK_NOCOPY=1 (experts used in place: for small local checks),
//      SPARK_LAYERS=n, SPARK_DUMP=1, SPARK_MAXP, SPARK_SPEC=K, SPARK_MING, SPARK_PROF=1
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

#define D 8192
#define NH 128
#define NKV 16
#define HD 64
#define QD (NH*HD)
#define KVD (NKV*HD)
#define NE 256
#define TOPK 8
#define ME 4096          /* expert input/output width (after pre_expert_proj) */
#define FE 4096          /* expert hidden width */
#define NL 62
#define VOCAB 202048
#define SWA 2048
#define SOFTCAP 20.0f
#define OUTMUL 0.17677669529663687f
#define QKSCALE 5.4730064863875f
#define RGT 0.3f
#define EPS 1e-5f
#define PEPS 1e-8f
#define ROPE_THETA 500000.0f
static int full_layer(int l){ return (l%4)==1; }
static int EOS1=200001, EOS2=200008;

static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }
static void die(const char*m){ fprintf(stderr,"engine_spark: %s\n",m); exit(1); }
static int envi(const char*k,int d){ const char*v=getenv(k); return v?atoi(v):d; }

/* ---------------------------------------------------------------- safetensors registry */
enum { T_BF16, T_F32, T_F8, T_U8, T_OTHER };
typedef struct { char*name; int dt; int nd; long sh[4]; const uint8_t*p; long nb; int fi; } tens;
static tens*TS; static long NTS, CTS; static long*HT; static long HTN;
typedef struct { char*path; uint8_t*base; long size; int maxuse, keep, gone; } wfile;
static wfile WF[1024]; static int NWF;
static uint64_t fnv(const char*s){ uint64_t h=1469598103934665603ULL; while(*s){ h^=(uint8_t)*s++; h*=1099511628211ULL; } return h; }
static void ht_add(long i){ uint64_t h=fnv(TS[i].name)&(HTN-1); while(HT[h]>=0) h=(h+1)&(HTN-1); HT[h]=i; }
static tens* T_(const char*name){ uint64_t h=fnv(name)&(HTN-1); while(HT[h]>=0){ if(!strcmp(TS[HT[h]].name,name)) return &TS[HT[h]]; h=(h+1)&(HTN-1); } return 0; }
static tens* TQ(const char*fmt,...){ char b[256]; va_list a; va_start(a,fmt); vsnprintf(b,sizeof b,fmt,a); va_end(a); tens*t=T_(b); if(!t){ fprintf(stderr,"missing tensor %s\n",b); exit(1);} return t; }
static int dtcode(const char*s,int n){ if(n==4&&!memcmp(s,"BF16",4)) return T_BF16; if(n==3&&!memcmp(s,"F32",3)) return T_F32;
  if(n==7&&!memcmp(s,"F8_E4M3",7)) return T_F8; if(n==2&&!memcmp(s,"U8",2)) return T_U8; return T_OTHER; }
static void add_file(const char*path){
  int fd=open(path,O_RDONLY); if(fd<0){ perror(path); exit(1); } struct stat st; fstat(fd,&st);
  uint8_t*m=mmap(0,st.st_size,PROT_READ,MAP_SHARED,fd,0); if(m==MAP_FAILED){ perror("mmap"); exit(1); }
  madvise(m,st.st_size,MADV_HUGEPAGE); close(fd);
  int fi=NWF++; WF[fi]=(wfile){strdup(path),m,st.st_size,-1,0,0};
  uint64_t hl; memcpy(&hl,m,8); const char*h=(const char*)m+8, *e=h+hl; const uint8_t*data=m+8+hl; const char*q=h;
  while(q<e){
    const char*k=memchr(q,'"',e-q); if(!k) break; k++; const char*ke=memchr(k,'"',e-k); if(!ke) break;
    const char*ob=memchr(ke,'{',e-ke); if(!ob) break; const char*oe=memchr(ob,'}',e-ob); if(!oe) break;
    if(!(ke-k==12 && !memcmp(k,"__metadata__",12))){
      if(NTS==CTS){ CTS=CTS?CTS*2:131072; TS=realloc(TS,CTS*sizeof(tens)); }
      tens*t=&TS[NTS]; memset(t,0,sizeof *t); t->name=strndup(k,ke-k); t->fi=fi;
      const char*d=strstr(ob,"\"dtype\""); if(d&&d<oe){ d=strchr(d+7,'"')+1; const char*de=strchr(d,'"'); t->dt=dtcode(d,de-d); }
      const char*s=strstr(ob,"\"shape\""); if(s&&s<oe){ s=strchr(s,'[')+1; while(*s!=']'){ while(*s==' '||*s==',') s++; if(*s==']') break; t->sh[t->nd++]=strtol(s,(char**)&s,10); } }
      const char*o=strstr(ob,"\"data_offsets\""); if(o&&o<oe){ o=strchr(o,'[')+1; long a=strtol(o,(char**)&o,10); while(*o==' '||*o==',') o++; long b=strtol(o,0,10); t->p=data+a; t->nb=b-a; }
      NTS++; }
    q=oe+1; } }
static int cmpstr(const void*a,const void*b){ return strcmp(*(char*const*)a,*(char*const*)b); }
static void load_dir(const char*dir){
  DIR*dd=opendir(dir); if(!dd){ perror(dir); exit(1); } struct dirent*de; char**names=0; int n=0;
  while((de=readdir(dd))){ size_t l=strlen(de->d_name); if(l>12 && !strcmp(de->d_name+l-12,".safetensors")){ names=realloc(names,(n+1)*sizeof*names); names[n++]=strdup(de->d_name); } }
  closedir(dd); qsort(names,n,sizeof*names,cmpstr);
  double t0=now(); for(int i=0;i<n;i++){ char p[4096]; snprintf(p,sizeof p,"%s/%s",dir,names[i]); add_file(p); }
  HTN=1; while(HTN<NTS*2) HTN<<=1; HT=malloc(HTN*sizeof(long)); for(long i=0;i<HTN;i++) HT[i]=-1; for(long i=0;i<NTS;i++) ht_add(i);
  fprintf(stderr,"loaded %d files, %ld tensors in %.1fs\n",n,NTS,now()-t0); }
static inline float bf2f(uint16_t b){ uint32_t u=(uint32_t)b<<16; float f; memcpy(&f,&u,4); return f; }
static void tof32(const tens*t,float*out,long n){ if(t->dt==T_BF16){ const uint16_t*s=(const uint16_t*)t->p; for(long i=0;i<n;i++) out[i]=bf2f(s[i]); }
  else if(t->dt==T_F32) memcpy(out,t->p,4*n); else die("tof32: unexpected dtype"); }
static float E2M1[16]={0,0.5f,1,1.5f,2,3,4,6,-0.f,-0.5f,-1,-1.5f,-2,-3,-4,-6};
/* FP8 E4M3 -> float: put the 7 magnitude bits under an fp16 exponent (shift 7) and the sign on top; the fp16 value is
   exactly the E4M3 value / 256 for normals and subnormals alike, so the 256 goes into the scale. */
static float f8f(uint8_t b){ uint16_t h=(uint16_t)(((b&0x7F)<<7)|((b&0x80)<<8)); return _cvtsh_ss(h)*256.0f; }

/* ---------------------------------------------------------------- thread pool */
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
static const char*PNAME[32]={"qkvg","kprep","attn","oproj","router","pre","exp_gu","exp_d","post","head","copy"};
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
  int pin=numa||getenv("SPARK_PIN");
  for(int t=0;t<NT;t++){ int s=TNODE[t]; PINCPU[t]= pin ? CPUS[s][TLI[t]%NCPU[s]] : -1; }
  fprintf(stderr,"nodes %d:",NN); for(int s=0;s<NN;s++) fprintf(stderr," node%d %d cpus %d threads",s,NCPU[s],NTN[s]); fprintf(stderr," pinned %s\n",pin?"yes":"no"); }
static void* worker(void*a){ int tid=(int)(long)a; pin_self(tid);
  int seen=0; for(;;){ while(atomic_load_explicit(&JOBGEN.v,memory_order_acquire)==seen) _mm_pause(); seen=atomic_load(&JOBGEN.v); if(atomic_load(&QUIT)) return 0; JOB(tid); barrier(tid); } }
static void runp(void (*f)(int),int id){ double t0=PROF?now():0; JOB=f; atomic_fetch_add_explicit(&JOBGEN.v,1,memory_order_release); f(0); barrier(0);
  if(PROF){ PT[id]+=now()-t0; PCN[id]++; } }
static void split(long n,int tid,long*a,long*b){ *a=n*tid/NT; *b=n*(tid+1)/NT; }

/* ---------------------------------------------------------------- matrices */
#define QG 128
#define G4 32
enum { K_BF16, K_Q8, K_F8, K_MX4, K_F32 };
/* in memory: K_Q8 int8 + fp32 scale per 128; K_F8 E4M3 bytes + fp32 scale per 128 (block scale x 256, per row);
   K_MX4 packed E2M1 (low nibble = even element) + E8M0 byte per 32; K_F32 floats */
typedef struct { int kind, rows, cols, np; int rb[MAXN+1]; const uint8_t *w[MAXN], *s[MAXN]; const tens *tw, *ts; } mat;
static long rowbytes(int k,int cols){ return k==K_BF16?2L*cols:k==K_F32?4L*cols:k==K_MX4?cols/2:(long)cols; }
static long scalebytes(int k,int cols){ return (k==K_Q8||k==K_F8)?4L*(cols/QG):k==K_MX4?cols/G4:0; }
static inline const uint8_t* mrow(const mat*m,long r,const uint8_t**sc){ int h=0; while(r>=m->rb[h+1]) h++; long rr=r-m->rb[h];
  *sc = m->s[h] ? m->s[h]+rr*scalebytes(m->kind,m->cols) : 0; return m->w[h]+rr*rowbytes(m->kind,m->cols); }
static inline void msplit(const mat*m,int tid,long*a,long*b){
  if(NN>1 && m->np==NN){ int s=TNODE[tid]; long lo=m->rb[s], n=m->rb[s+1]-lo; *a=lo+n*TLI[tid]/NTN[s]; *b=lo+n*(TLI[tid]+1)/NTN[s]; }
  else split(m->rows,tid,a,b); }
static mat mk(tens*w,tens*s,int kind,int rows,int cols){ mat m; memset(&m,0,sizeof m); m.rows=rows; m.cols=cols; m.np=1; m.rb[1]=rows; m.w[0]=w->p; m.tw=w; m.ts=s; m.kind=kind;
  long need = kind==K_BF16?2L*rows*cols : kind==K_F32?4L*rows*cols : kind==K_MX4?(long)rows*cols/2 : (long)rows*cols;
  if(w->nb!=need){ fprintf(stderr,"%s: %ld bytes, expected %ld (%d x %d)\n",w->name,w->nb,need,rows,cols); die("matrix size mismatch"); }
  if(kind==K_MX4){ if(!s||s->nb!=(long)rows*cols/G4) die("mxfp4 scale size"); m.s[0]=s->p; }
  if(kind==K_F8){ if(!s||s->dt!=T_BF16||s->nb!=2L*((rows+127)/128)*((cols+127)/128)) die("fp8 block scale size"); }
  return m; }
static void rmsnorm(float*o,const float*x,const float*w,int n,float eps){ __m512d a0=_mm512_setzero_pd(), a1=_mm512_setzero_pd();
  for(int i=0;i<n;i+=16){ __m512 v=_mm512_loadu_ps(x+i); __m512d lo=_mm512_cvtps_pd(_mm512_castps512_ps256(v)), hi=_mm512_cvtps_pd(_mm512_extractf32x8_ps(v,1)); a0=_mm512_fmadd_pd(lo,lo,a0); a1=_mm512_fmadd_pd(hi,hi,a1); }
  double ss=_mm512_reduce_add_pd(_mm512_add_pd(a0,a1)); __m512 rv=_mm512_set1_ps((float)(1.0/sqrt(ss/n+eps)));
  if(w) for(int i=0;i<n;i+=16) _mm512_storeu_ps(o+i,_mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x+i),rv),_mm512_loadu_ps(w+i)));
  else for(int i=0;i<n;i+=16) _mm512_storeu_ps(o+i,_mm512_mul_ps(_mm512_loadu_ps(x+i),rv)); }
/* input-scaled norm: scale by w (already 1+w) first, then normalise */
static void isnorm(float*o,const float*x,const float*w,int n,float eps){ for(int i=0;i<n;i++) o[i]=x[i]*w[i]; rmsnorm(o,o,0,n,eps); }
static inline float dot_f32(const float*w,const float*x,int n){ __m512 acc=_mm512_setzero_ps(); for(int i=0;i<n;i+=16) acc=_mm512_fmadd_ps(_mm512_loadu_ps(w+i),_mm512_loadu_ps(x+i),acc); return _mm512_reduce_add_ps(acc); }

/* ---------------------------------------------------------------- model */
typedef struct { mat q,k,v,o,g, rt, pre, post; mat ex[NE][3];
  float in_n[D], pf_n[D], pff_n[D], ra1[D], rb1[D], ra2[D], rb2[D], pre_n[ME], pexn[ME], rbias[NE]; } layer;
static layer*LY; static const uint16_t*EMB; static mat LMH; static float NORM[D]; static int HAVE_HEAD;
static int MAXP=16384, NLRUN=NL;
static float *KC,*VC;   /* [NL][MAXP][KVD] */
static float INVF[HD/2];
static void onep(tens*t,float*o,int n){ tof32(t,o,n); for(int i=0;i<n;i++) o[i]+=1.0f; }
static void rgate(tens*t,float*a,float*b){ float g[D]; tof32(t,g,D); for(int i=0;i<D;i++){ float w=g[i]/RGT, be=1.0f/(1.0f+expf(-w)), sm=1.0f/(1.0f+expf(w)); float al=sm*(1.0f+be); if(al<1e-3f) al=1e-3f; a[i]=sqrtf(al); b[i]=be; } }
static tens* EMBT;
static void bind(void){
  LY=calloc(NL,sizeof(layer)); if(!LY) die("layer alloc");
  EMBT=TQ("model.language_model.embed_tokens.weight"); if(EMBT->dt!=T_BF16||EMBT->nb!=2L*VOCAB*D) die("embedding shape"); EMB=(const uint16_t*)EMBT->p; WF[EMBT->fi].keep=1;
  HAVE_HEAD = NLRUN==NL; if(HAVE_HEAD){ LMH=mk(TQ("lm_head.weight"),0,K_BF16,VOCAB,D); tof32(TQ("model.language_model.norm.weight"),NORM,D); }
  for(int l=0;l<NLRUN;l++){ layer*y=&LY[l]; char pre[64]; snprintf(pre,sizeof pre,"model.language_model.layers.%d.",l);
#define NM(s) TQ("%s" s,pre)
#define F8M(nm,r,c) mk(NM(nm ".weight"),NM(nm ".weight_scale"),K_F8,r,c)
    y->q=F8M("self_attn.q_proj",QD,D); y->k=F8M("self_attn.k_proj",KVD,D); y->v=F8M("self_attn.v_proj",KVD,D);
    y->o=F8M("self_attn.o_proj",D,QD); y->g=F8M("self_attn.gate_proj",QD,D);
    y->pre=F8M("mlp.pre_expert_proj",ME,D); y->post=F8M("mlp.post_expert_proj",D,ME);
    tens*r=NM("mlp.gate.weight"); if(r->dt!=T_F32) die("router is not F32"); y->rt=mk(r,0,K_F32,NE,D); tof32(NM("mlp.gate.e_score_correction_bias"),y->rbias,NE);
    onep(NM("input_layernorm.weight"),y->in_n,D); onep(NM("pre_feedforward_layernorm.weight"),y->pf_n,D); onep(NM("post_feedforward_layernorm.weight"),y->pff_n,D);
    onep(NM("mlp.pre_expert_norm.weight"),y->pre_n,ME); onep(NM("mlp.experts.post_expert_norm.weight"),y->pexn,ME);
    rgate(NM("post_attention_residual_gate.gate"),y->ra1,y->rb1); rgate(NM("post_feedforward_residual_gate.gate"),y->ra2,y->rb2);
    const char*mn[3]={"gate_proj","up_proj","down_proj"};
    for(int e=0;e<NE;e++) for(int j=0;j<3;j++){ char b[200]; snprintf(b,sizeof b,"%smlp.experts.%d.%s.",pre,e,mn[j]);
      tens*w=TQ("%sweight_packed",b), *s=TQ("%sweight_scale",b); if(w->dt!=T_U8||s->dt!=T_U8) die("experts are not MXFP4 (U8 codes + U8 scales)");
      y->ex[e][j]=mk(w,s,K_MX4,j<2?FE:ME,j<2?ME:FE); }
#undef F8M
#undef NM
  }
  for(int i=0;i<HD/2;i++) INVF[i]=(float)pow((double)ROPE_THETA,-2.0*i/HD);
  KC=calloc((long)NLRUN*MAXP*KVD,4); VC=calloc((long)NLRUN*MAXP*KVD,4); if(!KC||!VC) die("KV cache allocation failed"); }

/* ---------------------------------------------------------------- relocation into per-node arenas, file by file */
typedef struct { uint8_t*dst; const uint8_t*src; long n; int op, rows, cols, r0; const uint16_t*bsc; float*dsc; } task;   /* op 0 copy, 1 bf16->q8, 2 fp8 scales */
static task*TK[MAXN]; static long NTK[MAXN], CTK[MAXN];
static uint8_t*AR[MAXN]; static long ARU[MAXN], ARS[MAXN]; static long RELOC_BYTES;
static int USE_NUMA, CONSUME, NOCOPY;
static uint8_t* aalloc(int s,long n){ long o=(ARU[s]+63)&~63L; ARU[s]=o+n; if(ARU[s]>ARS[s]) die("arena full"); return AR[s]+o; }
static void addtask(int s,task t){ if(NTK[s]==CTK[s]){ CTK[s]=CTK[s]?CTK[s]*2:4096; TK[s]=realloc(TK[s],CTK[s]*sizeof(task)); } TK[s][NTK[s]++]=t; }
static void relocate(mat*m,int to){
  int parts=USE_NUMA?NN:1; int kind=m->kind==K_BF16?to:m->kind;
  long srb=rowbytes(m->kind,m->cols), drb=rowbytes(kind,m->cols), dsb=scalebytes(kind,m->cols), ssb=m->kind==K_MX4?scalebytes(K_MX4,m->cols):0;
  mat n=*m; n.kind=kind; n.np=parts; for(int h=0;h<=parts;h++) n.rb[h]=(int)((long)m->rows*h/parts);
  for(int h=0;h<parts;h++){ int r0=n.rb[h], r1=n.rb[h+1], nr=r1-r0;
    uint8_t*dw=aalloc(h,drb*nr), *ds=dsb?aalloc(h,dsb*nr):0; n.w[h]=dw; n.s[h]=ds; RELOC_BYTES+=drb*nr+dsb*nr;
    long cr=(4L<<20)/srb; if(cr<1) cr=1;
    for(long r=r0;r<r1;r+=cr){ long e=r+cr<r1?r+cr:r1;
      if(kind==K_Q8) addtask(h,(task){dw+(r-r0)*drb, m->w[0]+r*srb, 0, 1, (int)(e-r), m->cols, 0,0, (float*)(ds+(r-r0)*dsb)});
      else { addtask(h,(task){dw+(r-r0)*drb, m->w[0]+r*srb, (e-r)*srb, 0,0,0,0,0,0});
        if(kind==K_F8) addtask(h,(task){0,0,0, 2, (int)(e-r), m->cols, (int)r, (const uint16_t*)m->ts->p, (float*)(ds+(r-r0)*dsb)});
        if(kind==K_MX4) addtask(h,(task){ds+(r-r0)*dsb, m->s[0]+r*ssb, (e-r)*ssb, 0,0,0,0,0,0}); } } }
  *m=n; }
static void q8_rows(const task*t){ const uint16_t*src=(const uint16_t*)t->src; int8_t*dst=(int8_t*)t->dst;
  for(int r=0;r<t->rows;r++) for(int g=0;g<t->cols;g+=QG){ const uint16_t*w=src+(long)r*t->cols+g; float amax=0;
      for(int i=0;i<QG;i++){ float a=fabsf(bf2f(w[i])); if(a>amax) amax=a; }
      float sc=amax/127.0f, inv=amax>0?127.0f/amax:0; t->dsc[(long)r*(t->cols/QG)+g/QG]=sc;
      for(int i=0;i<QG;i++){ long q=lrintf(bf2f(w[i])*inv); if(q>127) q=127; if(q<-127) q=-127; dst[(long)r*t->cols+g+i]=(int8_t)q; } } }
static void f8_scales(const task*t){ int nb=t->cols/QG; for(int r=0;r<t->rows;r++){ const uint16_t*bs=t->bsc+(long)((t->r0+r)/128)*nb; for(int c=0;c<nb;c++) t->dsc[(long)r*nb+c]=bf2f(bs[c])*256.0f; } }
static void j_copy(int tid){ int s=TNODE[tid]; int li=TLI[tid], nt=NTN[s];
  for(long i=li;i<NTK[s];i+=nt){ const task*t=&TK[s][i]; if(t->op==1) q8_rows(t); else if(t->op==2) f8_scales(t); else memcpy(t->dst,t->src,t->n); } }
typedef struct { mat*m; int to, last; } rjob;
static int cmprj(const void*a,const void*b){ return ((const rjob*)a)->last-((const rjob*)b)->last; }
static void relocate_all(void){
  int njob=0, cap=NLRUN*(8+3*NE)+2; rjob*J=malloc(sizeof(rjob)*cap); long total=0;
#define ADD(M,TO) do{ mat*_m=(M); int _l=_m->tw->fi; if(_m->ts&&_m->ts->fi>_l) _l=_m->ts->fi; J[njob++]=(rjob){_m,(TO),_l}; \
    total+=rowbytes((TO)==K_BF16?_m->kind:(TO),_m->cols)*(long)_m->rows+scalebytes((TO)==K_BF16?_m->kind:(TO),_m->cols)*(long)_m->rows; \
    if(WF[_m->tw->fi].maxuse<_l) WF[_m->tw->fi].maxuse=_l; if(_m->ts&&WF[_m->ts->fi].maxuse<_l) WF[_m->ts->fi].maxuse=_l; }while(0)
  if(HAVE_HEAD) ADD(&LMH,K_Q8);
  for(int l=0;l<NLRUN;l++){ layer*y=&LY[l]; mat*ms[8]={&y->q,&y->k,&y->v,&y->o,&y->g,&y->rt,&y->pre,&y->post}; for(int i=0;i<8;i++) ADD(ms[i],K_BF16);
    if(!NOCOPY) for(int e=0;e<NE;e++) for(int j=0;j<3;j++) ADD(&y->ex[e][j],K_BF16); }
#undef ADD
  qsort(J,njob,sizeof(rjob),cmprj);
  int parts=USE_NUMA?NN:1;
  for(int s=0;s<parts;s++){ ARS[s]=total/parts+(1L<<30); AR[s]=mmap(0,ARS[s],PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_NORESERVE,-1,0);
    if(AR[s]==MAP_FAILED) die("arena mmap failed"); madvise(AR[s],ARS[s],MADV_HUGEPAGE); }
  double t0=now(); long freed=0;
  for(int i=0;i<njob;){ int f=J[i].last; int j=i; for(;j<njob && J[j].last==f;j++) relocate(J[j].m,J[j].to);
    runp(j_copy,10); for(int s=0;s<MAXN;s++) NTK[s]=0; i=j;
    if(CONSUME) for(int g=0;g<NWF;g++){ wfile*w=&WF[g]; if(w->gone||w->keep||w->maxuse>f) continue; if(w->maxuse<0 && g>f) continue;
        munmap(w->base,w->size); unlink(w->path); w->gone=1; freed+=w->size; } }
  fprintf(stderr,"relocated %.1f GB (%s, %s) in %.1fs, %.1f GB of files released\n",RELOC_BYTES/1e9,NOCOPY?"experts in place":"all",USE_NUMA?"per-node":"single arena",now()-t0,freed/1e9); }

/* ---------------------------------------------------------------- kernels: one weight row times N inputs */
#define NB 8
static inline __attribute__((always_inline)) void q8_multi(const int8_t*w,const float*sc,const float*const*xs,const int N,int cols,float*out){
  __m512 acc[NB]; for(int t=0;t<N;t++) acc[t]=_mm512_setzero_ps();
  for(int g=0;g<cols;g+=QG){ __m512 p[NB]; for(int t=0;t<N;t++) p[t]=_mm512_setzero_ps();
    for(int i=0;i<QG;i+=16){ __m512 wv=_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(w+g+i))));
      for(int t=0;t<N;t++) p[t]=_mm512_fmadd_ps(wv,_mm512_loadu_ps(xs[t]+g+i),p[t]); }
    __m512 s=_mm512_set1_ps(sc[g/QG]); for(int t=0;t<N;t++) acc[t]=_mm512_fmadd_ps(p[t],s,acc[t]); }
  for(int t=0;t<N;t++) out[t]=_mm512_reduce_add_ps(acc[t]); }
static inline __m512 f8x16(const uint8_t*p){ __m256i b=_mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)p));
  __m256i h=_mm256_or_si256(_mm256_slli_epi16(_mm256_and_si256(b,_mm256_set1_epi16(0x7F)),7),_mm256_slli_epi16(_mm256_and_si256(b,_mm256_set1_epi16(0x80)),8));
  return _mm512_cvtph_ps(h); }
static inline __attribute__((always_inline)) void f8_multi(const uint8_t*w,const float*sc,const float*const*xs,const int N,int cols,float*out){
  __m512 acc[NB]; for(int t=0;t<N;t++) acc[t]=_mm512_setzero_ps();
  for(int g=0;g<cols;g+=QG){ __m512 p[NB]; for(int t=0;t<N;t++) p[t]=_mm512_setzero_ps();
    for(int i=0;i<QG;i+=16){ __m512 wv=f8x16(w+g+i); for(int t=0;t<N;t++) p[t]=_mm512_fmadd_ps(wv,_mm512_loadu_ps(xs[t]+g+i),p[t]); }
    __m512 s=_mm512_set1_ps(sc[g/QG]); for(int t=0;t<N;t++) acc[t]=_mm512_fmadd_ps(p[t],s,acc[t]); }
  for(int t=0;t<N;t++) out[t]=_mm512_reduce_add_ps(acc[t]); }
static inline __attribute__((always_inline)) void f32_multi(const float*w,const float*const*xs,const int N,int cols,float*out){
  __m512 acc[NB]; for(int t=0;t<N;t++) acc[t]=_mm512_setzero_ps();
  for(int i=0;i<cols;i+=16){ __m512 wv=_mm512_loadu_ps(w+i); for(int t=0;t<N;t++) acc[t]=_mm512_fmadd_ps(wv,_mm512_loadu_ps(xs[t]+i),acc[t]); }
  for(int t=0;t<N;t++) out[t]=_mm512_reduce_add_ps(acc[t]); }
static inline __attribute__((always_inline)) void bf_multi(const uint16_t*w,const float*const*xs,const int N,int cols,float*out){
  __m512 acc[NB]; for(int t=0;t<N;t++) acc[t]=_mm512_setzero_ps();
  for(int i=0;i<cols;i+=16){ __m512 wv=_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(w+i))),16));
    for(int t=0;t<N;t++) acc[t]=_mm512_fmadd_ps(wv,_mm512_loadu_ps(xs[t]+i),acc[t]); }
  for(int t=0;t<N;t++) out[t]=_mm512_reduce_add_ps(acc[t]); }
/* MXFP4 row: 16 bytes = 32 elements (low nibble even, high odd), one E8M0 scale (2^(s-127)); xe/xo = even/odd inputs */
static inline __attribute__((always_inline)) void mx_multi(const uint8_t*c,const uint8_t*s8,const float*const*xe,const float*const*xo,const int N,int cols,float*out){
  const __m512 lut=_mm512_loadu_ps(E2M1); const __m512i m15=_mm512_set1_epi32(15); __m512 acc[NB]; for(int t=0;t<N;t++) acc[t]=_mm512_setzero_ps();
  for(int b=0;b<cols;b+=32){ __m512i e=_mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(c+b/2)));
    uint32_t sb=(uint32_t)s8[b/32]<<23; float sf; memcpy(&sf,&sb,4); __m512 s=_mm512_set1_ps(sf);
    __m512 lo=_mm512_mul_ps(_mm512_permutexvar_ps(_mm512_and_si512(e,m15),lut),s), hi=_mm512_mul_ps(_mm512_permutexvar_ps(_mm512_srli_epi32(e,4),lut),s);
    for(int t=0;t<N;t++) acc[t]=_mm512_fmadd_ps(hi,_mm512_loadu_ps(xo[t]+b/2),_mm512_fmadd_ps(lo,_mm512_loadu_ps(xe[t]+b/2),acc[t])); }
  for(int t=0;t<N;t++) out[t]=_mm512_reduce_add_ps(acc[t]); }
#define NSW(F,...) switch(N){ case 1: F(__VA_ARGS__,1,cols,out); break; case 2: F(__VA_ARGS__,2,cols,out); break; case 3: F(__VA_ARGS__,3,cols,out); break; case 4: F(__VA_ARGS__,4,cols,out); break; \
  case 5: F(__VA_ARGS__,5,cols,out); break; case 6: F(__VA_ARGS__,6,cols,out); break; case 7: F(__VA_ARGS__,7,cols,out); break; default: F(__VA_ARGS__,8,cols,out); }
static void q8_n(const int8_t*w,const float*sc,const float*const*xs,int N,int cols,float*out){ NSW(q8_multi,w,sc,xs) }
static void f8_n(const uint8_t*w,const float*sc,const float*const*xs,int N,int cols,float*out){ NSW(f8_multi,w,sc,xs) }
static void f32_n(const float*w,const float*const*xs,int N,int cols,float*out){ NSW(f32_multi,w,xs) }
static void bf_n(const uint16_t*w,const float*const*xs,int N,int cols,float*out){ NSW(bf_multi,w,xs) }
static void mx_n(const uint8_t*c,const uint8_t*s8,const float*const*xe,const float*const*xo,int N,int cols,float*out){ NSW(mx_multi,c,s8,xe,xo) }

/* ---------------------------------------------------------------- batched forward: up to NB tokens per pass */
static int BN, BPOS, CL;
static float BX[NB][D], BH[NB][D], BQ[NB][QD], BK[NB][KVD], BV[NB][KVD], BG[NB][QD], BATT[NB][QD], BA[NB][D], BM[NB][D], BER[NB][NE];
static float BZ[NB][ME], BZE[NB][ME/2], BZO[NB][ME/2], BEXE[NB][TOPK][FE/2], BEXO[NB][TOPK][FE/2], BED[NB][TOPK][ME], BACC[NB][ME];
static float BRC[NB][HD/2], BRS[NB][HD/2]; static float*BL;
static int BSEL[NB][TOPK]; static float BSW[NB][TOPK];
static int UE[NE], UN, UNT[NE], UT[NE][NB], UK[NE][NB]; static long UNION_SUM, UNION_LAYERS;
static const float *BHP[NB], *BATTP[NB], *BZP[NB], *BACCP[NB];
static void rowdot(const mat*m,long r,const float*const*xs,float*o){ const uint8_t*sc; const uint8_t*w=mrow(m,r,&sc);
  switch(m->kind){ case K_F8: f8_n(w,(const float*)sc,xs,BN,m->cols,o); break; case K_Q8: q8_n((const int8_t*)w,(const float*)sc,xs,BN,m->cols,o); break;
    case K_F32: f32_n((const float*)w,xs,BN,m->cols,o); break; case K_BF16: bf_n((const uint16_t*)w,xs,BN,m->cols,o); break; default: die("rowdot kind"); } }
static void mrun_b(const mat*m,int tid,const float*const*xs,float*out0,long ostride){ long a,b; msplit(m,tid,&a,&b); float o[NB];
  for(long r=a;r<b;r++){ rowdot(m,r,xs,o); for(int t=0;t<BN;t++) out0[t*ostride+r]=o[t]; } }
static void jb_qkvg(int tid){ layer*y=&LY[CL]; mrun_b(&y->q,tid,BHP,&BQ[0][0],QD); mrun_b(&y->k,tid,BHP,&BK[0][0],KVD); mrun_b(&y->v,tid,BHP,&BV[0][0],KVD); mrun_b(&y->g,tid,BHP,&BG[0][0],QD); }
static void rope_tok(float*v,int t){ for(int i=0;i<HD/2;i++){ float c=BRC[t][i], s=BRS[t][i], a=v[i], b=v[i+HD/2]; v[i]=a*c-b*s; v[i+HD/2]=b*c+a*s; } }
static void jb_kprep(int tid){ long a,b; split((long)BN*NKV,tid,&a,&b); int full=full_layer(CL);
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
    float ov[HD] __attribute__((aligned(64))); for(int j=0;j<HD/16;j++) _mm512_storeu_ps(ov+16*j,o[j]); rmsnorm(ov,ov,0,HD,EPS);
    for(int i=0;i<HD;i++){ float g=BG[t][h*HD+i]; BATT[t][h*HD+i]=ov[i]/(1.0f+expf(-g)); } } }
static void jb_oproj(int tid){ layer*y=&LY[CL]; mrun_b(&y->o,tid,BATTP,&BA[0][0],D); }
static void jb_router(int tid){ layer*y=&LY[CL]; mrun_b(&y->rt,tid,BHP,&BER[0][0],NE); }
static void jb_pre(int tid){ layer*y=&LY[CL]; mrun_b(&y->pre,tid,BHP,&BZ[0][0],ME); }
static void jb_post(int tid){ layer*y=&LY[CL]; mrun_b(&y->post,tid,BACCP,&BM[0][0],D); }
static void jb_exp_gu(int tid){ layer*y=&LY[CL];
  for(int u=0;u<UN;u++){ const mat*mg=&y->ex[UE[u]][0], *mu=&y->ex[UE[u]][1]; int m=UNT[u]; const float*xe[NB], *xo[NB];
    for(int j=0;j<m;j++){ xe[j]=BZE[UT[u][j]]; xo[j]=BZO[UT[u][j]]; }
    long a,b; msplit(mg,tid,&a,&b); float g[NB], uu[NB];
    for(long i=a;i<b;i++){ const uint8_t*s1; const uint8_t*w1=mrow(mg,i,&s1); const uint8_t*s2; const uint8_t*w2=mrow(mu,i,&s2);
      mx_n(w1,s1,xe,xo,m,ME,g); mx_n(w2,s2,xe,xo,m,ME,uu);
      for(int j=0;j<m;j++){ int t=UT[u][j], k=UK[u][j]; float act=(g[j]/(1.0f+expf(-g[j])))*uu[j]; if(i&1) BEXO[t][k][i>>1]=act; else BEXE[t][k][i>>1]=act; } } } }
static void jb_exp_d(int tid){ layer*y=&LY[CL];
  for(int u=0;u<UN;u++){ const mat*m=&y->ex[UE[u]][2]; int mm=UNT[u]; const float*xe[NB], *xo[NB];
    for(int j=0;j<mm;j++){ int t=UT[u][j], k=UK[u][j]; xe[j]=BEXE[t][k]; xo[j]=BEXO[t][k]; }
    long a,b; msplit(m,tid,&a,&b); float d[NB];
    for(long r=a;r<b;r++){ const uint8_t*sc; const uint8_t*w=mrow(m,r,&sc); mx_n(w,sc,xe,xo,mm,FE,d); for(int j=0;j<mm;j++) BED[UT[u][j]][UK[u][j]][r]=d[j]; } } }
static void jb_head(int tid){ mrun_b(&LMH,tid,BHP,BL,VOCAB); }
static void stats(const char*tag,int l,const float*v,int n){ double s=0,s2=0; for(int i=0;i<n;i++){ s+=v[i]; s2+=(double)v[i]*v[i]; }
  printf("S %s %d sum %.6e rms %.6e v0 %.6e v1 %.6e v2 %.6e v3 %.6e\n",tag,l,s,sqrt(s2/n),v[0],v[1],v[2],v[3]); }
static void route(layer*y,const float*er,int*sel,float*sw){
  float sc[NE], ch[NE]; for(int e=0;e<NE;e++){ sc[e]=1.0f/(1.0f+expf(-er[e]*OUTMUL)); ch[e]=sc[e]+y->rbias[e]; }
  int used[NE]={0}; for(int t=0;t<TOPK;t++){ int bi=-1; for(int e=0;e<NE;e++) if(!used[e] && (bi<0||ch[e]>ch[bi])) bi=e; used[bi]=1; sel[t]=bi; sw[t]=sc[bi]; }
  float s=0; for(int t=0;t<TOPK;t++) s+=sw[t]; for(int t=0;t<TOPK;t++) sw[t]/=(s+1e-15f); }
static void gres(float*x,const float*a,const float*al,const float*be){ for(int i=0;i<D;i++) x[i]=al[i]*x[i]+be[i]*a[i]; }
static void forward_batch(const int*toks,int n,int pos,int want){
  BN=n; BPOS=pos; int dump=getenv("SPARK_DUMP")!=0;
  for(int t=0;t<n;t++){ const uint16_t*e=EMB+(long)toks[t]*D; for(int i=0;i<D;i++) BX[t][i]=bf2f(e[i]); rmsnorm(BX[t],BX[t],0,D,EPS);
    BHP[t]=BH[t]; BATTP[t]=BATT[t]; BZP[t]=BZ[t]; BACCP[t]=BACC[t];
    for(int i=0;i<HD/2;i++){ double ang=(double)(pos+t)*INVF[i]; BRC[t][i]=(float)cos(ang); BRS[t][i]=(float)sin(ang); } }
  for(int l=0;l<NLRUN;l++){ CL=l; layer*y=&LY[l];
    for(int t=0;t<n;t++) rmsnorm(BH[t],BX[t],y->in_n,D,EPS);
    runp(jb_qkvg,0); runp(jb_kprep,1); runp(jb_attn,2); runp(jb_oproj,3);
    for(int t=0;t<n;t++){ rmsnorm(BA[t],BA[t],0,D,PEPS); gres(BX[t],BA[t],y->ra1,y->rb1); }
    for(int t=0;t<n;t++) rmsnorm(BH[t],BX[t],y->pf_n,D,EPS);
    runp(jb_router,4); runp(jb_pre,5);
    static int UIDX[NE]; for(int e=0;e<NE;e++) UIDX[e]=-1; UN=0;
    for(int t=0;t<n;t++){ route(y,BER[t],BSEL[t],BSW[t]); rmsnorm(BZ[t],BZ[t],y->pre_n,ME,EPS); for(int i=0;i<ME/2;i++){ BZE[t][i]=BZ[t][2*i]; BZO[t][i]=BZ[t][2*i+1]; }
      for(int k=0;k<TOPK;k++){ int e=BSEL[t][k]; int u=UIDX[e]; if(u<0){ u=UIDX[e]=UN++; UE[u]=e; UNT[u]=0; } UT[u][UNT[u]]=t; UK[u][UNT[u]]=k; UNT[u]++; } }
    UNION_SUM+=UN; UNION_LAYERS++;
    if(dump && want){ int t=n-1; printf("E %d",l); for(int k=0;k<TOPK;k++) printf(" %d",BSEL[t][k]); for(int k=0;k<TOPK;k++) printf(" %.4f",BSW[t][k]); printf("\n"); }
    runp(jb_exp_gu,6); runp(jb_exp_d,7);
    for(int t=0;t<n;t++){ memset(BACC[t],0,sizeof BACC[t]); for(int k=0;k<TOPK;k++){ float d[ME] __attribute__((aligned(64))); isnorm(d,BED[t][k],y->pexn,ME,PEPS); float w=BSW[t][k]; for(int i=0;i<ME;i++) BACC[t][i]+=w*d[i]; } }
    runp(jb_post,8);
    for(int t=0;t<n;t++){ isnorm(BM[t],BM[t],y->pff_n,D,PEPS); gres(BX[t],BM[t],y->ra2,y->rb2); }
    if(dump && want) stats("x",l,BX[n-1],D); }
  if(!HAVE_HEAD || !want) return;
  for(int t=0;t<n;t++) rmsnorm(BH[t],BX[t],NORM,D,EPS);
  runp(jb_head,9); }
static int argmax_b(int t){ const float*L=BL+(long)t*VOCAB; int best=0; for(int i=1;i<VOCAB;i++) if(L[i]>L[best]) best=i; return best; }
static float capped(float v){ return SOFTCAP*tanhf(v*OUTMUL/SOFTCAP); }
static void topk_print(int t,int k){ const float*L=BL+(long)t*VOCAB; int idx[16]; float val[16]; int n=0;
  for(int i=0;i<VOCAB;i++){ float v=capped(L[i]); if(n<k||v>val[n-1]){ int j=n<k?n++:k-1; while(j>0&&val[j-1]<v){ val[j]=val[j-1]; idx[j]=idx[j-1]; j--; } val[j]=v; idx[j]=i; } }
  printf("TOP"); for(int j=0;j<n;j++) printf(" %d:%.4f",idx[j],val[j]); printf("\n"); }
static int MING=1;
static int draft(const int*h,int L,int K,int*out){ for(int g=3;g>=MING;g--){ if(L<g+1) continue;
    for(int j=L-g-1;j>=0;j--){ int ok=1; for(int i=0;i<g;i++) if(h[j+i]!=h[L-g+i]){ ok=0; break; } if(!ok) continue;
      int n=0; for(int i=j+g;i<L && n<K;i++) out[n++]=h[i]; if(n>0) return n; } } return 0; }
static int is_eos(int t){ return t==EOS1||t==EOS2; }

/* one prompt: the first `keep` positions of the K/V cache already hold this prompt's prefix */
/* [SPARK-V2] SPARK_TMAX=seconds: if the model is still thinking when the time is up, close the thought for it
   ("<|eom|><|start|>assistant to=user<|message|>") so it writes its answer from what it has; SPARK_ANS = tokens left for that answer */
static double TMAX; static int ANS=2500;
static const int FORCE[6]={200007,200022,140680,328,76976,200023};
static void run_prompt(const int*toks,int np,int keep,int ngen,int SPEC){
  double t0=now(); int pos=keep; if(keep>=np) keep=pos=np-1;
  for(int i=keep;i<np;i+=NB){ int n=np-i<NB?np-i:NB; forward_batch(toks+i,n,pos,i+n==np); pos+=n; }
  double tp=now()-t0; if(!HAVE_HEAD){ printf("done: %d prompt tokens through %d layers in %.2fs\n",np,NLRUN,tp); return; }
  int last=(np-keep-1)%NB; topk_print(last,10); int y=argmax_b(last);
  printf("prompt %d tokens (%d new) in %.2fs (%.2f t/s, batched %d)\nT %d\n",np,np-keep,tp,(np-keep)/tp,NB,y);
  int*hist=malloc(sizeof(int)*(np+ngen+NB+8)); memcpy(hist,toks,sizeof(int)*np); int L=np; hist[L++]=y;
  memset(PT,0,sizeof PT); memset(PCN,0,sizeof PCN); UNION_SUM=UNION_LAYERS=0;
  double tg=now(); int ng=0, passes=0, drafted=0, accepted=0, eos=is_eos(y), kcur=SPEC, answering=(y==76976), forced=0;
  while(ng<ngen-1 && pos+NB<MAXP && !eos){
    if(TMAX>0 && !answering && now()-tg>TMAX){   /* time is up while thinking: close the thought, then the answer */
      int b[7]; b[0]=y; for(int i=0;i<6;i++) b[1+i]=FORCE[i]; forward_batch(b,7,pos,1); passes++; pos+=7;
      for(int i=0;i<6;i++){ printf("T %d\n",FORCE[i]); hist[L++]=FORCE[i]; ng++; }
      y=argmax_b(6); printf("T %d\n",y); hist[L++]=y; ng++; answering=1; forced=1; if(ngen-ng>ANS) ngen=ng+ANS; if(is_eos(y)) eos=1;
      printf("FORCED thought closed after %.0fs\n",now()-tg); continue; }
    int d[NB]; int kd=SPEC?draft(hist,L,kcur,d):0; int b[NB]; b[0]=y; for(int i=0;i<kd;i++) b[1+i]=d[i];
    forward_batch(b,1+kd,pos,1); passes++; drafted+=kd;
    int acc=0; while(acc<kd && argmax_b(acc)==d[acc]) acc++;
    for(int i=0;i<acc && ng<ngen-1;i++){ printf("T %d\n",d[i]); hist[L++]=d[i]; ng++; if(d[i]==76976) answering=1; if(is_eos(d[i])){ eos=1; acc=i+1; break; } }
    accepted+=acc; pos+=1+acc; if(ng>=ngen-1||eos) break;
    if(kd){ if(acc==kd && kcur<SPEC) kcur++; else if(acc==0) kcur=1; }
    y=argmax_b(acc); printf("T %d\n",y); hist[L++]=y; ng++; if(y==76976) answering=1; if(is_eos(y)) eos=1; }
  double tw=now()-tg;
  if(forced) printf("(the thought was closed by the time limit)\n");
  printf("gen %d tokens in %.2fs (%.2f t/s) | %d passes, %.2f tokens/pass, drafts %d accepted %d (%.0f%%), experts per layer %.1f\n",
    ng,tw,ng/tw,passes,passes?(double)ng/passes:0,drafted,accepted,drafted?100.0*accepted/drafted:0,UNION_LAYERS?(double)UNION_SUM/UNION_LAYERS:0);
  if(PROF&&passes){ printf("PROF per pass (us):"); for(int i=0;i<10;i++) if(PCN[i]) printf(" %s %.0f",PNAME[i],PT[i]/passes*1e6); printf("\n"); }
  free(hist); }

int main(int c,char**v){
  setvbuf(stdout,0,_IONBF,0);
  if(c<4){ fprintf(stderr,"usage: engine_spark DIR NT JOBS\n"); return 1; }
  NT=atoi(v[2]); if(NT<1) NT=1; if(NT>512) NT=512;
  MAXP=envi("SPARK_MAXP",16384); NLRUN=envi("SPARK_LAYERS",NL); if(NLRUN>NL) NLRUN=NL;
  USE_NUMA=envi("SPARK_NUMA",0); CONSUME=envi("SPARK_CONSUME",0); NOCOPY=envi("SPARK_NOCOPY",0); if(NOCOPY) CONSUME=0;   /* experts in place: the files must stay */ PROF=envi("SPARK_PROF",0); MING=envi("SPARK_MING",1); TMAX=envi("SPARK_TMAX",0); ANS=envi("SPARK_ANS",2500);
  int SPEC=envi("SPARK_SPEC",0); if(SPEC>NB-1) SPEC=NB-1; if(SPEC<0) SPEC=0;
  fprintf(stderr,"engine_spark v2: threads %d, per-node %s, consume %s, experts %s\n",NT,USE_NUMA?"on":"off",CONSUME?"on":"off",NOCOPY?"in place":"copied");
  setup_nodes(USE_NUMA);
  pthread_t th[512]; for(int t=1;t<NT;t++) pthread_create(&th[t],0,worker,(void*)(long)t);
  pin_self(0);
  load_dir(v[1]); double tb=now(); bind(); fprintf(stderr,"bound %d layers in %.1fs\n",NLRUN,now()-tb);
  relocate_all();
  BL=malloc(sizeof(float)*NB*(long)VOCAB);
  FILE*jf=fopen(v[3],"r"); if(!jf) die("cannot open JOBS"); static char line[1<<22]; int*prev=0, nprev=0, jn=0;
  while(fgets(line,sizeof line,jf)){ char*p=line; int ngen=strtol(p,&p,10); int cap=4096, np=0; int*toks=malloc(4L*cap);
    for(;;){ while(*p==' ') p++; if(*p<'0'||*p>'9') break; if(np==cap){ cap*=2; toks=realloc(toks,4L*cap); } toks[np++]=strtol(p,&p,10); }
    if(np<1){ free(toks); continue; }
    int keep=0; while(keep<np && keep<nprev && toks[keep]==prev[keep]) keep++; keep=keep/NB*NB;
    printf("J %d prompt %d tokens, %d shared with the previous prompt\n",jn++,np,keep);
    run_prompt(toks,np,keep,ngen,SPEC); free(prev); prev=toks; nprev=np; }
  atomic_store(&QUIT,1); atomic_fetch_add(&JOBGEN.v,1); return 0; }
