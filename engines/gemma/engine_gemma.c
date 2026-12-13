// engine_gemma.c -- Gemma 4 31B (Google, dense, 60 layers, QAT Q4_0) CPU inference. Generic loader/kernels from engine2.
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
#include <linux/mman.h>
#include <immintrin.h>

void q4k_matvec(const uint8_t*,const int8_t*,const int16_t*,const float*,float*,long,long);
void q6k_matvec(const uint8_t*,const int8_t*,const int16_t*,const float*,float*,long,long);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static inline float h2f(uint16_t h){ return _cvtsh_ss(h); }
static inline float bf2f(uint16_t h){ uint32_t u=(uint32_t)h<<16; float f; memcpy(&f,&u,4); return f; }

// ---------------- model constants (checked against the GGUF at load)
#if defined(E2B)
// [E2B-V1] 15 Nov 2026, operator: "let's see what we can do with the smallest E2B wired to our rack set ... as fast as you
// can make it run, with our handwritten assembly". Gemma 4 E2B: 35 layers of 1536, one K/V head (256 wide on the
// sliding-window layers, 512 on the global ones), MLP 6144 wide on layers 0-14 and 12288 on 15-34. Two things the big
// Gemmas do not have: (1) layers 15-34 own no keys or values: they read the cache of layer 13 (sliding) or 14 (global);
// (2) per-layer embeddings: every token also looks up a 35 x 256 vector (Q6_K table) that is mixed with a projection of the
// embedding, and every layer adds gelu(inp_gate . x) * that vector, projected back to 1536 and normed. Numerics follow
// llama.cpp's gemma4 graph. Build with -DE2B.
#define NL 35
#define D 1536
#define FF 12288          // the widest MLP (layers 15-34); each layer uses its own width
#define NH 8
#define NKVS 1
#define NKVG 1
#define PLD 256           // per-layer embedding width
#define NLKV 15           // layers 0-14 own their K/V; 15-34 share
#elif defined(G26)
// [MOE-V1] 13 Nov 2026, operator: Gemma 4 26B A4B (mixture of experts: 25.2B weights, 3.8B used per token) on this engine.
// Same layer plan as the 31B (5 sliding-window layers, then 1 global), smaller, and every layer has BOTH a dense MLP and a
// mixture of 128 experts (8 chosen per token by a softmax router), their outputs normed and added. Build with -DG26.
#define NL 30
#define D 2816
#define FF 2112
#define NH 16
#define NKVS 8
#define NKVG 2
#define NE 128            // experts
#define NEU 8             // experts used per token
#define FFE 704           // expert hidden size (gate and up stored together: 2*FFE rows)
#else
#define NL 60
#define D 5376
#define FF 21504
#define NH 32
#define NKVS 16           // sliding-window layers: 16 kv heads
#define NKVG 4            // global layers: 4 kv heads, V = K projection
#endif
#define VOCAB 262144
#ifdef TPN
// [TP-V1] 27 Nov 2026, operator: "31B" split across machines. Built with -DTPN=N, this engine is ONE part of N: it loads a
// part file made by wave/tp/slice_gguf.py (1/N of the attention heads, of the key/value heads, of the feed-forward rows
// and of the vocabulary) and after every layer's two big multiplies swaps partial results with the other parts (star
// exchange through part 0, GEMMA_TP_HUB=ip:port, GEMMA_TP_RANK=r). Word lookup and next-word choice are split the same
// way. Gemma 4 31B only, one token at a time (modes 0); everything else in this file is unchanged.
#if defined(E2B) || defined(G26)
#error "TPN: Gemma 4 31B only"
#endif
#undef NH
#define NH (32/TPN)
#undef NKVS
#define NKVS (16/TPN)
#undef NKVG
#define NKVG (4>=TPN?4/TPN:1)
#undef FF
#define FF (21504/TPN)
#undef VOCAB
#define VOCAB (262144/TPN)
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
static int TPR=0, TPS[TPN], TPH=-1; static float TPB[TPN][8192]; static double TP_T; static long TP_N;
static double now(void);
static void tp_full(int fd,void*b,long n){ char*p=(char*)b; while(n>0){ long k=recv(fd,p,n,0); if(k<=0){ perror("tp recv"); exit(7); } p+=k; n-=k; } }
static void tp_send(int fd,const void*b,long n){ const char*p=(const char*)b; while(n>0){ long k=send(fd,p,n,MSG_NOSIGNAL); if(k<=0){ perror("tp send"); exit(7); } p+=k; n-=k; } }
static void tp_init(void){ TPR=atoi(getenv("GEMMA_TP_RANK")?getenv("GEMMA_TP_RANK"):"0"); char hub[128]; snprintf(hub,sizeof hub,"%s",getenv("GEMMA_TP_HUB")?getenv("GEMMA_TP_HUB"):"127.0.0.1:5600");
  char*c=strchr(hub,':'); int port=c?atoi(c+1):5600; if(c) *c=0; struct sockaddr_in a={0}; a.sin_family=AF_INET; a.sin_port=htons(port); inet_pton(AF_INET,hub,&a.sin_addr); int one=1;
  if(TPR==0){ int l=socket(AF_INET,SOCK_STREAM,0); setsockopt(l,SOL_SOCKET,SO_REUSEADDR,&one,4); a.sin_addr.s_addr=INADDR_ANY; if(bind(l,(void*)&a,sizeof a)||listen(l,64)){ perror("tp listen"); exit(7); }
    for(int k=1;k<TPN;k++){ int fd=accept(l,0,0); int r; tp_full(fd,&r,4); if(r<1||r>=TPN){ fprintf(stderr,"tp: bad rank %d\n",r); exit(7); } setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,4); TPS[r]=fd; } close(l); }
  else { for(;;){ int fd=socket(AF_INET,SOCK_STREAM,0); if(!connect(fd,(void*)&a,sizeof a)){ setsockopt(fd,IPPROTO_TCP,TCP_NODELAY,&one,4); tp_send(fd,&TPR,4); TPH=fd; break; } close(fd); usleep(200000); } }
  printf("tensor-parallel part %d of %d connected\n",TPR,TPN); }
static void tp_sum(float*x,int n){ double t0=now();   /* every part ends with the same sum, added in the same order */
  if(TPR==0){ for(int r=1;r<TPN;r++) tp_full(TPS[r],TPB[r],4L*n); for(int r=1;r<TPN;r++) for(int i=0;i<n;i++) x[i]+=TPB[r][i]; for(int r=1;r<TPN;r++) tp_send(TPS[r],x,4L*n); }
  else { tp_send(TPH,x,4L*n); tp_full(TPH,x,4L*n); }
  TP_T+=now()-t0; TP_N++; }
static int tp_argmax(float v,int idx){ struct { float v; int i; } m={v,idx}, o;
  if(TPR==0){ for(int r=1;r<TPN;r++){ tp_full(TPS[r],&o,8); if(o.v>m.v||(o.v==m.v&&o.i<m.i)) m=o; } for(int r=1;r<TPN;r++) tp_send(TPS[r],&m,8); }
  else { tp_send(TPH,&m,8); tp_full(TPH,&m,8); }
  return m.i; }
#define TPSUM(x,n) tp_sum(x,n)
#else
#define TPSUM(x,n) ((void)0)
#endif
#define HDS 256           // sliding-window layers: head dim
#define HDG 512           // global layers: head dim
#ifdef E2B
#define SWAW 512
#else
#define SWAW 1024
#endif
#define KVW (NKVS*HDS>NKVG*HDG?NKVS*HDS:NKVG*HDG)
#ifndef MAXP
#define MAXP 32768   /* [CTX-V1] -DMAXP=262144 for the 256K context the model supports (big test box) */
#endif
static float EPS=1e-6f, SOFTCAP=30.f, BASE_SWA=10000.f, BASE_GLB=1000000.f;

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
  DATA=MAP_FAILED;
  if(getenv("HUGE1G")){   // weights on 1 GB pages (needs hugepagesz=1G hugepages=N on the kernel command line); falls back to 2 MB THP
    long a1=(DATASZ+(1L<<30)-1)&~((1L<<30)-1);
    DATA=mmap(0,a1,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS|MAP_HUGETLB|(30<<MAP_HUGE_SHIFT),-1,0);
    fprintf(stderr,"weights on 1G pages: %s\n",DATA==MAP_FAILED?"no (falling back)":"yes");
  }
  if(DATA==MAP_FAILED){ DATA=mmap(0,alloc,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); if(DATA==MAP_FAILED){perror("mmap");exit(1);}
    madvise(DATA,alloc,MADV_HUGEPAGE); }
  LNCH=(DATASZ+LCH-1)/LCH; atomic_store(&LNEXT,0); pthread_t th[64];
  for(int t=0;t<nthreads;t++) pthread_create(&th[t],0,LTHREAD,(void*)(long)t);
  for(int t=0;t<nthreads;t++) pthread_join(th[t],0);
  close(LFD);
}
static void* LTHREAD(void*a){ cpu_set_t s;CPU_ZERO(&s);CPU_SET((int)(long)a+(getenv("CPU0")?atoi(getenv("CPU0")):0),&s);   /* [BIG-V1] loader threads on this instance's own cores (CPU0) */pthread_setaffinity_np(pthread_self(),sizeof s,&s);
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
static void* repack_thread(void*arg){ int t=(int)(long)arg; cpu_set_t s;CPU_ZERO(&s);CPU_SET(t+(getenv("CPU0")?atoi(getenv("CPU0")):0),&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s); uint8_t tmp[65536]; uint8_t*big=malloc(16L<<20);
  for(;;){ long i=atomic_fetch_add(&RPN,1); if(i>=NTI) break; tinfo*ti=&TI[i]; if(ti->type!=T_Q4_0&&ti->type!=T_Q8_0) continue;
    long rows=ti->ne[1]*ti->ne[2]*ti->ne[3], rb=rowbytes(ti->type,ti->ne[0]);
    if(ti->type==T_Q4_0){ long R=ti->ne[1], mb=R*rb; int km=0;   /* [MOE-V1] experts use the ordinary row tiles: one 16-row group = one tile column, as every other weight */ for(long e=0;e<ti->ne[2];e++) repack_q4t(DATA+ti->off+e*mb,R,ti->ne[0],km,big); }
    else for(long r=0;r<rows;r++) repack_row(DATA+ti->off+r*rb,ti->ne[0],ti->type,tmp); }
  free(big); return 0; }
static void repack_all(int nt){ atomic_store(&RPN,0); pthread_t th[64]; for(int t=0;t<nt;t++) pthread_create(&th[t],0,repack_thread,(void*)(long)t); for(int t=0;t<nt;t++) pthread_join(th[t],0);
  for(long i=0;i<NTI;i++){ if(TI[i].type==T_Q4_0) TI[i].type=T_Q4TR; else if(TI[i].type==T_Q8_0) TI[i].type=T_Q8R; } }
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


// ---------------- threads
static int NT; static atomic_int bc,bg;
static struct { _Atomic int v; char pad[60]; } ARRV[64] __attribute__((aligned(64))); static _Atomic int RELV __attribute__((aligned(64))); static __thread int TID, MYGEN;
static int BAR_OLD=0;
static void barrier(){ if(BAR_OLD){ int g=atomic_load_explicit(&bg,memory_order_acquire); if(atomic_fetch_add(&bc,1)==NT-1){atomic_store(&bc,0);atomic_fetch_add(&bg,1);} else while(atomic_load_explicit(&bg,memory_order_acquire)==g) _mm_pause(); return; }
  int g=++MYGEN; atomic_store_explicit(&ARRV[TID].v,g,memory_order_release);
  if(TID==0){ for(int t=1;t<NT;t++) while(atomic_load_explicit(&ARRV[t].v,memory_order_acquire)<g) _mm_pause(); atomic_store_explicit(&RELV,g,memory_order_release); }
  else while(atomic_load_explicit(&RELV,memory_order_acquire)<g) _mm_pause(); }


// =====================================================================================================================
// Gemma 4 31B forward pass (decode, one token at a time). Numerics follow llama.cpp's gemma4 graph:
//   x = embed * sqrt(D); per layer: h=rms(x)*attn_norm; q=Wq h -> per-head rms*q_norm -> NEOX rope;
//   k=Wk h -> per-head rms*k_norm -> rope; v = (Wv h | raw k on global layers) -> per-head rms (no weight);
//   attention scale 1.0, SWA window 1024 on sliding layers; o = Wo att; x += rms(o)*post_attention_norm;
//   f=rms(x)*ffn_norm; m = gelu(Wg f) * (Wu f); x += rms(Wd m)*post_ffw_norm; x *= layer_output_scale;
//   logits = tied embedding (Q6_K) . rms(x)*output_norm, soft-capped 30*tanh(l/30).
// =====================================================================================================================
typedef struct { const float *attn_norm,*q_norm,*k_norm,*post_attn,*ffn_norm,*post_ffw; float out_scale; mat q,k,v,o,gate,up,down; int swa,hd,nkv,hasv;
  int moe; const float *pre_ffw2,*post_ffw1,*post_ffw2,*rsc,*rw,*dsc; mat gu,dn; int kvown,kvsrc,ff; mat pg,pp; const float*ppost; } glayer;
#ifdef E2B
static mat PLE_TOK; static const float*PLE_NORM;
#endif   /* [MOE-V1] router (rw, rsc), experts (gu: gate|up, dn: down, dsc: per-expert scale) */
static glayer GL[NL]; static mat EMB; static const float*ONORM; static const float*RFREQ;
static float *KC[NL],*VC[NL];
// [KV-RING-V1] A sliding-window layer only ever looks back SWAW (1024) positions, so its keys and values live in a ring
// of KRING slots (2048: the window plus the largest batch, 512, written ahead of it) instead of one row per position.
// Only the 10 global layers keep every position. Per position that is 164 KB instead of 1.8 MB: 32,768 positions of
// context fit in 8.7 GB (8,192 took 15 GB before). KIDX(l,p) is the row of position p in layer l.
// [RING-DEEP-V1] 12 Nov 2026. With 2,048 slots a conversation could only be continued from a point at most 1,024 positions
// behind the furthest one written. Flow Hood sends a 15,000-token prompt (instructions + tools) in front of every task
// and every plan / check call, so each new task and each switch re-read all of it (about 80 s). The ring is now
// GEMMA_RING slots (default 8,192: 20 GB instead of 5 for the 50 sliding-window layers), so a new conversation that shares
// a prefix with the one in memory continues from the end of that prefix as long as the old one ran less than
// GEMMA_RING-1,024 positions past it.
static long KRING=8192;
#define SIDEP 8192
static int HISTS[3][MAXP+16];   /* +SPECT */
#define HIST HISTS[SLOT]
static void slot_use(int sl);
static long KRS[3], NPS[3], SLIM[3]={MAXP,SIDEP,SIDEP}; static int SLOT=0, NSLOT=1;
#define NPOSW NPS[SLOT]
static long KMSK[NL];
#define KIDX(l,p) ((long)(p)&KMSK[l])
#define KROWS(l) (GL[l].swa?(long)KRING:(long)MAXP)
// [ATT-AMX-V1] bf16 copies of the keys and values, laid out as AMX tiles, written together with the f32 ones:
//   KT[l]: per 16 positions, per K/V group, per 32 dims: one tile, row r = dims (2r, 2r+1), column c = position c of the 16
//   VT[l]: per 32 positions, per K/V group, per 16 dims: one tile, row r = positions (2r, 2r+1), column n = dim n of the 16
// so that scores (Q.K^T) and the weighted value sum (P.V) are both TDPBF16PS products. Same bytes as a bf16 K and V.
static uint16_t *KT[NL],*VT[NL]; static int ATTAMX=0;
static float X[D] __attribute__((aligned(64))), XN[D] __attribute__((aligned(64))), TMP[D] __attribute__((aligned(64)));
static float QV[NH*HDG] __attribute__((aligned(64))), KV_[NKVS*HDS] __attribute__((aligned(64))), VV_[NKVS*HDS] __attribute__((aligned(64))), ATT[NH*HDG] __attribute__((aligned(64)));
static float HG[FF] __attribute__((aligned(64))), HU[FF] __attribute__((aligned(64)));
static float *LOGITS; static float TMAX[64]; static int TARG[64];
static act AX, AA, AH, AO;
static inline void kv_tiles(int l,int pos,int g,const float*kc,const float*vc,int hd,int nkv){ if(!ATTAMX) return; long slot=KIDX(l,pos);
  uint16_t*kt=KT[l]+((slot/16)*nkv+g)*(long)hd*16; int c=(int)(slot%16); const __m512i ix=_mm512_setr_epi32(0,64,128,192,256,320,384,448,512,576,640,704,768,832,896,960);
  for(int s=0;s<hd/32;s++){ __m512i v=_mm512_inserti64x4(_mm512_castsi256_si512((__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(kc+32*s))),(__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(kc+32*s+16)),1);
    _mm512_i32scatter_epi32((void*)(kt+s*512+2*c),ix,v,1); }
  uint16_t*vt=VT[l]+((slot/32)*nkv+g)*(long)hd*32; int r=(int)(slot%32)/2, par=(int)(slot&1); __mmask32 m=par?0xAAAAAAAAu:0x55555555u;
  for(int ds=0;ds<hd/16;ds++){ __m512i w=_mm512_cvtepu16_epi32((__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(vc+16*ds))); if(par) w=_mm512_slli_epi32(w,16);
    _mm512_mask_storeu_epi16(vt+ds*512+r*32,m,w); } }
static float *RC_S,*RS_S,*RC_G,*RS_G;   // rope tables [MAXP][hd/2]
static double PT[4];
#define SPLIT(n,a,b) long a=(long)(n)*tid/NT, b=(long)(n)*(tid+1)/NT

static void rmsw(float*o,const float*x,const float*w,int n){ double s=0; for(int i=0;i<n;i++) s+=(double)x[i]*x[i]; float r=1.f/sqrtf((float)(s/n)+EPS); for(int i=0;i<n;i++) o[i]=x[i]*r*(w?w[i]:1.f); }
static void rope_tab(float*C,float*S,int hd,float base,const float*ff){ int h=hd/2;
  for(int p=0;p<MAXP;p++) for(int i=0;i<h;i++){ float th=(float)p*powf(base,-2.f*i/hd); if(ff) th/=ff[i]; C[(long)p*h+i]=cosf(th); S[(long)p*h+i]=sinf(th); } }
static void rope(float*v,int hd,int pos,const float*C,const float*S){ int h=hd/2; const float*c=C+(long)pos*h,*s=S+(long)pos*h;
  for(int i=0;i<h;i++){ float a=v[i],b=v[i+h]; v[i]=a*c[i]-b*s[i]; v[i+h]=a*s[i]+b*c[i]; } }
static void q6k_row(const uint8_t*b,float*y,long K){ for(long blk=0;blk<K/256;blk++,b+=210,y+=256){ const uint8_t*ql=b,*qh=b+128; const int8_t*sc=(const int8_t*)(b+192); float d=h2f(*(const uint16_t*)(b+208)); float*yy=y;
    for(int n=0;n<2;n++){ for(int l=0;l<32;l++){ int is=l/16;
        int q1=((ql[l]&0xF)|(((qh[l]>>0)&3)<<4))-32, q2=((ql[l+32]&0xF)|(((qh[l]>>2)&3)<<4))-32, q3=((ql[l]>>4)|(((qh[l]>>4)&3)<<4))-32, q4=((ql[l+32]>>4)|(((qh[l]>>6)&3)<<4))-32;
        yy[l]=d*sc[is]*q1; yy[l+32]=d*sc[is+2]*q2; yy[l+64]=d*sc[is+4]*q3; yy[l+96]=d*sc[is+6]*q4; }
      yy+=128; ql+=64; qh+=32; sc+=8; } } }
static void embed(int tok){
#ifdef TPN
  long lo=(long)TPR*VOCAB; if(tok>=lo && tok<lo+VOCAB) q6k_row(EMB.p+(long)(tok-lo)*EMB.rowbytes,X,D); else memset(X,0,4L*D); tp_sum(X,D);   /* [TP-V1] the part holding the word looks it up */
#else
  q6k_row(EMB.p+(long)tok*EMB.rowbytes,X,D);
#endif
  float s=sqrtf((float)D); for(int i=0;i<D;i++) X[i]*=s; }

static void bind_model(){ char n[128];
#define TN(s) (snprintf(n,128,"blk.%d." s,l),n)
  for(int l=0;l<NL;l++){ glayer*y=&GL[l]; y->kvown=1; y->kvsrc=l; y->ff=FF;
#ifdef E2B
    { y->attn_norm=F(TN("attn_norm.weight")); y->q_norm=F(TN("attn_q_norm.weight")); y->post_attn=F(TN("post_attention_norm.weight"));
      y->ffn_norm=F(TN("ffn_norm.weight")); y->post_ffw=F(TN("post_ffw_norm.weight")); { tinfo*os=find(TN("layer_output_scale.weight")); if(!os) os=need(TN("layer_output_scale")); y->out_scale=*(float*)(DATA+os->off); }
      y->q=M(TN("attn_q.weight")); y->o=M(TN("attn_output.weight")); y->gate=M(TN("ffn_gate.weight")); y->up=M(TN("ffn_up.weight")); y->down=M(TN("ffn_down.weight"));
      y->pg=M(TN("inp_gate.weight")); y->pp=M(TN("proj.weight")); y->ppost=F(TN("post_norm.weight")); y->moe=0;
      y->swa=(y->q.rows==(long)NH*HDS); y->hd=y->swa?HDS:HDG; y->nkv=1; y->ff=y->gate.rows;
      y->kvown=find(TN("attn_k.weight"))!=0; y->hasv=0;
      if(y->kvown){ y->k=M(TN("attn_k.weight")); y->k_norm=F(TN("attn_k_norm.weight")); y->hasv=find(TN("attn_v.weight"))!=0; if(y->hasv) y->v=M(TN("attn_v.weight")); y->kvsrc=l; }
      else { y->kvsrc=NLKV-(y->swa?2:1); y->k_norm=0; if(!GL[y->kvsrc].kvown||GL[y->kvsrc].swa!=y->swa){ fprintf(stderr,"layer %d: kv source %d does not fit\n",l,y->kvsrc); exit(5); } }
      if(y->q.rows!=NH*y->hd || (y->kvown && y->k.rows!=y->nkv*y->hd) || y->ff>FF || y->pg.rows!=PLD || y->pg.K!=D || y->pp.rows!=D || y->pp.K!=PLD){ fprintf(stderr,"layer %d shape mismatch\n",l); exit(5); }
      continue; }
#endif
    y->attn_norm=F(TN("attn_norm.weight")); y->q_norm=F(TN("attn_q_norm.weight")); y->k_norm=F(TN("attn_k_norm.weight")); y->post_attn=F(TN("post_attention_norm.weight"));
    y->ffn_norm=F(TN("ffn_norm.weight")); y->post_ffw=F(TN("post_ffw_norm.weight")); { tinfo*os=find(TN("layer_output_scale.weight")); if(!os) os=need(TN("layer_output_scale")); y->out_scale=*(float*)(DATA+os->off); }
    y->q=M(TN("attn_q.weight")); y->k=M(TN("attn_k.weight")); y->o=M(TN("attn_output.weight")); y->gate=M(TN("ffn_gate.weight")); y->up=M(TN("ffn_up.weight")); y->down=M(TN("ffn_down.weight"));
    y->hasv=find(TN("attn_v.weight"))!=0; if(y->hasv) y->v=M(TN("attn_v.weight"));
    y->swa=y->hasv; y->hd=y->swa?HDS:HDG; y->nkv=y->swa?NKVS:NKVG;
    y->moe=find(TN("ffn_gate_inp.weight"))!=0;
    if(y->moe){
#ifndef G26
      fprintf(stderr,"this model has experts: build with -DG26\n"); exit(5);
#else
      y->rw=F(TN("ffn_gate_inp.weight")); y->rsc=F(TN("ffn_gate_inp.scale")); y->dsc=F(TN("ffn_down_exps.scale"));
      y->pre_ffw2=F(TN("pre_ffw_norm_2.weight")); y->post_ffw1=F(TN("post_ffw_norm_1.weight")); y->post_ffw2=F(TN("post_ffw_norm_2.weight"));
      y->gu=M(TN("ffn_gate_up_exps.weight")); y->dn=M(TN("ffn_down_exps.weight"));
      if(y->gu.rows!=2*FFE || y->gu.K!=D || y->dn.rows!=D || y->dn.K!=FFE){ fprintf(stderr,"layer %d expert shapes gu %ldx%ld dn %ldx%ld\n",l,y->gu.rows,y->gu.K,y->dn.rows,y->dn.K); exit(5); }
#endif
    }
    if(y->q.rows!=NH*y->hd || y->k.rows!=y->nkv*y->hd){ fprintf(stderr,"layer %d shape mismatch q %ld k %ld\n",l,y->q.rows,y->k.rows); exit(5); } }
  EMB=M("token_embd.weight"); ONORM=F("output_norm.weight"); RFREQ=F("rope_freqs.weight");
  if(EMB.type!=T_Q6_K || EMB.rows!=VOCAB){ fprintf(stderr,"embedding %d %ld\n",EMB.type,EMB.rows); exit(5); }
#ifdef E2B
  PLE_TOK=M("per_layer_token_embd.weight"); PLE_NORM=F("per_layer_proj_norm.weight");
  if(PLE_TOK.type!=T_Q6_K || PLE_TOK.K!=(long)NL*PLD || PLE_TOK.rows!=VOCAB){ fprintf(stderr,"per-layer embedding %d %ldx%ld\n",PLE_TOK.type,PLE_TOK.rows,PLE_TOK.K); exit(5); }
#endif
}

// [PICK-V1] 26 Nov 2026, operator: "put the picker into the production engine's attention and test it on Gemma 4 with long
// texts". Off unless GEMMA_PICK=n. On the global layers only (the sliding-window ones look back 1,024 positions at most),
// one word at a time (forward(); the batched paths are unchanged): every key also gets a sketch, its sign bits after a fixed
// random-sign Hadamard rotation done twice (hd/8 bytes) and its mean size (4 bytes). A query is rotated the same way, scores
// every position from the sketches with byte look-up tables, and reads in full only: the first GEMMA_PICKF (1) words, the
// best n by sketch, and the last GEMMA_PICKW (32). Found by evolution on Gemma 3 270M (wave/gemma/pickevo.py: about 15x less
// attention memory read on 8,192-word texts for 2.7% in choices per token). TEST ONLY: one slot, no multi-job mode.
static int PICK=0, PICKW=32, PICKF=1; static uint8_t*PSG[NL]; static float*PSS[NL]; static long PSN[NL]; static float PSIGN[2][HDG];
static void fwht(float*x,int n){ for(int h=1;h<n;h*=2) for(int i=0;i<n;i+=2*h) for(int j=i;j<i+h;j++){ float a=x[j],b=x[j+h]; x[j]=a+b; x[j+h]=a-b; } }
static void prot(const float*in,float*out,int hd){ for(int i=0;i<hd;i++) out[i]=in[i]*PSIGN[0][i]; fwht(out,hd); for(int i=0;i<hd;i++) out[i]*=PSIGN[1][i]; fwht(out,hd); }
static void pick_sketch(int l,long p,int g,const float*k,int hd,int nkv){ float r[HDG]; prot(k,r,hd); uint8_t*sg=PSG[l]+(p*nkv+g)*(hd/8); float a=0;
  for(int b=0;b<hd/8;b++){ uint8_t v=0; for(int t=0;t<8;t++){ float x=r[b*8+t]; v|=(x>0)<<t; a+=fabsf(x); } sg[b]=v; } PSS[l][p*nkv+g]=a/hd; }
static void pick_attend(int l,int g,const float*q,int pos,float*o,int hd,int nkv){   /* one query: sketch scores, then the exact attention over the picked positions */
  static __thread float*SC,*TMPS,*LUT; static __thread int*IDX; if(!SC){ SC=aligned_alloc(64,4L*MAXP); TMPS=aligned_alloc(64,4L*MAXP); LUT=aligned_alloc(64,4L*(HDG/8)*256); IDX=malloc(4L*MAXP); }
  float qr[HDG]; prot(q,qr,hd); int nb=hd/8;
  for(int bb=0;bb<nb;bb++){ float*lt=LUT+bb*256; const float*qq=qr+bb*8; float s0=0; for(int t=0;t<8;t++) s0-=qq[t]; lt[0]=s0;
    for(int v=1;v<256;v++){ int lb=__builtin_ctz(v); lt[v]=lt[v&(v-1)]+2*qq[lb]; } }
  int lo=PICKF, hi=pos-PICKW; long m=hi-lo+1;
  for(int p=lo;p<=hi;p++){ const uint8_t*sg=PSG[l]+((long)p*nkv+g)*nb; float s1=0,s2=0,s3=0,s4=0; for(int bb=0;bb<nb;bb+=4){ s1+=LUT[bb*256+sg[bb]]; s2+=LUT[(bb+1)*256+sg[bb+1]]; s3+=LUT[(bb+2)*256+sg[bb+2]]; s4+=LUT[(bb+3)*256+sg[bb+3]]; }
    TMPS[p-lo]=SC[p]=(s1+s2+s3+s4)*PSS[l][(long)p*nkv+g]; }
  float th; { long L0=0, H0=m-1, kk=PICK-1; float*t=TMPS; while(L0<H0){ float pv=t[(L0+H0)/2]; long i=L0,j=H0; while(i<=j){ while(t[i]>pv) i++; while(t[j]<pv) j--; if(i<=j){ float x=t[i]; t[i]=t[j]; t[j]=x; i++; j--; } } if(kk<=j) H0=j; else if(kk>=i) L0=i; else break; } th=t[kk]; }
  int ni=0; for(int p=0;p<lo;p++) IDX[ni++]=p; { int c=0; for(int p=lo;p<=hi && c<PICK;p++) if(SC[p]>=th){ IDX[ni++]=p; c++; } } for(int p=hi+1;p<=pos;p++) IDX[ni++]=p;
  float mx=-1e30f; for(int j=0;j<ni;j++){ const float*k=KC[l]+(KIDX(l,IDX[j])*nkv+g)*hd; __m512 s=_mm512_setzero_ps(); for(int i=0;i<hd;i+=16) s=_mm512_fmadd_ps(_mm512_loadu_ps(q+i),_mm512_loadu_ps(k+i),s); float v=_mm512_reduce_add_ps(s); SC[j]=v; if(v>mx) mx=v; }
  double sum=0; for(int i=0;i<hd;i++) o[i]=0;
  for(int j=0;j<ni;j++){ float e=expf(SC[j]-mx); sum+=e; const float*v=VC[l]+(KIDX(l,IDX[j])*nkv+g)*hd; __m512 we=_mm512_set1_ps(e);
    for(int i=0;i<hd;i+=16) _mm512_storeu_ps(o+i,_mm512_fmadd_ps(we,_mm512_loadu_ps(v+i),_mm512_loadu_ps(o+i))); }
  float is=(float)(1.0/sum); for(int i=0;i<hd;i++) o[i]*=is; }
static int PICKT=4;   /* the batched path uses the picker only for this many tokens at a time (writing; a prompt is read in full) */
static int pick_on(const glayer*y,int pos){ return PICK && !y->swa && NSLOT==1 && pos+1>PICK+PICKW+PICKF+64; }
static void layer(glayer*y,int l,int pos,int tid){ int hd=y->hd, nkv=y->nkv, grp=NH/nkv;
  if(tid==0) rmsw(XN,X,y->attn_norm,D); barrier();
  prep(&AX,XN,D,0,1,tid,NT); barrier();
  mv(&y->q,&AX,QV,tid,NT); mv(&y->k,&AX,KV_,tid,NT); if(y->hasv) mv(&y->v,&AX,VV_,tid,NT); barrier();
  { const float*C=y->swa?RC_S:RC_G,*S=y->swa?RS_S:RS_G; SPLIT(NH+nkv,a,b);
    for(long h=a;h<b;h++){ if(h<NH){ float*q=QV+h*hd; rmsw(q,q,y->q_norm,hd); rope(q,hd,pos,C,S); }
      else { int g=h-NH; float*k=KV_+g*hd; float*kc=KC[l]+(KIDX(l,pos)*nkv+g)*hd, *vc=VC[l]+(KIDX(l,pos)*nkv+g)*hd;
        if(y->hasv) rmsw(vc,VV_+g*hd,0,hd); else rmsw(vc,k,0,hd);       // global layers: V = raw K projection, unit rms
        rmsw(kc,k,y->k_norm,hd); rope(kc,hd,pos,C,S); kv_tiles(l,pos,g,kc,vc,hd,nkv); } } }
  barrier();
  if(PICK && !y->swa && NSLOT==1){ long s0=PSN[l]<pos?PSN[l]:pos; if(s0<0) s0=0; long n=pos+1-s0, pa=s0+n*tid/NT, pb=s0+n*(tid+1)/NT;   /* [PICK-V1] sketches up to pos */
    for(long p=pa;p<pb;p++) for(int g=0;g<nkv;g++) pick_sketch(l,p,g,KC[l]+(KIDX(l,p)*nkv+g)*hd,hd,nkv); barrier(); if(tid==0) PSN[l]=pos+1; barrier(); }
  if(pick_on(y,pos)){ SPLIT(NH,a,b); for(long h=a;h<b;h++) pick_attend(l,h/grp,QV+h*hd,pos,ATT+h*hd,hd,nkv); }
  else
  { SPLIT(NH,a,b); int p0=y->swa?(pos-SWAW+1>0?pos-SWAW+1:0):0; static __thread float*SC; if(!SC) SC=aligned_alloc(64,4L*MAXP);
    for(long h=a;h<b;h++){ int g=h/grp; const float*q=QV+h*hd; float mx=-1e30f;
      for(int p=p0;p<=pos;p++){ const float*k=KC[l]+(KIDX(l,p)*nkv+g)*hd; __m512 s=_mm512_setzero_ps(); for(int i=0;i<hd;i+=16) s=_mm512_fmadd_ps(_mm512_loadu_ps(q+i),_mm512_loadu_ps(k+i),s);
        float v=hsum(s); SC[p]=v; if(v>mx) mx=v; }
      double sum=0; float*o=ATT+h*hd; for(int i=0;i<hd;i++) o[i]=0;
      for(int p=p0;p<=pos;p++){ float e=expf(SC[p]-mx); sum+=e; const float*v=VC[l]+(KIDX(l,p)*nkv+g)*hd; __m512 we=_mm512_set1_ps(e);
        for(int i=0;i<hd;i+=16) _mm512_storeu_ps(o+i,_mm512_fmadd_ps(we,_mm512_loadu_ps(v+i),_mm512_loadu_ps(o+i))); }
      float is=(float)(1.0/sum); for(int i=0;i<hd;i++) o[i]*=is; } }
  barrier();
  prep(&AA,ATT,(long)NH*hd,0,1,tid,NT); barrier();
  mv(&y->o,&AA,TMP,tid,NT); barrier();
  if(tid==0){ TPSUM(TMP,D); rmsw(TMP,TMP,y->post_attn,D); for(int i=0;i<D;i++) X[i]+=TMP[i]; rmsw(XN,X,y->ffn_norm,D); } barrier();
  prep(&AX,XN,D,0,1,tid,NT); barrier();
  { long G=FF/16, r0=16*(G*tid/NT), r1=16*(G*(tid+1)/NT); mvr(&y->gate,&AX,HG,r0,r1); mvr(&y->up,&AX,HU,r0,r1);
    for(long i=r0;i<r1;i++){ float x=HG[i]; float g=0.5f*x*(1.f+tanhf(0.7978845608f*(x+0.044715f*x*x*x))); HG[i]=g*HU[i]; } }
  barrier();
  prep(&AH,HG,FF,0,1,tid,NT); barrier();
  mv(&y->down,&AH,TMP,tid,NT); barrier();
  if(tid==0){ TPSUM(TMP,D); rmsw(TMP,TMP,y->post_ffw,D); for(int i=0;i<D;i++) X[i]=(X[i]+TMP[i])*y->out_scale; } barrier(); }

#ifdef E2B
static void forward_e2b(int,int,int,int);
#endif
static void forward(int tok,int pos,int tid,int want_logits){ double t0=now();
#ifdef E2B
  forward_e2b(tok,pos,tid,want_logits); return;
#endif

  if(tid==0) embed(tok); barrier();
  for(int l=0;l<NL;l++) layer(&GL[l],l,pos,tid);
  if(tid==0) PT[0]+=now()-t0;
  if(!want_logits) return; double to=now();
  if(tid==0) rmsw(XN,X,ONORM,D); barrier(); prep(&AO,XN,D,1,0,tid,NT); barrier();
  { long G=VOCAB/16, a=16*(G*tid/NT), b=16*(G*(tid+1)/NT); mvr(&EMB,&AO,LOGITS,a,b); int bi=a;
    for(long i=a;i<b;i++){ LOGITS[i]=SOFTCAP*tanhf(LOGITS[i]/SOFTCAP); if(LOGITS[i]>LOGITS[bi]) bi=i; } TMAX[tid]=LOGITS[bi]; TARG[tid]=bi; }
  barrier(); if(tid==0) PT[1]+=now()-to; }

// ===== ported from engine2: batched activations, VNNI/AMX tile GEMMs =====
enum { P4=1, P4K=2, P4M=3, P8=4, P6=5 };   // P6 = from Q6_K: [16 f32 scale k0-15][16 f32 scale k16-31][512 B u8 q (0..63)], w = s*(q-32)
#define PB 512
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
void atdot_a(const uint16_t*B,long bstep,const uint16_t*A,long ast,long agrp,long n,float*C,long cst,long cgrp,long ng,long cin);
void vnni6_a(const uint8_t*t,long nblk,const int32_t*const*xq,const float*const*xd,const int32_t*const*xh,long nj,float*acc); void amax_a(const float*lg,long a,long b,float*vv,int*ii);
void vnni4_a(const uint8_t*t,long nblk,const int32_t*const*xq,const float*const*xd,const int32_t*const*xs,long nj,float*acc); static int GASM=1;
// Y[yrow(i)][(rg-rgbase)*16 .. +16] (+)= tw[i] * sum_{b in [b0,b1)} tile(rg,b) . X[xrow(i)] blocks (b - xb0)
static void gemm_t(int fmt,const uint8_t*p,long R,long K,long rg0,long rg1,long rgbase,long b0,long b1,long xb0,const actb*X,const int*xrows,const int*yrows,int n,
                   float*Y,long ldy,int accum,const float*tw){
  const __m512i mk=_mm512_set1_epi8(0xF); long nb=K/32, xnb=X->K/32;
  for(long rg=rg0;rg<rg1;rg++) for(int i0=0;i0<n;i0+=8){ int nj=n-i0<8?n-i0:8; __m512 acc[8]; for(int j=0;j<8;j++) acc[j]=_mm512_setzero_ps();
      const int32_t*xq[8]; const float*xd[8]; const int32_t*xs[8]; const int32_t*xh[8];
      for(int j=0;j<8;j++){ int r=xrows?xrows[i0+(j<nj?j:0)]:i0+(j<nj?j:0); xq[j]=(const int32_t*)(X->q+(long)r*X->K); xd[j]=X->d+(long)r*xnb; xs[j]=X->s+(long)r*xnb; xh[j]=X->s16+(long)r*2*xnb; }
      if(GASM && fmt==P4 && b1>b0){ const int32_t*q2[8]; const float*d2[8]; const int32_t*s2[8]; float ab[8*16] __attribute__((aligned(64))); long xb=b0-xb0;   // kernels/gemma.asm
        for(int j=0;j<8;j++){ q2[j]=xq[j]+xb*8; d2[j]=xd[j]+xb; s2[j]=xs[j]+xb; }
        vnni4_a(tile_at(fmt,p,R,nb,rg,b0),b1-b0,q2,d2,s2,nj,ab); for(int j=0;j<nj;j++) acc[j]=_mm512_load_ps(ab+16*j); }
      else if(GASM && fmt==P6 && b1>b0){ const int32_t*q2[8]; const float*d2[8]; const int32_t*h2[8]; float ab[8*16] __attribute__((aligned(64))); long xb=b0-xb0;
        for(int j=0;j<8;j++){ q2[j]=xq[j]+xb*8; d2[j]=xd[j]+xb; h2[j]=xh[j]+2*xb; }
        vnni6_a(tile_at(fmt,p,R,nb,rg,b0),b1-b0,q2,d2,h2,nj,ab); for(int j=0;j<nj;j++) acc[j]=_mm512_load_ps(ab+16*j); }
      else for(long b=b0;b<b1;b++){ const uint8_t*t=tile_at(fmt,p,R,nb,rg,b); long xb=b-xb0; __m512i W[8]; __m512 sc,mn=_mm512_setzero_ps();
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
#include <sys/syscall.h>
typedef struct __attribute__((packed,aligned(64))) { uint8_t palette, start; uint8_t rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } tilecfg_t;
static int AMX_OK=0, AMXT=64;
static void amx_perm(){ if(syscall(SYS_arch_prctl,0x1023,18)==0) AMX_OK=1; }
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
#define BFCH 48
// [BFBLOCK-V2] 12 Nov 2026. The A tiles (activations) were re-read from the L2 cache for every group of rows: half of the
// time of this product. Now one K slice is 8 blocks and one token chunk 48 tokens, so the A tiles of a chunk (24 KB) stay
// in L1 while 32 row groups go over them; the partial sums wait in memory between slices. Weight math for a 2,058-token
// prompt: 10.0 s -> 6.55 s, same tokens. The inner loop and the tile build are in kernels/gemma.asm (NOASM=1: C).
void bfbt4_a(const uint8_t*t,uint16_t*BB); void bfdot_a(const uint16_t*B,const uint16_t*A,long astride,long nks,const float*cin,float*cout,long ng);
static int BFKSB=8, BFRB=32;
static void gemm_bf(int fmt,const uint8_t*p,long R,long K,long rg0,long rg1,long rgbase,long b0,long b1,long xb0,const actb*X,const int*xrows,const int*yrows,int n,
                    float*Y,long ldy,int accum,const float*tw){
  static __thread uint16_t*BC,*AG; static __thread float*CB,*CP;
  if(!BC){ BC=aligned_alloc(64,1024L*1024); AG=aligned_alloc(64,2L*(PB+16)*D+4096); memset(AG,0,2L*(PB+16)*D+4096);   /* [MOE-V1] gathered tokens: K up to D (was 1024 from the 120B engine) */ CB=aligned_alloc(64,4L*5*256); CP=aligned_alloc(64,4L*64*((PB+BFCH)/16)*256); }
  long nb=K/32, nbk=b1-b0; const uint16_t*Ab; long BS;   // A block-major: block bb at Ab+bb*BS*32, token rows of 64 B
  static __thread const int*LXR; static __thread const actb*LXX; static __thread int LXN; static __thread long LXB0,LXB1,LXXB; static __thread int LXG;
  if(xrows && xrows==LXR && X==LXX && n==LXN && b0==LXB0 && b1==LXB1 && xb0==LXXB && LXG==GATHERGEN){ Ab=AG; BS=((n+15)/16)*16; }
  else if(xrows){ LXG=GATHERGEN; LXR=xrows; LXX=X; LXN=n; LXB0=b0; LXB1=b1; LXXB=xb0; int np=((n+15)/16)*16; for(long bb=0;bb<nbk;bb++){ uint16_t*dst=AG+bb*np*32; const uint16_t*src=X->xb+(bb+b0-xb0)*(long)X->TP*32;
      for(int j=0;j<n;j++) _mm512_store_si512(dst+j*32,_mm512_load_si512(src+(long)xrows[j]*32)); for(int j=n;j<np;j++) _mm512_store_si512(dst+j*32,_mm512_setzero_si512()); } Ab=AG; BS=np; }
  else { LXR=0; Ab=X->xb+(b0-xb0)*(long)X->TP*32; BS=X->TP; }
  // cache blocking: B tiles for RB row groups x one K slice (<= 128 blocks) live in L2; token chunks stream through;
  // partial C tiles are parked in CP between K slices.
  long KSB=nbk<BFKSB?nbk:BFKSB; long RB=BFRB; if(RB*KSB>1024) RB=1024/KSB; if(RB>64) RB=64; int asmbt=GASM&&fmt==P4;
  for(long rgb=rg0;rgb<rg1;rgb+=RB){ long re=rgb+RB<rg1?rgb+RB:rg1;
    for(long ks=0;ks<nbk;ks+=KSB){ long ke=ks+KSB<nbk?ks+KSB:nbk, nks=ke-ks; int first=ks==0, last=ke==nbk;
      for(long rg=rgb;rg<re;rg++) for(long b=ks;b<ke;b++){ if(asmbt) bfbt4_a(tile_at(fmt,p,R,nb,rg,b+b0),BC+((rg-rgb)*KSB+(b-ks))*512); else (BT3?bf_btile3:bf_btile)(fmt,tile_at(fmt,p,R,nb,rg,b+b0),BC+((rg-rgb)*KSB+(b-ks))*512,b+b0); }
      for(int i0=0;i0<n;i0+=BFCH){ int nc=n-i0<BFCH?n-i0:BFCH, ng=(nc+15)/16;
        for(long rg=rgb;rg<re;rg++){ const uint16_t*Bt=BC+(rg-rgb)*KSB*512; float*cp=CP+(((rg-rgb)*((PB+BFCH)/16))+i0/16)*256;
          float*cs=last?CB:cp;
          if(GASM) bfdot_a(Bt,Ab+(ks*BS+i0)*32,BS*64,nks,first?0:cp,cs,ng); else {
          if(first){ _tile_zero(0); if(ng>1)_tile_zero(1); if(ng>2)_tile_zero(2); if(ng>3)_tile_zero(3); if(ng>4)_tile_zero(4); }
          else { _tile_loadd(0,cp,64); if(ng>1)_tile_loadd(1,cp+256,64); if(ng>2)_tile_loadd(2,cp+512,64); if(ng>3)_tile_loadd(3,cp+768,64); if(ng>4)_tile_loadd(4,cp+1024,64); }
          for(long b=0;b<nks;b++){ _tile_loadd(7,Bt+b*512,64); const uint16_t*a=Ab+((b+ks)*BS+i0)*32;
            _tile_loadd(5,a,64); _tile_dpbf16ps(0,5,7);
            if(ng>1){ _tile_loadd(6,a+512,64); _tile_dpbf16ps(1,6,7); }
            if(ng>2){ _tile_loadd(5,a+1024,64); _tile_dpbf16ps(2,5,7); }
            if(ng>3){ _tile_loadd(6,a+1536,64); _tile_dpbf16ps(3,6,7); }
            if(ng>4){ _tile_loadd(5,a+2048,64); _tile_dpbf16ps(4,5,7); } }
          _tile_stored(0,cs,64); if(ng>1)_tile_stored(1,cs+256,64); if(ng>2)_tile_stored(2,cs+512,64); if(ng>3)_tile_stored(3,cs+768,64); if(ng>4)_tile_stored(4,cs+1024,64); }
          if(last) for(int j=0;j<nc;j++){ int r=i0+j; long yr=yrows?yrows[r]:r; float*y=Y+yr*ldy+(rg-rgbase)*16; __m512 v=_mm512_load_ps(CB+16*j);
            if(accum){ if(tw) v=_mm512_mul_ps(v,_mm512_set1_ps(tw[r])); _mm512_storeu_ps(y,_mm512_add_ps(_mm512_loadu_ps(y),v)); } else _mm512_storeu_ps(y,v); } } } } } }

// =====================================================================================================================
// Batched Gemma forward (prompt prefill and speculative verify): T tokens at positions pos0..pos0+T-1.
// Weight GEMMs run on AMX bf16 tiles (gemm_bf) when T >= AMXMIN, otherwise on the VNNI tile kernel (gemm_t).
// =====================================================================================================================
static inline __m512 vexp(__m512 x){ x=_mm512_max_ps(_mm512_min_ps(x,_mm512_set1_ps(88.f)),_mm512_set1_ps(-88.f));
  __m512 t=_mm512_mul_ps(x,_mm512_set1_ps(1.4426950408889634f)); __m512 n=_mm512_roundscale_ps(t,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
  __m512 r=_mm512_mul_ps(_mm512_sub_ps(t,n),_mm512_set1_ps(0.6931471805599453f));
  __m512 p=_mm512_set1_ps(1.f/720); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/120)); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/24)); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f/6));
  p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(0.5f)); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f)); p=_mm512_fmadd_ps(p,r,_mm512_set1_ps(1.f)); return _mm512_scalef_ps(p,n); }
// gelu(tanh approx) = x * sigmoid(2u), u = 0.79788456 (x + 0.044715 x^3)
static inline __m512 vgelu(__m512 x){ __m512 u=_mm512_mul_ps(_mm512_set1_ps(-1.5957691216f),_mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(0.044715f),x),_mm512_mul_ps(x,x),x));
  return _mm512_div_ps(x,_mm512_add_ps(_mm512_set1_ps(1.f),vexp(u))); }
static int USEAMX=0, AMXMIN=17 /* a 16-token pass is 220 ms on the VNNI kernel, 384 ms on AMX (12 Nov 2026) */, AMXV=1;
// ---- small-batch AMX int8 GEMM for speculative verify (2..16 tokens), Q4_0 tiles, exact per-block math.
//   B = nibbles unpacked to u8 0..15 (our tile layout is already VNNI order), A = int8 activations (16 rows, rows >= n ignored),
//   TDPBSUD per 32-k block -> 16x16 int32 -> per token: acc += (c*dx - 8*sx*dx) * d_w   (accumulators stay in zmm registers)
static void amx_cfg_v(){ tilecfg_t c; memset(&c,0,sizeof c); c.palette=1; c.rows[0]=16; c.colsb[0]=64; c.rows[1]=16; c.colsb[1]=64; c.rows[2]=16; c.colsb[2]=32; c.rows[3]=16; c.colsb[3]=32;
  c.rows[4]=8; c.colsb[4]=64; c.rows[5]=8; c.colsb[5]=64; _tile_loadconfig(&c); }
static __thread int TCFG=0;   // 1 = small-batch int8 config, 2 = bf16 config
#define GV_ACC(J) if(J<n){ __m512 f=_mm512_cvtepi32_ps(_mm512_load_si512(cb+16*J)); acc[J]=_mm512_fmadd_ps(_mm512_fmsub_ps(f,_mm512_set1_ps(dxt[J]),_mm512_set1_ps(oxt[J])),sc,acc[J]); }
// software-pipelined: each step issues the AMX work for a pair of blocks (tiles 0/2/4 and 1/3/5) and then rescales the
// previous pair from its stored C tiles, so tile-store latency overlaps with the next pair's TMUL work.
static inline void gv_issue(const uint8_t*t,const uint8_t*A,long K,long b,uint8_t*bb,int32_t*cb){ const __m512i mk=_mm512_set1_epi8(0xF);
  for(int h=0;h<2;h++){ const uint8_t*nib=t+288*h+32; uint8_t*o=bb+512*h;
    for(int c=0;c<4;c++){ __m512i w=_mm512_loadu_si512(nib+64*c); _mm512_store_si512(o+64*c,_mm512_and_si512(w,mk)); _mm512_store_si512(o+256+64*c,_mm512_and_si512(_mm512_srli_epi16(w,4),mk)); } }
  _tile_loadd(4,bb,64); _tile_loadd(5,bb+512,64); _tile_loadd(2,A+b*32,K); _tile_loadd(3,A+b*32+32,K);
  _tile_zero(0); _tile_zero(1); _tile_dpbsud(0,2,4); _tile_dpbsud(1,3,5); _tile_stored(0,cb,64); _tile_stored(1,cb+256,64); }
static int AMXVASM=0;   // amxv_a gives the same tokens but measured 6% slower than this C loop (verify 5.4 s against 5.05 s, three runs each, 12 Nov 2026): off until that is found. AMXVASM=1 turns it on.
void amxv_a(const uint8_t*t0,const uint8_t*A,long K,long nb,const float*DXT,const float*OXT,long n,float*acc,uint8_t*BB,int32_t*CB);
static void gemm_v(const uint8_t*p,long R,long K,long rg0,long rg1,const actb*X,int n,float*Y,long ldy){
  static __thread float*DXT,*OXT; static __thread long DXN; static __thread int32_t*CB; static __thread uint8_t*BB;
  long nb=K/32; if(!CB){ CB=aligned_alloc(64,4L*4*256); BB=aligned_alloc(64,4*512); }
  if(DXN<nb){ free(DXT); free(OXT); DXT=aligned_alloc(64,64L*nb); OXT=aligned_alloc(64,64L*nb); DXN=nb; }
  for(long b=0;b<nb;b++) for(int j=0;j<16;j++){ float dx=j<n?X->d[(long)j*nb+b]:0.f; DXT[b*16+j]=dx; OXT[b*16+j]=j<n?8.f*(float)X->s[(long)j*nb+b]*dx:0.f; }
  const uint8_t*A=(const uint8_t*)X->q; long np=nb/2;
  for(long rg=rg0;rg<rg1;rg++){ __m512 acc[16]; for(int j=0;j<16;j++) acc[j]=_mm512_setzero_ps();
    const uint8_t*t0=p+rg*nb*288;
    if(AMXVASM && !(nb&1)){ float ab[256] __attribute__((aligned(64))); amxv_a(t0,A,K,nb,DXT,OXT,n,ab,BB,(int32_t*)CB); for(int j=0;j<n;j++) _mm512_storeu_ps(Y+(long)j*ldy+rg*16,_mm512_load_ps(ab+16*j)); continue; }   // kernels/gemma.asm
    gv_issue(t0,A,K,0,BB,CB);
    for(long i=1;i<=np;i++){
      if(i<np) gv_issue(t0+i*576,A,K,2*i,BB+(i&1)*1024,CB+(i&1)*512);
      long pi=i-1; const int32_t*cbp=CB+(pi&1)*512;
      for(int h=0;h<2;h++){ long b=2*pi+h; const int32_t*cb=cbp+256*h; __m512 sc=_mm512_cvtph_ps(_mm256_loadu_si256((const __m256i*)(t0+b*288))); const float*dxt=DXT+b*16,*oxt=OXT+b*16;
        GV_ACC(0) GV_ACC(1) GV_ACC(2) GV_ACC(3) GV_ACC(4) GV_ACC(5) GV_ACC(6) GV_ACC(7) GV_ACC(8) GV_ACC(9) GV_ACC(10) GV_ACC(11) GV_ACC(12) GV_ACC(13) GV_ACC(14) GV_ACC(15) } }
    for(int j=0;j<n;j++) _mm512_storeu_ps(Y+(long)j*ldy+rg*16,acc[j]); } }
static void gemm_x(int fmt,const uint8_t*p,long R,long K,long rg0,long rg1,const actb*X,int n,float*Y,long ldy){
  if(USEAMX && n>=AMXMIN){ if(TCFG!=2){ amx_cfg_bf(); TCFG=2; } gemm_bf(fmt,p,R,K,rg0,rg1,0,0,K/32,0,X,0,0,n,Y,ldy,0,0); }
  else if(USEAMX && AMXV && fmt==P4 && n>=2){ if(TCFG!=1){ amx_cfg_v(); TCFG=1; } gemm_v(p,R,K,rg0,rg1,X,n,Y,ldy); }
  else gemm_t(fmt,p,R,K,rg0,rg1,0,0,K/32,0,X,0,0,n,Y,ldy,0,0); }
typedef struct { int fmt; const uint8_t*p; long R,K; } ptile;
static ptile PT_OF(const mat*m){ ptile r={P4,m->p,m->rows,m->K}; if(m->type!=T_Q4TR){ fprintf(stderr,"batched path needs Q4TR, got %d\n",m->type); exit(6);} return r; }
// [SIB-V1] 13 Nov 2026, operator: use the second hyperthread. Each core has one AMX matrix unit and, separately, its
// AVX-512 vector units. In a writing pass (2..16 tokens) the worker thread keeps the matrix unit busy (gemm_v) and the
// vector units are mostly idle, so (SIBF=percent) a helper thread on the core's other hyperthread takes that share of the
// worker's rows and computes them with the vector kernel (gemm_t) at the same time. The helper spins while the engine
// is busy and sleeps after about 10 ms without work.
// MEASURED, same night (15 workers + 15 helpers, 2,048-token prompt, 160 tokens written): 24.5 tok/s without, 24.6 at 25%,
// 25.9 at 35%, 25.2 at 45%. Handing the helper a quarter of the rows did not shorten the pass at all, so the helper slows
// the matrix thread by about as much as it contributes: the two units share the core's load ports, cache and front end.
// At most 5%, and the mixed kernels change a token here and there. OFF by default (SIBF=0); not used by the service.
typedef struct { _Atomic int st; int fmt,n; const uint8_t*p; long R,K,rg0,rg1,ldy; const actb*X; float*Y; } __attribute__((aligned(64))) sibjob;
static sibjob SJ[64]; static int SIBF=0, SIBLO=2, SIBHI=16;
static void* sib_worker(void*a){ int t=(int)(long)a; cpu_set_t cs; CPU_ZERO(&cs); CPU_SET(t+(getenv("CPU0")?atoi(getenv("CPU0")):0)+(getenv("SIBOFF")?atoi(getenv("SIBOFF")):16),&cs); pthread_setaffinity_np(pthread_self(),sizeof cs,&cs);
  sibjob*j=&SJ[t]; long idle=0;
  for(;;){ if(atomic_load(&j->st)==1){ gemm_t(j->fmt,j->p,j->R,j->K,j->rg0,j->rg1,0,0,j->K/32,0,j->X,0,0,j->n,j->Y,j->ldy,0,0); atomic_store(&j->st,2); idle=0; }
    else if(++idle<200000) _mm_pause(); else { struct timespec ts={0,500000}; nanosleep(&ts,0); } } return 0; }
static void sib_start(int nt){ if(getenv("SIBF")) SIBF=atoi(getenv("SIBF")); if(getenv("SIBLO")) SIBLO=atoi(getenv("SIBLO")); if(getenv("SIBHI")) SIBHI=atoi(getenv("SIBHI")); if(SIBF<=0) return;
  static pthread_t th[64]; for(int t=0;t<nt;t++) pthread_create(&th[t],0,sib_worker,(void*)(long)t); printf("helper threads on the second hyperthreads: %d%% of the rows of %d..%d-token passes\n",SIBF,SIBLO,SIBHI); }
static void gemm_rows(const ptile*w,const actb*X,int T,float*Y,long ldy,int tid){ int W=USEAMX&&T>=AMXMIN?AMXT:NT; if(tid>=W) return; long G=w->R/16, a=G*tid/W, b=G*(tid+1)/W;
  if(SIBF && USEAMX && AMXV && w->fmt==P4 && T<AMXMIN && T>=SIBLO && T<=SIBHI){ long m=b-(b-a)*SIBF/100; sibjob*j=&SJ[tid];
    j->fmt=w->fmt; j->n=T; j->p=w->p; j->R=w->R; j->K=w->K; j->rg0=m; j->rg1=b; j->ldy=ldy; j->X=X; j->Y=Y; atomic_store(&j->st,1);
    gemm_x(w->fmt,w->p,w->R,w->K,a,m,X,T,Y,ldy); while(atomic_load(&j->st)!=2) _mm_pause(); atomic_store(&j->st,0); return; }
  gemm_x(w->fmt,w->p,w->R,w->K,a,b,X,T,Y,ldy); }
// P6 output tiles from the Q6_K tied embedding
static void build_p6_into(const mat*m,uint8_t*o,long rg0,long rg1){ long K=m->K,nb=K/32; uint8_t*qv=malloc(K); float*sv=malloc(4*(K/16));
  for(long rg=rg0;rg<rg1;rg++) for(int i=0;i<16;i++){ const uint8_t*row=m->p+(rg*16+i)*m->rowbytes;
    for(long sb=0;sb<K/256;sb++){ const uint8_t*blk=row+sb*210; const uint8_t*ql=blk,*qh=blk+128; const int8_t*scs=(const int8_t*)(blk+192); float d=h2f(*(const uint16_t*)(blk+208));
      for(int n=0;n<2;n++) for(int l=0;l<32;l++){ const uint8_t*L_=ql+64*n,*H_=qh+32*n; long e0=sb*256+128*n+l;
        qv[e0]=(L_[l]&15)|(((H_[l]>>0)&3)<<4); qv[e0+32]=(L_[l+32]&15)|(((H_[l]>>2)&3)<<4); qv[e0+64]=(L_[l]>>4)|(((H_[l]>>4)&3)<<4); qv[e0+96]=(L_[l+32]>>4)|(((H_[l]>>6)&3)<<4); }
      for(int j=0;j<16;j++) sv[sb*16+j]=d*scs[j]; }
    for(long b=0;b<nb;b++){ uint8_t*t=o+(rg*nb+b)*640; ((float*)t)[i]=sv[2*b]; ((float*)t)[16+i]=sv[2*b+1]; for(int c=0;c<8;c++) for(int kk=0;kk<4;kk++) t[128+64*c+4*i+kk]=qv[32*b+4*c+kk]; } }
  free(qv); free(sv); }
static ptile POUT; static atomic_long POUTN;
static void* pout_thread(void*a){ (void)a; for(;;){ long g=atomic_fetch_add(&POUTN,64); if(g>=EMB.rows/16) break; long e=g+64<EMB.rows/16?g+64:EMB.rows/16; build_p6_into(&EMB,(uint8_t*)POUT.p,g,e); } return 0; }
static void build_pout(int nt){ long R=EMB.rows,nb=EMB.K/32; POUT.fmt=P6; POUT.R=R; POUT.K=EMB.K; POUT.p=aligned_alloc(64,(R/16)*nb*640+64); atomic_store(&POUTN,0);
  pthread_t th[64]; for(int t=0;t<nt;t++) pthread_create(&th[t],0,pout_thread,0); for(int t=0;t<nt;t++) pthread_join(th[t],0); }

typedef struct { ptile q,k,v,o,gate,up,down,gu,dn,pg,pp; } gplay;
static gplay GP[NL];
static float *XB,*XNB,*TB,*QB,*KB,*VB,*ATTB,*HGB,*HUB,*LOGB; static actb AXB,AQB,AHB;
#define SPECT 16
#ifdef G26
static void moe_alloc(void);
#endif
#ifdef E2B
static void ple_alloc(void);
#endif
static void batch_alloc(){ long T=PB; XB=aligned_alloc(64,4*T*D); XNB=aligned_alloc(64,4*T*D); TB=aligned_alloc(64,4*T*D); QB=aligned_alloc(64,4*T*NH*HDG);
  KB=aligned_alloc(64,4*T*KVW); VB=aligned_alloc(64,4*T*KVW); ATTB=aligned_alloc(64,4*T*NH*HDG); HGB=aligned_alloc(64,4*T*FF); HUB=aligned_alloc(64,4*T*FF);
  LOGB=aligned_alloc(64,4L*SPECT*VOCAB); actb_alloc(&AXB,PB,D); actb_alloc(&AQB,PB,NH*HDG); actb_alloc(&AHB,PB,FF);
  for(int l=0;l<NL;l++){ glayer*y=&GL[l]; GP[l].q=PT_OF(&y->q); if(y->kvown) GP[l].k=PT_OF(&y->k); if(y->hasv) GP[l].v=PT_OF(&y->v); GP[l].o=PT_OF(&y->o); GP[l].gate=PT_OF(&y->gate); GP[l].up=PT_OF(&y->up); GP[l].down=PT_OF(&y->down); if(y->moe){ GP[l].gu=PT_OF(&y->gu); GP[l].dn=PT_OF(&y->dn); } }
#ifdef E2B
  for(int l=0;l<NL;l++){ GP[l].pg=PT_OF(&GL[l].pg); GP[l].pp=PT_OF(&GL[l].pp); }
  ple_alloc();
#endif
#ifdef G26
  moe_alloc();
#endif
}
static void rms_rows(float*o,const float*x,long ld,const float*w,int n,int T,int tid){ int a=T*tid/NT,b=T*(tid+1)/NT; for(int t=a;t<b;t++) rmsw(o+(long)t*ld,x+(long)t*ld,w,n); }
static double PTB[8];
// [ATT-AMX-V1] one piece of attention on AMX tiles: nq (<= 128) queries that share K/V group gk of layer l; query qi
// attends to the positions lo[qi]..hi[qi] and its result goes to ov[qi]. See the comment at the call in layer_batch.
enum{ATQ=128,KBK=256};
static void att_piece(int l,int gk,int nq,const float*const*qv,const int*lo,const int*hi,float*const*ov){ int hd=GL[l].hd, nkv=GL[l].nkv, nqg=(nq+15)/16; enum{NQ=ATQ};
  static __thread uint16_t*QBF,*PBF; static __thread float*SB,*OA,*MX,*LS;
  if(!QBF){ QBF=aligned_alloc(64,2L*NQ*HDG); PBF=aligned_alloc(64,2L*NQ*KBK); SB=aligned_alloc(64,4L*NQ*KBK); OA=aligned_alloc(64,4L*NQ*HDG); MX=aligned_alloc(64,4L*NQ); LS=aligned_alloc(64,4L*NQ); }
  if(TCFG!=2){ amx_cfg_bf(); TCFG=2; }
  for(int qi=0;qi<nq;qi++){ const float*q=qv[qi]; uint16_t*d=QBF+(long)qi*hd;
        for(int j=0;j<hd;j+=16) _mm256_storeu_si256((__m256i*)(d+j),(__m256i)_mm512_cvtneps_pbh(_mm512_loadu_ps(q+j))); MX[qi]=-1e30f; LS[qi]=0; }
      if(nq<nqg*16){ memset(QBF+(long)nq*hd,0,2L*(nqg*16-nq)*hd); memset(PBF+(long)nq*KBK,0,2L*(nqg*16-nq)*KBK); }
      memset(OA,0,4L*nqg*16*hd);
  long PA=lo[0], PE=hi[0]; for(int qi=1;qi<nq;qi++){ if(lo[qi]<PA) PA=lo[qi]; if(hi[qi]>PE) PE=hi[qi]; }
      for(long kb0=(PA/KBK)*(long)KBK;kb0<=PE;kb0+=KBK){ long slot=KIDX(l,kb0);
        for(int qb=0;qb<nqg;qb+=5){ int ng=nqg-qb<5?nqg-qb:5; const uint16_t*a0=QBF+(long)qb*16*hd; long ast=2L*hd;
          for(int kb=0;kb<KBK/16;kb++){ const uint16_t*ktb=KT[l]+((slot/16+kb)*nkv+gk)*(long)hd*16;
            if(GASM){ atdot_a(ktb,1024,a0,ast,32L*hd,hd/32,SB+(long)qb*16*KBK+kb*16,4L*KBK,64L*KBK,ng,0); continue; }   // kernels/gemma.asm
            _tile_zero(0); if(ng>1)_tile_zero(1); if(ng>2)_tile_zero(2); if(ng>3)_tile_zero(3); if(ng>4)_tile_zero(4);
            for(int sl=0;sl<hd/32;sl++){ _tile_loadd(7,ktb+sl*512,64); const uint16_t*a=a0+sl*32;
              _tile_loadd(5,a,ast); _tile_dpbf16ps(0,5,7);
              if(ng>1){ _tile_loadd(6,a+16L*hd,ast); _tile_dpbf16ps(1,6,7); }
              if(ng>2){ _tile_loadd(5,a+32L*hd,ast); _tile_dpbf16ps(2,5,7); }
              if(ng>3){ _tile_loadd(6,a+48L*hd,ast); _tile_dpbf16ps(3,6,7); }
              if(ng>4){ _tile_loadd(5,a+64L*hd,ast); _tile_dpbf16ps(4,5,7); } }
            float*sd=SB+(long)qb*16*KBK+kb*16; _tile_stored(0,sd,4L*KBK); if(ng>1)_tile_stored(1,sd+16L*KBK,4L*KBK); if(ng>2)_tile_stored(2,sd+32L*KBK,4L*KBK); if(ng>3)_tile_stored(3,sd+48L*KBK,4L*KBK); if(ng>4)_tile_stored(4,sd+64L*KBK,4L*KBK); } }
        for(int qi=0;qi<nq;qi++){ long lo_=(lo[qi]>kb0?lo[qi]:kb0)-kb0, hi_=(hi[qi]<kb0+KBK-1?hi[qi]:kb0+KBK-1)-kb0;
          float*sr=SB+(long)qi*KBK; uint16_t*pr=PBF+(long)qi*KBK; if(lo_>hi_){ memset(pr,0,2L*KBK); continue; }
          __mmask16 mk[KBK/16]; __m512 vmx=_mm512_set1_ps(-1e30f);
          for(int j=0;j<KBK/16;j++){ long a=lo_-16*j, b=hi_-16*j; if(a<0)a=0; if(b>15)b=15; mk[j]=a>b?0:(__mmask16)(((1u<<(b+1))-1)&~((1u<<a)-1)); vmx=_mm512_mask_max_ps(vmx,mk[j],vmx,_mm512_loadu_ps(sr+16*j)); }
          float bm=_mm512_reduce_max_ps(vmx);
          if(bm>MX[qi]){ if(LS[qi]>0){ float f=expf(MX[qi]-bm); __m512 vf=_mm512_set1_ps(f); float*o=OA+(long)qi*hd; for(int j=0;j<hd;j+=16) _mm512_storeu_ps(o+j,_mm512_mul_ps(_mm512_loadu_ps(o+j),vf)); LS[qi]*=f; } MX[qi]=bm; }
          __m512 vm=_mm512_set1_ps(MX[qi]), acc=_mm512_setzero_ps();
          for(int j=0;j<KBK/16;j++){ __m256i hb=(__m256i)_mm512_cvtneps_pbh(_mm512_maskz_mov_ps(mk[j],vexp(_mm512_sub_ps(_mm512_loadu_ps(sr+16*j),vm)))); _mm256_storeu_si256((__m256i*)(pr+16*j),hb);
            acc=_mm512_add_ps(acc,_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(hb),16))); }   // the sum is of the bf16 weights actually used
          LS[qi]+=hsum(acc); }
        for(int qb=0;qb<nqg;qb+=5){ int ng=nqg-qb<5?nqg-qb:5; const uint16_t*a0=PBF+(long)qb*16*KBK; long ast=2L*KBK, ost=4L*hd;
          for(int ds=0;ds<hd/16;ds++){ float*od=OA+(long)qb*16*hd+ds*16;
            if(GASM){ atdot_a(VT[l]+((slot/32)*nkv+gk)*(long)hd*32+ds*512,64L*nkv*hd,a0,ast,32L*KBK,KBK/32,od,ost,64L*hd,ng,1); continue; }
            _tile_loadd(0,od,ost); if(ng>1)_tile_loadd(1,od+16L*hd,ost); if(ng>2)_tile_loadd(2,od+32L*hd,ost); if(ng>3)_tile_loadd(3,od+48L*hd,ost); if(ng>4)_tile_loadd(4,od+64L*hd,ost);
            for(int vb=0;vb<KBK/32;vb++){ _tile_loadd(7,VT[l]+((slot/32+vb)*nkv+gk)*(long)hd*32+ds*512,64); const uint16_t*a=a0+vb*32;
              _tile_loadd(5,a,ast); _tile_dpbf16ps(0,5,7);
              if(ng>1){ _tile_loadd(6,a+16L*KBK,ast); _tile_dpbf16ps(1,6,7); }
              if(ng>2){ _tile_loadd(5,a+32L*KBK,ast); _tile_dpbf16ps(2,5,7); }
              if(ng>3){ _tile_loadd(6,a+48L*KBK,ast); _tile_dpbf16ps(3,6,7); }
              if(ng>4){ _tile_loadd(5,a+64L*KBK,ast); _tile_dpbf16ps(4,5,7); } }
            _tile_stored(0,od,ost); if(ng>1)_tile_stored(1,od+16L*hd,ost); if(ng>2)_tile_stored(2,od+32L*hd,ost); if(ng>3)_tile_stored(3,od+48L*hd,ost); if(ng>4)_tile_stored(4,od+64L*hd,ost); } } }
  for(int qi=0;qi<nq;qi++){ float*o=ov[qi]; const float*oa=OA+(long)qi*hd; __m512 is=_mm512_set1_ps(LS[qi]>0?1.f/LS[qi]:0.f);
    for(int j=0;j<hd;j+=16) _mm512_storeu_ps(o+j,_mm512_mul_ps(_mm512_loadu_ps(oa+j),is)); } }

#ifdef G26
// [MOE-V1] The expert half of a 26B layer for T tokens (prompt reading, or a token and its drafts). Per token: the router
// (kernels/gemma.asm moe_route_a: 128 logits, the 8 largest, their softmax weights), then the chosen experts' products run
// on the same assembly kernels as every other weight (vnni4_a for a few tokens, AMX bfdot_a/bfbt4_a for many), gathering
// the tokens that chose an expert and scattering its results back with the token's weight times the expert's scale.
void moe_route_a(const float*W,const float*x,long K,long ne,int*sel,float*w);
// [ROUTER-MT-V1] 15 Nov 2026: the same router in two steps, so the 128 rows can be split across the threads
// (moe_logits_a: out[i] = W row i . x for n rows; moe_pick_a: the 8 largest of ne logits and their weights).
// Same dot-product and pick code as moe_route_a, so the logits, the chosen experts and their weights are bit-identical.
void moe_logits_a(const float*W,const float*x,long K,long n,float*out);
void moe_pick_a(const float*lg,long ne,int*sel,float*w);
// up to RROWS tokens per pass the threads split the router's rows (one token alone ran it on one thread: 2.7-3.1 ms of a
// ~46 ms pass); more tokens (prompt reading) keep one token per thread, which already uses every thread.
#define RROWS 64
static int *MSEL, *MLIST, *MSLOT, MCNT[NE], MACT[NE], NACT; static float *MWGT, *MRIN, *MOUT, *MGU, *MTW, *MRX, *MLG; static actb AMB, AEB;
static void moe_alloc(void){ long T=PB; MSEL=malloc(4*T*NEU); MWGT=malloc(4*T*NEU); MLIST=malloc(4L*NE*T); MSLOT=malloc(4L*NE*T); MTW=malloc(4L*NE*T);
  MRIN=aligned_alloc(64,4*T*D); MOUT=aligned_alloc(64,4*T*D); MGU=aligned_alloc(64,4L*T*NEU*2*FFE); MRX=aligned_alloc(64,4L*T*D); MLG=aligned_alloc(64,4L*T*NE); actb_alloc(&AMB,PB,D); actb_alloc(&AEB,PB*NEU,FFE); }
static void moe_gemm(const ptile*w,long e,long rg0,long rg1,const actb*X,const int*xr,const int*yr,int n,float*Y,long ldy,int accum,const float*tw){
  if(n<=0 || rg1<=rg0) return; const uint8_t*p=w->p+e*w->R*(w->K/32)*18;   // expert e: its own R rows of tiles
  if(USEAMX && n>=AMXMIN){ if(TCFG!=2){ amx_cfg_bf(); TCFG=2; } gemm_bf(w->fmt,p,w->R,w->K,rg0,rg1,0,0,w->K/32,0,X,xr,yr,n,Y,ldy,accum,tw); }
  else gemm_t(w->fmt,p,w->R,w->K,rg0,rg1,0,0,w->K/32,0,X,xr,yr,n,Y,ldy,accum,tw); }
// on entry: XB = residual after attention, TB = dense MLP output (before its norm). On exit XB = layer output.
// [MOE-TRIM-V1] 26 Nov 2026, operator: "an add-on MoE that would speed things up". The router picks 8 experts per token
// with softmax weights; when a few carry almost all of the weight the rest add little. GEMMA_MOE_P=p keeps, per token, the
// fewest experts (at least GEMMA_MOE_KMIN, default 1) whose weights add up to p of the total; GEMMA_MOE_PL=p0,p1,... sets p
// per layer; GEMMA_MOE_RENORM=1 scales the kept weights back up to the full total. Experts not kept are not read at all.
// Off unless GEMMA_MOE_P or GEMMA_MOE_PL is set. The rule is searched by wave/moetrim (AutoML-Zero, scored on the same
// next token as the full model).
static float MOEPL[NL]; static int MOEKMIN=1, MOEREN=0, MOEON=0; static long MOE_KEPT, MOE_ALL;
static inline int moe_keepmask(const float*w,float p,float*scale){ int ord[NEU]; for(int k=0;k<NEU;k++) ord[k]=k;
  for(int i=1;i<NEU;i++){ int v=ord[i], j=i; while(j>0 && w[ord[j-1]]<w[v]){ ord[j]=ord[j-1]; j--; } ord[j]=v; }
  float tot=0, cum=0, ks=0; int m=0; for(int k=0;k<NEU;k++) tot+=w[k];
  for(int r=0;r<NEU;r++){ int k=ord[r]; if(r<MOEKMIN || cum<p*tot){ m|=1<<k; ks+=w[k]; } cum+=w[k]; }
  *scale=(MOEREN&&ks>0)?tot/ks:1.f; return m; }
static void moe_block(glayer*y,gplay*g,int T,int tid){ int a=T*tid/NT,b=T*(tid+1)/NT; const float rs=1.f/sqrtf((float)D);
  if(T<=RROWS){
// [ROUTER-MT-V1] router inputs for this thread's tokens, then every thread takes NE/NT rows for all T tokens, then the pick
    for(int t=a;t<b;t++){ const float*x=XB+(long)t*D; float*q=MRX+(long)t*D; rmsw(q,x,0,D); for(int i=0;i<D;i++) q[i]*=rs*y->rsc[i];
      rmsw(MRIN+(long)t*D,x,y->pre_ffw2,D); }
    actb_quant(&AMB,MRIN,D,D,a,b); barrier();
    { long e0=(long)NE*tid/NT, e1=(long)NE*(tid+1)/NT; for(long e=e0;e<e1;e++) for(int t=0;t<T;t++) moe_logits_a(y->rw+e*D,MRX+(long)t*D,D,1,MLG+(long)t*NE+e); }
    barrier();
// one token: thread 0 picks right before it gathers (no extra barrier); several: each thread picks its own tokens
    if(T==1){ if(tid==0) moe_pick_a(MLG,NE,MSEL,MWGT); }
    else { for(int t=a;t<b;t++) moe_pick_a(MLG+(long)t*NE,NE,MSEL+t*NEU,MWGT+t*NEU); barrier(); }
  } else {
    for(int t=a;t<b;t++){ const float*x=XB+(long)t*D; float*r=MRIN+(long)t*D; rmsw(r,x,0,D); for(int i=0;i<D;i++) r[i]*=rs*y->rsc[i];
      moe_route_a(y->rw,r,D,NE,MSEL+t*NEU,MWGT+t*NEU); rmsw(r,x,y->pre_ffw2,D); }
    actb_quant(&AMB,MRIN,D,D,a,b); barrier(); }
  if(tid==0){ NACT=0; memset(MCNT,0,sizeof MCNT); GATHERGEN++;
    int ly=(int)(y-GL);
    for(int t=0;t<T;t++){ float sc=1.f; int msk=MOEON?moe_keepmask(MWGT+t*NEU,MOEPL[ly],&sc):(1<<NEU)-1; MOE_ALL+=NEU;   /* [MOE-TRIM-V1] */
      for(int k=0;k<NEU;k++){ if(!((msk>>k)&1)) continue; MOE_KEPT++; int e=MSEL[t*NEU+k], c=MCNT[e]++; if(!c) MACT[NACT++]=e; MLIST[(long)e*PB+c]=t; MSLOT[(long)e*PB+c]=t*NEU+k; MTW[(long)e*PB+c]=MWGT[t*NEU+k]*y->dsc[e]*sc; } } }
  barrier();
  { int W=USEAMX&&T*NEU/ (NACT?NACT:1)>=AMXMIN?AMXT:NT; if(tid<W){ long G=2*FFE/16, r0=G*tid/W, r1=G*(tid+1)/W;
      for(int i=0;i<NACT;i++){ int e=MACT[i]; moe_gemm(&g->gu,e,r0,r1,&AMB,MLIST+(long)e*PB,MSLOT+(long)e*PB,MCNT[e],MGU,2*FFE,0,0); } } }
  barrier();
  { long n=(long)T*NEU, s0=n*tid/NT, s1=n*(tid+1)/NT; for(long s=s0;s<s1;s++){ float*h=MGU+s*2*FFE; for(int i=0;i<FFE;i+=16) _mm512_storeu_ps(h+i,_mm512_mul_ps(vgelu(_mm512_loadu_ps(h+i)),_mm512_loadu_ps(h+FFE+i))); }
    actb_quant(&AEB,MGU,2*FFE,FFE,(int)s0,(int)s1); }
  for(int t=a;t<b;t++) memset(MOUT+(long)t*D,0,4L*D);
  barrier();
  { int W=USEAMX&&T*NEU/(NACT?NACT:1)>=AMXMIN?AMXT:NT; if(tid<W){ long G=D/16, r0=G*tid/W, r1=G*(tid+1)/W;
      for(int i=0;i<NACT;i++){ int e=MACT[i]; moe_gemm(&g->dn,e,r0,r1,&AEB,MSLOT+(long)e*PB,MLIST+(long)e*PB,MCNT[e],MOUT,D,1,MTW+(long)e*PB); } } }
  barrier();
  for(int t=a;t<b;t++){ float*tb=TB+(long)t*D,*mo=MOUT+(long)t*D,*x=XB+(long)t*D; rmsw(tb,tb,y->post_ffw1,D); rmsw(mo,mo,y->post_ffw2,D);
    for(int i=0;i<D;i++) tb[i]+=mo[i]; rmsw(tb,tb,y->post_ffw,D); for(int i=0;i<D;i++) x[i]=(x[i]+tb[i])*y->out_scale; }
  barrier(); }
#endif
static atomic_long ATT_NEXT;
#ifdef E2B
static float *PLEB,*PGB,*PRJB; static actb APB; static ptile PPROJ;
// per_layer_model_proj is stored F16 (1536 -> 8960); it becomes Q8_0-style 16-row tiles (P8: per-32 f16 scale, q+128 as u8)
// so the same tile kernels (VNNI for a few tokens, AMX for many) run it
static void build_pproj(void){ tinfo*t=need("per_layer_model_proj.weight");
  if(t->type!=T_F16 || t->ne[0]!=D || t->ne[1]!=(long)NL*PLD){ fprintf(stderr,"per_layer_model_proj type %d %ldx%ld\n",t->type,(long)t->ne[1],(long)t->ne[0]); exit(5); }
  long R=t->ne[1],K=t->ne[0],nb=K/32; const uint16_t*w=(const uint16_t*)(DATA+t->off); uint8_t*o=aligned_alloc(64,(R/16)*nb*544+64);
  for(long rg=0;rg<R/16;rg++) for(long b=0;b<nb;b++){ uint8_t*tl=o+(rg*nb+b)*544; uint16_t*sc=(uint16_t*)tl;
    for(int i=0;i<16;i++){ const uint16_t*row=w+(rg*16+i)*K+b*32; float v[32],am=0; for(int k=0;k<32;k++){ v[k]=h2f(row[k]); float a=fabsf(v[k]); if(a>am) am=a; }
      sc[i]=_cvtss_sh(am/127.f,0); float dq=h2f(sc[i]), id=dq?1.f/dq:0;
      for(int k=0;k<32;k++){ int q=(int)lrintf(v[k]*id); if(q>127) q=127; if(q<-127) q=-127; tl[32+64*(k/4)+4*i+(k%4)]=(uint8_t)(q+128); } } }
  PPROJ.fmt=P8; PPROJ.p=o; PPROJ.R=R; PPROJ.K=K; }
static void ple_alloc(void){ long T=PB; PLEB=aligned_alloc(64,4L*T*NL*PLD); PGB=aligned_alloc(64,4L*T*PLD); PRJB=aligned_alloc(64,4L*T*NL*PLD); actb_alloc(&APB,PB,PLD); build_pproj(); }
// per-layer inputs of the T tokens in the batch (XB holds their scaled embeddings): table row * sqrt(256)/sqrt(2)
// + rms(per_layer_model_proj . x) (eps scaled by D: the 1/sqrt(D) projection scale is folded into it) * norm / sqrt(2)
static void ple_inputs(const int*tok,int T,int tid){
  actb_quant(&AXB,XB,D,D,T*tid/NT,T*(tid+1)/NT); barrier();
  gemm_rows(&PPROJ,&AXB,T,PRJB,(long)NL*PLD,tid); barrier();
  { int a=T*tid/NT,b=T*(tid+1)/NT; const float ts=16.f/sqrtf(2.f), is2=1.f/sqrtf(2.f);
    for(int t=a;t<b;t++){ float*pe=PLEB+(long)t*NL*PLD; const float*pr=PRJB+(long)t*NL*PLD; q6k_row(PLE_TOK.p+(long)tok[t]*PLE_TOK.rowbytes,pe,(long)NL*PLD);
      for(int l=0;l<NL;l++){ const float*r=pr+(long)l*PLD; double ss=0; for(int i=0;i<PLD;i++) ss+=(double)r[i]*r[i]; float sc=1.f/sqrtf((float)(ss/PLD)+EPS*(float)D);
        for(int i=0;i<PLD;i++) pe[l*PLD+i]=pe[l*PLD+i]*ts+r[i]*sc*PLE_NORM[i]*is2; } } }
  barrier(); }
// end of a layer: x += rms(mlp)*post_ffw; x += rms(proj . (gelu(inp_gate . x) * per-layer input))*post_norm; x *= out_scale
static void ple_block(glayer*y,gplay*g,int l,int T,int tid){
  { int a=T*tid/NT,b=T*(tid+1)/NT; for(int t=a;t<b;t++){ float*tb=TB+(long)t*D,*x=XB+(long)t*D; rmsw(tb,tb,y->post_ffw,D); for(int i=0;i<D;i++) x[i]+=tb[i]; } }
  barrier(); actb_quant(&AXB,XB,D,D,T*tid/NT,T*(tid+1)/NT); barrier();
  gemm_rows(&g->pg,&AXB,T,PGB,PLD,tid); barrier();
  { long n=(long)T*PLD/16, a=n*tid/NT, b=n*(tid+1)/NT; for(long i=a;i<b;i++){ long t=(16*i)/PLD, c=(16*i)%PLD;
      _mm512_storeu_ps(PGB+16*i,_mm512_mul_ps(vgelu(_mm512_loadu_ps(PGB+16*i)),_mm512_loadu_ps(PLEB+t*(long)NL*PLD+(long)l*PLD+c))); } }
  barrier(); actb_quant(&APB,PGB,PLD,PLD,T*tid/NT,T*(tid+1)/NT); barrier();
  gemm_rows(&g->pp,&APB,T,TB,D,tid); barrier();
  { int a=T*tid/NT,b=T*(tid+1)/NT; for(int t=a;t<b;t++){ float*tb=TB+(long)t*D,*x=XB+(long)t*D; rmsw(tb,tb,y->ppost,D); for(int i=0;i<D;i++) x[i]=(x[i]+tb[i])*y->out_scale; } } }
#endif
static void layer_batch(int l,const int T,int pos0,int tid){ glayer*y=&GL[l]; gplay*g=&GP[l]; int hd=y->hd, nkv=y->nkv, grp=NH/nkv; long qd=(long)NH*hd, kd=(long)nkv*hd; const int NKW=y->kvown?nkv:0;
  double t0=now();
  rms_rows(XNB,XB,D,y->attn_norm,D,T,tid); barrier();
  actb_quant(&AXB,XNB,D,D,T*tid/NT,T*(tid+1)/NT); barrier();
  gemm_rows(&g->q,&AXB,T,QB,qd,tid); if(y->kvown) gemm_rows(&g->k,&AXB,T,KB,kd,tid); if(y->hasv) gemm_rows(&g->v,&AXB,T,VB,kd,tid); barrier();
  { const float*C=y->swa?RC_S:RC_G,*S=y->swa?RS_S:RS_G; long np=(long)T*(NH+NKW), a=np*tid/NT, b=np*(tid+1)/NT;
    for(long i=a;i<b;i++){ int t=i/(NH+NKW), h=i%(NH+NKW), pos=pos0+t;
      if(h<NH){ float*q=QB+t*qd+(long)h*hd; rmsw(q,q,y->q_norm,hd); rope(q,hd,pos,C,S); }
      else { int gk=h-NH; float*k=KB+t*kd+(long)gk*hd; float*kc=KC[l]+(KIDX(l,pos)*nkv+gk)*hd, *vc=VC[l]+(KIDX(l,pos)*nkv+gk)*hd;
        if(y->hasv) rmsw(vc,VB+t*kd+(long)gk*hd,0,hd); else rmsw(vc,k,0,hd);
        rmsw(kc,k,y->k_norm,hd); rope(kc,hd,pos,C,S); kv_tiles(l,pos,gk,kc,vc,hd,nkv); } } }
  if(tid==0) atomic_store(&ATT_NEXT,0);
  barrier(); if(tid==0) PTB[0]+=now()-t0; t0=now();
  // [ATT-ORDER-V1] Prompt attention, same arithmetic, different order. It used to walk (token, head) with a fixed share
  // of tokens per thread: every head belongs to another K/V group, so each query streamed a fresh 1 MB window of keys and
  // as much of values from memory (about 250 GB of traffic per sliding-window layer at 4,000 tokens), and the threads
  // with the late tokens had more to do while the others waited at the barrier (perf, 2026-11-12: 55% of prompt time in
  // this function, 19% in barrier, 11% in the weight GEMMs). Now the work is handed out as (K/V group, 32 tokens): the
  // queries a thread does one after another share all but one row of their window, which stays in its cache, and a
  // thread that finishes early takes the next piece.
  // [ATT-BLOCK-V1] and inside a piece the keys are walked in blocks of 32 with all of the piece's queries (at most 64)
  // against each block, so a block of keys or values is brought into the cache once per piece instead of once per query;
  // four keys are scored at a time (four independent sums: the old loop was one chain of 16-32 dependent FMAs per key).
  // Every score, every exp and every value sum is computed from the same numbers in the same order as before, so the
  // result is bit-identical. Measured 2026-11-12, 4,000-token prompt, 32 threads: attention 66.5 s before.
  // [ATT-AMX-V1] Prompt attention on AMX. A piece is one K/V group and up to 128 queries (64 tokens of a sliding-window
  // layer, 16 of a global one). The keys are walked 256 at a time; for each block: scores = Q.K^T as bf16 tile products,
  // exp against the running maximum of each query (when a later block raises the maximum, what was summed so far is
  // scaled down), then the value sum += P.V as tile products. Nothing the size of the context is kept per query, and a
  // block of keys or values is read once per 128 queries. Measured before, 24,010-token prompt: attention 297 s of 468 s.
  if(PICK && !y->swa && NSLOT==1 && y->kvown){ long s0=PSN[l]<pos0?PSN[l]:pos0; if(s0<0) s0=0; long n=pos0+T-s0, pa=s0+n*tid/NT, pb=s0+n*(tid+1)/NT;   /* [PICK-V1] */
    for(long p=pa;p<pb;p++) for(int gk=0;gk<nkv;gk++) pick_sketch(l,p,gk,KC[l]+(KIDX(l,p)*nkv+gk)*hd,hd,nkv); barrier(); if(tid==0) PSN[l]=pos0+T; barrier(); }
  if(PICK && T<=PICKT && pick_on(y,pos0)){ long np=(long)T*NH, a=np*tid/NT, b=np*(tid+1)/NT;
    for(long i=a;i<b;i++){ int t=i/NH, h=i%NH; pick_attend(l,h/grp,QB+t*qd+(long)h*hd,pos0+t,ATTB+t*qd+(long)h*hd,hd,nkv); } }
  else
  if(ATTAMX){ // pieces of (K/V group, tokens): at most 128 queries, and small enough that every thread has one when the batch is small
    int TC=ATQ/grp, tw=(int)((long)T*nkv/NT); if(tw<1) tw=1; if(TC>tw) TC=tw; long nch=(T+TC-1)/TC, items=(long)nkv*nch;
    for(;;){ long it=atomic_fetch_add(&ATT_NEXT,1); if(it>=items) break; int gk=(int)(it/nch), ta=(int)(it%nch)*TC, tb=ta+TC>T?T:ta+TC, nq=(tb-ta)*grp;
      const float*qv[ATQ]; float*ov[ATQ]; int lo[ATQ],hi[ATQ];
      for(int qi=0;qi<nq;qi++){ int t=ta+qi/grp, h=gk*grp+qi%grp, pos=pos0+t; qv[qi]=QB+(long)t*qd+(long)h*hd; ov[qi]=ATTB+(long)t*qd+(long)h*hd; hi[qi]=pos; lo[qi]=y->swa?(pos-SWAW+1>0?pos-SWAW+1:0):0; }
      att_piece(l,gk,nq,qv,lo,hi,ov); } }
  else
  { static __thread float*SCM,*ACC; static __thread double*SUM; if(!SCM){ SCM=aligned_alloc(64,4L*64*MAXP); ACC=aligned_alloc(64,4L*64*HDG); SUM=aligned_alloc(64,8L*64); }
    const int CH=y->swa?32:8, KBL=32, nv=hd/16; long nch=(T+CH-1)/CH, items=(long)nkv*nch;
    for(;;){ long it=atomic_fetch_add(&ATT_NEXT,1); if(it>=items) break; int gk=(int)(it/nch), ta=(int)(it%nch)*CH, tb=ta+CH>T?T:ta+CH, nq=(tb-ta)*grp;
      int PA=y->swa?(pos0+ta-SWAW+1>0?pos0+ta-SWAW+1:0):0, PE=pos0+tb-1;
      const float*Kg=KC[l]+(long)gk*hd, *Vg=VC[l]+(long)gk*hd; long kst=(long)nkv*hd;   // key / value of position p: Kg + p*kst
      for(int kb=PA;kb<=PE;kb+=KBL){ int ke=kb+KBL-1>PE?PE:kb+KBL-1;
        for(int qi=0;qi<nq;qi++){ int t=ta+qi/grp, h=gk*grp+qi%grp, pos=pos0+t, p0=y->swa?(pos-SWAW+1>0?pos-SWAW+1:0):0; int a=kb>p0?kb:p0, b=ke<pos?ke:pos; if(a>b) continue;
          const float*q=QB+t*qd+(long)h*hd; float*sc=SCM+(long)qi*MAXP; int p=a;
          for(;p+3<=b;p+=4){ const float*k0=Kg+KIDX(l,p)*kst,*k1=Kg+KIDX(l,p+1)*kst,*k2=Kg+KIDX(l,p+2)*kst,*k3=Kg+KIDX(l,p+3)*kst; __m512 s0=_mm512_setzero_ps(),s1=s0,s2=s0,s3=s0;
            for(int j=0;j<hd;j+=16){ __m512 qv=_mm512_loadu_ps(q+j); s0=_mm512_fmadd_ps(qv,_mm512_loadu_ps(k0+j),s0); s1=_mm512_fmadd_ps(qv,_mm512_loadu_ps(k1+j),s1); s2=_mm512_fmadd_ps(qv,_mm512_loadu_ps(k2+j),s2); s3=_mm512_fmadd_ps(qv,_mm512_loadu_ps(k3+j),s3); }
            sc[p-PA]=hsum(s0); sc[p-PA+1]=hsum(s1); sc[p-PA+2]=hsum(s2); sc[p-PA+3]=hsum(s3); }
          for(;p<=b;p++){ const float*k=Kg+KIDX(l,p)*kst; __m512 s0=_mm512_setzero_ps(); for(int j=0;j<hd;j+=16) s0=_mm512_fmadd_ps(_mm512_loadu_ps(q+j),_mm512_loadu_ps(k+j),s0); sc[p-PA]=hsum(s0); } } }
      for(int qi=0;qi<nq;qi++){ int t=ta+qi/grp, pos=pos0+t, p0=y->swa?(pos-SWAW+1>0?pos-SWAW+1:0):0; float*sc=SCM+(long)qi*MAXP; float mx=-1e30f; double sum=0;
        for(int p=p0;p<=pos;p++) if(sc[p-PA]>mx) mx=sc[p-PA];
        for(int p=p0;p<=pos;p++){ float e=expf(sc[p-PA]-mx); sum+=e; sc[p-PA]=e; }
        SUM[qi]=sum; memset(ACC+(long)qi*hd,0,4L*hd); }
      for(int kb=PA;kb<=PE;kb+=KBL){ int ke=kb+KBL-1>PE?PE:kb+KBL-1;
        for(int qi=0;qi<nq;qi++){ int t=ta+qi/grp, pos=pos0+t, p0=y->swa?(pos-SWAW+1>0?pos-SWAW+1:0):0; int a=kb>p0?kb:p0, b=ke<pos?ke:pos; if(a>b) continue;
          float*acc=ACC+(long)qi*hd; const float*sc=SCM+(long)qi*MAXP;
          for(int p=a;p<=b;p++){ const float*v=Vg+KIDX(l,p)*kst; __m512 we=_mm512_set1_ps(sc[p-PA]); for(int j=0;j<nv;j++) _mm512_store_ps(acc+16*j,_mm512_fmadd_ps(we,_mm512_loadu_ps(v+16*j),_mm512_load_ps(acc+16*j))); } } }
      for(int qi=0;qi<nq;qi++){ int t=ta+qi/grp, h=gk*grp+qi%grp; float*o=ATTB+t*qd+(long)h*hd; const float*acc=ACC+(long)qi*hd; __m512 is=_mm512_set1_ps((float)(1.0/SUM[qi]));
        for(int j=0;j<nv;j++) _mm512_storeu_ps(o+16*j,_mm512_mul_ps(_mm512_load_ps(acc+16*j),is)); } } }
  barrier(); if(tid==0) PTB[1]+=now()-t0; t0=now();
  actb_quant(&AQB,ATTB,qd,qd,T*tid/NT,T*(tid+1)/NT); barrier();
  gemm_rows(&g->o,&AQB,T,TB,D,tid); barrier();
  { int a=T*tid/NT,b=T*(tid+1)/NT; for(int t=a;t<b;t++){ float*tb=TB+(long)t*D,*x=XB+(long)t*D; rmsw(tb,tb,y->post_attn,D); for(int i=0;i<D;i++) x[i]+=tb[i]; rmsw(XNB+(long)t*D,x,y->ffn_norm,D); } }
  barrier();
  actb_quant(&AXB,XNB,D,D,T*tid/NT,T*(tid+1)/NT); barrier();
  gemm_rows(&g->gate,&AXB,T,HGB,FF,tid); gemm_rows(&g->up,&AXB,T,HUB,FF,tid); barrier();
  { long n=(long)T*FF/16, a=n*tid/NT, b=n*(tid+1)/NT; for(long i=a;i<b;i++) _mm512_storeu_ps(HGB+16*i,_mm512_mul_ps(vgelu(_mm512_loadu_ps(HGB+16*i)),_mm512_loadu_ps(HUB+16*i))); }
  barrier();
  actb_quant(&AHB,HGB,FF,y->ff,T*tid/NT,T*(tid+1)/NT); barrier();
  gemm_rows(&g->down,&AHB,T,TB,D,tid); barrier();
#ifdef G26
  if(y->moe) moe_block(y,g,T,tid); else
#endif
#ifdef E2B
  ple_block(y,g,l,T,tid);
#else
  { int a=T*tid/NT,b=T*(tid+1)/NT; for(int t=a;t<b;t++){ float*tb=TB+(long)t*D,*x=XB+(long)t*D; rmsw(tb,tb,y->post_ffw,D); for(int i=0;i<D;i++) x[i]=(x[i]+tb[i])*y->out_scale; } }
#endif
  barrier(); if(tid==0) PTB[2]+=now()-t0; }
// [MULTI-V1] One pass for several conversations at once. The weight products (projections, MLP: nearly all of the time,
// and limited by memory, not by how many tokens ride along) are done once for the tokens of all conversations; the
// position rotation, the K/V writes and the attention are done per conversation against its own slot.
static int MSEG, MS_B0[4], MS_T[4], MS_P0[4], MS_SLOT[4];
static void layer_multi(int l,const int T,int tid){ glayer*y=&GL[l]; gplay*g=&GP[l]; int hd=y->hd, nkv=y->nkv, grp=NH/nkv; long qd=(long)NH*hd, kd=(long)nkv*hd; const int NKW=y->kvown?nkv:0;
  double t0=now();
  rms_rows(XNB,XB,D,y->attn_norm,D,T,tid); barrier();
  actb_quant(&AXB,XNB,D,D,T*tid/NT,T*(tid+1)/NT); barrier();
  gemm_rows(&g->q,&AXB,T,QB,qd,tid); if(y->kvown) gemm_rows(&g->k,&AXB,T,KB,kd,tid); if(y->hasv) gemm_rows(&g->v,&AXB,T,VB,kd,tid); barrier();
  for(int sg=0;sg<MSEG;sg++){ if(tid==0) slot_use(MS_SLOT[sg]); barrier();
    const int sT=MS_T[sg], sP0=MS_P0[sg]; float*const sQB=QB+(long)MS_B0[sg]*qd,*const sKB=KB+(long)MS_B0[sg]*kd,*const sVB=VB+(long)MS_B0[sg]*kd,*const sATTB=ATTB+(long)MS_B0[sg]*qd;
  { const float*C=y->swa?RC_S:RC_G,*S=y->swa?RS_S:RS_G; long np=(long)sT*(NH+NKW), a=np*tid/NT, b=np*(tid+1)/NT;
    for(long i=a;i<b;i++){ int t=i/(NH+NKW), h=i%(NH+NKW), pos=sP0+t;
      if(h<NH){ float*q=sQB+t*qd+(long)h*hd; rmsw(q,q,y->q_norm,hd); rope(q,hd,pos,C,S); }
      else { int gk=h-NH; float*k=sKB+t*kd+(long)gk*hd; float*kc=KC[l]+(KIDX(l,pos)*nkv+gk)*hd, *vc=VC[l]+(KIDX(l,pos)*nkv+gk)*hd;
        if(y->hasv) rmsw(vc,sVB+t*kd+(long)gk*hd,0,hd); else rmsw(vc,k,0,hd);
        rmsw(kc,k,y->k_norm,hd); rope(kc,hd,pos,C,S); kv_tiles(l,pos,gk,kc,vc,hd,nkv); } } }
  if(tid==0) atomic_store(&ATT_NEXT,0);
  barrier(); if(tid==0) PTB[0]+=now()-t0; t0=now();
  if(ATTAMX){ // pieces of (K/V group, tokens): at most 128 queries, and small enough that every thread has one when the batch is small
    int TC=ATQ/grp, tw=(int)((long)sT*nkv/NT); if(tw<1) tw=1; if(TC>tw) TC=tw; long nch=(sT+TC-1)/TC, items=(long)nkv*nch;
    for(;;){ long it=atomic_fetch_add(&ATT_NEXT,1); if(it>=items) break; int gk=(int)(it/nch), ta=(int)(it%nch)*TC, tb=ta+TC>sT?sT:ta+TC, nq=(tb-ta)*grp;
      const float*qv[ATQ]; float*ov[ATQ]; int lo[ATQ],hi[ATQ];
      for(int qi=0;qi<nq;qi++){ int t=ta+qi/grp, h=gk*grp+qi%grp, pos=sP0+t; qv[qi]=sQB+(long)t*qd+(long)h*hd; ov[qi]=sATTB+(long)t*qd+(long)h*hd; hi[qi]=pos; lo[qi]=y->swa?(pos-SWAW+1>0?pos-SWAW+1:0):0; }
      att_piece(l,gk,nq,qv,lo,hi,ov); } }
  else
  { static __thread float*SCM,*ACC; static __thread double*SUM; if(!SCM){ SCM=aligned_alloc(64,4L*64*MAXP); ACC=aligned_alloc(64,4L*64*HDG); SUM=aligned_alloc(64,8L*64); }
    const int CH=y->swa?32:8, KBL=32, nv=hd/16; long nch=(sT+CH-1)/CH, items=(long)nkv*nch;
    for(;;){ long it=atomic_fetch_add(&ATT_NEXT,1); if(it>=items) break; int gk=(int)(it/nch), ta=(int)(it%nch)*CH, tb=ta+CH>sT?sT:ta+CH, nq=(tb-ta)*grp;
      int PA=y->swa?(sP0+ta-SWAW+1>0?sP0+ta-SWAW+1:0):0, PE=sP0+tb-1;
      const float*Kg=KC[l]+(long)gk*hd, *Vg=VC[l]+(long)gk*hd; long kst=(long)nkv*hd;   // key / value of position p: Kg + p*kst
      for(int kb=PA;kb<=PE;kb+=KBL){ int ke=kb+KBL-1>PE?PE:kb+KBL-1;
        for(int qi=0;qi<nq;qi++){ int t=ta+qi/grp, h=gk*grp+qi%grp, pos=sP0+t, p0=y->swa?(pos-SWAW+1>0?pos-SWAW+1:0):0; int a=kb>p0?kb:p0, b=ke<pos?ke:pos; if(a>b) continue;
          const float*q=sQB+t*qd+(long)h*hd; float*sc=SCM+(long)qi*MAXP; int p=a;
          for(;p+3<=b;p+=4){ const float*k0=Kg+KIDX(l,p)*kst,*k1=Kg+KIDX(l,p+1)*kst,*k2=Kg+KIDX(l,p+2)*kst,*k3=Kg+KIDX(l,p+3)*kst; __m512 s0=_mm512_setzero_ps(),s1=s0,s2=s0,s3=s0;
            for(int j=0;j<hd;j+=16){ __m512 qv=_mm512_loadu_ps(q+j); s0=_mm512_fmadd_ps(qv,_mm512_loadu_ps(k0+j),s0); s1=_mm512_fmadd_ps(qv,_mm512_loadu_ps(k1+j),s1); s2=_mm512_fmadd_ps(qv,_mm512_loadu_ps(k2+j),s2); s3=_mm512_fmadd_ps(qv,_mm512_loadu_ps(k3+j),s3); }
            sc[p-PA]=hsum(s0); sc[p-PA+1]=hsum(s1); sc[p-PA+2]=hsum(s2); sc[p-PA+3]=hsum(s3); }
          for(;p<=b;p++){ const float*k=Kg+KIDX(l,p)*kst; __m512 s0=_mm512_setzero_ps(); for(int j=0;j<hd;j+=16) s0=_mm512_fmadd_ps(_mm512_loadu_ps(q+j),_mm512_loadu_ps(k+j),s0); sc[p-PA]=hsum(s0); } } }
      for(int qi=0;qi<nq;qi++){ int t=ta+qi/grp, pos=sP0+t, p0=y->swa?(pos-SWAW+1>0?pos-SWAW+1:0):0; float*sc=SCM+(long)qi*MAXP; float mx=-1e30f; double sum=0;
        for(int p=p0;p<=pos;p++) if(sc[p-PA]>mx) mx=sc[p-PA];
        for(int p=p0;p<=pos;p++){ float e=expf(sc[p-PA]-mx); sum+=e; sc[p-PA]=e; }
        SUM[qi]=sum; memset(ACC+(long)qi*hd,0,4L*hd); }
      for(int kb=PA;kb<=PE;kb+=KBL){ int ke=kb+KBL-1>PE?PE:kb+KBL-1;
        for(int qi=0;qi<nq;qi++){ int t=ta+qi/grp, pos=sP0+t, p0=y->swa?(pos-SWAW+1>0?pos-SWAW+1:0):0; int a=kb>p0?kb:p0, b=ke<pos?ke:pos; if(a>b) continue;
          float*acc=ACC+(long)qi*hd; const float*sc=SCM+(long)qi*MAXP;
          for(int p=a;p<=b;p++){ const float*v=Vg+KIDX(l,p)*kst; __m512 we=_mm512_set1_ps(sc[p-PA]); for(int j=0;j<nv;j++) _mm512_store_ps(acc+16*j,_mm512_fmadd_ps(we,_mm512_loadu_ps(v+16*j),_mm512_load_ps(acc+16*j))); } } }
      for(int qi=0;qi<nq;qi++){ int t=ta+qi/grp, h=gk*grp+qi%grp; float*o=sATTB+t*qd+(long)h*hd; const float*acc=ACC+(long)qi*hd; __m512 is=_mm512_set1_ps((float)(1.0/SUM[qi]));
        for(int j=0;j<nv;j++) _mm512_storeu_ps(o+16*j,_mm512_mul_ps(_mm512_load_ps(acc+16*j),is)); } } }
  barrier(); }
  barrier(); if(tid==0) PTB[1]+=now()-t0; t0=now();
  actb_quant(&AQB,ATTB,qd,qd,T*tid/NT,T*(tid+1)/NT); barrier();
  gemm_rows(&g->o,&AQB,T,TB,D,tid); barrier();
  { int a=T*tid/NT,b=T*(tid+1)/NT; for(int t=a;t<b;t++){ float*tb=TB+(long)t*D,*x=XB+(long)t*D; rmsw(tb,tb,y->post_attn,D); for(int i=0;i<D;i++) x[i]+=tb[i]; rmsw(XNB+(long)t*D,x,y->ffn_norm,D); } }
  barrier();
  actb_quant(&AXB,XNB,D,D,T*tid/NT,T*(tid+1)/NT); barrier();
  gemm_rows(&g->gate,&AXB,T,HGB,FF,tid); gemm_rows(&g->up,&AXB,T,HUB,FF,tid); barrier();
  { long n=(long)T*FF/16, a=n*tid/NT, b=n*(tid+1)/NT; for(long i=a;i<b;i++) _mm512_storeu_ps(HGB+16*i,_mm512_mul_ps(vgelu(_mm512_loadu_ps(HGB+16*i)),_mm512_loadu_ps(HUB+16*i))); }
  barrier();
  actb_quant(&AHB,HGB,FF,y->ff,T*tid/NT,T*(tid+1)/NT); barrier();
  gemm_rows(&g->down,&AHB,T,TB,D,tid); barrier();
#ifdef G26
  if(y->moe) moe_block(y,g,T,tid); else
#endif
#ifdef E2B
  ple_block(y,g,l,T,tid);
#else
  { int a=T*tid/NT,b=T*(tid+1)/NT; for(int t=a;t<b;t++){ float*tb=TB+(long)t*D,*x=XB+(long)t*D; rmsw(tb,tb,y->post_ffw,D); for(int i=0;i<D;i++) x[i]=(x[i]+tb[i])*y->out_scale; } }
#endif
  barrier(); if(tid==0) PTB[2]+=now()-t0; }
// logits for rows [r0, r0+nr) of the batch into LOGB[0..nr) (no softcap: callers that need it apply it); XNB rows hold the normed h
static void logits_rows(int r0,int nr,int tid){ double t0=now();
  { int a=nr*tid/NT,b=nr*(tid+1)/NT; for(int t=a;t<b;t++) rmsw(XNB+(long)(r0+t)*D,XB+(long)(r0+t)*D,ONORM,D); } barrier();
  actb_quant(&AXB,XNB+(long)r0*D,D,D,nr*tid/NT,nr*(tid+1)/NT); barrier();
  gemm_rows(&POUT,&AXB,nr,LOGB,VOCAB,tid); barrier(); if(tid==0) PTB[3]+=now()-t0; }
static void forward_batch(const int*tok,int T,int pos0,int tid){
  if(PICK && tid==0) for(int l=0;l<NL;l++) if(PSN[l]>pos0) PSN[l]=pos0;   /* [PICK-V1] these positions get new keys: their sketches are redone */
  { int a=T*tid/NT,b=T*(tid+1)/NT; float s=sqrtf((float)D); for(int t=a;t<b;t++){ float*x=XB+(long)t*D; q6k_row(EMB.p+(long)tok[t]*EMB.rowbytes,x,D); for(int i=0;i<D;i++) x[i]*=s; } }
  barrier();
#ifdef E2B
  ple_inputs(tok,T,tid);
#endif
  for(int l=0;l<NL;l++) layer_batch(l,T,pos0,tid); }
static void forward_multi(const int*tok,int T,int tid){
  { int a=T*tid/NT,b=T*(tid+1)/NT; float s=sqrtf((float)D); for(int t=a;t<b;t++){ float*x=XB+(long)t*D; q6k_row(EMB.p+(long)tok[t]*EMB.rowbytes,x,D); for(int i=0;i<D;i++) x[i]*=s; } }
  barrier();
#ifdef E2B
  ple_inputs(tok,T,tid);
#endif
  for(int l=0;l<NL;l++) layer_multi(l,T,tid); }
// per-row argmax over LOGB rows [0,nr): each thread scans its vocab slice, thread 0 reduces
static float AMV[64][SPECT]; static int AMI[64][SPECT];
static void argmax_rows(int nr,int*out,int tid){ long G=VOCAB/16, a=16*(G*tid/NT), b=16*(G*(tid+1)/NT);   // [SPLIT16] slices of whole 16s: the scan reads 16 at a time (with 15 threads an unaligned slice ran past the vocabulary, 12 Nov 2026)
  for(int r=0;r<nr;r++){ const float*lg=LOGB+(long)r*VOCAB; __m512 bv=_mm512_set1_ps(-1e30f); __m512i bi=_mm512_setzero_si512(), id=_mm512_add_epi32(_mm512_set1_epi32((int)a),_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15));
    float vv[16]; int ii[16];
    if(GASM && b>a && (b-a)%16==0) amax_a(lg,a,b,vv,ii); else {
    for(long i=a;i<b;i+=16){ __m512 v=_mm512_loadu_ps(lg+i); __mmask16 m=_mm512_cmp_ps_mask(v,bv,_CMP_GT_OQ); bv=_mm512_mask_mov_ps(bv,m,v); bi=_mm512_mask_mov_epi32(bi,m,id); id=_mm512_add_epi32(id,_mm512_set1_epi32(16)); }
    _mm512_storeu_ps(vv,bv); _mm512_storeu_si512(ii,bi); } int bj=0; for(int j=1;j<16;j++) if(vv[j]>vv[bj]||(vv[j]==vv[bj]&&ii[j]<ii[bj])) bj=j; AMV[tid][r]=vv[bj]; AMI[tid][r]=ii[bj]; }
  barrier(); if(tid==0) for(int r=0;r<nr;r++){ int bt=0; for(int t=1;t<NT;t++) if(AMV[t][r]>AMV[bt][r]) bt=t; out[r]=AMI[bt][r]; } barrier(); }

// =====================================================================================================================
// Gemma 4 assistant (MTP drafter): 4 Q-only layers over the target's last SWA / global KV, all draft steps at position pos0.
//   x = [target_embed(tok)*sqrt(D) ; h] (2*5376) -> pre_proj -> 1024; per layer: rms*attn_norm, Q, rms*q_norm, rope(pos0),
//   attend over target KV (layer NL-2 for SWA, NL-1 for global), o-proj, rms*post_attn + res, rms*ffn_norm, gelu FFN,
//   rms*post_ffw + res, *out_scale; logits = tok_embd . rms(x)*output_norm;  h_next = post_proj . rms(x)*output_norm
// =====================================================================================================================
#define AD 1024
#define ANL 4
typedef struct { const float *attn_norm,*q_norm,*post_attn,*ffn_norm,*post_ffw; float out_scale; mat q,o,gate,up,down; int swa,hd; } alayer;
static alayer AL_[ANL]; static mat APRE, APOST, AEMB; static const float*AONORM; static int AFF;
static float ACAT[2*D] __attribute__((aligned(64))), AX_[AD] __attribute__((aligned(64))), AXN[AD] __attribute__((aligned(64))), AT[AD] __attribute__((aligned(64))), AH_[D] __attribute__((aligned(64)));
static float AQ[NH*HDG] __attribute__((aligned(64))), AATT[NH*HDG] __attribute__((aligned(64))), *AHG,*AHU,*DLOG;
static act AAX,AAC,AAQ,AAH,AAN;
static void load_assistant(const char*path,int nt){
  tinfo*TI0=TI; long NTI0=NTI; uint8_t*DATA0=DATA; long DS0=DATASZ; long b0=KV_BOS,e0=KV_EOS; int a0=KV_ADDBOS;
  load_gguf(path,nt); repack_all(nt); char n[128];
  APRE=M("nextn.pre_projection.weight"); APOST=M("nextn.post_projection.weight"); AEMB=M("token_embd.weight"); AONORM=F("output_norm.weight");
  for(int l=0;l<ANL;l++){ alayer*y=&AL_[l];
#define AN(s) (snprintf(n,128,"blk.%d." s,l),n)
    y->attn_norm=F(AN("attn_norm.weight")); y->q_norm=F(AN("attn_q_norm.weight")); y->post_attn=F(AN("post_attention_norm.weight")); y->ffn_norm=F(AN("ffn_norm.weight")); y->post_ffw=F(AN("post_ffw_norm.weight"));
    y->out_scale=*F(AN("layer_output_scale.weight")); y->q=M(AN("attn_q.weight")); y->o=M(AN("attn_output.weight")); y->gate=M(AN("ffn_gate.weight")); y->up=M(AN("ffn_up.weight")); y->down=M(AN("ffn_down.weight"));
#undef AN
    y->hd=y->q.rows/NH; y->swa=y->hd==HDS; if(y->hd!=HDS && y->hd!=HDG){ fprintf(stderr,"assistant layer %d head dim %d\n",l,y->hd); exit(7); } AFF=y->gate.rows;
    printf("assistant layer %d: %s hd %d q %ldx%ld ff %ld -> target KV layer %d\n",l,y->swa?"SWA":"global",y->hd,y->q.rows,y->q.K,y->gate.rows,y->swa?NL-2:NL-1); }
  if(APRE.K!=2*D || APRE.rows!=AD || APOST.rows!=D || AEMB.rows!=VOCAB || AEMB.type!=T_Q4TR){ fprintf(stderr,"assistant shapes pre %ldx%ld post %ldx%ld emb %ld type %d\n",APRE.rows,APRE.K,APOST.rows,APOST.K,AEMB.rows,AEMB.type); exit(7); }
  TI=TI0; NTI=NTI0; DATA=DATA0; DATASZ=DS0; KV_BOS=b0; KV_EOS=e0; KV_ADDBOS=a0;
  AHG=aligned_alloc(64,4L*AFF); AHU=aligned_alloc(64,4L*AFF); DLOG=aligned_alloc(64,4L*VOCAB);
  act_alloc(&AAX,AD); act_alloc(&AAC,2*D); act_alloc(&AAQ,NH*HDG); act_alloc(&AAH,AFF); act_alloc(&AAN,AD); }
static float DMX[64]; static int DMI[64]; static double DSUM[64]; static int DTOK; static float DPROB; static double PTD[4];
// one draft step: token tok (sampled at position pos0), h = target post-norm hidden (or previous h_next). Writes DTOK, DPROB, AH_ = h_next.
static void draft_step(int tok,const float*h,int pos0,int tid){ double t0=now();
#ifdef E2B
  if(tid==0){ DTOK=-1; DPROB=0.f; } barrier(); return;   /* [E2B-V1] no draft model: every caller sees a draft it must not use */
#endif

  if(tid==0){ q6k_row(EMB.p+(long)tok*EMB.rowbytes,ACAT,D); float s=sqrtf((float)D); for(int i=0;i<D;i++) ACAT[i]*=s; memcpy(ACAT+D,h,4L*D); } barrier();
  prep(&AAC,ACAT,2*D,0,1,tid,NT); barrier(); mv(&APRE,&AAC,AX_,tid,NT); barrier();
  for(int l=0;l<ANL;l++){ alayer*y=&AL_[l]; int hd=y->hd, tl=y->swa?NL-2:NL-1, nkv=GL[tl].nkv, grp=NH/nkv;
    if(tid==0) rmsw(AXN,AX_,y->attn_norm,AD); barrier(); prep(&AAX,AXN,AD,0,1,tid,NT); barrier(); mv(&y->q,&AAX,AQ,tid,NT); barrier();
    if(ATTAMX){ const float*C=y->swa?RC_S:RC_G,*S=y->swa?RS_S:RS_G; int p0=y->swa?(pos0-SWAW+1>0?pos0-SWAW+1:0):0;
      { SPLIT(NH,a,b); for(long hh=a;hh<b;hh++){ float*q=AQ+hh*hd; rmsw(q,q,y->q_norm,hd); rope(q,hd,pos0,C,S); } } barrier();
      for(int gk=tid;gk<nkv;gk+=NT){ const float*qv[ATQ]; float*ov[ATQ]; int lo[ATQ],hi[ATQ];   // [ATT-AMX-V1] was one head per thread, each reading every key and value of the context in f32
        for(int qi=0;qi<grp;qi++){ qv[qi]=AQ+(long)(gk*grp+qi)*hd; ov[qi]=AATT+(long)(gk*grp+qi)*hd; lo[qi]=p0; hi[qi]=pos0-1; }
        if(pos0-1>=p0) att_piece(tl,gk,grp,qv,lo,hi,ov); else for(int qi=0;qi<grp;qi++) memset(ov[qi],0,4L*hd); } }
    else
    { const float*C=y->swa?RC_S:RC_G,*S=y->swa?RS_S:RS_G; static __thread float*SC; if(!SC) SC=aligned_alloc(64,4L*MAXP); SPLIT(NH,a,b);
      int p0=y->swa?(pos0-SWAW+1>0?pos0-SWAW+1:0):0;
      for(long hh=a;hh<b;hh++){ float*q=AQ+hh*hd; rmsw(q,q,y->q_norm,hd); rope(q,hd,pos0,C,S); int gk=hh/grp; float mx=-1e30f;
        for(int p=p0;p<pos0;p++){ const float*k=KC[tl]+(KIDX(tl,p)*nkv+gk)*hd; __m512 s=_mm512_setzero_ps(); for(int j=0;j<hd;j+=16) s=_mm512_fmadd_ps(_mm512_loadu_ps(q+j),_mm512_loadu_ps(k+j),s); float v=hsum(s); SC[p]=v; if(v>mx) mx=v; }
        float*o=AATT+hh*hd; __m512 acc[32]; int nv=hd/16; for(int j=0;j<nv;j++) acc[j]=_mm512_setzero_ps(); double sum=0;
        for(int p=p0;p<pos0;p++){ float e=expf(SC[p]-mx); sum+=e; const float*v=VC[tl]+(KIDX(tl,p)*nkv+gk)*hd; __m512 we=_mm512_set1_ps(e); for(int j=0;j<nv;j++) acc[j]=_mm512_fmadd_ps(we,_mm512_loadu_ps(v+16*j),acc[j]); }
        __m512 is=_mm512_set1_ps(sum>0?(float)(1.0/sum):0.f); for(int j=0;j<nv;j++) _mm512_storeu_ps(o+16*j,_mm512_mul_ps(acc[j],is)); } }
    barrier(); prep(&AAQ,AATT,(long)NH*hd,0,1,tid,NT); barrier(); mv(&y->o,&AAQ,AT,tid,NT); barrier();
    if(tid==0){ rmsw(AT,AT,y->post_attn,AD); for(int i=0;i<AD;i++) AX_[i]+=AT[i]; rmsw(AXN,AX_,y->ffn_norm,AD); } barrier();
    prep(&AAX,AXN,AD,0,1,tid,NT); barrier();
    { long G=AFF/16, r0=16*(G*tid/NT), r1=16*(G*(tid+1)/NT); mvr(&y->gate,&AAX,AHG,r0,r1); mvr(&y->up,&AAX,AHU,r0,r1); for(long i=r0;i<r1;i+=16) _mm512_storeu_ps(AHG+i,_mm512_mul_ps(vgelu(_mm512_loadu_ps(AHG+i)),_mm512_loadu_ps(AHU+i))); }
    barrier(); prep(&AAH,AHG,AFF,0,1,tid,NT); barrier(); mv(&y->down,&AAH,AT,tid,NT); barrier();
    if(tid==0){ rmsw(AT,AT,y->post_ffw,AD); for(int i=0;i<AD;i++) AX_[i]=(AX_[i]+AT[i])*y->out_scale; rmsw(AXN,AX_,AONORM,AD); } barrier(); }
  if(tid==0) PTD[0]+=now()-t0; t0=now();
  prep(&AAN,AXN,AD,0,1,tid,NT); barrier();
  mv(&APOST,&AAN,AH_,tid,NT);
  { long G=VOCAB/16, a=16*(G*tid/NT), b=16*(G*(tid+1)/NT); mvr(&AEMB,&AAN,DLOG,a,b); float mx=-1e30f; int mi=a; for(long i=a;i<b;i++) if(DLOG[i]>mx){ mx=DLOG[i]; mi=i; } DMX[tid]=mx; DMI[tid]=mi; }
  barrier(); float gm=DMX[0]; int gi=DMI[0]; for(int t=1;t<NT;t++) if(DMX[t]>gm){ gm=DMX[t]; gi=DMI[t]; }
  { long G=VOCAB/16, a=16*(G*tid/NT), b=16*(G*(tid+1)/NT); __m512 s=_mm512_setzero_ps(), vm=_mm512_set1_ps(gm); for(long i=a;i<b;i+=16) s=_mm512_add_ps(s,vexp(_mm512_sub_ps(_mm512_loadu_ps(DLOG+i),vm))); DSUM[tid]=hsum(s); }
  barrier(); if(tid==0){ double s=0; for(int t=0;t<NT;t++) s+=DSUM[t]; DTOK=gi; DPROB=(float)(1.0/s); PTD[1]+=now()-t0; } barrier(); }

// =====================================================================================================================
// driver: MODE 0 plain decode, 3 perplexity (BATCH=1: batched chunk), 4 batched prefill + decode, 7 MTP speculative decode
// =====================================================================================================================
static int NGEN, MODE, NP, NCHUNK; static int PROMPT[1<<17], OUTTOK[1<<14]; static double T_PROMPT, T_GEN, NLL_SUM; static long NLL_N; static int BOS=-1, NOUT;
static int argmax_all(){ int b=0; for(int t=1;t<NT;t++) if(TMAX[t]>TMAX[b]) b=t;
#ifdef TPN
  return tp_argmax(TMAX[b],TARG[b]+TPR*VOCAB);   /* [TP-V1] best word over every part's share of the vocabulary */
#endif
  return TARG[b]; }
#ifdef E2B
static void forward_e2b(int tok,int pos,int tid,int want){ static int ONE[1]; if(tid==0) ONE[0]=tok; barrier(); forward_batch(ONE,1,pos,tid); if(!want) return;
  logits_rows(0,1,tid); if(tid==0){ int b=0; for(long i=0;i<VOCAB;i++){ LOGITS[i]=SOFTCAP*tanhf(LOGB[i]/SOFTCAP); if(LOGITS[i]>LOGITS[b]) b=i; } TMAX[0]=LOGITS[b]; TARG[0]=b; for(int t=1;t<NT;t++){ TMAX[t]=-1e30f; TARG[t]=0; } } barrier(); }
#endif
static double nll_row(const float*lg,int target,int cap){ double m=-1e30; for(int i=0;i<VOCAB;i++){ double v=cap?SOFTCAP*tanh(lg[i]/SOFTCAP):lg[i]; if(v>m) m=v; }
  double s=0; for(int i=0;i<VOCAB;i++){ double v=cap?SOFTCAP*tanh(lg[i]/SOFTCAP):lg[i]; s+=exp(v-m); } double t=cap?SOFTCAP*tanh(lg[target]/SOFTCAP):lg[target]; return log(s)+m-t; }
static double nll_of(int target){
#ifdef TPN
  /* [TP-V1] the softmax spans every part's share of the vocabulary */
  double m=-1e30; for(long i=0;i<VOCAB;i++) if(LOGITS[i]>m) m=LOGITS[i]; float M=(float)m, gm;
  float mx[TPN];   /* every part's maximum (a sum of one-hot rows), then the largest */ memset(mx,0,sizeof mx); mx[TPR]=M; tp_sum(mx,TPN); gm=mx[0]; for(int r=1;r<TPN;r++) if(mx[r]>gm) gm=mx[r];
  double sl=0; for(long i=0;i<VOCAB;i++) sl+=exp(LOGITS[i]-gm); long lo=(long)TPR*VOCAB; float v[2]={(float)sl, (target>=lo&&target<lo+VOCAB)?LOGITS[target-lo]:0.f}; tp_sum(v,2);
  return log(v[0])+gm-v[1];
#else
  return nll_row(LOGITS,target,0);
#endif
}
static void prefill(const int*tok,int n,int pos0,int tid){ for(int i=0;i<n;i+=PB){ int c=n-i<PB?n-i:PB; forward_batch(tok+i,c,pos0+i,tid); } }
static int KMAX=8; static float PMIN=0.f; static long SP_PASS,SP_DRAFT,SP_ACC; static double SP_TD,SP_TV;
static void speculate(int tid){ static int y0,p,k,DR[SPECT],BT[SPECT],AM[SPECT],ACC; static float HMAIN[D] __attribute__((aligned(64)));
  double t0=now(); prefill(PROMPT,NP,0,tid); logits_rows((NP-1)%PB,1,tid); argmax_rows(1,AM,tid);
  if(tid==0){ T_PROMPT=now()-t0; y0=AM[0]; memcpy(HMAIN,XNB+(long)((NP-1)%PB)*D,4L*D); NOUT=0; OUTTOK[NOUT++]=y0; p=NP; memset(PTB,0,sizeof PTB); } barrier();
  double tg=now();
  while(NOUT<NGEN){ double ta=now();
    if(tid==0) k=0; barrier();
    for(int i=0;i<KMAX;i++){ draft_step(i==0?y0:DR[i-1],i==0?HMAIN:AH_,p,tid); int stop=DPROB<PMIN; if(tid==0 && !stop) DR[k++]=DTOK; barrier(); if(stop) break; }
    if(tid==0){ SP_TD+=now()-ta; ta=now(); BT[0]=y0; for(int i=0;i<k;i++) BT[i+1]=DR[i]; } barrier();
    forward_batch(BT,k+1,p,tid); logits_rows(0,k+1,tid); argmax_rows(k+1,AM,tid);
    if(tid==0){ ACC=0; while(ACC<k && AM[ACC]==DR[ACC]) ACC++; for(int i=0;i<ACC && NOUT<(1<<14);i++) OUTTOK[NOUT++]=DR[i]; if(NOUT<(1<<14)) OUTTOK[NOUT++]=AM[ACC];
      y0=AM[ACC]; memcpy(HMAIN,XNB+(long)ACC*D,4L*D); p+=ACC+1; SP_PASS++; SP_DRAFT+=k; SP_ACC+=ACC; SP_TV+=now()-ta; }
    barrier(); }
  if(tid==0) T_GEN=now()-tg; }
// [TRACE-V1] 26 Nov 2026, operator: "build the inner search first" (AutoML-Zero for the draft-guessing policy). MODE 9 reads
// logged conversations with their true text (teacher forcing) and records, at every answer position t: what the target
// writes next (its argmax), the logged next token, and the draft model's guesses from there: an 8-deep greedy chain with its
// top 4 at each depth, and 3-deep greedy chains after the 2nd and 3rd first guesses. Also the time of a verify pass of
// 1..32 tokens and of one draft step. A search (wave/draft/policy_search.py) replays guessing policies on this file.
// Input TRACE_IN: lines "R N tok..." (R = first answer position). Output on stdout: S / P / D / B / COST lines.
static int TSEQ[MAXP]; static int TN_, TR_, TDONE, TALT[2], TOK_; static FILE*TIF;
static float THM[D] __attribute__((aligned(64))), TAH[D] __attribute__((aligned(64)));
static void dtop4(int*tk,float*pr){ float m=-1e30f; for(long i=0;i<VOCAB;i++) if(DLOG[i]>m) m=DLOG[i]; double s=0; for(long i=0;i<VOCAB;i++) s+=exp(DLOG[i]-m);
  float v4[4]; for(int j=0;j<4;j++){ tk[j]=-1; v4[j]=-1e30f; }
  for(long i=0;i<VOCAB;i++){ float v=DLOG[i]; if(v>v4[3]){ int j=3; while(j>0&&v>v4[j-1]){ v4[j]=v4[j-1]; tk[j]=tk[j-1]; j--; } v4[j]=v; tk[j]=(int)i; } }
  for(int j=0;j<4;j++) pr[j]=(float)(exp(v4[j]-m)/s); }
#ifndef G26
static long MOE_KEPT, MOE_ALL;
#endif
static void trace_seqs(int tid);
// [MOE-TRIM-V1] TRACE_RULES=- : expert-trimming rules from stdin, one per line ("kmin renorm p0,p1,...,p29"); every rule
// re-reads all of TRACE_IN with the model kept loaded, then "RULEDONE kept all" (a search can try many rules per load).
static void trace(int tid){ static int more; static char RB[8192];
  if(!getenv("TRACE_RULES")){ trace_seqs(tid); return; }
  for(;;){
#ifdef G26
    if(tid==0){ more=fgets(RB,sizeof RB,stdin)!=0; if(more){ char*q=RB; MOEKMIN=strtol(q,&q,10); MOEREN=strtol(q,&q,10); MOEON=1;
        for(int l=0;l<NL;l++){ while(*q==' '||*q==',') q++; MOEPL[l]=*q&&*q!='\n'?strtof(q,&q):1.f; } rewind(TIF); MOE_KEPT=MOE_ALL=0; } }
#else
    if(tid==0) more=0;
#endif
    barrier(); if(!more) break;
    trace_seqs(tid);
    if(tid==0) printf("RULEDONE %ld %ld\n",MOE_KEPT,MOE_ALL); barrier(); } }
static void trace_seqs(int tid){ static int AM[SPECT]; int tk[4]; float pr[4];
  for(int it=0;;it++){
    if(tid==0){ TOK_=(fscanf(TIF,"%d %d",&TR_,&TN_)==2) && TN_<MAXP-64 && TR_>0 && TR_<TN_; if(TOK_) for(int i=0;i<TN_;i++) if(fscanf(TIF,"%d",&TSEQ[i])!=1) TOK_=0; if(TOK_) printf("S %d %d %d\n",it,TR_,TN_); } barrier(); if(!TOK_) break;
    double ts=now();
    for(int c0=0;c0<TN_;c0+=PB){ int n=TN_-c0<PB?TN_-c0:PB; forward_batch(TSEQ+c0,n,c0,tid);
      int t0=c0>TR_-1?c0:TR_-1, t1=c0+n-1; if(t1>TN_-3) t1=TN_-3;
      for(int g0=t0;g0<=t1;g0+=SPECT){ int nr=t1-g0+1<SPECT?t1-g0+1:SPECT; logits_rows(g0-c0,nr,tid); argmax_rows(nr,AM,tid);
        for(int r=0;r<nr;r++){ int t=g0+r;
          if(tid==0){ memcpy(THM,XNB+(long)(g0-c0+r)*D,4L*D); printf("P %d %d %d %d\n",it,t,AM[r],TSEQ[t+1]); TDONE=AM[r]; } barrier();
          if(!getenv("TRACE_NODRAFT")) for(int d=1;d<=8;d++){ draft_step(TDONE,d==1?THM:AH_,t+1,tid);
            if(tid==0){ dtop4(tk,pr); printf("D %d %d %.4f %d %.4f %d %.4f %d %.4f\n",d,tk[0],pr[0],tk[1],pr[1],tk[2],pr[2],tk[3],pr[3]); if(d==1){ memcpy(TAH,AH_,4L*D); TALT[0]=tk[1]; TALT[1]=tk[2]; } TDONE=tk[0]; } barrier(); }
          if(!getenv("TRACE_NODRAFT")) for(int b=0;b<2;b++){ if(tid==0) TDONE=TALT[b]; barrier();
            for(int d=2;d<=4;d++){ draft_step(TDONE,d==2?TAH:AH_,t+1,tid); if(tid==0){ dtop4(tk,pr); printf("B %d %d %d %.4f %d %.4f\n",b+2,d,tk[0],pr[0],tk[1],pr[1]); TDONE=tk[0]; } barrier(); } } } } }
    if(tid==0) printf("SEQDONE %d %.1fs (experts kept %ld of %ld)\n",it,now()-ts,MOE_KEPT,MOE_ALL);
    if(it==0 && !getenv("TRACE_NODRAFT")){ static const int TS[]={1,2,3,4,6,8,12,16}; for(int i=0;i<8;i++){ double tb=now(); for(int rep_=0;rep_<3;rep_++) forward_batch(TSEQ,TS[i],TN_+8,tid); if(tid==0) printf("COST verify %d tokens %.1f ms\n",TS[i],1e3*(now()-tb)/3); barrier(); }
      double tb=now(); for(int rep_=0;rep_<5;rep_++) draft_step(TSEQ[0],THM,TN_,tid); if(tid==0) printf("COST draft step %.1f ms\n",1e3*(now()-tb)/5); barrier(); } } }
static void* run(void*p){ int tid=(int)(long)p; TID=tid; cpu_set_t s;CPU_ZERO(&s);CPU_SET(tid,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s); 
  barrier();
  if(MODE==7){ speculate(tid); return 0; }
  if(MODE==9){ trace(tid); return 0; }
  if(MODE==3){ int C=getenv("PPLC")?atoi(getenv("PPLC")):512; static int chunk[8192]; int B=getenv("BATCH")!=0;
    for(int ch=0;ch<NCHUNK;ch++){ if(tid==0){ memcpy(chunk,PROMPT+(long)ch*C,4L*C); if(BOS>=0) chunk[0]=BOS; } barrier(); double t0=now();
      if(B && getenv("PPLDBG")){ int h=C/2; double v[4];   /* [PICK-V1] debug: the same next-token score four ways */
        forward_batch(chunk,h+1,0,tid); logits_rows(h,1,tid); if(tid==0) v[0]=nll_row(LOGB,chunk[h+1],1); barrier();
        forward_batch(chunk,h,0,tid); forward_batch(chunk+h,1,h,tid); logits_rows(0,1,tid); if(tid==0) v[1]=nll_row(LOGB,chunk[h+1],1); barrier();
        forward_batch(chunk,h-1,0,tid); forward_batch(chunk+h-1,2,h-1,tid); logits_rows(1,1,tid); if(tid==0) v[2]=nll_row(LOGB,chunk[h+1],1); barrier();
        forward_batch(chunk,h-16,0,tid); forward_batch(chunk+h-16,17,h-16,tid); logits_rows(16,1,tid); if(tid==0){ v[3]=nll_row(LOGB,chunk[h+1],1); printf("DBG nll of the same token: all at once %.3f | then 1 %.3f | then 2 %.3f | then 17 %.3f\n",v[0],v[1],v[2],v[3]); } barrier(); }
      else if(B && getenv("PPLDEC")){ for(int i=0;i<C/2+1;i+=PB){ int c=C/2+1-i<PB?C/2+1-i:PB; forward_batch(chunk+i,c,i,tid); } double td=now();   /* [PICK-V1] the first half as a prompt, then one token at a time; same tokens scored as BATCH */
        for(int r=C/2;r<C-1;r++){ if(r>C/2) forward_batch(chunk+r,1,r,tid); logits_rows(r>C/2?0:(C/2)%PB,1,tid);
          if(tid==0){ double v=nll_row(LOGB,chunk[r+1],1); NLL_SUM+=v; NLL_N++; if(getenv("PPLV") && (r-C/2<12 || (r-C/2)%32==0)) printf("r %d nll %.3f\n",r,v); } barrier(); }
        if(tid==0) printf("writing one token at a time: %.1f ms per token over %d tokens (context %d to %d)\n",1e3*(now()-td)/(C-1-C/2),C-1-C/2,C/2,C-1); }
      else if(B){ forward_batch(chunk,C,0,tid);
        for(int r0=C/2;r0<C-1;r0+=SPECT){ int nr=C-1-r0<SPECT?C-1-r0:SPECT; logits_rows(r0,nr,tid);
          for(int r=tid;r<nr;r+=NT){ double v=nll_row(LOGB+(long)r*VOCAB,chunk[r0+r+1],1); AMV[r][0]=(float)v; } barrier();   /* [PICK-V1] was tid<nr: with fewer threads than SPECT rows the rest were scored as 0 */
          if(tid==0) for(int r=0;r<nr;r++){ NLL_SUM+=AMV[r][0]; NLL_N++; if(getenv("PPLV") && (r0+r-C/2<12 || (r0+r-C/2)%32==0)) printf("r %d nll %.3f\n",r0+r,AMV[r][0]); } barrier(); } }
      else for(int t=0;t<C-1;t++){ forward(chunk[t],t,tid,t>=C/2); if(tid==0 && t>=C/2){ NLL_SUM+=nll_of(chunk[t+1]); NLL_N++; } barrier(); }
      if(tid==0) printf("chunk %d: running PPL %.4f (%ld scored) %.1fs\n",ch+1,exp(NLL_SUM/NLL_N),NLL_N,now()-t0); barrier(); }
    return 0; }
  double t0=now();
  if(MODE==4){ static int am[1]; prefill(PROMPT,NP,0,tid); logits_rows((NP-1)%PB,1,tid);   /* [LASTROW-V1] was row NP-1: past the batch buffers for any prompt over 512 tokens */ argmax_rows(1,am,tid); if(tid==0){ T_PROMPT=now()-t0; OUTTOK[0]=am[0]; } }
  else { int sc=getenv("SCORE_FROM")?atoi(getenv("SCORE_FROM")):NP; double nl=0; int nn=0;   /* [TP-V1] SCORE_FROM=k: also score the prompt's own tokens after position k */
    for(int i=0;i<NP;i++){ forward(PROMPT[i],i,tid,i==NP-1||i>=sc); if(tid==0 && i>=sc && i+1<NP){ double v=nll_of(PROMPT[i+1]); nl+=v; nn++; printf("SCORE %d %.4f\n",i,v); } barrier(); }
    if(tid==0 && nn) printf("SCORE mean %.4f over %d tokens\n",nl/nn,nn);
    if(tid==0){ T_PROMPT=now()-t0; OUTTOK[0]=argmax_all(); } }
  if(tid==0) memset(PT,0,sizeof PT); barrier(); double tg=now();
  for(int g=1;g<NGEN;g++){ forward(OUTTOK[g-1],NP+g-1,tid,1); if(tid==0) OUTTOK[g]=argmax_all(); barrier(); }
  if(tid==0){ T_GEN=now()-tg; NOUT=NGEN; } return 0; }
// =====================================================================================================================
// [SERVE-V1] mode 8: a long-running engine. One job per line on stdin, tokens streamed on stdout (the shape of engine_oss):
//   G keep maxgen nstop s1..sk n t1..tn    keep = positions of the previous state that stay; t = the new prompt tokens
//                                          (n >= 1) read at positions keep..; then write with the draft model until a
//                                          stop token (one of s) or maxgen tokens
//   reply: "T id" per token, then "D npos prompt_s gen_s passes accepted drafts"   (npos: positions now valid)
//          or "E reason" (nothing was done)
//   Q                                      quit
// Greedy only. The workers sleep on a condition variable between jobs (the barrier they use inside a job spins).
// Going back: the sliding-window layers keep a ring of KRING positions, so a job may keep at most KRING-SWAW positions
// fewer than the furthest one ever written since the last full read; deeper than that the caller has to send keep=0.
// [SLOT-V1] 12 Nov 2026. A second, small conversation slot. Flow Hood's housekeeping calls (titles, "is it solved" checks,
// plans) have short prompts of their own; with one conversation in memory each of them threw the main one out and the
// main 16,000-token prompt was read again afterwards (80 s). Slot 1 holds up to SIDEP positions (ring of 2,048 for the
// sliding-window layers, about 7 GB); "S n" on stdin selects the slot for the jobs that follow. Slot 0 is the full one.
static float *KCS[3][NL],*VCS[3][NL]; static uint16_t *KTS[3][NL],*VTS[3][NL];
// [E2B-V1] layers without K/V of their own read (never write) their source layer's cache, in every slot
static void kv_alias(void){ for(int l=0;l<NL;l++) if(!GL[l].kvown){ int s=GL[l].kvsrc; KC[l]=KC[s]; VC[l]=VC[s]; KT[l]=KT[s]; VT[l]=VT[s]; KMSK[l]=KMSK[s];
  for(int sl=0;sl<3;sl++){ KCS[sl][l]=KCS[sl][s]; VCS[sl][l]=VCS[sl][s]; KTS[sl][l]=KTS[sl][s]; VTS[sl][l]=VTS[sl][s]; } } }
static void slot_alloc(void){   // slot 0: the one allocated at start (full). GEMMA_FULL_SLOTS=2: slot 1 full as well. The last slot is the small one.
  int full2=getenv("GEMMA_FULL_SLOTS")&&atoi(getenv("GEMMA_FULL_SLOTS"))>=2; KRS[0]=KRING; for(int l=0;l<NL;l++){ KCS[0][l]=KC[l]; VCS[0][l]=VC[l]; KTS[0][l]=KT[l]; VTS[0][l]=VT[l]; }
  NSLOT=full2?3:2;
  for(int sl=1;sl<NSLOT;sl++){ int big=full2&&sl==1; KRS[sl]=big?KRS[0]:2048; SLIM[sl]=big?MAXP:SIDEP;
    for(int l=0;l<NL;l++){ if(!GL[l].kvown) continue; long rows=GL[l].swa?KRS[sl]:SLIM[sl], n=rows*GL[l].nkv*GL[l].hd; KCS[sl][l]=aligned_alloc(2L<<20,(4*n+(2L<<20)-1)&~((2L<<20)-1)); VCS[sl][l]=aligned_alloc(2L<<20,(4*n+(2L<<20)-1)&~((2L<<20)-1));
      memset(KCS[sl][l],0,4*n); memset(VCS[sl][l],0,4*n);
      if(ATTAMX){ KTS[sl][l]=aligned_alloc(2L<<20,(2*n+(2L<<20)-1)&~((2L<<20)-1)); VTS[sl][l]=aligned_alloc(2L<<20,(2*n+(2L<<20)-1)&~((2L<<20)-1)); memset(KTS[sl][l],0,2*n); memset(VTS[sl][l],0,2*n); } } }
  kv_alias(); printf("slots: %d (%s)\n",NSLOT,full2?"two full, one small":"one full, one small"); }
static void slot_use(int sl){ if(sl<0||sl>=NSLOT||sl==SLOT) return; SLOT=sl; KRING=KRS[sl];
  for(int l=0;l<NL;l++){ KC[l]=KCS[sl][l]; VC[l]=VCS[sl][l]; KT[l]=KTS[sl][l]; VT[l]=VTS[sl][l]; KMSK[l]=GL[l].swa?KRING-1:0x7fffffffL; } }
static pthread_mutex_t JM=PTHREAD_MUTEX_INITIALIZER; static pthread_cond_t JC=PTHREAD_COND_INITIALIZER, JD=PTHREAD_COND_INITIALIZER; static long JGEN,JDONE; static int JQUIT;
static int JKEEP,JMAX,JNSTOP,JSTOP[16],LOOPL;
// [E2B-COPY-V1] 16 Nov 2026: E2B has no draft model, so a copy guess was never used (it waited for a draft token
// that agrees with it). Copy guesses stand on their own there: the batched pass checks them exactly as before, so the
// output cannot change; a wrong guess only costs a slightly wider pass.
#ifdef E2B
#define NODRAFT 1
#else
#define NODRAFT 0
#endif
// [COPY-V1] Drafts from the conversation itself. When the model is writing something it has already seen (code it is
// editing, a path, a quoted tool result), the last few tokens written also appear earlier in the context and what
// followed them there is a very good guess for what comes next. Such a guess costs nothing to make and can be 15
// tokens long; the 31B checks it in the same pass as any other draft, so the output cannot change. The draft model is
// used when there is no match, and when its own first token disagrees with the copy guess.
static int LKMIN=3, LKON=1, LKCOOL; static long LK_PASS, LK_ACC, LK_TRIED;
// [MEM-COPY-V1] 16 Nov 2026, operator: "a lot of what's written is repetitive". Copy guesses also come from what this slot
// wrote in EARLIER jobs (its own answers, thoughts and tool calls), not only from the current prompt: a ring of the last
// 65,536 written tokens per slot with a 3-token hash index (an order-3 Markov memory of the model's own writing). The longer
// match wins (the prompt on a tie). Same check as every guess, so the text is the model's own. NOMEMCOPY=1 turns it off.
// Measured beforehand on 14 real Gemma Lite requests: 1.60 -> 1.96 tokens per pass.
#define MEMN (1<<16)
#define MEMHS (1<<17)
typedef struct { int tok[MEMN]; int prev[MEMN]; int ht[MEMHS]; long n; } memring;
static memring *MEMR[3]; static int MEMON=1, LASTMEM; static long MEM_PASS, MEM_TRIED, MEM_ACC;
static inline unsigned mem_h(int a,int b,int c){ return ((unsigned)a*0x9E3779B1u ^ (unsigned)b*0x85EBCA77u ^ (unsigned)c*0xC2B2AE3Du) & (MEMHS-1); }
static memring* mem_of(int sl){ if(sl<0||sl>2) return 0; if(!MEMR[sl]){ MEMR[sl]=calloc(1,sizeof(memring)); } return MEMR[sl]; }
// [MEMKEEP-V1] 26 Nov 2026, operator: "keeping the memory of earlier answers across restarts or storing whole frequently-used
// answers: try this". GEMMA_MEMFILE=path: slot 0's memory is read from that file at start (its last 65,536 tokens) and
// every token the model writes is added to it, so a restarted engine copies from what it wrote before the restart.
// GEMMA_MEMSEED=path: tokens loaded into slot 2's memory at start (e.g. stored answers), read only. Files are int32 tokens,
// -1 between answers; the memory file is kept to its last 65,536 tokens at every start and is mode 0600.
#include <sys/stat.h>
static FILE*MEMF; static int MEMFSL=-1;
static void mem_push(int sl,int t){ if(!MEMON) return; memring*M=mem_of(sl); if(!M) return; long i=M->n; M->tok[i&(MEMN-1)]=t; M->prev[i&(MEMN-1)]=0;
  if(t>=0 && i>=2){ int a=M->tok[(i-2)&(MEMN-1)], b=M->tok[(i-1)&(MEMN-1)]; if(a>=0&&b>=0){ unsigned h=mem_h(a,b,t); M->prev[i&(MEMN-1)]=M->ht[h]; M->ht[h]=(int)((i&0x7fffffff)+1); } }
  M->n=i+1; if(MEMF && sl==MEMFSL) fwrite(&t,4,1,MEMF); }
static void mem_flush(void){ if(MEMF) fflush(MEMF); }
static void mem_load(const char*path,int sl,int keep){ long n=0; int*buf=0; FILE*f=fopen(path,"rb");
  if(f){ fseek(f,0,SEEK_END); long sz=ftell(f)/4, st=sz>MEMN?sz-MEMN:0; buf=malloc(4*(sz-st+1)); fseek(f,st*4,SEEK_SET); n=(long)fread(buf,4,sz-st,f); fclose(f); for(long i=0;i<n;i++) mem_push(sl,buf[i]); }
  if(keep){ int fd=open(path,O_WRONLY|O_CREAT|O_TRUNC,0600); if(fd>=0){ fchmod(fd,0600); MEMF=fdopen(fd,"wb"); if(MEMF){ if(n) fwrite(buf,4,n,MEMF); fflush(MEMF); MEMFSL=sl; } } }
  free(buf); printf("memory: %ld tokens read from %s into slot %d%s\n",n,path,sl,keep?" (and new writing is kept there)":""); }
static void mem_flush(void);
static void mem_sep(int sl){ mem_push(sl,-1); mem_flush(); }
static int mem_best(const int*hist,int p,int*bsl,long*bend){   // longest match of hist[..p] ending in any slot's memory
  if(!MEMON||p<2) return 0; unsigned h=mem_h(hist[p-2],hist[p-1],hist[p]); int best=0;
  for(int sl=0;sl<3;sl++){ memring*M=MEMR[sl]; if(!M) continue; long lo=M->n-MEMN+64; int q=M->ht[h], steps=0;
    while(q>0 && steps<64){ long e=(long)q-1; if(e<lo||e>=M->n) break;
      if(e>=M->n-1){ q=M->prev[e&(MEMN-1)]; steps++; continue; }   /* the newest token itself: nothing after it to guess */
      int m=0; while(m<32 && e-m>=lo && p-m>=0 && M->tok[(e-m)&(MEMN-1)]==hist[p-m]) m++;
      if(m>best){ best=m; *bsl=sl; *bend=e; } if(m>=32) break;
      q=M->prev[e&(MEMN-1)]; steps++; } }
  return best; }
static int copy_draft(int p,int*dr,int kmax){   // HIST[0..p] known (HIST[p] = the token about to be read); -> number of guessed tokens
  LASTMEM=0; if(!LKON||LKCOOL>0||p<LKMIN) return 0; int best=0, bj=-1;
  for(int j=p-1;j>=LKMIN-1;j--){ if(HIST[j]!=HIST[p]) continue; int m=1; while(m<32 && j-m>=0 && HIST[j-m]==HIST[p-m]) m++;
    if(m>best){ best=m; bj=j; if(m>=32) break; } }
  int msl=-1; long me=-1; int mb=mem_best(HIST,p,&msl,&me);
  if(mb>best && mb>=LKMIN){ memring*M=MEMR[msl]; if(kmax>2*mb) kmax=2*mb; int n=0;
    while(n<kmax && me+1+n<M->n){ int t=M->tok[(me+1+n)&(MEMN-1)]; if(t<0) break; dr[n++]=t; }
    if(n>0){ LASTMEM=1; return n; } }
  if(best<LKMIN) return 0; if(kmax>2*best) kmax=2*best;   /* a short match may be chance: guess no further than twice its length */ int n=0; while(n<kmax && bj+1+n<=p){ dr[n]=HIST[bj+1+n]; n++; } return n; }
// [LOOP-V1] Greedy writing can fall into repeating itself for ever (12 Nov 2026: 16,384 tokens of one block, 14 minutes).
// Stop when the newest tokens are one block of 8..256 tokens repeated at least 4 times over at least 128 tokens.
static int looping(int g0,int p){   // generated tokens are HIST[g0..p]
  for(int L=8;L<=256;L++){ int r=128/L+1; if(r<4) r=4; if(p-g0+1<r*L) break; int ok=1;
    for(int k=1;k<r&&ok;k++) if(memcmp(HIST+p-L+1,HIST+p-(k+1)*L+1,4L*L)) ok=0;
    if(ok) return L; }
  return 0; }
static inline int is_stop(int t){ for(int i=0;i<JNSTOP;i++) if(JSTOP[i]==t) return 1; return 0; }
static void serve_job(int tid){ static int y0,p,k,DR[SPECT],BT[SPECT],AM[SPECT],ACC,fin,uselk,nlk,stop0,LK[SPECT]; static float HMAIN[D] __attribute__((aligned(64))); static double tg;
  double t0=now(); prefill(PROMPT,NP,JKEEP,tid); logits_rows((NP-1)%PB,1,tid); argmax_rows(1,AM,tid);
  if(tid==0){ T_PROMPT=now()-t0; y0=AM[0]; memcpy(HMAIN,XNB+(long)((NP-1)%PB)*D,4L*D); NOUT=1; p=JKEEP+NP; HIST[p]=y0; mem_sep(SLOT); mem_push(SLOT,y0); if(p>NPOSW) NPOSW=p; printf("T %d\n",y0); fin=is_stop(y0)||NOUT>=JMAX;
    memset(PTB,0,sizeof PTB); SP_PASS=SP_DRAFT=SP_ACC=0; SP_TD=SP_TV=0; LK_PASS=LK_ACC=LK_TRIED=0; MEM_PASS=MEM_TRIED=MEM_ACC=0; LKCOOL=0; LOOPL=0; tg=now(); } barrier();
  while(!fin){ double ta=now();
    if(tid==0){ nlk=copy_draft(p,LK,SPECT-1); k=0; } barrier();
    draft_step(y0,HMAIN,p,tid);   // the draft model's first token decides: a copy guess is used only when the two agree on it
    if(tid==0){ stop0=DPROB<PMIN; uselk=nlk>0 && (NODRAFT || DTOK==LK[0]); if(uselk){ for(int i=0;i<nlk;i++) DR[i]=LK[i]; k=nlk; } else if(!stop0) DR[k++]=DTOK; } barrier();
    if(!uselk && !stop0) for(int i=1;i<KMAX;i++){ draft_step(DR[i-1],AH_,p,tid); int stop=DPROB<PMIN; if(tid==0 && !stop) DR[k++]=DTOK; barrier(); if(stop) break; }
    if(tid==0){ SP_TD+=now()-ta; ta=now(); BT[0]=y0; for(int i=0;i<k;i++) BT[i+1]=DR[i]; } barrier();
    forward_batch(BT,k+1,p,tid); logits_rows(0,k+1,tid); argmax_rows(k+1,AM,tid);
    if(tid==0){ if(p+k+1>NPOSW) NPOSW=p+k+1; ACC=0; while(ACC<k && AM[ACC]==DR[ACC]) ACC++; int done=0, adv=0;
      if(uselk){ LK_PASS++; LK_TRIED+=k; LK_ACC+=ACC; if(LASTMEM){ MEM_PASS++; MEM_TRIED+=k; MEM_ACC+=ACC; } }
      for(int i=0;i<ACC && !done;i++){ printf("T %d\n",DR[i]); NOUT++; adv++; HIST[p+adv]=DR[i]; mem_push(SLOT,DR[i]); if(is_stop(DR[i])||NOUT>=JMAX) done=1; }
      if(!done){ printf("T %d\n",AM[ACC]); NOUT++; adv++; y0=AM[ACC]; HIST[p+adv]=y0; mem_push(SLOT,y0); memcpy(HMAIN,XNB+(long)ACC*D,4L*D); if(is_stop(y0)||NOUT>=JMAX) done=1; }
      p+=adv; SP_PASS++; SP_DRAFT+=k; SP_ACC+=ACC; SP_TV+=now()-ta; fin=done; if(!fin && (LOOPL=looping(JKEEP+NP,p))) fin=1; }
    barrier(); }
  if(tid==0){ mem_flush(); printf("D %d %.3f %.3f %ld %ld %ld %ld %ld %ld %d\n",p,T_PROMPT,now()-tg,SP_PASS,SP_ACC,SP_DRAFT,LK_PASS,LK_ACC,LK_TRIED,LOOPL); if(MEM_PASS) fprintf(stderr,"memcopy: %ld of %ld guessed taken in %ld passes\n",MEM_ACC,MEM_TRIED,MEM_PASS); } }
// [MULTI-V1] "M n" + n job lines "slot keep maxgen nstop s.. n t..": the n conversations (one per slot) are read one after
// another and then WRITTEN TOGETHER: every pass carries each conversation's next token and its drafts (16 tokens in all).
// Replies: "T j id" per token, "D j npos prompt_s gen_s passes accepted drafts copypasses copyacc copytried loop" per job.
#define MJN 2
static volatile int MJ_cancel[MJN];   /* [CANCEL-V1] "X id": end that job at the next pass (the caller hung up) */
static int MJ, MJMODE, MJ_slot[MJN], MJ_keep[MJN], MJ_max[MJN], MJ_nstop[MJN], MJ_stop[MJN][16], MJ_np[MJN], *MJ_tok[MJN], MJ_y0[MJN], MJ_p[MJN], MJ_k[MJN], MJ_DR[MJN][SPECT], MJ_fin[MJN], MJ_nout[MJN], MJ_b0[MJN], MJ_lk[MJN], MJ_g0[MJN], MJ_loop[MJN];
static long MJ_pass[MJN], MJ_acc[MJN], MJ_dr[MJN], MJ_lkp[MJN], MJ_lka[MJN], MJ_lkt[MJN]; static double MJ_tp[MJN]; static float MJ_H[MJN][D] __attribute__((aligned(64)));
static inline int mj_stop(int j,int t){ for(int i=0;i<MJ_nstop[j];i++) if(MJ_stop[j][i]==t) return 1; return 0; }
static void multi_job(int tid){ static int AM[SPECT],BT[SPECT],LK[SPECT],T,nact,cap,nlk,uselk,stop0,any; static double tg;
  for(int j=0;j<MJ;j++){ double t0=now(); if(tid==0) slot_use(MJ_slot[j]); barrier();
    prefill(MJ_tok[j],MJ_np[j],MJ_keep[j],tid); logits_rows((MJ_np[j]-1)%PB,1,tid); argmax_rows(1,AM,tid);
    if(tid==0){ MJ_tp[j]=now()-t0; MJ_y0[j]=AM[0]; memcpy(MJ_H[j],XNB+(long)((MJ_np[j]-1)%PB)*D,4L*D); MJ_p[j]=MJ_keep[j]+MJ_np[j]; MJ_g0[j]=MJ_p[j]; HIST[MJ_p[j]]=AM[0]; mem_sep(SLOT); mem_push(SLOT,AM[0]); if(MJ_p[j]>NPOSW) NPOSW=MJ_p[j];
      MJ_nout[j]=1; printf("T %d %d\n",j,AM[0]); MJ_fin[j]=mj_stop(j,AM[0])||MJ_nout[j]>=MJ_max[j]; MJ_pass[j]=MJ_acc[j]=MJ_dr[j]=MJ_lkp[j]=MJ_lka[j]=MJ_lkt[j]=0; MJ_loop[j]=0;
      if(MJ_fin[j]) printf("D %d %d %.3f %.3f 0 0 0 0 0 0 0\n",j,MJ_p[j],MJ_tp[j],0.0); } barrier(); }
  if(tid==0){ tg=now(); any=0; for(int j=0;j<MJ;j++) any|=!MJ_fin[j]; } barrier();
  while(any){
    if(tid==0){ nact=0; for(int j=0;j<MJ;j++) nact+=!MJ_fin[j]; cap=SPECT/nact-1; } barrier();
    for(int j=0;j<MJ;j++){ if(MJ_fin[j]) continue;
      if(tid==0){ slot_use(MJ_slot[j]); nlk=copy_draft(MJ_p[j],LK,cap); MJ_k[j]=0; } barrier();
      draft_step(MJ_y0[j],MJ_H[j],MJ_p[j],tid);
      if(tid==0){ stop0=DPROB<PMIN; uselk=nlk>0 && (NODRAFT || DTOK==LK[0]); MJ_lk[j]=uselk; if(uselk){ for(int i=0;i<nlk;i++) MJ_DR[j][i]=LK[i]; MJ_k[j]=nlk; } else if(!stop0) MJ_DR[j][MJ_k[j]++]=DTOK; } barrier();
      if(!uselk && !stop0) for(int i=1;i<KMAX && i<cap;i++){ draft_step(MJ_DR[j][i-1],AH_,MJ_p[j],tid); int stop=DPROB<PMIN; if(tid==0 && !stop) MJ_DR[j][MJ_k[j]++]=DTOK; barrier(); if(stop) break; } }
    if(tid==0){ T=0; MSEG=0; for(int j=0;j<MJ;j++){ if(MJ_fin[j]) continue; MJ_b0[j]=T; MS_B0[MSEG]=T; MS_T[MSEG]=MJ_k[j]+1; MS_P0[MSEG]=MJ_p[j]; MS_SLOT[MSEG]=MJ_slot[j]; MSEG++;
        BT[T++]=MJ_y0[j]; for(int i=0;i<MJ_k[j];i++) BT[T++]=MJ_DR[j][i]; } } barrier();
    forward_multi(BT,T,tid); logits_rows(0,T,tid); argmax_rows(T,AM,tid);
    if(tid==0){ any=0; for(int j=0;j<MJ;j++){ if(MJ_fin[j]) continue; slot_use(MJ_slot[j]); int b0=MJ_b0[j], k=MJ_k[j], p=MJ_p[j], ACC=0, done=0, adv=0;
        if(p+k+1>NPOSW) NPOSW=p+k+1; while(ACC<k && AM[b0+ACC]==MJ_DR[j][ACC]) ACC++;
        if(MJ_lk[j]){ MJ_lkp[j]++; MJ_lkt[j]+=k; MJ_lka[j]+=ACC; }
        for(int i=0;i<ACC && !done;i++){ printf("T %d %d\n",j,MJ_DR[j][i]); MJ_nout[j]++; adv++; HIST[p+adv]=MJ_DR[j][i]; mem_push(SLOT,MJ_DR[j][i]); if(mj_stop(j,MJ_DR[j][i])||MJ_nout[j]>=MJ_max[j]) done=1; }
        if(!done){ int y=AM[b0+ACC]; printf("T %d %d\n",j,y); MJ_nout[j]++; adv++; MJ_y0[j]=y; HIST[p+adv]=y; mem_push(SLOT,y); memcpy(MJ_H[j],XNB+(long)(b0+ACC)*D,4L*D); if(mj_stop(j,y)||MJ_nout[j]>=MJ_max[j]) done=1; }
        MJ_p[j]=p+adv; MJ_pass[j]++; MJ_dr[j]+=k; MJ_acc[j]+=ACC;
        if(!done && (MJ_loop[j]=looping(MJ_g0[j],MJ_p[j]))) done=1;
        if(!done && MJ_cancel[j]) done=1;   /* [CANCEL-V1] */
        if(done){ MJ_fin[j]=1; printf("D %d %d %.3f %.3f %ld %ld %ld %ld %ld %ld %d\n",j,MJ_p[j],MJ_tp[j],now()-tg,MJ_pass[j],MJ_acc[j],MJ_dr[j],MJ_lkp[j],MJ_lka[j],MJ_lkt[j],MJ_loop[j]); } else any=1; } }
    barrier(); } }
// [CKPT-V1] 13 Nov 2026. A checkpoint of the sliding-window layers at one position per slot (about 2.5 GB). A new task
// starts from the same long prefix as the last one (the agent's instructions, tools and earlier tasks); when the last task
// ran more than KRING-1,024 positions past that point the ring no longer held the prefix's last 1,024 positions and all
// of it was read again (95 s for 17,000 tokens). Now the ring is saved when a prompt read passes the position the server
// names ("ck" in the J line) and put back when a later job wants to continue from exactly there.
#define CKW (SWAW+64)
static float *CKK[3][NL],*CKV[3][NL]; static uint16_t *CKKT[3][NL],*CKVT[3][NL]; static long CKPOS[3], CKP0[3]; static int CKOK[3];
// [KVLIB-V1] RV[s]: the sliding-window ring of slot s holds the right keys and values for positions RV[s] .. NPS[s]-1, as
// far as KRING reaches back (rv_now). A full read starts it at 0; a load or a checkpoint restore at the first position
// they put back. Before, only "NPOSW-keep <= KRING-SWAW" was checked, and NPOSW is reset to keep by every job, so after
// going back twice (or after a checkpoint restore) a job could continue from a point whose ring entries had been
// overwritten by an older, longer branch.
static long RV[3];
static inline long rv_now(int sl){ long kr=KRS[sl]?KRS[sl]:KRING, v=NPS[sl]-kr; return v>RV[sl]?v:RV[sl]; }
static inline int ring_ok(int sl,long keep){ return keep<=0||(keep>SWAW?keep-SWAW:0)>=rv_now(sl); }
static void ck_copy(int sl,long pos,int save){ long p0=pos-SWAW; if(p0<0) p0=0; p0&=~31L; long p1=(pos+31)&~31L; if(p1-p0>CKW) p1=p0+CKW; if(save){ CKP0[sl]=p0; CKPOS[sl]=pos; CKOK[sl]=1; } else p0=CKP0[sl], p1=(CKPOS[sl]+31)&~31L, p1=p1-p0>CKW?p0+CKW:p1;
  for(int l=0;l<NL;l++){ if(!GL[l].swa||!GL[l].kvown) continue; long w=(long)GL[l].nkv*GL[l].hd;
    if(!CKK[sl][l]){ CKK[sl][l]=malloc(4L*CKW*w); CKV[sl][l]=malloc(4L*CKW*w); CKKT[sl][l]=malloc(2L*CKW*w); CKVT[sl][l]=malloc(2L*CKW*w); }
    for(long p=p0;p<p1;p++){ float*k=KC[l]+KIDX(l,p)*w,*v=VC[l]+KIDX(l,p)*w,*ck=CKK[sl][l]+(p-p0)*w,*cv=CKV[sl][l]+(p-p0)*w; if(save){ memcpy(ck,k,4*w); memcpy(cv,v,4*w); } else { memcpy(k,ck,4*w); memcpy(v,cv,4*w); } }
    if(ATTAMX){ for(long p=p0;p<p1;p+=16){ uint16_t*t=KT[l]+(KIDX(l,p)/16)*w*16,*c=CKKT[sl][l]+((p-p0)/16)*w*16; if(save) memcpy(c,t,2*w*16); else memcpy(t,c,2*w*16); }
      for(long p=p0;p<p1;p+=32){ uint16_t*t=VT[l]+(KIDX(l,p)/32)*w*32,*c=CKVT[sl][l]+((p-p0)/32)*w*32; if(save) memcpy(c,t,2*w*32); else memcpy(t,c,2*w*32); } } } }
// [SESSION-V1] Jobs that come and go. "J id slot keep maxgen ck nstop s.. n t.." may arrive at any time; up to MJN jobs (in
// different slots) are written together, a new one joins between two passes (its prompt is read first, the others wait
// for that), a finished one leaves. Replies carry the id: "T id tok", "D id npos prompt_s gen_s ...", "E id reason".
typedef struct { int id,slot,keep,max,ck,nstop,stop[16],np,*tok; } pjob;
static pjob PQ[16]; static int PQN, RUN, MJ_ck[MJN], MJ_n2[MJN], MJ_id[MJN], MJ_act[MJN], MJ_new[MJN], MJ_bad[MJN], SEND; static double MJ_t0[MJN];
// [CAD-V1] 17 Nov 2026: with GEMMA_TOPK=K (<=64) every job also reports the K best next-token scores of its first token,
// before that token ("L jid id:logit ..."). The server uses it for context-aware decoding: the same conversation with and
// without the notes, one token per job, the token picked from (1+a)*with - a*without.
static int TOPK;
static void print_topk(int jid){ const float*lg=LOGB; int K=TOPK>64?64:TOPK, id[64], n=0; float v[64];
  for(long i=0;i<VOCAB;i++){ float x=lg[i]; if(n==K && x<=v[K-1]) continue; int j=n<K?n++:K-1; while(j>0&&v[j-1]<x){ v[j]=v[j-1]; id[j]=id[j-1]; j--; } v[j]=x; id[j]=(int)i; }
  printf("L %d",jid); for(int j=0;j<n;j++) printf(" %d:%.4f",id[j],v[j]); printf("\n"); }
static void session(int tid){ static int AM[SPECT],BT[SPECT],LK[SPECT],T,nact,cap,nlk,uselk,stop0,any;
  for(;;){
    if(tid==0){ pthread_mutex_lock(&JM);
      for(int j=0;j<MJN;j++){ if(MJ_act[j]) continue; for(int q=0;q<PQN;q++){ int busy=0; for(int i=0;i<MJN;i++) if(MJ_act[i]&&MJ_slot[i]==PQ[q].slot) busy=1; if(busy) continue;
          pjob*x=&PQ[q]; MJ_id[j]=x->id; MJ_ck[j]=x->ck; MJ_slot[j]=x->slot; MJ_keep[j]=x->keep; MJ_max[j]=x->max; MJ_nstop[j]=x->nstop; memcpy(MJ_stop[j],x->stop,sizeof x->stop); MJ_np[j]=x->np; free(MJ_tok[j]); MJ_tok[j]=x->tok;
          memmove(PQ+q,PQ+q+1,sizeof(pjob)*(PQN-q-1)); PQN--; MJ_act[j]=1; MJ_new[j]=1; MJ_fin[j]=0; MJ_bad[j]=0; MJ_cancel[j]=0; break; } }
      nact=0; for(int j=0;j<MJN;j++) nact+=MJ_act[j]; SEND=(nact==0); if(SEND) RUN=0; pthread_mutex_unlock(&JM); }
    barrier(); if(SEND) return;
    for(int j=0;j<MJN;j++){ if(!MJ_new[j]) continue;
      if(tid==0){ MJ_t0[j]=now(); slot_use(MJ_slot[j]);
        if(MJ_np[j]<1||MJ_max[j]<1||MJ_keep[j]<0||MJ_keep[j]>NPOSW){ printf("E %d bad job (keep %d, valid %ld, n %d)\n",MJ_id[j],MJ_keep[j],NPOSW,MJ_np[j]); MJ_bad[j]=1; }
        else if(MJ_keep[j]+MJ_np[j]+MJ_max[j]+SPECT>=SLIM[SLOT]){ printf("E %d toolong (%d kept + %d new + %d to write; this slot holds %ld)\n",MJ_id[j],MJ_keep[j],MJ_np[j],MJ_max[j],SLIM[SLOT]); MJ_bad[j]=1; }
        else if(MJ_keep[j]>0&&!ring_ok(SLOT,MJ_keep[j])&&!(CKOK[SLOT]&&CKPOS[SLOT]==MJ_keep[j])){ printf("E %d deep (keep %d, furthest written %ld, checkpoint %ld)\n",MJ_id[j],MJ_keep[j],NPOSW,CKOK[SLOT]?CKPOS[SLOT]:-1L); MJ_bad[j]=1; }
        else { if(MJ_keep[j]>0&&!ring_ok(SLOT,MJ_keep[j])){ ck_copy(SLOT,MJ_keep[j],0); RV[SLOT]=CKP0[SLOT]; }   /* continue from the checkpoint */
          else RV[SLOT]=MJ_keep[j]?rv_now(SLOT):0;   /* [KVLIB-V1] */
          if(CKOK[SLOT]&&MJ_keep[j]<CKPOS[SLOT]) CKOK[SLOT]=0;   /* the conversation changes below the checkpoint: it no longer describes it */
          if(!(MJ_ck[j]>MJ_keep[j]&&MJ_ck[j]<MJ_keep[j]+MJ_np[j])) MJ_ck[j]=0; MJ_n2[j]=MJ_ck[j]?MJ_keep[j]+MJ_np[j]-MJ_ck[j]:MJ_np[j];
          NPOSW=MJ_keep[j]; for(int i=0;i<MJ_np[j];i++) HIST[MJ_keep[j]+i]=MJ_tok[j][i]; }
        if(MJ_bad[j]) MJ_act[j]=0; } barrier();
      if(!MJ_bad[j]){
        if(MJ_ck[j]){ prefill(MJ_tok[j],MJ_ck[j]-MJ_keep[j],MJ_keep[j],tid); if(tid==0) ck_copy(MJ_slot[j],MJ_ck[j],1); barrier(); prefill(MJ_tok[j]+(MJ_ck[j]-MJ_keep[j]),MJ_n2[j],MJ_ck[j],tid); }
        else prefill(MJ_tok[j],MJ_np[j],MJ_keep[j],tid);
        logits_rows((MJ_n2[j]-1)%PB,1,tid); argmax_rows(1,AM,tid);
        if(tid==0){ MJ_tp[j]=now()-MJ_t0[j]; MJ_t0[j]=now(); MJ_y0[j]=AM[0]; memcpy(MJ_H[j],XNB+(long)((MJ_n2[j]-1)%PB)*D,4L*D); MJ_p[j]=MJ_keep[j]+MJ_np[j]; MJ_g0[j]=MJ_p[j]; HIST[MJ_p[j]]=AM[0]; mem_sep(SLOT); mem_push(SLOT,AM[0]); if(MJ_p[j]>NPOSW) NPOSW=MJ_p[j];
          MJ_nout[j]=1; if(TOPK) print_topk(MJ_id[j]); printf("T %d %d\n",MJ_id[j],AM[0]); MJ_fin[j]=mj_stop(j,AM[0])||MJ_nout[j]>=MJ_max[j]; MJ_pass[j]=MJ_acc[j]=MJ_dr[j]=MJ_lkp[j]=MJ_lka[j]=MJ_lkt[j]=0; MJ_loop[j]=0;
          if(MJ_fin[j]){ MJ_act[j]=0; printf("D %d %d %.3f %.3f 0 0 0 0 0 0 0\n",MJ_id[j],MJ_p[j],MJ_tp[j],0.0); } } }
      if(tid==0) MJ_new[j]=0; barrier(); }
    if(tid==0){ nact=0; for(int j=0;j<MJN;j++) nact+=(MJ_act[j]&&!MJ_fin[j]); any=nact>0; cap=nact?SPECT/nact-1:0; } barrier();
    if(!any) continue;
    for(int j=0;j<MJN;j++){ if(!MJ_act[j]||MJ_fin[j]) continue;
      if(tid==0){ slot_use(MJ_slot[j]); nlk=copy_draft(MJ_p[j],LK,cap); MJ_k[j]=0; } barrier();
      draft_step(MJ_y0[j],MJ_H[j],MJ_p[j],tid);
      if(tid==0){ stop0=DPROB<PMIN; uselk=nlk>0 && (NODRAFT || DTOK==LK[0]); MJ_lk[j]=uselk; if(uselk){ for(int i=0;i<nlk;i++) MJ_DR[j][i]=LK[i]; MJ_k[j]=nlk; } else if(!stop0) MJ_DR[j][MJ_k[j]++]=DTOK; } barrier();
      if(!uselk && !stop0) for(int i=1;i<KMAX && i<cap;i++){ draft_step(MJ_DR[j][i-1],AH_,MJ_p[j],tid); int stop=DPROB<PMIN; if(tid==0 && !stop) MJ_DR[j][MJ_k[j]++]=DTOK; barrier(); if(stop) break; } }
    if(tid==0){ T=0; MSEG=0; for(int j=0;j<MJN;j++){ if(!MJ_act[j]||MJ_fin[j]) continue; MJ_b0[j]=T; MS_B0[MSEG]=T; MS_T[MSEG]=MJ_k[j]+1; MS_P0[MSEG]=MJ_p[j]; MS_SLOT[MSEG]=MJ_slot[j]; MSEG++;
        BT[T++]=MJ_y0[j]; for(int i=0;i<MJ_k[j];i++) BT[T++]=MJ_DR[j][i]; } } barrier();
    forward_multi(BT,T,tid); logits_rows(0,T,tid); argmax_rows(T,AM,tid);
    if(tid==0){ for(int j=0;j<MJN;j++){ if(!MJ_act[j]||MJ_fin[j]) continue; slot_use(MJ_slot[j]); int b0=MJ_b0[j], k=MJ_k[j], p=MJ_p[j], ACC=0, done=0, adv=0;
        if(p+k+1>NPOSW) NPOSW=p+k+1; while(ACC<k && AM[b0+ACC]==MJ_DR[j][ACC]) ACC++;
        if(MJ_lk[j]){ MJ_lkp[j]++; MJ_lkt[j]+=k; MJ_lka[j]+=ACC; }
        for(int i=0;i<ACC && !done;i++){ printf("T %d %d\n",MJ_id[j],MJ_DR[j][i]); MJ_nout[j]++; adv++; HIST[p+adv]=MJ_DR[j][i]; mem_push(SLOT,MJ_DR[j][i]); if(mj_stop(j,MJ_DR[j][i])||MJ_nout[j]>=MJ_max[j]) done=1; }
        if(!done){ int y=AM[b0+ACC]; printf("T %d %d\n",MJ_id[j],y); MJ_nout[j]++; adv++; MJ_y0[j]=y; HIST[p+adv]=y; mem_push(SLOT,y); memcpy(MJ_H[j],XNB+(long)(b0+ACC)*D,4L*D); if(mj_stop(j,y)||MJ_nout[j]>=MJ_max[j]) done=1; }
        MJ_p[j]=p+adv; MJ_pass[j]++; MJ_dr[j]+=k; MJ_acc[j]+=ACC;
        if(!done && (MJ_loop[j]=looping(MJ_g0[j],MJ_p[j]))) done=1;
        if(!done && MJ_cancel[j]) done=1;   /* [CANCEL-V1] */
        if(done){ MJ_fin[j]=1; MJ_act[j]=0; printf("D %d %d %.3f %.3f %ld %ld %ld %ld %ld %ld %d\n",MJ_id[j],MJ_p[j],MJ_tp[j],now()-MJ_t0[j],MJ_pass[j],MJ_acc[j],MJ_dr[j],MJ_lkp[j],MJ_lka[j],MJ_lkt[j],MJ_loop[j]); } } }
    barrier(); } }
// [KVLIB-V1] 15 Nov 2026, operator: "if a prompt repeats a whole bunch in the beginning, we can have the math for that
// already done and not redo it." A library of finished prompt math: snapshots of a slot's first n positions, kept in RAM
// (and spilled to files), put back into a slot instead of reading those positions again (docs/KVLIB-SPEC.md).
//   S slot n key [lo [fmt]]  save the global layers' rows 0..n-1, the sliding-window ring for the positions
//                            max(0,lo-SWAW)..n-1 (so a job may continue from any keep in lo..n after a load; lo defaults
//                            to n) and the tokens. fmt 1 (default; GEMMA_KVLIB_BF16=0 makes 0 the default): the bf16
//                            tiles only, the float32 copies are rebuilt from them (with ATT-AMX on, prompt reading,
//                            checking and the draft model read only the tiles, so this is exact: gate 1, 15 Nov 2026);
//                            fmt 0: float32 K/V + the bf16 tiles as they are (3x the bytes). Without ATTAMX always 0.
//                            -> "K S key n lo bytes ms fnv src ram disk"  (src: ring, or ck: the ring part came from the
//                            slot's checkpoint because the ring itself had moved on)
//   L slot key               put it back: the slot then holds exactly those n positions, as after reading them
//                            -> "K L key n lo minkeep bytes ms src ram disk"  (src ram or disk; minkeep: the smallest keep
//                            a job may continue from now)
//   X key                    drop it (RAM and file) -> "K X key ok|none ram disk". A key starts with a letter, so
//                            "X id" with a number still cancels a job.
//   W key                    write it to GEMMA_KVLIB_DIR (/var/lib/llmasm/kvlib) and free the RAM, in the background
//                            -> later "K W key ok|fail|skip bytes ms ram disk inram"
//   KI                       list: "K I key n lo bytes inram ondisk" lines, then "K I end count ram disk"
//   KZ slot                  (tests) zero the slot's K/V and forget what it holds
//   KC key1 key2             (tests) compare two snapshots byte for byte -> "K C key1 key2 same|diff|difftok|nocmp offset"
//   errors: "K E op key reason". S and L refuse ("busy") while a job uses or waits for that slot.
#include <sys/stat.h>
#include <ctype.h>
typedef struct kvsnap { char key[80]; long n,lo,a,p1,bytes,cap,seq; int fmt,tiles,inram,ondisk,writing,dropreq,pin,keep; int*tok; uint8_t*buf; struct kvsnap*next; } kvsnap;
typedef struct { char magic[8]; long n,lo,a,p1,bytes; int fmt,tiles,nl,d; } kvhdr;
static kvsnap*KVH; static long KV_RAM,KV_DISK,KV_SEQ; static pthread_mutex_t KVM=PTHREAD_MUTEX_INITIALIZER;
static const char*kv_dir(void){ const char*d=getenv("GEMMA_KVLIB_DIR"); return d&&*d?d:"/var/lib/llmasm/kvlib"; }
static uint64_t kv_fnv(const int*t,long n){ uint64_t h=14695981039346656037ULL; for(long i=0;i<n;i++){ h^=(uint32_t)t[i]; h*=1099511628211ULL; } return h; }
static long kv_size(long n32,long r,int fmt,int tiles){ long b=0; for(int l=0;l<NL;l++){ if(!GL[l].kvown) continue; long w=(long)GL[l].nkv*GL[l].hd, rows=GL[l].swa?r:n32; if(fmt==0) b+=8*w*rows; if(tiles) b+=4*w*rows; } return b; }
static kvsnap*kv_find(const char*key){ for(kvsnap*s=KVH;s;s=s->next) if(!strcmp(s->key,key)) return s; return 0; }
static void kv_unlink(kvsnap*s){ for(kvsnap**pp=&KVH;*pp;pp=&(*pp)->next) if(*pp==s){ *pp=s->next; return; } }
static void kv_path(const kvsnap*s,char*p,int cap){ snprintf(p,cap,"%s/%s.%ld.kv",kv_dir(),s->key,s->seq); }
static uint8_t*kv_alloc(long bytes,long*cap){ long c=(bytes+(2L<<20)-1)&~((2L<<20)-1); if(c<(2L<<20)) c=2L<<20;
  void*p=mmap(0,c,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); if(p==MAP_FAILED) return 0; madvise(p,c,MADV_HUGEPAGE); *cap=c; return (uint8_t*)p; }
static void kv_freebuf(kvsnap*s){ if(s->buf){ munmap(s->buf,s->cap); s->buf=0; } if(s->inram){ KV_RAM-=s->bytes; s->inram=0; } }   /* with KVM held */
static int kv_io(int fd,void*p,long n,int wr){ uint8_t*c=(uint8_t*)p; while(n>0){ long m=n>(64L<<20)?(64L<<20):n; long r=wr?write(fd,c,m):read(fd,c,m); if(r<=0) return 0; c+=r; n-=r; } return 1; }
static int kv_busy(int sl){   /* a job of this slot is running or waiting; a job that has just printed its last line is given a moment */
  for(int w=0;w<500;w++){ int b=0; pthread_mutex_lock(&JM); for(int j=0;j<MJN;j++) if(MJ_act[j]&&MJ_slot[j]==sl) b=1; for(int q=0;q<PQN;q++) if(PQ[q].slot==sl) b=1; pthread_mutex_unlock(&JM);
    if(!b) return 0; usleep(1000); }
  return 1; }
// the float32 copies of rows s0..s0+nr-1 of layer l from its bf16 tiles (the inverse of kv_tiles)
static void kv_untile(int l,float*kc,float*vc,const uint16_t*kt,const uint16_t*vt,long s0,long nr){ int hd=GL[l].hd,nkv=GL[l].nkv; long w=(long)nkv*hd;
  for(long s=s0;s<s0+nr;s++) for(int g=0;g<nkv;g++){
    const uint16_t*t=kt+((s/16)*nkv+g)*(long)hd*16; int c=(int)(s%16); float*k=kc+s*w+(long)g*hd;
    for(int x=0;x<hd/32;x++) for(int r=0;r<16;r++){ k[32*x+2*r]=bf2f(t[x*512+r*32+2*c]); k[32*x+2*r+1]=bf2f(t[x*512+r*32+2*c+1]); }
    const uint16_t*u=vt+((s/32)*nkv+g)*(long)hd*32; int rr=(int)(s%32)/2, par=(int)(s&1); float*v=vc+s*w+(long)g*hd;
    for(int ds=0;ds<hd/16;ds++) for(int m=0;m<16;m++) v[16*ds+m]=bf2f(u[ds*512+rr*32+2*m+par]); } }
// dir 0: slot sl -> snapshot, dir 1: snapshot -> slot sl. fromck (dir 0 only): the sliding-window rows come from the slot's
// checkpoint. Buffer: per layer; a global layer: K rows 0..p1-1, V rows, KT, VT; a sliding-window layer: per 32 positions
// from a to p1: K rows, V rows, KT (2 tiles of 16 positions), VT (1 tile of 32). fmt 1 leaves out the float32 rows.
static void kv_xfer(int sl,kvsnap*s,int dir,int fromck){ uint8_t*b=s->buf; long KR=KRS[sl];
#define KVC(slotp,nb) do{ long nb_=(nb); if(dir) memcpy((slotp),b,nb_); else memcpy(b,(slotp),nb_); b+=nb_; }while(0)
  for(int l=0;l<NL;l++){ if(!GL[l].kvown) continue; long w=(long)GL[l].nkv*GL[l].hd; float*kc=KCS[sl][l],*vc=VCS[sl][l]; uint16_t*kt=KTS[sl][l],*vt=VTS[sl][l];
    if(!GL[l].swa){ long n=s->p1;
      if(s->fmt==0){ KVC(kc,4*w*n); KVC(vc,4*w*n); }
      if(s->tiles){ KVC(kt,2*w*n); KVC(vt,2*w*n); if(dir&&s->fmt==1) kv_untile(l,kc,vc,kt,vt,0,n); }
      continue; }
    for(long p=s->a;p<s->p1;p+=32){ long r=fromck?p-CKP0[sl]:(p&(KR-1));
      float*k=fromck?CKK[sl][l]:kc, *v=fromck?CKV[sl][l]:vc; uint16_t*t=fromck?CKKT[sl][l]:kt, *u=fromck?CKVT[sl][l]:vt;
      if(s->fmt==0){ KVC(k+r*w,4*w*32); KVC(v+r*w,4*w*32); }
      if(s->tiles){ KVC(t+(r/16)*w*16,2*w*32); KVC(u+(r/32)*w*32,2*w*32); if(dir&&s->fmt==1) kv_untile(l,kc,vc,kt,vt,r,32); } } }
#undef KVC
}
static void kv_save(int sl,long n,const char*key,long lo,int fmt){ double t0=now(); int tiles=ATTAMX; if(!tiles||fmt!=1) fmt=0;
  if(sl<0||sl>=NSLOT||!KCS[sl][0]){ printf("K E S %s badslot\n",key); return; }
  if(lo<0||lo>n) lo=n;
  long KR=KRS[sl], a=(lo-SWAW>0?lo-SWAW:0)&~31L, p1=(n+31)&~31L; int fromck=0;
  if(kv_busy(sl)){ printf("K E S %s busy\n",key); return; }
  if(n<1||n>NPS[sl]){ printf("K E S %s notheld (n %ld, the slot holds %ld)\n",key,n,NPS[sl]); return; }
  if(p1-a>KR||p1>SLIM[sl]){ printf("K E S %s span (%ld ring positions for a ring of %ld)\n",key,p1-a,KR); return; }
  if((lo>SWAW?lo-SWAW:0)<rv_now(sl)){   /* the ring has moved on past lo: only the checkpoint can still give it */
    if(CKOK[sl]&&CKPOS[sl]==n&&lo==n&&CKP0[sl]==a) fromck=1;
    else { printf("K E S %s stale (lo %ld, ring from %ld, furthest %ld, checkpoint %ld)\n",key,lo,rv_now(sl),NPS[sl],CKOK[sl]?CKPOS[sl]:-1L); return; } }
  pthread_mutex_lock(&KVM); int ex=kv_find(key)!=0; pthread_mutex_unlock(&KVM);
  if(ex){ printf("K E S %s exists\n",key); return; }
  kvsnap*s=calloc(1,sizeof *s); snprintf(s->key,sizeof s->key,"%s",key); s->n=n; s->lo=lo; s->a=a; s->p1=p1; s->fmt=fmt; s->tiles=tiles; s->bytes=kv_size(p1,p1-a,fmt,tiles);
  s->buf=kv_alloc(s->bytes,&s->cap); s->tok=malloc(4L*n);
  if(!s->buf||!s->tok){ if(s->buf) munmap(s->buf,s->cap); free(s->tok); free(s); printf("K E S %s nomem\n",key); return; }
  memcpy(s->tok,HISTS[sl],4L*n); kv_xfer(sl,s,0,fromck); s->inram=1;
  pthread_mutex_lock(&KVM); s->seq=++KV_SEQ; s->next=KVH; KVH=s; KV_RAM+=s->bytes; long ram=KV_RAM,disk=KV_DISK; pthread_mutex_unlock(&KVM);
  printf("K S %s %ld %ld %ld %.1f %016llx %s %ld %ld\n",key,n,lo,s->bytes,1e3*(now()-t0),(unsigned long long)kv_fnv(s->tok,n),fromck?"ck":"ring",ram,disk); }
static int kv_readfile(kvsnap*s){ char p[600]; kv_path(s,p,sizeof p); int fd=open(p,O_RDONLY); if(fd<0) return 0; kvhdr h; long cap=0; uint8_t*b=0;
  int ok=read(fd,&h,sizeof h)==(long)sizeof h && !memcmp(h.magic,"KVLIB1",6) && h.n==s->n && h.a==s->a && h.p1==s->p1 && h.bytes==s->bytes && h.fmt==s->fmt && h.nl==NL && h.d==D;
  if(ok) ok=lseek(fd,(long)sizeof h+4L*s->n,SEEK_SET)>0;
  if(ok){ b=kv_alloc(s->bytes,&cap); ok=b&&kv_io(fd,b,s->bytes,0); }
  close(fd); if(!ok){ if(b) munmap(b,cap); return 0; }
  pthread_mutex_lock(&KVM); s->buf=b; s->cap=cap; s->inram=1; KV_RAM+=s->bytes; pthread_mutex_unlock(&KVM); return 1; }
static void kv_load(int sl,const char*key){ double t0=now(); const char*src="ram";
  if(sl<0||sl>=NSLOT||!KCS[sl][0]){ printf("K E L %s badslot\n",key); return; }
  pthread_mutex_lock(&KVM); kvsnap*s=kv_find(key); if(s) s->pin=1; pthread_mutex_unlock(&KVM);
  if(!s){ printf("K E L %s nokey\n",key); return; }
  if(s->p1>SLIM[sl]||s->n+SPECT+2>=SLIM[sl]||s->p1-s->a>KRS[sl]) printf("K E L %s nofit (n %ld, slot %d holds %ld, ring %ld)\n",key,s->n,sl,SLIM[sl],KRS[sl]);
  else if(kv_busy(sl)) printf("K E L %s busy\n",key);
  else if(!s->inram&&!(src="disk",kv_readfile(s))) printf("K E L %s readfail\n",key);
  else { kv_xfer(sl,s,1,0);
    if(CKOK[sl]&&!(CKPOS[sl]<=s->n&&!memcmp(HISTS[sl],s->tok,4L*CKPOS[sl]))) CKOK[sl]=0;   /* the checkpoint still describes the slot only if the prefix agrees with it */
    memcpy(HISTS[sl],s->tok,4L*s->n); NPS[sl]=s->n; RV[sl]=s->a;
    printf("K L %s %ld %ld %ld %ld %.1f %s %ld %ld\n",key,s->n,s->lo,s->a?s->a+SWAW:0L,s->bytes,1e3*(now()-t0),src,KV_RAM,KV_DISK); }
  pthread_mutex_lock(&KVM); s->pin=0; pthread_mutex_unlock(&KVM); }
static void kv_drop(const char*key){ pthread_mutex_lock(&KVM); kvsnap*s=kv_find(key); const char*st="none";
  if(s){ st="ok"; kv_unlink(s);
    if(s->writing) s->dropreq=1;   /* the writer frees it when it is done */
    else { char p[600]; kv_path(s,p,sizeof p); if(s->ondisk){ unlink(p); KV_DISK-=s->bytes; } kv_freebuf(s); free(s->tok); free(s); } }
  long ram=KV_RAM,disk=KV_DISK; pthread_mutex_unlock(&KVM); printf("K X %s %s %ld %ld\n",key,st,ram,disk); }
static void* kv_writer(void*arg){ kvsnap*s=(kvsnap*)arg; double t0=now(); char p[600],tmp[620],key[80]; snprintf(key,sizeof key,"%s",s->key); kv_path(s,p,sizeof p); snprintf(tmp,sizeof tmp,"%s.tmp",p);
  kvhdr h; memset(&h,0,sizeof h); memcpy(h.magic,"KVLIB1",6); h.n=s->n; h.lo=s->lo; h.a=s->a; h.p1=s->p1; h.bytes=s->bytes; h.fmt=s->fmt; h.tiles=s->tiles; h.nl=NL; h.d=D;
  mkdir(kv_dir(),0700); int fd=open(tmp,O_WRONLY|O_CREAT|O_TRUNC,0600), ok=fd>=0;
  if(ok){ ok=kv_io(fd,&h,sizeof h,1)&&kv_io(fd,s->tok,4L*s->n,1)&&kv_io(fd,s->buf,s->bytes,1); if(close(fd)) ok=0; if(ok) ok=rename(tmp,p)==0; if(!ok) unlink(tmp); }
  pthread_mutex_lock(&KVM); s->writing=0; long by=s->bytes; int inr=0;
  if(s->dropreq){ if(ok) unlink(p); kv_freebuf(s); free(s->tok); free(s); }
  else { if(ok){ s->ondisk=1; KV_DISK+=s->bytes; if(!s->pin&&!s->keep) kv_freebuf(s); } s->keep=0; inr=s->inram; }   /* [KVLIB-V2] P keeps the RAM copy */
  long ram=KV_RAM,disk=KV_DISK; pthread_mutex_unlock(&KVM);
  printf("K W %s %s %ld %.1f %ld %ld %d\n",key,ok?"ok":"fail",by,1e3*(now()-t0),ram,disk,inr); return 0; }
static void kv_spill(const char*key,int keep){ pthread_mutex_lock(&KVM); kvsnap*s=kv_find(key);
  if(!s||!s->inram||s->writing){ int inr=s?s->inram:0; long ram=KV_RAM,disk=KV_DISK; pthread_mutex_unlock(&KVM); printf("K W %s skip 0 0.0 %ld %ld %d\n",key,ram,disk,inr); return; }
  if(s->ondisk){ long by=s->bytes; if(!keep) kv_freebuf(s); long ram=KV_RAM,disk=KV_DISK; int inr=s->inram; pthread_mutex_unlock(&KVM); printf("K W %s ok %ld 0.0 %ld %ld %d\n",key,by,ram,disk,inr); return; }   /* the file is still there */
  s->writing=1; s->keep=keep; pthread_mutex_unlock(&KVM);
  pthread_t t; pthread_attr_t at; pthread_attr_init(&at); pthread_attr_setdetachstate(&at,PTHREAD_CREATE_DETACHED);
  if(pthread_create(&t,&at,kv_writer,s)){ pthread_mutex_lock(&KVM); s->writing=0; long ram=KV_RAM,disk=KV_DISK; pthread_mutex_unlock(&KVM); printf("K W %s fail 0 0.0 %ld %ld 1\n",key,ram,disk); }
  pthread_attr_destroy(&at); }
static int kv_okkey(const char*k){ int n=0; for(;*k;k++,n++) if(!isalnum((unsigned char)*k)&&*k!='_'&&*k!='-') return 0; return n>0&&n<72&&isalpha((unsigned char)*(k-n)); }
// [KVLIB-V2] 15 Nov 2026: the box powers off after 10 idle minutes and every start began with an empty library, so the first
// message after a wake read its whole ~20k-token prompt again (56 s). "P key" writes a snapshot to its file and keeps it in RAM;
// "A path" adopts a snapshot file left by an earlier run of the same engine and model (checked by its header), on disk only.
static void kv_adopt(const char*path){ const char*b=strrchr(path,'/'); b=b?b+1:path; char key[96]={0}; long seq=0;
  const char*d1=strchr(b,'.'); if(!d1||d1-b<1||d1-b>=80){ printf("K E A %s badname\n",b); return; }
  memcpy(key,b,d1-b); seq=atol(d1+1);
  if(!kv_okkey(key)){ printf("K E A %s badkey\n",key); return; }
  int fd=open(path,O_RDONLY); kvhdr h; if(fd<0){ printf("K E A %s noopen\n",key); return; }
  int ok=read(fd,&h,sizeof h)==(long)sizeof h && !memcmp(h.magic,"KVLIB1",6) && h.nl==NL && h.d==D && h.n>0 && h.bytes>0 && h.tiles==ATTAMX;
  int*tok=ok?malloc(4L*h.n):0; if(ok) ok=tok&&kv_io(fd,tok,4L*h.n,0);
  struct stat st; if(ok) ok=fstat(fd,&st)==0 && st.st_size==(long)sizeof h+4L*h.n+h.bytes;
  close(fd); if(!ok){ free(tok); printf("K E A %s badfile\n",key); return; }
  pthread_mutex_lock(&KVM); if(kv_find(key)){ pthread_mutex_unlock(&KVM); free(tok); printf("K E A %s exists\n",key); return; }
  kvsnap*s=calloc(1,sizeof *s); snprintf(s->key,sizeof s->key,"%s",key); s->n=h.n; s->lo=h.lo; s->a=h.a; s->p1=h.p1; s->bytes=h.bytes; s->fmt=h.fmt; s->tiles=h.tiles;
  s->tok=tok; s->seq=seq; s->ondisk=1; if(seq>KV_SEQ) KV_SEQ=seq; s->next=KVH; KVH=s; KV_DISK+=s->bytes; long ram=KV_RAM,disk=KV_DISK; pthread_mutex_unlock(&KVM);
  printf("K A %s %ld %ld %ld %016llx %ld %ld\n",key,h.n,h.lo,h.bytes,(unsigned long long)kv_fnv(tok,h.n),ram,disk); }
static int kv_cmd(char*q){ char key[96]={0}; int sl=0; long n=0,lo=-1; const char*bfe=getenv("GEMMA_KVLIB_BF16"); int fmt=bfe&&*bfe?atoi(bfe)!=0:1;
  if(q[0]=='S'){ if(sscanf(q+1,"%d %ld %95s %ld %d",&sl,&n,key,&lo,&fmt)<3) return 0;   /* "S n" alone still selects the slot */
    if(!kv_okkey(key)) printf("K E S %s badkey\n",key); else kv_save(sl,n,key,lo,fmt); return 1; }
  if(q[0]=='L'){ if(sscanf(q+1,"%d %95s",&sl,key)<2||!kv_okkey(key)) printf("K E L %s badline\n",key); else kv_load(sl,key); return 1; }
  if(q[0]=='W'){ if(sscanf(q+1,"%95s",key)<1||!kv_okkey(key)) printf("K E W %s badline\n",key); else kv_spill(key,0); return 1; }
  if(q[0]=='P'&&q[1]==' '){ if(sscanf(q+1,"%95s",key)<1||!kv_okkey(key)) printf("K E P %s badline\n",key); else kv_spill(key,1); return 1; }   /* [KVLIB-V2] */
  if(q[0]=='A'&&q[1]==' '){ char pth[600]={0}; if(sscanf(q+1,"%599s",pth)<1) printf("K E A - badline\n"); else kv_adopt(pth); return 1; }   /* [KVLIB-V2] */
  if(q[0]=='X'){ const char*r=q+1; while(*r==' ') r++; if(!isalpha((unsigned char)*r)) return 0;   /* "X id": cancel a job */
    if(sscanf(r,"%95s",key)<1||!kv_okkey(key)) printf("K E X %s badline\n",key); else kv_drop(key); return 1; }
  if(q[0]=='K'&&q[1]=='C'){ char k2[96]={0}; const char*st="nocmp"; long off=-1;   /* (tests) are two snapshots byte for byte the same? */
    if(sscanf(q+2,"%95s %95s",key,k2)==2){ pthread_mutex_lock(&KVM); kvsnap*a=kv_find(key),*b=kv_find(k2);
      if(a&&b&&a->inram&&b->inram&&a->bytes==b->bytes&&a->n==b->n&&a->a==b->a){ st="same"; for(long i=0;i<a->bytes;i+=1L<<20){ long m=a->bytes-i<(1L<<20)?a->bytes-i:(1L<<20); if(memcmp(a->buf+i,b->buf+i,m)){ st="diff"; off=i; break; } }
        if(!strcmp(st,"same")&&memcmp(a->tok,b->tok,4L*a->n)) st="difftok"; }
      pthread_mutex_unlock(&KVM); }
    printf("K C %s %s %s %ld\n",key,k2,st,off); return 1; }
  if(q[0]=='K'&&q[1]=='I'){ pthread_mutex_lock(&KVM); int c=0; for(kvsnap*s=KVH;s;s=s->next,c++) printf("K I %s %ld %ld %ld %d %d\n",s->key,s->n,s->lo,s->bytes,s->inram,s->ondisk);
    printf("K I end %d %ld %ld\n",c,KV_RAM,KV_DISK); pthread_mutex_unlock(&KVM); return 1; }
  if(q[0]=='K'&&q[1]=='Z'){ sl=atoi(q+2); if(sl<0||sl>=NSLOT||!KCS[sl][0]||kv_busy(sl)){ printf("K E Z - busy\n"); return 1; }
    for(int l=0;l<NL;l++){ if(!GL[l].kvown) continue; long rows=GL[l].swa?KRS[sl]:SLIM[sl], m=rows*GL[l].nkv*GL[l].hd; memset(KCS[sl][l],0,4*m); memset(VCS[sl][l],0,4*m); if(ATTAMX){ memset(KTS[sl][l],0,2*m); memset(VTS[sl][l],0,2*m); } }
    NPS[sl]=0; RV[sl]=0; CKOK[sl]=0; printf("K Z %d\n",sl); return 1; }
  return 0; }
// ======== end KVLIB-V1
static void* serve_worker(void*a){ int tid=(int)(long)a; TID=tid; cpu_set_t cs;CPU_ZERO(&cs);CPU_SET(tid+(getenv("CPU0")?atoi(getenv("CPU0")):0),&cs);   /* CPU0: first CPU to pin to */pthread_setaffinity_np(pthread_self(),sizeof cs,&cs); long seen=0;
  for(;;){ pthread_mutex_lock(&JM); while(JGEN==seen) pthread_cond_wait(&JC,&JM); seen=JGEN; pthread_mutex_unlock(&JM); if(JQUIT) return 0;
    barrier(); if(MJMODE==2) session(tid); else if(MJMODE) multi_job(tid); else serve_job(tid); barrier();
    if(tid==0){ pthread_mutex_lock(&JM); JDONE=seen; pthread_cond_signal(&JD); pthread_mutex_unlock(&JM); } } }
static void serve(void){ pthread_t th[64]; for(int t=0;t<NT;t++) pthread_create(&th[t],0,serve_worker,(void*)(long)t);
  printf("READY\n"); char*line=0; size_t cap=0;
  if(!getenv("NOSIDE")) slot_alloc();
  while(getline(&line,&cap,stdin)>0){ char*q=line; if(*q=='Q') break; if(kv_cmd(q)) continue;   /* [KVLIB-V1] S slot n key / L / X key / W / KI / KZ */
    if(*q=='S'){ slot_use(atoi(q+1)); printf("S %d\n",SLOT); continue; }
    if(*q=='X'){ int id=atoi(q+1); pthread_mutex_lock(&JM);   /* [CANCEL-V1] cancel job id: a running one ends at its next pass, a waiting one is dropped */
      for(int j=0;j<MJN;j++) if(MJ_act[j]&&MJ_id[j]==id) MJ_cancel[j]=1;
      for(int i=0;i<PQN;i++) if(PQ[i].id==id){ free(PQ[i].tok); memmove(PQ+i,PQ+i+1,sizeof(pjob)*(PQN-i-1)); PQN--; printf("E %d cancelled\n",id); break; }
      pthread_mutex_unlock(&JM); continue; }
    if(*q=='J'){ char*r=q+1; pjob x; x.id=strtol(r,&r,10); x.slot=strtol(r,&r,10); x.keep=strtol(r,&r,10); x.max=strtol(r,&r,10); x.ck=strtol(r,&r,10); x.nstop=strtol(r,&r,10); if(x.nstop>16) x.nstop=16; for(int i=0;i<x.nstop;i++) x.stop[i]=strtol(r,&r,10);
      x.np=strtol(r,&r,10); if(x.slot<0||x.slot>=NSLOT||x.np<1||x.np>(1<<17)){ pthread_mutex_lock(&JM); int idle=!RUN; pthread_mutex_unlock(&JM); if(idle) printf("E %d bad job line\n",x.id); continue; }
      x.tok=malloc(4L*x.np); for(int i=0;i<x.np;i++) x.tok[i]=strtol(r,&r,10);
      for(;;){ pthread_mutex_lock(&JM); if(PQN<16){ PQ[PQN++]=x; if(!RUN){ RUN=1; MJMODE=2; JGEN++; pthread_cond_broadcast(&JC); } pthread_mutex_unlock(&JM); break; } pthread_mutex_unlock(&JM); usleep(20000); }
      continue; }
    if(*q=='M'){ int n=atoi(q+1), ok=1; if(n<1||n>MJN||n>NSLOT){ printf("E bad multi\n"); continue; } MJ=n;
      for(int j=0;j<n && ok;j++){ if(getline(&line,&cap,stdin)<=0){ ok=0; break; } char*r=line;
        MJ_slot[j]=strtol(r,&r,10); MJ_keep[j]=strtol(r,&r,10); MJ_max[j]=strtol(r,&r,10); MJ_nstop[j]=strtol(r,&r,10); if(MJ_nstop[j]>16) MJ_nstop[j]=16; for(int i=0;i<MJ_nstop[j];i++) MJ_stop[j][i]=strtol(r,&r,10);
        MJ_np[j]=strtol(r,&r,10); if(MJ_slot[j]<0||MJ_slot[j]>=NSLOT){ ok=0; printf("E bad slot\n"); break; } for(int i=0;i<j;i++) if(MJ_slot[i]==MJ_slot[j]) ok=0;
        if(!ok){ printf("E two jobs in one slot\n"); break; } slot_use(MJ_slot[j]);
        if(MJ_np[j]<1||MJ_max[j]<1||MJ_keep[j]<0||MJ_keep[j]>NPOSW||MJ_keep[j]+MJ_np[j]+MJ_max[j]+SPECT>=SLIM[SLOT]||(MJ_keep[j]>0&&!ring_ok(SLOT,MJ_keep[j]))){ ok=0; printf("E job %d refused (slot %d keep %d valid %ld new %d)\n",j,MJ_slot[j],MJ_keep[j],NPOSW,MJ_np[j]); break; }
        RV[SLOT]=MJ_keep[j]?rv_now(SLOT):0; NPOSW=MJ_keep[j]; free(MJ_tok[j]); MJ_tok[j]=malloc(4L*MJ_np[j]); for(int i=0;i<MJ_np[j];i++) HIST[MJ_keep[j]+i]=MJ_tok[j][i]=strtol(r,&r,10); }
      if(!ok) continue;
      MJMODE=1; pthread_mutex_lock(&JM); JGEN++; pthread_cond_broadcast(&JC); while(JDONE!=JGEN) pthread_cond_wait(&JD,&JM); pthread_mutex_unlock(&JM); MJMODE=0; continue; }
    if(*q!='G') continue; q++;
    JKEEP=strtol(q,&q,10); JMAX=strtol(q,&q,10); JNSTOP=strtol(q,&q,10); if(JNSTOP>16) JNSTOP=16; for(int i=0;i<JNSTOP;i++) JSTOP[i]=strtol(q,&q,10);
    NP=strtol(q,&q,10);
    if(NP<1||JMAX<1||JKEEP<0||JKEEP>NPOSW){ printf("E bad job (keep %d, valid %ld, n %d)\n",JKEEP,NPOSW,NP); continue; }
    if(JKEEP+NP+JMAX+SPECT>=SLIM[SLOT]||NP>(1<<17)){ printf("E too long (%d kept + %d new + %d to write; the context is %ld)\n",JKEEP,NP,JMAX,SLIM[SLOT]); continue; }
    if(JKEEP>0 && !ring_ok(SLOT,JKEEP)){ printf("E deep (keep %d, furthest written %ld): send the whole prompt with keep 0\n",JKEEP,NPOSW); continue; }
    RV[SLOT]=JKEEP?rv_now(SLOT):0; if(JKEEP>0) NPOSW=JKEEP;   // the branch written from here on is the one that counts: the positions before keep are intact
    for(int i=0;i<NP;i++) HIST[JKEEP+i]=PROMPT[i]=strtol(q,&q,10);
    if(JKEEP==0) NPOSW=0;
    MJMODE=0; pthread_mutex_lock(&JM); JGEN++; pthread_cond_broadcast(&JC); while(JDONE!=JGEN) pthread_cond_wait(&JD,&JM); pthread_mutex_unlock(&JM); }
  pthread_mutex_lock(&JM); JQUIT=1; JGEN++; pthread_cond_broadcast(&JC); pthread_mutex_unlock(&JM); for(int t=0;t<NT;t++) pthread_join(th[t],0); }
#include <sys/mman.h>
static atomic_long PFN;
static void* pf_thread(void*a){ (void)a; const long CH=64L<<20; for(;;){ long i=atomic_fetch_add(&PFN,1); long l=i/2048, c=i%2048; if(l>=2*NL) break; if(!GL[l/2].kvown) continue; float*base=(l&1)?VC[l/2]:KC[l/2];
    long n=4L*KROWS(l/2)*GL[l/2].nkv*GL[l/2].hd, o=c*CH; if(o<n) memset((char*)base+o,0,o+CH<n?CH:n-o); } return 0; }
static void prefault_kv(int nt){ for(int l=0;l<NL;l++){ if(!GL[l].kvown) continue; long n=4L*KROWS(l)*GL[l].nkv*GL[l].hd; madvise(KC[l],n,MADV_HUGEPAGE); madvise(VC[l],n,MADV_HUGEPAGE); }
  atomic_store(&PFN,0); pthread_t th[64]; for(int t=0;t<nt;t++) pthread_create(&th[t],0,pf_thread,0); for(int t=0;t<nt;t++) pthread_join(th[t],0); }
int main(int c,char**v){ setvbuf(stdout,0,_IONBF,0);
  if(c<5){ fprintf(stderr,"usage: engine_gemma model.gguf threads ngen mode(0 gen,3 ppl,4 pf+gen,7 spec,8 serve) [nchunk] tokens...\n"); return 1; }
  const char*path=v[1]; NT=atoi(v[2]); NGEN=atoi(v[3]); MODE=atoi(v[4]); int ai=5; if(MODE==3) NCHUNK=atoi(v[ai++]);
  for(int i=ai;i<c;i++) PROMPT[NP++]=atoi(v[i]);
  double tl=now(); load_gguf(path,NT); printf("loaded %.1f GB in %.1fs (bos=%ld eos=%ld)\n",DATASZ/1e9,now()-tl,KV_BOS,KV_EOS);
  if(MODE==3) BOS=KV_BOS;
  { double tr=now(); repack_all(NT); printf("repacked Q4_0 -> 16-row tiles in %.1fs\n",now()-tr); }
  bind_model();
#ifdef TPN
  tp_init();   /* [TP-V1] */
#endif
  RC_S=malloc(4L*MAXP*HDS/2); RS_S=malloc(4L*MAXP*HDS/2); RC_G=malloc(4L*MAXP*HDG/2); RS_G=malloc(4L*MAXP*HDG/2);
  rope_tab(RC_S,RS_S,HDS,BASE_SWA,0); rope_tab(RC_G,RS_G,HDG,BASE_GLB,RFREQ);
  if(getenv("GEMMA_RING")){ long r=atol(getenv("GEMMA_RING")); if(r>=2048 && r<=MAXP && !(r&(r-1))) KRING=r; }
  for(int l=0;l<NL;l++){ KMSK[l]=GL[l].swa?KRING-1:0x7fffffffL; if(!GL[l].kvown) continue; long n=KROWS(l)*GL[l].nkv*GL[l].hd; KC[l]=aligned_alloc(2L<<20,(4*n+(2L<<20)-1)&~((2L<<20)-1)); VC[l]=aligned_alloc(2L<<20,(4*n+(2L<<20)-1)&~((2L<<20)-1)); }
  if(!getenv("NOPREFAULT")){ double tp=now(); prefault_kv(NT); printf("KV cache prefaulted in %.1fs\n",now()-tp); }
  LOGITS=aligned_alloc(64,4L*VOCAB);
  act_alloc(&AX,D); act_alloc(&AA,NH*HDG); act_alloc(&AH,FF); act_alloc(&AO,D);
  amx_perm(); USEAMX=AMX_OK && !getenv("NOAMX"); ATTAMX=USEAMX && !getenv("NOATTAMX");
  if(getenv("GEMMA_PICK")){ PICK=atoi(getenv("GEMMA_PICK")); if(getenv("GEMMA_PICKW")) PICKW=atoi(getenv("GEMMA_PICKW")); if(getenv("GEMMA_PICKF")) PICKF=atoi(getenv("GEMMA_PICKF"));   /* [PICK-V1] */
    uint64_t r=12345; for(int j=0;j<2;j++) for(int i=0;i<HDG;i++){ r=r*6364136223846793005ULL+1442695040888963407ULL; PSIGN[j][i]=(r>>63)?1.f:-1.f; }
    for(int l=0;l<NL;l++) if(!GL[l].swa && GL[l].kvown){ PSG[l]=malloc((long)MAXP*GL[l].nkv*GL[l].hd/8); PSS[l]=malloc(4L*MAXP*GL[l].nkv); PSN[l]=0; }
    printf("picker on: global layers read the first %d, the best %d by sketch and the last %d positions\n",PICKF,PICK,PICKW); }
  if(ATTAMX) for(int l=0;l<NL;l++){ if(!GL[l].kvown) continue; long n=2L*KROWS(l)*GL[l].nkv*GL[l].hd; KT[l]=aligned_alloc(2L<<20,(n+(2L<<20)-1)&~((2L<<20)-1)); VT[l]=aligned_alloc(2L<<20,(n+(2L<<20)-1)&~((2L<<20)-1)); memset(KT[l],0,n); memset(VT[l],0,n); }
  kv_alias();
  AMXT=NT; if(getenv("AMXT")) AMXT=atoi(getenv("AMXT")); if(AMXT>NT) AMXT=NT; if(getenv("AMXMIN")) AMXMIN=atoi(getenv("AMXMIN")); if(getenv("NOBT3")) BT3=0; if(getenv("NOASM")) GASM=0; if(getenv("AMXVASM")) AMXVASM=atoi(getenv("AMXVASM")); if(getenv("BFKSB")) BFKSB=atoi(getenv("BFKSB")); if(getenv("BFRB")) BFRB=atoi(getenv("BFRB")); if(getenv("NOAMXV")) AMXV=0;
  if(MODE==7||MODE==8) sib_start(NT);
#ifdef G26
  { for(int l=0;l<NL;l++) MOEPL[l]=1.f; if(getenv("GEMMA_MOE_P")){ MOEON=1; for(int l=0;l<NL;l++) MOEPL[l]=atof(getenv("GEMMA_MOE_P")); }   /* [MOE-TRIM-V1] */
    if(getenv("GEMMA_MOE_PL")){ MOEON=1; char*q=getenv("GEMMA_MOE_PL"); for(int l=0;l<NL && *q;l++){ MOEPL[l]=strtof(q,&q); if(*q==',') q++; } }
    if(getenv("GEMMA_MOE_KMIN")) MOEKMIN=atoi(getenv("GEMMA_MOE_KMIN")); if(getenv("GEMMA_MOE_RENORM")) MOEREN=atoi(getenv("GEMMA_MOE_RENORM"));
    if(MOEON) printf("expert trimming on: keep %d+ experts up to %.3f of the router weight (layer 0)%s\n",MOEKMIN,MOEPL[0],MOEREN?", renormalised":""); }
#endif
  if(MODE==9){ TIF=fopen(getenv("TRACE_IN"),"r"); if(!TIF){ fprintf(stderr,"TRACE_IN?\n"); return 2; } }
  if(MODE==3||MODE==4||MODE==7||MODE==8||MODE==9){ double tb=now(); build_pout(NT); batch_alloc(); printf("batched path ready in %.1fs (AMX %s, threshold %d tokens, %d GEMM threads)\n",now()-tb,USEAMX?"bf16":"off",AMXMIN,AMXT); }
  if(MODE==7||MODE==8||MODE==9){ if(getenv("KMAX")) KMAX=atoi(getenv("KMAX")); if(KMAX>SPECT-1) KMAX=SPECT-1; if(getenv("PMIN")) PMIN=atof(getenv("PMIN")); if(getenv("NOCOPY")) LKON=0; if(getenv("NOMEMCOPY")) MEMON=0; if(getenv("GEMMA_TOPK")) TOPK=atoi(getenv("GEMMA_TOPK")); if(getenv("LKMIN")) LKMIN=atoi(getenv("LKMIN"));
#ifdef E2B
    KMAX=0; PMIN=1.f; printf("E2B: no draft model (its assistant has a different head layout); copy guesses only%s\n",LKON?"":" (off: NOCOPY)"); }   /* [E2B-V1] */
#else
    load_assistant(getenv("MTP")?getenv("MTP"):"/root/models/G-mtp-Q4_0.gguf",NT); }
#endif
  if(MODE==7||MODE==8){ if(getenv("GEMMA_MEMFILE")) mem_load(getenv("GEMMA_MEMFILE"),0,1); if(getenv("GEMMA_MEMSEED")) mem_load(getenv("GEMMA_MEMSEED"),2,0); }   /* [MEMKEEP-V1] */
  if(MODE==8){ serve(); return 0; }
  if(NP+NGEN+SPECT>=MAXP){ fprintf(stderr,"prompt + generation (%d + %d) do not fit in %d positions\n",NP,NGEN,MAXP); return 1; }
  pthread_t th[64]; for(int t=0;t<NT;t++) pthread_create(&th[t],0,run,(void*)(long)t); for(int t=0;t<NT;t++) pthread_join(th[t],0);
  if(MODE==3){ printf("FINAL PPL %.4f over %ld tokens\n",exp(NLL_SUM/NLL_N),NLL_N); return 0; }
#ifdef TPN
  printf("TP part %d of %d: %ld swaps, %.1f ms in them (%.0f us each)\n",TPR,TPN,TP_N,1e3*TP_T,TP_N?1e6*TP_T/TP_N:0.);
#endif
  printf("prompt %d tokens in %.2fs (%.2f t/s)\n",NP,T_PROMPT,NP/T_PROMPT);
  if(MODE==4) printf("PROF prompt: projections+rope %.2fs attention %.2fs o+mlp %.2fs\n",PTB[0],PTB[1],PTB[2]);
  if(MODE==7){ long gen=NOUT-1; printf("SPEC kmax %d pmin %.2f: %ld tokens in %.2fs = %.2f t/s; passes %ld, accepted %ld/%ld drafts (%.1f%%), %.2f tokens/pass [draft %.2fs (layers %.2f head %.2f) verify %.2fs (pre-attn %.2f attn %.2f mlp %.2f lmhead %.2f)]\n",
      KMAX,PMIN,gen,T_GEN,gen/T_GEN,SP_PASS,SP_ACC,SP_DRAFT,100.0*SP_ACC/(SP_DRAFT?SP_DRAFT:1),(double)gen/(SP_PASS?SP_PASS:1),SP_TD,PTD[0],PTD[1],SP_TV,PTB[0],PTB[1],PTB[2],PTB[3]); }
  else printf("generated %d tokens in %.2fs: %.2f t/s  [layers %.1f ms, out %.1f ms per token]\n",NGEN,T_GEN,(NGEN-1)/T_GEN,PT[0]*1e3/(NGEN-1),PT[1]*1e3/(NGEN-1));
  printf("OUT"); for(int g=0;g<NOUT;g++) printf(" %d",OUTTOK[g]); printf("\n"); return 0; }
