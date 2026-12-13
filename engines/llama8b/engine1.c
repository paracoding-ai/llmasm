// llmasm engine v1: engine v0 (batch-1 asm decode) + batched AMX prefill (int8 tile-order weights packed at load).
// SPMD: every thread runs forward(); serial parts are tid==0 between spin barriers; matvecs split rows.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <time.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <immintrin.h>
void q4k_matvec(const uint8_t*,const int8_t*,const int16_t*,const float*,float*,long,long);
void q6k_matvec(const uint8_t*,const int8_t*,const int16_t*,const float*,float*,long,long);
void amx_init_thread(void);
void amx_pack_q4k(const uint8_t*W,long nb,long g0,long g1,int8_t*Wt,float*sw);
void amx_pack_q6k(const uint8_t*W,long nb,long g0,long g1,int8_t*Wt,float*sw);
void amx_i8_gemm22_tm(const int8_t*Wt,const float*sw,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float v;
  if(e==0) v=ldexpf((float)m,-24); else if(e==31) v=INFINITY; else v=ldexpf((float)(m|1024),(int)e-25); return s?-v:v; }
#define NL 32
#define D 4096
#define NH 32
#define NKV 8
#define HD 128
#define FF 14336
#define VOCAB 128256
#define MAXP 1024
#define KTI(l,g,i,pos) (((((long)(l)*NKV+(g))*(MAXP/16)+(pos)/16)*HD+(i))*16+(pos)%16)   // tiled: 16 positions x 128 dims contiguous per block
typedef struct{ long rows,nb,off; int type; uint8_t*base; int8_t*Wt; float*sw; }mat;
static mat Wq[NL],Wk[NL],Wv[NL],Wo[NL],Wg[NL],Wu[NL],Wd[NL],Wout; static float *anorm[NL],*fnorm[NL],*onorm,*ropef; static uint8_t*TE;
static float EPS=1e-5f, BASE=500000.f;
// ---------------- loading
static uint8_t* slurp(const char*p,long*n){ FILE*f=fopen(p,"rb"); fseek(f,0,SEEK_END); *n=ftell(f); fseek(f,0,SEEK_SET);
  uint8_t*b=mmap(0,*n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(b,*n,MADV_HUGEPAGE); if(fread(b,1,*n,f)!=(size_t)*n)exit(3); fclose(f); return b; }
static void bind(const char*name,mat*m){ char nm[128]; long rows,nb,off; for(int t=4;t<=6;t+=2){ char p[64]; sprintf(p,"/root/asm/w%d.idx",t); FILE*f=fopen(p,"r");
  while(fscanf(f,"%127s %ld %ld %ld",nm,&rows,&nb,&off)==4) if(!strcmp(nm,name)){ m->rows=rows;m->nb=nb;m->off=off;m->type=t; fclose(f); return; } fclose(f);} printf("missing %s\n",name); exit(4); }
static float* f32(const char*name,float*all){ char nm[128]; long n,off; FILE*f=fopen("/root/asm/f32.idx","r"); while(fscanf(f,"%127s %ld %ld",nm,&n,&off)==3) if(!strcmp(nm,name)){fclose(f);return all+off/4;} printf("missing %s\n",name); exit(5); }
// ---------------- activations, quantized once and shared by every matvec that reads them
typedef struct{ int8_t xq[56*256], xp[56*256]; int16_t bs32[56*8], bs16[56*16]; float dx[56]; } act_t;
static act_t QA __attribute__((aligned(64)));
static void quantize(act_t*a,const float*x,long nb,long b0,long b1){ for(long b=b0;b<b1;b++){ float am=0; for(int i=0;i<256;i++){float v=fabsf(x[b*256+i]); if(v>am)am=v;}
  float d=am/127.f,id=d?1.f/d:0; a->dx[b]=d; int8_t*q=a->xq+b*256; for(int i=0;i<256;i++){int v=(int)lrintf(x[b*256+i]*id); q[i]=v>127?127:v<-127?-127:v;}
  for(int k=0;k<8;k++){int s=0;for(int i=0;i<32;i++)s+=q[32*k+i]; a->bs32[b*8+k]=s;}
  for(int k=0;k<16;k++){int s=0;for(int i=0;i<16;i++)s+=q[16*k+i]; a->bs16[b*16+k]=s;}
  int8_t*o=a->xp+b*256; memcpy(o,q,32);memcpy(o+32,q+64,32);memcpy(o+64,q+32,32);memcpy(o+96,q+96,32);
  memcpy(o+128,q+128,32);memcpy(o+160,q+192,32);memcpy(o+192,q+160,32);memcpy(o+224,q+224,32);}}
static void mv(mat*m,float*y,int tid,int nt){ long r0=m->rows*tid/nt,r1=m->rows*(tid+1)/nt; if(r1<=r0)return;
  if(m->type==4) q4k_matvec(m->base+m->off+r0*m->nb*144,QA.xp,QA.bs32,QA.dx,y+r0,r1-r0,m->nb);
  else           q6k_matvec(m->base+m->off+r0*m->nb*210,QA.xq,QA.bs16,QA.dx,y+r0,r1-r0,m->nb); }
// ---------------- threads
static int NT; static atomic_int bc,bg;
static void barrier(){ int g=atomic_load(&bg); if(atomic_fetch_add(&bc,1)==NT-1){atomic_store(&bc,0);atomic_fetch_add(&bg,1);} else while(atomic_load(&bg)==g) __builtin_ia32_pause(); }
// ---------------- state
static float X[D],XN[D],Q[D],K[NKV*HD],V[NKV*HD],AT[D],G[FF],U[FF],OUT[D],LOGITS[VOCAB]; static float *KC,*VC; // KV cache [NL][MAXP][NKV*HD]
static void rmsnorm(float*o,const float*x,const float*w,int n){ double s=0; for(int i=0;i<n;i++)s+=(double)x[i]*x[i]; float r=1.f/sqrtf((float)(s/n)+EPS); for(int i=0;i<n;i++)o[i]=x[i]*r*w[i]; }
static void embed(int tok){ const uint8_t*row=TE+(long)tok*16*144; for(int b=0;b<16;b++){ const uint8_t*blk=row+b*144; float d=h2f(*(uint16_t*)blk),dm=h2f(*(uint16_t*)(blk+2)); const uint8_t*s=blk+4,*qs=blk+16; int sc[8],m[8];
  for(int j=0;j<8;j++){ if(j<4){sc[j]=s[j]&63;m[j]=s[j+4]&63;} else {sc[j]=(s[j+4]&0xF)|((s[j-4]>>6)<<4); m[j]=(s[j+4]>>4)|((s[j]>>6)<<4);} }
  for(int c=0;c<4;c++) for(int i=0;i<32;i++){ X[b*256+64*c+i]=d*sc[2*c]*(qs[32*c+i]&15)-dm*m[2*c]; X[b*256+64*c+32+i]=d*sc[2*c+1]*(qs[32*c+i]>>4)-dm*m[2*c+1]; } } }
static float *RCOS,*RSIN;   // [MAXP][HD/2], built once
static void rope(float*v,int nheads,int pos){ for(int h=0;h<nheads;h++) for(int i=0;i<HD/2;i++){ float c=RCOS[pos*(HD/2)+i],s=RSIN[pos*(HD/2)+i];
  float a=v[h*HD+2*i],b=v[h*HD+2*i+1]; v[h*HD+2*i]=a*c-b*s; v[h*HD+2*i+1]=a*s+b*c; } }
static void forward(int tok,int pos,int tid,int want_logits){
  if(tid==0) embed(tok);
  for(int l=0;l<NL;l++){
    if(tid==0){ rmsnorm(XN,X,anorm[l],D); quantize(&QA,XN,16,0,16); } barrier();
    mv(&Wq[l],Q,tid,NT); mv(&Wk[l],K,tid,NT); mv(&Wv[l],V,tid,NT); barrier();
    if(tid==0){ rope(Q,NH,pos); rope(K,NKV,pos); memcpy(KC+((long)l*MAXP+pos)*NKV*HD,K,sizeof K); memcpy(VC+((long)l*MAXP+pos)*NKV*HD,V,sizeof V); } barrier();
    for(int h=tid;h<NH;h+=NT){ int kv=h/(NH/NKV); float*q=Q+h*HD; float sc[MAXP]; float mx=-1e30f;
      for(int t=0;t<=pos;t++){ const float*k=KC+((long)l*MAXP+t)*NKV*HD+kv*HD; float s=0; for(int i=0;i<HD;i++)s+=q[i]*k[i]; s/=sqrtf(HD); sc[t]=s; if(s>mx)mx=s; }
      float sum=0; for(int t=0;t<=pos;t++){sc[t]=expf(sc[t]-mx); sum+=sc[t];} float*o=AT+h*HD; memset(o,0,HD*4);
      for(int t=0;t<=pos;t++){ const float*v=VC+((long)l*MAXP+t)*NKV*HD+kv*HD; float p=sc[t]/sum; for(int i=0;i<HD;i++)o[i]+=p*v[i]; } }
    barrier(); if(tid==0) quantize(&QA,AT,16,0,16); barrier();
    mv(&Wo[l],OUT,tid,NT); barrier();
    if(tid==0){ for(int i=0;i<D;i++)X[i]+=OUT[i]; rmsnorm(XN,X,fnorm[l],D); quantize(&QA,XN,16,0,16); } barrier();
    mv(&Wg[l],G,tid,NT); mv(&Wu[l],U,tid,NT); barrier();
    { long i0=(long)FF*tid/NT,i1=(long)FF*(tid+1)/NT; for(long i=i0;i<i1;i++){ float g=G[i]; G[i]=g/(1.f+expf(-g))*U[i]; } } barrier();
    { long b0=56L*tid/NT,b1=56L*(tid+1)/NT; quantize(&QA,G,56,b0,b1); } barrier();
    mv(&Wd[l],OUT,tid,NT); barrier();
    if(tid==0) for(int i=0;i<D;i++)X[i]+=OUT[i];
  }
  if(want_logits){ if(tid==0){ rmsnorm(XN,X,onorm,D); quantize(&QA,XN,16,0,16);} barrier(); mv(&Wout,LOGITS,tid,NT); }
  barrier(); }
// ---------------- batched prefill (AMX)
#define BMAX 512
static int BT, BB, BNJ;                       // valid tokens, padded batch (multiple of 32), token tiles
static float *KT; static float *LOGB; static int WANT_ALL;   // transposed key cache [l][kvhead][i][pos] for vectorized prefill attention
static float *XB,*XNB,*QB,*KB,*VB,*ATB,*OB,*GB,*UB;   // [token][feature]
static int8_t *XV4,*XV14; static float *SX4,*SX14;    // VNNI activation tiles + [sb][B] scales for K=4096 / 14336
static float *ACC[64];
static double PH[8]; static double PT; static const char*PHN[8]={"rmsnorm+resid","build_act(quantize+VNNI)","AMX matmuls","rope+kv","attention","silu*up","embed","head"};
#define PHASE(k) do{ barrier(); if(tid==0){ double _n=now(); PH[k]+=_n-PT; PT=_n; } }while(0)
static inline __m512 exp512(__m512 x){ x=_mm512_max_ps(x,_mm512_set1_ps(-87.f)); __m512 y=_mm512_mul_ps(x,_mm512_set1_ps(1.4426950409f));
  __m512 n=_mm512_roundscale_ps(y,_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC), f=_mm512_sub_ps(y,n);
  __m512 p=_mm512_set1_ps(1.5403530e-4f); p=_mm512_fmadd_ps(p,f,_mm512_set1_ps(1.3333558e-3f)); p=_mm512_fmadd_ps(p,f,_mm512_set1_ps(9.6181291e-3f));
  p=_mm512_fmadd_ps(p,f,_mm512_set1_ps(5.5504109e-2f)); p=_mm512_fmadd_ps(p,f,_mm512_set1_ps(0.24022651f)); p=_mm512_fmadd_ps(p,f,_mm512_set1_ps(0.69314718f)); p=_mm512_fmadd_ps(p,f,_mm512_set1_ps(1.f));
  return _mm512_scalef_ps(p,n); }
static void pack_all(int tid){ mat*all[7]={Wq,Wk,Wv,Wo,Wg,Wu,Wd};
  if(WANT_ALL){ long G=Wout.rows/16,g0=G*tid/NT,g1=G*(tid+1)/NT; if(Wout.type==4) amx_pack_q4k(Wout.base+Wout.off,Wout.nb,g0,g1,Wout.Wt,Wout.sw); else amx_pack_q6k(Wout.base+Wout.off,Wout.nb,g0,g1,Wout.Wt,Wout.sw); }
  for(int a=0;a<7;a++) for(int l=0;l<NL;l++){ mat*m=&all[a][l]; long G=m->rows/16, g0=G*tid/NT, g1=G*(tid+1)/NT;
    if(m->type==4) amx_pack_q4k(m->base+m->off,m->nb,g0,g1,m->Wt,m->sw); else amx_pack_q6k(m->base+m->off,m->nb,g0,g1,m->Wt,m->sw); } }
static int8_t *QT[64];   // per-thread [BMAX][256] int8 scratch
static void build_act(const float*X,long K,int8_t*xv,float*sxt,int tid){ long NB=K/256; int8_t*qt=QT[tid];
  for(long sb=NB*tid/NT; sb<NB*(tid+1)/NT; sb++){
    for(int t=0;t<BB;t++){ int8_t*q=qt+t*256; float d=0;
      if(t<BT){ const float*x=X+(long)t*K+sb*256; __m512 am=_mm512_setzero_ps(); for(int i=0;i<256;i+=16) am=_mm512_max_ps(am,_mm512_abs_ps(_mm512_loadu_ps(x+i)));
        float a=_mm512_reduce_max_ps(am); d=a/127.f; __m512 id=_mm512_set1_ps(d?1.f/d:0.f);
        for(int i=0;i<256;i+=16) _mm_storeu_si128((__m128i*)(q+i),_mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(x+i),id)))); }
      else memset(q,0,256);
      sxt[sb*BB+t]=d; }
    const __m512i base=_mm512_set_epi32(15*256,14*256,13*256,12*256,11*256,10*256,9*256,8*256,7*256,6*256,5*256,4*256,3*256,2*256,256,0);
    for(int j=0;j<BNJ;j++) for(int c=0;c<4;c++){ int8_t*dst=xv+((sb*4+c)*BNJ+j)*1024; const int8_t*src=qt+j*16*256+c*64;
      for(int r=0;r<16;r++) _mm512_store_si512((__m512i*)(dst+r*64),_mm512_i32gather_epi32(base,(const void*)(src+4*r),1)); } } }
static void bmm(mat*m,const int8_t*xv,const float*sx,float*y,int tid){ long P=m->rows/32; amx_i8_gemm22_tm(m->Wt,m->sw,m->nb,P*tid/NT,P*(tid+1)/NT,xv,sx,BNJ,y,m->rows,ACC[tid],BT); }
// ---- forward_batch: T tokens, each with its own (stream, position); per-stream KV caches. all_logits: AMX lm_head for every token.
#define NSTREAM 64
static float *KCS[NSTREAM],*VCS[NSTREAM],*KTS[NSTREAM]; static const int*FB_POS,*FB_STR; static int FB_SEQ;
static void forward_batch(const int*toks,const int*posv,const int*strv,int T,int all_logits,int tid){
  if(tid==0){ FB_POS=posv; FB_STR=strv; FB_SEQ=1; for(int t=1;t<T;t++) if(strv[t]!=strv[0]||posv[t]!=posv[0]+t) FB_SEQ=0; }
  if(tid==0){ BT=T; BB=(T+31)/32*32; BNJ=BB/16; PT=now(); for(int t=0;t<T;t++){ embed(toks[t]); memcpy(XB+(long)t*D,X,sizeof X); } } PHASE(6);
  for(int l=0;l<NL;l++){
    for(int t=tid;t<BT;t+=NT) rmsnorm(XNB+(long)t*D,XB+(long)t*D,anorm[l],D); PHASE(0);
    build_act(XNB,D,XV4,SX4,tid); PHASE(1);
    bmm(&Wq[l],XV4,SX4,QB,tid); bmm(&Wk[l],XV4,SX4,KB,tid); bmm(&Wv[l],XV4,SX4,VB,tid); PHASE(2);
    for(int t=tid;t<BT;t+=NT){ rope(QB+(long)t*D,NH,FB_POS[t]); rope(KB+(long)t*NKV*HD,NKV,FB_POS[t]);
      float*kc=KCS[FB_STR[t]],*vc=VCS[FB_STR[t]]; memcpy(kc+((long)l*MAXP+FB_POS[t])*NKV*HD,KB+(long)t*NKV*HD,4*NKV*HD); memcpy(vc+((long)l*MAXP+FB_POS[t])*NKV*HD,VB+(long)t*NKV*HD,4*NKV*HD); } barrier();
    // transposed key cache: each (kv head, dim) row written 16 positions at a time = whole cache lines
    if(!FB_SEQ){ for(int t=tid;t<BT;t+=NT){ float*kt=KTS[FB_STR[t]]; int ps=FB_POS[t]; for(int w=0;w<NKV*HD;w++) kt[KTI(l,w/HD,w%HD,ps)]=KB[(long)t*NKV*HD+w]; } }
    else for(int w=tid; w<NKV*HD; w+=NT){ float*kt=KTS[FB_STR[0]]; const int g=w/HD, i=w%HD, p0=FB_POS[0]; const float*src=KB+w; int t=0;
      const __m512i ix=_mm512_mullo_epi32(_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0),_mm512_set1_epi32(NKV*HD));
      while(t<BT){ int ps=p0+t; if((ps&15)==0 && t+16<=BT){ _mm512_storeu_ps(kt+KTI(l,g,i,ps),_mm512_i32gather_ps(ix,src+(long)t*NKV*HD,4)); t+=16; } else { kt[KTI(l,g,i,ps)]=src[(long)t*NKV*HD]; t++; } } } PHASE(3);
    for(long w=tid; w<(long)NKV*BT; w+=NT){ int g=w%NKV, t=w/NKV, pos=FB_POS[t], nk=pos+1; const float*KTst=KTS[FB_STR[t]], *VCst=VCS[FB_STR[t]]; static __thread float sc[4][MAXP] __attribute__((aligned(64)));
      const float*KTg=KTst+(((long)l*NKV+g)*(MAXP/16))*HD*16; const float*q0=QB+(long)t*D+(g*4)*HD;
      for(int u0=0;u0<nk;u0+=16){ __mmask16 m=nk-u0>=16?0xFFFF:(__mmask16)((1u<<(nk-u0))-1); __m512 a0=_mm512_setzero_ps(),a1=a0,a2=a0,a3=a0;
        for(int i=0;i<HD;i++){ __m512 kt=_mm512_maskz_loadu_ps(m,KTg+((long)(u0>>4)*HD+i)*16);
          a0=_mm512_fmadd_ps(_mm512_set1_ps(q0[i]),kt,a0); a1=_mm512_fmadd_ps(_mm512_set1_ps(q0[HD+i]),kt,a1);
          a2=_mm512_fmadd_ps(_mm512_set1_ps(q0[2*HD+i]),kt,a2); a3=_mm512_fmadd_ps(_mm512_set1_ps(q0[3*HD+i]),kt,a3); }
        __m512 sc8=_mm512_set1_ps(0.08838834764831845f);
        _mm512_mask_storeu_ps(sc[0]+u0,m,_mm512_mul_ps(a0,sc8)); _mm512_mask_storeu_ps(sc[1]+u0,m,_mm512_mul_ps(a1,sc8));
        _mm512_mask_storeu_ps(sc[2]+u0,m,_mm512_mul_ps(a2,sc8)); _mm512_mask_storeu_ps(sc[3]+u0,m,_mm512_mul_ps(a3,sc8)); }
      for(int h=0;h<4;h++){ float*S=sc[h]; __m512 mx=_mm512_set1_ps(-1e30f);
        for(int u0=0;u0<nk;u0+=16){ __mmask16 m=nk-u0>=16?0xFFFF:(__mmask16)((1u<<(nk-u0))-1); mx=_mm512_mask_max_ps(mx,m,mx,_mm512_maskz_loadu_ps(m,S+u0)); }
        __m512 M=_mm512_set1_ps(_mm512_reduce_max_ps(mx)), sm=_mm512_setzero_ps();
        for(int u0=0;u0<nk;u0+=16){ __mmask16 m=nk-u0>=16?0xFFFF:(__mmask16)((1u<<(nk-u0))-1); __m512 e=_mm512_maskz_mov_ps(m,exp512(_mm512_sub_ps(_mm512_maskz_loadu_ps(m,S+u0),M))); _mm512_mask_storeu_ps(S+u0,m,e); sm=_mm512_add_ps(sm,e); }
        float inv=1.f/_mm512_reduce_add_ps(sm); __m512 o[8]; for(int k=0;k<8;k++) o[k]=_mm512_setzero_ps();
        for(int u=0;u<nk;u++){ const float*v=VCst+((long)l*MAXP+u)*NKV*HD+g*HD; __m512 p=_mm512_set1_ps(S[u]*inv); for(int k=0;k<8;k++) o[k]=_mm512_fmadd_ps(p,_mm512_loadu_ps(v+16*k),o[k]); }
        float*dst=ATB+(long)t*D+(g*4+h)*HD; for(int k=0;k<8;k++) _mm512_storeu_ps(dst+16*k,o[k]); } } PHASE(4);
    build_act(ATB,D,XV4,SX4,tid); PHASE(1);
    bmm(&Wo[l],XV4,SX4,OB,tid); PHASE(2);
    for(int t=tid;t<BT;t+=NT){ float*x=XB+(long)t*D,*o=OB+(long)t*D; for(int i=0;i<D;i++)x[i]+=o[i]; rmsnorm(XNB+(long)t*D,x,fnorm[l],D); } PHASE(0);
    build_act(XNB,D,XV4,SX4,tid); PHASE(1);
    bmm(&Wg[l],XV4,SX4,GB,tid); bmm(&Wu[l],XV4,SX4,UB,tid); PHASE(2);
    { long n=(long)BT*FF, i0=(n*tid/NT)&~15L, i1=tid==NT-1?n:((n*(tid+1)/NT)&~15L); for(long i=i0;i<i1;i+=16){ __m512 g=_mm512_loadu_ps(GB+i); __m512 e=exp512(_mm512_sub_ps(_mm512_setzero_ps(),g));
      _mm512_storeu_ps(GB+i,_mm512_mul_ps(_mm512_div_ps(g,_mm512_add_ps(_mm512_set1_ps(1.f),e)),_mm512_loadu_ps(UB+i))); } } PHASE(5);
    build_act(GB,FF,XV14,SX14,tid); PHASE(1);
    bmm(&Wd[l],XV14,SX14,OB,tid); PHASE(2);
    for(int t=tid;t<BT;t+=NT){ float*x=XB+(long)t*D,*o=OB+(long)t*D; for(int i=0;i<D;i++)x[i]+=o[i]; } PHASE(0);
  }
  if(all_logits){ for(int t=tid;t<BT;t+=NT) rmsnorm(XNB+(long)t*D,XB+(long)t*D,onorm,D); barrier(); build_act(XNB,D,XV4,SX4,tid); barrier(); bmm(&Wout,XV4,SX4,LOGB,tid); barrier(); return; }
  if(tid==0) memcpy(X,XB+(long)(BT-1)*D,sizeof X);   // last token's residual stream -> batch-1 head below
  barrier(); if(tid==0){ rmsnorm(XN,X,onorm,D); quantize(&QA,XN,16,0,16);} barrier(); mv(&Wout,LOGITS,tid,NT); PHASE(7); }
// ---------------- driver
static int PROMPT[8192],NP,NGEN,OUTTOK[1024],MODE_PREFILL; static double T_PROMPT,T_GEN,T_PACK;
static int PF_POS[BMAX], PF_STR[BMAX];
static void prefill(const int*toks,int T,int pos0,int tid){ if(tid==0) for(int t=0;t<T;t++){ PF_POS[t]=pos0+t; PF_STR[t]=0; } barrier(); forward_batch(toks,PF_POS,PF_STR,T,WANT_ALL,tid); }
static int NCHUNK; static double NLL_SUM; static long NLL_N;
static double nll_of(const float*lg,int target){ float mx=lg[0]; for(int i=1;i<VOCAB;i++) if(lg[i]>mx)mx=lg[i]; double se=0; for(int i=0;i<VOCAB;i++) se+=exp((double)lg[i]-mx); return log(se)+mx-lg[target]; }
static int SMALLNS=2; static double PH_TG[8]; static int NS=1, NPP=128, NTG=64, SV_TOK[NSTREAM*1024]; static double T_PP,T_TG; static int SV_OUT[NSTREAM][256];
static int SV_T[BMAX], SV_P[BMAX], SV_S[BMAX];
static void serve(int tid){
  double t0=now();
  // prompt phase: all streams' prompt tokens, batched up to BMAX tokens per pass (same as llama-batched-bench's PP)
  for(long base=0; base<(long)NS*NPP; base+=BMAX){ int T=(int)(((long)NS*NPP-base)<BMAX?((long)NS*NPP-base):BMAX);
    if(tid==0) for(int t=0;t<T;t++){ long k=base+t; int s=(int)(k/NPP), pos=(int)(k%NPP); SV_S[t]=s; SV_P[t]=pos; SV_T[t]=SV_TOK[s*1024+pos]; }
    barrier(); forward_batch(SV_T,SV_P,SV_S,T,0,tid); }
  // the first generated token needs each stream's last-prompt logits: one batched pass over the NS last prompt positions
  barrier(); if(tid==0){ T_PP=now()-t0; for(int k=0;k<8;k++) PH_TG[k]=PH[k]; } barrier(); t0=now();
  if(tid==0) for(int s=0;s<NS;s++){ SV_S[s]=s; SV_P[s]=NPP-1; SV_T[s]=SV_TOK[s*1024+NPP-1]; } barrier();
  // generation: each step = one token for every stream through the batched AMX path (positions re-written in place for pos NPP-1)
  if(NS<=SMALLNS){ for(int g=0; g<NTG; g++) for(int st=0; st<NS; st++){
      if(tid==0){ KC=KCS[st]; VC=VCS[st]; } barrier(); forward(SV_T[st],SV_P[st],tid,1);
      if(tid==0){ int best=0; for(int i=1;i<VOCAB;i++) if(LOGITS[i]>LOGITS[best])best=i; SV_OUT[st][g]=best; SV_T[st]=best; SV_P[st]=NPP+g; } barrier(); }
    if(tid==0){ KC=KCS[0]; VC=VCS[0]; T_TG=now()-t0; } return; }
  for(int g=0; g<NTG; g++){
    forward_batch(SV_T,SV_P,SV_S,NS,1,tid);
    if(tid==0){ for(int s=0;s<NS;s++){ const float*lg=LOGB+(long)s*VOCAB; int best=0; for(int i=1;i<VOCAB;i++) if(lg[i]>lg[best])best=i; SV_OUT[s][g]=best; SV_T[s]=best; SV_P[s]=NPP+g; } }
    barrier(); }
  if(tid==0) T_TG=now()-t0; }

// ---- speculative decoding (modes 5 = prompt-lookup drafts + AMX batched verification, 6 = same path, no drafts)
static int SP_CTX[8192], SP_N, SP_GEN, SP_KMAX=15, SP_NG=3; static long SP_PASSES, SP_DRAFTED, SP_ACCEPTED; static double SP_T;
static int SP_T_[BMAX], SP_P_[BMAX], SP_S_[BMAX];
static int argmax_row(const float*lg){ int best=0; for(int i=1;i<VOCAB;i++) if(lg[i]>lg[best])best=i; return best; }
static int draft(int*d,int kmax){ for(int ng=SP_NG; ng>=1; ng--){ if(SP_N<=ng) continue; const int*tail=SP_CTX+SP_N-ng;
    for(int st=SP_N-ng-1; st>=0; st--){ int ok=1; for(int q=0;q<ng;q++) if(SP_CTX[st+q]!=tail[q]){ok=0;break;}
      if(ok){ int k=0; for(int q=st+ng; q<SP_N && k<kmax; q++) d[k++]=SP_CTX[q]; if(k) return k; } } } return 0; }
static void speculate(int tid,int use_drafts){
  double t0=now();
  prefill(PROMPT,NP,0,tid);                      // AMX prefill; WANT_ALL=1 -> LOGB holds every prompt position's logits
  if(tid==0){ memcpy(SP_CTX,PROMPT,sizeof(int)*NP); SP_N=NP; SP_CTX[SP_N++]=argmax_row(LOGB+(long)(NP-1)*VOCAB); SP_GEN=1; } barrier();
  while(SP_GEN<NGEN){
    if(tid==0){ int d[32]; int kmax=SP_KMAX; if(kmax>NGEN-SP_GEN-1) kmax=NGEN-SP_GEN-1; int k= use_drafts? draft(d,kmax) : 0;
      SP_T_[0]=SP_CTX[SP_N-1]; SP_P_[0]=SP_N-1; SP_S_[0]=0; for(int i=0;i<k;i++){ SP_T_[1+i]=d[i]; SP_P_[1+i]=SP_N+i; SP_S_[1+i]=0; } SP_T=k; SP_DRAFTED+=k; }
    barrier(); int k=(int)SP_T; forward_batch(SP_T_,SP_P_,SP_S_,k+1,1,tid);
    if(tid==0){ SP_PASSES++; for(int i=0;i<=k;i++){ int pred=argmax_row(LOGB+(long)i*VOCAB); if(i<k && pred==SP_T_[1+i]){ SP_CTX[SP_N++]=pred; SP_GEN++; SP_ACCEPTED++; continue; }
        SP_CTX[SP_N++]=pred; SP_GEN++; break; } }
    barrier(); }
  if(tid==0) SP_T=now()-t0; }
static void* run(void*p){ int tid=(int)(long)p; cpu_set_t s;CPU_ZERO(&s);CPU_SET(tid,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  if(MODE_PREFILL==1||MODE_PREFILL==2||MODE_PREFILL>=4){ ACC[tid]=aligned_alloc(64,4L*32*BMAX); amx_init_thread(); double tp=now(); pack_all(tid); barrier(); if(tid==0)T_PACK=now()-tp; }
  barrier(); double t0=now(); int tok=0;
  if(MODE_PREFILL==4){ serve(tid); return 0; }
  if(MODE_PREFILL==5||MODE_PREFILL==6){ speculate(tid,MODE_PREFILL==5); return 0; }
  if(MODE_PREFILL>=2){ const int C=512; static int chunk[512];
    for(int ch=0; ch<NCHUNK; ch++){ if(tid==0){ memcpy(chunk,PROMPT+ch*C,sizeof chunk); chunk[0]=128000; } barrier();
      if(MODE_PREFILL==2){ prefill(chunk,C,0,tid);
        if(tid==0) for(int t=C/2-1;t<C-1;t++){ NLL_SUM+=nll_of(LOGB+(long)t*VOCAB,chunk[t+1]); NLL_N++; } barrier(); }
      else { for(int t=0;t<C-1;t++){ forward(chunk[t],t,tid,t>=C/2-1); if(tid==0 && t>=C/2-1){ NLL_SUM+=nll_of(LOGITS,chunk[t+1]); NLL_N++; } barrier(); } }
      if(tid==0) printf("chunk %d: running PPL %.4f (%ld scored tokens)\n",ch+1,exp(NLL_SUM/NLL_N),NLL_N); barrier(); }
    if(tid==0) T_PROMPT=now()-t0; return 0; }
  if(MODE_PREFILL) prefill(PROMPT,NP,0,tid); else for(int i=0;i<NP;i++){ forward(PROMPT[i],i,tid,i==NP-1); }
  if(tid==0){ T_PROMPT=now()-t0; } barrier(); t0=now();
  for(int g=0;g<NGEN;g++){ if(tid==0){ int best=0; for(int i=1;i<VOCAB;i++) if(LOGITS[i]>LOGITS[best])best=i; OUTTOK[g]=best; } barrier(); tok=OUTTOK[g];
    if(g<NGEN-1) forward(tok,NP+g,tid,1); }
  if(tid==0) T_GEN=now()-t0; return 0; }
int main(int c,char**v){ setvbuf(stdout,0,_IONBF,0); NT=atoi(v[1]); NGEN=atoi(v[2]); MODE_PREFILL=atoi(v[3]); for(int i=4;i<c;i++) PROMPT[NP++]=atoi(v[i]);
  if(MODE_PREFILL==2||MODE_PREFILL==3){ NCHUNK=NGEN; NGEN=1; WANT_ALL=(MODE_PREFILL==2); }
  if(MODE_PREFILL==5||MODE_PREFILL==6){ WANT_ALL=1; if(getenv("KMAX")) SP_KMAX=atoi(getenv("KMAX")); }
  if(MODE_PREFILL==4){ NS=NGEN; NGEN=1; WANT_ALL=1; if(getenv("SMALLNS")) SMALLNS=atoi(getenv("SMALLNS")); for(int s=0;s<NS;s++) for(int i=0;i<NPP;i++) SV_TOK[s*1024+i]= i==0?128000:PROMPT[(1+s*97+i)%NP]; }
  if((MODE_PREFILL==1||MODE_PREFILL==2||MODE_PREFILL>=4) && syscall(SYS_arch_prctl,0x1023,18)){ printf("no AMX\n"); return 1; }
  long n4,n6,nf,nt; uint8_t*W4=slurp("/root/asm/w4.bin",&n4),*W6=slurp("/root/asm/w6.bin",&n6); float*F=(float*)slurp("/root/asm/f32.bin",&nf); TE=slurp("/root/asm/te.bin",&nt);
  char nm[96]; for(int l=0;l<NL;l++){
    #define B(arr,suf) sprintf(nm,"blk.%d." suf ".weight",l); bind(nm,&arr[l]); arr[l].base=arr[l].type==4?W4:W6;
    B(Wq,"attn_q") B(Wk,"attn_k") B(Wv,"attn_v") B(Wo,"attn_output") B(Wg,"ffn_gate") B(Wu,"ffn_up") B(Wd,"ffn_down")
    sprintf(nm,"blk.%d.attn_norm.weight",l); anorm[l]=f32(nm,F); sprintf(nm,"blk.%d.ffn_norm.weight",l); fnorm[l]=f32(nm,F); }
  bind("output.weight",&Wout); Wout.base=Wout.type==4?W4:W6; onorm=f32("output_norm.weight",F); ropef=f32("rope_freqs.weight",F);
  KC=calloc((long)NL*MAXP*NKV*HD,4); VC=calloc((long)NL*MAXP*NKV*HD,4); KT=mmap(0,4L*NL*NKV*HD*MAXP,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(KT,4L*NL*NKV*HD*MAXP,MADV_HUGEPAGE); memset(KT,0,4L*NL*NKV*HD*MAXP); memset(KC,0,4L*NL*MAXP*NKV*HD); memset(VC,0,4L*NL*MAXP*NKV*HD);
  KCS[0]=KC; VCS[0]=VC; KTS[0]=KT;
  if(MODE_PREFILL==4) for(int st=1;st<NS;st++){ long n=4L*NL*MAXP*NKV*HD; KCS[st]=mmap(0,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); VCS[st]=mmap(0,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); KTS[st]=mmap(0,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
      madvise(KTS[st],n,MADV_HUGEPAGE); memset(KCS[st],0,n); memset(VCS[st],0,n); memset(KTS[st],0,n); }
  RCOS=malloc(4L*MAXP*HD/2); RSIN=malloc(4L*MAXP*HD/2); for(int p=0;p<MAXP;p++) for(int i=0;i<HD/2;i++){ float th=p*powf(BASE,-2.f*i/HD)/ropef[i]; RCOS[p*(HD/2)+i]=cosf(th); RSIN[p*(HD/2)+i]=sinf(th); }
  if(MODE_PREFILL==1||MODE_PREFILL==2||MODE_PREFILL>=4){ mat*all[7]={Wq,Wk,Wv,Wo,Wg,Wu,Wd}; long tot=0;
    if(WANT_ALL){ long n8=Wout.rows*Wout.nb*256; Wout.Wt=mmap(0,n8,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(Wout.Wt,n8,MADV_HUGEPAGE); Wout.sw=malloc(4L*Wout.rows*Wout.nb); LOGB=malloc(4L*BMAX*VOCAB); } for(int a=0;a<7;a++) for(int l=0;l<NL;l++){ mat*m=&all[a][l]; long n8=m->rows*m->nb*256;
      m->Wt=mmap(0,n8,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(m->Wt,n8,MADV_HUGEPAGE); m->sw=malloc(4L*m->rows*m->nb); tot+=n8; }
    printf("AMX int8 tile-order weights: %.2f GB\n",tot/1e9);
    long nb=(long)BMAX; XB=malloc(4*nb*D); XNB=malloc(4*nb*D); QB=malloc(4*nb*D); KB=malloc(4*nb*NKV*HD); VB=malloc(4*nb*NKV*HD); ATB=malloc(4*nb*D); OB=malloc(4*nb*D); GB=malloc(4*nb*FF); UB=malloc(4*nb*FF);
    XV4=aligned_alloc(64,nb*D); for(int t=0;t<64;t++) QT[t]=aligned_alloc(64,256*BMAX); XV14=aligned_alloc(64,nb*FF); SX4=malloc(4*nb*16); SX14=malloc(4*nb*56); }
  pthread_t th[64]; for(long t=1;t<NT;t++)pthread_create(&th[t],0,run,(void*)t); run(0); for(long t=1;t<NT;t++)pthread_join(th[t],0);
  if(MODE_PREFILL==5||MODE_PREFILL==6){ int gen=SP_GEN; printf("SPEC mode=%s gen=%d tokens in %.1f ms incl. %d-token prefill | passes=%ld drafted=%ld accepted=%ld (%.2f tokens/pass)\n",MODE_PREFILL==5?"prompt-lookup":"no-draft",gen,1e3*SP_T,NP,SP_PASSES,SP_DRAFTED,SP_ACCEPTED,(double)gen/SP_PASSES);
    printf("OUT"); for(int i=NP;i<SP_N;i++) printf(" %d",SP_CTX[i]); printf("\n"); return 0; }
  if(MODE_PREFILL==4){ printf("SERVE streams=%d pp=%d tg=%d | prompt phase %.1f ms = %.1f t/s | generation %.1f ms = %.1f t/s aggregate (%.2f t/s per stream)\n",NS,NPP,NTG,1e3*T_PP,NS*NPP/T_PP,1e3*T_TG,NS*NTG/T_TG,NTG/T_TG);
    printf("GEN PHASES per step:"); for(int k=0;k<8;k++) printf(" %s=%.1fms",PHN[k],1e3*(PH[k]-PH_TG[k])/NTG); printf("\n");
    for(int st=0;st<NS&&st<3;st++){ printf("stream %d:",st); for(int g=0;g<16;g++) printf(" %d",SV_OUT[st][g]); printf("\n"); } return 0; }
  if(MODE_PREFILL>=2){ printf("FINAL PPL (%s): %.4f over %ld tokens, %d chunks of 512, %.1f s\n",MODE_PREFILL==2?"asm-engine AMX batched path":"asm-engine exact path (batch-1 kernels)",exp(NLL_SUM/NLL_N),NLL_N,NCHUNK,T_PROMPT); return 0; }
  printf("TOKENS"); for(int g=0;g<NGEN;g++)printf(" %d",OUTTOK[g]); printf("\n");
  if(MODE_PREFILL){ printf("PHASES:"); for(int k=0;k<8;k++) printf(" %s=%.0fms",PHN[k],1e3*PH[k]); printf("\n"); printf("packed weights in %.2f s | ",T_PACK); }
  printf("prompt %d tokens in %.1f ms = %.1f t/s (%s) | generated %d tokens in %.1f ms = %.2f t/s\n",NP,1e3*T_PROMPT,NP/T_PROMPT,MODE_PREFILL?"AMX batched prefill":"one token at a time",NGEN-1,1e3*T_GEN,(NGEN-1)/T_GEN);
  return 0; }
