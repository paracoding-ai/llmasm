// llmasm engine v0: Llama-architecture forward pass in C glue around the assembly matvec kernels.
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
void q4k_matvec(const uint8_t*,const int8_t*,const int16_t*,const float*,float*,long,long);
void q6k_matvec(const uint8_t*,const int8_t*,const int16_t*,const float*,float*,long,long);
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
typedef struct{ long rows,nb,off; int type; uint8_t*base; }mat;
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
static void rope(float*v,int nheads,int pos){ for(int h=0;h<nheads;h++) for(int i=0;i<HD/2;i++){ float th=pos*powf(BASE,-2.f*i/HD)/ropef[i]; float c=cosf(th),s=sinf(th);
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
// ---------------- driver
static int PROMPT[512],NP,NGEN,OUTTOK[1024]; static double T_PROMPT,T_GEN;
static void* run(void*p){ int tid=(int)(long)p; cpu_set_t s;CPU_ZERO(&s);CPU_SET(tid,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  double t0=now(); int tok=0;
  for(int i=0;i<NP;i++){ forward(PROMPT[i],i,tid,i==NP-1); }
  if(tid==0){ T_PROMPT=now()-t0; } barrier(); t0=now();
  for(int g=0;g<NGEN;g++){ if(tid==0){ int best=0; for(int i=1;i<VOCAB;i++) if(LOGITS[i]>LOGITS[best])best=i; OUTTOK[g]=best; } barrier(); tok=OUTTOK[g];
    if(g<NGEN-1) forward(tok,NP+g,tid,1); }
  if(tid==0) T_GEN=now()-t0; return 0; }
int main(int c,char**v){ setvbuf(stdout,0,_IONBF,0); NT=atoi(v[1]); NGEN=atoi(v[2]); for(int i=3;i<c;i++) PROMPT[NP++]=atoi(v[i]);
  long n4,n6,nf,nt; uint8_t*W4=slurp("/root/asm/w4.bin",&n4),*W6=slurp("/root/asm/w6.bin",&n6); float*F=(float*)slurp("/root/asm/f32.bin",&nf); TE=slurp("/root/asm/te.bin",&nt);
  char nm[96]; for(int l=0;l<NL;l++){
    #define B(arr,suf) sprintf(nm,"blk.%d." suf ".weight",l); bind(nm,&arr[l]); arr[l].base=arr[l].type==4?W4:W6;
    B(Wq,"attn_q") B(Wk,"attn_k") B(Wv,"attn_v") B(Wo,"attn_output") B(Wg,"ffn_gate") B(Wu,"ffn_up") B(Wd,"ffn_down")
    sprintf(nm,"blk.%d.attn_norm.weight",l); anorm[l]=f32(nm,F); sprintf(nm,"blk.%d.ffn_norm.weight",l); fnorm[l]=f32(nm,F); }
  bind("output.weight",&Wout); Wout.base=Wout.type==4?W4:W6; onorm=f32("output_norm.weight",F); ropef=f32("rope_freqs.weight",F);
  KC=calloc((long)NL*MAXP*NKV*HD,4); VC=calloc((long)NL*MAXP*NKV*HD,4);
  pthread_t th[64]; for(long t=1;t<NT;t++)pthread_create(&th[t],0,run,(void*)t); run(0); for(long t=1;t<NT;t++)pthread_join(th[t],0);
  printf("TOKENS"); for(int g=0;g<NGEN;g++)printf(" %d",OUTTOK[g]); printf("\n");
  printf("prompt %d tokens in %.1f ms (%.1f t/s, one token at a time) | generated %d tokens in %.1f ms = %.2f t/s\n",NP,1e3*T_PROMPT,NP/T_PROMPT,NGEN-1,1e3*T_GEN,(NGEN-1)/T_GEN);
  return 0; }
