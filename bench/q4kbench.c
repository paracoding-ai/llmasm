// llmasm: correctness + bandwidth harness for q4k_matvec (assembly) over every Q4_K tensor of the model.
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
extern long pf_dist; void q4k_matvec(const uint8_t*W,const int8_t*xp,const int16_t*bs,const float*dx,float*y,long nrows,long nb);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float v;
  if(e==0) v=ldexpf((float)m,-24); else if(e==31) v=INFINITY; else v=ldexpf((float)(m|1024),(int)e-25); return s?-v:v; }
typedef struct{char name[96];long rows,nb,off;}tens;
static tens TS[1024]; static int NT; static uint8_t*W;
static int8_t xp[56*256] __attribute__((aligned(64))); static int16_t bs[56*8] __attribute__((aligned(64))); static float dx[56]; static int8_t xq[56*256];
static void quantize(const float*x,long nb){ for(long b=0;b<nb;b++){ float am=0; for(int i=0;i<256;i++){float a=fabsf(x[b*256+i]); if(a>am)am=a;}
  float d=am/127.f, id=d?1.f/d:0; dx[b]=d; for(int i=0;i<256;i++){int q=(int)lrintf(x[b*256+i]*id); if(q>127)q=127; if(q<-127)q=-127; xq[b*256+i]=q;}
  for(int k=0;k<8;k++){int s=0;for(int i=0;i<32;i++)s+=xq[b*256+32*k+i]; bs[b*8+k]=s;}
  int8_t*o=xp+b*256,*q=xq+b*256; memcpy(o,q,32);memcpy(o+32,q+64,32);memcpy(o+64,q+32,32);memcpy(o+96,q+96,32);
  memcpy(o+128,q+128,32);memcpy(o+160,q+192,32);memcpy(o+192,q+160,32);memcpy(o+224,q+224,32);}}
static double ref_row(const uint8_t*blk,long nb){ double y=0; for(long b=0;b<nb;b++,blk+=144){
  float d=h2f(*(uint16_t*)blk), dm=h2f(*(uint16_t*)(blk+2)); const uint8_t*s=blk+4,*qs=blk+16; int sc[8],m[8];
  for(int j=0;j<8;j++){ if(j<4){sc[j]=s[j]&63;m[j]=s[j+4]&63;} else {sc[j]=(s[j+4]&0xF)|((s[j-4]>>6)<<4); m[j]=(s[j+4]>>4)|((s[j]>>6)<<4);} }
  for(int c=0;c<4;c++) for(int i=0;i<32;i++){ int lo=qs[32*c+i]&15, hi=qs[32*c+i]>>4; int k0=2*c,k1=2*c+1;
     y+=(double)dx[b]*((double)d*sc[k0]*lo-(double)dm*m[k0])*xq[b*256+64*c+i];
     y+=(double)dx[b]*((double)d*sc[k1]*hi-(double)dm*m[k1])*xq[b*256+64*c+32+i]; } } return y; }
// ---- threads with a spin barrier (one sync per matrix, like a real engine)
static int NTHR; static atomic_int bar_cnt; static atomic_int bar_gen; static float*Y;
static void barrier(){ int g=atomic_load(&bar_gen); if(atomic_fetch_add(&bar_cnt,1)==NTHR-1){atomic_store(&bar_cnt,0);atomic_fetch_add(&bar_gen,1);} else while(atomic_load(&bar_gen)==g) __builtin_ia32_pause(); }
static int TOKENS=12;
static void*worker(void*a){ long t=(long)a; cpu_set_t s;CPU_ZERO(&s);CPU_SET(NTHR<=8?2*t:t,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  for(int k=0;k<TOKENS;k++){ for(int i=0;i<NT;i++){ long r0=TS[i].rows*t/NTHR, r1=TS[i].rows*(t+1)/NTHR;
      q4k_matvec(W+TS[i].off+r0*TS[i].nb*144,xp,bs,dx,Y+r0,r1-r0,TS[i].nb); barrier(); } barrier(); } return 0; }
int main(int c,char**v){ setvbuf(stdout,0,_IONBF,0); NTHR=atoi(v[1]); if(c>2) pf_dist=atol(v[2]);
  FILE*f=fopen("/root/asm/q4k.idx","r"); long tot=0; long base=-1; while(fscanf(f,"%95s %ld %ld %ld",TS[NT].name,&TS[NT].rows,&TS[NT].nb,&TS[NT].off)==4){ if(!strncmp(TS[NT].name,"token_embd",10)){base=TS[NT].off+TS[NT].rows*TS[NT].nb*144; continue;} tot=TS[NT].off+TS[NT].rows*TS[NT].nb*144;NT++;} fclose(f);
  // token_embd is a lookup (one row per token), not a matvec: exclude it from the per-token stream
  long skip=(base>0?base:0); for(int i=0;i<NT;i++)TS[i].off-=skip; tot-=skip;
  W=mmap(0,tot,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(W,tot,MADV_HUGEPAGE);
  f=fopen("/root/asm/q4k.bin","rb"); fseek(f,skip,SEEK_SET); size_t got=fread(W,1,tot,f); fclose(f); if((long)got!=tot){printf("short read\n");return 1;}
  // all Q4_K tensors in this model have 4096 columns (nb=16); one activation serves all
  float x[56*256]; srand(1); for(int i=0;i<56*256;i++){ float u=(rand()+1.f)/(RAND_MAX+2.f),w=(rand()+1.f)/(RAND_MAX+2.f); x[i]=sqrtf(-2*logf(u))*cosf(6.2831853f*w);} quantize(x,56);
  Y=aligned_alloc(64,4*14336*4);
  // ---- correctness: every row of three tensors vs double-precision reference
  double maxrel=0; long checked=0; int pick[3]={0,NT/2,NT-1};
  for(int p=0;p<3;p++){ tens*T=&TS[pick[p]]; q4k_matvec(W+T->off,xp,bs,dx,Y,T->rows,T->nb); double num=0,den=0;
    for(long r=0;r<T->rows;r++){ double ref=ref_row(W+T->off+r*T->nb*144,T->nb); num+=(Y[r]-ref)*(Y[r]-ref); den+=ref*ref; checked++; }
    double rel=sqrt(num/den); if(rel>maxrel)maxrel=rel; printf("check %-28s rows=%ld rel_rms_err=%.2e\n",T->name,T->rows,rel); }
  printf("correctness: %ld rows, worst relative RMS error %.2e -> %s\n",checked,maxrel,maxrel<1e-5?"PASS":"FAIL");
  // ---- bandwidth: every Q4_K matrix once per 'token', one barrier per matrix
  pthread_t th[64]; double t0=0; atomic_store(&bar_cnt,0);
  for(long t=0;t<NTHR;t++)pthread_create(&th[t],0,worker,(void*)t);
  // time from token 2 onward using the last thread's progress: simple: total time / tokens after warmup via join
  t0=now(); for(long t=0;t<NTHR;t++)pthread_join(th[t],0); double dt=now()-t0;
  printf("pf_dist=%ld threads=%d tensors=%d q4k_bytes=%.3f GB  time/token=%.2f ms  kernel_GBps=%.1f  barriers/token=%d\n",pf_dist,NTHR,NT,tot/1e9,1e3*dt/TOKENS,tot/1e9/(dt/TOKENS),NT+1);
  return 0; }
