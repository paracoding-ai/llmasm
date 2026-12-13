// harness: correctness vs exact double reference, then batched throughput over all 192 Q4_K matrices.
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
#include <sys/syscall.h>
#include <unistd.h>
#include <time.h>
void amx_init_thread(void);
void amx_q4k_gemm(const uint8_t*W,long nb,long r0,long r1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy);
void q4k_matvec(const uint8_t*,const int8_t*,const int16_t*,const float*,float*,long,long);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float v; if(e==0) v=ldexpf((float)m,-24); else if(e==31) v=INFINITY; else v=ldexpf((float)(m|1024),(int)e-25); return s?-v:v; }
typedef struct{char name[96];long rows,nb,off;}tens; static tens TS[512]; static int NT; static uint8_t*W; static long TOT;
#define K 4096
#define NB 16
static int B,NJ; static int8_t *XQ; static float *SX, *SXT; static int8_t *XV; static float *Y;
static void make_acts(){ XQ=malloc((long)B*K); SX=malloc(4L*B*NB); SXT=malloc(4L*B*NB); XV=aligned_alloc(64,(long)B*K); srand(3);
  for(int t=0;t<B;t++) for(int b=0;b<NB;b++){ float x[256],am=0; for(int i=0;i<256;i++){ float u=(rand()+1.f)/(RAND_MAX+2.f),w=(rand()+1.f)/(RAND_MAX+2.f); x[i]=sqrtf(-2*logf(u))*cosf(6.2831853f*w); if(fabsf(x[i])>am)am=fabsf(x[i]); }
    float d=am/127.f; SX[t*NB+b]=d; SXT[b*B+t]=d; for(int i=0;i<256;i++){ int q=(int)lrintf(x[i]/d); XQ[(long)t*K+b*256+i]=q>127?127:q<-127?-127:q; } }
  for(int sb=0;sb<NB;sb++) for(int c=0;c<4;c++) for(int j=0;j<NJ;j++) for(int r=0;r<16;r++) for(int t=0;t<16;t++) for(int e=0;e<4;e++)
    XV[(((long)(sb*4+c)*NJ+j)*1024)+r*64+t*4+e]=XQ[(long)(j*16+t)*K+sb*256+c*64+r*4+e]; }
static double refdot(const uint8_t*row,int t){ double y=0; for(int b=0;b<NB;b++){ const uint8_t*blk=row+b*144; float d=h2f(*(uint16_t*)blk),dm=h2f(*(uint16_t*)(blk+2)); const uint8_t*s=blk+4,*qs=blk+16; int sc[8],m[8];
  for(int j=0;j<8;j++){ if(j<4){sc[j]=s[j]&63;m[j]=s[j+4]&63;} else {sc[j]=(s[j+4]&0xF)|((s[j-4]>>6)<<4); m[j]=(s[j+4]>>4)|((s[j]>>6)<<4);} }
  for(int c=0;c<4;c++) for(int i=0;i<32;i++){ int lo=qs[32*c+i]&15,hi=qs[32*c+i]>>4; const int8_t*x=XQ+(long)t*K+b*256+64*c;
    y+=(double)SX[t*NB+b]*(((double)d*sc[2*c]*lo-(double)dm*m[2*c])*x[i]+((double)d*sc[2*c+1]*hi-(double)dm*m[2*c+1])*x[32+i]); } } return y; }
static int NTHR; static atomic_int bc,bg; static int PASSES=6;
static void barrier(){ int g=atomic_load(&bg); if(atomic_fetch_add(&bc,1)==NTHR-1){atomic_store(&bc,0);atomic_fetch_add(&bg,1);} else while(atomic_load(&bg)==g) __builtin_ia32_pause(); }
static void* worker(void*p){ long t=(long)p; cpu_set_t s;CPU_ZERO(&s);CPU_SET(t,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s); amx_init_thread();
  for(int k=0;k<PASSES;k++) for(int i=0;i<NT;i++){ long G=TS[i].rows/16; long g0=G*t/NTHR*16, g1=G*(t+1)/NTHR*16; amx_q4k_gemm(W+TS[i].off,TS[i].nb,g0,g1,XV,SXT,NJ,Y,14336); barrier(); } return 0; }
int main(int c,char**v){ setvbuf(stdout,0,_IONBF,0); NTHR=atoi(v[1]); B=atoi(v[2]); NJ=B/16;
  if(syscall(SYS_arch_prctl,0x1023,18)){printf("no AMX permission\n");return 1;}
  FILE*f=fopen("/root/asm/w4.idx","r"); while(fscanf(f,"%95s %ld %ld %ld",TS[NT].name,&TS[NT].rows,&TS[NT].nb,&TS[NT].off)==4){TOT=TS[NT].off+TS[NT].rows*TS[NT].nb*144;NT++;} fclose(f);
  W=mmap(0,TOT,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(W,TOT,MADV_HUGEPAGE); f=fopen("/root/asm/w4.bin","rb"); if(fread(W,1,TOT,f)!=(size_t)TOT)return 2; fclose(f);
  make_acts(); Y=aligned_alloc(64,4L*B*14336); amx_init_thread();
  int pick[2]={0,NT-1}; for(int p=0;p<2;p++){ tens*T=&TS[pick[p]]; amx_q4k_gemm(W+T->off,T->nb,0,T->rows,XV,SXT,NJ,Y,14336); double num=0,den=0; int tt[3]={0,B/2,B-1};
    for(int q=0;q<3;q++) for(long r=0;r<T->rows;r++){ double ref=refdot(W+T->off+r*T->nb*144,tt[q]); double e=Y[(long)tt[q]*14336+r]-ref; num+=e*e; den+=ref*ref; }
    printf("check %-26s B=%d rel_rms_err vs exact Q4_K = %.3f%%\n",T->name,B,100*sqrt(num/den)); }
  pthread_t th[64]; atomic_store(&bc,0); double t0=now(); for(long t=0;t<NTHR;t++)pthread_create(&th[t],0,worker,(void*)t); for(long t=0;t<NTHR;t++)pthread_join(th[t],0); double dt=(now()-t0)/PASSES;
  printf("AMX B=%-3d threads=%d  192 Q4_K matrices (%.3f GB) per pass: %.2f ms  -> %.1f GB/s weights, %.0f token-matvecs/s (batch-1 asm kernel: 30.16 ms/token = 33 /s)  speedup x%.1f\n",
    B,NTHR,TOT/1e9,1e3*dt,TOT/1e9/dt,B/dt,B*30.16e-3/dt);
  return 0; }
