// llmasm: the whole per-token weight stream -- every Q4_K and Q6_K matrix -- through the assembly kernels.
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
typedef struct{char name[96];long rows,nb,off;int type;}tens;    // type 4 or 6
static tens TS[1024]; static int NT; static uint8_t *W4,*W6; static long B4,B6;
typedef struct{ int8_t xq[56*256], xp[56*256]; int16_t bs32[56*8], bs16[56*16]; float dx[56]; } act_t;
static act_t A[2] __attribute__((aligned(64)));   // [0]: 4096 columns, [1]: 14336 columns
static void quantize(act_t*a,const float*x,long nb){ for(long b=0;b<nb;b++){ float am=0; for(int i=0;i<256;i++){float v=fabsf(x[b*256+i]); if(v>am)am=v;}
  float d=am/127.f,id=d?1.f/d:0; a->dx[b]=d; int8_t*q=a->xq+b*256; for(int i=0;i<256;i++){int v=(int)lrintf(x[b*256+i]*id); q[i]=v>127?127:v<-127?-127:v;}
  for(int k=0;k<8;k++){int s=0;for(int i=0;i<32;i++)s+=q[32*k+i]; a->bs32[b*8+k]=s;}
  for(int k=0;k<16;k++){int s=0;for(int i=0;i<16;i++)s+=q[16*k+i]; a->bs16[b*16+k]=s;}
  int8_t*o=a->xp+b*256; memcpy(o,q,32);memcpy(o+32,q+64,32);memcpy(o+64,q+32,32);memcpy(o+96,q+96,32);
  memcpy(o+128,q+128,32);memcpy(o+160,q+192,32);memcpy(o+192,q+160,32);memcpy(o+224,q+224,32);}}
static double ref6(const uint8_t*blk,long nb,act_t*a){ double y=0; for(long b=0;b<nb;b++,blk+=210){ const uint8_t*ql=blk,*qh=blk+128; const int8_t*sc=(const int8_t*)(blk+192); float d=h2f(*(uint16_t*)(blk+208));
  for(int n=0;n<2;n++) for(int l=0;l<32;l++){ int is=l/16; const uint8_t*L=ql+64*n,*H=qh+32*n; const int8_t*S=sc+8*n; int base=b*256+128*n;
    int q1=((L[l]&15)|(((H[l]>>0)&3)<<4))-32, q2=((L[l+32]&15)|(((H[l]>>2)&3)<<4))-32, q3=((L[l]>>4)|(((H[l]>>4)&3)<<4))-32, q4=((L[l+32]>>4)|(((H[l]>>6)&3)<<4))-32;
    y+=(double)a->dx[b]*d*(S[is]*q1*(double)a->xq[base+l]+S[is+2]*q2*(double)a->xq[base+l+32]+S[is+4]*q3*(double)a->xq[base+l+64]+S[is+6]*q4*(double)a->xq[base+l+96]); } } return y; }
static void run(tens*T,long r0,long r1,float*Y){ act_t*a=&A[T->nb==56];
  if(T->type==4) q4k_matvec(W4+T->off+r0*T->nb*144,a->xp,a->bs32,a->dx,Y+r0,r1-r0,T->nb);
  else           q6k_matvec(W6+T->off+r0*T->nb*210,a->xq,a->bs16,a->dx,Y+r0,r1-r0,T->nb); }
static int NTHR,MODE,TOKENS=12; static atomic_int bc,bg; static float*Y;
static void barrier(){ int g=atomic_load(&bg); if(atomic_fetch_add(&bc,1)==NTHR-1){atomic_store(&bc,0);atomic_fetch_add(&bg,1);} else while(atomic_load(&bg)==g) __builtin_ia32_pause(); }
static void*worker(void*p){ long t=(long)p; cpu_set_t s;CPU_ZERO(&s);CPU_SET(t,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  for(int k=0;k<TOKENS;k++){ for(int i=0;i<NT;i++){ if(MODE && TS[i].type!=MODE) continue; long r0=TS[i].rows*t/NTHR,r1=TS[i].rows*(t+1)/NTHR; run(&TS[i],r0,r1,Y); barrier(); } } return 0; }
static long load(const char*nm,int type,uint8_t**W){ char p[64]; sprintf(p,"/root/asm/%s.idx",nm); FILE*f=fopen(p,"r"); long tot=0; tens t;
  while(fscanf(f,"%95s %ld %ld %ld",t.name,&t.rows,&t.nb,&t.off)==4){ t.type=type; TS[NT++]=t; tot=t.off+t.rows*t.nb*(type==4?144:210);} fclose(f);
  *W=mmap(0,tot,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(*W,tot,MADV_HUGEPAGE); sprintf(p,"/root/asm/%s.bin",nm); f=fopen(p,"rb"); if(fread(*W,1,tot,f)!=(size_t)tot) exit(2); fclose(f); return tot; }
int main(int c,char**v){ setvbuf(stdout,0,_IONBF,0); NTHR=atoi(v[1]);
  B4=load("w4",4,&W4); B6=load("w6",6,&W6);
  static float x[56*256]; srand(7); for(int i=0;i<56*256;i++){ float u=(rand()+1.f)/(RAND_MAX+2.f),w=(rand()+1.f)/(RAND_MAX+2.f); x[i]=sqrtf(-2*logf(u))*cosf(6.2831853f*w);}
  quantize(&A[0],x,16); quantize(&A[1],x,56); Y=aligned_alloc(64,4L*131072);
  // correctness for Q6_K: first, a middle, and the last Q6_K tensor (output.weight = lm_head)
  int idx6[64],n6=0; for(int i=0;i<NT;i++) if(TS[i].type==6) idx6[n6++]=i; int pick[3]={idx6[0],idx6[n6/2],idx6[n6-1]}; double worst=0; long rows=0;
  for(int p=0;p<3;p++){ tens*T=&TS[pick[p]]; run(T,0,T->rows,Y); double num=0,den=0; act_t*a=&A[T->nb==56];
    for(long r=0;r<T->rows;r++){ double ref=ref6(W6+T->off+r*T->nb*210,T->nb,a); num+=(Y[r]-ref)*(Y[r]-ref); den+=ref*ref; } rows+=T->rows;
    double rel=sqrt(num/den); if(rel>worst)worst=rel; printf("check %-24s %6ld x %5ld rel_rms_err=%.2e\n",T->name,T->rows,T->nb*256,rel); }
  printf("Q6_K correctness: %ld rows, worst %.2e -> %s\n",rows,worst,worst<1e-5?"PASS":"FAIL");
  int nq4=0,nq6=n6; for(int i=0;i<NT;i++) nq4+=TS[i].type==4;
  int modes[3]={4,6,0};
  for(int mi=0;mi<3;mi++){ int m=modes[mi]; MODE=m; pthread_t th[64]; atomic_store(&bc,0);
    double t0=now(); for(long t=0;t<NTHR;t++)pthread_create(&th[t],0,worker,(void*)t); for(long t=0;t<NTHR;t++)pthread_join(th[t],0); double dt=(now()-t0)/TOKENS;
    long bytes= m==4?B4: m==6?B6: B4+B6; int mats= m==4?nq4: m==6?nq6: nq4+nq6;
    printf("%-5s threads=%d matrices=%3d bytes=%.3f GB  ms/token=%6.2f  GB/s=%6.1f\n", m==4?"Q4_K":m==6?"Q6_K":"ALL",NTHR,mats,bytes/1e9,1e3*dt,bytes/1e9/dt); }
  return 0; }
