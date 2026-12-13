// harness for kernel 4: pack every Q4_K matrix to AMX tile order, verify vs exact Q4_K, then batched throughput.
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
#include <time.h>
void amx_init_thread(void);
void amx_pack_q4k(const uint8_t*W,long nb,long g0,long g1,int8_t*Wt,float*sw);
void amx_i8_gemm22(const int8_t*Wt,const float*sw,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc);
void amx_q4k_gemm22(const uint8_t*W,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc);
void q4k_dec_group(const uint8_t*blk0,long row_stride,int8_t*out,float*sw);
float q4k_decode_row_i8(const uint8_t*blk,int8_t*a0);
static int KMODE=4; extern int AMX_ABL;
void q4k_precompute(const uint8_t*W,long nb,long r0,long r1,int16_t*cst,float*sw);
void q4k_dec_group_pc(const uint8_t*blk0,long row_stride,const int16_t*cst0,long cst_row_stride,int8_t*out);
void amx_q4k_gemm12pc_tm(const uint8_t*W,const int16_t*cst,const float*swall,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid);
void q4p_build(const uint8_t*W,const int16_t*cst,const float*sw,long nb,long g0,long g1,uint8_t*P);
void amx_q4p_gemm14_tm(const uint8_t*P,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid);
void amx_q4k_gemm12_tm(const uint8_t*W,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid);
void amx_i8_gemm11_tm(const int8_t*Wt,const float*sw,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid);
extern int AMX_PFL, AMX_PFH;
long amx_panel_rb(long nb,long P,int nthreads);
void amx_panelize(const int8_t*Wt,long nb,long P,long rb,int8_t*Wp,long b0,long b1);
void amx_i8_gemm10_tm(const int8_t*Wp,const float*sw,long nb,long P,long rb,long b0,long b1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid);
void amx_i8_gemm9_tm(const int8_t*Wt,const float*sw,long nb,long g0,long g1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid);
extern int AMX_RBCAP, AMX_RB9;
void amx_i8_gemm8_tm(const int8_t*Wt,const float*sw,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid);
void amx_i8_gemm7_tm(const int8_t*Wt,const float*sw,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid);
void amx_i8_gemm6_tm(const int8_t*Wt,const float*sw,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid);
void amx_i8_gemm(const int8_t*Wt,const float*sw,long nb,long g0,long g1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static float h2f(uint16_t h){ uint32_t s=(h>>15)&1,e=(h>>10)&31,m=h&1023; float v; if(e==0) v=ldexpf((float)m,-24); else if(e==31) v=INFINITY; else v=ldexpf((float)(m|1024),(int)e-25); return s?-v:v; }
typedef struct{char name[96];long rows,nb,off; int8_t*Wt; float*sw; int8_t*Wp; long rb; int16_t*cst; float*swp; uint8_t*q4p;}tens; static tens TS[512]; static int NT; static uint8_t*W; static long TOT,TOT8;
typedef struct{ long K,NB; int8_t*xq; float*sx,*sxt; int8_t*xv; } act_t; static act_t A[2];   // [0] K=4096, [1] K=14336
static int B,NJ,MAXB=512; static float*Y;
static void make_act(act_t*a,long K){ a->K=K; a->NB=K/256; a->xq=malloc((long)MAXB*K); a->sx=malloc(4L*MAXB*a->NB); a->sxt=malloc(4L*MAXB*a->NB); a->xv=aligned_alloc(64,(long)MAXB*K); srand(3+K);
  for(int t=0;t<MAXB;t++) for(long b=0;b<a->NB;b++){ float x[256],am=0; for(int i=0;i<256;i++){ float u=(rand()+1.f)/(RAND_MAX+2.f),w=(rand()+1.f)/(RAND_MAX+2.f); x[i]=sqrtf(-2*logf(u))*cosf(6.2831853f*w); if(fabsf(x[i])>am)am=fabsf(x[i]); }
    float d=am/127.f; a->sx[t*a->NB+b]=d; for(int i=0;i<256;i++){ int q=(int)lrintf(x[i]/d); a->xq[(long)t*K+b*256+i]=q>127?127:q<-127?-127:q; } } }
static void lay_act(act_t*a){ for(long b=0;b<a->NB;b++) for(int t=0;t<B;t++) a->sxt[b*B+t]=a->sx[t*a->NB+b];
  for(long sb=0;sb<a->NB;sb++) for(int c=0;c<4;c++) for(int j=0;j<NJ;j++) for(int r=0;r<16;r++) for(int t=0;t<16;t++) for(int e=0;e<4;e++)
    a->xv[(((sb*4+c)*NJ+j)*1024)+r*64+t*4+e]=a->xq[(long)(j*16+t)*a->K+sb*256+c*64+r*4+e]; }
static double refdot(const uint8_t*row,long nb,act_t*a,int t){ double y=0; for(int b=0;b<nb;b++){ const uint8_t*blk=row+b*144; float d=h2f(*(uint16_t*)blk),dm=h2f(*(uint16_t*)(blk+2)); const uint8_t*s=blk+4,*qs=blk+16; int sc[8],m[8];
  for(int j=0;j<8;j++){ if(j<4){sc[j]=s[j]&63;m[j]=s[j+4]&63;} else {sc[j]=(s[j+4]&0xF)|((s[j-4]>>6)<<4); m[j]=(s[j+4]>>4)|((s[j]>>6)<<4);} }
  for(int c=0;c<4;c++) for(int i=0;i<32;i++){ int lo=qs[32*c+i]&15,hi=qs[32*c+i]>>4; const int8_t*x=a->xq+(long)t*a->K+b*256+64*c;
    y+=(double)a->sx[t*a->NB+b]*(((double)d*sc[2*c]*lo-(double)dm*m[2*c])*x[i]+((double)d*sc[2*c+1]*hi-(double)dm*m[2*c+1])*x[32+i]); } } return y; }
static int NTHR,PHASE,PASSES=4; static atomic_int bc,bg;
static void barrier(){ int g=atomic_load(&bg); if(atomic_fetch_add(&bc,1)==NTHR-1){atomic_store(&bc,0);atomic_fetch_add(&bg,1);} else while(atomic_load(&bg)==g) __builtin_ia32_pause(); }
static void* worker(void*p){ long t=(long)p; cpu_set_t s;CPU_ZERO(&s);CPU_SET(t,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s); amx_init_thread();
  float*acc=aligned_alloc(64,4L*8*32*MAXB);
  if(PHASE==0){ for(int i=0;i<NT;i++){ long G=TS[i].rows/16; amx_pack_q4k(W+TS[i].off,TS[i].nb,G*t/NTHR,G*(t+1)/NTHR,TS[i].Wt,TS[i].sw); } return 0; }
  if(PHASE==3){ for(int i=0;i<NT;i++){ long R=TS[i].rows; q4k_precompute(W+TS[i].off,TS[i].nb,R*t/NTHR,R*(t+1)/NTHR,TS[i].cst,TS[i].swp); } return 0; }
  if(PHASE==4){ for(int i=0;i<NT;i++){ long G=TS[i].rows/16; q4p_build(W+TS[i].off,TS[i].cst,TS[i].swp,TS[i].nb,G*t/NTHR,G*(t+1)/NTHR,TS[i].q4p); } return 0; }
  if(PHASE==2){ for(int i=0;i<NT;i++){ long P=TS[i].rows/32, nbk=(P+TS[i].rb-1)/TS[i].rb; amx_panelize(TS[i].Wt,TS[i].nb,P,TS[i].rb,TS[i].Wp,nbk*t/NTHR,nbk*(t+1)/NTHR); } return 0; }
  const char*flt=getenv("AMXF");
  for(int k=0;k<PASSES;k++) for(int i=0;i<NT;i++){ if(flt && !strstr(TS[i].name,flt)) continue; long G=TS[i].rows/16; act_t*a=&A[TS[i].nb==56];
    long P=G/2; if(KMODE==14) amx_q4p_gemm14_tm(TS[i].q4p,TS[i].nb,P*t/NTHR,P*(t+1)/NTHR,a->xv,a->sxt,NJ,Y,TS[i].rows,acc,B); else if(KMODE==13) amx_q4k_gemm12pc_tm(W+TS[i].off,TS[i].cst,TS[i].swp,TS[i].nb,P*t/NTHR,P*(t+1)/NTHR,a->xv,a->sxt,NJ,Y,TS[i].rows,acc,B); else if(KMODE==12) amx_q4k_gemm12_tm(W+TS[i].off,TS[i].nb,P*t/NTHR,P*(t+1)/NTHR,a->xv,a->sxt,NJ,Y,TS[i].rows,acc,B); else if(KMODE==11) amx_i8_gemm11_tm(TS[i].Wt,TS[i].sw,TS[i].nb,P*t/NTHR,P*(t+1)/NTHR,a->xv,a->sxt,NJ,Y,TS[i].rows,acc,B); else if(KMODE==10){ long nbk=(P+TS[i].rb-1)/TS[i].rb; amx_i8_gemm10_tm(TS[i].Wp,TS[i].sw,TS[i].nb,P,TS[i].rb,nbk*t/NTHR,nbk*(t+1)/NTHR,a->xv,a->sxt,NJ,Y,TS[i].rows,acc,B); } else if(KMODE==9) amx_i8_gemm9_tm(TS[i].Wt,TS[i].sw,TS[i].nb,G*t/NTHR,G*(t+1)/NTHR,a->xv,a->sxt,NJ,Y,TS[i].rows,acc,B); else if(KMODE==8) amx_i8_gemm8_tm(TS[i].Wt,TS[i].sw,TS[i].nb,P*t/NTHR,P*(t+1)/NTHR,a->xv,a->sxt,NJ,Y,TS[i].rows,acc,B); else if(KMODE==7) amx_i8_gemm7_tm(TS[i].Wt,TS[i].sw,TS[i].nb,P*t/NTHR,P*(t+1)/NTHR,a->xv,a->sxt,NJ,Y,TS[i].rows,acc,B); else if(KMODE==6) amx_i8_gemm6_tm(TS[i].Wt,TS[i].sw,TS[i].nb,P*t/NTHR,P*(t+1)/NTHR,a->xv,a->sxt,NJ,Y,TS[i].rows,acc,B); else if(KMODE==4) amx_i8_gemm22(TS[i].Wt,TS[i].sw,TS[i].nb,P*t/NTHR,P*(t+1)/NTHR,a->xv,a->sxt,NJ,Y,B,acc); else amx_q4k_gemm22(W+TS[i].off,TS[i].nb,P*t/NTHR,P*(t+1)/NTHR,a->xv,a->sxt,NJ,Y,B,acc); barrier(); } return 0; }
static void run(int phase){ PHASE=phase; pthread_t th[64]; atomic_store(&bc,0); for(long t=0;t<NTHR;t++)pthread_create(&th[t],0,worker,(void*)t); for(long t=0;t<NTHR;t++)pthread_join(th[t],0); }
#include <unistd.h>
int main(int c,char**v){ setvbuf(stdout,0,_IONBF,0); NTHR=atoi(v[1]); if(syscall(SYS_arch_prctl,0x1023,18)){printf("no AMX\n");return 1;}
  FILE*f=fopen("/root/asm/w4.idx","r"); while(fscanf(f,"%95s %ld %ld %ld",TS[NT].name,&TS[NT].rows,&TS[NT].nb,&TS[NT].off)==4){TOT=TS[NT].off+TS[NT].rows*TS[NT].nb*144;NT++;} fclose(f);
  W=mmap(0,TOT,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); f=fopen("/root/asm/w4.bin","rb"); if(fread(W,1,TOT,f)!=(size_t)TOT)return 2; fclose(f);
  for(int i=0;i<NT;i++){ long n8=TS[i].rows*TS[i].nb*256; TS[i].Wt=mmap(0,n8,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(TS[i].Wt,n8,MADV_HUGEPAGE); TS[i].sw=malloc(4L*TS[i].rows*TS[i].nb); TOT8+=n8+4L*TS[i].rows*TS[i].nb; }
  for(int i=0;i<NT;i++){ long n8=TS[i].rows*TS[i].nb*256; TS[i].Wp=mmap(0,n8,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(TS[i].Wp,n8,MADV_HUGEPAGE); TS[i].rb=amx_panel_rb(TS[i].nb,TS[i].rows/32,NTHR); }
  for(int i=0;i<NT;i++){ TS[i].cst=aligned_alloc(64,32L*TS[i].rows*TS[i].nb); TS[i].swp=malloc(4L*TS[i].rows*TS[i].nb); }
  long q4pb=0; for(int i=0;i<NT;i++){ long n=(TS[i].rows/16)*TS[i].nb*2624L; TS[i].q4p=mmap(0,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); madvise(TS[i].q4p,n,MADV_HUGEPAGE); q4pb+=n; }
  double t0=now(); run(0); run(2); run(3); run(4); printf("Q4P panels: %.3f GB\n",q4pb/1e9); printf("packed %d matrices to AMX tile order: %.3f GB (from %.3f GB Q4_K) in %.2f s\n",NT,TOT8/1e9,TOT/1e9,now()-t0);
  make_act(&A[0],4096); make_act(&A[1],14336); Y=aligned_alloc(64,4L*MAXB*14336); amx_init_thread(); float*acc=aligned_alloc(64,4L*32*MAXB);
  if(c>3){ B=atoi(v[2]); NJ=B/16; KMODE=atoi(v[3]); if(c>5) AMX_ABL=atoi(v[5]); if(c>6){ AMX_RBCAP=atoi(v[6]); AMX_RB9=atoi(v[6]); } if(getenv("PFL")) AMX_PFL=atoi(getenv("PFL")); if(getenv("PFH")) AMX_PFH=atoi(getenv("PFH")); lay_act(&A[0]); lay_act(&A[1]);
    if(KMODE>=6){ float*acc6=aligned_alloc(64,4L*8*32*MAXB); int pick[2]={0,NT-1}; for(int p=0;p<2;p++){ tens*T=&TS[pick[p]]; act_t*a=&A[T->nb==56];
        if(KMODE==14) amx_q4p_gemm14_tm(T->q4p,T->nb,0,T->rows/32,a->xv,a->sxt,NJ,Y,T->rows,acc6,B); else if(KMODE==13) amx_q4k_gemm12pc_tm(W+T->off,T->cst,T->swp,T->nb,0,T->rows/32,a->xv,a->sxt,NJ,Y,T->rows,acc6,B); else if(KMODE==12) amx_q4k_gemm12_tm(W+T->off,T->nb,0,T->rows/32,a->xv,a->sxt,NJ,Y,T->rows,acc6,B); else if(KMODE==11) amx_i8_gemm11_tm(T->Wt,T->sw,T->nb,0,T->rows/32,a->xv,a->sxt,NJ,Y,T->rows,acc6,B); else if(KMODE==10){ long P=T->rows/32; amx_i8_gemm10_tm(T->Wp,T->sw,T->nb,P,T->rb,0,(P+T->rb-1)/T->rb,a->xv,a->sxt,NJ,Y,T->rows,acc6,B); } else if(KMODE==9) amx_i8_gemm9_tm(T->Wt,T->sw,T->nb,0,T->rows/16,a->xv,a->sxt,NJ,Y,T->rows,acc6,B); else if(KMODE==8) amx_i8_gemm8_tm(T->Wt,T->sw,T->nb,0,T->rows/32,a->xv,a->sxt,NJ,Y,T->rows,acc6,B); else if(KMODE==7) amx_i8_gemm7_tm(T->Wt,T->sw,T->nb,0,T->rows/32,a->xv,a->sxt,NJ,Y,T->rows,acc6,B); else amx_i8_gemm6_tm(T->Wt,T->sw,T->nb,0,T->rows/32,a->xv,a->sxt,NJ,Y,T->rows,acc6,B); double num=0,den=0; int tt[3]={0,B/2,B-1};
        for(int q=0;q<3;q++) for(long r=0;r<T->rows;r++){ double ref=refdot(W+T->off+r*T->nb*144,T->nb,a,tt[q]); double e=Y[(long)tt[q]*T->rows+r]-ref; num+=e*e; den+=ref*ref; }
        printf("check k%d %-26s rel_rms_err vs exact Q4_K = %.3f%%\n",KMODE,T->name,100*sqrt(num/den)); } } PASSES=atoi(v[4]); t0=now(); run(1); double dt=(now()-t0)/PASSES;
    { const char*f=getenv("AMXF"); double ops=0; for(int i=0;i<NT;i++) if(!f||strstr(TS[i].name,f)) ops+=2.0*TS[i].rows*TS[i].nb*256*B; printf("  filter=%s: %.2f TOPS = %.0f%% of 38.9\n",f?f:"all",ops/dt/1e12,100*ops/dt/1e12/38.9); }
    printf("ABL=%d ONE k%d B=%d per pass %.2f ms -> %.0f token-passes/s\n",AMX_ABL,KMODE,B,1e3*dt,B/dt); return 0; }
  { // decoder speed, single thread: C (kernel 3) vs assembly, every 256-block of one big matrix
    tens*T=&TS[NT-1]; long blocks=T->rows*T->nb; int8_t*o=aligned_alloc(64,4096); float sw[16]; double t1=now();
    for(int rep=0;rep<3;rep++) for(long r=0;r<T->rows;r++) for(long sb=0;sb<T->nb;sb++) sw[0]+=q4k_decode_row_i8(W+T->off+(r*T->nb+sb)*144,o);
    double tc=(now()-t1)/3; t1=now();
    for(int rep=0;rep<3;rep++) for(long r=0;r<T->rows;r+=16) for(long sb=0;sb<T->nb;sb++) q4k_dec_group(W+T->off+(r*T->nb+sb)*144,T->nb*144,o,sw);
    double ta=(now()-t1)/3; t1=now();
    for(int rep=0;rep<3;rep++) for(long r=0;r<T->rows;r+=16) for(long sb=0;sb<T->nb;sb++) q4k_dec_group_pc(W+T->off+(r*T->nb+sb)*144,T->nb*144,T->cst+(r*T->nb+sb)*16,T->nb*32,o);
    double tp=(now()-t1)/3; printf("decoder with precomputed constants: %.1f ns/block (x%.2f vs asm)\n",1e9*tp/blocks,ta/tp);
    printf("decoder, 1 thread, %ld blocks: C %.1f ns/block, asm %.1f ns/block (x%.1f) -> asm %.1f GB/s of Q4_K per core-thread\n",blocks,1e9*tc/blocks,1e9*ta/blocks,tc/ta,blocks*144/1e9/ta); }
  int Bs[5]={32,64,128,256,512};
  for(int bi=0;bi<5;bi++){ B=Bs[bi]; NJ=B/16; lay_act(&A[0]); lay_act(&A[1]);
    if(bi==0){ int pick[2]={0,NT-1}; for(int p=0;p<2;p++){ tens*T=&TS[pick[p]]; act_t*a=&A[T->nb==56]; amx_i8_gemm22(T->Wt,T->sw,T->nb,0,T->rows/32,a->xv,a->sxt,NJ,Y,B,acc);
      double num=0,den=0; int tt[3]={0,B/2,B-1}; for(int q=0;q<3;q++) for(long r=0;r<T->rows;r++){ double ref=refdot(W+T->off+r*T->nb*144,T->nb,a,tt[q]); double e=Y[(long)r*B+tt[q]]-ref; num+=e*e; den+=ref*ref; }
      printf("check k4 %-26s rel_rms_err vs exact Q4_K = %.3f%%\n",T->name,100*sqrt(num/den));
      amx_q4k_gemm22(W+T->off,T->nb,0,T->rows/32,a->xv,a->sxt,NJ,Y,B,acc); num=0;den=0;
      for(int q=0;q<3;q++) for(long r=0;r<T->rows;r++){ double ref=refdot(W+T->off+r*T->nb*144,T->nb,a,tt[q]); double e=Y[(long)r*B+tt[q]]-ref; num+=e*e; den+=ref*ref; }
      printf("check k5 %-26s rel_rms_err vs exact Q4_K = %.3f%%\n",T->name,100*sqrt(num/den)); } }
    for(KMODE=4;KMODE<=5;KMODE++){ t0=now(); run(1); double dt=(now()-t0)/PASSES;
      printf("T=%d %s B=%-4d per pass %8.2f ms  -> %7.0f token-passes/s  x%.1f vs batch-1\n",NTHR,KMODE==4?"k4 int8-packed  ":"k5 asm-decode q4",B,1e3*dt,B/dt,B*30.16e-3/dt); } }
  return 0; }
