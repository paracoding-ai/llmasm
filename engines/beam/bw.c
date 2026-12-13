#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <immintrin.h>
#include <sys/mman.h>
/* bw GB NT local: each thread reads its own slice; with local=1 thread t pinned to CPU list order and touches its own slice first (node-local) */
static long N; static char*buf; static int NT, LOCAL; static int cpus[1024], ncpu;
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static void pin(long t){ if(!LOCAL) return; cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[t%ncpu],&s); pthread_setaffinity_np(pthread_self(),sizeof s,&s); }
static void*touch(void*a){ long t=(long)a; pin(t); long b=N*t/NT,e=N*(t+1)/NT; memset(buf+b,1,e-b); return 0; }
static void*rd(void*a){long t=(long)a; pin(t); long b=N*t/NT,e=N*(t+1)/NT;b&=~4095L;e&=~4095L;__m512i acc=_mm512_setzero_si512();
 for(int r=0;r<3;r++)for(long i=b;i<e;i+=256){acc=_mm512_xor_si512(acc,_mm512_load_si512(buf+i));acc=_mm512_xor_si512(acc,_mm512_load_si512(buf+i+64));acc=_mm512_xor_si512(acc,_mm512_load_si512(buf+i+128));acc=_mm512_xor_si512(acc,_mm512_load_si512(buf+i+192));}
 return (void*)(long)_mm512_reduce_add_epi64(acc);}
int main(int c,char**v){N=atol(v[1])<<30;NT=atoi(v[2]);LOCAL=c>3?atoi(v[3]):0;
 /* cpu order: all NUMA nodes from sysfs */
 { int nn=0, lst[8][512], cnt[8]; for(int s=0;s<8;s++){ char p[96],b[8192]; snprintf(p,sizeof p,"/sys/devices/system/node/node%d/cpulist",s); FILE*f=fopen(p,"r"); if(!f) break;
     cnt[nn]=0; if(fgets(b,sizeof b,f)){ char*q=b; while(*q&&*q!='\n'){ int a=strtol(q,&q,10),bb=a; if(*q=='-'){q++;bb=strtol(q,&q,10);} for(int i=a;i<=bb&&cnt[nn]<512;i++) lst[nn][cnt[nn]++]=i; if(*q==',')q++; else break; } } fclose(f); if(cnt[nn]) nn++; }
   /* threads split evenly over all nodes, thread t of node s pinned to that node's t-th cpu */
   for(int t=0;t<NT;t++){ int s=t*nn/NT; int li=t-(s*NT+nn-1)/nn; if(li<0) li=0; cpus[t]=lst[s][li%cnt[s]]; } ncpu=nn?NT:0; }
 if(ncpu<1){ LOCAL=0; }
 buf=aligned_alloc(1<<21,N);madvise(buf,N,MADV_HUGEPAGE);
 pthread_t th[512]; for(long t=0;t<NT;t++)pthread_create(&th[t],0,touch,(void*)t);for(int t=0;t<NT;t++)pthread_join(th[t],0);
 double t0=now();for(long t=0;t<NT;t++)pthread_create(&th[t],0,rd,(void*)t);for(int t=0;t<NT;t++)pthread_join(th[t],0);
 double s=now()-t0;printf("read %ld GB x3, %d threads, %s: %.1f GB/s\n",N>>30,NT,LOCAL?"node-local pinned":"unpinned",3.0*N/s/1e9);return 0;}
