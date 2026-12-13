// hotcache.c -- can a "hot" block of weights stay in the CPU cache while the rest of the model streams past it?
// Each thread owns a slice of a HOT buffer and a slice of a large COLD buffer. Per round it reads its hot slice (timed),
// then reads COLD megabytes of never-repeating cold data (timed) -- the way a token reads one favourite expert and then
// everything else. If the hot block survived in cache, its read speed stays far above the cold (DRAM) speed.
//   hotcache THREADS HOT_MB COLD_MB_BETWEEN MODE(0 plain, 1 cold data read with prefetchnta) [ROUNDS]
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
#include <stdatomic.h>
uint64_t rd_plain(void*,size_t); uint64_t rd_pf_nta(void*,size_t,size_t);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
static int NT,MODE,ROUNDS; static size_t HS,CB,CREG; static char*HOT,*COLD; static atomic_int GO; static double TH[256],TC[256]; static volatile uint64_t SINK;
static void*work(void*a){ int t=(int)(long)a; cpu_set_t s; CPU_ZERO(&s); CPU_SET(t,&s); pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  char*h=HOT+t*HS,*c=COLD+t*CREG; memset(h,1,HS); memset(c,2,CREG); atomic_fetch_add(&GO,1); while(atomic_load(&GO)<NT+1) sched_yield();
  size_t off=0; uint64_t x=0; double th=0,tc=0;
  for(int r=0;r<ROUNDS+3;r++){ double t0=now(); x^=rd_plain(h,HS); double t1=now();
    if(CB){ if(off+CB>CREG) off=0; x^=MODE?rd_pf_nta(c+off,CB,2048):rd_plain(c+off,CB); off+=CB; } double t2=now();
    if(r>=3){ th+=t1-t0; tc+=t2-t1; } }
  TH[t]=th; TC[t]=tc; SINK^=x; return 0; }
int main(int c,char**v){ if(c<5){ fprintf(stderr,"usage: hotcache threads hot_mb cold_mb mode [rounds]\n"); return 1; }
  NT=atoi(v[1]); double hot=atof(v[2]),cold=atof(v[3]); MODE=atoi(v[4]); ROUNDS=c>5?atoi(v[5]):30;
  HS=((size_t)(hot*1048576/NT))&~255UL; CB=((size_t)(cold*1048576/NT))&~255UL; CREG=(size_t)3072*1048576/NT&~255UL; if(CB>CREG) CB=CREG;
  HOT=mmap(0,HS*NT+(2<<20),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); COLD=mmap(0,CREG*NT+(2<<20),PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  madvise(HOT,HS*NT,MADV_HUGEPAGE); madvise(COLD,CREG*NT,MADV_HUGEPAGE);
  pthread_t th[256]; for(long t=0;t<NT;t++) pthread_create(&th[t],0,work,(void*)t); while(atomic_load(&GO)<NT) sched_yield(); atomic_fetch_add(&GO,1);
  double hr=0,cr=0; for(int t=0;t<NT;t++){ pthread_join(th[t],0); hr+=HS*(double)ROUNDS/TH[t]; if(CB) cr+=CB*(double)ROUNDS/TC[t]; }
  printf("threads=%d hot=%.0fMB cold_between=%.0fMB %s: hot read %.0f GB/s, cold read %.0f GB/s\n",NT,hot,cold,MODE?"nta":"plain",hr/1e9,cr/1e9); return 0; }
