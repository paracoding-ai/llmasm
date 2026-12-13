// harness: per-thread contiguous slices, barrier, best of N. modes: plain/t0/nta/t2, 4K vs 2M pages.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <time.h>
uint64_t rd_plain(void*,size_t); uint64_t rd_pf_t0(void*,size_t,size_t); uint64_t rd_pf_nta(void*,size_t,size_t); uint64_t rd_pf_t2(void*,size_t,size_t);
static double now(){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;}
typedef struct{char*p;size_t n;int mode;size_t dist;int cpu;volatile uint64_t sink;double t[16];}arg_t;
static pthread_barrier_t b1,b2; static int REPS=8;
static void* worker(void*a_){arg_t*a=a_; cpu_set_t s;CPU_ZERO(&s);CPU_SET(a->cpu,&s);pthread_setaffinity_np(pthread_self(),sizeof s,&s);
  memset(a->p,1,a->n);   // first touch by the owning thread: pages land on its NUMA node
  for(int r=0;r<REPS;r++){pthread_barrier_wait(&b1); double t0=now();
    uint64_t x= a->mode==0?rd_plain(a->p,a->n): a->mode==1?rd_pf_t0(a->p,a->n,a->dist): a->mode==2?rd_pf_nta(a->p,a->n,a->dist):rd_pf_t2(a->p,a->n,a->dist);
    a->sink^=x; a->t[r]=now()-t0; pthread_barrier_wait(&b2);} return 0;}
int main(int c,char**v){ size_t total=strtoull(v[1],0,10)<<20; int T=atoi(v[2]); int mode=atoi(v[3]); size_t dist=strtoull(v[4],0,10); int huge=atoi(v[5]);
  char*p=mmap(0,total,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); if(p==MAP_FAILED){perror("mmap");return 1;}
  madvise(p,total,huge?MADV_HUGEPAGE:MADV_NOHUGEPAGE);
  pthread_barrier_init(&b1,0,T+1);pthread_barrier_init(&b2,0,T+1); pthread_t*th=malloc(sizeof(pthread_t)*T); arg_t*a=calloc(T,sizeof(arg_t)); size_t sl=(total/T)&~(size_t)4095;
  // cpu order: physical cores first (0..7), then siblings (8..15) -- GCP numbers vCPU i and i+N/2 as siblings
  for(int i=0;i<T;i++){a[i]=(arg_t){p+i*sl,sl,mode,dist,i,0};pthread_create(&th[i],0,worker,&a[i]);}
  for(int r=0;r<REPS;r++){pthread_barrier_wait(&b1);pthread_barrier_wait(&b2);}
  for(int i=0;i<T;i++)pthread_join(th[i],0);
  double best=0; for(int r=1;r<REPS;r++){double mx=0;for(int i=0;i<T;i++)if(a[i].t[r]>mx)mx=a[i].t[r]; double gb=(double)sl*T/1e9/mx; if(gb>best)best=gb;}
  printf("MB=%zu threads=%d mode=%s dist=%zu pages=%s  read_GBps=%.1f\n",total>>20,T,(char*[]){"plain","pf_t0","pf_nta","pf_t2"}[mode],dist,huge?"2M":"4K",best); return 0;}
