// membind NODE|i CMD ARGS...: run CMD with all its memory on NUMA node NODE (MPOL_BIND), or interleaved over all nodes (i).
// [BIG-V1] set_mempolicy directly, no libnuma needed.
#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/syscall.h>
int main(int c,char**v){ if(c<3){ fprintf(stderr,"usage: membind NODE|i CMD ...\n"); return 2; }
  int il=v[1][0]=='i'; unsigned long mask=0;
  if(il){ for(int n=0;n<64;n++){ char p[64]; snprintf(p,sizeof p,"/sys/devices/system/node/node%d",n); if(access(p,F_OK)==0) mask|=1UL<<n; } } else mask=1UL<<atoi(v[1]);
  if(syscall(SYS_set_mempolicy,il?3 /*MPOL_INTERLEAVE*/:2 /*MPOL_BIND*/,&mask,sizeof(mask)*8)!=0){ perror("set_mempolicy"); return 1; }
  execvp(v[2],v+2); perror("exec"); return 1; }
