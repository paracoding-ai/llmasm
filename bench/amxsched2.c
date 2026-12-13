// Bisect the gap between the L1 microbenchmark (peak) and the real kernel: add one real-kernel feature at a time.
#include <immintrin.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <sys/mman.h>
#include <omp.h>
typedef struct { uint8_t palette, start_row, rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((packed)) tcfg_t;
static void cfg(void){ tcfg_t c; memset(&c,0,sizeof c); c.palette=1; for(int i=0;i<8;i++){c.rows[i]=16;c.colsb[i]=64;} _tile_loadconfig(&c); }
#define GROUPS 200000L      /* groups of 16 TDP (one jpair x 4 K-chunks) per thread */
int main(void){ if(syscall(SYS_arch_prctl,0x1023,18)) return 1;
  const char*name[6]={"A: 2x2 L1, accumulators never stored","B: + tilestore x4 + tilezero every 16 TDP","C: B + activations from a 128 KB (L2) sweep","D: B + weights streamed from DRAM (8 KB per 16 TDP)","E: B + weights from an 8 KB L1 block reused","F: C + D (the real kernel's memory pattern)"};
  for(int v=0;v<6;v++) for(int nt=8;nt<=16;nt+=8){ omp_set_num_threads(nt); double sum=0;
    #pragma omp parallel reduction(+:sum)
    { int8_t*L1=aligned_alloc(64,16384); int8_t*L2=aligned_alloc(64,131072); long WS=256L<<20; int8_t*W=mmap(0,WS,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
      madvise(W,WS,MADV_HUGEPAGE); memset(W,1,WS); memset(L1,1,16384); memset(L2,1,131072); int32_t Cs[4][256] __attribute__((aligned(64))); cfg();
      _tile_zero(4);_tile_zero(5);_tile_zero(6);_tile_zero(7);
      #pragma omp barrier
      double t=omp_get_wtime(); long woff=0, xoff=0;
      for(long gi=0;gi<GROUPS;gi++){
        const int8_t*A = (v==3||v==5)? W+woff : L1;            // 8 KB of A tiles for this group: [c][rowgroup] 1 KB each
        const int8_t*X = (v==2||v==5)? L2+xoff : L1+8192;      // 8 KB of B tiles: [c][jtile]
        if(v==3||v==5){ for(int L=0;L<8192;L+=64) _mm_prefetch((const char*)A+8192+L,_MM_HINT_T0); }
        for(int c=0;c<4;c++){ _tile_loadd(0,A+2048*c,64); _tile_loadd(2,X+2048*c,64); _tile_dpbssd(4,0,2); _tile_loadd(3,X+2048*c+1024,64); _tile_dpbssd(5,0,3);
          _tile_loadd(1,A+2048*c+1024,64); _tile_dpbssd(6,1,2); _tile_dpbssd(7,1,3); }
        if(v>=1){ _tile_stored(4,Cs[0],64);_tile_stored(5,Cs[1],64);_tile_stored(6,Cs[2],64);_tile_stored(7,Cs[3],64); _tile_zero(4);_tile_zero(5);_tile_zero(6);_tile_zero(7); }
        woff+=8192; if(woff>=WS-16384) woff=0; xoff+=8192; if(xoff>=131072) xoff=0; }
      t=omp_get_wtime()-t; sum+=2.0*16*16*64*16*GROUPS/t/1e12; _tile_release(); }
    printf("%-60s threads=%2d  total %.1f TOPS (%.0f%% of 38.9)\n",name[v],nt,sum,100*sum/38.9); }
  return 0; }
