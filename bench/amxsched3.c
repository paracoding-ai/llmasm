// Which TDPBSSD/TILELOADD schedule keeps the AMX unit busy? All operands L1-resident; 4 x 16x16 int32 accumulators.
#include <immintrin.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <omp.h>
#include <stdlib.h>
typedef struct { uint8_t palette, start_row, rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((packed)) tcfg_t;
static void cfg(void){ tcfg_t c; memset(&c,0,sizeof c); c.palette=1; for(int i=0;i<8;i++){c.rows[i]=16;c.colsb[i]=64;} _tile_loadconfig(&c); }
#define IT 2000000L
static int DATAMODE;
int main(int argc,char**argv){ if(syscall(SYS_arch_prctl,0x1023,18)) return 1; DATAMODE=atoi(argv[1]);
  const char*name[5]={"pure TDP, no loads (peak)","2x2 ours: A0 B0 T B1 T A1 T T","2x2 loads-first: A0 A1 B0 B1 T T T T","2x2 B-shared order: B0 A0 T A1 T B1 T T","2x2, 2 K-chunks unrolled (loads hoisted 1 ahead)"};
  for(int v=0;v<2;v++){ for(int nt=8;nt<=8;nt+=8){ omp_set_num_threads(nt); double best=0;
    #pragma omp parallel reduction(max:best)
    { static __thread int8_t buf[8][1024] __attribute__((aligned(64))); unsigned x=12345u+omp_get_thread_num(); for(int i=0;i<8*1024;i++){ x=x*1103515245u+12345u; ((int8_t*)buf)[i]= DATAMODE==0?1: DATAMODE==1?(int8_t)(x>>16): DATAMODE==2?(int8_t)((x>>16)%15-7):0; } cfg();
      _tile_loadd(0,buf[0],64);_tile_loadd(1,buf[1],64);_tile_loadd(2,buf[2],64);_tile_loadd(3,buf[3],64); _tile_zero(4);_tile_zero(5);_tile_zero(6);_tile_zero(7);
      #pragma omp barrier
      double t=omp_get_wtime();
      if(v==0) for(long i=0;i<IT;i++){ _tile_dpbssd(4,0,2);_tile_dpbssd(5,0,3);_tile_dpbssd(6,1,2);_tile_dpbssd(7,1,3); }
      if(v==1) for(long i=0;i<IT;i++){ int c=i&3; _tile_loadd(0,buf[c],64);_tile_loadd(2,buf[4+c],64);_tile_dpbssd(4,0,2);_tile_loadd(3,buf[(c+1)&3],64);_tile_dpbssd(5,0,3);_tile_loadd(1,buf[(c+2)&3],64);_tile_dpbssd(6,1,2);_tile_dpbssd(7,1,3); }
      if(v==2) for(long i=0;i<IT;i++){ int c=i&3; _tile_loadd(0,buf[c],64);_tile_loadd(1,buf[(c+2)&3],64);_tile_loadd(2,buf[4+c],64);_tile_loadd(3,buf[(c+1)&3],64);_tile_dpbssd(4,0,2);_tile_dpbssd(5,0,3);_tile_dpbssd(6,1,2);_tile_dpbssd(7,1,3); }
      if(v==3) for(long i=0;i<IT;i++){ int c=i&3; _tile_loadd(2,buf[4+c],64);_tile_loadd(0,buf[c],64);_tile_dpbssd(4,0,2);_tile_loadd(1,buf[(c+2)&3],64);_tile_dpbssd(6,1,2);_tile_loadd(3,buf[(c+1)&3],64);_tile_dpbssd(5,0,3);_tile_dpbssd(7,1,3); }
      if(v==4) for(long i=0;i<IT;i+=2){ int c=i&3;
          _tile_loadd(0,buf[c],64);_tile_loadd(2,buf[4+c],64);_tile_dpbssd(4,0,2);_tile_loadd(3,buf[(c+1)&3],64);_tile_dpbssd(5,0,3);_tile_loadd(1,buf[(c+2)&3],64);_tile_dpbssd(6,1,2);_tile_dpbssd(7,1,3);
          _tile_loadd(2,buf[5],64);_tile_loadd(0,buf[(c+3)&3],64);_tile_dpbssd(4,0,2);_tile_loadd(1,buf[6],64);_tile_dpbssd(6,1,2);_tile_loadd(3,buf[7],64);_tile_dpbssd(5,0,3);_tile_dpbssd(7,1,3); }
      t=omp_get_wtime()-t; double tops=2.0*16*16*64*4*IT/t/1e12; int32_t o[256]; _tile_stored(4,o,64); if(o[0]==7)printf("x"); _tile_release(); best=tops; }
    printf("data=%s %-40s threads=%2d  %.2f TOPS/core\n",DATAMODE==0?"all-ones   ":DATAMODE==1?"random int8":DATAMODE==2?"small +-7  ":"zeros      ",name[v],nt,best); } }
  return 0; }
