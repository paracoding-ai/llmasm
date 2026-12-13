// AMX int8 vs AVX-512 VNNI peak, per core and all cores. Tiles: C(16x16 int32) += A(16x64 int8) * B(16x64 int8, VNNI-packed).
#include <immintrin.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <omp.h>
#define ARCH_REQ_XCOMP_PERM 0x1023
#define XFEATURE_XTILEDATA 18
typedef struct { uint8_t palette, start_row, rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((packed)) tilecfg;
static void amx_init(void){ tilecfg c; memset(&c,0,sizeof c); c.palette=1;
  for(int i=0;i<8;i++){ c.rows[i]=16; c.colsb[i]=64; } _tile_loadconfig(&c); }
int main(void){
  if(syscall(SYS_arch_prctl, ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA)){ printf("AMX permission refused\n"); return 1; }
  const long IT=20000000; int T=omp_get_max_threads(); double amx_t=0, vnni_t=0;
  #pragma omp parallel reduction(max:amx_t)
  { static __thread int8_t a[16*64] __attribute__((aligned(64))), b[16*64] __attribute__((aligned(64))); int32_t c[16*16] __attribute__((aligned(64)));
    for(int i=0;i<1024;i++){a[i]=i&7;b[i]=(i*3)&7;}
    amx_init(); _tile_zero(0);_tile_zero(1);_tile_zero(2);_tile_zero(3);
    _tile_loadd(4,a,64); _tile_loadd(5,b,64); _tile_loadd(6,a,64); _tile_loadd(7,b,64);
    #pragma omp barrier
    double t=omp_get_wtime();
    for(long i=0;i<IT;i++){ _tile_dpbssd(0,4,5); _tile_dpbssd(1,4,7); _tile_dpbssd(2,6,5); _tile_dpbssd(3,6,7); }
    t=omp_get_wtime()-t; _tile_stored(0,c,64); if(c[0]==12345)printf("x"); _tile_release(); if(t>amx_t)amx_t=t; }
  double amx_ops = 2.0*16*16*64*4*IT*T;  // 4 TDPBSSD per iter, each 16*16*64 MACs
  #pragma omp parallel reduction(max:vnni_t)
  { __m512i acc[8]; for(int k=0;k<8;k++)acc[k]=_mm512_setzero_si512(); __m512i x=_mm512_set1_epi8(3), y=_mm512_set1_epi8(5);
    #pragma omp barrier
    double t=omp_get_wtime();
    for(long i=0;i<IT;i++){ for(int k=0;k<8;k++) acc[k]=_mm512_dpbusd_epi32(acc[k],x,y); }
    t=omp_get_wtime()-t; int s=0; for(int k=0;k<8;k++) s+=_mm512_reduce_add_epi32(acc[k]); if(s==1)printf("x"); if(t>vnni_t)vnni_t=t; }
  double vnni_ops = 2.0*64*8*IT*T;
  printf("threads=%d AMX_int8_TOPS=%.2f AVX512_VNNI_TOPS=%.2f ratio=%.1fx\n",T,amx_ops/amx_t/1e12,vnni_ops/vnni_t/1e12,(amx_ops/amx_t)/(vnni_ops/vnni_t));
  return 0; }
