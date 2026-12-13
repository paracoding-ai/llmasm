#include <immintrin.h>
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <stdlib.h>
#include <unistd.h>
#include <sys/syscall.h>
typedef struct { uint8_t palette, start; uint8_t res[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((packed)) tilecfg;
int main(){ syscall(SYS_arch_prctl, 0x1023, 18); tilecfg c; memset(&c,0,sizeof c); c.palette=1; for(int i=0;i<8;i++){c.rows[i]=16;c.colsb[i]=64;} _tile_loadconfig(&c);
  uint16_t *buf = aligned_alloc(64, 1<<22); memset(buf, 0, 1<<22); for (int i=0;i<(1<<21);i++) buf[i]=0x3F80;
  long N=2000000; uint64_t t0;
  _tile_zero(0);_tile_zero(1);_tile_zero(2);_tile_zero(3); _tile_loadd(4,buf,64); _tile_loadd(5,buf,64); _tile_loadd(6,buf,64); _tile_loadd(7,buf,64);
  t0=__rdtsc(); for(long i=0;i<N;i++){ _tile_dpbf16ps(0,4,6); _tile_dpbf16ps(1,5,6); _tile_dpbf16ps(2,4,7); _tile_dpbf16ps(3,5,7);} printf("4 indep TDP, no loads: %.1f cycles/TDP\n",(double)(__rdtsc()-t0)/(4*N));
  t0=__rdtsc(); for(long i=0;i<N;i++){ _tile_dpbf16ps(0,4,6);} printf("1 chain TDP: %.1f cycles/TDP\n",(double)(__rdtsc()-t0)/N);
  t0=__rdtsc(); for(long i=0;i<N;i++){ long o=(i&255)*512; _tile_loadd(6,buf+o,64); _tile_loadd(4,buf+o+131072,64); _tile_loadd(7,buf+o+262144,64); _tile_loadd(5,buf+o+393216,64);
    _tile_dpbf16ps(0,4,6); _tile_dpbf16ps(2,4,7); _tile_dpbf16ps(1,5,6); _tile_dpbf16ps(3,5,7);} printf("2x2 with 4 loads (L1/L2): %.1f cycles/TDP\n",(double)(__rdtsc()-t0)/(4*N));
  t0=__rdtsc(); for(long i=0;i<N;i++){ long o=(i&1023)*512; _tile_loadd(6,buf+o,64); _tile_loadd(4,buf+o+524288,64); _tile_dpbf16ps(0,4,6);} printf("1 load pair + 1 TDP (L2): %.1f cycles/TDP\n",(double)(__rdtsc()-t0)/N);
  return 0; }
