// Can a core overlap AMX TDPs with the AVX-512 float rescale? (all operands L1-resident, 1 thread per core)
#include <immintrin.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/syscall.h>
#include <omp.h>
typedef struct { uint8_t palette, start_row, rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((packed)) tcfg_t;
static void cfg(void){ tcfg_t c; memset(&c,0,sizeof c); c.palette=1; for(int i=0;i<8;i++){c.rows[i]=16;c.colsb[i]=64;} _tile_loadconfig(&c); }
#define G 300000L
static inline void rescale(const int32_t (*Cs)[256], float*acc, const float*sx, const float*sw, int n0, int n1){
  __m512 sx0=_mm512_loadu_ps(sx), sx1=_mm512_loadu_ps(sx+16);
  for(int n=n0;n<n1;n++){ float*a=acc+n*64; __m512 w0=_mm512_set1_ps(sw[n]),w1=_mm512_set1_ps(sw[16+n]);
    _mm512_storeu_ps(a,   _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[0]+16*n)),_mm512_mul_ps(sx0,w0),_mm512_loadu_ps(a)));
    _mm512_storeu_ps(a+16,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[1]+16*n)),_mm512_mul_ps(sx1,w0),_mm512_loadu_ps(a+16)));
    _mm512_storeu_ps(a+32,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[2]+16*n)),_mm512_mul_ps(sx0,w1),_mm512_loadu_ps(a+32)));
    _mm512_storeu_ps(a+48,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[3]+16*n)),_mm512_mul_ps(sx1,w1),_mm512_loadu_ps(a+48))); } }
int main(void){ if(syscall(SYS_arch_prctl,0x1023,18)) return 1;
  const char*nm[7]={"B: TDPs + store/zero (no rescale)","G1: + full rescale after the stores (serial)","G2: + rescale of previous group interleaved 4 rows per K-chunk","G3: rescale only (no AMX), same work","H1: G2 with A tiles streamed from a 1 MB L2 buffer","H2: H1 + prefetcht0 next group A (8 KB) during this group","H3: G2 with A AND B tiles from 1 MB L2 buffers"};
  for(int v=0;v<7;v++){ if(v==3) continue; omp_set_num_threads(8); double sum=0;
    #pragma omp parallel reduction(+:sum)
    { int8_t*L1=aligned_alloc(64,16384); memset(L1,3,16384); int8_t*L2A=aligned_alloc(64,1<<20); int8_t*L2B=aligned_alloc(64,1<<20); memset(L2A,5,1<<20); memset(L2B,7,1<<20); long ao=0,bo=0; static __thread int32_t Cs[2][4][256] __attribute__((aligned(64))); static __thread float acc[32*64] __attribute__((aligned(64)));
      float sx[32],sw[32]; for(int i=0;i<32;i++){sx[i]=0.01f;sw[i]=0.02f;} memset(acc,0,sizeof acc); memset(Cs,0,sizeof Cs); cfg(); int cur=0;
      #pragma omp barrier
      double t=omp_get_wtime();
      for(long gi=0;gi<G;gi++){
        if(v==3){ rescale((const int32_t(*)[256])Cs[cur],acc,sx,sw,0,16); cur^=1; continue; }
        _tile_zero(4);_tile_zero(5);_tile_zero(6);_tile_zero(7);
        const int8_t*A = v>=4? L2A+ao : L1; const int8_t*Bt = v==6? L2B+bo : L1+8192;
        for(int c=0;c<4;c++){ if(v==5){ for(int L=0;L<2048;L+=64) _mm_prefetch((const char*)A+8192+2048*c+L,_MM_HINT_T0); }
          _tile_loadd(0,A+2048*c,64); _tile_loadd(2,Bt+2048*c,64); _tile_dpbssd(4,0,2); _tile_loadd(3,Bt+2048*c+1024,64); _tile_dpbssd(5,0,3);
          _tile_loadd(1,A+2048*c+1024,64); _tile_dpbssd(6,1,2); _tile_dpbssd(7,1,3);
          if(v==2||v>=4) rescale((const int32_t(*)[256])Cs[cur^1],acc,sx,sw,4*c,4*c+4); }
        ao+=8192; if(ao>=(1<<20)-16384) ao=0; bo+=8192; if(bo>=(1<<20)-16384) bo=0;
        _tile_stored(4,Cs[cur][0],64);_tile_stored(5,Cs[cur][1],64);_tile_stored(6,Cs[cur][2],64);_tile_stored(7,Cs[cur][3],64);
        if(v==1) rescale((const int32_t(*)[256])Cs[cur],acc,sx,sw,0,16);
        cur^=1; }
      t=omp_get_wtime()-t; sum+= v==3? 0 : 2.0*16*16*64*16*G/t/1e12; if(v==3){
        #pragma omp critical
       
        printf("   (rescale alone: %.1f ns per group of 16 TDP-equivalents)\n",1e9*t/G); } _tile_release(); }
    if(v!=3) printf("%-66s 8 cores: %.1f TOPS (%.0f%% of 38.9)\n",nm[v],sum,100*sum/38.9); else printf("%s\n",nm[v]); }
  return 0; }
