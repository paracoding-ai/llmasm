// llmasm kernel 3 (design pass in C + AMX/AVX-512 intrinsics; the tile ops ARE the instructions):
// batched Q4_K GEMM.  Y[t][row] = sum_k W[row][k] * X[t][k]  for B tokens per weight read.
// A tile = 16 weight rows x 64 k, decoded on the fly from Q4_K nibbles to int8 through a per-sub-block
//          16-entry int8 codebook (one vpshufb per row-chunk), one int8 grid per (row, 256-block).
// B tile = 16 tokens x 64 k of Q8_K activations, pre-laid in VNNI order once per batch.
// C tile = 16 rows x 16 tokens int32, converted + scaled once per 256-block.
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
static inline float h2f_(uint16_t h){ return _cvtsh_ss(h); }
typedef struct { uint8_t palette, start_row, rsv[14]; uint16_t colsb[16]; uint8_t rows[16]; } __attribute__((packed)) tcfg_t;
void amx_init_thread(void){ tcfg_t c; memset(&c,0,sizeof c); c.palette=1; for(int i=0;i<8;i++){c.rows[i]=16;c.colsb[i]=64;} _tile_loadconfig(&c); }
// decode one 256-block of one row into 4 x 64 int8 (one row of each of the 4 A tiles); returns the grid step s
float q4k_decode_row_i8(const uint8_t*blk, int8_t*a0 /* stride 1024 between chunks */){
  const float d=h2f_(*(const uint16_t*)blk), dm=h2f_(*(const uint16_t*)(blk+2)); const uint8_t*s=blk+4,*qs=blk+16;
  float sc[8],mn[8]; float mx=0;
  for(int j=0;j<8;j++){ int a,b; if(j<4){a=s[j]&63;b=s[j+4]&63;} else {a=(s[j+4]&0xF)|((s[j-4]>>6)<<4); b=(s[j+4]>>4)|((s[j]>>6)<<4);}
    sc[j]=d*a; mn[j]=dm*b; float lo=fabsf(mn[j]), hi=fabsf(sc[j]*15.f-mn[j]); if(lo>mx)mx=lo; if(hi>mx)mx=hi; }
  const float st= mx>0? mx/127.f : 1.f, inv=1.f/st;
  const __m512 q=_mm512_set_ps(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
  __m128i lut[8];
  for(int j=0;j<8;j++){ __m512 v=_mm512_mul_ps(_mm512_fmsub_ps(q,_mm512_set1_ps(sc[j]),_mm512_set1_ps(mn[j])),_mm512_set1_ps(inv));
    lut[j]=_mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(v)); }                 // round-to-nearest, saturate to int8
  const __m256i m4=_mm256_set1_epi8(0x0F);
  for(int c=0;c<4;c++){ __m256i b=_mm256_loadu_si256((const __m256i*)(qs+32*c));
    __m512i idx=_mm512_inserti64x4(_mm512_castsi256_si512(_mm256_and_si256(b,m4)),_mm256_and_si256(_mm256_srli_epi16(b,4),m4),1);
    __m512i tab=_mm512_inserti64x4(_mm512_broadcast_i32x4(lut[2*c]),_mm256_broadcastsi128_si256(lut[2*c+1]),1);
    _mm512_storeu_si512(a0+1024*c,_mm512_shuffle_epi8(tab,idx)); }
  return st; }
// rows [r0,r1) (multiple of 16) of one Q4_K matrix with nb 256-blocks; NJ token tiles of 16.
// xv: [sb][c][j] 1 KB VNNI tiles; sx: [sb][B] float; y: [B][ldy] float
void amx_q4k_gemm(const uint8_t*W,long nb,long r0,long r1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy){
  int8_t At[4*1024] __attribute__((aligned(64))); int32_t Cs[256] __attribute__((aligned(64))); float sw[16]; float acc[16*64] __attribute__((aligned(64)));
  const int B=NJ*16;
  for(long g=r0; g<r1; g+=16){
    memset(acc,0,sizeof(float)*16*B);
    for(long sb=0; sb<nb; sb++){
      for(int n=0;n<16;n++){ const uint8_t*blk=W+((g+n)*nb+sb)*144; _mm_prefetch((const char*)blk+144*nb*16,_MM_HINT_T0); sw[n]=q4k_decode_row_i8(blk,At+64*n); }
      const int8_t*xs=xv+sb*4*NJ*1024; const float*sxb=sx+sb*B;
      for(int j=0;j<NJ;j++){
        _tile_zero(4);
        _tile_loadd(0,At,64);        _tile_loadd(1,xs+(0*NJ+j)*1024,64); _tile_dpbssd(4,0,1);
        _tile_loadd(0,At+1024,64);   _tile_loadd(1,xs+(1*NJ+j)*1024,64); _tile_dpbssd(4,0,1);
        _tile_loadd(0,At+2048,64);   _tile_loadd(1,xs+(2*NJ+j)*1024,64); _tile_dpbssd(4,0,1);
        _tile_loadd(0,At+3072,64);   _tile_loadd(1,xs+(3*NJ+j)*1024,64); _tile_dpbssd(4,0,1);
        _tile_stored(4,Cs,64);
        __m512 sxv=_mm512_loadu_ps(sxb+16*j);
        for(int n=0;n<16;n++){ __m512 cv=_mm512_cvtepi32_ps(_mm512_load_si512(Cs+16*n)); float*a=acc+n*B+16*j;
          _mm512_storeu_ps(a,_mm512_fmadd_ps(cv,_mm512_mul_ps(sxv,_mm512_set1_ps(sw[n])),_mm512_loadu_ps(a))); }
      }
    }
    for(int n=0;n<16;n++) for(int t=0;t<B;t++) y[(long)t*ldy+g+n]=acc[n*B+t];
  }
}
