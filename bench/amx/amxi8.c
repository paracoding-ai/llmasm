// llmasm kernel 4: batched GEMM on AMX-native weights.
// At load, each Q4_K matrix is re-gridded ONCE to int8 (one step per (row, 256-block), same grid as kernel 3)
// and stored in tile order: [rowgroup g][256-block sb][chunk c] -> one contiguous 1 KB A tile (16 rows x 64 k).
// The hot loop is then pure AMX: per (g, sb, group of 4 token tiles): 4 A loads, 16 B loads, 16 TDPBSSD,
// 4 tile stores, and one fused scale+accumulate per C row. A sequential 1 KB stream -> one prefetch stream.
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
float q4k_decode_row_i8(const uint8_t*blk,int8_t*a0);   // from amxq4k.c (shared decode -> identical grid)
// convert rows [g0,g1) groups of a Q4_K matrix (rows x nb blocks) into tile order + per-(row,sb) steps
void amx_pack_q4k(const uint8_t*W,long nb,long g0,long g1,int8_t*Wt,float*sw){
  for(long g=g0;g<g1;g++) for(long sb=0;sb<nb;sb++){ int8_t*t=Wt+((g*nb+sb)*4)*1024; float*s=sw+(g*nb+sb)*16;
    for(int n=0;n<16;n++) s[n]=q4k_decode_row_i8(W+((g*16+n)*nb+sb)*144,t+64*n); } }
// Y[t][g*16+n] for groups [g0,g1); xv: [sb][c][j] VNNI 1 KB tiles (NJ token tiles); sx: [sb][B]; acc: caller scratch 16*B floats
// software-pipelined: the AVX-512 scale+accumulate of group i runs while AMX executes the TDPBSSDs of group i+1.
typedef struct{ const float*s; const float*sx; int j0,nj; } pend_t;
static inline void scale_group(const int32_t (*Cs)[256], pend_t*p, float*acc, int B){
  for(int q=0;q<p->nj;q++){ __m512 sxv=_mm512_loadu_ps(p->sx+16*(p->j0+q));
    for(int n=0;n<16;n++){ float*a=acc+n*B+16*(p->j0+q);
      _mm512_storeu_ps(a,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[q]+16*n)),_mm512_mul_ps(sxv,_mm512_set1_ps(p->s[n])),_mm512_loadu_ps(a))); } } }
void amx_i8_gemm(const int8_t*Wt,const float*sw,long nb,long g0,long g1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc){
  const int B=NJ*16; int32_t Cs[2][4][256] __attribute__((aligned(64))); int cur=0; pend_t pend; int have=0;
  for(long g=g0; g<g1; g++){
    memset(acc,0,sizeof(float)*16*B);
    for(long sb=0; sb<nb; sb++){
      const int8_t*A=Wt+((g*nb+sb)*4)*1024; const float*s=sw+(g*nb+sb)*16; const int8_t*xs=xv+sb*4*NJ*1024; const float*sxb=sx+sb*B;
      _mm_prefetch((const char*)A+8192,_MM_HINT_T0); _mm_prefetch((const char*)A+8192+1024,_MM_HINT_T0);
      _mm_prefetch((const char*)A+8192+2048,_MM_HINT_T0); _mm_prefetch((const char*)A+8192+3072,_MM_HINT_T0);
      for(int j0=0;j0<NJ;j0+=4){ int nj=NJ-j0<4?NJ-j0:4;
        _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
        for(int c=0;c<4;c++){ _tile_loadd(0,A+1024*c,64); const int8_t*xb=xs+(c*NJ+j0)*1024;
          _tile_loadd(1,xb,64); _tile_dpbssd(4,0,1);
          if(nj>1){ _tile_loadd(2,xb+1024,64); _tile_dpbssd(5,0,2); }
          if(nj>2){ _tile_loadd(3,xb+2048,64); _tile_dpbssd(6,0,3); }
          if(nj>3){ _tile_loadd(1,xb+3072,64); _tile_dpbssd(7,0,1); } }
        if(have) scale_group((const int32_t(*)[256])Cs[cur^1],&pend,acc,B);   // overlaps the TDPs just issued
        _tile_stored(4,Cs[cur][0],64); if(nj>1)_tile_stored(5,Cs[cur][1],64); if(nj>2)_tile_stored(6,Cs[cur][2],64); if(nj>3)_tile_stored(7,Cs[cur][3],64);
        pend=(pend_t){s,sxb,j0,nj}; have=1; cur^=1;
      }
    }
    scale_group((const int32_t(*)[256])Cs[cur^1],&pend,acc,B); have=0;
    for(int n=0;n<16;n++) for(int t=0;t<B;t++) y[(long)t*ldy+g*16+n]=acc[n*B+t];
  }
}

// 2x2 register blocking: A0,A1 = two 16-row groups (g, g+1); B0,B1 = two 16-token tiles; C00..C11 accumulators.
// tmm0=A0 tmm1=A1 tmm2=B0 tmm3=B1 tmm4..7=C. One tile load per TDPBSSD; no tile register is reloaded while
// more than one in-flight TDP still reads it. Rows per call: [p0,p1) in units of 32; B multiple of 32.
int AMX_ABL=0;
void amx_i8_gemm22(const int8_t*Wt,const float*sw,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc /*32*B*/){
  const int B=NJ*16; int32_t Cs[4][256] __attribute__((aligned(64)));
  for(long p=p0; p<p1; p++){ const long g=2*p;
    if(AMX_ABL<7) memset(acc,0,sizeof(float)*32*B);
    for(long sb=0; sb<nb; sb++){
      const int8_t*A0=(AMX_ABL>=4&&AMX_ABL<=6)||AMX_ABL>=7?Wt:Wt+((g*nb+sb)*4)*1024, *A1=(AMX_ABL>=4)?Wt+(AMX_ABL==5?4096:65536):Wt+(((g+1)*nb+sb)*4)*1024; const float*s0=sw+(g*nb+sb)*16,*s1=sw+((g+1)*nb+sb)*16;
      const int8_t*xs=(AMX_ABL==3||AMX_ABL>=6)?xv:xv+sb*4*NJ*1024; const float*sxb=sx+sb*B;
      { const char*n0=(const char*)A0+4096,*n1=(const char*)A1+4096;   // the NEXT 256-block of both row groups: all 2 x 64 lines
        if(sb+1==nb){ n0=(const char*)Wt+(((g+2)*nb)*4)*1024; n1=(const char*)Wt+(((g+3)*nb)*4)*1024; }
        if(AMX_ABL<8) for(int L=0;L<4096;L+=64){ _mm_prefetch(n0+L,_MM_HINT_T0); _mm_prefetch(n1+L,_MM_HINT_T0); } }
      for(int j=0;j<NJ;j+=2){
        _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
        for(int c=0;c<4;c++){ const int8_t*xb=(AMX_ABL==3||AMX_ABL>=6)?xs+c*2048:xs+(c*NJ+j)*1024;
          _tile_loadd(0,A0+1024*c,64); _tile_loadd(2,xb,64);
          _tile_dpbssd(4,0,2);
          _tile_loadd(3,xb+1024,64);
          _tile_dpbssd(5,0,3);
          _tile_loadd(1,A1+1024*c,64);
          _tile_dpbssd(6,1,2);
          _tile_dpbssd(7,1,3); }
        if(AMX_ABL==2) continue;
        _tile_stored(4,Cs[0],64); _tile_stored(5,Cs[1],64); _tile_stored(6,Cs[2],64); _tile_stored(7,Cs[3],64);
        if(AMX_ABL==1||AMX_ABL>=4) continue;
        __m512 sx0=_mm512_loadu_ps(sxb+16*j), sx1=_mm512_loadu_ps(sxb+16*(j+1));
        for(int n=0;n<16;n++){
          float*a00=acc+n*B+16*j, *a01=a00+16, *a10=acc+(16+n)*B+16*j, *a11=a10+16;
          __m512 w0=_mm512_set1_ps(s0[n]), w1=_mm512_set1_ps(s1[n]);
          _mm512_storeu_ps(a00,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[0]+16*n)),_mm512_mul_ps(sx0,w0),_mm512_loadu_ps(a00)));
          _mm512_storeu_ps(a01,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[1]+16*n)),_mm512_mul_ps(sx1,w0),_mm512_loadu_ps(a01)));
          _mm512_storeu_ps(a10,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[2]+16*n)),_mm512_mul_ps(sx0,w1),_mm512_loadu_ps(a10)));
          _mm512_storeu_ps(a11,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[3]+16*n)),_mm512_mul_ps(sx1,w1),_mm512_loadu_ps(a11))); }
      }
    }
    if(AMX_ABL<7) for(int n=0;n<32;n++) memcpy(y+(g*16+n)*ldy,acc+n*B,sizeof(float)*B);   // [row][token]: full-line stores
  }
}

// kernel 5: the same 2x2 AMX loop, but A tiles come from the ASSEMBLY decoder reading native 4-bit Q4_K
// (no packed int8 copy: half the bytes per pass, zero extra RAM).
void q4k_dec_group(const uint8_t*blk0,long row_stride,int8_t*out,float*sw);
void amx_q4k_gemm22(const uint8_t*W,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc){
  const int B=NJ*16; int32_t Cs[4][256] __attribute__((aligned(64))); int8_t At[2][4096] __attribute__((aligned(64))); float s0[16],s1[16];
  for(long p=p0; p<p1; p++){ const long g=2*p;
    memset(acc,0,sizeof(float)*32*B);
    for(long sb=0; sb<nb; sb++){
      q4k_dec_group(W+((g*16)*nb+sb)*144,nb*144,At[0],s0); q4k_dec_group(W+(((g+1)*16)*nb+sb)*144,nb*144,At[1],s1);
      const int8_t*A0=At[0],*A1=At[1]; const int8_t*xs=xv+sb*4*NJ*1024; const float*sxb=sx+sb*B;
      for(int j=0;j<NJ;j+=2){
        _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
        for(int c=0;c<4;c++){ const int8_t*xb=xs+(c*NJ+j)*1024;
          _tile_loadd(0,A0+1024*c,64); _tile_loadd(2,xb,64); _tile_dpbssd(4,0,2);
          _tile_loadd(3,xb+1024,64); _tile_dpbssd(5,0,3);
          _tile_loadd(1,A1+1024*c,64); _tile_dpbssd(6,1,2); _tile_dpbssd(7,1,3); }
        _tile_stored(4,Cs[0],64); _tile_stored(5,Cs[1],64); _tile_stored(6,Cs[2],64); _tile_stored(7,Cs[3],64);
        __m512 sx0=_mm512_loadu_ps(sxb+16*j), sx1=_mm512_loadu_ps(sxb+16*(j+1));
        for(int n=0;n<16;n++){ float*a00=acc+n*B+16*j,*a01=a00+16,*a10=acc+(16+n)*B+16*j,*a11=a10+16; __m512 w0=_mm512_set1_ps(s0[n]),w1=_mm512_set1_ps(s1[n]);
          _mm512_storeu_ps(a00,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[0]+16*n)),_mm512_mul_ps(sx0,w0),_mm512_loadu_ps(a00)));
          _mm512_storeu_ps(a01,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[1]+16*n)),_mm512_mul_ps(sx1,w0),_mm512_loadu_ps(a01)));
          _mm512_storeu_ps(a10,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[2]+16*n)),_mm512_mul_ps(sx0,w1),_mm512_loadu_ps(a10)));
          _mm512_storeu_ps(a11,_mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[3]+16*n)),_mm512_mul_ps(sx1,w1),_mm512_loadu_ps(a11))); } }
    }
    for(int n=0;n<32;n++) memcpy(y+(g*16+n)*ldy,acc+n*B,sizeof(float)*B);   // [row][token]: full-line stores
  }
}

// ---- engine support ---------------------------------------------------------------------------------------
// Q6_K -> AMX tile order int8 (one grid step per (row, 256-block)), same layout as amx_pack_q4k.
static inline uint16_t rd16(const uint8_t*p){ uint16_t v; memcpy(&v,p,2); return v; }
void amx_pack_q6k(const uint8_t*W,long nb,long g0,long g1,int8_t*Wt,float*sw){
  float w[256];
  for(long g=g0;g<g1;g++) for(long sb=0;sb<nb;sb++){ int8_t*t=Wt+((g*nb+sb)*4)*1024; float*s=sw+(g*nb+sb)*16;
    for(int n=0;n<16;n++){ const uint8_t*blk=W+((g*16+n)*nb+sb)*210,*ql=blk,*qh=blk+128; const int8_t*sc=(const int8_t*)(blk+192); float d=_cvtsh_ss(rd16(blk+208)); float mx=0;
      for(int h=0;h<2;h++) for(int l=0;l<32;l++){ int is=l/16; const uint8_t*L=ql+64*h,*H=qh+32*h; const int8_t*S=sc+8*h; int b=128*h;
        w[b+l]   =d*S[is]  *(((L[l]&15)   |(((H[l]>>0)&3)<<4))-32); w[b+l+32]=d*S[is+2]*(((L[l+32]&15)|(((H[l]>>2)&3)<<4))-32);
        w[b+l+64]=d*S[is+4]*(((L[l]>>4)   |(((H[l]>>4)&3)<<4))-32); w[b+l+96]=d*S[is+6]*(((L[l+32]>>4)|(((H[l]>>6)&3)<<4))-32); }
      for(int i=0;i<256;i++){ float a=fabsf(w[i]); if(a>mx)mx=a; } float st=mx>0?mx/127.f:1.f, inv=1.f/st; s[n]=st;
      for(int c=0;c<4;c++) for(int k=0;k<64;k++){ int q=(int)lrintf(w[64*c+k]*inv); t[1024*c+64*n+k]=(int8_t)(q>127?127:q<-127?-127:q); } } } }
// kernel 4 with TOKEN-MAJOR output: y[t*ldy + row], 32 consecutive rows per token = two whole cache lines.
void amx_i8_gemm22_tm(const int8_t*Wt,const float*sw,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid){
  const int B=NJ*16; int32_t Cs[4][256] __attribute__((aligned(64)));
  for(long p=p0; p<p1; p++){ const long g=2*p;
    for(long sb=0; sb<nb; sb++){
      const int8_t*A0=Wt+((g*nb+sb)*4)*1024, *A1=Wt+(((g+1)*nb+sb)*4)*1024; const float*s0=sw+(g*nb+sb)*16,*s1=sw+((g+1)*nb+sb)*16;
      const int8_t*xs=xv+sb*4*NJ*1024; const float*sxb=sx+sb*B;
      { const char*n0=(const char*)A0+4096,*n1=(const char*)A1+4096;   // the NEXT 256-block of both row groups: all 2 x 64 lines
        if(sb+1==nb){ n0=(const char*)Wt+(((g+2)*nb)*4)*1024; n1=(const char*)Wt+(((g+3)*nb)*4)*1024; }
        for(int L=0;L<4096;L+=64){ _mm_prefetch(n0+L,_MM_HINT_T0); _mm_prefetch(n1+L,_MM_HINT_T0); } }
      for(int j=0;j<NJ;j+=2){
        _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
        for(int c=0;c<4;c++){ const int8_t*xb=xs+(c*NJ+j)*1024;
          _tile_loadd(0,A0+1024*c,64); _tile_loadd(2,xb,64); _tile_dpbssd(4,0,2);
          _tile_loadd(3,xb+1024,64); _tile_dpbssd(5,0,3);
          _tile_loadd(1,A1+1024*c,64); _tile_dpbssd(6,1,2); _tile_dpbssd(7,1,3); }
        _tile_stored(4,Cs[0],64); _tile_stored(5,Cs[1],64); _tile_stored(6,Cs[2],64); _tile_stored(7,Cs[3],64);
        __m512 sx0=_mm512_loadu_ps(sxb+16*j), sx1=_mm512_loadu_ps(sxb+16*(j+1));
        for(int n=0;n<16;n++){ float*a00=acc+n*B+16*j,*a01=a00+16,*a10=acc+(16+n)*B+16*j,*a11=a10+16; __m512 w0=_mm512_set1_ps(s0[n]),w1=_mm512_set1_ps(s1[n]);
          __m512 c00=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[0]+16*n)),_mm512_mul_ps(sx0,w0));
          __m512 c01=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[1]+16*n)),_mm512_mul_ps(sx1,w0));
          __m512 c10=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[2]+16*n)),_mm512_mul_ps(sx0,w1));
          __m512 c11=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[3]+16*n)),_mm512_mul_ps(sx1,w1));
          if(sb){ c00=_mm512_add_ps(c00,_mm512_loadu_ps(a00)); c01=_mm512_add_ps(c01,_mm512_loadu_ps(a01)); c10=_mm512_add_ps(c10,_mm512_loadu_ps(a10)); c11=_mm512_add_ps(c11,_mm512_loadu_ps(a11)); }
          _mm512_storeu_ps(a00,c00); _mm512_storeu_ps(a01,c01); _mm512_storeu_ps(a10,c10); _mm512_storeu_ps(a11,c11); } }
    }
    for(int t=0;t<Tvalid;t++){ float*dst=y+(long)t*ldy+g*16; __m512i ix=_mm512_set_epi32(15*B,14*B,13*B,12*B,11*B,10*B,9*B,8*B,7*B,6*B,5*B,4*B,3*B,2*B,B,0);
      _mm512_storeu_ps(dst,_mm512_i32gather_ps(ix,acc+t,4)); _mm512_storeu_ps(dst+16,_mm512_i32gather_ps(ix,acc+16*B+t,4)); }
  }
}

// ---- kernel 6: kernel 4 + (a) RB row-pairs blocked inside each 256-block so the activation panel for that block
// (4 x NJ x 1 KB) is reused RB times from L2, and (b) the float rescale of step i software-pipelined into the
// TDPBSSD stream of step i+1 (4 rows after each K-chunk), so AVX-512 and AMX work at the same time.
// Output is token-major: y[t*ldy + row] (what the engine consumes).
#define RB 8
typedef struct { float*a; const float*s0,*s1; const float*sx; int j, first, B; } pend6_t;
static inline void rescale4(const int32_t (*Cs)[256], const pend6_t*p, int n0){
  const __m512 sx0=_mm512_loadu_ps(p->sx+16*p->j), sx1=_mm512_loadu_ps(p->sx+16*(p->j+1));
  for(int n=n0;n<n0+4;n++){ float*a00=p->a+n*p->B+16*p->j,*a01=a00+16,*a10=p->a+(16+n)*p->B+16*p->j,*a11=a10+16;
    const __m512 w0=_mm512_set1_ps(p->s0[n]), w1=_mm512_set1_ps(p->s1[n]);
    __m512 c00=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[0]+16*n)),_mm512_mul_ps(sx0,w0));
    __m512 c01=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[1]+16*n)),_mm512_mul_ps(sx1,w0));
    __m512 c10=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[2]+16*n)),_mm512_mul_ps(sx0,w1));
    __m512 c11=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[3]+16*n)),_mm512_mul_ps(sx1,w1));
    if(!p->first){ c00=_mm512_add_ps(c00,_mm512_loadu_ps(a00)); c01=_mm512_add_ps(c01,_mm512_loadu_ps(a01)); c10=_mm512_add_ps(c10,_mm512_loadu_ps(a10)); c11=_mm512_add_ps(c11,_mm512_loadu_ps(a11)); }
    _mm512_storeu_ps(a00,c00); _mm512_storeu_ps(a01,c01); _mm512_storeu_ps(a10,c10); _mm512_storeu_ps(a11,c11); } }
// acc: caller scratch of RB*32*B floats
void amx_i8_gemm6_tm(const int8_t*Wt,const float*sw,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid){
  const int B=NJ*16; int32_t Cs[2][4][256] __attribute__((aligned(64))); int cur=0, have=0; pend6_t pend;
  for(long pb=p0; pb<p1; pb+=RB){ const long pe = pb+RB<p1 ? pb+RB : p1;
    for(long sb=0; sb<nb; sb++){
      const int8_t*xs=(AMX_ABL==12||AMX_ABL==13)?xv:xv+sb*4*NJ*1024; const float*sxb=sx+sb*B;
      for(long p=pb; p<pe; p++){ const long g=2*p;
        const int8_t*A0=AMX_ABL==13?Wt:Wt+((g*nb+sb)*4)*1024, *A1=AMX_ABL==13?Wt+4096:Wt+(((g+1)*nb+sb)*4)*1024; const float*s0=sw+(g*nb+sb)*16,*s1=sw+((g+1)*nb+sb)*16;
        if(AMX_ABL!=14){ const char*n0=(const char*)A0+4096,*n1=(const char*)A1+4096; for(int L=0;L<4096;L+=256){ _mm_prefetch(n0+L,_MM_HINT_T0); _mm_prefetch(n1+L,_MM_HINT_T0); _mm_prefetch(n0+L+128,_MM_HINT_T0); _mm_prefetch(n1+L+128,_MM_HINT_T0); } }
        float*a=acc+(p-pb)*32*B;
        for(int j=0;j<NJ;j+=2){
          _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
          for(int c=0;c<4;c++){ const int8_t*xb=(AMX_ABL==12||AMX_ABL==13)?xs+c*2048:xs+(c*NJ+j)*1024;
            _tile_loadd(0,A0+1024*c,64); _tile_loadd(2,xb,64); _tile_dpbssd(4,0,2);
            _tile_loadd(3,xb+1024,64); _tile_dpbssd(5,0,3);
            _tile_loadd(1,A1+1024*c,64); _tile_dpbssd(6,1,2); _tile_dpbssd(7,1,3);
            if(have && AMX_ABL!=11) rescale4((const int32_t(*)[256])Cs[cur^1],&pend,4*c); }        // previous step, while AMX works
          _tile_stored(4,Cs[cur][0],64); _tile_stored(5,Cs[cur][1],64); _tile_stored(6,Cs[cur][2],64); _tile_stored(7,Cs[cur][3],64);
          pend=(pend6_t){a,s0,s1,sxb,j,sb==0,B}; have=1; cur^=1; }
      }
    }
    if(have){ for(int n0=0;n0<16;n0+=4) rescale4((const int32_t(*)[256])Cs[cur^1],&pend,n0); have=0; }
    for(long p=pb;p<pe;p++){ const float*a=acc+(p-pb)*32*B; const __m512i ix=_mm512_mullo_epi32(_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0),_mm512_set1_epi32(B));
      for(int t=0;t<Tvalid;t++){ float*dst=y+(long)t*ldy+2*p*16; _mm512_storeu_ps(dst,_mm512_i32gather_ps(ix,a+t,4)); _mm512_storeu_ps(dst+16,_mm512_i32gather_ps(ix,a+16*B+t,4)); } }
  }
}

// ---- kernel 7: cache-level loop order. For a block of RB row-pairs (weights for all K kept in L2, <= ~1 MB):
//   for each token pair (32 tokens): for each 256-block: for each row pair in the block: 16 TDPBSSD
// The float accumulator for (block x 32 tokens) is RB*4 KB and lives in L1; the activation tiles for one
// (256-block, token pair) are 8 KB and are reused RB times from L1; the rescale of step i is interleaved into
// the TDP stream of step i+1 (overlap verified in bench/amxsched4.c: 83% of peak with rescale vs 84% without).
int AMX_RBCAP=64;
typedef struct { float*a; const float*s0,*s1; const float*sx; int first; int ld; } pend7_t;
static inline void rescale7(const int32_t (*Cs)[256], const pend7_t*p, int n0){
  const __m512 sx0=_mm512_loadu_ps(p->sx), sx1=_mm512_loadu_ps(p->sx+16);
  const int ld = p->ld ? p->ld : 32;
  for(int n=n0;n<n0+4;n++){ float*a=p->a+n*ld, *b=p->a+(16+n)*ld; const __m512 w0=_mm512_set1_ps(p->s0[n]), w1=_mm512_set1_ps(p->s1[n]);
    __m512 c00=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[0]+16*n)),_mm512_mul_ps(sx0,w0));
    __m512 c01=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[1]+16*n)),_mm512_mul_ps(sx1,w0));
    __m512 c10=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[2]+16*n)),_mm512_mul_ps(sx0,w1));
    __m512 c11=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[3]+16*n)),_mm512_mul_ps(sx1,w1));
    if(!p->first){ c00=_mm512_add_ps(c00,_mm512_load_ps(a)); c01=_mm512_add_ps(c01,_mm512_load_ps(a+16)); c10=_mm512_add_ps(c10,_mm512_load_ps(b)); c11=_mm512_add_ps(c11,_mm512_load_ps(b+16)); }
    _mm512_store_ps(a,c00); _mm512_store_ps(a+16,c01); _mm512_store_ps(b,c10); _mm512_store_ps(b+16,c11); } }
// acc: caller scratch, >= 64*32*32 floats (aligned 64)
void amx_i8_gemm7_tm(const int8_t*Wt,const float*sw,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid){
  const int B=NJ*16; int32_t Cs[2][4][256] __attribute__((aligned(64))); int cur=0, have=0; pend7_t pend;
  long RBk = (1L<<20)/(8192*nb); if(RBk<1) RBk=1; if(RBk>AMX_RBCAP) RBk=AMX_RBCAP;
  const __m512i ix=_mm512_mullo_epi32(_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0),_mm512_set1_epi32(32));
  for(long pb=p0; pb<p1; pb+=RBk){ const long pe = pb+RBk<p1 ? pb+RBk : p1;
    for(int j=0;j<NJ;j+=2){
      for(long sb=0; sb<nb; sb++){
        const int8_t*xs=(AMX_ABL==21||AMX_ABL==23)?xv:xv+sb*4*NJ*1024; const float*sxb=sx+sb*B+16*j;
        for(long p=pb; p<pe; p++){ const long g=2*p;
          const int8_t*A0=(AMX_ABL==22||AMX_ABL==23)?Wt:Wt+((g*nb+sb)*4)*1024, *A1=(AMX_ABL==22||AMX_ABL==23)?Wt+4096:Wt+(((g+1)*nb+sb)*4)*1024; const float*s0=sw+(g*nb+sb)*16,*s1=sw+((g+1)*nb+sb)*16;
          if(j==0 && AMX_ABL!=25 && AMX_ABL!=27){ const char*n0=(const char*)A0+4096,*n1=(const char*)A1+4096; for(int L=0;L<4096;L+=256){ _mm_prefetch(n0+L,_MM_HINT_T1); _mm_prefetch(n1+L,_MM_HINT_T1); _mm_prefetch(n0+L+128,_MM_HINT_T1); _mm_prefetch(n1+L+128,_MM_HINT_T1);} }
          _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
          for(int c=0;c<4;c++){ const int8_t*xb=(AMX_ABL==21||AMX_ABL==23)?xs+c*2048:xs+(c*NJ+j)*1024;
            if(AMX_ABL==30||AMX_ABL==31) _tile_stream_loadd(0,A0+1024*c,64); else _tile_loadd(0,A0+1024*c,64); if(AMX_ABL==31||AMX_ABL==32) _tile_stream_loadd(2,xb,64); else _tile_loadd(2,xb,64); _tile_dpbssd(4,0,2);
            if(AMX_ABL==31||AMX_ABL==32) _tile_stream_loadd(3,xb+1024,64); else _tile_loadd(3,xb+1024,64); _tile_dpbssd(5,0,3);
            if(AMX_ABL==30||AMX_ABL==31) _tile_stream_loadd(1,A1+1024*c,64); else _tile_loadd(1,A1+1024*c,64); _tile_dpbssd(6,1,2); _tile_dpbssd(7,1,3);
            if(have && AMX_ABL!=24) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,4*c); }
          _tile_stored(4,Cs[cur][0],64); _tile_stored(5,Cs[cur][1],64); _tile_stored(6,Cs[cur][2],64); _tile_stored(7,Cs[cur][3],64);
          pend=(pend7_t){acc+(p-pb)*1024,s0,s1,sxb,sb==0}; have=1; cur^=1; }
      }
      if(have){ for(int n0=0;n0<16;n0+=4) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,n0); have=0; }
      if(AMX_ABL!=26 && AMX_ABL!=27) for(long p=pb;p<pe;p++){ const float*a=acc+(p-pb)*1024;     // [32 rows][32 tokens] -> token-major rows
        for(int tt=0;tt<32;tt++){ int t=16*j+tt; if(t>=Tvalid) break; float*dst=y+(long)t*ldy+2*p*16;
          _mm512_storeu_ps(dst,_mm512_i32gather_ps(ix,a+tt,4)); _mm512_storeu_ps(dst+16,_mm512_i32gather_ps(ix,a+16*32+tt,4)); } }
    }
  }
}


// ---- kernel 8 = kernel 7 + next row pair's A tiles prefetched into L1 during the current 16 TDPs
int AMX_PF1=32;
void amx_i8_gemm8_tm(const int8_t*Wt,const float*sw,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid){
  const int B=NJ*16; int32_t Cs[2][4][256] __attribute__((aligned(64))); int cur=0, have=0; pend7_t pend;
  long RBk = (1L<<20)/(8192*nb); if(RBk<1) RBk=1; if(RBk>64) RBk=64;
  const __m512i ix=_mm512_mullo_epi32(_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0),_mm512_set1_epi32(32));
  for(long pb=p0; pb<p1; pb+=RBk){ const long pe = pb+RBk<p1 ? pb+RBk : p1;
    for(int j=0;j<NJ;j+=2){
      for(long sb=0; sb<nb; sb++){
        const int8_t*xs=xv+sb*4*NJ*1024; const float*sxb=sx+sb*B+16*j;
        for(long p=pb; p<pe; p++){ const long g=2*p;
          const int8_t*A0=Wt+((g*nb+sb)*4)*1024, *A1=Wt+(((g+1)*nb+sb)*4)*1024; const float*s0=sw+(g*nb+sb)*16,*s1=sw+((g+1)*nb+sb)*16;
          if(j==0){ const char*n0=(const char*)A0+4096,*n1=(const char*)A1+4096; for(int L=0;L<4096;L+=256){ _mm_prefetch(n0+L,_MM_HINT_T1); _mm_prefetch(n1+L,_MM_HINT_T1); _mm_prefetch(n0+L+128,_MM_HINT_T1); _mm_prefetch(n1+L+128,_MM_HINT_T1);} }
          _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
          const char*nx; { long pn=p+1, sbn=sb; if(pn>=pe){ pn=pb; sbn=sb+1; } if(sbn<nb){ nx=(const char*)(Wt+((2*pn*nb+sbn)*4)*1024); } else nx=0; }
          const char*nx1 = nx ? nx + (long)nb*4*1024 : 0;
          for(int c=0;c<4;c++){ const int8_t*xb=xs+(c*NJ+j)*1024;
            if(nx){ for(int L=0;L<1024;L+=64){ _mm_prefetch(nx+1024*c+L,_MM_HINT_T0); _mm_prefetch(nx1+1024*c+L,_MM_HINT_T0); } }
            _tile_loadd(0,A0+1024*c,64); _tile_loadd(2,xb,64); _tile_dpbssd(4,0,2);
            _tile_loadd(3,xb+1024,64); _tile_dpbssd(5,0,3);
            _tile_loadd(1,A1+1024*c,64); _tile_dpbssd(6,1,2); _tile_dpbssd(7,1,3);
            if(have) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,4*c); }
          _tile_stored(4,Cs[cur][0],64); _tile_stored(5,Cs[cur][1],64); _tile_stored(6,Cs[cur][2],64); _tile_stored(7,Cs[cur][3],64);
          pend=(pend7_t){acc+(p-pb)*1024,s0,s1,sxb,sb==0}; have=1; cur^=1; }
      }
      if(have){ for(int n0=0;n0<16;n0+=4) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,n0); have=0; }
      for(long p=pb;p<pe;p++){ const float*a=acc+(p-pb)*1024;     // [32 rows][32 tokens] -> token-major rows
        for(int tt=0;tt<32;tt++){ int t=16*j+tt; if(t>=Tvalid) break; float*dst=y+(long)t*ldy+2*p*16;
          _mm512_storeu_ps(dst,_mm512_i32gather_ps(ix,a+tt,4)); _mm512_storeu_ps(dst+16,_mm512_i32gather_ps(ix,a+16*32+tt,4)); } }
    }
  }
}


// ---- kernel 9: 1x4 blocking. tmm0 = A (16 rows x 64 k, from L2), tmm1-3 = B tiles (rotating), tmm4-7 = C for
// 64 tokens. Per (row group, 256-block, token quad): 4 A loads + 16 B loads (L1) for 16 TDPBSSD -> half the
// L2-sourced tile traffic of 2x2. Accumulator per (row group, token quad) = 16 x 64 floats = 4 KB.
typedef struct { float*a; const float*s; const float*sx; int first; } pend9_t;
static inline void rescale9(const int32_t (*Cs)[256], const pend9_t*p, int n0){
  const __m512 x0=_mm512_loadu_ps(p->sx), x1=_mm512_loadu_ps(p->sx+16), x2=_mm512_loadu_ps(p->sx+32), x3=_mm512_loadu_ps(p->sx+48);
  for(int n=n0;n<n0+4;n++){ float*a=p->a+n*64; const __m512 w=_mm512_set1_ps(p->s[n]);
    __m512 c0=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[0]+16*n)),_mm512_mul_ps(x0,w));
    __m512 c1=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[1]+16*n)),_mm512_mul_ps(x1,w));
    __m512 c2=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[2]+16*n)),_mm512_mul_ps(x2,w));
    __m512 c3=_mm512_mul_ps(_mm512_cvtepi32_ps(_mm512_load_si512(Cs[3]+16*n)),_mm512_mul_ps(x3,w));
    if(!p->first){ c0=_mm512_add_ps(c0,_mm512_load_ps(a)); c1=_mm512_add_ps(c1,_mm512_load_ps(a+16)); c2=_mm512_add_ps(c2,_mm512_load_ps(a+32)); c3=_mm512_add_ps(c3,_mm512_load_ps(a+48)); }
    _mm512_store_ps(a,c0); _mm512_store_ps(a+16,c1); _mm512_store_ps(a+32,c2); _mm512_store_ps(a+48,c3); } }
int AMX_RB9=4;
// rows [g0,g1) in units of 16 (row groups); NJ multiple of 4 (B multiple of 64)
void amx_i8_gemm9_tm(const int8_t*Wt,const float*sw,long nb,long g0,long g1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid){
  const int B=NJ*16; int32_t Cs[2][4][256] __attribute__((aligned(64))); int cur=0, have=0; pend9_t pend;
  long RBk=(1L<<20)/(4096*nb); if(RBk<1) RBk=1; if(RBk>AMX_RB9) RBk=AMX_RB9;
  const __m512i ix=_mm512_mullo_epi32(_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0),_mm512_set1_epi32(64));
  for(long gb=g0; gb<g1; gb+=RBk){ const long ge = gb+RBk<g1 ? gb+RBk : g1;
    for(int j=0;j<NJ;j+=4){
      for(long sb=0; sb<nb; sb++){
        const int8_t*xs=xv+sb*4*NJ*1024; const float*sxb=sx+sb*B+16*j;
        for(long g=gb; g<ge; g++){
          const int8_t*A=Wt+((g*nb+sb)*4)*1024; const float*s=sw+(g*nb+sb)*16;
          if(j==0){ const char*n0=(const char*)A+4096; for(int L=0;L<4096;L+=128){ _mm_prefetch(n0+L,_MM_HINT_T1); _mm_prefetch(n0+L+64,_MM_HINT_T1); } }
          _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
          for(int c=0;c<4;c++){ const int8_t*xb=xs+(c*NJ+j)*1024;
            _tile_loadd(0,A+1024*c,64);
            _tile_loadd(1,xb,64);      _tile_dpbssd(4,0,1);
            _tile_loadd(2,xb+1024,64); _tile_dpbssd(5,0,2);
            _tile_loadd(3,xb+2048,64); _tile_dpbssd(6,0,3);
            _tile_loadd(1,xb+3072,64); _tile_dpbssd(7,0,1);
            if(have) rescale9((const int32_t(*)[256])Cs[cur^1],&pend,4*c); }
          _tile_stored(4,Cs[cur][0],64); _tile_stored(5,Cs[cur][1],64); _tile_stored(6,Cs[cur][2],64); _tile_stored(7,Cs[cur][3],64);
          pend=(pend9_t){acc+(g-gb)*1024,s,sxb,sb==0}; have=1; cur^=1; }
      }
      if(have){ for(int n0=0;n0<16;n0+=4) rescale9((const int32_t(*)[256])Cs[cur^1],&pend,n0); have=0; }
      for(long g=gb;g<ge;g++){ const float*a=acc+(g-gb)*1024;   // [16 rows][64 tokens]
        for(int tt=0;tt<64;tt++){ int t=16*j+tt; if(t>=Tvalid) break; _mm512_storeu_ps(y+(long)t*ldy+g*16,_mm512_i32gather_ps(ix,a+tt,4)); } }
    }
  }
}

// ---- kernel 10: kernel 7 on a "panel" layout. Weights are re-laid so kernel 7's visiting order is ONE
// sequential stream: [block of RB row pairs][256-block sb][row pair in block][A0 4 KB | A1 4 KB].
// Blocks are global (from row pair 0, size RB = 1 MB / (8 KB * nb), capped); threads take whole blocks.
long amx_panel_rb(long nb,long P,int nthreads){ long rb=(1L<<20)/(8192*nb); if(rb<1)rb=1; if(rb>8)rb=8; long per=(P+nthreads-1)/nthreads; if(rb>per)rb=per; if(rb<1)rb=1; return rb; }
void amx_panelize(const int8_t*Wt,long nb,long P,long rb,int8_t*Wp,long b0,long b1){
  for(long b=b0;b<b1;b++){ long pb=b*rb, pe=pb+rb<P?pb+rb:P, sz=pe-pb;
    for(long sb=0;sb<nb;sb++) for(long i=0;i<sz;i++){ long g=2*(pb+i); int8_t*dst=Wp+(pb*nb+sb*sz+i)*8192;
      memcpy(dst,Wt+((g*nb+sb)*4)*1024,4096); memcpy(dst+4096,Wt+(((g+1)*nb+sb)*4)*1024,4096); } } }
void amx_i8_gemm10_tm(const int8_t*Wp,const float*sw,long nb,long P,long rb,long b0,long b1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid){
  const int B=NJ*16; int32_t Cs[2][4][256] __attribute__((aligned(64))); int cur=0, have=0; pend7_t pend;
  const __m512i ix=_mm512_mullo_epi32(_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0),_mm512_set1_epi32(32));
  for(long b=b0;b<b1;b++){ const long pb=b*rb, pe=pb+rb<P?pb+rb:P, sz=pe-pb; const int8_t*panel=Wp+pb*nb*8192;
    for(int j=0;j<NJ;j+=2){
      for(long sb=0; sb<nb; sb++){
        const int8_t*xs=xv+sb*4*NJ*1024; const float*sxb=sx+sb*B+16*j;
        for(long i=0;i<sz;i++){ const long p=pb+i, g=2*p;
          const int8_t*A0=panel+(sb*sz+i)*8192, *A1=A0+4096; const float*s0=sw+(g*nb+sb)*16,*s1=sw+((g+1)*nb+sb)*16;
          if(j==0){ const char*n0=(const char*)A0+8192*sz; for(int L=0;L<8192;L+=256){ _mm_prefetch(n0+L,_MM_HINT_T1); _mm_prefetch(n0+L+128,_MM_HINT_T1);} }
          _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
          for(int c=0;c<4;c++){ const int8_t*xb=xs+(c*NJ+j)*1024;
            _tile_loadd(0,A0+1024*c,64); _tile_loadd(2,xb,64); _tile_dpbssd(4,0,2);
            _tile_loadd(3,xb+1024,64); _tile_dpbssd(5,0,3);
            _tile_loadd(1,A1+1024*c,64); _tile_dpbssd(6,1,2); _tile_dpbssd(7,1,3);
            if(have) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,4*c); }
          _tile_stored(4,Cs[cur][0],64); _tile_stored(5,Cs[cur][1],64); _tile_stored(6,Cs[cur][2],64); _tile_stored(7,Cs[cur][3],64);
          pend=(pend7_t){acc+i*1024,s0,s1,sxb,sb==0}; have=1; cur^=1; }
      }
      if(have){ for(int n0=0;n0<16;n0+=4) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,n0); have=0; }
      for(long i=0;i<sz;i++){ const float*a=acc+i*1024; const long p=pb+i;
        for(int tt=0;tt<32;tt++){ int t=16*j+tt; if(t>=Tvalid) break; float*dst=y+(long)t*ldy+2*p*16;
          _mm512_storeu_ps(dst,_mm512_i32gather_ps(ix,a+tt,4)); _mm512_storeu_ps(dst+16,_mm512_i32gather_ps(ix,a+16*32+tt,4)); } }
    }
  }
}


// ---- kernel 11 = kernel 7 + next row-pair block (contiguous, <= 1 MB) prefetched into L2 spread over the current
// block's 16 sweeps (no just-in-time DRAM waits on the first sweep) + TILELOADDT1 for the weight tiles.
int AMX_PFL=8, AMX_PFH=2;
void amx_i8_gemm11_tm(const int8_t*Wt,const float*sw,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid){
  const int B=NJ*16; int32_t Cs[2][4][256] __attribute__((aligned(64))); int cur=0, have=0; pend7_t pend;
  long RBk = (1L<<20)/(8192*nb); if(RBk<1) RBk=1; if(RBk>AMX_RBCAP) RBk=AMX_RBCAP;
  const __m512i ix=_mm512_mullo_epi32(_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0),_mm512_set1_epi32(32));
  for(long pb=p0; pb<p1; pb+=RBk){ const long pe = pb+RBk<p1 ? pb+RBk : p1;
    const char*nxt=(const char*)(Wt+((2*pe)*nb*4)*1024); long nxt_len = pe<p1 ? ((pe+RBk<p1?pe+RBk:p1)-pe)*2*nb*4096 : 0, nxt_cur=0;
    for(int j=0;j<NJ;j+=2){
      for(long sb=0; sb<nb; sb++){
        const int8_t*xs=(AMX_ABL==21||AMX_ABL==23)?xv:xv+sb*4*NJ*1024; const float*sxb=sx+sb*B+16*j;
        for(long p=pb; p<pe; p++){ const long g=2*p;
          const int8_t*A0=(AMX_ABL==22||AMX_ABL==23)?Wt:Wt+((g*nb+sb)*4)*1024, *A1=(AMX_ABL==22||AMX_ABL==23)?Wt+4096:Wt+(((g+1)*nb+sb)*4)*1024; const float*s0=sw+(g*nb+sb)*16,*s1=sw+((g+1)*nb+sb)*16;
          for(int q=0;q<AMX_PFL && nxt_cur<nxt_len;q++,nxt_cur+=64){ if(AMX_PFH==2) _mm_prefetch(nxt+nxt_cur,_MM_HINT_T1); else _mm_prefetch(nxt+nxt_cur,_MM_HINT_T2); }
          if(j==0 && pb==p0){ const char*n0=(const char*)A0+4096,*n1=(const char*)A1+4096; for(int L=0;L<4096;L+=256){ _mm_prefetch(n0+L,_MM_HINT_T1); _mm_prefetch(n1+L,_MM_HINT_T1); _mm_prefetch(n0+L+128,_MM_HINT_T1); _mm_prefetch(n1+L+128,_MM_HINT_T1);} }
          _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
          for(int c=0;c<4;c++){ const int8_t*xb=(AMX_ABL==21||AMX_ABL==23)?xs+c*2048:xs+(c*NJ+j)*1024;
            if(AMX_ABL!=40) _tile_stream_loadd(0,A0+1024*c,64); else _tile_loadd(0,A0+1024*c,64); if(AMX_ABL==31||AMX_ABL==32) _tile_stream_loadd(2,xb,64); else _tile_loadd(2,xb,64); _tile_dpbssd(4,0,2);
            if(AMX_ABL==31||AMX_ABL==32) _tile_stream_loadd(3,xb+1024,64); else _tile_loadd(3,xb+1024,64); _tile_dpbssd(5,0,3);
            if(AMX_ABL!=40) _tile_stream_loadd(1,A1+1024*c,64); else _tile_loadd(1,A1+1024*c,64); _tile_dpbssd(6,1,2); _tile_dpbssd(7,1,3);
            if(have && AMX_ABL!=24) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,4*c); }
          _tile_stored(4,Cs[cur][0],64); _tile_stored(5,Cs[cur][1],64); _tile_stored(6,Cs[cur][2],64); _tile_stored(7,Cs[cur][3],64);
          pend=(pend7_t){acc+(p-pb)*1024,s0,s1,sxb,sb==0}; have=1; cur^=1; }
      }
      if(have){ for(int n0=0;n0<16;n0+=4) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,n0); have=0; }
      if(AMX_ABL!=26 && AMX_ABL!=27) for(long p=pb;p<pe;p++){ const float*a=acc+(p-pb)*1024;     // [32 rows][32 tokens] -> token-major rows
        for(int tt=0;tt<32;tt++){ int t=16*j+tt; if(t>=Tvalid) break; float*dst=y+(long)t*ldy+2*p*16;
          _mm512_storeu_ps(dst,_mm512_i32gather_ps(ix,a+tt,4)); _mm512_storeu_ps(dst+16,_mm512_i32gather_ps(ix,a+16*32+tt,4)); } }
    }
  }
}

// ---- kernel 12: decode-to-L1. Native 4-bit Q4_K weights stream from DRAM (half the bytes of the int8 copy); the
// assembly decoder (q4k_dec_group) writes each (row pair, 256-block) as 8 KB of int8 A tiles into an L1 double
// buffer; AMX consumes them from L1 (never from L2). Accumulator per row pair = 32 rows x B floats (B <= 64 -> <= 8 KB,
// L1). Rescale of the previous step interleaved into the TDP stream. Token-major output. For decode-sized batches.
void amx_q4k_gemm12_tm(const uint8_t*W,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid){
  const int B=NJ*16; int32_t Cs[2][4][256] __attribute__((aligned(64))); static __thread int8_t At[2][8192] __attribute__((aligned(64)));
  static __thread float swb[2][32]; int cur=0, have=0, ab=0; pend7_t pend;
  const __m512i ix=_mm512_mullo_epi32(_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0),_mm512_set1_epi32(B));
  for(long p=p0; p<p1; p++){ const long g=2*p; float*a=acc;   // [32 rows][B tokens]
    q4k_dec_group(W+((g*16)*nb)*144,nb*144,At[ab],swb[ab]); q4k_dec_group(W+(((g+1)*16)*nb)*144,nb*144,At[ab]+4096,swb[ab]+16);
    for(long sb=0; sb<nb; sb++){
      const int8_t*A0=At[ab], *A1=At[ab]+4096; const float*s0=swb[ab], *s1=swb[ab]+16; const int8_t*xs=xv+sb*4*NJ*1024; const float*sxb=sx+sb*B;
      for(int j=0;j<NJ;j+=2){
        _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
        for(int c=0;c<4;c++){ const int8_t*xb=xs+(c*NJ+j)*1024;
          _tile_loadd(0,A0+1024*c,64); _tile_loadd(2,xb,64); _tile_dpbssd(4,0,2);
          _tile_loadd(3,xb+1024,64); _tile_dpbssd(5,0,3);
          _tile_loadd(1,A1+1024*c,64); _tile_dpbssd(6,1,2); _tile_dpbssd(7,1,3);
          if(have) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,4*c); }
        _tile_stored(4,Cs[cur][0],64); _tile_stored(5,Cs[cur][1],64); _tile_stored(6,Cs[cur][2],64); _tile_stored(7,Cs[cur][3],64);
        // pend7_t indexes the accumulator as [32 rows][32 cols]; give it the j-th 32-token slice of a [32][B] layout via a temp view
        pend=(pend7_t){a+16*j,s0,s1,sxb+16*j,sb==0,B}; have=1; cur^=1;
        if(j==0 && sb+1<nb){ q4k_dec_group(W+((g*16)*nb+sb+1)*144,nb*144,At[ab^1],swb[ab^1]); q4k_dec_group(W+(((g+1)*16)*nb+sb+1)*144,nb*144,At[ab^1]+4096,swb[ab^1]+16); }
      }
      ab^=1;
    }
    if(have){ for(int n0=0;n0<16;n0+=4) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,n0); have=0; }
    for(int t=0;t<Tvalid;t++){ float*dst=y+(long)t*ldy+g*16; _mm512_storeu_ps(dst,_mm512_i32gather_ps(ix,a+t,4)); _mm512_storeu_ps(dst+16,_mm512_i32gather_ps(ix,a+16*B+t,4)); }
  }
}

// ---- precomputed decoder constants (same float ops as q4kdec.asm -> bit-identical int8 tiles)
void q4k_dec_group_pc(const uint8_t*blk0,long row_stride,const int16_t*cst0,long cst_row_stride,int8_t*out);
void q4k_precompute(const uint8_t*W,long nb,long r0,long r1,int16_t*cst,float*sw){   // cst: [row][sb][16], sw: [row][sb]
  for(long r=r0;r<r1;r++) for(long sb=0;sb<nb;sb++){ const uint8_t*blk=W+(r*nb+sb)*144,*s=blk+4; float d=_cvtsh_ss(rd16(blk)), dm=_cvtsh_ss(rd16(blk+2)); float SC[8],MN[8],mx=0;
    for(int j=0;j<8;j++){ int a,b; if(j<4){a=s[j]&63;b=s[j+4]&63;} else {a=(s[j+4]&0xF)|((s[j-4]>>6)<<4); b=(s[j+4]>>4)|((s[j]>>6)<<4);}
      SC[j]=(float)a*d; MN[j]=(float)b*dm; float hi=fabsf(15.f*SC[j]-MN[j]), lo=fabsf(MN[j]); float m2=hi>lo?hi:lo; if(m2>mx)mx=m2; }
    sw[r*nb+sb]=mx*0.007874015748031496f; float inv=16256.f/(mx>1e-30f?mx:1e-30f); int16_t*c=cst+(r*nb+sb)*16;
    for(int j=0;j<8;j++){ c[j]=(int16_t)lrintf(SC[j]*inv); c[8+j]=(int16_t)(lrintf(MN[j]*inv)-64); } } }
// kernel 12pc: kernel 12 with the precomputed-constant decoder
void amx_q4k_gemm12pc_tm(const uint8_t*W,const int16_t*cst,const float*swall,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid){
  const int B=NJ*16; int32_t Cs[2][4][256] __attribute__((aligned(64))); static __thread int8_t At[2][8192] __attribute__((aligned(64)));
  static __thread float swb[2][32]; int cur=0, have=0, ab=0; pend7_t pend;
  const __m512i ix=_mm512_mullo_epi32(_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0),_mm512_set1_epi32(B));
  #define DEC2(bufi,sbi) do{ q4k_dec_group_pc(W+((g*16)*nb+(sbi))*144,nb*144,cst+((g*16)*nb+(sbi))*16,nb*32,At[bufi]); q4k_dec_group_pc(W+(((g+1)*16)*nb+(sbi))*144,nb*144,cst+(((g+1)*16)*nb+(sbi))*16,nb*32,At[bufi]+4096); \
    for(int n=0;n<16;n++){ swb[bufi][n]=swall[(g*16+n)*nb+(sbi)]; swb[bufi][16+n]=swall[((g+1)*16+n)*nb+(sbi)]; } }while(0)
  for(long p=p0; p<p1; p++){ const long g=2*p; float*a=acc;
    DEC2(ab,0);
    for(long sb=0; sb<nb; sb++){
      const int8_t*A0=At[ab], *A1=At[ab]+4096; const float*s0=swb[ab], *s1=swb[ab]+16; const int8_t*xs=xv+sb*4*NJ*1024; const float*sxb=sx+sb*B;
      for(int j=0;j<NJ;j+=2){
        _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
        for(int c=0;c<4;c++){ const int8_t*xb=xs+(c*NJ+j)*1024;
          _tile_loadd(0,A0+1024*c,64); _tile_loadd(2,xb,64); _tile_dpbssd(4,0,2);
          _tile_loadd(3,xb+1024,64); _tile_dpbssd(5,0,3);
          _tile_loadd(1,A1+1024*c,64); _tile_dpbssd(6,1,2); _tile_dpbssd(7,1,3);
          if(have) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,4*c); }
        _tile_stored(4,Cs[cur][0],64); _tile_stored(5,Cs[cur][1],64); _tile_stored(6,Cs[cur][2],64); _tile_stored(7,Cs[cur][3],64);
        pend=(pend7_t){a+16*j,s0,s1,sxb+16*j,sb==0,B}; have=1; cur^=1;
        if(j==0 && sb+1<nb) DEC2(ab^1,sb+1);
      }
      ab^=1;
    }
    if(have){ for(int n0=0;n0<16;n0+=4) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,n0); have=0; }
    for(int t=0;t<Tvalid;t++){ float*dst=y+(long)t*ldy+g*16; _mm512_storeu_ps(dst,_mm512_i32gather_ps(ix,a+t,4)); _mm512_storeu_ps(dst+16,_mm512_i32gather_ps(ix,a+16*B+t,4)); }
  }
  #undef DEC2
}

// ---- "Q4P" panel layout (built at load): per (row group g, 256-block sb) one contiguous 2,624 B record:
//   16 rows x 128 B nibbles | 16 rows x 32 B decoder constants | 16 floats grid steps.   164 B per 256 weights.
#define Q4P_REC 2624
void q4p_build(const uint8_t*W,const int16_t*cst,const float*sw,long nb,long g0,long g1,uint8_t*P){
  for(long g=g0;g<g1;g++) for(long sb=0;sb<nb;sb++){ uint8_t*r=P+(g*nb+sb)*Q4P_REC;
    for(int n=0;n<16;n++){ long row=g*16+n; memcpy(r+128*n,W+(row*nb+sb)*144+16,128); memcpy(r+2048+32*n,cst+(row*nb+sb)*16,32); memcpy(r+2560+4*n,sw+row*nb+sb,4); } } }
// kernel 14: kernel 12pc reading the Q4P panels (one sequential stream per row group)
void amx_q4p_gemm14_tm(const uint8_t*P,long nb,long p0,long p1,const int8_t*xv,const float*sx,int NJ,float*y,long ldy,float*acc,int Tvalid){
  const int B=NJ*16; int32_t Cs[2][4][256] __attribute__((aligned(64))); static __thread int8_t At[2][8192] __attribute__((aligned(64)));
  int cur=0, have=0, ab=0; pend7_t pend; const float*swb[2][2];
  const __m512i ix=_mm512_mullo_epi32(_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0),_mm512_set1_epi32(B));
  #define REC(gg,sbi) (P+((gg)*nb+(sbi))*Q4P_REC)
  #define DEC2(bufi,sbi) do{ const uint8_t*r0=REC(g,sbi),*r1=REC(g+1,sbi); \
      for(int L=0;L<Q4P_REC;L+=64){ _mm_prefetch((const char*)r0+Q4P_REC+L,_MM_HINT_T0); _mm_prefetch((const char*)r1+Q4P_REC+L,_MM_HINT_T0); } \
      q4k_dec_group_pc(r0-16,128,(const int16_t*)(r0+2048),32,At[bufi]); q4k_dec_group_pc(r1-16,128,(const int16_t*)(r1+2048),32,At[bufi]+4096); \
      swb[bufi][0]=(const float*)(r0+2560); swb[bufi][1]=(const float*)(r1+2560); }while(0)
  for(long p=p0; p<p1; p++){ const long g=2*p; float*a=acc;
    DEC2(ab,0);
    for(long sb=0; sb<nb; sb++){
      const int8_t*A0=At[ab], *A1=At[ab]+4096; const float*s0=swb[ab][0], *s1=swb[ab][1]; const int8_t*xs=xv+sb*4*NJ*1024; const float*sxb=sx+sb*B;
      for(int j=0;j<NJ;j+=2){
        _tile_zero(4); _tile_zero(5); _tile_zero(6); _tile_zero(7);
        for(int c=0;c<4;c++){ const int8_t*xb=xs+(c*NJ+j)*1024;
          _tile_loadd(0,A0+1024*c,64); _tile_loadd(2,xb,64); _tile_dpbssd(4,0,2);
          _tile_loadd(3,xb+1024,64); _tile_dpbssd(5,0,3);
          _tile_loadd(1,A1+1024*c,64); _tile_dpbssd(6,1,2); _tile_dpbssd(7,1,3);
          if(have) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,4*c); }
        _tile_stored(4,Cs[cur][0],64); _tile_stored(5,Cs[cur][1],64); _tile_stored(6,Cs[cur][2],64); _tile_stored(7,Cs[cur][3],64);
        pend=(pend7_t){a+16*j,s0,s1,sxb+16*j,sb==0,B}; have=1; cur^=1;
        if(j==0 && sb+1<nb) DEC2(ab^1,sb+1);
      }
      ab^=1;
    }
    if(have){ for(int n0=0;n0<16;n0+=4) rescale7((const int32_t(*)[256])Cs[cur^1],&pend,n0); have=0; }
    for(int t=0;t<Tvalid;t++){ float*dst=y+(long)t*ldy+g*16; _mm512_storeu_ps(dst,_mm512_i32gather_ps(ix,a+t,4)); _mm512_storeu_ps(dst+16,_mm512_i32gather_ps(ix,a+16*B+t,4)); }
  }
  #undef DEC2
  #undef REC
}
