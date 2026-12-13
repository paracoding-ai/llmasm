// kbkern.c -- AVX-512 kernels for the knowledge pack (kb/kbpack.py). One call per query word decodes that word's posting
// blocks (bit-packed document-number deltas + 4-bit term frequencies, 16 at a time) and adds its BM25 score straight into
// the accumulator; one call at the end picks the best k documents and clears the accumulator.
//   gcc -O3 -mavx512f -mavx512bw -mavx512vl -mavx512dq -shared -fPIC kb/kbkern.c -o build/libkbkern.so
// Block layout (see kbpack.pack_block): first doc u32 | bit width u8 | count u8 | (count-1) deltas, MSB-first at that width |
// count term frequencies as 4-bit nibbles (high nibble first).
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
typedef struct { float sc; uint32_t hits; } acc_t;   // per document: summed score, number of query words that hit it

static inline const uint8_t *block(const uint8_t *p, const uint8_t *end, uint32_t *docs, uint32_t *tf, int *np){
  uint32_t first; memcpy(&first,p,4); int w=p[4], n=p[5], m=n-1; const uint8_t *q=p+6; docs[0]=first; *np=n;
  if(w && m>0){
    int nb=(m*w+7)>>3;
    if(w<=25 && q+nb+4<=end){
      const __m512i bsw=_mm512_set4_epi32(0x0C0D0E0F,0x08090A0B,0x04050607,0x00010203), z=_mm512_setzero_si512();
      const __m512i lane=_mm512_setr_epi32(0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15), last=_mm512_set1_epi32(15);
      const __m512i vw=_mm512_set1_epi32(w), msk=_mm512_set1_epi32((int)((1u<<w)-1)), sh0=_mm512_set1_epi32(32-w), seven=_mm512_set1_epi32(7);
      __m512i run=_mm512_set1_epi32((int)first);
      for(int i=0;i<m;i+=16){
        __mmask16 k=(m-i>=16)?0xFFFF:(__mmask16)((1u<<(m-i))-1);
        __m512i bit=_mm512_mullo_epi32(_mm512_add_epi32(lane,_mm512_set1_epi32(i)),vw);
        __m512i x=_mm512_mask_i32gather_epi32(z,k,_mm512_srli_epi32(bit,3),(const int*)q,1);      // 4 bytes holding the value
        x=_mm512_shuffle_epi8(x,bsw);                                                              // big-endian bit stream
        x=_mm512_and_si512(_mm512_srlv_epi32(x,_mm512_sub_epi32(sh0,_mm512_and_si512(bit,seven))),msk);
        x=_mm512_maskz_mov_epi32(k,x);
        x=_mm512_add_epi32(x,_mm512_alignr_epi32(x,z,15)); x=_mm512_add_epi32(x,_mm512_alignr_epi32(x,z,14));   // running sum
        x=_mm512_add_epi32(x,_mm512_alignr_epi32(x,z,12)); x=_mm512_add_epi32(x,_mm512_alignr_epi32(x,z,8));
        x=_mm512_add_epi32(x,run); _mm512_storeu_si512(docs+1+i,x); run=_mm512_permutexvar_epi32(last,x);
      }
    } else {                                            // rare: very wide deltas, or the last bytes of the file
      uint32_t d=first; uint64_t bp=0;
      for(int i=0;i<m;i++,bp+=w){
        uint64_t X=0; int by=(int)(bp>>3), r=(int)(bp&7); for(int b=0;b<8;b++) X=(X<<8)|(by+b<nb?q[by+b]:0);
        d+=(uint32_t)((X>>(64-r-w))&((1ull<<w)-1)); docs[i+1]=d;
      }
    }
    q+=nb;
  } else for(int i=1;i<n;i++) docs[i]=first;
  int nn=(n+1)>>1;
  if(q+nn+8<=end){
    const __m128i f=_mm_set1_epi8(15);
    for(int j=0;j<n;j+=16){
      __m128i x=_mm_loadl_epi64((const __m128i*)(q+(j>>1)));
      _mm512_storeu_si512(tf+j,_mm512_cvtepu8_epi32(_mm_unpacklo_epi8(_mm_and_si128(_mm_srli_epi16(x,4),f),_mm_and_si128(x,f))));
    }
  } else for(int j=0;j<n;j++) tf[j]=(j&1)?(q[j>>1]&15):(q[j>>1]>>4);
  return q+nn;
}

// add one query word: wgt = idf*(k1+1); norm[doc] = k1*(1-b+b*len(doc)/avg_len)
void kb_term(const uint8_t *post, uint64_t off, uint32_t nblocks, uint64_t postlen, const float *norm, float wgt, acc_t *acc){
  uint32_t docs[176], tf[176]; const uint8_t *p=post+off, *end=post+postlen;
  const __m512 vw=_mm512_set1_ps(wgt), zf=_mm512_setzero_ps(); const __m512i zi=_mm512_setzero_si512(), one=_mm512_set1_epi32(1);
  for(uint32_t b=0;b<nblocks;b++){
    int n; p=block(p,end,docs,tf,&n);
    for(int j=0;j<n;j+=16){
      __mmask16 k=(n-j>=16)?0xFFFF:(__mmask16)((1u<<(n-j))-1);
      __m512i d=_mm512_maskz_loadu_epi32(k,docs+j); __m512 t=_mm512_cvtepi32_ps(_mm512_maskz_loadu_epi32(k,tf+j));
      __m512 s=_mm512_div_ps(_mm512_mul_ps(vw,t),_mm512_add_ps(t,_mm512_mask_i32gather_ps(zf,k,d,norm,4)));
      __m512i d2=_mm512_slli_epi32(d,1);
      _mm512_mask_i32scatter_ps((float*)acc,k,d2,_mm512_add_ps(_mm512_mask_i32gather_ps(zf,k,d2,(const float*)acc,4),s),4);
      _mm512_mask_i32scatter_epi32(((int*)acc)+1,k,d2,_mm512_add_epi32(_mm512_mask_i32gather_epi32(zi,k,d2,((const int*)acc)+1,4),one),4);
    }
  }
}

// best k documents by score*(1+0.25*words hit), score descending then document number ascending; allow[doc]==0 excludes a
// document (allow may be NULL). Clears the accumulator. Returns how many were found.
int kb_topk(acc_t *acc, uint32_t N, const uint8_t *allow, int K, uint32_t *od, float *os){
  int cnt=0; float thr=0; uint32_t i=0;
  const __m512i ev=_mm512_setr_epi32(0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30), odd=_mm512_setr_epi32(1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31);
  const __m512 q=_mm512_set1_ps(0.25f), o=_mm512_set1_ps(1.0f); float fb[16];
  #define PUT(doc,v) { int a=cnt<K?cnt:K-1; if(cnt<K) cnt++; while(a>0 && os[a-1]<(v)){ os[a]=os[a-1]; od[a]=od[a-1]; a--; } os[a]=(v); od[a]=(doc); if(cnt==K) thr=os[K-1]; }
  for(;i+16<=N;i+=16){
    __m512 a0=_mm512_loadu_ps((const float*)(acc+i)), a1=_mm512_loadu_ps((const float*)(acc+i+8));
    __m512 sc=_mm512_permutex2var_ps(a0,ev,a1); __m512i h=_mm512_permutex2var_epi32(_mm512_castps_si512(a0),odd,_mm512_castps_si512(a1));
    __m512 f=_mm512_mul_ps(sc,_mm512_add_ps(o,_mm512_mul_ps(q,_mm512_cvtepi32_ps(h))));
    __mmask16 k=_mm512_cmp_ps_mask(f,_mm512_set1_ps(thr),_CMP_GT_OQ);
    if(!k) continue;
    if(allow){ k&=_mm_cmpneq_epi8_mask(_mm_loadu_si128((const __m128i*)(allow+i)),_mm_setzero_si128()); if(!k) continue; }
    _mm512_storeu_ps(fb,f);
    while(k){ int j=__builtin_ctz(k); k&=k-1; if(fb[j]>thr) PUT(i+j,fb[j]) }
  }
  for(;i<N;i++){ float f=acc[i].sc*(1.0f+0.25f*acc[i].hits); if(f>thr && (!allow||allow[i])) PUT(i,f) }
  memset(acc,0,(size_t)N*sizeof(acc_t));
  return cnt;
}

// [I8DOT-V1] Meaning-based search (/similar): int8 dot products of n stored 384-dim sentence embeddings against one query with
// AVX-512 VNNI (vpdpbusd, 64 int8 multiply-adds per instruction, 4 rows per pass). vpdpbusd multiplies unsigned by signed bytes,
// so the query is passed as q+128 and rs[i] = sum of row i removes the offset: out[i] = sum_d E[i][d]*q[d], exact.
void kb_i8dot(const int8_t*E,long n,const uint8_t*qu,const int32_t*rs,int32_t*out){
  __m512i Q[6]; for(int j=0;j<6;j++) Q[j]=_mm512_loadu_si512(qu+64*j);
  long i=0;
  for(;i+4<=n;i+=4){ const int8_t*e=E+i*384; __m512i a0=_mm512_setzero_si512(),a1=a0,a2=a0,a3=a0;
    for(int j=0;j<6;j++){ a0=_mm512_dpbusd_epi32(a0,Q[j],_mm512_loadu_si512(e+64*j)); a1=_mm512_dpbusd_epi32(a1,Q[j],_mm512_loadu_si512(e+384+64*j));
                          a2=_mm512_dpbusd_epi32(a2,Q[j],_mm512_loadu_si512(e+768+64*j)); a3=_mm512_dpbusd_epi32(a3,Q[j],_mm512_loadu_si512(e+1152+64*j)); }
    out[i]=_mm512_reduce_add_epi32(a0)-128*rs[i]; out[i+1]=_mm512_reduce_add_epi32(a1)-128*rs[i+1]; out[i+2]=_mm512_reduce_add_epi32(a2)-128*rs[i+2]; out[i+3]=_mm512_reduce_add_epi32(a3)-128*rs[i+3]; }
  for(;i<n;i++){ const int8_t*e=E+i*384; __m512i a=_mm512_setzero_si512(); for(int j=0;j<6;j++) a=_mm512_dpbusd_epi32(a,Q[j],_mm512_loadu_si512(e+64*j)); out[i]=_mm512_reduce_add_epi32(a)-128*rs[i]; } }
