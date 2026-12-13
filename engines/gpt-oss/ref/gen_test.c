// Compare the assembly generation kernels (kernels/gen.asm: q8_a, sk_a, att_a) with their C references in engine_oss.c
// (q8_rows, sk_rows, att_block), bit for bit, on random data; then time both, one thread.
//   gcc -O3 -march=native -mamx-tile -mamx-bf16 -mavx512bf16 -w oss/ref/gen_test.c build/mx4.o build/gen.o -o build/gen_test -lpthread -lm
#define main engine_main
#include "../engine_oss.c"
#undef main
static uint64_t rs=88172645463325252ull; static uint32_t rnd32(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return (uint32_t)rs; }
static float frnd(void){ return (float)((int)(rnd32()%20001)-10000)/2500.f; }
static void* al(long n){ n=(n+63)&~63L; void*p=aligned_alloc(64,n); memset(p,0,n); return p; }
static int fails; static long cases;
static void cmp(const char*what,const void*a,const void*b,long n){ cases++; if(memcmp(a,b,n)){ fails++; if(fails<12) printf("DIFF %s\n",what); } }
static void mkraw(uint8_t*raw,long n){ for(long i=0;i<n;i++){ uint16_t h=_cvtss_sh(fabsf(frnd())*0.01f+1e-4f,0); memcpy(raw+i*34,&h,2); for(int k=0;k<32;k++) raw[i*34+2+k]=(uint8_t)rnd32(); } }
static double best(void(*f)(void),int r){ double b=1e9; for(int i=0;i<r;i++){ double t=now(); f(); t=now()-t; if(t<b) b=t; } return b; }
static uint8_t*BT,*BSC,*BNB; static qact BQ; static float*BY; static long BG,BNBK; static uint16_t*BK,*BV; static float Bq[8*64] AL64,Bsink[8],*Bscr; static int BP;
static void b_q8(void){ q8_rows(BT,BNBK,&BQ,BY,0,BG); }
static void b_sk(void){ sk_rows(BSC,BNB,&BQ,SHI,BY,0,BG); }
static void b_att(void){ static attst S; att_init(&S,Bsink); for(int j=0;j<BP;j+=ABLK) att_block(&S,Bq,BK,BV,j,BP-j<ABLK?BP-j:ABLK,Bscr); }
int main(void){
  static const int R[6][2]={{0,5},{0,4},{1,2},{0,3},{2,5},{3,3}}; static qact qa; float*x=al(QD*4);
  for(int v=0;v<2;v++){ long nb=v?QD/32:NB, rows=80, G=rows/16; uint8_t*raw=al(rows*nb*34),*t=al(G*nb*576),*sc=al(G*NB*32),*nib=al(G*NB*256); float*y0=al(rows*4),*y1=al(rows*4);
    mkraw(raw,rows*nb); repack_q8(t,raw,rows,nb); if(!v) repack_sketch(sc,nib,raw,rows,NB);
    for(int a16=0;a16<2;a16++) for(int pf=0;pf<4;pf+=3) for(int rep=0;rep<4;rep++){ A16=a16; PFQ=pf; PFM=2*pf; for(int i=0;i<nb*32;i++) x[i]=frnd()*(rep==3?1000.f:1.f); quant(x,nb*32,&qa);
      for(int r=0;r<6;r++){ memset(y0,0x55,rows*4); memset(y1,0x55,rows*4); USEASM=0; q8_rows(t,nb,&qa,y0,R[r][0],R[r][1]); USEASM=1; q8_rows(t,nb,&qa,y1,R[r][0],R[r][1]); cmp("q8",y0,y1,rows*4); }
      if(!v){ for(int b=0;b<NB;b++){ int s=0; for(int k=0;k<32;k++) s+=qa.q[b*32+k]; SHI[b]=s; }
        for(int r=0;r<6;r++){ memset(y0,0x55,rows*4); memset(y1,0x55,rows*4); USEASM=0; sk_rows(sc,nib,&qa,SHI,y0,R[r][0],R[r][1]); USEASM=1; sk_rows(sc,nib,&qa,SHI,y1,R[r][0],R[r][1]); cmp("sketch",y0,y1,rows*4); } } } }
  printf("q8 + sketch: %ld cases, %d differ\n",cases,fails); long c0=cases;
  { int P=3200; uint16_t*K=al(P*128+8192),*V=al(P*128+8192); float q[8*64] AL64,sink[8]; static attst S0,S1; float*s0=al(8*ASTR*4),*s1=al(8*ASTR*4);
    static const int B[11][2]={{0,1024},{1024,1024},{2048,1000},{5,37},{100,1},{16,16},{17,15},{3,1024},{0,7},{2047,1024},{31,2}};
    for(int rep=0;rep<12;rep++){ float ks=rep<4?0.5f:(rep<8?3.f:0.02f); for(long i=0;i<(long)P*64;i++){ K[i]=_cvtss_sh(frnd()*ks,0); V[i]=_cvtss_sh(frnd(),0); }
      for(int i=0;i<8*64;i++) q[i]=frnd()*(rep%4==3?6.f:1.f); for(int h=0;h<8;h++) sink[h]=frnd()*(rep%2?20.f:1.f);
      att_init(&S0,sink); att_init(&S1,sink); memset(s0,0,8*ASTR*4); memset(s1,0,8*ASTR*4);
      for(int b=0;b<11;b++){ USEASM=0; att_block(&S0,q,K,V,B[b][0],B[b][1],s0); USEASM=1; att_block(&S1,q,K,V,B[b][0],B[b][1],s1); cmp("attention state",&S0,&S1,sizeof S0); cmp("attention scores",s0,s1,8*ASTR*4); } } }
  printf("attention: %ld cases, %d differ\n",cases-c0,fails);
  // ---- timings, one thread, best of 7
  A16=1; PFQ=3; PFM=6; for(int i=0;i<QD;i++) x[i]=frnd(); quant(x,NB*32,&BQ); for(int b=0;b<NB;b++){ int s=0; for(int k=0;k<32;k++) s+=BQ.q[b*32+k]; SHI[b]=s; }
  { long rows=5120; BG=rows/16; BNBK=NB; uint8_t*raw=al(rows*NB*34); mkraw(raw,rows*NB); BT=al(BG*NB*576); repack_q8(BT,raw,rows,NB); BSC=al(BG*NB*32); BNB=al(BG*NB*256); repack_sketch(BSC,BNB,raw,rows,NB); BY=al(rows*4);
    for(int u=0;u<2;u++){ USEASM=u; printf("  q8      %-3s %ld rows x 2880: %.3f ms\n",u?"asm":"C",rows,1e3*best(b_q8,7)); }
    for(int u=0;u<2;u++){ USEASM=u; printf("  sketch  %-3s %ld rows x 2880: %.3f ms\n",u?"asm":"C",rows,1e3*best(b_sk,7)); } }
  { BP=32768; BK=al((long)BP*128+8192); BV=al((long)BP*128+8192); for(long i=0;i<(long)BP*64;i++){ BK[i]=_cvtss_sh(frnd()*0.5f,0); BV[i]=_cvtss_sh(frnd(),0); } for(int i=0;i<8*64;i++) Bq[i]=frnd(); for(int h=0;h<8;h++) Bsink[h]=frnd(); Bscr=al(8*ASTR*4);
    for(int u=0;u<2;u++){ USEASM=u; printf("  attention %-3s %d positions, 8 heads: %.3f ms\n",u?"asm":"C",BP,1e3*best(b_att,7)); } }
  printf(fails?"FAILED\n":"ALL GENERATION KERNEL TESTS PASS\n"); return fails!=0; }
