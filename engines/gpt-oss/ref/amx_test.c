// Compare the assembly AMX kernels (kernels/amx.asm) with their C references in engine_oss.c, bit for bit; then time both.
//   gcc -O3 -march=native -mamx-tile -mamx-bf16 -mavx512bf16 -w oss/ref/amx_test.c build/mx4.o build/gen.o build/amx.o -o build/amx_test -lpthread -lm
#define main engine_main
#include "../engine_oss.c"
#undef main
static uint64_t rs=88172645463325252ull; static uint32_t rnd32(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return (uint32_t)rs; }
static float frnd(void){ return (float)((int)(rnd32()%20001)-10000)/2500.f; }
static void* al(long n){ n=(n+63)&~63L; void*p=aligned_alloc(64,n); memset(p,0,n); return p; }
static int fails; static long cases;
static void cmp(const char*what,const void*a,const void*b,long n){ cases++; if(memcmp(a,b,n)){ fails++; if(fails<12) printf("DIFF %s\n",what); } }
static double best(void(*f)(void),int r){ double b=1e9; for(int i=0;i<r;i++){ double t=now(); f(); t=now()-t; if(t<b) b=t; } return b; }
static uint8_t*EX,*NIB,*QT; static uint16_t*A,*AL_,*QH,*QL; static float**DST,*YB; static int BC;
static void b_unit(void){ for(int g0=0;g0<RG;g0+=4) amx_unit(EX,NIB,A,AL_,BC,g0,(float*const*)DST); }
static void b_q8(void){ for(int g0=0;g0<320;g0+=4) q8_amx(QT,NB,QH,QL,D,BC,g0,YB,5120); }
int main(void){
  if(syscall(SYS_arch_prctl,0x1023,18)){ printf("AMX not available\n"); return 2; }
  { uint8_t*raw=al((long)RG*16*NB*17); for(long i=0;i<(long)RG*16*NB;i++){ uint32_t r=rnd32(); raw[i*17]=(r%7==0)?0:(uint8_t)(100+r%50); for(int k=0;k<16;k++) raw[i*17+1+k]=(uint8_t)rnd32(); }
    EX=al(MXE); NIB=al(MXN); repack_mx(EX,NIB,raw);
    int MT=80; float*x=al(D*4); A=al((long)(MT+16)*D*2); AL_=al((long)(MT+16)*D*2); for(int t=0;t<MT;t++){ for(int i=0;i<D;i++) x[i]=frnd()*(t%5==4?300.f:1.f); tobf2(x,A+(long)t*D,AL_+(long)t*D,D); }
    float**d0=al(MT*8),**d1=al(MT*8); for(int t=0;t<MT;t++){ d0[t]=al(D*4); d1[t]=al(D*4); }
    static const int CN[6]={1,5,16,17,40,80}, G0[4]={0,4,88,176};
    for(int lo=0;lo<2;lo++) for(int c=0;c<6;c++) for(int g=0;g<4;g++){ for(int t=0;t<MT;t++){ memset(d0[t],0x33,D*4); memset(d1[t],0x33,D*4); }
      USEASM=0; amx_unit(EX,NIB,A,lo?AL_:0,CN[c],G0[g],(float*const*)d0); USEASM=1; amx_unit(EX,NIB,A,lo?AL_:0,CN[c],G0[g],(float*const*)d1);
      for(int t=0;t<MT;t++) cmp("amx_unit",d0[t],d1[t],D*4); }
    DST=d0; }
  printf("expert layers: %ld comparisons, %d differ\n",cases,fails); long c0=cases;
  for(int v=0;v<2;v++){ long nb=v?QD/32:NB, rows=5120, G=rows/16; int K=nb*32; uint8_t*raw=al(rows*nb*34),*t=al(G*nb*576);
    for(long i=0;i<rows*nb;i++){ uint16_t h=_cvtss_sh(fabsf(frnd())*0.01f+1e-4f,0); memcpy(raw+i*34,&h,2); for(int k=0;k<32;k++) raw[i*34+2+k]=(uint8_t)rnd32(); }
    repack_q8(t,raw,rows,nb); int MT=48; float*x=al(K*4); uint16_t*h=al((long)(MT+16)*K*2),*l=al((long)(MT+16)*K*2); for(int tk=0;tk<MT;tk++){ for(int i=0;i<K;i++) x[i]=frnd()*(tk%5==4?300.f:1.f); tobf2(x,h+(long)tk*K,l+(long)tk*K,K); }
    long ys=rows+48; float*y0=al(MT*ys*4),*y1=al(MT*ys*4); static const int NN[5]={1,16,23,32,48}, G0[4]={0,1,160,316};
    for(int n=0;n<5;n++) for(int g=0;g<4;g++){ memset(y0,0x33,MT*ys*4); memset(y1,0x33,MT*ys*4);
      USEASM=0; q8_amx(t,nb,h,l,K,NN[n],G0[g],y0,ys); USEASM=1; q8_amx(t,nb,h,l,K,NN[n],G0[g],y1,ys); cmp("q8_amx",y0,y1,MT*ys*4); }
    if(!v){ QT=t; QH=h; QL=l; YB=al(64L*5120*4); } }
  printf("projections: %ld comparisons, %d differ\n",cases-c0,fails);
  BC=64;
  for(int u=0;u<2;u++){ USEASM=u; printf("  expert matrix (2880 rows) x 64 tokens %-3s: %.2f ms\n",u?"asm":"C",1e3*best(b_unit,7)); }
  BC=48;
  for(int u=0;u<2;u++){ USEASM=u; printf("  projection (5120 rows) x 48 tokens %-3s: %.2f ms\n",u?"asm":"C",1e3*best(b_q8,7)); }
  printf(fails?"FAILED\n":"ALL AMX KERNEL TESTS PASS\n"); return fails!=0; }
