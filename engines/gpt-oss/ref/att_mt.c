// Generation-time attention at real scale on all threads: P cached positions, BMLAY full-attention layers, 8 key/value groups,
// threads laid out as in forward() (group = tid%8, stretch = tid/8). Reports ms per generated token and GB/s of K+V read.
//   gcc -O3 -march=native -mamx-tile -mamx-bf16 -mavx512bf16 -w oss/ref/att_mt.c build/mx4.o GEN.o build/amx.o -o build/att_mt -lpthread -lm
//   ./build/att_mt [positions] [layers] [threads] [passes]
#define main engine_main
#include "../engine_oss.c"
#undef main
static int BMPOS=45000,BMLAY=18,BMTH=24,BMPASS=6; static uint16_t**Kc,**Vc; static float Q[QD] AL64,SK[8]; static pthread_barrier_t B0,B1; static attst ST[256];
static void* work(void*a){ int tid=(int)(long)a; pin(tid); float*sc=aligned_alloc(64,8*ASTR*4); int g=tid%8,c=tid/8,CHn=BMTH/8,j0=(long)BMPOS*c/CHn,j1=(long)BMPOS*(c+1)/CHn;
  for(int ps=0;ps<BMPASS+1;ps++){ pthread_barrier_wait(&B0);
    for(int l=0;l<BMLAY;l++){ attst*S=&ST[tid]; att_init(S,SK); for(int j=j0;j<j1;j+=ABLK) att_block(S,Q+g*8*64,Kc[l]+(long)g*BMPOS*64,Vc[l]+(long)g*BMPOS*64,j,j1-j<ABLK?j1-j:ABLK,sc); }
    pthread_barrier_wait(&B1); }
  return 0; }
int main(int c,char**v){ if(c>1) BMPOS=atoi(v[1]); if(c>2) BMLAY=atoi(v[2]); if(c>3) BMTH=atoi(v[3]); if(c>4) BMPASS=atoi(v[4]); NT=BMTH; if(getenv("NOASM")) USEASM=0;
  uint16_t tab[4096]; uint64_t r=88172645463325252ull; for(int i=0;i<4096;i++){ r^=r<<13; r^=r>>7; r^=r<<17; tab[i]=_cvtss_sh((float)((int)(r%2001)-1000)/1500.f,0); }
  Kc=malloc(BMLAY*sizeof*Kc); Vc=malloc(BMLAY*sizeof*Vc); long n=(long)8*BMPOS*64+4096;
  for(int l=0;l<BMLAY;l++){ Kc[l]=aligned_alloc(64,(n*2+63)&~63L); Vc[l]=aligned_alloc(64,(n*2+63)&~63L); for(long i=0;i<n;i++){ Kc[l][i]=tab[(i*7+l*13)&4095]; Vc[l][i]=tab[(i*5+l*29+1)&4095]; } }
  for(int i=0;i<QD;i++) Q[i]=(float)((i*37)%200-100)/100.f; for(int h=0;h<8;h++) SK[h]=0.1f*h;
  pthread_barrier_init(&B0,0,BMTH+1); pthread_barrier_init(&B1,0,BMTH+1); pthread_t t[256]; for(long i=0;i<BMTH;i++) pthread_create(&t[i],0,work,(void*)i);
  double best=1e9; for(int ps=0;ps<BMPASS+1;ps++){ pthread_barrier_wait(&B0); double t0=now(); pthread_barrier_wait(&B1); double d=now()-t0; if(ps&&d<best) best=d; }
  double gb=(double)BMLAY*8*BMPOS*256/1e9; printf("%d positions x %d layers, %d threads: %.2f ms per token, %.1f GB/s (%.2f GB of K+V)\n",BMPOS,BMLAY,BMTH,best*1e3,gb/best,gb); return 0; }
