// Compare the assembly AMX attention (kernels/amx.asm att_amx_a) with its C reference (att_amx in engine_oss.c), bit for bit.
//   gcc -O3 -march=native -mamx-tile -mamx-bf16 -mavx512bf16 -w oss/ref/attamx_test.c build/mx4.o build/gen.o build/amx.o -o build/attamx_test -lpthread -lm
#define main engine_main
#include "../engine_oss.c"
#undef main
static uint64_t rs=88172645463325252ull; static uint32_t rnd32(void){ rs^=rs<<13; rs^=rs>>7; rs^=rs<<17; return (uint32_t)rs; }
static float frnd(void){ return (float)((int)(rnd32()%20001)-10000)/2500.f; }
static void* al(long n){ n=(n+63)&~63L; void*p=aligned_alloc(64,n); memset(p,0,n); return p; }
static int fails; static long cases;
static void cmp(const char*what,const void*a,const void*b,long n){ cases++; if(memcmp(a,b,n)){ fails++; if(fails<12) printf("DIFF %s (case %ld)\n",what,cases); } }
static int BSb[128],MBb[128]; static float sinkb[8];
static void b_att(void){ for(int g=0;g<NKV;g++) att_amx(0,g,0,64,BSb,MBb,0,4096,sinkb,0); }
int main(void){
  if(syscall(SYS_arch_prctl,0x1023,18)){ printf("AMX not available\n"); return 2; }
  MAXP=4608; int NTOK=160; KC[0]=al((long)NKV*MAXP*64*2); VC[0]=al((long)NKV*MAXP*64*2); QKVB=al(sizeof(*QKVB)*NTOK); AOB=al(sizeof(*AOB)*NTOK);
  float*ob0=al(128L*QD*4),*ob1=al(128L*QD*4),*a0=al(sizeof(*AOB)*NTOK); float sink[8]; int BS[128],MB[128];
  static const int U[6][2]={{0,16},{3,20},{0,37},{5,6},{10,138},{0,1}}; static const int R[6][2]={{0,300},{40,2100},{1000,1001},{33,97},{0,4500},{1023,1090}};
  for(int rep=0;rep<3;rep++){ float ks=rep==0?0.5f:(rep==1?3.f:0.03f);
    for(long i=0;i<(long)NKV*MAXP*64;i++){ KC[0][i]=_cvtss_sh(frnd()*ks,0); VC[0][i]=_cvtss_sh(frnd(),0); }
    for(int t=0;t<NTOK;t++) for(int i=0;i<QD+2*KD;i++) QKVB[t][i]=frnd()*(rep==2?5.f:1.f);
    for(int h=0;h<8;h++) sink[h]=frnd()*(rep==1?15.f:1.f);
    for(int u=0;u<6;u++) for(int r=0;r<6;r++) for(int pl=0;pl<2;pl++) for(int useob=0;useob<2;useob++){ int u0=U[u][0],u1=U[u][1],lo=R[r][0],hi=R[r][1],nt=u1-u0,g=(u+r)%NKV; ATTPL=pl;
      for(int i=0;i<nt;i++){ int span=hi-lo; BS[i]=lo+(int)(rnd32()%span); int mx=hi-BS[i]; MB[i]=(i%7==6)?0:1+(int)(rnd32()%mx); if(i%5==0){ BS[i]=lo; MB[i]=span; } }
      memset(ob0,0x22,128L*QD*4); memset(ob1,0x22,128L*QD*4); memset(AOB,0x22,sizeof(*AOB)*NTOK);
      USEASM=0; att_amx(0,g,u0,u1,BS,MB,lo,hi,sink,useob?ob0:0); memcpy(a0,AOB,sizeof(*AOB)*NTOK); memset(AOB,0x22,sizeof(*AOB)*NTOK);
      USEASM=1; att_amx(0,g,u0,u1,BS,MB,lo,hi,sink,useob?ob1:0);
      cmp("att_amx ob",ob0,ob1,128L*QD*4); cmp("att_amx AOB",a0,AOB,sizeof(*AOB)*NTOK); } }
  printf("AMX attention: %ld comparisons, %d differ\n",cases,fails);
  ATTPL=1; for(int i=0;i<64;i++){ BSb[i]=0; MBb[i]=4096-64+i; } for(int h=0;h<8;h++) sinkb[h]=sink[h];
  for(int u=0;u<2;u++){ USEASM=u; double b=1e9; for(int i=0;i<5;i++){ double t=now(); b_att(); t=now()-t; if(t<b) b=t; } printf("  attention, 64 tokens x 4,096 positions, 8 groups %-3s: %.2f ms\n",u?"asm":"C",1e3*b); }
  printf(fails?"FAILED\n":"ALL AMX ATTENTION TESTS PASS\n"); return fails!=0; }
