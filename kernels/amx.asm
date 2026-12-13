; amx.asm -- the prompt-reading kernels of engine_oss (gpt-oss) on Intel AMX (TDPBF16PS), hand-written.
;   amx_unit_a   64 rows of one MXFP4 expert matrix x up to cnt tokens (16 tokens per tile)
;   q8_amx_a     64 rows of a Q8 matrix (attention projections) x n tokens
;   att_amx_a    attention of one key/value group for up to 128 tokens over the cached positions
; The calling thread has loaded the tile configuration (palette 1, 8 tiles of 16 rows x 64 bytes: amx_thread() in
; oss/engine_oss.c). Each routine computes exactly what its C reference there computes (amx_unit, q8_amx, att_amx; NOASM=1 uses
; those). oss/ref/amx_test.c compares the two bit for bit.
; A B tile holds 32 inputs of 16 rows as bf16: tile row kp = inputs 2kp, 2kp+1 of rows 0..15 (row i at words 2i, 2i+1), so
; TDPBF16PS(C, A, B) adds, for 16 tokens x 16 rows, the 32-input partial dot product. Sums are fp32.
default rel
global amx_unit_a
global q8_amx_a
global att_amx_a
extern expf

%define NB     90                 ; 32-input blocks per row of the model width
%define DB2    5760               ; bytes of one token's bf16 activation row (2880 words): the A tile row stride

section .rodata
align 64
c_kb:   dw 0,0x3F80,0x4000,0x4040,0x4080,0x40C0,0x4100,0x4140,0x8000,0xBF80,0xC000,0xC040,0xC080,0xC0C0,0xC100,0xC140   ; bf16 of k = {0,1,2,3,4,6,8,12,-0,-1,...}
        dw 0,0x3F80,0x4000,0x4040,0x4080,0x40C0,0x4100,0x4140,0x8000,0xBF80,0xC000,0xC040,0xC080,0xC0C0,0xC100,0xC140
c_dup:  dw 0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7,8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15
c_pb:   db 0,1,4,5,8,9,12,13,16,17,20,21,24,25,28,29,32,33,36,37,40,41,44,45,48,49,52,53,56,57,60,61
        db 2,3,6,7,10,11,14,15,18,19,22,23,26,27,30,31,34,35,38,39,42,43,46,47,50,51,54,55,58,59,62,63
c_da:   dd 0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7
c_db:   dd 8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15
c_ili:  dw 0,16,1,17,2,18,3,19,4,20,5,21,6,22,7,23,8,24,9,25,10,26,11,27,12,28,13,29,14,30,15,31
c_7fff: dw 0x7FFF
c_127:  dw 127
align 4
c_aeighth: dd 0x3E000000
c_am3e38:  dd 0xFF61B1E6          ; -3e38
c_am87:    dd 0xC2AE0000          ; exp(): clamp, 1/ln2, ln2 in two parts, 1/720 1/120 1/24 1/6 1/2 1
c_ap88:    dd 0x42B00000
c_alog2e:  dd 0x3FB8AA3B
c_aln2hi:  dd 0x3F317200
c_aln2lo:  dd 0x35BFBE8E
c_ai720:   dd 0x3AB60B61
c_ai120:   dd 0x3C088889
c_ai24:    dd 0x3D2AAAAB
c_ai6:     dd 0x3E2AAAAB
c_ahalf:   dd 0x3F000000
c_aone:    dd 0x3F800000

section .text

; MXFP4 block (16 exponent bytes at %1, 4 x 64 nibble bytes at %2) -> 1 KB bf16 B tile at %3.
; value = k[nibble] * 2^(e-127): the bf16 of k with (e-127) added to its exponent field; zero when k or e is zero.
; zmm24 = k table, zmm25 = dup, zmm26 = byte order, zmm27 = 0x7FFF, zmm28 = 127
%macro MXBTILE 3
    vpmovzxbw    ymm0, [%1]
    vpermw       zmm1, zmm25, zmm0             ; exponent of row i at words 2i, 2i+1
    vptestmw     k1, zmm1, zmm1
    vpsubw       zmm2, zmm1, zmm28
    vpsllw       zmm2, zmm2, 7
%assign c 0
%rep 4
    vpermb       zmm3, zmm26, [%2+64*c]
    vpmovzxbw    zmm4, ymm3
    vextracti64x4 ymm5, zmm3, 1
    vpmovzxbw    zmm5, ymm5
    vpermw       zmm6, zmm4, zmm24             ; low nibbles: inputs 4c, 4c+1
    vptestmw     k2, zmm6, zmm27
    kandd        k2, k2, k1
    vpaddw       zmm6{k2}{z}, zmm6, zmm2
    vmovdqa64    [%3+64*(2*c)], zmm6
    vpermw       zmm6, zmm5, zmm24             ; inputs 4c+2, 4c+3
    vptestmw     k2, zmm6, zmm27
    kandd        k2, k2, k1
    vpaddw       zmm6{k2}{z}, zmm6, zmm2
    vmovdqa64    [%3+64*(2*c+1)], zmm6
    vpsrlw       zmm4, zmm4, 4
    vpsrlw       zmm5, zmm5, 4
    vpermw       zmm6, zmm4, zmm24             ; high nibbles: inputs 16+4c, 16+4c+1
    vptestmw     k2, zmm6, zmm27
    kandd        k2, k2, k1
    vpaddw       zmm6{k2}{z}, zmm6, zmm2
    vmovdqa64    [%3+64*(8+2*c)], zmm6
    vpermw       zmm6, zmm5, zmm24
    vptestmw     k2, zmm6, zmm27
    kandd        k2, k2, k1
    vpaddw       zmm6{k2}{z}, zmm6, zmm2
    vmovdqa64    [%3+64*(9+2*c)], zmm6
%assign c c+1
%endrep
%endmacro

; ----------------------------------------------------------------------------------------------------------- amx_unit_a
; void amx_unit_a(const uint8_t*ex /*rdi*/, const uint8_t*nib /*rsi*/, const uint16_t*A /*rdx*/, const uint16_t*AL /*rcx, may be 0*/,
;                 int cnt /*r8d*/, int g0 /*r9d*/, float*const*dst /*stack*/, uint16_t*BTB /*stack: 4*NB KB of scratch*/)
; Rows 16*g0 .. 16*g0+63 for cnt tokens. A (and AL, the low parts: x = hi + lo, both bf16) hold cnt contiguous rows of 2880
; bf16 inputs. dst[t][16*g0 ..] receives the 64 sums of token t.
;  1. the 4 x 90 B tiles of these 64 rows, once
;  2. per 16 tokens: tmm0-3 = the four row groups, tmm4 / tmm7 = activations hi / lo, tmm5 / tmm6 = B tiles
align 16
amx_unit_a:
    push         rbp
    mov          rbp, rsp
    push         rbx
    push         r12
    push         r13
    push         r14
    push         r15
    and          rsp, -64
    sub          rsp, 4096                     ; float tmp[4][256]
    vmovdqa64    zmm24, [c_kb]
    vmovdqa64    zmm25, [c_dup]
    vmovdqa64    zmm26, [c_pb]
    vpbroadcastw zmm27, [c_7fff]
    vpbroadcastw zmm28, [c_127]
    movsxd       r9, r9d
    imul         r10, r9, NB*16
    add          r10, rdi                      ; exponents of row group g0, block 0; the 4 groups follow each other
    imul         r11, r9, NB*256
    add          r11, rsi
    mov          r12, [rbp+24]                 ; BTB
    mov          ebx, 4*NB
align 16
.bt:
    MXBTILE      r10, r11, r12
    add          r10, 16
    add          r11, 256
    add          r12, 1024
    dec          ebx
    jnz          .bt
    mov          r13, rdx                      ; activations hi of token t0
    mov          r14, rcx                      ; lo, or 0
    xor          r15d, r15d                    ; t0
    mov          eax, DB2                      ; A tile row stride
    mov          esi, 64                       ; B tile row stride
    mov          r12, [rbp+24]
.tok:
    cmp          r15d, r8d
    jge          .done
    tilezero     tmm0
    tilezero     tmm1
    tilezero     tmm2
    tilezero     tmm3
    mov          rdi, r13
    mov          r10, r14
    mov          r11, r12
    mov          ebx, NB
    test         r14, r14
    jz           .hi
align 16
.b2:
    tileloadd    tmm4, [rdi+rax]
    tileloadd    tmm7, [r10+rax]
    tileloadd    tmm5, [r11+rsi]
    tdpbf16ps    tmm0, tmm4, tmm5
    tdpbf16ps    tmm0, tmm7, tmm5
    tileloadd    tmm6, [r11+rsi+NB*1024]
    tdpbf16ps    tmm1, tmm4, tmm6
    tdpbf16ps    tmm1, tmm7, tmm6
    tileloadd    tmm5, [r11+rsi+2*NB*1024]
    tdpbf16ps    tmm2, tmm4, tmm5
    tdpbf16ps    tmm2, tmm7, tmm5
    tileloadd    tmm6, [r11+rsi+3*NB*1024]
    tdpbf16ps    tmm3, tmm4, tmm6
    tdpbf16ps    tmm3, tmm7, tmm6
    add          rdi, 64
    add          r10, 64
    add          r11, 1024
    dec          ebx
    jnz          .b2
    jmp          .out
align 16
.hi:
    tileloadd    tmm4, [rdi+rax]
    tileloadd    tmm5, [r11+rsi]
    tdpbf16ps    tmm0, tmm4, tmm5
    tileloadd    tmm6, [r11+rsi+NB*1024]
    tdpbf16ps    tmm1, tmm4, tmm6
    tileloadd    tmm5, [r11+rsi+2*NB*1024]
    tdpbf16ps    tmm2, tmm4, tmm5
    tileloadd    tmm6, [r11+rsi+3*NB*1024]
    tdpbf16ps    tmm3, tmm4, tmm6
    add          rdi, 64
    add          r11, 1024
    dec          ebx
    jnz          .hi
.out:
    tilestored   [rsp+rsi], tmm0
    tilestored   [rsp+rsi+1024], tmm1
    tilestored   [rsp+rsi+2048], tmm2
    tilestored   [rsp+rsi+3072], tmm3
    mov          ebx, r8d
    sub          ebx, r15d
    cmp          ebx, 16
    jle          .nr
    mov          ebx, 16
.nr:                                           ; ebx tokens in this tile: copy their 4 x 16 sums out
    mov          rdi, [rbp+16]                 ; dst
    lea          rdi, [rdi+r15*8]
    mov          r10, rsp
    mov          r11, r9
    shl          r11, 6                        ; byte offset of row 16*g0
.cp:
    mov          rcx, [rdi]
    vmovups      zmm0, [r10]
    vmovups      zmm1, [r10+1024]
    vmovups      zmm2, [r10+2048]
    vmovups      zmm3, [r10+3072]
    vmovups      [rcx+r11], zmm0
    vmovups      [rcx+r11+64], zmm1
    vmovups      [rcx+r11+128], zmm2
    vmovups      [rcx+r11+192], zmm3
    add          rdi, 8
    add          r10, 64
    dec          ebx
    jnz          .cp
    add          r13, 16*DB2
    test         r14, r14
    jz           .nl
    add          r14, 16*DB2
.nl:
    add          r15d, 16
    jmp          .tok
.done:
    vzeroupper
    lea          rsp, [rbp-40]
    pop          r15
    pop          r14
    pop          r13
    pop          r12
    pop          rbx
    pop          rbp
    ret

; Q8 tile (576 B at %1: 16 f16 scales | 16 i16 row sums | 8 x 64 B weights) -> 2 KB at %2: B tile of the bf16 high parts,
; then B tile of the low parts. A weight q*d (int8 x f16) is exact in fp32; hi = bf16(q*d), lo = bf16(q*d - hi).
; zmm26 = byte order, zmm29 / zmm30 = row scale selectors
%macro Q8BTILE 2
    vcvtph2ps    zmm0, [%1]
    vpermps      zmm1, zmm29, zmm0             ; scales of rows 0..7, each twice
    vpermps      zmm2, zmm30, zmm0             ; rows 8..15
%assign c 0
%rep 8
    vpermb       zmm3, zmm26, [%1+64+64*c]
%assign hh 0
%rep 2
%if hh = 0
    vpmovsxbw    zmm4, ymm3
%else
    vextracti64x4 ymm4, zmm3, 1
    vpmovsxbw    zmm4, ymm4
%endif
    vpmovsxwd    zmm5, ymm4
    vcvtdq2ps    zmm5, zmm5
    vmulps       zmm5, zmm5, zmm1              ; rows 0..7
    vextracti64x4 ymm6, zmm4, 1
    vpmovsxwd    zmm6, ymm6
    vcvtdq2ps    zmm6, zmm6
    vmulps       zmm6, zmm6, zmm2              ; rows 8..15
    vcvtne2ps2bf16 zmm7, zmm6, zmm5            ; high parts
    vmovdqa64    [%2+64*(2*c+hh)], zmm7
    vpmovzxwd    zmm8, ymm7
    vpslld       zmm8, zmm8, 16
    vextracti64x4 ymm9, zmm7, 1
    vpmovzxwd    zmm9, ymm9
    vpslld       zmm9, zmm9, 16
    vsubps       zmm5, zmm5, zmm8
    vsubps       zmm6, zmm6, zmm9
    vcvtne2ps2bf16 zmm7, zmm6, zmm5            ; low parts
    vmovdqa64    [%2+1024+64*(2*c+hh)], zmm7
%assign hh hh+1
%endrep
%assign c c+1
%endrep
%endmacro

; ------------------------------------------------------------------------------------------------------------- q8_amx_a
; void q8_amx_a(const uint8_t*m /*rdi*/, long nb /*rsi*/, const uint16_t*AH /*rdx*/, const uint16_t*AL /*rcx*/, int K /*r8d*/,
;               int n /*r9d*/, int g0 /*stack*/, float*Y /*stack*/, long ys /*stack*/, uint16_t*QTB /*stack: 4*nb*2 KB scratch*/)
; Rows 16*g0 .. 16*g0+63 of a Q8 matrix with nb blocks of 32 inputs, for n tokens whose activations are AH + AL (bf16, K
; words per token). Y[t*ys + row] = Ah.Wh + Ah.Wl + Al.Wh.
%define QA_G0   16
%define QA_Y    24
%define QA_YS   32
%define QA_QTB  40
align 16
q8_amx_a:
    push         rbp
    mov          rbp, rsp
    push         rbx
    push         r12
    push         r13
    push         r14
    push         r15
    and          rsp, -64
    sub          rsp, 4096
    vmovdqa64    zmm26, [c_pb]
    vmovdqa32    zmm29, [c_da]
    vmovdqa32    zmm30, [c_db]
    movsxd       r10, dword [rbp+QA_G0]
    imul         r10, rsi
    imul         r10, r10, 576
    add          r10, rdi                      ; tile of row group g0, block 0; the 4 groups follow each other
    mov          r12, [rbp+QA_QTB]
    lea          rbx, [rsi*4]
align 16
.bt:
    Q8BTILE      r10, r12
    add          r10, 576
    add          r12, 2048
    dec          rbx
    jnz          .bt
    mov          r13, rdx                      ; AH of token t0
    mov          r14, rcx                      ; AL
    xor          r15d, r15d                    ; t0
    movsxd       rax, r8d
    add          rax, rax                      ; A tile row stride: 2K bytes
    mov          rdx, rsi
    shl          rdx, 11                       ; bytes between the B tiles of two row groups
    mov          ecx, 64
.tok:
    cmp          r15d, r9d
    jge          .done
    tilezero     tmm0
    tilezero     tmm1
    tilezero     tmm2
    tilezero     tmm3
    mov          rdi, r13
    mov          r10, r14
    mov          r11, [rbp+QA_QTB]
    mov          rbx, rsi
align 16
.b:
    tileloadd    tmm4, [rdi+rax]
    tileloadd    tmm5, [r10+rax]
    mov          r12, r11
%assign r 0
%rep 4
    tileloadd    tmm6, [r12+rcx]
    tileloadd    tmm7, [r12+rcx+1024]
    tdpbf16ps    tmm %+ r, tmm4, tmm6
    tdpbf16ps    tmm %+ r, tmm4, tmm7
    tdpbf16ps    tmm %+ r, tmm5, tmm6
    add          r12, rdx
%assign r r+1
%endrep
    add          rdi, 64
    add          r10, 64
    add          r11, 2048
    dec          rbx
    jnz          .b
    tilestored   [rsp+rcx], tmm0
    tilestored   [rsp+rcx+1024], tmm1
    tilestored   [rsp+rcx+2048], tmm2
    tilestored   [rsp+rcx+3072], tmm3
    mov          ebx, r9d
    sub          ebx, r15d
    cmp          ebx, 16
    jle          .nr
    mov          ebx, 16
.nr:
    mov          r11, [rbp+QA_YS]
    shl          r11, 2                        ; bytes between two tokens' rows of Y
    movsxd       rdi, r15d
    imul         rdi, r11
    add          rdi, [rbp+QA_Y]
    movsxd       r10, dword [rbp+QA_G0]
    shl          r10, 6
    add          rdi, r10                      ; Y[t0*ys + 16*g0]
    mov          r10, rsp
.cp:
    vmovups      zmm0, [r10]
    vmovups      zmm1, [r10+1024]
    vmovups      zmm2, [r10+2048]
    vmovups      zmm3, [r10+3072]
    vmovups      [rdi], zmm0
    vmovups      [rdi+64], zmm1
    vmovups      [rdi+128], zmm2
    vmovups      [rdi+192], zmm3
    add          rdi, r11
    add          r10, 64
    dec          ebx
    jnz          .cp
    lea          r13, [r13+rax*8]
    lea          r13, [r13+rax*8]              ; 16 tokens on
    lea          r14, [r14+rax*8]
    lea          r14, [r14+rax*8]
    add          r15d, 16
    jmp          .tok
.done:
    vzeroupper
    lea          rsp, [rbp-40]
    pop          r15
    pop          r14
    pop          r13
    pop          r12
    pop          rbx
    pop          rbp
    ret

; ----------------------------------------------------------------------------------------------------------- att_amx_a
; void att_amx_a(const attp*P /*rdi*/)   attention of one key/value group for the tokens u0..u1-1 of a prompt batch.
; attp: Kg @0, Vg @8 (this group's cached K and V, f16), BS @16, MB @24 (per token: first cached position and how many it
; attends to), sink @32 (8 floats), ob @40 (output, or 0: write to aob), qkv @48 (per token 5120 floats: its 64 queries of 64),
; aob @56 (per token 4096 floats), ktb @64, vtb @72, art @80 (scratch), u0 @88, u1 @92, lo @96, hi @100 (positions any of
; these tokens can see), g @104 (key/value group), attpl @108 (use the low part of the probabilities too).
; Positions go in blocks of 1024. Per block: K as hi+lo bf16 B tiles (16 positions, 32 dims per tile), V likewise (32
; positions, 16 dims). Then per 16 tokens and head: Q as hi+lo A tiles; scores = Qh.Kh + Qh.Kl + Ql.Kh, 64 positions at a
; time; masked running softmax per token (same as att_a); probabilities as bf16 A tiles; out += Ph.Vh + Ph.Vl (+ Pl.Vh).
; arow (per 16 tokens and head): m[16] @0, s[16] @64, o[16][64] @128; 4224 bytes.
%define P_KG 0
%define P_VG 8
%define P_BS 16
%define P_MB 24
%define P_SINK 32
%define P_OB 40
%define P_QKV 48
%define P_AOB 56
%define P_KTB 64
%define P_VTB 72
%define P_ART 80
%define P_U0 88
%define P_U1 92
%define P_LO 96
%define P_HI 100
%define P_G 104
%define P_PL 108
%define AROW 4224
%define L_QH 0
%define L_QL 2048
%define L_PH 4096
%define L_PL 6144
%define L_SC 8192
%define L_T  12288
%define L_LO 13312
%define L_HI 13376
%define L_MK 13440
%define L_B0 13456
%define L_B1 13460
%define L_NC 13464
%define L_NG 13468
%define L_NTT 13472
%define L_TT 13476
%define L_R0 13480
%define L_NR 13484
%define L_A  13488
%define L_E  13492
%define L_H  13496
%define L_C0 13500
%define L_CN 13504
%define L_PB 13508
%define L_M  13512
%define L_DC 13516
%define L_FR 13568
%macro F16HILO 2                   ; zmm0 = 32 f16 -> hi bf16 at %1, lo bf16 (of value - hi) at %2; uses zmm1-5
    vcvtph2ps    zmm1, ymm0
    vextracti64x4 ymm2, zmm0, 1
    vcvtph2ps    zmm2, ymm2
    vcvtne2ps2bf16 zmm3, zmm2, zmm1
    vmovdqa64    [%1], zmm3
    vpmovzxwd    zmm4, ymm3
    vpslld       zmm4, zmm4, 16
    vextracti64x4 ymm5, zmm3, 1
    vpmovzxwd    zmm5, ymm5
    vpslld       zmm5, zmm5, 16
    vsubps       zmm1, zmm1, zmm4
    vsubps       zmm2, zmm2, zmm5
    vcvtne2ps2bf16 zmm3, zmm2, zmm1
    vmovdqa64    [%2], zmm3
%endmacro
%macro HMAXA 0                     ; zmm0 -> xmm0 = largest of 16 floats (uses xmm1)
    vextractf64x4 ymm1, zmm0, 1
    vmaxps       ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vmaxps       xmm0, xmm0, xmm1
    vmovhlps     xmm1, xmm0, xmm0
    vmaxps       xmm0, xmm0, xmm1
    vmovshdup    xmm1, xmm0
    vmaxss       xmm0, xmm0, xmm1
%endmacro
%macro HADDA 1                     ; zmm%1 -> xmm%1 = sum of 16 floats, pairing (i,i+8), (i,i+4), (i,i+2), (0,1)
    vextractf64x4 ymm1, zmm%1, 1
    vaddps       ymm%1, ymm%1, ymm1
    vextractf128 xmm1, ymm%1, 1
    vaddps       xmm%1, xmm%1, xmm1
    vmovhlps     xmm1, xmm%1, xmm%1
    vaddps       xmm%1, xmm%1, xmm1
    vmovshdup    xmm1, xmm%1
    vaddss       xmm%1, xmm%1, xmm1
%endmacro
%macro EXPA 2                      ; %2 = exp(%1), %1 destroyed; constants zmm18-28, n in zmm6
    vmaxps       %1, %1, zmm18
    vminps       %1, %1, zmm19
    vmulps       zmm6, %1, zmm20
    vrndscaleps  zmm6, zmm6, 0
    vfnmadd231ps %1, zmm6, zmm21
    vfnmadd231ps %1, zmm6, zmm22
    vmovaps      %2, zmm23
    vfmadd213ps  %2, %1, zmm24
    vfmadd213ps  %2, %1, zmm25
    vfmadd213ps  %2, %1, zmm26
    vfmadd213ps  %2, %1, zmm27
    vfmadd213ps  %2, %1, zmm28
    vfmadd213ps  %2, %1, zmm28
    vscalefps    %2, %2, zmm6
%endmacro
%macro ATTCONST 0                  ; exp() constants zmm18-28, zmm29 = -3e38, zmm30 = 1/8: loaded once, and again after a call
    vbroadcastss zmm18, [c_am87]
    vbroadcastss zmm19, [c_ap88]
    vbroadcastss zmm20, [c_alog2e]
    vbroadcastss zmm21, [c_aln2hi]
    vbroadcastss zmm22, [c_aln2lo]
    vbroadcastss zmm23, [c_ai720]
    vbroadcastss zmm24, [c_ai120]
    vbroadcastss zmm25, [c_ai24]
    vbroadcastss zmm26, [c_ai6]
    vbroadcastss zmm27, [c_ahalf]
    vbroadcastss zmm28, [c_aone]
    vbroadcastss zmm29, [c_am3e38]
    vbroadcastss zmm30, [c_aeighth]
%endmacro
align 16
att_amx_a:
    push         rbp
    mov          rbp, rsp
    push         rbx
    push         r12
    push         r13
    push         r14
    push         r15
    and          rsp, -64
    sub          rsp, L_FR
    mov          rbx, rdi
    ATTCONST
    ; ---- start every (16 tokens, head) row: m = sink, s = 0, o = 0
    mov          eax, [rbx+P_U1]
    sub          eax, [rbx+P_U0]
    add          eax, 15
    shr          eax, 4
    mov          [rsp+L_NTT], eax
    shl          eax, 3
    xor          ecx, ecx
    mov          r12, [rbx+P_ART]
    mov          rsi, [rbx+P_SINK]
    vpxord       zmm1, zmm1, zmm1
.i0:
    cmp          ecx, eax
    jge          .i9
    mov          edx, ecx
    and          edx, 7
    vbroadcastss zmm0, [rsi+rdx*4]
    vmovaps      [r12], zmm0
    vmovaps      [r12+64], zmm1
    lea          rdi, [r12+128]
    mov          edx, 64
.i1:
    vmovaps      [rdi], zmm1
    add          rdi, 64
    dec          edx
    jnz          .i1
    add          r12, AROW
    inc          ecx
    jmp          .i0
.i9:
    mov          eax, [rbx+P_LO]
    and          eax, -32
    mov          [rsp+L_B0], eax
    ; ================================================================ one block of up to 1024 positions
.blk:
    mov          eax, [rsp+L_B0]
    cmp          eax, [rbx+P_HI]
    jge          .fin
    lea          ecx, [rax+1024]
    cmp          ecx, [rbx+P_HI]
    jle          .b1
    mov          ecx, [rbx+P_HI]
.b1:
    mov          [rsp+L_B1], ecx
    sub          ecx, eax
    lea          edx, [rcx+15]
    shr          edx, 4
    mov          [rsp+L_NC], edx               ; 16-position K tiles
    lea          edx, [rcx+31]
    shr          edx, 5
    mov          [rsp+L_NG], edx               ; 32-position V tile groups
    vmovdqa64    zmm31, [c_ili]
    ; ---- K tiles: per 16 positions two tiles (dims 0-31, 32-63), each hi then lo
    movsxd       rsi, dword [rsp+L_B0]
    shl          rsi, 7
    add          rsi, [rbx+P_KG]
    mov          rdi, [rbx+P_KTB]
    mov          ecx, [rsp+L_NC]
.k1:
    mov          edx, 2
.k2:
    mov          r8d, 16
.k3:
    vpermw       zmm0, zmm31, [rsi]            ; dims 2kp, 2kp+1 of the 16 positions, interleaved
    F16HILO      rdi, rdi+1024
    add          rsi, 64
    add          rdi, 64
    dec          r8d
    jnz          .k3
    add          rdi, 1024
    dec          edx
    jnz          .k2
    dec          ecx
    jnz          .k1
    ; ---- V tiles: per 32 positions four tiles (16 dims each); tile row kp = positions 2kp, 2kp+1; past the block: zeros
    mov          rdi, [rbx+P_VTB]
    xor          r8d, r8d                      ; group of 32 positions
.v1:
    cmp          r8d, [rsp+L_NG]
    jge          .v9
    xor          r9d, r9d                      ; 16 dims
.v2:
    mov          r10d, r8d
    shl          r10d, 5
    add          r10d, [rsp+L_B0]              ; position
    movsxd       rsi, r10d
    shl          rsi, 7
    add          rsi, [rbx+P_VG]
    mov          eax, r9d
    shl          eax, 5
    add          rsi, rax
    mov          r11d, 16
.v3:
    vpxord       zmm0, zmm0, zmm0
    cmp          r10d, [rsp+L_B1]
    jge          .v4
    vmovdqu      ymm0, [rsi]
    lea          eax, [r10+1]
    cmp          eax, [rsp+L_B1]
    jge          .v4
    vinserti64x4 zmm0, zmm0, [rsi+128], 1
.v4:
    vpermw       zmm0, zmm31, zmm0
    F16HILO      rdi, rdi+1024
    add          rdi, 64
    add          rsi, 256
    add          r10d, 2
    dec          r11d
    jnz          .v3
    add          rdi, 1024
    inc          r9d
    cmp          r9d, 4
    jl           .v2
    inc          r8d
    jmp          .v1
.v9:
    ; ---- every 16 tokens
    mov          dword [rsp+L_TT], 0
.t1:
    mov          eax, [rsp+L_TT]
    cmp          eax, [rsp+L_NTT]
    jge          .t9
    shl          eax, 4                        ; index of the tile's first token among u0..u1-1
    mov          ecx, eax
    add          ecx, [rbx+P_U0]
    mov          [rsp+L_R0], ecx
    mov          edx, [rbx+P_U1]
    sub          edx, ecx
    cmp          edx, 16
    jle          .t2
    mov          edx, 16
.t2:
    mov          [rsp+L_NR], edx               ; tokens in this tile
    mov          rsi, [rbx+P_BS]
    mov          rdi, [rbx+P_MB]
    lea          rsi, [rsi+rax*4]
    lea          rdi, [rdi+rax*4]
    mov          r8d, 0x7fffffff               ; lowest first position
    xor          r9d, r9d                      ; highest end
    xor          ecx, ecx
.t3:
    xor          eax, eax
    xor          r10d, r10d
    cmp          ecx, edx
    jge          .t4
    mov          eax, [rsi+rcx*4]
    mov          r10d, [rdi+rcx*4]
    add          r10d, eax
    cmp          eax, r8d
    cmovl        r8d, eax
    cmp          r10d, r9d
    cmovg        r9d, r10d
.t4:
    mov          [rsp+L_LO+rcx*4], eax
    mov          [rsp+L_HI+rcx*4], r10d
    inc          ecx
    cmp          ecx, 16
    jl           .t3
    mov          eax, [rsp+L_B0]
    cmp          r8d, eax
    cmovl        r8d, eax                      ; a: first position of this block any token sees
    mov          eax, [rsp+L_B1]
    cmp          r9d, eax
    cmovg        r9d, eax                      ; e: one past the last
    cmp          r8d, r9d
    jge          .tnext
    mov          [rsp+L_A], r8d
    mov          [rsp+L_E], r9d
    mov          dword [rsp+L_H], 0
    ; ---- one head
.h1:
    mov          eax, [rsp+L_TT]
    shl          eax, 3
    add          eax, [rsp+L_H]
    imul         rax, rax, AROW
    mov          r12, [rbx+P_ART]
    add          r12, rax                      ; this tile's and head's running state
    ; queries of the 16 tokens as hi+lo bf16 rows (a missing token repeats the first)
    mov          eax, [rbx+P_G]
    shl          eax, 3
    add          eax, [rsp+L_H]
    shl          eax, 8
    mov          r8, [rbx+P_QKV]
    add          r8, rax                       ; + (g*8+h)*64 floats
    lea          rdi, [rsp+L_QH]
    xor          ecx, ecx
.q1:
    mov          eax, ecx
    cmp          ecx, [rsp+L_NR]
    jl           .q2
    xor          eax, eax
.q2:
    add          eax, [rsp+L_R0]
    imul         rax, rax, 20480
    lea          rsi, [r8+rax]
%assign k 0
%rep 4
    vmovups      zmm0, [rsi+64*k]
    vcvtne2ps2bf16 zmm1, zmm0, zmm0          ; low half = bf16(zmm0); nasm 2.16 cannot encode vcvtneps2bf16 ymm, zmm
    vmovdqu      [rdi+32*k], ymm1
    vpmovzxwd    zmm2, ymm1
    vpslld       zmm2, zmm2, 16
    vsubps       zmm0, zmm0, zmm2
    vcvtne2ps2bf16 zmm1, zmm0, zmm0          ; low half = bf16(zmm0); nasm 2.16 cannot encode vcvtneps2bf16 ymm, zmm
    vmovdqu      [rdi+32*k+L_QL-L_QH], ymm1
%assign k k+1
%endrep
    add          rdi, 128
    inc          ecx
    cmp          ecx, 16
    jl           .q1
    mov          eax, [rsp+L_A]
    sub          eax, [rsp+L_B0]
    and          eax, -64
    mov          [rsp+L_C0], eax
    ; ---- 64 positions at a time
.c1:
    mov          eax, [rsp+L_B0]
    add          eax, [rsp+L_C0]
    cmp          eax, [rsp+L_E]
    jge          .c9
    mov          [rsp+L_PB], eax
    mov          ecx, [rsp+L_E]
    sub          ecx, eax
    add          ecx, 15
    shr          ecx, 4
    cmp          ecx, 4
    jle          .c2
    mov          ecx, 4
.c2:
    mov          [rsp+L_CN], ecx               ; 16-position tiles in this stretch
    ; scores: tmm0 = Qh.Kh + Qh.Kl + Ql.Kh over the two dim halves
    mov          eax, [rsp+L_C0]
    shr          eax, 4
    imul         rax, rax, 4096
    mov          r10, [rbx+P_KTB]
    add          r10, rax
    xor          edx, edx                      ; 64*cc
    mov          r8d, [rsp+L_CN]
    mov          eax, 128
    mov          ecx, 64
.s1:
    tilezero     tmm0
    tileloadd    tmm1, [rsp+rax+L_QH]
    tileloadd    tmm2, [rsp+rax+L_QL]
    tileloadd    tmm3, [r10+rcx]
    tileloadd    tmm4, [r10+rcx+1024]
    tdpbf16ps    tmm0, tmm1, tmm3
    tdpbf16ps    tmm0, tmm1, tmm4
    tdpbf16ps    tmm0, tmm2, tmm3
    tileloadd    tmm1, [rsp+rax+L_QH+64]
    tileloadd    tmm2, [rsp+rax+L_QL+64]
    tileloadd    tmm3, [r10+rcx+2048]
    tileloadd    tmm4, [r10+rcx+3072]
    tdpbf16ps    tmm0, tmm1, tmm3
    tdpbf16ps    tmm0, tmm1, tmm4
    tdpbf16ps    tmm0, tmm2, tmm3
    tilestored   [rsp+rcx+L_T], tmm0
%assign r 0
%rep 16
    vmovaps      zmm0, [rsp+L_T+64*r]
    vmovaps      [rsp+rdx+L_SC+256*r], zmm0
%assign r r+1
%endrep
    add          r10, 4096
    add          edx, 64
    dec          r8d
    jnz          .s1
    ; masked running softmax, one token at a time. r13 = token, r14 = its 64 scores
    xor          r13d, r13d
.r1:
    mov          rax, r13
    shl          rax, 8
    lea          r14, [rsp+rax+L_SC]
    cmp          r13d, [rsp+L_NR]
    jl           .r2
    vpxord       zmm0, zmm0, zmm0
    vmovaps      [r14], zmm0
    vmovaps      [r14+64], zmm0
    vmovaps      [r14+128], zmm0
    vmovaps      [r14+192], zmm0
    jmp          .rnext
.r2:
    vmovaps      zmm0, zmm29
    xor          esi, esi                      ; cc
    mov          edi, [rsp+L_PB]               ; first position of tile cc
.m1:
    xor          edx, edx                      ; mask of the positions of this tile the token attends to
    cmp          esi, [rsp+L_CN]
    jge          .m3
    mov          eax, [rsp+L_LO+r13*4]
    sub          eax, edi
    mov          ecx, [rsp+L_HI+r13*4]
    sub          ecx, edi
    test         eax, eax
    jns          .m2
    xor          eax, eax
.m2:
    cmp          ecx, 16
    jle          .m2b
    mov          ecx, 16
.m2b:
    cmp          eax, ecx
    jge          .m3
    mov          edx, 1
    shl          edx, cl
    dec          edx
    mov          r8d, 1
    mov          ecx, eax
    shl          r8d, cl
    dec          r8d
    not          r8d
    and          edx, r8d
.m3:
    mov          [rsp+L_MK+rsi*4], edx
    kmovw        k1, edx
    mov          eax, esi
    shl          eax, 6
    vmulps       zmm1{k1}{z}, zmm30, [r14+rax]
    vmovaps      [r14+rax], zmm1
    vmaxps       zmm0{k1}, zmm0, zmm1
    add          edi, 16
    inc          esi
    cmp          esi, 4
    jl           .m1
    HMAXA
    vucomiss     xmm0, [r12+r13*4]
    jbe          .keep
    vmovss       [rsp+L_M], xmm0
    vmovss       xmm0, [r12+r13*4]
    vsubss       xmm0, xmm0, [rsp+L_M]
    vzeroupper
    call         expf wrt ..plt
    vmulss       xmm1, xmm0, [r12+64+r13*4]
    vmovss       [r12+64+r13*4], xmm1
    mov          eax, [rsp+L_M]
    mov          [r12+r13*4], eax
    vbroadcastss zmm0, xmm0
    ATTCONST
    mov          rax, r13
    shl          rax, 8
%assign i 0
%rep 4
    vmulps       zmm1, zmm0, [r12+rax+128+64*i]
    vmovaps      [r12+rax+128+64*i], zmm1
%assign i i+1
%endrep
.keep:
    vbroadcastss zmm2, [r12+r13*4]
    vxorps       xmm3, xmm3, xmm3
%assign cc 0
%rep 4
    kmovw        k1, [rsp+L_MK+4*cc]
    vmovaps      zmm4, [r14+64*cc]
    vsubps       zmm4, zmm4, zmm2
    EXPA         zmm4, zmm5
    vmovaps      zmm5{k1}{z}, zmm5
    vmovaps      [r14+64*cc], zmm5
    vaddps       zmm3, zmm3, zmm5
%assign cc cc+1
%endrep
    HADDA        3
    vaddss       xmm3, xmm3, [r12+64+r13*4]
    vmovss       [r12+64+r13*4], xmm3
.rnext:
    inc          r13d
    cmp          r13d, 16
    jl           .r1
    ; probabilities as bf16 A-tile rows: hi, and lo when asked
    lea          rsi, [rsp+L_SC]
    lea          rdi, [rsp+L_PH]
    mov          ecx, 64
    mov          edx, [rbx+P_PL]
.p1:
    vmovaps      zmm0, [rsi]
    vcvtne2ps2bf16 zmm1, zmm0, zmm0          ; low half = bf16(zmm0); nasm 2.16 cannot encode vcvtneps2bf16 ymm, zmm
    vmovdqa      [rdi], ymm1
    test         edx, edx
    jz           .p2
    vpmovzxwd    zmm2, ymm1
    vpslld       zmm2, zmm2, 16
    vsubps       zmm0, zmm0, zmm2
    vcvtne2ps2bf16 zmm1, zmm0, zmm0          ; low half = bf16(zmm0); nasm 2.16 cannot encode vcvtneps2bf16 ymm, zmm
    vmovdqa      [rdi+L_PL-L_PH], ymm1
.p2:
    add          rsi, 64
    add          rdi, 32
    dec          ecx
    jnz          .p1
    ; values: per 16 dims, tmm0 = Ph.Vh + Ph.Vl (+ Pl.Vh) over the 32-position tiles of this stretch
    mov          dword [rsp+L_DC], 0
.d1:
    mov          eax, [rsp+L_C0]
    shr          eax, 5
    shl          eax, 2
    add          eax, [rsp+L_DC]
    shl          rax, 11
    mov          r10, [rbx+P_VTB]
    add          r10, rax                      ; V tile (pg0, dc); the next group of 32 positions is 4 tiles on
    mov          r8d, [rsp+L_CN]
    shl          r8d, 4
    add          r8d, 31
    shr          r8d, 5                        ; tiles of 32 positions
    lea          r11, [rsp+L_PH]
    mov          eax, 128
    mov          ecx, 64
    mov          edx, [rbx+P_PL]
    tilezero     tmm0
.d2:
    tileloadd    tmm1, [r11+rax]
    tileloadd    tmm3, [r10+rcx]
    tileloadd    tmm4, [r10+rcx+1024]
    tdpbf16ps    tmm0, tmm1, tmm3
    tdpbf16ps    tmm0, tmm1, tmm4
    test         edx, edx
    jz           .d3
    tileloadd    tmm2, [r11+rax+L_PL-L_PH]
    tdpbf16ps    tmm0, tmm2, tmm3
.d3:
    add          r11, 64
    add          r10, 8192
    dec          r8d
    jnz          .d2
    tilestored   [rsp+rcx+L_T], tmm0
    mov          eax, [rsp+L_DC]
    shl          eax, 6
    lea          rdi, [r12+rax+128]            ; o[0] + 16*dc
    lea          rsi, [rsp+L_T]
    mov          ecx, [rsp+L_NR]
.d4:
    vmovaps      zmm0, [rdi]
    vaddps       zmm0, zmm0, [rsi]
    vmovaps      [rdi], zmm0
    add          rdi, 256
    add          rsi, 64
    dec          ecx
    jnz          .d4
    inc          dword [rsp+L_DC]
    cmp          dword [rsp+L_DC], 4
    jl           .d1
    add          dword [rsp+L_C0], 64
    jmp          .c1
.c9:
    inc          dword [rsp+L_H]
    cmp          dword [rsp+L_H], 8
    jl           .h1
.tnext:
    inc          dword [rsp+L_TT]
    jmp          .t1
.t9:
    add          dword [rsp+L_B0], 1024
    jmp          .blk
    ; ================================================================ out = o / (s + exp(sink - m))
.fin:
    xor          r13d, r13d                    ; (16 tokens, head) row
.f1:
    mov          eax, [rsp+L_NTT]
    shl          eax, 3
    cmp          r13d, eax
    jge          .done
    imul         r12, r13, AROW
    add          r12, [rbx+P_ART]
    mov          eax, r13d
    shr          eax, 3
    shl          eax, 4
    add          eax, [rbx+P_U0]
    mov          [rsp+L_R0], eax
    mov          r15d, [rbx+P_U1]
    sub          r15d, eax
    cmp          r15d, 16
    jle          .f2
    mov          r15d, 16
.f2:
    xor          r14d, r14d                    ; token
.f3:
    cmp          r14d, r15d
    jge          .f9
    mov          eax, r13d
    and          eax, 7
    mov          rcx, [rbx+P_SINK]
    vmovss       xmm0, [rcx+rax*4]
    vsubss       xmm0, xmm0, [r12+r14*4]
    vzeroupper
    call         expf wrt ..plt
    vaddss       xmm0, xmm0, [r12+64+r14*4]
    vmovss       xmm1, [c_aone]
    vdivss       xmm1, xmm1, xmm0
    vbroadcastss zmm1, xmm1
    mov          eax, [rsp+L_R0]
    add          eax, r14d
    mov          rdi, [rbx+P_OB]
    test         rdi, rdi
    jz           .f4
    sub          eax, [rbx+P_U0]
    jmp          .f5
.f4:
    mov          rdi, [rbx+P_AOB]
.f5:
    movsxd       rax, eax
    shl          rax, 14
    add          rdi, rax
    mov          eax, [rbx+P_G]
    shl          eax, 3
    mov          ecx, r13d
    and          ecx, 7
    add          eax, ecx
    shl          eax, 8
    add          rdi, rax
    mov          rax, r14
    shl          rax, 8
%assign y 0
%rep 4
    vmulps       zmm0, zmm1, [r12+rax+128+64*y]
    vmovups      [rdi+64*y], zmm0
%assign y y+1
%endrep
    inc          r14d
    jmp          .f3
.f9:
    inc          r13d
    jmp          .f1
.done:
    vzeroupper
    lea          rsp, [rbp-40]
    pop          r15
    pop          r14
    pop          r13
    pop          r12
    pop          rbx
    pop          rbp
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
