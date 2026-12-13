; gen.asm -- the generation-time kernels of engine_oss (gpt-oss), hand-written. AVX-512 F/BW/VL/DQ/VNNI/VBMI/FP16-convert.
;   q8_a    Q8_0 matrix x quantised activation (attention projections, output layer), 4 row groups (64 rows) per pass
;   sk_a    4-bit sketch of the output layer x activation (candidate tokens)
;   att_a   attention over a block of cached positions for the 8 heads of one key/value group, running softmax
; Each one computes exactly what its C reference in oss/engine_oss.c computes (q8_rows, sk_rows, att_block; run the engine
; with NOASM=1 to use those). oss/ref/gen_test.c compares the two bit for bit.
; System V AMD64. qact layout: q[4096] @0, u[4096] @4096, q2[4096] @8192, u2[4096] @12288, float d[128] @16384, int32 s[128] @16896.
default rel
global q8_a
global sk_a
global att_a
extern expf

%define QA_Q   0
%define QA_U   4096
%define QA_U2  12288
%define QA_D   16384
%define NB     90                 ; 32-wide blocks per row of the model width (2880)
; Software prefetch distances in bytes for attention (0 = none): keys in the score pass, values in the value pass.
; Measured with oss/ref/att_mt.c at 45,000 positions x 18 layers on 24 threads: none 13.6 ms per token (122 GB/s),
; 2048 / 2048 10.0-10.4 ms (160-166 GB/s); 512 to 4096 all help, the differences between them are within noise.
%ifndef ATT_PFK
%define ATT_PFK 2048
%endif
%ifndef ATT_PFV
%define ATT_PFV 2048
%endif
%define ASTRB  4224               ; bytes between the score rows of two heads: (1024+32) floats

section .rodata
align 64
c_idt:    db 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
c_16512:  dd 16512                ; 128*129
c_f2048:  dd 0x45000000
c_f16:    dd 0x41800000
c_eighth: dd 0x3E000000
c_m3e38:  dd 0xFF61B1E6           ; -3e38
c_m87:    dd 0xC2AE0000           ; exp(): clamp, 1/ln2, ln2 in two parts, 1/720 1/120 1/24 1/6 1/2 1
c_p88:    dd 0x42B00000
c_log2e:  dd 0x3FB8AA3B
c_ln2hi:  dd 0x3F317200
c_ln2lo:  dd 0x35BFBE8E
c_i720:   dd 0x3AB60B61
c_i120:   dd 0x3C088889
c_i24:    dd 0x3D2AAAAB
c_i6:     dd 0x3E2AAAAB
c_half:   dd 0x3F000000
c_one:    dd 0x3F800000

section .text

; ----------------------------------------------------------------------------------------------------------------- q8_a
; void q8_a(const uint8_t*m /*rdi*/, long nb /*rsi*/, const qact*a /*rdx*/, float*y /*rcx*/, long g0 /*r8*/, long g1 /*r9*/,
;           int a16 /*stack*/, int pfq /*stack*/)
; Tile (576 B) per row group and block: 16 f16 scales | 16 i16 row sums | 8 x 64 B weights, vector c holding bytes 4c..4c+3 of
; each of the 16 rows, so one VPDPBUSD against a broadcast activation dword gives 16 rows x 4 inputs.
; a16: activations are 15 bits, two int8 passes (hi = u-128, lo = u2-128): value = 128*dp_hi + dp_lo - 128*129*rowsum.
; zmm0-7 hi activations, zmm8-15 lo activations, zmm16-19 the four row groups' sums, zmm24 block scale, zmm25 = 16512.
%macro Q8PF 1
    test         r14, r14
    jz           %%n
%assign k 0
%rep 9
    prefetcht0   [%1+r14+64*k]
%assign k k+1
%endrep
%%n:
%endmacro
%macro Q8TILE2 2                  ; %1 tile pointer (advanced), %2 accumulator zmm number
    Q8PF         %1
    vpxord       zmm20, zmm20, zmm20
    vpxord       zmm21, zmm21, zmm21
    vpxord       zmm22, zmm22, zmm22
    vpxord       zmm23, zmm23, zmm23
%assign c 0
%rep 4
    vmovdqa64    zmm26, [%1+64+128*c]
    vmovdqa64    zmm27, [%1+128+128*c]
    vpdpbusd     zmm20, zmm %+ %eval(2*c), zmm26
    vpdpbusd     zmm21, zmm %+ %eval(2*c+1), zmm27
    vpdpbusd     zmm22, zmm %+ %eval(8+2*c), zmm26
    vpdpbusd     zmm23, zmm %+ %eval(9+2*c), zmm27
%assign c c+1
%endrep
    vpmovsxwd    zmm26, [%1+32]
    vpaddd       zmm20, zmm20, zmm21
    vpslld       zmm20, zmm20, 7
    vpaddd       zmm22, zmm22, zmm23
    vpaddd       zmm20, zmm20, zmm22
    vpmulld      zmm26, zmm26, zmm25
    vpsubd       zmm20, zmm20, zmm26
    vcvtdq2ps    zmm20, zmm20
    vcvtph2ps    zmm27, [%1]
    vmulps       zmm27, zmm27, zmm24
    vfmadd231ps  zmm%2, zmm20, zmm27
    add          %1, 576
%endmacro
%macro Q8TILE1 2                  ; 8-bit activations: one pass
    Q8PF         %1
    vpxord       zmm20, zmm20, zmm20
    vpxord       zmm21, zmm21, zmm21
%assign c 0
%rep 4
    vpdpbusd     zmm20, zmm %+ %eval(2*c), [%1+64+128*c]
    vpdpbusd     zmm21, zmm %+ %eval(2*c+1), [%1+128+128*c]
%assign c c+1
%endrep
    vpmovsxwd    zmm26, [%1+32]
    vpaddd       zmm20, zmm20, zmm21
    vpslld       zmm26, zmm26, 7
    vpsubd       zmm20, zmm20, zmm26
    vcvtdq2ps    zmm20, zmm20
    vcvtph2ps    zmm27, [%1]
    vmulps       zmm27, zmm27, zmm24
    vfmadd231ps  zmm%2, zmm20, zmm27
    add          %1, 576
%endmacro
align 16
q8_a:
    push         rbx
    push         rbp
    push         r12
    push         r13
    push         r14
    push         r15
    sub          rsp, 8                        ; [rsp] = row groups in this pass
    mov          ebp, [rsp+64]                 ; a16
    movsxd       r14, dword [rsp+72]
    imul         r14, r14, 576                 ; prefetch distance in bytes
    imul         r15, rsi, 576                 ; bytes per row group
    vpbroadcastd zmm25, [c_16512]
.grp:
    cmp          r8, r9
    jge          .done
    mov          rax, r9
    sub          rax, r8
    cmp          rax, 4
    jle          .ng
    mov          eax, 4
.ng:
    mov          [rsp], eax
    mov          r10, r8
    imul         r10, r15
    add          r10, rdi                      ; the four row groups (a missing one re-reads the first)
    mov          r11, r10
    mov          r12, r10
    mov          r13, r10
    cmp          eax, 1
    jle          .ptr
    add          r11, r15
    cmp          eax, 2
    jle          .ptr
    lea          r12, [r10+r15*2]
    cmp          eax, 3
    jle          .ptr
    lea          r13, [r12+r15]
.ptr:
    vpxord       zmm16, zmm16, zmm16
    vpxord       zmm17, zmm17, zmm17
    vpxord       zmm18, zmm18, zmm18
    vpxord       zmm19, zmm19, zmm19
    xor          ebx, ebx                      ; block
align 16
.blk:
    cmp          rbx, rsi
    jge          .store
    mov          rax, rbx
    shl          rax, 5
%assign j 0
%rep 8
    vpbroadcastd zmm %+ j, [rdx+QA_U+rax+4*j]
%assign j j+1
%endrep
    vbroadcastss zmm24, [rdx+QA_D+rbx*4]
    test         ebp, ebp
    jz           .one
%assign j 0
%rep 8
    vpbroadcastd zmm %+ %eval(8+j), [rdx+QA_U2+rax+4*j]
%assign j j+1
%endrep
    Q8TILE2      r10, 16
    Q8TILE2      r11, 17
    Q8TILE2      r12, 18
    Q8TILE2      r13, 19
    inc          rbx
    jmp          .blk
.one:
    Q8TILE1      r10, 16
    Q8TILE1      r11, 17
    Q8TILE1      r12, 18
    Q8TILE1      r13, 19
    inc          rbx
    jmp          .blk
.store:
    mov          eax, [rsp]
    mov          r10, r8
    shl          r10, 6
    add          r10, rcx
    vmovups      [r10], zmm16
    cmp          eax, 1
    jle          .next
    vmovups      [r10+64], zmm17
    cmp          eax, 2
    jle          .next
    vmovups      [r10+128], zmm18
    cmp          eax, 3
    jle          .next
    vmovups      [r10+192], zmm19
.next:
    add          r8, 4
    jmp          .grp
.done:
    vzeroupper
    add          rsp, 8
    pop          r15
    pop          r14
    pop          r13
    pop          r12
    pop          rbp
    pop          rbx
    ret

; ----------------------------------------------------------------------------------------------------------------- sk_a
; void sk_a(const uint8_t*sc /*rdi*/, const uint8_t*nib /*rsi*/, const qact*a /*rdx*/, const int32_t*SHI /*rcx*/, float*y /*r8*/,
;           long g0 /*r9*/, long g1 /*stack*/, int a16 /*stack*/, int pfm /*stack*/)
; Sketch: per row group and block 16 f16 scales (sc, 32 B) and 4 x 64 B of nibbles (nib, 256 B): low nibbles are inputs
; 4c..4c+3, high nibbles inputs 16+4c.., each nibble = round(w/16)+8. Against the hi activation bytes only:
; y = scale * d * f * (sum nibble*q - 8*sum q), f = 2048 for 15-bit activations, 16 for 8-bit ones.
; zmm0-7 activations, zmm16-19 sums, zmm23 = 8*SHI[b], zmm24 = d[b]*f, zmm28 = f, zmm29 = nibble mask table.
%define SK_N   0                   ; stack: nibble pointers of the 4 row groups
%define SK_S   32                  ;        scale pointers
%define SK_G   64                  ;        current row group, groups in this pass
%define SK_NG  72
%define SK_FR  88                  ; 6 pushes + return = 56; 56+88 = 144
%macro SKTILE 2                    ; %1 = 0..3, %2 accumulator zmm number
    mov          r10, [rsp+SK_N+8*%1]
    lea          r12, [r10+rax*8]
    mov          r11, [rsp+SK_S+8*%1]
    test         r9, r9
    jz           %%n
    prefetcht0   [r12+r9]
    prefetcht0   [r12+r9+64]
    prefetcht0   [r12+r9+128]
    prefetcht0   [r12+r9+192]
%%n:
    vpxord       zmm20, zmm20, zmm20
    vpxord       zmm21, zmm21, zmm21
%assign c 0
%rep 4
    vmovdqa64    zmm26, [r12+64*c]
    vpermb       zmm27, zmm26, zmm29           ; low nibbles
    vpdpbusd     zmm20, zmm27, zmm %+ c
    vpsrlw       zmm26, zmm26, 4
    vpermb       zmm27, zmm26, zmm29           ; high nibbles
    vpdpbusd     zmm21, zmm27, zmm %+ %eval(4+c)
%assign c c+1
%endrep
    vpaddd       zmm20, zmm20, zmm21
    vpsubd       zmm20, zmm20, zmm23
    vcvtdq2ps    zmm20, zmm20
    vcvtph2ps    zmm27, [r11+rax]
    vmulps       zmm27, zmm27, zmm24
    vfmadd231ps  zmm%2, zmm20, zmm27
%endmacro
%macro SKPTR 1                     ; pointers of row group g+%1, or of the first one again when there are fewer than 4
    mov          r10, r14
    cmp          eax, %1
    jle          %%f
    add          r10, %1
%%f:
    imul         r11, r10, NB*256
    add          r11, rsi
    mov          [rsp+SK_N+8*%1], r11
    imul         r11, r10, NB*32
    add          r11, rdi
    mov          [rsp+SK_S+8*%1], r11
%endmacro
align 16
sk_a:
    push         rbx
    push         rbp
    push         r12
    push         r13
    push         r14
    push         r15
    sub          rsp, SK_FR
    mov          r13, [rsp+SK_FR+56]           ; g1
    mov          eax, [rsp+SK_FR+64]           ; a16
    vmovss       xmm28, [c_f16]
    test         eax, eax
    jz           .f
    vmovss       xmm28, [c_f2048]
.f:
    mov          [rsp+SK_G], r9
    movsxd       r9, dword [rsp+SK_FR+72]
    shl          r9, 8                         ; prefetch distance in bytes
    vbroadcasti32x4 zmm29, [c_idt]
.grp:
    mov          r14, [rsp+SK_G]
    cmp          r14, r13
    jge          .done
    mov          rax, r13
    sub          rax, r14
    cmp          rax, 4
    jle          .ng
    mov          eax, 4
.ng:
    mov          [rsp+SK_NG], eax
    SKPTR        0
    SKPTR        1
    SKPTR        2
    SKPTR        3
    vpxord       zmm16, zmm16, zmm16
    vpxord       zmm17, zmm17, zmm17
    vpxord       zmm18, zmm18, zmm18
    vpxord       zmm19, zmm19, zmm19
    xor          eax, eax                      ; 32*block
    xor          ebx, ebx                      ; block
align 16
.blk:
%assign j 0
%rep 8
    vpbroadcastd zmm %+ j, [rdx+QA_Q+rax+4*j]
%assign j j+1
%endrep
    mov          r10d, [rcx+rbx*4]
    shl          r10d, 3
    vpbroadcastd zmm23, r10d
    vmovss       xmm24, [rdx+QA_D+rbx*4]
    vmulss       xmm24, xmm24, xmm28
    vbroadcastss zmm24, xmm24
    SKTILE       0, 16
    SKTILE       1, 17
    SKTILE       2, 18
    SKTILE       3, 19
    add          eax, 32
    inc          ebx
    cmp          ebx, NB
    jl           .blk
    mov          eax, [rsp+SK_NG]
    mov          r10, r14
    shl          r10, 6
    add          r10, r8
    vmovups      [r10], zmm16
    cmp          eax, 1
    jle          .next
    vmovups      [r10+64], zmm17
    cmp          eax, 2
    jle          .next
    vmovups      [r10+128], zmm18
    cmp          eax, 3
    jle          .next
    vmovups      [r10+192], zmm19
.next:
    add          qword [rsp+SK_G], 4
    jmp          .grp
.done:
    vzeroupper
    add          rsp, SK_FR
    pop          r15
    pop          r14
    pop          r13
    pop          r12
    pop          rbp
    pop          rbx
    ret

; ---------------------------------------------------------------------------------------------------------------- att_a
; void att_a(attst*S /*rdi*/, const float*q /*rsi*/, const uint16_t*Kg /*rdx*/, const uint16_t*Vg /*rcx*/, int a /*r8d*/,
;            int n /*r9d*/, float*scr /*stack*/)
; attst: float m[8] @0 (largest score so far per head), sum[8] @32 (sum of exp(score-m)), acc[8][64] @64 (sum of exp(score-m)*V).
; K is stored 16 positions at a time with the 64 dimensions side by side ([16 positions][dim][position], f16), V per
; position (64 f16). scr: 8 rows of 1056 floats; row h holds head h's scores for this block, 16 floats of padding in front.
;  1. scores of 16 positions x 8 heads: 64 x 8 multiply-adds, two running sums per head (even and odd dimensions), / 8
;  2. per head: block maximum; if it beats m, rescale sum and acc by exp(m-max); scores -> exp(score-m), add them to sum
;  3. acc += exp(score-m) * V, four heads at a time so each V is read once per half
%define AT_M    0
%define AT_TAIL 4
%define AT_NV   8
%define AT_N    12
%define AT_A    16
%define AT_FR   40                 ; 6 pushes + return = 56; 56+40 = 96
%macro HMAX 0                      ; zmm0 -> xmm0 = largest of its 16 floats (uses xmm1)
    vextractf64x4 ymm1, zmm0, 1
    vmaxps       ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vmaxps       xmm0, xmm0, xmm1
    vmovhlps     xmm1, xmm0, xmm0
    vmaxps       xmm0, xmm0, xmm1
    vmovshdup    xmm1, xmm0
    vmaxss       xmm0, xmm0, xmm1
%endmacro
%macro HADD 1                      ; zmm%1 -> xmm%1 = sum of its 16 floats, pairing (i, i+8), (i, i+4), (i, i+2), (0, 1); uses xmm1
    vextractf64x4 ymm1, zmm%1, 1
    vaddps       ymm%1, ymm%1, ymm1
    vextractf128 xmm1, ymm%1, 1
    vaddps       xmm%1, xmm%1, xmm1
    vmovhlps     xmm1, xmm%1, xmm%1
    vaddps       xmm%1, xmm%1, xmm1
    vmovshdup    xmm1, xmm%1
    vaddss       xmm%1, xmm%1, xmm1
%endmacro
%macro EXP512 2                    ; %2 = exp(%1), %1 destroyed; constants in zmm18-28, n in zmm6
    vmaxps       %1, %1, zmm18
    vminps       %1, %1, zmm19
    vmulps       zmm6, %1, zmm20
    vrndscaleps  zmm6, zmm6, 0                 ; n = nearest integer to x/ln2
    vfnmadd231ps %1, zmm6, zmm21               ; r = x - n*ln2 (two parts)
    vfnmadd231ps %1, zmm6, zmm22
    vmovaps      %2, zmm23                     ; degree-6 polynomial in r
    vfmadd213ps  %2, %1, zmm24
    vfmadd213ps  %2, %1, zmm25
    vfmadd213ps  %2, %1, zmm26
    vfmadd213ps  %2, %1, zmm27
    vfmadd213ps  %2, %1, zmm28
    vfmadd213ps  %2, %1, zmm28
    vscalefps    %2, %2, zmm6                  ; * 2^n
%endmacro
align 16
att_a:
    push         rbx
    push         rbp
    push         r12
    push         r13
    push         r14
    push         r15
    sub          rsp, AT_FR
    mov          rbx, rdi                      ; S
    mov          r12, rsi                      ; q
    mov          r13, rdx                      ; Kg
    mov          r14, rcx                      ; Vg
    mov          r15, [rsp+AT_FR+56]
    add          r15, 64                       ; sc: past the padding of row 0
    mov          ebp, r8d                      ; a
    mov          [rsp+AT_A], r8d
    mov          [rsp+AT_N], r9d
    ; ---- 1. scores
    vbroadcastss zmm31, [c_eighth]
    mov          r10d, r8d
    and          r10d, -16                     ; first block of 16 positions
    lea          r11d, [r8+r9]                 ; one past the last position
.v:
    cmp          r10d, r11d
    jge          .soft
    movsxd       rax, r10d
    shl          rax, 7
    lea          rdi, [r13+rax]                ; this block of 16 keys
%assign h 0
%rep 16
    vxorps       xmm %+ h, xmm %+ h, xmm %+ h
%assign h h+1
%endrep
    mov          rsi, r12                      ; q, walked with a plain pointer: an indexed load would not fuse with the multiply-add
    xor          ecx, ecx                      ; pair of dimensions
align 16
.d:
%if ATT_PFK
    prefetcht0   [rdi+ATT_PFK]
%endif
    vcvtph2ps    zmm16, [rdi]
    vcvtph2ps    zmm17, [rdi+32]
%assign h 0
%rep 8
    vfmadd231ps  zmm %+ h, zmm16, [rsi+256*h]{1to16}
    vfmadd231ps  zmm %+ %eval(8+h), zmm17, [rsi+256*h+4]{1to16}
%assign h h+1
%endrep
    add          rdi, 64
    add          rsi, 8
    inc          ecx
    cmp          ecx, 32
    jl           .d
    mov          eax, r10d
    sub          eax, ebp
    movsxd       rax, eax
    lea          rdi, [r15+rax*4]              ; positions before a land in the padding
%assign h 0
%rep 8
    vaddps       zmm %+ h, zmm %+ h, zmm %+ %eval(8+h)
    vmulps       zmm %+ h, zmm %+ h, zmm31
    vmovups      [rdi+ASTRB*h], zmm %+ h
%assign h h+1
%endrep
    add          r10d, 16
    jmp          .v
    ; ---- 2. running softmax, one head at a time. r12 = head, r13 = its score row
.soft:
    mov          eax, [rsp+AT_N]
    mov          ecx, eax
    and          eax, -16
    mov          [rsp+AT_NV], eax              ; whole 16s
    and          ecx, 15
    mov          eax, 1
    shl          eax, cl
    dec          eax
    mov          [rsp+AT_TAIL], eax            ; mask of the last partial 16
    xor          r12d, r12d
.head:
    imul         r13, r12, ASTRB
    add          r13, r15
    vbroadcastss zmm0, [c_m3e38]
    mov          rdx, r13
    xor          eax, eax
.mx:
    cmp          eax, [rsp+AT_NV]
    jge          .mxt
    vmaxps       zmm0, zmm0, [rdx]
    add          rdx, 64
    add          eax, 16
    jmp          .mx
.mxt:
    mov          ecx, [rsp+AT_TAIL]
    test         ecx, ecx
    jz           .mxd
    kmovw        k1, ecx
    vmaxps       zmm0{k1}, zmm0, [rdx]
.mxd:
    HMAX
    vucomiss     xmm0, [rbx+r12*4]
    jbe          .keep                         ; block maximum does not beat m
    vmovss       [rsp+AT_M], xmm0
    vmovss       xmm0, [rbx+r12*4]
    vsubss       xmm0, xmm0, [rsp+AT_M]
    vzeroupper
    call         expf wrt ..plt                ; f = exp(m - max), at most once per head and block
    vmulss       xmm1, xmm0, [rbx+32+r12*4]
    vmovss       [rbx+32+r12*4], xmm1          ; sum *= f
    mov          eax, [rsp+AT_M]
    mov          [rbx+r12*4], eax              ; m = max
    vbroadcastss zmm0, xmm0
    mov          rax, r12
    shl          rax, 8
%assign i 0
%rep 4
    vmulps       zmm1, zmm0, [rbx+rax+64+64*i]
    vmovups      [rbx+rax+64+64*i], zmm1       ; acc *= f
%assign i i+1
%endrep
.keep:
    vbroadcastss zmm18, [c_m87]
    vbroadcastss zmm19, [c_p88]
    vbroadcastss zmm20, [c_log2e]
    vbroadcastss zmm21, [c_ln2hi]
    vbroadcastss zmm22, [c_ln2lo]
    vbroadcastss zmm23, [c_i720]
    vbroadcastss zmm24, [c_i120]
    vbroadcastss zmm25, [c_i24]
    vbroadcastss zmm26, [c_i6]
    vbroadcastss zmm27, [c_half]
    vbroadcastss zmm28, [c_one]
    vbroadcastss zmm2, [rbx+r12*4]             ; m
    vxorps       xmm3, xmm3, xmm3              ; sum of this block's exp(score-m)
    mov          rdx, r13
    xor          eax, eax
.ex:
    cmp          eax, [rsp+AT_NV]
    jge          .ext
    vmovups      zmm4, [rdx]
    vsubps       zmm4, zmm4, zmm2
    EXP512       zmm4, zmm5
    vmovups      [rdx], zmm5
    vaddps       zmm3, zmm3, zmm5
    add          rdx, 64
    add          eax, 16
    jmp          .ex
.ext:
    mov          ecx, [rsp+AT_TAIL]
    test         ecx, ecx
    jz           .exd
    kmovw        k1, ecx
    vmovups      zmm4, [rdx]
    vsubps       zmm4, zmm4, zmm2
    EXP512       zmm4, zmm5
    vmovaps      zmm5{k1}{z}, zmm5
    vmovups      [rdx], zmm5
    vaddps       zmm3, zmm3, zmm5
.exd:
    HADD         3
    vaddss       xmm3, xmm3, [rbx+32+r12*4]
    vmovss       [rbx+32+r12*4], xmm3
    inc          r12d
    cmp          r12d, 8
    jl           .head
    ; ---- 3. values: acc[head] += exp(score-m) * V, heads 0-3 then 4-7
    movsxd       rax, dword [rsp+AT_A]
    shl          rax, 7
    add          r14, rax                      ; V of the first position
    xor          r12d, r12d                    ; half
.half:
    mov          rax, r12
    shl          rax, 10
    lea          rdi, [rbx+rax+64]             ; acc of this half's first head
%assign x 0
%rep 16
    vmovups      zmm %+ x, [rdi+64*x]
%assign x x+1
%endrep
    imul         rsi, r12, 4*ASTRB
    add          rsi, r15                      ; score row of this half's first head
    mov          rdx, r14
    mov          ecx, [rsp+AT_N]
    test         ecx, ecx
    jle          .vend
align 16
.vj:
%if ATT_PFV
    prefetcht0   [rdx+ATT_PFV]
    prefetcht0   [rdx+ATT_PFV+64]
%endif
    vcvtph2ps    zmm16, [rdx]
    vcvtph2ps    zmm17, [rdx+32]
    vcvtph2ps    zmm18, [rdx+64]
    vcvtph2ps    zmm19, [rdx+96]
%assign i 0
%rep 4
    vbroadcastss zmm20, [rsi+ASTRB*i]
    vfmadd231ps  zmm %+ %eval(4*i), zmm20, zmm16
    vfmadd231ps  zmm %+ %eval(4*i+1), zmm20, zmm17
    vfmadd231ps  zmm %+ %eval(4*i+2), zmm20, zmm18
    vfmadd231ps  zmm %+ %eval(4*i+3), zmm20, zmm19
%assign i i+1
%endrep
    add          rdx, 128
    add          rsi, 4
    dec          ecx
    jnz          .vj
.vend:
%assign x 0
%rep 16
    vmovups      [rdi+64*x], zmm %+ x
%assign x x+1
%endrep
    inc          r12d
    cmp          r12d, 2
    jl           .half
    vzeroupper
    add          rsp, AT_FR
    pop          r15
    pop          r14
    pop          r13
    pop          r12
    pop          rbp
    pop          rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
