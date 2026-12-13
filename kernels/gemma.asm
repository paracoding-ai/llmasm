; gemma.asm -- hand-written kernels of the Gemma 4 engine (bench/engine_gemma.c).
;   bfbt4_a   one weight tile: 16 rows x 32 inputs of repacked Q4_0 (16 f16 scales + 256 bytes of 4-bit codes)
;             -> a 16 x 32 bf16 AMX tile. Same arithmetic as bf_btile3 in the C file (convert, one FMA, round to
;             nearest even), so the tile is bit-identical.
;   vnni4_a   the writing-path weight product (one token at a time or a few drafts): one group of 16 rows of repacked
;             Q4_0 x up to 8 tokens of int8 activations with VPDPBUSD. Same arithmetic as gemm_t in the C file.
;   amxv_a    THE writing kernel: one group of 16 rows of Q4_0 x 2..16 tokens (a token and its drafts) with AMX int8
;             (TDPBSUD), two blocks of 32 inputs at a time, software-pipelined. Same arithmetic as gemm_v in the C file.
;   vnni6_a   the same product for the 6-bit output layer (tiles built from Q6_K: two scales per row, codes 0..63).
;   amax_a    largest value and its index in a slice of a row of logits, 16 lanes (the caller picks among the 16).
;   atdot_a   the two tile loops of batched attention (scores = Q x K, output += P x V): up to 80 queries against a run
;             of key or value tiles, sums loaded from / stored to rows of any stride.
;   bfdot_a   the inner loop of the prompt-reading weight product: for one group of 16 rows and up to 48 tokens,
;             over nks blocks of 32 inputs: C[t] += A[t][b] * B[b] with TDPBF16PS; partial sums come in from / go
;             out to memory.
; The calling thread has loaded the tile configuration (8 tiles of 16 rows x 64 bytes: amx_cfg_bf in the C file).
; NOASM=1 makes the engine use the C versions; both give the same tokens.
default rel
global bfbt4_a
global bfdot_a
global vnni4_a
global atdot_a
global amxv_a
global vnni6_a
global amax_a
global moe_route_a
global moe_logits_a
global moe_pick_a

section .rodata
align 32
MR_M88: times 8 dd -88.0
MR_L2E: times 8 dd 1.4426950408889634
MR_LN2: times 8 dd 0.6931471805599453
MR_C6:  times 8 dd 0.001388888888888889
MR_C5:  times 8 dd 0.008333333333333333
MR_C4:  times 8 dd 0.041666666666666664
MR_C3:  times 8 dd 0.16666666666666666
MR_C2:  times 8 dd 0.5
MR_ONE: times 8 dd 1.0
align 64
g_x0:  db 0,0,0,0,1,0,0,0,4,0,0,0,5,0,0,0,8,0,0,0,9,0,0,0,12,0,0,0,13,0,0,0,16,0,0,0,17,0,0,0,20,0,0,0,21,0,0,0,24,0,0,0,25,0,0,0,28,0,0,0,29,0,0,0
g_x1:  db 32,0,0,0,33,0,0,0,36,0,0,0,37,0,0,0,40,0,0,0,41,0,0,0,44,0,0,0,45,0,0,0,48,0,0,0,49,0,0,0,52,0,0,0,53,0,0,0,56,0,0,0,57,0,0,0,60,0,0,0,61,0,0,0
g_x2:  db 2,0,0,0,3,0,0,0,6,0,0,0,7,0,0,0,10,0,0,0,11,0,0,0,14,0,0,0,15,0,0,0,18,0,0,0,19,0,0,0,22,0,0,0,23,0,0,0,26,0,0,0,27,0,0,0,30,0,0,0,31,0,0,0
g_x3:  db 34,0,0,0,35,0,0,0,38,0,0,0,39,0,0,0,42,0,0,0,43,0,0,0,46,0,0,0,47,0,0,0,50,0,0,0,51,0,0,0,54,0,0,0,55,0,0,0,58,0,0,0,59,0,0,0,62,0,0,0,63,0,0,0
g_lo:  dd 0,0,1,1,2,2,3,3,4,4,5,5,6,6,7,7
g_hi:  dd 8,8,9,9,10,10,11,11,12,12,13,13,14,14,15,15
g_8:   dd 8.0
g_0f:  db 0x0F
align 64
g_iota: dd 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
g_neg:  dd -1.0e30
g_16:   dd 16

section .text
; ---------------------------------------------------------------------------------------------------------------------
; void bfbt4_a(const uint8_t *t /*rdi*/, uint16_t *BB /*rsi, 1024 bytes, 64-aligned*/)
; t: 16 x f16 scale (one per row), then 4 x 64 bytes; byte (row*4 + k) of word c holds input 4c+k in its low nibble and
; input 16+4c+k in its high nibble. Weight = scale * (code - 8).
; Tile row m (inputs 2m, 2m+1) = 32 bf16: rows 0..15, two inputs each.
align 32
bfbt4_a:
    vcvtph2ps    zmm16, [rdi]                  ; scale per row
    vmulps       zmm17, zmm16, [g_8]{1to16}    ; 8 * scale
    vmovdqa32    zmm22, [g_lo]
    vmovdqa32    zmm23, [g_hi]
    vpermps      zmm18, zmm22, zmm16           ; scale of rows 0..7, each twice
    vpermps      zmm19, zmm23, zmm16           ; rows 8..15
    vpermps      zmm20, zmm22, zmm17
    vpermps      zmm21, zmm23, zmm17
    vmovdqa64    zmm24, [g_x0]
    vmovdqa64    zmm25, [g_x1]
    vmovdqa64    zmm26, [g_x2]
    vmovdqa64    zmm27, [g_x3]
    vpbroadcastb zmm28, [g_0f]
    mov          rax, 0x1111111111111111
    kmovq        k1, rax
    xor          ecx, ecx                      ; word c = 0..3
align 16
.w:
    vmovdqu64    zmm0, [rdi+32+rcx]
    vpsrlw       zmm1, zmm0, 4
    vpandq       zmm0, zmm0, zmm28             ; low nibbles: inputs 4c..4c+3
    vpandq       zmm1, zmm1, zmm28             ; high nibbles: inputs 16+4c..
%macro HALF 2                                  ; %1 = codes (zmm), %2 = output offset
    vpermb       zmm2{k1}{z}, zmm24, %1
    vpermb       zmm3{k1}{z}, zmm25, %1
    vpermb       zmm4{k1}{z}, zmm26, %1
    vpermb       zmm5{k1}{z}, zmm27, %1
    vcvtdq2ps    zmm2, zmm2
    vcvtdq2ps    zmm3, zmm3
    vcvtdq2ps    zmm4, zmm4
    vcvtdq2ps    zmm5, zmm5
    vfmsub213ps  zmm2, zmm18, zmm20            ; code*scale - 8*scale
    vfmsub213ps  zmm3, zmm19, zmm21
    vfmsub213ps  zmm4, zmm18, zmm20
    vfmsub213ps  zmm5, zmm19, zmm21
    vcvtne2ps2bf16 zmm2, zmm3, zmm2            ; low half rows 0..7, high half rows 8..15
    vcvtne2ps2bf16 zmm4, zmm5, zmm4
    vmovdqa64    [rsi+%2], zmm2
    vmovdqa64    [rsi+%2+64], zmm4
%endmacro
    HALF         zmm0, rcx*2                   ; tile rows 2c, 2c+1 (c = rcx/64): offset 128c
    HALF         zmm1, rcx*2+512               ; tile rows 8+2c, 9+2c
    add          ecx, 64
    cmp          ecx, 256
    jb           .w
    ret

; ---------------------------------------------------------------------------------------------------------------------
; void bfdot_a(const uint16_t *B /*rdi: nks tiles, 1024 bytes each*/, const uint16_t *A /*rsi: tile of block 0, token
;              group 0; the groups follow at +1024*/, long astride /*rdx: bytes from one block's A tiles to the next*/,
;              long nks /*rcx*/, const float *cin /*r8: ng partial-sum tiles, or 0 = start from zero*/,
;              float *cout /*r9*/, long ng /*[rsp+8]: 1..3 groups of 16 tokens*/)
align 32
bfdot_a:
    mov          r10, [rsp+8]
    mov          eax, 64                       ; tile row stride
    test         r8, r8
    jz           .zero
    tileloadd    tmm0, [r8+rax*1]
    cmp          r10, 2
    jb           .go
    tileloadd    tmm1, [r8+rax*1+1024]
    je           .go
    tileloadd    tmm2, [r8+rax*1+2048]
    jmp          .go
.zero:
    tilezero     tmm0
    tilezero     tmm1
    tilezero     tmm2
.go:
    cmp          r10, 2
    jb           .l1
    je           .l2
align 16
.l3:
    tileloadd    tmm7, [rdi+rax*1]
    tileloadd    tmm3, [rsi+rax*1]
    tileloadd    tmm4, [rsi+rax*1+1024]
    tileloadd    tmm5, [rsi+rax*1+2048]
    tdpbf16ps    tmm0, tmm3, tmm7
    tdpbf16ps    tmm1, tmm4, tmm7
    tdpbf16ps    tmm2, tmm5, tmm7
    add          rdi, 1024
    add          rsi, rdx
    dec          rcx
    jnz          .l3
    tilestored   [r9+rax*1], tmm0
    tilestored   [r9+rax*1+1024], tmm1
    tilestored   [r9+rax*1+2048], tmm2
    ret
align 16
.l2:
    tileloadd    tmm7, [rdi+rax*1]
    tileloadd    tmm3, [rsi+rax*1]
    tileloadd    tmm4, [rsi+rax*1+1024]
    tdpbf16ps    tmm0, tmm3, tmm7
    tdpbf16ps    tmm1, tmm4, tmm7
    add          rdi, 1024
    add          rsi, rdx
    dec          rcx
    jnz          .l2
    tilestored   [r9+rax*1], tmm0
    tilestored   [r9+rax*1+1024], tmm1
    ret
align 16
.l1:
    tileloadd    tmm7, [rdi+rax*1]
    tileloadd    tmm3, [rsi+rax*1]
    tdpbf16ps    tmm0, tmm3, tmm7
    add          rdi, 1024
    add          rsi, rdx
    dec          rcx
    jnz          .l1
    tilestored   [r9+rax*1], tmm0
    ret
; ---------------------------------------------------------------------------------------------------------------------
; void vnni4_a(const uint8_t *t /*rdi: tile of block b0; the blocks follow every 288 bytes*/, long nblk /*rsi*/,
;              const int32_t *const *xq /*rdx: per token, int8 activations of block b0 (32 per block)*/,
;              const float *const *xd /*rcx: per token, scale of the activations of block b0 (one float per block)*/,
;              const int32_t *const *xs /*r8: per token, sum of the int8 activations of block b0 (one int per block)*/,
;              long nj /*r9: 1..8 tokens*/, float *acc /*[rsp+8]: 8 x 16 floats out*/)
; per block and token: d = sum over 32 inputs of code*x (VPDPBUSD, u8 x s8); acc += float(d - 8*sum_x) * dx * scale
align 32
vnni4_a:
    push         rbx
    push         r12
    push         r13
    push         r14
    push         r15
    mov          r12, rdx
    mov          r13, rcx
    mov          r14, r8
    mov          r15, r9
    vpbroadcastb zmm31, [g_0f]
%assign j 0
%rep 8
    vpxord       zmm %+ j, zmm %+ j, zmm %+ j
%assign j j+1
%endrep
    xor          ebx, ebx                      ; 4 * block
align 16
.blk:
    vcvtph2ps    zmm24, [rdi]                  ; scale per row
%assign c 0
%rep 4
    vmovdqu64    zmm28, [rdi+32+64*c]
%assign lo 16+c
%assign hi 20+c
    vpandq       zmm %+ lo, zmm28, zmm31       ; inputs 4c..4c+3 of the 16 rows
    vpsrlw       zmm28, zmm28, 4
    vpandq       zmm %+ hi, zmm28, zmm31       ; inputs 16+4c..
%assign c c+1
%endrep
%assign j 0
%rep 8
%if j>0
    cmp          r15, j
    jbe          .next
%endif
    mov          r10, [r12+8*j]
    vpxord       zmm8, zmm8, zmm8
    vpxord       zmm9, zmm9, zmm9
    vpdpbusd     zmm8, zmm16, [r10+rbx*8]{1to16}
    vpdpbusd     zmm9, zmm20, [r10+rbx*8+16]{1to16}
    vpdpbusd     zmm8, zmm17, [r10+rbx*8+4]{1to16}
    vpdpbusd     zmm9, zmm21, [r10+rbx*8+20]{1to16}
    vpdpbusd     zmm8, zmm18, [r10+rbx*8+8]{1to16}
    vpdpbusd     zmm9, zmm22, [r10+rbx*8+24]{1to16}
    vpdpbusd     zmm8, zmm19, [r10+rbx*8+12]{1to16}
    vpdpbusd     zmm9, zmm23, [r10+rbx*8+28]{1to16}
    vpaddd       zmm8, zmm8, zmm9
    mov          r11, [r14+8*j]
    mov          eax, [r11+rbx]
    shl          eax, 3                        ; the codes are 0..15 for weights -8..7
    vpbroadcastd zmm10, eax
    vpsubd       zmm8, zmm8, zmm10
    vcvtdq2ps    zmm8, zmm8
    mov          r11, [r13+8*j]
    vmulps       zmm8, zmm8, [r11+rbx]{1to16}
    vfmadd231ps  zmm %+ j, zmm8, zmm24
%assign j j+1
%endrep
.next:
    add          rdi, 288
    add          rbx, 4
    dec          rsi
    jnz          .blk
    mov          rax, [rsp+8+40]
%assign j 0
%rep 8
    vmovups      [rax+64*j], zmm %+ j
%assign j j+1
%endrep
    pop          r15
    pop          r14
    pop          r13
    pop          r12
    pop          rbx
    ret

; ---------------------------------------------------------------------------------------------------------------------
; void atdot_a(const uint16_t *B /*rdi*/, long bstep /*rsi: bytes from one B tile to the next*/,
;              const uint16_t *A /*rdx: tile of query group 0; one step = 64 bytes further*/, long ast /*rcx: A row stride*/,
;              long agrp /*r8: bytes from one query group to the next*/, long n /*r9: steps*/,
;              float *C /*[rsp+8]*/, long cst /*[rsp+16]: C row stride*/, long cgrp /*[rsp+24]: bytes between groups*/,
;              long ng /*[rsp+32]: 1..5 groups of 16 queries*/, long cin /*[rsp+40]: 0 start from zero, else load C*/)
; C[g] += A[g][step] * B[step] for every step; tiles 0..4 = C, 5/6 = A, 7 = B.
%macro LADDER 1                                ; %1 = macro taking the group number; runs it for groups 0..ng-1
    %1 0
    cmp          r10, 2
    jb           %%end
    %1 1
    je           %%end
    %1 2
    cmp          r10, 4
    jb           %%end
    %1 3
    je           %%end
    %1 4
%%end:
%endmacro
%macro CLOAD 1
%if %1>0
    lea          r11, [r11+r13]
%endif
    tileloadd    tmm%1, [r11+r12*1]
%endmacro
%macro CSTORE 1
%if %1>0
    lea          r11, [r11+r13]
%endif
    tilestored   [r11+r12*1], tmm%1
%endmacro
%macro ADOT 1
%if %1>0
    lea          r11, [r11+r8]
%endif
%if (%1 & 1)==0
    tileloadd    tmm5, [r11+rcx*1]
    tdpbf16ps    tmm%1, tmm5, tmm7
%else
    tileloadd    tmm6, [r11+rcx*1]
    tdpbf16ps    tmm%1, tmm6, tmm7
%endif
%endmacro
align 32
atdot_a:
    push         rbx
    push         r12
    push         r13
    mov          rbx, [rsp+8+24]               ; C
    mov          r12, [rsp+16+24]
    mov          r13, [rsp+24+24]
    mov          r10, [rsp+32+24]              ; ng
    mov          eax, 64
    cmp          qword [rsp+40+24], 0
    jne          .load
    tilezero     tmm0
    tilezero     tmm1
    tilezero     tmm2
    tilezero     tmm3
    tilezero     tmm4
    jmp          .step
.load:
    mov          r11, rbx
    LADDER       CLOAD
align 16
.step:
    tileloadd    tmm7, [rdi+rax*1]
    mov          r11, rdx
    LADDER       ADOT
    add          rdi, rsi
    add          rdx, 64
    dec          r9
    jnz          .step
    mov          r11, rbx
    LADDER       CSTORE
    pop          r13
    pop          r12
    pop          rbx
    ret

; ---------------------------------------------------------------------------------------------------------------------
; void vnni6_a(const uint8_t *t /*rdi: tile of block b0; blocks every 640 bytes*/, long nblk /*rsi*/,
;              const int32_t *const *xq /*rdx*/, const float *const *xd /*rcx*/,
;              const int32_t *const *xh /*r8: per token, sums of the int8 activations per 16 inputs (two per block)*/,
;              long nj /*r9: 1..8*/, float *acc /*[rsp+8]: 8 x 16 floats out*/)
; tile: 16 f32 scale for inputs 0..15, 16 f32 scale for inputs 16..31, 512 bytes of codes (0..63, weight = scale*(code-32))
; acc += float(d0 - 32*h0) * dx * scale0 + float(d1 - 32*h1) * dx * scale1
align 32
vnni6_a:
    push         rbx
    push         r12
    push         r13
    push         r14
    push         r15
    mov          r12, rdx
    mov          r13, rcx
    mov          r14, r8
    mov          r15, r9
%assign j 0
%rep 8
    vpxord       zmm %+ j, zmm %+ j, zmm %+ j
%assign j j+1
%endrep
    xor          ebx, ebx                      ; 4 * block
align 16
.blk:
    vmovups      zmm24, [rdi]
    vmovups      zmm25, [rdi+64]
%assign c 0
%rep 8
%assign w 16+c
    vmovdqu64    zmm %+ w, [rdi+128+64*c]
%assign c c+1
%endrep
%assign j 0
%rep 8
%if j>0
    cmp          r15, j
    jbe          .next
%endif
    mov          r10, [r12+8*j]
    vpxord       zmm8, zmm8, zmm8
    vpxord       zmm9, zmm9, zmm9
    vpdpbusd     zmm8, zmm16, [r10+rbx*8]{1to16}
    vpdpbusd     zmm9, zmm20, [r10+rbx*8+16]{1to16}
    vpdpbusd     zmm8, zmm17, [r10+rbx*8+4]{1to16}
    vpdpbusd     zmm9, zmm21, [r10+rbx*8+20]{1to16}
    vpdpbusd     zmm8, zmm18, [r10+rbx*8+8]{1to16}
    vpdpbusd     zmm9, zmm22, [r10+rbx*8+24]{1to16}
    vpdpbusd     zmm8, zmm19, [r10+rbx*8+12]{1to16}
    vpdpbusd     zmm9, zmm23, [r10+rbx*8+28]{1to16}
    mov          r11, [r14+8*j]
    mov          eax, [r11+rbx*2]
    shl          eax, 5
    vpbroadcastd zmm10, eax
    vpsubd       zmm8, zmm8, zmm10
    mov          eax, [r11+rbx*2+4]
    shl          eax, 5
    vpbroadcastd zmm10, eax
    vpsubd       zmm9, zmm9, zmm10
    vcvtdq2ps    zmm8, zmm8
    vcvtdq2ps    zmm9, zmm9
    mov          r11, [r13+8*j]
    vbroadcastss zmm11, [r11+rbx]
    vmulps       zmm8, zmm8, zmm11
    vmulps       zmm9, zmm9, zmm11
    vfmadd231ps  zmm %+ j, zmm8, zmm24
    vfmadd231ps  zmm %+ j, zmm9, zmm25
%assign j j+1
%endrep
.next:
    add          rdi, 640
    add          rbx, 4
    dec          rsi
    jnz          .blk
    mov          rax, [rsp+8+40]
%assign j 0
%rep 8
    vmovups      [rax+64*j], zmm %+ j
%assign j j+1
%endrep
    pop          r15
    pop          r14
    pop          r13
    pop          r12
    pop          rbx
    ret

; ---------------------------------------------------------------------------------------------------------------------
; void amax_a(const float *lg /*rdi*/, long a /*rsi*/, long b /*rdx: a < b, (b-a) a multiple of 16*/,
;             float *vv /*rcx: 16 lane maxima*/, int *ii /*r8: their indices*/)
; lane j looks at lg[a+j], lg[a+16+j], ...; the first of equal values is kept (strictly greater replaces)
align 32
amax_a:
    vbroadcastss zmm0, [g_neg]
    vpxord       zmm1, zmm1, zmm1              ; indices of the maxima
    vpbroadcastd zmm2, esi
    vpaddd       zmm2, zmm2, [g_iota]          ; indices of the current 16
    vpbroadcastd zmm3, [g_16]
align 16
.l:
    vmovups      zmm4, [rdi+rsi*4]
    vcmpps       k1, zmm4, zmm0, 30            ; greater than, ordered, quiet
    vmovaps      zmm0{k1}, zmm4
    vmovdqa32    zmm1{k1}, zmm2
    vpaddd       zmm2, zmm2, zmm3
    add          rsi, 16
    cmp          rsi, rdx
    jb           .l
    vmovups      [rcx], zmm0
    vmovdqu32    [r8], zmm1
    ret

; ---------------------------------------------------------------------------------------------------------------------
; void amxv_a(const uint8_t *t0 /*rdi: tiles of this row group, 288 bytes per block*/, const uint8_t *A /*rsi: int8
;             activations, one row of K bytes per token*/, long K /*rdx*/, long nb /*rcx: blocks, even*/,
;             const float *DXT /*r8: [block][16 tokens] activation scale*/, const float *OXT /*r9: [block][16] 8*sum*scale*/,
;             long n /*[rsp+8]: tokens 2..16*/, float *acc /*[rsp+16]: 16 x 16 floats out*/,
;             uint8_t *BB /*[rsp+24]: 4 x 512 bytes*/, int32_t *CB /*[rsp+32]: 4 x 256 ints*/)
; The thread's tile configuration is amx_cfg_v (tiles 0,1: 16x64 sums; 2,3: 16x32 activations; 4,5: 8x64 weights).
; Per pair of blocks: weights unpacked to bytes 0..15 -> tiles 4,5; activations -> tiles 2,3; TDPBSUD; sums stored.
; Then, one pair behind (so the tile stores overlap the next pair's multiply): for every token J
;   acc[J] += (float(sum[J]) * dxt[J] - oxt[J]) * scale
%macro VISSUE 0                                ; r10 = tiles of the pair, r11 = BB slot, rbx = CB slot, r12 = pair number
%assign h 0
%rep 2
%assign c 0
%rep 4
    vmovdqu64    zmm16, [r10+288*h+32+64*c]
    vpsrlw       zmm17, zmm16, 4
    vpandq       zmm16, zmm16, zmm31
    vpandq       zmm17, zmm17, zmm31
    vmovdqa64    [r11+512*h+64*c], zmm16
    vmovdqa64    [r11+512*h+256+64*c], zmm17
%assign c c+1
%endrep
%assign h h+1
%endrep
    mov          rax, r12
    shl          rax, 6                        ; 2 blocks x 32 bytes
    add          rax, rsi
    tileloadd    tmm4, [r11+rbp*1]
    tileloadd    tmm5, [r11+rbp*1+512]
    tileloadd    tmm2, [rax+rdx*1]
    tileloadd    tmm3, [rax+rdx*1+32]
    tilezero     tmm0
    tilezero     tmm1
    tdpbsud      tmm0, tmm2, tmm4
    tdpbsud      tmm1, tmm3, tmm5
    tilestored   [rbx+rbp*1], tmm0
    tilestored   [rbx+rbp*1+1024], tmm1
%endmacro
align 32
amxv_a:
    push         rbx
    push         rbp
    push         r12
    push         r13
    push         r14
    push         r15
    mov          r14, [rsp+8+48]               ; n
    mov          r15, [rsp+24+48]              ; BB
    mov          r13, rcx
    shr          r13, 1                        ; pairs
    mov          ebp, 64                       ; tile row stride
    vpbroadcastb zmm31, [g_0f]
%assign j 0
%rep 16
    vpxord       zmm %+ j, zmm %+ j, zmm %+ j
%assign j j+1
%endrep
    xor          r12d, r12d
    mov          r10, rdi
    mov          r11, r15
    mov          rbx, [rsp+32+48]
    VISSUE
    mov          r12d, 1
align 16
.pair:
    cmp          r12, r13
    jae          .rescale
    mov          rax, r12
    and          eax, 1
    mov          r11, rax
    shl          r11, 10
    add          r11, r15                      ; BB + (i&1)*1024
    mov          rbx, rax
    shl          rbx, 11
    add          rbx, [rsp+32+48]              ; CB + (i&1)*2048 bytes
    imul         r10, r12, 576
    add          r10, rdi
    VISSUE
.rescale:
    lea          rcx, [r12-1]                  ; the pair before
    mov          rbx, rcx
    and          ebx, 1
    shl          rbx, 11
    add          rbx, [rsp+32+48]              ; its sums
    imul         r10, rcx, 576
    add          r10, rdi                      ; its tiles (scales)
    shl          rcx, 7                        ; 2 blocks x 16 floats
%assign h 0
%rep 2
    vcvtph2ps    zmm18, [r10+288*h]
%assign j 0
%rep 16
%if j>=2
    cmp          r14, j
    jbe          .sk%[h]
%endif
    vcvtdq2ps    zmm16, [rbx+1024*h+64*j]
    vbroadcastss zmm17, [r9+rcx+64*h+4*j]
    vfmsub132ps  zmm16, zmm17, [r8+rcx+64*h+4*j]{1to16}
    vfmadd231ps  zmm %+ j, zmm16, zmm18
%assign j j+1
%endrep
.sk%[h]:
%assign h h+1
%endrep
    inc          r12
    cmp          r12, r13
    jbe          .pair
    mov          rax, [rsp+16+48]
%assign j 0
%rep 16
    vmovups      [rax+64*j], zmm %+ j
%assign j j+1
%endrep
    pop          r15
    pop          r14
    pop          r13
    pop          r12
    pop          rbp
    pop          rbx
    ret


; ---------------------------------------------------------------------------------------------------------------------
; [MOE-V1] moe_route_a(const float*W, const float*x, long K, long NE, int*sel, float*w)   (Gemma 4 26B A4B router)
;   logits[e] = W[e][0..K) . x            (W: NE rows of K f32, K a multiple of 32, NE <= 256)
;   sel[0..8) = the 8 largest logits, largest first;  w[k] = exp(l_k - l_0) / sum_j exp(l_j - l_0)
;   (softmax over all NE followed by renormalising the chosen 8 is the same as a softmax over the chosen 8)
moe_route_a:
        push    rbp
        mov     rbp, rsp
        and     rsp, -64
        sub     rsp, 1024+64                    ; logits[256] at rsp, the 8 chosen values at rsp+1024
        xor     r10, r10                        ; e
.row:   cmp     r10, rcx
        jge     .top
        mov     rax, r10
        imul    rax, rdx
        lea     r11, [rdi+rax*4]
        vxorps  zmm0, zmm0, zmm0
        vxorps  zmm1, zmm1, zmm1
        xor     rax, rax
.k:     vmovups zmm2, [r11+rax*4]
        vfmadd231ps zmm0, zmm2, [rsi+rax*4]
        vmovups zmm3, [r11+rax*4+64]
        vfmadd231ps zmm1, zmm3, [rsi+rax*4+64]
        add     rax, 32
        cmp     rax, rdx
        jl      .k
        vaddps  zmm0, zmm0, zmm1
        vextractf64x4 ymm1, zmm0, 1
        vaddps  ymm0, ymm0, ymm1
        vextractf128 xmm1, ymm0, 1
        vaddps  xmm0, xmm0, xmm1
        vmovhlps xmm1, xmm0, xmm0
        vaddps  xmm0, xmm0, xmm1
        vmovshdup xmm1, xmm0
        vaddss  xmm0, xmm0, xmm1
        vmovss  [rsp+r10*4], xmm0
        inc     r10
        jmp     .row
.top:   xor     r10, r10                        ; k
.pick:  cmp     r10, 8
        jge     .soft
        mov     eax, 0xff800000
        vmovd   xmm2, eax                       ; best = -inf
        xor     r11, r11                        ; best index
        xor     rax, rax
.scan:  cmp     rax, rcx
        jge     .got
        vmovss  xmm3, [rsp+rax*4]
        vucomiss xmm3, xmm2
        jbe     .next                           ; not larger (ties keep the lower index; NaN never wins)
        vmovaps xmm2, xmm3
        mov     r11, rax
.next:  inc     rax
        jmp     .scan
.got:   mov     [r8+r10*4], r11d
        vmovss  [rsp+1024+r10*4], xmm2
        mov     dword [rsp+r11*4], 0xff800000   ; taken
        inc     r10
        jmp     .pick
.soft:  vmovups ymm0, [rsp+1024]
        vbroadcastss ymm1, [rsp+1024]
        vsubps  ymm0, ymm0, ymm1                ; l_k - l_0 <= 0
        vmaxps  ymm0, ymm0, [rel MR_M88]        ; exp(x) as in vexp(): 2^n * p(r)
        vmulps  ymm2, ymm0, [rel MR_L2E]
        vrndscaleps ymm3, ymm2, 0
        vsubps  ymm2, ymm2, ymm3
        vmulps  ymm2, ymm2, [rel MR_LN2]        ; r
        vmovaps ymm4, [rel MR_C6]
        vfmadd213ps ymm4, ymm2, [rel MR_C5]
        vfmadd213ps ymm4, ymm2, [rel MR_C4]
        vfmadd213ps ymm4, ymm2, [rel MR_C3]
        vfmadd213ps ymm4, ymm2, [rel MR_C2]
        vfmadd213ps ymm4, ymm2, [rel MR_ONE]
        vfmadd213ps ymm4, ymm2, [rel MR_ONE]
        vscalefps ymm4, ymm4, ymm3              ; exp
        vextractf128 xmm5, ymm4, 1
        vaddps  xmm5, xmm5, xmm4
        vmovhlps xmm6, xmm5, xmm5
        vaddps  xmm5, xmm5, xmm6
        vmovshdup xmm6, xmm5
        vaddss  xmm5, xmm5, xmm6
        vbroadcastss ymm5, xmm5
        vdivps  ymm4, ymm4, ymm5
        vmovups [r9], ymm4
        vzeroupper
        leave
        ret


; ---------------------------------------------------------------------------------------------------------------------
; [ROUTER-MT-V1] moe_route_a in two steps, so the router's rows can be split across threads. Same instructions in the
; same order as moe_route_a, so the results are bit-identical.
; moe_logits_a(const float*W, const float*x, long K, long n, float*out):  out[i] = W[i][0..K) . x  for i < n (K % 32 == 0)
moe_logits_a:
        xor     r10, r10                        ; i
.row:   cmp     r10, rcx
        jge     .done
        mov     rax, r10
        imul    rax, rdx
        lea     r11, [rdi+rax*4]
        vxorps  zmm0, zmm0, zmm0
        vxorps  zmm1, zmm1, zmm1
        xor     rax, rax
.k:     vmovups zmm2, [r11+rax*4]
        vfmadd231ps zmm0, zmm2, [rsi+rax*4]
        vmovups zmm3, [r11+rax*4+64]
        vfmadd231ps zmm1, zmm3, [rsi+rax*4+64]
        add     rax, 32
        cmp     rax, rdx
        jl      .k
        vaddps  zmm0, zmm0, zmm1
        vextractf64x4 ymm1, zmm0, 1
        vaddps  ymm0, ymm0, ymm1
        vextractf128 xmm1, ymm0, 1
        vaddps  xmm0, xmm0, xmm1
        vmovhlps xmm1, xmm0, xmm0
        vaddps  xmm0, xmm0, xmm1
        vmovshdup xmm1, xmm0
        vaddss  xmm0, xmm0, xmm1
        vmovss  [r8+r10*4], xmm0
        inc     r10
        jmp     .row
.done:  vzeroupper
        ret

; moe_pick_a(const float*lg, long NE, int*sel, float*w):  the 8 largest of lg[0..NE) (NE <= 256, lg not changed),
;   largest first, ties to the lower index;  w[k] = exp(l_k - l_0) / sum_j exp(l_j - l_0)   (moe_route_a's .top/.soft)
moe_pick_a:
        push    rbp
        mov     rbp, rsp
        and     rsp, -64
        sub     rsp, 1024+64                    ; a copy of the logits at rsp, the 8 chosen values at rsp+1024
        mov     r8, rdx                         ; sel
        mov     r9, rcx                         ; w
        mov     rcx, rsi                        ; NE
        xor     rax, rax
.cp:    cmp     rax, rcx
        jge     .top
        mov     r10d, [rdi+rax*4]
        mov     [rsp+rax*4], r10d
        inc     rax
        jmp     .cp
.top:   xor     r10, r10                        ; k
.pick:  cmp     r10, 8
        jge     .soft
        mov     eax, 0xff800000
        vmovd   xmm2, eax                       ; best = -inf
        xor     r11, r11                        ; best index
        xor     rax, rax
.scan:  cmp     rax, rcx
        jge     .got
        vmovss  xmm3, [rsp+rax*4]
        vucomiss xmm3, xmm2
        jbe     .next                           ; not larger (ties keep the lower index; NaN never wins)
        vmovaps xmm2, xmm3
        mov     r11, rax
.next:  inc     rax
        jmp     .scan
.got:   mov     [r8+r10*4], r11d
        vmovss  [rsp+1024+r10*4], xmm2
        mov     dword [rsp+r11*4], 0xff800000   ; taken
        inc     r10
        jmp     .pick
.soft:  vmovups ymm0, [rsp+1024]
        vbroadcastss ymm1, [rsp+1024]
        vsubps  ymm0, ymm0, ymm1                ; l_k - l_0 <= 0
        vmaxps  ymm0, ymm0, [rel MR_M88]        ; exp(x) as in vexp(): 2^n * p(r)
        vmulps  ymm2, ymm0, [rel MR_L2E]
        vrndscaleps ymm3, ymm2, 0
        vsubps  ymm2, ymm2, ymm3
        vmulps  ymm2, ymm2, [rel MR_LN2]        ; r
        vmovaps ymm4, [rel MR_C6]
        vfmadd213ps ymm4, ymm2, [rel MR_C5]
        vfmadd213ps ymm4, ymm2, [rel MR_C4]
        vfmadd213ps ymm4, ymm2, [rel MR_C3]
        vfmadd213ps ymm4, ymm2, [rel MR_C2]
        vfmadd213ps ymm4, ymm2, [rel MR_ONE]
        vfmadd213ps ymm4, ymm2, [rel MR_ONE]
        vscalefps ymm4, ymm4, ymm3              ; exp
        vextractf128 xmm5, ymm4, 1
        vaddps  xmm5, xmm5, xmm4
        vmovhlps xmm6, xmm5, xmm5
        vaddps  xmm5, xmm5, xmm6
        vmovshdup xmm6, xmm5
        vaddss  xmm5, xmm5, xmm6
        vbroadcastss ymm5, xmm5
        vdivps  ymm4, ymm4, ymm5
        vmovups [r9], ymm4
        vzeroupper
        leave
        ret

section .note.GNU-stack noalloc noexec nowrite progbits
