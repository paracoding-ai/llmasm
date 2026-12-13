; llmasm kernel 2: Q6_K x Q8_K matrix-vector, AVX-512BW, integer inner loop.
; void q6k_matvec(const uint8_t *W, const int8_t *x, const int16_t *bsums16, const float *dx,
;                 float *y, long nrows, long nb)
;   W       : nrows * nb blocks of GGUF block_q6_K (210 B: ql[128], qh[64], scales[16] int8, d f16)
;   x       : activation int8, natural order (Q8_K), nb*256
;   bsums16 : per block 16 int16 = sum of x over each 16-weight group
; q6 in [0,63] is used UNSIGNED in vpmaddubsw; the -32 offset is folded in exactly:
;   block = d*dx*( sum_g sc_g*dot(q6,x)_g - 32*sum_g sc_g*bsum16_g )
default rel
section .rodata align=64
m0f:  times 64 db 0x0F
m30:  times 64 db 0x30
%macro WIDX 1               ; int16 lane L -> scale index %1 + L/8
  %assign L 0
  %rep 32
    dw %1 + L/8
    %assign L L+1
  %endrep
%endmacro
wi0: WIDX 0
wi1: WIDX 4
wi2: WIDX 8
wi3: WIDX 12
section .data
global pf_dist6
pf_dist6: dq 2048
section .text
global q6k_matvec
; HALF qlo, qhi, xoff, sclo, schi, outA, outB  -- 128 weights
%macro HALF 7
    vmovdqu8  zmm0, [rdi+%1]            ; ql[64 bytes]
    vmovdqu8  ymm5, [rdi+%2]            ; qh[32 bytes]
    vpsrlw    ymm6, ymm5, 2
    vinserti64x4 zmm5, zmm5, ymm6, 1    ; H = [qh, qh>>2]
    vpsllw    zmm6, zmm5, 4
    vpandd    zmm6, zmm6, zmm26         ; (H<<4)&0x30
    vpternlogd zmm6, zmm0, zmm31, 0xF8  ; LO = (ql&0x0F) | ((H<<4)&0x30)   weights +0..63
    vpsrlw    zmm0, zmm0, 4
    vpandd    zmm5, zmm5, zmm26         ; H&0x30
    vpternlogd zmm5, zmm0, zmm31, 0xF8  ; HI = ((ql>>4)&0x0F) | (H&0x30)  weights +64..127
    vpmaddubsw zmm6, zmm6, [r11+%3]
    vpmaddubsw zmm5, zmm5, [r11+%3+64]
    vpmaddwd  %6, zmm6, %4
    vpmaddwd  %7, zmm5, %5
%endmacro
q6k_matvec:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov  rbp, [pf_dist6]
    sub  rsp, 16
    mov  [rsp], r8
    mov  [rsp+8], r9
    mov  r10, [rsp+72]
    vmovdqu64 zmm31, [m0f]
    vmovdqu64 zmm26, [m30]
    vmovdqu64 zmm22, [wi0]
    vmovdqu64 zmm23, [wi1]
    vmovdqu64 zmm24, [wi2]
    vmovdqu64 zmm25, [wi3]
.row:
    vpxorq   zmm20, zmm20, zmm20
    mov      r11, rsi
    mov      r12, rdx
    mov      r13, rcx
    mov      r14, r10
.blk:
    prefetcht0 [rdi+rbp]
    prefetcht0 [rdi+rbp+64]
    prefetcht0 [rdi+rbp+128]
    prefetcht0 [rdi+rbp+192]
    vpmovsxbw ymm4, [rdi+192]           ; 16 scales -> int16 (upper zmm4 zeroed)
    vpermw   zmm10, zmm22, zmm4         ; [sc0 x8, sc1 x8, sc2 x8, sc3 x8]
    vpermw   zmm11, zmm23, zmm4
    vpermw   zmm12, zmm24, zmm4
    vpermw   zmm13, zmm25, zmm4
    HALF 0,  128, 0,   zmm10, zmm11, zmm1, zmm2
    HALF 64, 160, 128, zmm12, zmm13, zmm3, zmm8
    vpaddd   zmm1, zmm1, zmm2
    vpaddd   zmm3, zmm3, zmm8
    vpaddd   zmm1, zmm1, zmm3
    vpmaddwd ymm7, ymm4, [r12]          ; sum_g sc_g*bsum16_g (pairs) -> 8 int32
    vpslld   ymm7, ymm7, 5              ; *32
    vpsubd   zmm1, zmm1, zmm7           ; upper lanes of zmm7 are zero
    vcvtdq2ps zmm1, zmm1
    movzx    eax, word [rdi+208]
    vmovd    xmm7, eax
    vcvtph2ps xmm7, xmm7
    vmulss   xmm7, xmm7, [r13]
    vbroadcastss zmm9, xmm7
    vfmadd231ps zmm20, zmm1, zmm9
    add   rdi, 210
    add   r11, 256
    add   r12, 32
    add   r13, 4
    dec   r14
    jnz   .blk
    vextractf32x8 ymm1, zmm20, 1
    vaddps   ymm1, ymm1, ymm20
    vextractf128 xmm2, ymm1, 1
    vaddps   xmm1, xmm1, xmm2
    vhaddps  xmm1, xmm1, xmm1
    vhaddps  xmm1, xmm1, xmm1
    mov   rax, [rsp]
    vmovss   [rax], xmm1
    add   qword [rsp], 4
    dec   qword [rsp+8]
    jnz   .row
    add rsp, 16
    pop rbp
    pop r15
    pop r14
    pop r13
    pop r12
    pop rbx
    vzeroupper
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
