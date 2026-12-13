; llmasm kernel 5a: Q4_K -> AMX int8 A-tile decoder, 16 rows x one 256-block per call.
; void q4k_dec_group(const uint8_t *blk0, long row_stride, int8_t *out, float *sw)
;   blk0       : block sb of row 0 of the group (native GGUF block_q4_K, 144 B)
;   row_stride : bytes between consecutive rows' blocks (nb*144)
;   out        : 4 A tiles, chunk c of row n at out + 1024*c + 64*n  (16 rows x 64 int8 each)
;   sw         : 16 floats, the int8 grid step per row (w ~= sw * int8)
; Per row: one int8 grid for the 256-block (step s = max|w|/127). Sub-block k value for code q is
;   w(q) = (q*A_k - B_k + 64) >> 7,  A_k = round(d*sc_k*128/s), B_k = round(dmin*m_k*128/s)
; computed for all 8 sub-blocks x 16 codes at once (4 zmm of int16), packed to 8 x 16-byte codebooks,
; then each 64-weight chunk is ONE vpshufb (lo nibbles -> sub-block 2c, hi -> 2c+1).
default rel
section .rodata align=64
idxA0: times 16 dw 0
       times 16 dw 1
idxA1: times 16 dw 2
       times 16 dw 3
idxA2: times 16 dw 4
       times 16 dw 5
idxA3: times 16 dw 6
       times 16 dw 7
idxB0: times 16 dw 8
       times 16 dw 9
idxB1: times 16 dw 10
       times 16 dw 11
idxB2: times 16 dw 12
       times 16 dw 13
idxB3: times 16 dw 14
       times 16 dw 15
qv:    dw 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
       dw 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
qperm: dq 0,1,0,1,2,3,2,3
m0f:   times 32 db 0x0F
absm:  times 8 dd 0x7fffffff
c15:   dd 15.0
cinv127: dd 0.007874015748031496
c16256:  dd 16256.0
ctiny:   dd 1.0e-30
c64:     dd 64
section .text
global q4k_dec_group
q4k_dec_group:
    push rbx
    push r12
    mov  rbx, rcx                        ; sw
    mov  r12, rdx                        ; out
    vmovdqu64 zmm24, [idxA0]
    vmovdqu64 zmm25, [idxA1]
    vmovdqu64 zmm26, [idxA2]
    vmovdqu64 zmm27, [idxA3]
    vmovdqu64 zmm28, [idxB0]
    vmovdqu64 zmm29, [idxB1]
    vmovdqu64 zmm30, [idxB2]
    vmovdqu64 zmm31, [idxB3]
    vmovdqu64 zmm23, [qv]
    vmovdqu64 zmm22, [qperm]
    vmovdqu   ymm15, [m0f]
    mov  r10, 16
.row:
    prefetcht0 [rdi+rsi*2]
    prefetcht0 [rdi+rsi*2+64]
    prefetcht0 [rdi+rsi*2+128]
    ; ---- 6-bit scales/mins -> 8 sc bytes (rax), 8 m bytes (rdx)
    mov  eax, [rdi+4]
    mov  edx, [rdi+8]
    mov  ecx, [rdi+12]
    mov  r8d, eax
    shr  r8d, 6
    and  r8d, 0x03030303
    shl  r8d, 4
    mov  r9d, ecx
    and  r9d, 0x0f0f0f0f
    or   r9d, r8d
    and  eax, 0x3f3f3f3f
    shl  r9, 32
    or   rax, r9
    mov  r8d, edx
    shr  r8d, 6
    and  r8d, 0x03030303
    shl  r8d, 4
    shr  ecx, 4
    and  ecx, 0x0f0f0f0f
    or   ecx, r8d
    and  edx, 0x3f3f3f3f
    shl  rcx, 32
    or   rdx, rcx
    vmovq    xmm4, rax
    vpinsrq  xmm4, xmm4, rdx, 1
    ; ---- float scale SC_k, offset MN_k, grid step s
    vpmovzxbd zmm5, xmm4
    vcvtdq2ps zmm5, zmm5                 ; [sc0..7 | m0..7]
    vcvtph2ps xmm7, [rdi]                ; [d, dmin, ...]
    vbroadcastss ymm8, xmm7
    vmovshdup xmm9, xmm7
    vbroadcastss ymm9, xmm9
    vmulps   ymm10, ymm5, ymm8           ; SC_k = d*sc_k
    vextractf32x8 ymm11, zmm5, 1
    vmulps   ymm11, ymm11, ymm9          ; MN_k = dmin*m_k
    vbroadcastss ymm12, [c15]
    vmulps   ymm12, ymm12, ymm10
    vsubps   ymm12, ymm12, ymm11         ; value at q=15
    vandps   ymm12, ymm12, [absm]
    vandps   ymm13, ymm11, [absm]        ; |value at q=0|
    vmaxps   ymm12, ymm12, ymm13
    vextractf128 xmm13, ymm12, 1
    vmaxps   xmm12, xmm12, xmm13
    vshufps  xmm13, xmm12, xmm12, 0x4E
    vmaxps   xmm12, xmm12, xmm13
    vshufps  xmm13, xmm12, xmm12, 0xB1
    vmaxps   xmm12, xmm12, xmm13         ; max |w|
    vmulss   xmm0, xmm12, [cinv127]
    vmovss   [rbx], xmm0                 ; s for this row
    vmaxss   xmm12, xmm12, [ctiny]
    vmovss   xmm14, [c16256]
    vdivss   xmm14, xmm14, xmm12         ; 128/s
    vbroadcastss ymm14, xmm14
    vmulps   ymm10, ymm10, ymm14
    vcvtps2dq ymm10, ymm10               ; A_k
    vmulps   ymm11, ymm11, ymm14
    vcvtps2dq ymm11, ymm11
    vpbroadcastd ymm13, [c64]
    vpsubd   ymm11, ymm11, ymm13         ; B_k - 64 (rounding folded in)
    vpmovdw  xmm10, ymm10
    vpmovdw  xmm11, ymm11
    vinserti128 ymm10, ymm10, xmm11, 1   ; words [A0..7 | B'0..7] (VEX: upper zmm10 zeroed)
    ; ---- 8 codebooks of 16 int8: pairs (2i, 2i+1) per zmm of int16
%macro LUTP 3      ; idxA, idxB, ymm dest
    vpermw   zmm20, %1, zmm10
    vpermw   zmm21, %2, zmm10
    vpmullw  zmm20, zmm20, zmm23
    vpsubw   zmm20, zmm20, zmm21
    vpsraw   zmm20, zmm20, 7
    vpmovswb %3, zmm20                   ; [LUT_2i | LUT_2i+1]
%endmacro
    LUTP zmm24, zmm28, ymm16
    LUTP zmm25, zmm29, ymm17
    LUTP zmm26, zmm30, ymm18
    LUTP zmm27, zmm31, ymm19
    ; ---- 4 chunks of 64 weights: one vpshufb each, straight into the A tiles
%macro CHUNK 2     ; c, lut ymm
    vmovdqu  ymm0, [rdi+16+32*%1]
    vpandd   ymm1, ymm0, ymm15
    vpsrlw   ymm2, ymm0, 4
    vpandd   ymm2, ymm2, ymm15
    vinserti64x4 zmm1, zmm1, ymm2, 1     ; [lo nibbles | hi nibbles]
    vpermq   zmm3, zmm22, %2             ; [LUT_2c, LUT_2c, LUT_2c+1, LUT_2c+1]
    vpshufb  zmm3, zmm3, zmm1
    vmovdqu64 [r12+1024*%1], zmm3
%endmacro
    CHUNK 0, zmm16
    CHUNK 1, zmm17
    CHUNK 2, zmm18
    CHUNK 3, zmm19
    add  rdi, rsi
    add  r12, 64
    add  rbx, 4
    dec  r10
    jnz  .row
    pop  r12
    pop  rbx
    vzeroupper
    ret

; ---- variant with precomputed constants: per (row, 256-block) 16 int16 [A0..7 | B'0..7] computed at load.
; void q4k_dec_group_pc(const uint8_t *blk0, long row_stride, const int16_t *cst0, long cst_row_stride, int8_t *out)
;   reads only the 128 nibble bytes of each block (blk+16) and 32 constant bytes; no scalar unpack, no float math.
global q4k_dec_group_pc
q4k_dec_group_pc:
    vmovdqu64 zmm24, [idxA0]
    vmovdqu64 zmm25, [idxA1]
    vmovdqu64 zmm26, [idxA2]
    vmovdqu64 zmm27, [idxA3]
    vmovdqu64 zmm28, [idxB0]
    vmovdqu64 zmm29, [idxB1]
    vmovdqu64 zmm30, [idxB2]
    vmovdqu64 zmm31, [idxB3]
    vmovdqu64 zmm23, [qv]
    vmovdqu64 zmm22, [qperm]
    vmovdqu   ymm15, [m0f]
    mov  r10, 16
.prow:
    prefetcht0 [rdi+rsi*2+16]
    prefetcht0 [rdi+rsi*2+80]
    vmovdqu  ymm10, [rdx]                ; [A0..7 | B'0..7] (VEX: upper zmm10 zeroed)
    LUTP zmm24, zmm28, ymm16
    LUTP zmm25, zmm29, ymm17
    LUTP zmm26, zmm30, ymm18
    LUTP zmm27, zmm31, ymm19
%macro CHUNKP 2
    vmovdqu  ymm0, [rdi+16+32*%1]
    vpandd   ymm1, ymm0, ymm15
    vpsrlw   ymm2, ymm0, 4
    vpandd   ymm2, ymm2, ymm15
    vinserti64x4 zmm1, zmm1, ymm2, 1
    vpermq   zmm3, zmm22, %2
    vpshufb  zmm3, zmm3, zmm1
    vmovdqu64 [r8+1024*%1], zmm3
%endmacro
    CHUNKP 0, zmm16
    CHUNKP 1, zmm17
    CHUNKP 2, zmm18
    CHUNKP 3, zmm19
    add  rdi, rsi
    add  rdx, rcx
    add  r8, 64
    dec  r10
    jnz  .prow
    vzeroupper
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
