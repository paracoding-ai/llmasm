; llmasm kernel 1: Q4_K x Q8_K matrix-vector, AVX-512BW + VBMI, integer inner loop.
; void q4k_matvec(const uint8_t *W, const int8_t *xp, const int16_t *bsums, const float *dx,
;                 float *y, long nrows, long nb)
;   W     : nrows * nb blocks of GGUF block_q4_K (144 B: d f16, dmin f16, scales[12], qs[128])
;   xp    : activation, int8, per 256-block PERMUTED to match the nibble layout:
;           [x0..31,x64..95][x32..63,x96..127][x128..159,x192..223][x160..191,x224..255]
;   bsums : per block, 8 int16 = sum of x over each 32-weight sub-block (natural order)
;   dx    : per block activation scale (x = dx * int8)
; Per block: y += dx*(d*sum_k sc_k*dot(q,x)_k - dmin*sum_k m_k*bsum_k)
default rel
section .rodata align=64
align 64
nib:  times 64 db 0x0F
; VPERMB index vectors: int16 lane L takes scale byte (L<16 ? a : b); odd bytes zeroed by mask k1
%macro IDXV 2
  %assign L 0
  %rep 32
    %if L < 16
      db %1, 0
    %else
      db %2, 0
    %endif
    %assign L L+1
  %endrep
%endmacro
idx0: IDXV 0,2
idx1: IDXV 1,3
idx2: IDXV 4,6
idx3: IDXV 5,7
section .data
global pf_dist
pf_dist: dq 2048
section .text
global q4k_matvec
q4k_matvec:
    push rbx
    push r12
    push r13
    push r14
    push r15
    push rbp
    mov  rbp, [pf_dist]
    sub  rsp, 16
    mov  [rsp], r8                  ; y (r8/r9 are reused as scratch below)
    mov  [rsp+8], r9                ; nrows
    mov  r10, [rsp+72]              ; nb: 7th arg = 16 locals + 48 pushed + 8 return address
    mov  rax, 0x5555555555555555
    kmovq k1, rax
    vmovdqu64 zmm31, [nib]
    vmovdqu64 zmm27, [idx0]
    vmovdqu64 zmm28, [idx1]
    vmovdqu64 zmm29, [idx2]
    vmovdqu64 zmm30, [idx3]
.row:
    vpxorq   zmm20, zmm20, zmm20    ; float accumulator, scale terms
    vxorps   xmm21, xmm21, xmm21    ; float accumulator, min terms
    mov      r11, rsi               ; x ptr
    mov      r12, rdx               ; bsums ptr
    mov      r13, rcx               ; dx ptr
    mov      r14, r10               ; blocks left
.blk:
    prefetcht0 [rdi+rbp]            ; keep lines in flight past the ROB window
    prefetcht0 [rdi+rbp+64]
    prefetcht0 [rdi+rbp+128]
    ; ---- scales/mins: 12 packed bytes -> 8 sc bytes in rax, 8 m bytes in rbx (scalar ports p1/p6)
    mov   eax, [rdi+4]              ; u0
    mov   ebx, [rdi+8]              ; u1
    mov   r15d, [rdi+12]            ; u2
    mov   r8d, eax
    shr   r8d, 6
    and   r8d, 0x03030303
    shl   r8d, 4                    ; ((u0>>6)&3)<<4
    mov   r9d, r15d
    and   r9d, 0x0f0f0f0f
    or    r9d, r8d                  ; sc_hi4
    and   eax, 0x3f3f3f3f           ; sc_lo4
    shl   r9, 32
    or    rax, r9                   ; 8 scales
    mov   r8d, ebx
    shr   r8d, 6
    and   r8d, 0x03030303
    shl   r8d, 4                    ; ((u1>>6)&3)<<4
    shr   r15d, 4
    and   r15d, 0x0f0f0f0f
    or    r15d, r8d                 ; m_hi4
    and   ebx, 0x3f3f3f3f           ; m_lo4
    shl   r15, 32
    or    rbx, r15                  ; 8 mins
    vmovq    xmm4, rax
    vpinsrq  xmm4, xmm4, rbx, 1     ; [sc0..7 | m0..7]
    ; ---- nibbles
    vmovdqu8 zmm0, [rdi+16]         ; qs[0:64]
    vmovdqu8 zmm1, [rdi+80]         ; qs[64:128]
    vpsrlw   zmm2, zmm0, 4
    vpsrlw   zmm3, zmm1, 4
    vpandd   zmm0, zmm0, zmm31      ; sub-blocks 0,2
    vpandd   zmm2, zmm2, zmm31      ; sub-blocks 1,3
    vpandd   zmm1, zmm1, zmm31      ; sub-blocks 4,6
    vpandd   zmm3, zmm3, zmm31      ; sub-blocks 5,7
    vpmaddubsw zmm0, zmm0, [r11]        ; u8 q * s8 x -> int16 pair sums
    vpmaddubsw zmm2, zmm2, [r11+64]
    vpmaddubsw zmm1, zmm1, [r11+128]
    vpmaddubsw zmm3, zmm3, [r11+192]
    vpermb   zmm10{k1}{z}, zmm27, zmm4  ; int16 [sc0 x16, sc2 x16]
    vpermb   zmm11{k1}{z}, zmm28, zmm4  ; [sc1, sc3]
    vpermb   zmm12{k1}{z}, zmm29, zmm4  ; [sc4, sc6]
    vpermb   zmm13{k1}{z}, zmm30, zmm4  ; [sc5, sc7]
    vpmaddwd zmm0, zmm0, zmm10
    vpmaddwd zmm2, zmm2, zmm11
    vpmaddwd zmm1, zmm1, zmm12
    vpmaddwd zmm3, zmm3, zmm13
    vpaddd   zmm0, zmm0, zmm2
    vpaddd   zmm1, zmm1, zmm3
    vpaddd   zmm0, zmm0, zmm1
    vcvtdq2ps zmm0, zmm0
    ; ---- per-block float scales: [d, dmin] * dx
    vcvtph2ps xmm7, [rdi]           ; [d, dmin, x, x]
    vbroadcastss xmm8, [r13]
    vmulps   xmm7, xmm7, xmm8
    vbroadcastss zmm9, xmm7         ; d*dx
    vfmadd231ps zmm20, zmm0, zmm9
    ; ---- min term: sum_k m_k * bsum_k
    vpsrldq  xmm6, xmm4, 8
    vpmovzxbw xmm6, xmm6
    vpmaddwd xmm6, xmm6, [r12]
    vcvtdq2ps xmm6, xmm6
    vpermilps xmm8, xmm7, 0x55      ; dmin*dx in all lanes
    vfmadd231ps xmm21, xmm6, xmm8
    add   rdi, 144
    add   r11, 256
    add   r12, 16
    add   r13, 4
    dec   r14
    jnz   .blk
    ; ---- row result = hsum(zmm20) - hsum(xmm21)
    vextractf32x8 ymm1, zmm20, 1
    vaddps   ymm1, ymm1, ymm20
    vextractf128 xmm2, ymm1, 1
    vaddps   xmm1, xmm1, xmm2
    vsubps   xmm1, xmm1, xmm21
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
