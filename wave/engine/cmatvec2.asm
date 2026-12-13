; Complex row-vector times complex matrix, AVX-512, split real/imaginary layout, any shape.
;   y[j] = sum_i x[i] * M[i][j]      rows even, cols a multiple of 16
; void cmatvec2(const float* xr, const float* xi, const float* Mr, const float* Mi, float* yr, float* yi, long rows, long cols)
;               rdi              rsi              rdx              rcx              r8         r9         [rsp+8]    [rsp+16]
default rel
global cmatvec2
section .text
cmatvec2:
    push    rbx
    push    r12
    mov     rbx, [rsp+32]           ; cols
    shl     rbx, 2                  ; bytes per matrix row
    xor     r11, r11                ; j, in bytes
.cols:
    vxorps  zmm0, zmm0, zmm0        ; real part of 16 outputs
    vxorps  zmm1, zmm1, zmm1        ; imaginary part
    vxorps  zmm4, zmm4, zmm4        ; second pair of accumulators (two inputs per pass)
    vxorps  zmm5, zmm5, zmm5
    lea     rax, [rdx+r11]          ; Mr[0][j]
    lea     r12, [rcx+r11]          ; Mi[0][j]
    xor     r10, r10                ; i
.rows:
    vbroadcastss zmm2, [rdi+r10*4]      ; xr[i]
    vbroadcastss zmm3, [rsi+r10*4]      ; xi[i]
    vmovups zmm6, [rax]                 ; Mr[i][j..j+15]
    vmovups zmm7, [r12]                 ; Mi[i][j..j+15]
    vfmadd231ps  zmm0, zmm2, zmm6       ; yr += xr*Mr
    vfnmadd231ps zmm0, zmm3, zmm7       ; yr -= xi*Mi
    vfmadd231ps  zmm1, zmm2, zmm7       ; yi += xr*Mi
    vfmadd231ps  zmm1, zmm3, zmm6       ; yi += xi*Mr
    vbroadcastss zmm2, [rdi+r10*4+4]    ; xr[i+1]
    vbroadcastss zmm3, [rsi+r10*4+4]    ; xi[i+1]
    vmovups zmm6, [rax+rbx]
    vmovups zmm7, [r12+rbx]
    vfmadd231ps  zmm4, zmm2, zmm6
    vfnmadd231ps zmm4, zmm3, zmm7
    vfmadd231ps  zmm5, zmm2, zmm7
    vfmadd231ps  zmm5, zmm3, zmm6
    lea     rax, [rax+rbx*2]
    lea     r12, [r12+rbx*2]
    add     r10, 2
    cmp     r10, [rsp+24]           ; rows
    jb      .rows
    vaddps  zmm0, zmm0, zmm4
    vaddps  zmm1, zmm1, zmm5
    vmovups [r8+r11], zmm0
    vmovups [r9+r11], zmm1
    add     r11, 64
    cmp     r11, rbx
    jb      .cols
    pop     r12
    pop     rbx
    vzeroupper
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
