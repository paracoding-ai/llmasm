; Fast parts of the learned Fourier (butterfly) mixing step, AVX-512, real and imaginary parts in separate arrays.
;
; void gbfly512(float* ar, float* ai, float* br, float* bi, const float* m, long h)
;   one block of a pass whose partners are h apart (h a multiple of 16). Every pair gets its own learned 2x2 turn:
;     a' = m0*a + m1*b ;  b' = m2*a + m3*b
;   m holds, one after another, h floats each of: m0 real, m0 imag, m1 real, m1 imag, m2 real, m2 imag, m3 real, m3 imag
; void small_gb(float* xr, float* xi, const float* tab, long n)
;   the last four passes (partners 8, 4, 2, 1 apart) done inside one register. For each 16 channels tab holds, per pass,
;   four vectors P real, P imag, Q real, Q imag, and the pass is   x' = P*x + Q*partner(x)
global gbfly512
global small_gb
section .note.GNU-stack noalloc noexec nowrite progbits
section .text

gbfly512:
    push r12
    push r13
    push r14
    push r15
    push rbx
    lea rax, [r9*4]            ; bytes per table
    mov r10, r8                ; m0r
    lea r11, [r10+rax]         ; m0i
    lea r12, [r11+rax]         ; m1r
    lea r13, [r12+rax]         ; m1i
    lea r14, [r13+rax]         ; m2r
    lea r15, [r14+rax]         ; m2i
    lea rbx, [r15+rax]         ; m3r
    lea r8,  [rbx+rax]         ; m3i
    xor rax, rax
.loop:
    vmovups zmm0, [rdi+rax*4]  ; a real
    vmovups zmm1, [rsi+rax*4]  ; a imag
    vmovups zmm2, [rdx+rax*4]  ; b real
    vmovups zmm3, [rcx+rax*4]  ; b imag
    vmovups zmm8,  [r10+rax*4]
    vmovups zmm9,  [r11+rax*4]
    vmovups zmm10, [r12+rax*4]
    vmovups zmm11, [r13+rax*4]
    ; a' = m0*a + m1*b
    vmulps zmm4, zmm0, zmm8
    vfnmadd231ps zmm4, zmm1, zmm9
    vfmadd231ps zmm4, zmm2, zmm10
    vfnmadd231ps zmm4, zmm3, zmm11
    vmulps zmm5, zmm0, zmm9
    vfmadd231ps zmm5, zmm1, zmm8
    vfmadd231ps zmm5, zmm2, zmm11
    vfmadd231ps zmm5, zmm3, zmm10
    vmovups zmm8,  [r14+rax*4]
    vmovups zmm9,  [r15+rax*4]
    vmovups zmm10, [rbx+rax*4]
    vmovups zmm11, [r8+rax*4]
    ; b' = m2*a + m3*b
    vmulps zmm6, zmm0, zmm8
    vfnmadd231ps zmm6, zmm1, zmm9
    vfmadd231ps zmm6, zmm2, zmm10
    vfnmadd231ps zmm6, zmm3, zmm11
    vmulps zmm7, zmm0, zmm9
    vfmadd231ps zmm7, zmm1, zmm8
    vfmadd231ps zmm7, zmm2, zmm11
    vfmadd231ps zmm7, zmm3, zmm10
    vmovups [rdi+rax*4], zmm4
    vmovups [rsi+rax*4], zmm5
    vmovups [rdx+rax*4], zmm6
    vmovups [rcx+rax*4], zmm7
    add rax, 16
    cmp rax, r9
    jl .loop
    pop rbx
    pop r15
    pop r14
    pop r13
    pop r12
    vzeroupper
    ret

; partner swap: %1 = 0 whole 128-bit groups, 1 inside groups ; then x' = P*x + Q*partner, tables at [rdx + %3 ...]
%macro GSTAGE 3
  %if %1 = 0
    vshuff32x4 zmm2, zmm0, zmm0, %2
    vshuff32x4 zmm3, zmm1, zmm1, %2
  %else
    vpermilps zmm2, zmm0, %2
    vpermilps zmm3, zmm1, %2
  %endif
    vmovups zmm8,  [rdx+%3]
    vmovups zmm9,  [rdx+%3+64]
    vmovups zmm10, [rdx+%3+128]
    vmovups zmm11, [rdx+%3+192]
    vmulps zmm4, zmm0, zmm8
    vfnmadd231ps zmm4, zmm1, zmm9
    vfmadd231ps zmm4, zmm2, zmm10
    vfnmadd231ps zmm4, zmm3, zmm11
    vmulps zmm5, zmm0, zmm9
    vfmadd231ps zmm5, zmm1, zmm8
    vfmadd231ps zmm5, zmm2, zmm11
    vfmadd231ps zmm5, zmm3, zmm10
    vmovaps zmm0, zmm4
    vmovaps zmm1, zmm5
%endmacro

small_gb:
    xor r10, r10
.loop:
    vmovups zmm0, [rdi+r10*4]
    vmovups zmm1, [rsi+r10*4]
    GSTAGE 0, 0x4E, 0
    GSTAGE 0, 0xB1, 256
    GSTAGE 1, 0x4E, 512
    GSTAGE 1, 0xB1, 768
    vmovups [rdi+r10*4], zmm0
    vmovups [rsi+r10*4], zmm1
    add rdx, 1024
    add r10, 16
    cmp r10, rcx
    jl .loop
    vzeroupper
    ret
