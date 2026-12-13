; Fast parts of the Fourier mixing layer, AVX-512. Complex numbers are kept as separate real and imaginary arrays.
; Two forms of the transform are used in turn so that no reordering pass is ever needed:
;   "dif" takes natural order in and leaves scrambled (bit-reversed) order; "dit" takes scrambled order in and leaves natural order.
;
; void bfly512(ar, ai, br, bi, wr, wi, long h)      dif block, h a multiple of 16:  a' = a + b ;  b' = (a - b) * w
; void bfly512_dit(ar, ai, br, bi, wr, wi, long h)  dit block:                      a' = a + b*w ; b' = a - b*w
; void cmul512(xr, xi, dr, di, yr, yi, long n)      y = x * d  (the learned turn and gain of every channel)
; void small_dif(xr, xi, tw, long n)                the last four dif stages (partners 8, 4, 2, 1 apart), done inside one register
; void small_dit(xr, xi, tw, long n)                the first four dit stages (partners 1, 2, 4, 8 apart)
;   tw: 8 vectors of 16 floats: turn real, turn imaginary for partner distance 8, 4, 2, 1
global bfly512
global bfly512_dit
global cmul512
global small_dif
global small_dit
section .note.GNU-stack noalloc noexec nowrite progbits
section .text

bfly512:
    mov rax, [rsp+8]
    xor r10, r10
.loop:
    vmovups zmm0, [rdi+r10*4]
    vmovups zmm1, [rsi+r10*4]
    vmovups zmm2, [rdx+r10*4]
    vmovups zmm3, [rcx+r10*4]
    vaddps zmm4, zmm0, zmm2
    vaddps zmm5, zmm1, zmm3
    vsubps zmm0, zmm0, zmm2
    vsubps zmm1, zmm1, zmm3
    vmovups [rdi+r10*4], zmm4
    vmovups [rsi+r10*4], zmm5
    vmovups zmm6, [r8+r10*4]
    vmovups zmm7, [r9+r10*4]
    vmulps zmm2, zmm0, zmm6
    vfnmadd231ps zmm2, zmm1, zmm7
    vmulps zmm3, zmm0, zmm7
    vfmadd231ps zmm3, zmm1, zmm6
    vmovups [rdx+r10*4], zmm2
    vmovups [rcx+r10*4], zmm3
    add r10, 16
    cmp r10, rax
    jl .loop
    vzeroupper
    ret

bfly512_dit:
    mov rax, [rsp+8]
    xor r10, r10
.loop:
    vmovups zmm2, [rdx+r10*4]
    vmovups zmm3, [rcx+r10*4]
    vmovups zmm6, [r8+r10*4]
    vmovups zmm7, [r9+r10*4]
    vmulps zmm4, zmm2, zmm6
    vfnmadd231ps zmm4, zmm3, zmm7
    vmulps zmm5, zmm2, zmm7
    vfmadd231ps zmm5, zmm3, zmm6
    vmovups zmm0, [rdi+r10*4]
    vmovups zmm1, [rsi+r10*4]
    vaddps zmm2, zmm0, zmm4
    vaddps zmm3, zmm1, zmm5
    vsubps zmm0, zmm0, zmm4
    vsubps zmm1, zmm1, zmm5
    vmovups [rdi+r10*4], zmm2
    vmovups [rsi+r10*4], zmm3
    vmovups [rdx+r10*4], zmm0
    vmovups [rcx+r10*4], zmm1
    add r10, 16
    cmp r10, rax
    jl .loop
    vzeroupper
    ret

cmul512:
    mov rax, [rsp+8]
    xor r10, r10
.loop:
    vmovups zmm0, [rdi+r10*4]
    vmovups zmm1, [rsi+r10*4]
    vmovups zmm6, [rdx+r10*4]
    vmovups zmm7, [rcx+r10*4]
    vmulps zmm2, zmm0, zmm6
    vfnmadd231ps zmm2, zmm1, zmm7
    vmulps zmm3, zmm0, zmm7
    vfmadd231ps zmm3, zmm1, zmm6
    vmovups [r8+r10*4], zmm2
    vmovups [r9+r10*4], zmm3
    add r10, 16
    cmp r10, rax
    jl .loop
    vzeroupper
    ret

; swap each value with its partner: %1 = 0 for whole 128-bit groups (vshuff32x4), 1 for inside groups (vpermilps)
%macro SWAP 4
  %if %1 = 0
    vshuff32x4 %2, %3, %3, %4
  %else
    vpermilps %2, %3, %4
  %endif
%endmacro

; one dif stage inside the register: kind, swap code, mask register, turn real, turn imaginary
%macro DIFSTAGE 5
    SWAP %1, zmm2, zmm0, %2
    SWAP %1, zmm3, zmm1, %2
    vaddps zmm4, zmm0, zmm2
    vaddps zmm5, zmm1, zmm3
    vsubps zmm2, zmm2, zmm0
    vsubps zmm3, zmm3, zmm1
    vmulps zmm6, zmm2, %4
    vfnmadd231ps zmm6, zmm3, %5
    vmulps zmm7, zmm2, %5
    vfmadd231ps zmm7, zmm3, %4
    vblendmps zmm0{%3}, zmm4, zmm6
    vblendmps zmm1{%3}, zmm5, zmm7
%endmacro

; one dit stage inside the register (the turn table holds 1 for the upper partner, so it passes through unchanged)
%macro DITSTAGE 5
    vmulps zmm2, zmm0, %4
    vfnmadd231ps zmm2, zmm1, %5
    vmulps zmm3, zmm0, %5
    vfmadd231ps zmm3, zmm1, %4
    SWAP %1, zmm4, zmm2, %2
    SWAP %1, zmm5, zmm3, %2
    vaddps zmm6, zmm2, zmm4
    vaddps zmm7, zmm3, zmm5
    vsubps zmm4, zmm4, zmm2
    vsubps zmm5, zmm5, zmm3
    vblendmps zmm0{%3}, zmm6, zmm4
    vblendmps zmm1{%3}, zmm7, zmm5
%endmacro

%macro SETUP 0
    mov eax, 0xFF00
    kmovw k1, eax
    mov eax, 0xF0F0
    kmovw k2, eax
    mov eax, 0xCCCC
    kmovw k3, eax
    mov eax, 0xAAAA
    kmovw k4, eax
    vmovups zmm16, [rdx]
    vmovups zmm17, [rdx+64]
    vmovups zmm18, [rdx+128]
    vmovups zmm19, [rdx+192]
    vmovups zmm20, [rdx+256]
    vmovups zmm21, [rdx+320]
    vmovups zmm22, [rdx+384]
    vmovups zmm23, [rdx+448]
    xor r10, r10
%endmacro

small_dif:
    SETUP
.loop:
    vmovups zmm0, [rdi+r10*4]
    vmovups zmm1, [rsi+r10*4]
    DIFSTAGE 0, 0x4E, k1, zmm16, zmm17
    DIFSTAGE 0, 0xB1, k2, zmm18, zmm19
    DIFSTAGE 1, 0x4E, k3, zmm20, zmm21
    DIFSTAGE 1, 0xB1, k4, zmm22, zmm23
    vmovups [rdi+r10*4], zmm0
    vmovups [rsi+r10*4], zmm1
    add r10, 16
    cmp r10, rcx
    jl .loop
    vzeroupper
    ret

small_dit:
    SETUP
.loop:
    vmovups zmm0, [rdi+r10*4]
    vmovups zmm1, [rsi+r10*4]
    DITSTAGE 1, 0xB1, k4, zmm22, zmm23
    DITSTAGE 1, 0x4E, k3, zmm20, zmm21
    DITSTAGE 0, 0xB1, k2, zmm18, zmm19
    DITSTAGE 0, 0x4E, k1, zmm16, zmm17
    vmovups [rdi+r10*4], zmm0
    vmovups [rsi+r10*4], zmm1
    add r10, 16
    cmp r10, rcx
    jl .loop
    vzeroupper
    ret
