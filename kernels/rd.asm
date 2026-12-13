; llmasm: raw read-bandwidth kernels. SysV: rdi=ptr, rsi=bytes (multiple of 256), returns xor of data in rax.
default rel
section .text
global rd_plain, rd_pf_t0, rd_pf_nta, rd_pf_t2
%macro BODY 0
    vpxorq  zmm0, zmm0, [rdi]
    vpxorq  zmm1, zmm1, [rdi+64]
    vpxorq  zmm2, zmm2, [rdi+128]
    vpxorq  zmm3, zmm3, [rdi+192]
%endmacro
%macro FIN 0
    vpxorq  zmm0, zmm0, zmm1
    vpxorq  zmm2, zmm2, zmm3
    vpxorq  zmm0, zmm0, zmm2
    vmovq   rax, xmm0
    vzeroupper
    ret
%endmacro
rd_plain:                       ; 4 x 64B loads per iteration, no prefetch
    vpxorq zmm0,zmm0,zmm0
    vmovdqa64 zmm1,zmm0
    vmovdqa64 zmm2,zmm0
    vmovdqa64 zmm3,zmm0
    lea rsi,[rdi+rsi]
.l: BODY
    add rdi,256
    cmp rdi,rsi
    jb .l
    FIN
%macro PFK 2
%1:
    vpxorq zmm0,zmm0,zmm0
    vmovdqa64 zmm1,zmm0
    vmovdqa64 zmm2,zmm0
    vmovdqa64 zmm3,zmm0
    lea rsi,[rdi+rsi]
.l: %2 [rdi+rdx]                ; rdx = prefetch distance in bytes (3rd arg)
    %2 [rdi+rdx+64]
    %2 [rdi+rdx+128]
    %2 [rdi+rdx+192]
    BODY
    add rdi,256
    cmp rdi,rsi
    jb .l
    FIN
%endmacro
PFK rd_pf_t0, prefetcht0
PFK rd_pf_nta, prefetchnta
PFK rd_pf_t2, prefetcht2
section .note.GNU-stack noalloc noexec nowrite progbits
