; 8-bit matrix step, AVX-512 VNNI.
; void qdot(const uint8_t* in, const int8_t* W, int32_t* acc, long nin4, long nblk)
;   in:  the input wave as unsigned bytes, 4 * nin4 of them
;   W:   signed byte weights laid out [block of 16 outputs][group of 4 inputs][16 outputs][4 inputs], 64 bytes per (block, group)
;   acc: 16 * nblk sums, acc[o] = sum over inputs of in[i] * W[o][i]
; One instruction (vpdpbusd) does 64 multiplies and adds them in fours into 16 running sums, so each output keeps its own
; sum and nothing has to be added up sideways afterwards. Four blocks of outputs are worked on at once.
global qdot
section .note.GNU-stack noalloc noexec nowrite progbits
section .text
qdot:
    push rbx
    push r12
    mov r9, rcx
    shl r9, 6
.blk4:
    cmp r8, 4
    jl .blk1
    vpxord zmm0, zmm0, zmm0
    vpxord zmm1, zmm1, zmm1
    vpxord zmm2, zmm2, zmm2
    vpxord zmm3, zmm3, zmm3
    lea r10, [rsi+r9]
    lea r11, [r10+r9]
    lea rax, [r11+r9]
    xor rbx, rbx
    mov r12, rdi
.k4:
    vpbroadcastd zmm4, [r12]
    vpdpbusd zmm0, zmm4, [rsi+rbx]
    vpdpbusd zmm1, zmm4, [r10+rbx]
    vpdpbusd zmm2, zmm4, [r11+rbx]
    vpdpbusd zmm3, zmm4, [rax+rbx]
    add r12, 4
    add rbx, 64
    cmp rbx, r9
    jl .k4
    vmovdqu32 [rdx], zmm0
    vmovdqu32 [rdx+64], zmm1
    vmovdqu32 [rdx+128], zmm2
    vmovdqu32 [rdx+192], zmm3
    add rdx, 256
    lea rsi, [rax+r9]
    sub r8, 4
    jmp .blk4
.blk1:
    test r8, r8
    jz .done
    vpxord zmm0, zmm0, zmm0
    xor rbx, rbx
    mov r12, rdi
.k1:
    vpbroadcastd zmm4, [r12]
    vpdpbusd zmm0, zmm4, [rsi+rbx]
    add r12, 4
    add rbx, 64
    cmp rbx, r9
    jl .k1
    vmovdqu32 [rdx], zmm0
    add rdx, 64
    add rsi, r9
    dec r8
    jmp .blk1
.done:
    pop r12
    pop rbx
    vzeroupper
    ret
