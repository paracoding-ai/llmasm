# kernels.S - hand-written AVX-512 row kernels for engine_beam [BEAM-ASM-V1]
# SysV ABI. All loops assume the column count is a multiple of the unroll (128 for q8, 64 for nvfp4).
        .intel_syntax noprefix
        .section .rodata
        .p2align 6
E2M1LUT:
        .float 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0
        .float -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
C15:    .long 15

        .text
# float beam_dot_q8(const int8_t *w /*rdi*/, const float *scale /*rsi, one per 128*/, const float *x /*rdx*/, long cols /*rcx*/)
# 128 weights per step: 8 x (sign-extend 16 bytes -> 16 int32 -> float, FMA with x), two partial sums, then times the group scale.
        .globl beam_dot_q8
        .type beam_dot_q8,@function
        .p2align 5
beam_dot_q8:
        vxorps zmm0, zmm0, zmm0
        test rcx, rcx
        jle .Lq8_sum
.Lq8_loop:
        prefetcht0 [rdi+2048]
        vpmovsxbd zmm1, xmmword ptr [rdi]
        vpmovsxbd zmm2, xmmword ptr [rdi+16]
        vpmovsxbd zmm3, xmmword ptr [rdi+32]
        vpmovsxbd zmm4, xmmword ptr [rdi+48]
        vcvtdq2ps zmm1, zmm1
        vcvtdq2ps zmm2, zmm2
        vcvtdq2ps zmm3, zmm3
        vcvtdq2ps zmm4, zmm4
        vmulps zmm5, zmm1, zmmword ptr [rdx]
        vmulps zmm6, zmm2, zmmword ptr [rdx+64]
        vfmadd231ps zmm5, zmm3, zmmword ptr [rdx+128]
        vfmadd231ps zmm6, zmm4, zmmword ptr [rdx+192]
        vpmovsxbd zmm1, xmmword ptr [rdi+64]
        vpmovsxbd zmm2, xmmword ptr [rdi+80]
        vpmovsxbd zmm3, xmmword ptr [rdi+96]
        vpmovsxbd zmm4, xmmword ptr [rdi+112]
        vcvtdq2ps zmm1, zmm1
        vcvtdq2ps zmm2, zmm2
        vcvtdq2ps zmm3, zmm3
        vcvtdq2ps zmm4, zmm4
        vfmadd231ps zmm5, zmm1, zmmword ptr [rdx+256]
        vfmadd231ps zmm6, zmm2, zmmword ptr [rdx+320]
        vfmadd231ps zmm5, zmm3, zmmword ptr [rdx+384]
        vfmadd231ps zmm6, zmm4, zmmword ptr [rdx+448]
        vaddps zmm5, zmm5, zmm6
        vbroadcastss zmm7, dword ptr [rsi]
        vfmadd231ps zmm0, zmm5, zmm7
        add rdi, 128
        add rsi, 4
        add rdx, 512
        sub rcx, 128
        jg .Lq8_loop
.Lq8_sum:
        vextractf64x4 ymm1, zmm0, 1
        vaddps ymm0, ymm0, ymm1
        vextractf128 xmm1, ymm0, 1
        vaddps xmm0, xmm0, xmm1
        vmovshdup xmm1, xmm0
        vaddps xmm0, xmm0, xmm1
        vmovhlps xmm1, xmm1, xmm0
        vaddss xmm0, xmm0, xmm1
        vzeroupper
        ret
        .size beam_dot_q8, .-beam_dot_q8

# float beam_dot_nvfp4(const uint8_t *codes /*rdi*/, const uint8_t *e4m3 /*rsi, one per 16*/, const float *xe /*rdx*/,
#                      const float *xo /*rcx*/, long cols /*r8*/, const float *f8lut /*r9, 256 floats*/)
# 64 weights per step: 2 x (16 code bytes -> 32 values via vpermps on the 16-entry E2M1 table, low nibble = even element),
# per-16 block scale broadcast from the FP8 table (lanes 0-7 = first block, lanes 8-15 = second via masked broadcast).
        .globl beam_dot_nvfp4
        .type beam_dot_nvfp4,@function
        .p2align 5
beam_dot_nvfp4:
        vmovups zmm31, zmmword ptr [rip+E2M1LUT]
        vpbroadcastd zmm30, dword ptr [rip+C15]
        mov eax, 0xFF00
        kmovw k1, eax
        vxorps zmm0, zmm0, zmm0
        vxorps zmm8, zmm8, zmm8
        test r8, r8
        jle .Lf4_sum
.Lf4_loop:
        prefetcht0 [rdi+1024]
        vpmovzxbd zmm1, xmmword ptr [rdi]
        vpmovzxbd zmm11, xmmword ptr [rdi+16]
        vpandd zmm2, zmm1, zmm30
        vpsrld zmm3, zmm1, 4
        vpandd zmm12, zmm11, zmm30
        vpsrld zmm13, zmm11, 4
        vpermps zmm2, zmm2, zmm31
        vpermps zmm3, zmm3, zmm31
        vpermps zmm12, zmm12, zmm31
        vpermps zmm13, zmm13, zmm31
        vmulps zmm2, zmm2, zmmword ptr [rdx]
        vfmadd231ps zmm2, zmm3, zmmword ptr [rcx]
        vmulps zmm12, zmm12, zmmword ptr [rdx+64]
        vfmadd231ps zmm12, zmm13, zmmword ptr [rcx+64]
        movzx eax, byte ptr [rsi]
        movzx r10d, byte ptr [rsi+1]
        movzx r11d, byte ptr [rsi+2]
        vbroadcastss zmm4, dword ptr [r9+rax*4]
        vbroadcastss zmm4{k1}, dword ptr [r9+r10*4]
        movzx eax, byte ptr [rsi+3]
        vbroadcastss zmm14, dword ptr [r9+r11*4]
        vbroadcastss zmm14{k1}, dword ptr [r9+rax*4]
        vfmadd231ps zmm0, zmm2, zmm4
        vfmadd231ps zmm8, zmm12, zmm14
        add rdi, 32
        add rsi, 4
        add rdx, 128
        add rcx, 128
        sub r8, 64
        jg .Lf4_loop
.Lf4_sum:
        vaddps zmm0, zmm0, zmm8
        vextractf64x4 ymm1, zmm0, 1
        vaddps ymm0, ymm0, ymm1
        vextractf128 xmm1, ymm0, 1
        vaddps xmm0, xmm0, xmm1
        vmovshdup xmm1, xmm0
        vaddps xmm0, xmm0, xmm1
        vmovhlps xmm1, xmm1, xmm0
        vaddss xmm0, xmm0, xmm1
        vzeroupper
        ret
        .size beam_dot_nvfp4, .-beam_dot_nvfp4

        .section .note.GNU-stack,"",@progbits
