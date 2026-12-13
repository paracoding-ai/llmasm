; mx4.asm -- engine_oss hot kernel: MXFP4 expert rows x 15-bit activations (AVX-512 VNNI + VBMI), hand-written.
;
;   void mx4_a16(const uint8_t *ex, const uint8_t *nib, const void *qact, float *y, long groups, long pf_bytes);
;
; Processes `groups` passes of 4 consecutive row groups (64 output rows per pass). Layout produced by repack_mx():
;   nib: [rowgroup][block 0..89][4 x 64 B]  vector c holds, for row i, bytes 4i..4i+3 = packed nibbles of inputs 4c..4c+3
;        (low nibble) and 16+4c.. (high nibble)
;   ex : [rowgroup][block][16 B]            per-row exponent, stored as max(e,1)-1 so that (e' << 23) is the float 2^(e-128)
;   qact: +0 hi int8[4096], +8192 lo int8[4096], +16384 float d[128], +16896 int32 s[128]   (activation = d * (128*hi + lo))
; Per 64-byte load: 1 shift, 2 VPERMB (64-entry table that repeats every 16, so no nibble masks), 4 VPDPBUSD.
; All 16 activation broadcasts of a block live in zmm8..zmm23 and are shared by the 4 row groups.
default rel
global mx4_a16
%define NBLK   90
%define NIBRG  23040          ; 90 * 256
%define EXRG   1440           ; 90 * 16
section .rodata
align 64
lut:    times 4 db 12,13,14,15,16,18,20,24,12,11,10,9,8,6,4,0      ; k + 12, k = {0,1,2,3,4,6,8,12,-0,-1,-2,-3,-4,-6,-8,-12}
twelve: dd 12
section .text
align 16
mx4_a16:                      ; rdi ex, rsi nib, rdx qact, rcx y, r8 groups, r9 prefetch distance in bytes (0 = none)
    vmovdqa64    zmm30, [lut]
    vpbroadcastd zmm31, [twelve]
    add          r9, rsi
.group:
    test         r8, r8
    jz           .done
    vpxord       zmm24, zmm24, zmm24
    vpxord       zmm25, zmm25, zmm25
    vpxord       zmm26, zmm26, zmm26
    vpxord       zmm27, zmm27, zmm27
    xor          eax, eax                      ; rax = 16*b
    xor          r11d, r11d                    ; r11 = 256*b
    xor          r10d, r10d                    ; r10 = b
align 16
.blk:
%assign j 0
%rep 8
  %assign r 8+j
    vpbroadcastd zmm %+ r, [rdx + rax*2 + 4*j]            ; hi activations of this block
  %assign r 16+j
    vpbroadcastd zmm %+ r, [rdx + rax*2 + 8192 + 4*j]     ; lo activations
  %assign j j+1
%endrep
    vpbroadcastd zmm28, [rdx + r10*4 + 16896]
    vpmulld      zmm28, zmm28, zmm31                       ; 12 * sum(activation ints): removes the +12 offset of the table
    vbroadcastss zmm29, [rdx + r10*4 + 16384]              ; activation scale d[b]
%assign i 0
%rep 4
    vpxord       zmm0, zmm0, zmm0
    vpxord       zmm1, zmm1, zmm1
    vpxord       zmm2, zmm2, zmm2
    vpxord       zmm3, zmm3, zmm3
    prefetcht0   [r9 + r11 + NIBRG*i]
    prefetcht0   [r9 + r11 + NIBRG*i + 64]
    prefetcht0   [r9 + r11 + NIBRG*i + 128]
    prefetcht0   [r9 + r11 + NIBRG*i + 192]
  %assign c 0
  %rep 4
    vmovdqa64    zmm4, [rsi + r11 + NIBRG*i + 64*c]
    vpsrlw       zmm5, zmm4, 4
    vpermb       zmm6, zmm4, zmm30                         ; low-nibble weights  (unsigned, +12)
    vpermb       zmm7, zmm5, zmm30                         ; high-nibble weights
    %assign r 8+c
    vpdpbusd     zmm0, zmm6, zmm %+ r
    %assign r 12+c
    vpdpbusd     zmm1, zmm7, zmm %+ r
    %assign r 16+c
    vpdpbusd     zmm2, zmm6, zmm %+ r
    %assign r 20+c
    vpdpbusd     zmm3, zmm7, zmm %+ r
    %assign c c+1
  %endrep
    vpaddd       zmm0, zmm0, zmm1
    vpaddd       zmm2, zmm2, zmm3
    vpslld       zmm0, zmm0, 7
    vpaddd       zmm0, zmm0, zmm2
    vpsubd       zmm0, zmm0, zmm28
    vcvtdq2ps    zmm0, zmm0
    vpmovzxbd    zmm1, [rdi + rax + EXRG*i]
    vpslld       zmm1, zmm1, 23                            ; float bits of 2^(e-128)
    vmulps       zmm1, zmm1, zmm29
  %assign r 24+i
    vfmadd231ps  zmm %+ r, zmm0, zmm1
  %assign i i+1
%endrep
    add          eax, 16
    add          r11d, 256
    inc          r10d
    cmp          r10d, NBLK
    jb           .blk
    vmovups      [rcx], zmm24
    vmovups      [rcx + 64], zmm25
    vmovups      [rcx + 128], zmm26
    vmovups      [rcx + 192], zmm27
    add          rcx, 256
    add          rsi, 4*NIBRG
    add          r9, 4*NIBRG
    add          rdi, 4*EXRG
    dec          r8
    jmp          .group
.done:
    vzeroupper
    ret
section .note.GNU-stack noalloc noexec nowrite progbits
