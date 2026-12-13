; kbkern.asm -- knowledge-pack search kernels (AVX-512 F/BW/VL/DQ/VNNI), hand-written. System V AMD64, position independent.
;   kb_term   one query word: decode its posting blocks and add its BM25 score into the accumulator
;   kb_topk   best K documents out of the accumulator, then clear it
;   kb_i8dot  int8 dot products of n stored 384-dim embeddings against one query (meaning-based search)
; The C versions these replace live on as the test reference in kb/ref/kbkern_ref.c (kb/ref/kbkern_test.py compares them).
; Block layout (kbpack.pack_block): first doc u32 | bit width u8 | count u8 | (count-1) deltas, MSB-first at that width |
; count term frequencies as 4-bit nibbles (high nibble first).
;   nasm -f elf64 kernels/kbkern.asm -o build/kbkern.o && gcc -shared build/kbkern.o -o build/libkbkern.so
default rel
global kb_term
global kb_topk
global kb_i8dot

section .rodata
align 64
c_bsw:   times 4 dd 0x00010203,0x04050607,0x08090A0B,0x0C0D0E0F     ; byte swap inside each dword (big-endian bit stream)
c_lane:  dd 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15
c_even:  dd 0,2,4,6,8,10,12,14,16,18,20,22,24,26,28,30
c_odd:   dd 1,3,5,7,9,11,13,15,17,19,21,23,25,27,29,31
c_15:    dd 15
c_7:     dd 7
c_1:     dd 1
c_quart: dd 0.25
c_onef:  dd 1.0
c_0f:    times 16 db 15

section .text

; ------------------------------------------------------------------------------------------------------------- kb_i8dot
; void kb_i8dot(const int8_t*E /*rdi*/, long n /*rsi*/, const uint8_t*qu /*rdx*/, const int32_t*rs /*rcx*/, int32_t*out /*r8*/)
; vpdpbusd multiplies unsigned by signed bytes: the query comes in as q+128 and rs[i] (the sum of row i) takes the offset
; back out, so out[i] = sum_d E[i][d]*q[d] exactly. Four rows per pass, six 64-byte chunks per row.
%macro HSUM 2                     ; %1 = zmm index (0..3), %2 = 32-bit destination register; uses ymm4/xmm4
    vextracti64x4 ymm4, zmm%1, 1
    vpaddd        ymm%1, ymm%1, ymm4
    vextracti128  xmm4, ymm%1, 1
    vpaddd        xmm%1, xmm%1, xmm4
    vpshufd       xmm4, xmm%1, 0x4E
    vpaddd        xmm%1, xmm%1, xmm4
    vpshufd       xmm4, xmm%1, 0x55
    vpaddd        xmm%1, xmm%1, xmm4
    vmovd         %2, xmm%1
%endmacro
align 16
kb_i8dot:
    vmovdqu64    zmm16, [rdx]
    vmovdqu64    zmm17, [rdx+64]
    vmovdqu64    zmm18, [rdx+128]
    vmovdqu64    zmm19, [rdx+192]
    vmovdqu64    zmm20, [rdx+256]
    vmovdqu64    zmm21, [rdx+320]
    xor          eax, eax                      ; rax = i
    mov          r9, rsi
    and          r9, -4                        ; rows handled four at a time
align 16
.four:
    cmp          rax, r9
    jae          .tail
    vpxord       zmm0, zmm0, zmm0
    vpxord       zmm1, zmm1, zmm1
    vpxord       zmm2, zmm2, zmm2
    vpxord       zmm3, zmm3, zmm3
%assign j 0
%rep 6
    vpdpbusd     zmm0, zmm %+ %eval(16+j), [rdi+64*j]
    vpdpbusd     zmm1, zmm %+ %eval(16+j), [rdi+384+64*j]
    vpdpbusd     zmm2, zmm %+ %eval(16+j), [rdi+768+64*j]
    vpdpbusd     zmm3, zmm %+ %eval(16+j), [rdi+1152+64*j]
%assign j j+1
%endrep
    prefetcht0   [rdi+1536+1536]
    prefetcht0   [rdi+1536+1536+768]
%assign r 0
%rep 4
    HSUM         r, r10d
    mov          r11d, [rcx+rax*4+4*r]
    shl          r11d, 7
    sub          r10d, r11d
    mov          [r8+rax*4+4*r], r10d
%assign r r+1
%endrep
    add          rdi, 1536
    add          rax, 4
    jmp          .four
.tail:
    cmp          rax, rsi
    jae          .done
    vpxord       zmm0, zmm0, zmm0
%assign j 0
%rep 6
    vpdpbusd     zmm0, zmm %+ %eval(16+j), [rdi+64*j]
%assign j j+1
%endrep
    HSUM         0, r10d
    mov          r11d, [rcx+rax*4]
    shl          r11d, 7
    sub          r10d, r11d
    mov          [r8+rax*4], r10d
    add          rdi, 384
    inc          rax
    jmp          .tail
.done:
    vzeroupper
    ret

; -------------------------------------------------------------------------------------------------------------- kb_topk
; int kb_topk(acc_t*acc /*rdi*/, uint32_t N /*esi*/, const uint8_t*allow /*rdx, may be 0*/, int K /*ecx*/,
;             uint32_t*od /*r8*/, float*os /*r9*/)
; acc_t = { float score; uint32 hits }. Rank value f = score*(1 + 0.25*hits); best K by f descending, ties keep the lower
; document number (documents are visited in ascending order and only a strictly greater value moves up). Clears acc.
; r10d = found so far, r11 = i, zmm20 = current K-th best value (the bar a document has to beat), zmm21 = even, zmm22 = odd.
align 16
kb_topk:
    push         rbx
    push         rbp
    push         r12
    push         r13
    push         r14
    sub          rsp, 72                       ; 16 floats of scratch
    mov          esi, esi
    mov          ecx, ecx
    xor          r10d, r10d
    xor          r11d, r11d
    vpxord       zmm20, zmm20, zmm20
    vmovdqa32    zmm21, [c_even]
    vmovdqa32    zmm22, [c_odd]
    vbroadcastss zmm23, [c_quart]
    vbroadcastss zmm24, [c_onef]
align 16
.vec:
    lea          rax, [r11+16]
    cmp          rax, rsi
    ja           .tail
    vmovups      zmm0, [rdi+r11*8]
    vmovups      zmm1, [rdi+r11*8+64]
    vmovdqa32    zmm2, zmm21
    vpermi2ps    zmm2, zmm0, zmm1              ; 16 scores
    vmovdqa32    zmm3, zmm22
    vpermi2d     zmm3, zmm0, zmm1              ; 16 hit counts
    vcvtdq2ps    zmm3, zmm3
    vmulps       zmm3, zmm3, zmm23
    vaddps       zmm3, zmm3, zmm24
    vmulps       zmm2, zmm2, zmm3              ; f
    vcmpps       k1, zmm2, zmm20, 0x1E         ; f > bar (ordered)
    kmovw        eax, k1
    test         eax, eax
    jz           .next
    test         rdx, rdx
    jz           .take
    vmovdqu      xmm4, [rdx+r11]
    vptestmb     k2, xmm4, xmm4                ; allow[doc] != 0
    kmovw        ebx, k2
    and          eax, ebx
    jz           .next
.take:
    vmovups      [rsp], zmm2
.bit:
    tzcnt        ebx, eax
    blsr         eax, eax
    vmovss       xmm6, [rsp+rbx*4]
    vucomiss     xmm6, xmm20                   ; the bar may have risen since the compare
    jbe          .nb
    lea          ebp, [r11+rbx]
    call         .put
.nb:
    test         eax, eax
    jnz          .bit
.next:
    add          r11, 16
    jmp          .vec
.tail:
    cmp          r11, rsi
    jae          .clear
    vcvtusi2ss   xmm3, xmm3, dword [rdi+r11*8+4]
    vmulss       xmm3, xmm3, xmm23
    vaddss       xmm3, xmm3, xmm24
    vmulss       xmm6, xmm3, [rdi+r11*8]
    vucomiss     xmm6, xmm20
    jbe          .tn
    test         rdx, rdx
    jz           .tput
    cmp          byte [rdx+r11], 0
    je           .tn
.tput:
    mov          ebp, r11d
    call         .put
.tn:
    inc          r11
    jmp          .tail
.clear:
    mov          rcx, rsi                      ; N entries of 8 bytes
    xor          eax, eax
    rep stosq
    mov          eax, r10d
    vzeroupper
    add          rsp, 72
    pop          r14
    pop          r13
    pop          r12
    pop          rbp
    pop          rbx
    ret
; insert (doc ebp, value xmm6) into the sorted list; keeps eax, r11, rdx, rdi, rsi
align 16
.put:
    mov          r13d, r10d                    ; slot = found, or the last slot when the list is full
    cmp          r10d, ecx
    jl           .grow
    lea          r13d, [rcx-1]
    jmp          .sift
.grow:
    inc          r10d
.sift:
    test         r13d, r13d
    jle          .place
    vmovss       xmm7, [r9+r13*4-4]
    vucomiss     xmm6, xmm7
    jbe          .place                        ; only a strictly greater value moves up
    vmovss       [r9+r13*4], xmm7
    mov          r14d, [r8+r13*4-4]
    mov          [r8+r13*4], r14d
    dec          r13d
    jmp          .sift
.place:
    vmovss       [r9+r13*4], xmm6
    mov          [r8+r13*4], ebp
    cmp          r10d, ecx
    jne          .pret
    vbroadcastss zmm20, [r9+rcx*4-4]           ; list full: the bar is its last value
.pret:
    ret

; -------------------------------------------------------------------------------------------------------------- kb_term
; void kb_term(const uint8_t*post /*rdi*/, uint64_t off /*rsi*/, uint32_t nblocks /*edx*/, uint64_t postlen /*rcx*/,
;              const float*norm /*r8*/, float wgt /*xmm0*/, acc_t*acc /*r9*/)
; wgt = idf*(k1+1); norm[doc] = k1*(1-b+b*len(doc)/avg_len). For every posting: acc[doc].score += wgt*tf/(tf+norm[doc]),
; acc[doc].hits += 1. Sixteen postings per step: gather, add, scatter.
; rbx = read position, r12 = end of postings, r13d = blocks left, r14 = norm, r15 = acc, ebp = postings in this block
%define DOCS  0                    ; uint32 docs[288] on the stack
%define TF    1152                 ; uint32 tf[288]
%define SV14  2304                 ; scratch for the rare slow path
%define SV15  2312
%define SVI   2320
%define FRAME 2344                 ; 6 pushes + return address = 56 bytes: 56 + 2344 = 2400, a multiple of 16
align 16
kb_term:
    push         rbx
    push         rbp
    push         r12
    push         r13
    push         r14
    push         r15
    sub          rsp, FRAME
    lea          rbx, [rdi+rsi]
    lea          r12, [rdi+rcx]
    mov          r13d, edx
    mov          r14, r8
    mov          r15, r9
    vbroadcastss zmm31, xmm0                   ; wgt
    vmovdqa32    zmm30, [c_bsw]
    vmovdqa32    zmm29, [c_lane]
    vpbroadcastd zmm28, [c_15]
    vpbroadcastd zmm27, [c_7]
    vpbroadcastd zmm26, [c_1]
    vmovdqu      xmm15, [c_0f]
    vpxord       zmm20, zmm20, zmm20           ; zero
.blk:
    test         r13d, r13d
    jz           .ret
    dec          r13d
    ; ---- header
    mov          eax, [rbx]                    ; first document
    movzx        ecx, byte [rbx+4]             ; w: bits per delta
    movzx        ebp, byte [rbx+5]             ; n: postings
    lea          rsi, [rbx+6]                  ; q: packed deltas
    mov          [rsp+DOCS], eax
    lea          r10d, [rbp-1]                 ; m: deltas
    test         ecx, ecx
    jz           .same
    test         r10d, r10d
    jle          .same
    mov          r11d, r10d
    imul         r11d, ecx
    add          r11d, 7
    shr          r11d, 3                       ; nb: bytes of deltas
    cmp          ecx, 25
    ja           .slow
    lea          rax, [rsi+r11+4]
    cmp          rax, r12
    ja           .slow
    ; ---- deltas, 16 at a time: each value sits inside the 4 bytes at bit>>3
    vpbroadcastd zmm24, ecx                    ; w
    mov          eax, 1
    shlx         eax, eax, ecx
    dec          eax
    vpbroadcastd zmm23, eax                    ; (1<<w)-1
    mov          eax, 32
    sub          eax, ecx
    vpbroadcastd zmm22, eax                    ; 32-w
    vpbroadcastd zmm21, [rsp+DOCS]             ; running document number
    xor          edi, edi                      ; i
align 16
.dl:
    cmp          edi, r10d
    jge          .dend
    mov          eax, r10d
    sub          eax, edi
    mov          edx, 0xFFFF
    cmp          eax, 16
    jge          .dk
    mov          edx, 1
    shlx         edx, edx, eax
    dec          edx
.dk:
    kmovw        k1, edx
    kmovw        k2, k1
    vpbroadcastd zmm0, edi
    vpaddd       zmm0, zmm0, zmm29
    vpmulld      zmm0, zmm0, zmm24             ; bit position of each delta
    vpsrld       zmm1, zmm0, 3
    vpxord       zmm2, zmm2, zmm2
    vpgatherdd   zmm2{k2}, [rsi+zmm1*1]
    vpshufb      zmm2, zmm2, zmm30
    vpandd       zmm3, zmm0, zmm27
    vpsubd       zmm3, zmm22, zmm3
    vpsrlvd      zmm2, zmm2, zmm3
    vpandd       zmm2, zmm2, zmm23
    vmovdqa32    zmm2{k1}{z}, zmm2
    valignd      zmm4, zmm2, zmm20, 15         ; prefix sum in four doubling steps
    vpaddd       zmm2, zmm2, zmm4
    valignd      zmm4, zmm2, zmm20, 14
    vpaddd       zmm2, zmm2, zmm4
    valignd      zmm4, zmm2, zmm20, 12
    vpaddd       zmm2, zmm2, zmm4
    valignd      zmm4, zmm2, zmm20, 8
    vpaddd       zmm2, zmm2, zmm4
    vpaddd       zmm2, zmm2, zmm21
    vmovdqu32    [rsp+DOCS+4+rdi*4], zmm2
    vpermd       zmm21, zmm28, zmm2            ; carry the last one into the next 16
    add          edi, 16
    jmp          .dl
.dend:
    add          rsi, r11
    jmp          .tf
    ; ---- rare: deltas wider than 25 bits, or the last bytes of the file. One at a time, never reading past nb bytes.
.slow:
    mov          [rsp+SV14], r14
    mov          [rsp+SV15], r15
    mov          r15d, 1
    shlx         r15, r15, rcx
    dec          r15                           ; (1<<w)-1
    mov          r8d, [rsp+DOCS]               ; document number
    xor          r9d, r9d                      ; bit position
    xor          edi, edi                      ; i
.s1:
    cmp          edi, r10d
    jge          .s9
    mov          [rsp+SVI], rdi
    mov          rdx, r9
    shr          rdx, 3                        ; first byte
    xor          eax, eax                      ; the 8 bytes from there, big-endian, zeros past the end
    mov          edi, 8
.s2:
    shl          rax, 8
    cmp          rdx, r11
    jae          .s3
    movzx        r14d, byte [rsi+rdx]
    or           rax, r14
.s3:
    inc          rdx
    dec          edi
    jnz          .s2
    mov          edi, r9d
    and          edi, 7
    mov          r14d, 64
    sub          r14d, edi
    sub          r14d, ecx
    shrx         rax, rax, r14
    and          rax, r15
    add          r8d, eax
    mov          rdi, [rsp+SVI]
    mov          [rsp+DOCS+4+rdi*4], r8d
    add          r9, rcx
    inc          edi
    jmp          .s1
.s9:
    mov          r14, [rsp+SV14]
    mov          r15, [rsp+SV15]
    add          rsi, r11
    jmp          .tf
    ; ---- no deltas: every posting carries the first document number
.same:
    mov          eax, [rsp+DOCS]
    mov          edi, 1
.sm1:
    cmp          edi, ebp
    jge          .tf
    mov          [rsp+DOCS+rdi*4], eax
    inc          edi
    jmp          .sm1
    ; ---- term frequencies: 4-bit nibbles, high nibble first
.tf:
    lea          r11d, [rbp+1]
    shr          r11d, 1                       ; nn: bytes of nibbles
    lea          rax, [rsi+r11+8]
    cmp          rax, r12
    ja           .tfslow
    xor          edi, edi                      ; j
.tf1:
    cmp          edi, ebp
    jge          .tfend
    mov          eax, edi
    shr          eax, 1
    vmovq        xmm0, [rsi+rax]
    vpsrlw       xmm1, xmm0, 4
    vpand        xmm1, xmm1, xmm15
    vpand        xmm0, xmm0, xmm15
    vpunpcklbw   xmm1, xmm1, xmm0
    vpmovzxbd    zmm1, xmm1
    vmovdqu32    [rsp+TF+rdi*4], zmm1
    add          edi, 16
    jmp          .tf1
.tfslow:
    xor          edi, edi
.tf2:
    cmp          edi, ebp
    jge          .tfend
    mov          eax, edi
    shr          eax, 1
    movzx        eax, byte [rsi+rax]
    test         edi, 1
    jnz          .tf3
    shr          eax, 4
.tf3:
    and          eax, 15
    mov          [rsp+TF+rdi*4], eax
    inc          edi
    jmp          .tf2
.tfend:
    lea          rbx, [rsi+r11]                ; next block
    ; ---- score: 16 postings per step
    xor          edi, edi                      ; j
align 16
.sc:
    cmp          edi, ebp
    jge          .blk
    mov          eax, ebp
    sub          eax, edi
    mov          edx, 0xFFFF
    cmp          eax, 16
    jge          .sk
    mov          edx, 1
    shlx         edx, edx, eax
    dec          edx
.sk:
    kmovw        k1, edx
    vmovdqu32    zmm0{k1}{z}, [rsp+DOCS+rdi*4] ; documents
    vmovdqu32    zmm1{k1}{z}, [rsp+TF+rdi*4]
    vcvtdq2ps    zmm1, zmm1                    ; tf
    vxorps       xmm2, xmm2, xmm2
    kmovw        k2, k1
    vgatherdps   zmm2{k2}, [r14+zmm0*4]        ; norm[doc]
    vmulps       zmm3, zmm31, zmm1
    vaddps       zmm2, zmm1, zmm2
    vdivps       zmm3, zmm3, zmm2              ; wgt*tf/(tf+norm)
    vpslld       zmm0, zmm0, 1                 ; acc entries are two dwords
    vxorps       xmm4, xmm4, xmm4
    kmovw        k2, k1
    vgatherdps   zmm4{k2}, [r15+zmm0*4]
    vaddps       zmm4, zmm4, zmm3
    kmovw        k2, k1
    vscatterdps  [r15+zmm0*4]{k2}, zmm4
    vpxord       zmm5, zmm5, zmm5
    kmovw        k2, k1
    vpgatherdd   zmm5{k2}, [r15+4+zmm0*4]
    vpaddd       zmm5, zmm5, zmm26
    kmovw        k2, k1
    vpscatterdd  [r15+4+zmm0*4]{k2}, zmm5
    add          edi, 16
    jmp          .sc
.ret:
    vzeroupper
    add          rsp, FRAME
    pop          r15
    pop          r14
    pop          r13
    pop          r12
    pop          rbp
    pop          rbx
    ret

section .note.GNU-stack noalloc noexec nowrite progbits
