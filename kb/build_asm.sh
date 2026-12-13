#!/bin/bash
# Assembly rack: hand-tuned x86-64 / AVX-512 / AMX code and assembler documentation from permissively licensed projects, plus our
# own kernels. Uploads to gs://$BUCKET/refs/ as sources asm/<project>.  Run on a VM with storage write scope.
BUCKET=${BUCKET:-YOUR_KB_BUCKET}; K=$(cd "$(dirname "$0")" && pwd); W=/root/kbw/asm; mkdir -p $W/out; cd $W
EXT=.asm,.S,.s,.inc,.md,.txt,.rst,.src,.c,.h,.pl
rack(){ # repo  name  subdirs...
  r=$1; n=$2; shift 2; [ -d rp_$n ] || git clone -q --depth 1 "https://github.com/$r" rp_$n || return
  rm -rf sel_$n; mkdir sel_$n; for d in "$@"; do [ -e rp_$n/$d ] && mkdir -p sel_$n/$(dirname $d) && cp -r rp_$n/$d sel_$n/$d; done
  python3 $K/norm_files.py sel_$n asm/$n https://github.com/$r/blob/HEAD/ out/asm_$n.jsonl.gz $EXT && gcloud storage cp out/asm_$n.jsonl.gz gs://$BUCKET/refs/ >/dev/null 2>&1 && echo "uploaded asm_$n"; rm -rf rp_$n sel_$n; }
rack netwide-assembler/nasm nasm doc
rack videolan/dav1d dav1d src/x86 src/ext/x86
rack OpenMathLib/OpenBLAS openblas kernel/x86_64
rack flame/blis blis kernels/skx kernels/zen4 kernels/haswell docs
rack intel/isa-l isal crc erasure_code igzip mem raid
rack intel/intel-ipsec-mb ipsec_mb lib/avx512_t1 lib/avx512_t2 lib/include
rack bminor/glibc glibc_x86 sysdeps/x86_64/multiarch sysdeps/x86_64/fpu
rack FFmpeg/FFmpeg ffmpeg_x86 libavutil/x86 libswscale/x86 libavcodec/x86/h264_idct.asm libavcodec/x86/hevc_mc.asm doc/optimization.txt
rack google/highway highway hwy/ops g3doc
rack simdjson/simdjson simdjson src/icelake src/haswell doc
rack torvalds/linux linux_x86 arch/x86/lib arch/x86/crypto Documentation/arch/x86
rack openssl/openssl openssl_asm crypto/aes/asm crypto/modes/asm crypto/sha/asm crypto/bn/asm
rack llvm/llvm-project llvm_x86 llvm/docs/CommandGuide/llvm-mca.rst llvm/lib/Target/X86/X86ScheduleSapphireRapids.td compiler-rt/lib/builtins/x86_64
# our own engine: the kernels and the engine source are the house style
python3 $K/norm_files.py $K/.. asm/llmasm https://github.com/paracoding-ai/llmasm/blob/master/ out/asm_llmasm.jsonl.gz .asm,.c,.md && gcloud storage cp out/asm_llmasm.jsonl.gz gs://$BUCKET/refs/ >/dev/null 2>&1 && echo "uploaded asm_llmasm"
echo ASM-DONE
