# Builds the wave engine twice: with the hand-written AVX-512 kernels (waveengine_asm) and in plain C (waveengine_c).
CFLAGS = -O3 -march=native -ffast-math -w
all: waveengine_asm waveengine_c
%.o: %.asm
	nasm -f elf64 $< -o $@
waveengine_asm: waveengine.c fourier.h butterfly.h qlin.h cmatvec2.o fourier.o butterfly.o qdot.o
	gcc $(CFLAGS) -DUSE_ASM -o $@ waveengine.c cmatvec2.o fourier.o butterfly.o qdot.o -lm
waveengine_c: waveengine.c fourier.h butterfly.h qlin.h
	gcc $(CFLAGS) -o $@ waveengine.c -lm
clean:
	rm -f *.o waveengine_asm waveengine_c
