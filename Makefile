# llmasm: build the assembly kernels, the engines and the microbenchmarks.
# Needs nasm and gcc 13 or newer on an x86-64 Linux box. The engines need AVX-512 (VNNI, VBMI, BF16);
# everything marked AMX needs a Sapphire Rapids or newer Xeon. Output goes to build/.
#
#   make            kernels + engines + microbenchmarks that this CPU can run
#   make kernels    assemble kernels/*.asm only (works on any x86-64 box with nasm)
#   make tok LLAMA=/path/to/llama.cpp     tokenizer helper for the gpt-oss engine (links libllama, vocabulary only)
#   make -C wave/engine                   the wave model's engine

B      := build
CC     := gcc
OPT    := -O3 -march=native -w
AMXF   := -mamx-tile -mamx-int8 -mamx-bf16 -mavx512bf16
LIBS   := -lpthread -lm
KERN   := q4k q6k rd gemma mx4 amx gen kbkern q4kdec
HAVE_AMX := $(shell grep -q amx_tile /proc/cpuinfo 2>/dev/null && echo 1)

ENG_ANY := $(B)/engine_llama8b $(B)/bw $(B)/hotcache $(B)/q4kbench $(B)/wbench $(B)/libkbkern.so
ENG_AMX := $(B)/engine_llama8b_amx $(B)/engine_nemotron $(B)/engine_gemma $(B)/engine_gemma26 $(B)/engine_gemma26_128k \
           $(B)/engine_e2b $(B)/engine_oss $(B)/engine_oss20 $(B)/amx $(B)/engine_beam $(B)/engine_glimmer \
           $(B)/engine_spark $(B)/engine_ergo

all: kernels $(ENG_ANY) $(if $(HAVE_AMX),$(ENG_AMX),noamx)
noamx:
	@echo "this CPU has no AMX: skipped $(notdir $(ENG_AMX))"
kernels: $(KERN:%=$(B)/%.o)
$(B):
	mkdir -p $(B)
$(B)/%.o: kernels/%.asm | $(B)
	nasm -f elf64 $< -o $@

# --- the first engine: DeepSeek-R1-Distill-Llama-8B, GGUF Q4_K_M read unchanged -------------------------------
$(B)/engine_llama8b: engines/llama8b/engine.c $(B)/q4k.o $(B)/q6k.o
	$(CC) $(OPT) $^ -o $@ $(LIBS)
$(B)/amxi8.o: bench/amx/amxi8.c | $(B)
	$(CC) $(OPT) -mamx-tile -mamx-int8 -c $< -o $@
$(B)/amxq4k.o: bench/amx/amxq4k.c | $(B)
	$(CC) $(OPT) -mamx-tile -mamx-int8 -c $< -o $@
$(B)/engine_llama8b_amx: engines/llama8b/engine1.c $(B)/q4k.o $(B)/q6k.o $(B)/amxi8.o $(B)/amxq4k.o $(B)/q4kdec.o
	$(CC) $(OPT) $^ -o $@ $(LIBS)

# --- Nemotron 3.5 Super 120B (engine2) ---------------------------------------------------------------------------
$(B)/engine_nemotron: engines/nemotron/engine2.c $(B)/q4k.o $(B)/q6k.o
	$(CC) $(OPT) $(AMXF) $^ -o $@ $(LIBS)

# --- Gemma 4: 31B dense, 26B A4B mixture of experts (-DG26), E2B (-DE2B) -------------------------------------------
GEMMA_DEPS := engines/gemma/engine_gemma.c $(B)/q4k.o $(B)/q6k.o $(B)/gemma.o
$(B)/engine_gemma: $(GEMMA_DEPS)
	$(CC) $(OPT) $^ -o $@ $(LIBS)
$(B)/engine_gemma26: $(GEMMA_DEPS)
	$(CC) $(OPT) $(AMXF) -DG26 $^ -o $@ $(LIBS)
$(B)/engine_gemma26_128k: $(GEMMA_DEPS)
	$(CC) $(OPT) $(AMXF) -DG26 -DMAXP=131072 $^ -o $@ $(LIBS)
$(B)/engine_e2b: $(GEMMA_DEPS)
	$(CC) $(OPT) $(AMXF) -DE2B $^ -o $@ $(LIBS)

# --- gpt-oss-120b and gpt-oss-20b (MXFP4) ---------------------------------------------------------------------------
OSS_DEPS := engines/gpt-oss/engine_oss.c $(B)/mx4.o $(B)/gen.o $(B)/amx.o
$(B)/engine_oss: $(OSS_DEPS)
	$(CC) $(OPT) $(AMXF) $^ -o $@ $(LIBS)
$(B)/engine_oss20: $(OSS_DEPS)
	$(CC) $(OPT) $(AMXF) -DNL=24 -DNE=32 $^ -o $@ $(LIBS)
tok: | $(B)
	g++ -O2 -w engines/gpt-oss/tok.cpp -I$(LLAMA)/include -I$(LLAMA)/ggml/include -L$(LLAMA)/build/bin \
	    -lllama -lggml -lggml-base -Wl,-rpath,$(LLAMA)/build/bin -o $(B)/oss_tok

# --- the very large models (built for a many-socket Sapphire Rapids box) -----------------------------------------
$(B)/engine_beam: engines/beam/engine_beam.c engines/beam/kernels.S | $(B)
	$(CC) -O3 -march=sapphirerapids -fno-strict-aliasing -pthread -w -o $@ $^ -lm
$(B)/engine_glimmer: engines/glimmer/engine_glimmer.c engines/beam/kernels.S | $(B)
	$(CC) -O3 -march=sapphirerapids -w -o $@ $^ $(LIBS)
$(B)/engine_spark: engines/spark/engine_spark.c | $(B)
	$(CC) -O3 -march=sapphirerapids -w -o $@ $^ $(LIBS)
$(B)/engine_ergo: engines/ergo/engine_ergo.c | $(B)
	$(CC) -O3 -march=sapphirerapids -w -o $@ $^ $(LIBS)

# --- microbenchmarks ------------------------------------------------------------------------------------------------
$(B)/bw: bench/bw.c $(B)/rd.o
	$(CC) -O2 -march=native $^ -o $@ -lpthread
$(B)/hotcache: bench/hotcache.c $(B)/rd.o
	$(CC) -O2 -march=native $^ -o $@ -lpthread
$(B)/q4kbench: bench/q4kbench.c $(B)/q4k.o
	$(CC) -O2 -march=native $^ -o $@ $(LIBS)
$(B)/wbench: bench/wbench.c $(B)/q4k.o $(B)/q6k.o
	$(CC) -O2 -march=native $^ -o $@ $(LIBS)
$(B)/amx: bench/amx.c | $(B)
	$(CC) -O2 -march=native -fopenmp -mamx-tile -mamx-int8 $^ -o $@ -lpthread

# --- knowledge-pack search kernels (assembly; C reference and test in kb/ref) ---------------------------------------
$(B)/libkbkern.so: $(B)/kbkern.o
	$(CC) -shared $< -o $@

clean:
	rm -rf $(B)
.PHONY: all kernels tok clean noamx
