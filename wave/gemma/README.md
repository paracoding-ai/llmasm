# Gemma 3 (270M) run as waves

The model's own weights, unchanged and untrained. Only the way they are run is different.

- `gemmawave.c` is the exact reference. Keys are stored as banks of oscillators and attention is a phase match.
  It agrees with PyTorch to 6e-5 nats per token.
- `gemmafast.c` is the fast engine, same wave form, built for an ordinary Intel processor.

## Results (box: 2 physical cores, Xeon Platinum 8581C, no GPU; 23 Nov)

Quality is "choices per token" on 4,095 tokens of unseen Wikipedia text (lower is better).

| Engine | Choices per token | Tokens per second |
|---|---|---|
| PyTorch / exact wave engine, 32-bit floats | 11.29 | 25 to 32 |
| gemmafast, 1 stream | 11.34 | 118 (127 when writing text) |
| gemmafast, 16 streams, short context | same answers | 1,300 to 1,440 in total |
| gemmafast, 16 streams, 4,095 tokens of context | 11.30 | 1,026 in total |
| gemmafast, 64 streams, short context | same answers | 2,330 in total |
| gemmafast, 64 streams, 4,095 tokens of context | 11.30 | 1,566 in total |

### Hot set (24 Nov): score only the commonest words

`HOT=65536 ORDER=vocab_order.npy` scores the 65,536 words that are commonest in 40.5M tokens of WikiText-103 training text
(a quarter of Gemma's 262,144). On unseen WikiText: 11.41 choices per token (all words: 11.34); the true next word was
outside the set 0.24% of the time. Words outside the set cannot be written, so this is for text like the ranking text.

| gemmafast, 2 threads | All words | Hot set of 65,536 |
|---|---|---|
| 1 stream, scoring, 4,095 tokens of context | 111 tokens/s | 256 tokens/s |
| 1 stream, writing | 127 | 294 |
| 16 streams, writing, in total | 1,533 | 2,940 |
| 64 streams, writing, in total | 2,875 | 4,027 |

### Roots (24 Nov): the whole vocabulary from one-byte codes

`ROOTS=g270.roots` (written once by `vocab_roots.py`). Every word's row is also held as 128 one-byte codes, each naming one
of 256 shared root patterns for five of its numbers. A word's coarse score is 128 table look-ups, 64 words per instruction,
reading 34 MB and not 168 MB; the best 256 words are then scored exactly from their full rows. No word is excluded.

- Same first choice as scoring every word: 99.83% of 4,095 tokens (100.00% with the best 1,024 checked).
- Writing, 1 stream, 2 threads: 336 tokens/s (all words: 126); after a 3,000-token prompt 257 (all words: 90).
  The 200 and 500 tokens written were identical to those written when scoring every word.
- For one or a few streams only: the look-ups are repeated per stream (16 streams: 871 in total, against 1,533 for the
  matrix unit over all words and 2,940 for the hot set).

## What makes it fast

1. Weights are bytes, one scale per row. Rounding the weights to bytes costs nothing measurable.
   The loss people see with 8-bit comes from rounding the numbers going in, so those are held to 16 bits
   as a high byte and a low byte. Each weight row is still read once.
2. Stored key waves and stored values are bytes too.
3. The processor's matrix unit (AMX) multiplies 16 weight rows into 16 streams of text in one instruction.
   The cost of a pass is mostly pulling the weights through memory; with 16 streams that is paid once.
4. Attention uses the matrix unit as well: all heads are matched against 16 stored words per instruction,
   and 64 stored words are mixed into every head's output per instruction.
5. Large memory pages.

## Measured and ruled out

- Fewer than 8 bits per weight: 6-bit +11%, 5-bit +33%, 4-bit several times worse, also with a scale per
  16, 32 or 64 weights and with clipped scales.
- Screening the vocabulary (262,144 words, the largest single cost for one stream): scoring on part of each row,
  on fewer bits, or in a basis fitted to the final states. The true top word falls hundreds to thousands of
  places down the coarse ranking, so no cheap first pass is safe (`vs_test*.py`).
- Strings for the attention background (`gemmawave.c`, SHARP=32): +3.5% and no speed gain once keys are bytes.
- Mixing only the words above a share threshold (THETA): a small gain for a small loss; off by default.

## Run

    gcc -O3 -march=native -mamx-tile -mamx-int8 -ffast-math -fopenmp -w -o gemmafast gemmafast.c -lm
    python3 gw_export.py ...                      # model folder -> g270.gw (see the file)
    THREADS=2 ./gemmafast g270.gw eval val4k.bin
    THREADS=2 STREAMS=16 ./gemmafast g270.gw eval val4k.bin
    python3 gw_prompt.py g270 prompt.bin "The history of the steam engine begins"
    THREADS=2 STREAMS=16 TEMP=0.7 ./gemmafast g270.gw gen prompt.bin 200 out.bin
    python3 gw_decode.py g270 prompt.bin out.bin

Two threads (one per physical core) is the fastest setting on this box. STREAMS can be 1, 2, 4, 8, 16, 32, 48 or 64;
more than 16 needs the matrix unit. At long context with many streams the stored key waves and values become the
largest cost (they are read in full for every stream), which is the next thing to cut.
