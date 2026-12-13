# Wave model

A small language model whose memory is a bank of ringing strings instead of attention over past words.

- **Every value is a wave bank**: one complex number (amplitude and phase) per channel.
- **Strings** (`Resonators`, `SelectiveResonators` in `code/wavelib.py`): each channel rings at its own rate and fades;
  every incoming word plucks them, and the word also decides how long each string holds on. This is the model's whole
  memory, so the cost of a word does not grow with the length of the text.
- **Words go in as a chord of their letters** (`Chords` in `code/train.py`): each letter's wave is turned by a phase set by
  its position in the word. There is no table of word waves and any spelling can be read.
- **Words come out as three small slot choices** (`Walker`, `code/codes.py`): every word has a three-symbol code built from
  the company it keeps; the model picks one symbol per slot.
- **The engine** (`engine/`) runs a trained model in C, with AVX-512 assembly for the hot loops, and is checked against
  PyTorch word by word. It can also run an ordinary transformer body so the two can be timed the same way.

## Use

```
python3 code/prep_wt103.py train.parquet valid.parquet data 25        # 25 million words of WikiText-103
python3 code/codes.py data 16000 5,5,4 data/codes.json                  # slot codes for 16,000 words
VOCAB=16000 SELECT=1 RICH=1 INNER=96 STEPS=10000 SAVE=m.pt python3 code/train.py data
make -C engine
python3 engine/export.py m.pt m.bin data/codes.json
python3 engine/check.py m.pt m.bin data                                 # engine against PyTorch
engine/waveengine_asm m.bin bench 30000                                 # words per second
engine/waveengine_asm m.bin gen 60 0.7 1 the city was founded in
```

Settings are environment variables; `code/train.py` lists them. `MODEL=xf` trains the transformer used for comparison.

## Results so far (22 Nov 2026)

WikiText-103, 25 million words, 16,000-word vocabulary, 10,000 steps, timed on one core in the same engine.
"Choices per word" is perplexity; lower is better.

| Model | Learned numbers | Words per second | Choices per word |
|---|---|---|---|
| Transformer, 128 wide | 518K | about 14,000 | 136 |
| Wave, 96 channels | 544K | about 13,500 | 142 |
| Wave, 64 channels | 320K | about 39,000 | 153 |
| Transformer, 96 wide | 301K | about 32,000 | 155 |
| Transformer, 64 wide | 142K | about 60,000 | 192 |

The transformer is given the cheapest possible context handling (a 64-word window that restarts when full).

Tried and not kept as defaults (all still selectable):
- Fourier mixing in place of the dense matrices (`FOURIER=1`, plain or `BFLY=1` learned butterfly). 15 to 180 times faster
  per mixing step than a dense matrix, but worse quality at equal speed.
- Lean layer (`BINDKIND=diag CKIND=diag GRANK=16`): four matrices per layer instead of ten. About equal to a smaller dense model.
- Binding by convolution (`BINDKIND=conv`), a wide string bank (`BANK=n`), phase-match recall (`RECALL=1`): no gain.

About 97% of the engine's time is matrix multiplies; the strings themselves cost under 2%.
