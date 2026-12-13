#!/bin/bash
# [TP-V1] the reference continuation scored by both engines (teacher forcing): same model => same scores
cd /srv/wave/eng; P="2 105 2364 107 6974 496 565 1292 600 7623 506 1548 529 1076 18060 528 496 10820 236825 236812 236779 236745 236764 1594 625 607 1845 236779 3970 580 236743 236771 236764 236743 236770 236764 236743 236778 236810 236810 532 75276 236825 236812 236779 13740 568 1930 753 8097 508 77372 236784 7720 779 532 2072 506 1594 3938 236761 106 107 105 4368 107 100 45518 107 101  8291 563 506 8688 529 506 5499 1527 1292 1699 506 8143 5213 66217 48745 1107 508 236858 236751 8417 125546 837 175460 1186"; M=/srv/wave/tpimg/mnt/models/gemma-4-31B_q4_0-it.gguf
SCORE_FROM=69 GEMMA_RING=2048 ./engine_31b $M 4 1 0 $P > /srv/wave/out/tps_ref.log 2>&1
for r in 7 6 5 4 3 2 1; do SCORE_FROM=69 GEMMA_RING=2048 GEMMA_TP_RANK=$r GEMMA_TP_HUB=127.0.0.1:5600 CPU0=$((r%4)) ./engine_tp8 /srv/wave/tpimg/smnt/part${r}of8.gguf 1 1 0 $P > /srv/wave/out/tps_r$r.log 2>&1 & done
SCORE_FROM=69 GEMMA_RING=2048 GEMMA_TP_RANK=0 GEMMA_TP_HUB=127.0.0.1:5600 CPU0=0 ./engine_tp8 /srv/wave/tpimg/smnt/part0of8.gguf 1 1 0 $P > /srv/wave/out/tps_r0.log 2>&1
wait; echo DONE >> /srv/wave/out/tps_r0.log
