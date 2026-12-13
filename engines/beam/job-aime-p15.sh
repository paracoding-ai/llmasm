# AIME 2026 I problem 15 on Beam: plain prompt (no notes), reasoning effort 256, 23-min think cap then forced answer, 30-min hard cap
B=gs://YOUR_BUCKET
gcloud storage cp -q $B/bin4/engine_beam-v16 ./e16 && chmod +x e16 && gcloud storage cp -q $B/bin4/p15_ids.txt ./p15_ids.txt
echo "prompt tokens: $(wc -w < p15_ids.txt)"; md5sum e16
: > p15_out.txt
( while sleep 50; do grep '^T ' p15_out.txt | awk '{printf "%s ",$2}' > p15_part.tok; gcloud storage cp -q p15_part.tok $B/ctl/partial.tok; done ) & LP=$!
T0=$(date +%s)
BEAM_NUMA=1 BEAM_Q8=1 BEAM_ASM=1 BEAM_SPEC=4 BEAM_MING=2 BEAM_MAXP=40000 BEAM_TMAX=1380 BEAM_ANS=2000 timeout 1800 ./e16 /mnt/w 88 38000 $(cat p15_ids.txt) > p15_out.txt 2>&1
echo "engine exit $? wall $(( $(date +%s)-T0 )) s"
kill $LP
grep -E 'prompt|gen |rror|FORCED|closed|Killed' p15_out.txt
grep '^T ' p15_out.txt | awk '{printf "%s ",$2}' > p15.tok; gcloud storage cp -q p15.tok $B/ctl/p15.tok
