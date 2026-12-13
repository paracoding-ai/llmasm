# AIME 2026 I problem 15 on gpt-oss-120b (engine_oss): plain prompt, reasoning high, greedy; 23-min think cap, then forced answer; 30-min hard cap
B=gs://YOUR_BUCKET; G=/root/g
lscpu | grep -E "Model name|^CPU\(s\)|NUMA node\(s\)"
( while sleep 50; do gcloud storage cp -q gen.tok $B/ctl/partial.tok; done ) & LP=$!
NODIRECT=1 timeout 2000 python3 $G/run_cap.py $G/engine_oss /mnt/w/gpt-oss-120b-MXFP4.gguf 88 $G/p15_ids.txt 1380 1800 4000 2> eng.err
echo "driver exit $?"; kill $LP
grep -v "^$" eng.err | tail -15
gcloud storage cp -q gen.tok $B/ctl/p15.tok
