# [G26-BIG-V1] Gemma 4 31B (dense) on c3-standard-176: A) 4 servers, one per memory node (22 cores each), AIME 2026 I
# problems 1-2 without and with the notes; B) one server on all 88 cores, memory interleaved, problem 1 with the notes
B=gs://YOUR_BUCKET; cd /root/w; pkill -f "gemma/server.py"; sleep 3
rm -f /mnt/w/gemma-4-26B_q4_0-it.gguf; gcloud storage cp -q "$B/gemma31/*" /mnt/w/; ls -la /mnt/w
gcloud storage cp -q $B/bin6/g31bin.tgz . && tar xzf g31bin.tgz -C /root/g && chmod +x /root/g/build/*
export ENGINE=engine_gemma MODEL=gemma-4-31B_q4_0-it.gguf DRAFT=mtp-gemma-4-31B-it-Q4_0.gguf THINK_MAX=4000
echo "=== A: 31B, 4 servers x 22 threads"; bash start_gemma.sh 1 22
python3 client.py aime26i.json notes_math.md 18400,18401,18402,18403 1,2 plain,notes 6000
for i in 0 1; do echo "--- srv$i"; grep -vE "^\s*$" srv$i.log | tail -3 | cut -c1-260; done
echo "=== B: 31B, 1 server x 88 threads, memory interleaved"; MEMPOL=i bash start_gemma.sh 1 88 1
python3 client.py aime26i.json notes_math.md 18400 1 notes 6000
grep -vE "^\s*$" srv0.log | tail -3 | cut -c1-260
pkill -f "gemma/server.py"
