# [G26-BIG-V1] Gemma 26B: A) 4 servers x 22 cores (problems 1-2, plain + notes), B) 8 servers x 11 cores (problems 1-4, plain + notes)
B=gs://YOUR_BUCKET; cd /root/w
for f in client.py start_gemma.sh aime26i.json notes_math.md membind; do gcloud storage cp -q $B/bin6/$f . ; done; cp membind /root/g/build/membind; chmod +x /root/g/build/*
gcloud storage cp -q $B/bin6/libgomp.so.1 /usr/lib/x86_64-linux-gnu/libgomp.so.1 && ldconfig && /root/g/build/oss_tok /mnt/w/gemma-4-26B_q4_0-it.gguf < /dev/null 2>&1 | head -1
echo "=== A: 4 servers x 22 threads"; bash start_gemma.sh 1 22
python3 client.py aime26i.json notes_math.md 18400,18401,18402,18403 1,2 plain,notes 12000
for i in 0 1; do echo "--- srv$i"; grep -vE "^\s*$" srv$i.log | tail -3 | cut -c1-260; done
echo "=== B: 8 servers x 11 threads"; bash start_gemma.sh 2 11
python3 client.py aime26i.json notes_math.md 18400,18401,18402,18403,18404,18405,18406,18407 1,2,3,4 plain,notes 12000
for i in 0 4; do echo "--- srv$i"; grep -vE "^\s*$" srv$i.log | tail -3 | cut -c1-260; done
pkill -f "gemma/server.py"; free -g | head -2
