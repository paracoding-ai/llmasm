# [G26-BIG-V1] Gemma 26B, AIME 2026 I problem 13 (hard), plain and with the notes, one server per memory node (22 cores),
# thinking budget 28,000 tokens, hard cap 30 minutes for the solve
B=gs://YOUR_BUCKET; cd /root/w
for f in client.py start_gemma.sh aime26i.json notes_math.md membind; do gcloud storage cp -q $B/bin6/$f . ; done; cp membind /root/g/build/membind; chmod +x /root/g/build/*
gcloud storage cp -q $B/bin6/libgomp.so.1 /usr/lib/x86_64-linux-gnu/libgomp.so.1 && ldconfig
THINK_MAX=28000 MAXGEN=31000 bash start_gemma.sh 1 22 2
date -u +%T; timeout 1800 python3 client.py aime26i.json notes_math.md 18400,18401 13 plain,notes 31000; date -u +%T
for i in 0 1; do echo "--- srv$i"; grep -E "^req:" srv$i.log | tail -2 | cut -c1-300; done
pkill -f "gemma/server.py"
