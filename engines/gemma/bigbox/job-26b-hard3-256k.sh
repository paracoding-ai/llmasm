# [G26-BIG-V1] Gemma 26B, AIME 2026 I problems 12, 14, 15 (hard), plain, one server per memory node (22 cores) each,
# all three at once, 256K context (the model maximum): thinking budget 240,000 tokens, hard cap 30 minutes
B=gs://YOUR_BUCKET; cd /root/w
for f in client.py start_gemma.sh aime26i.json notes_math.md membind; do gcloud storage cp -q $B/bin6/$f . ; done; cp membind /root/g/build/membind; chmod +x /root/g/build/*
gcloud storage cp -q $B/bin6/libgomp.so.1 /usr/lib/x86_64-linux-gnu/libgomp.so.1 && ldconfig
gcloud storage cp -q $B/bin6/engine_gemma26_256k /root/g/build/ && chmod +x /root/g/build/engine_gemma26_256k
export GEMMA_CTX=262144; ENGINE=engine_gemma26_256k THINK_MAX=240000 MAXGEN=255000 bash start_gemma.sh 1 22 3
date -u +%T; timeout 1800 python3 client.py aime26i.json notes_math.md 18400,18401,18402 12,14,15 plain 255000; date -u +%T
for i in 0 1 2; do echo "--- srv$i"; grep -E "^req:" srv$i.log | tail -1 | cut -c1-300; done
pkill -f "gemma/server.py"
