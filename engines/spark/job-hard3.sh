# [SPARK-V2] Muse Spark, AIME 2026 I problems 12, 14, 15 (hard), one after another in one engine process, reasoning high, no notes. Thinking is closed at 23 minutes if still
# going (SPARK_TMAX), then up to 2,000 tokens of answer: about 30 minutes for the solve. Log copied to ctl/partial.txt every 60 s.
cd /root/w; B=gs://YOUR_BUCKET
gcloud storage cp -q $B/bin7/engine_spark2 $B/bin7/spark_jobs_hard3.txt . && chmod +x engine_spark2
SPARK_NUMA=1 SPARK_CONSUME=1 SPARK_SPEC=4 SPARK_MING=2 SPARK_PROF=1 SPARK_MAXP=24576 SPARK_TMAX=1380 SPARK_ANS=2000 timeout 6000 ./engine_spark2 /mnt/w 88 spark_jobs_hard3.txt > spark.log 2>&1 &
P=$!; while kill -0 $P 2>/dev/null; do sleep 60; (grep -v "^T " spark.log; echo "tokens so far: $(grep -c '^T ' spark.log) at $(date -u +%T)") | gcloud storage cp -q - $B/ctl/partial.txt; done
cat spark.log
