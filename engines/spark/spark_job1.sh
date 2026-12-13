# [SPARK-V1] Muse Spark Open on c3-standard-176: France (low), AIME 2026 I problem 1 with the notes and plain (medium).
# One engine process: the weight files are deleted as they are copied into per-node memory (SPARK_CONSUME=1).
cd /root/w; free -g | head -2
SPARK_NUMA=1 SPARK_CONSUME=1 SPARK_SPEC=4 SPARK_MING=2 SPARK_PROF=1 SPARK_MAXP=12288 ./engine_spark /mnt/w 88 spark_jobs.txt 2>&1
free -g | head -2
