#!/bin/bash
# Build the benchmark/problem-set corpus and upload it to gs://$BUCKET/problems/ (run on a VM with storage write scope).
BUCKET=${BUCKET:-YOUR_KB_BUCKET}; K=$(cd "$(dirname "$0")" && pwd); W=/root/kbw; mkdir -p $W/bench; cd $W
[ -x /root/benv/bin/python ] || { apt-get install -y -qq python3-venv git >/dev/null 2>&1; python3 -m venv /root/benv; /root/benv/bin/pip -q install "datasets<4" >/dev/null 2>&1; }
/root/benv/bin/python $K/build_bench.py $W/bench $ONLY
[ -n "$ONLY" ] && { gcloud storage cp $W/bench/*.jsonl.gz gs://$BUCKET/problems/ >/dev/null 2>&1; echo BENCH-DONE; exit 0; }
# exercise + algorithm repos with reference solutions (permissive licences)
clone(){ [ -d "$2" ] || git clone -q --depth 1 "https://github.com/$1" "$2"; }
for r in exercism/c exercism/python exercism/go exercism/rust exercism/bash exercism/x86-64-assembly exercism/cpp TheAlgorithms/C TheAlgorithms/Python TheAlgorithms/C-Plus-Plus TheAlgorithms/Go TheAlgorithms/Rust danluu/post-mortems openstax/osbooks-university-physics-bundle openstax/osbooks-introductory-statistics-bundle openstax/osbooks-calculus-bundle openstax/osbooks-college-algebra-bundle; do
  n=$(echo $r | tr '/A-Z' '_a-z'); clone $r rp_$n && python3 $K/norm_files.py rp_$n bench/repo_$n https://github.com/$r/blob/HEAD/ $W/bench/bench_repo_$n.jsonl.gz .md,.c,.h,.py,.go,.rs,.sh,.asm,.cpp,.hpp,.bats,.toml,.cnxml; done
gcloud storage cp $W/bench/*.jsonl.gz gs://$BUCKET/problems/ >/dev/null 2>&1 && echo "uploaded $(ls $W/bench/*.jsonl.gz | wc -l) files"; echo BENCH-DONE
