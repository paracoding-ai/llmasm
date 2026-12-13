#!/bin/bash
# Build the reference racks (Stack Exchange, fix commits, OSV advisories, man pages, cookbooks) and upload to gs://$BUCKET/refs/.
# STEPS selects parts: se so fixes osv man books (default all). Run on a VM with storage write scope.
BUCKET=${BUCKET:-YOUR_KB_BUCKET}; K=$(cd "$(dirname "$0")" && pwd); W=/root/kbw/refs; mkdir -p $W/out; cd $W
STEPS=${STEPS:-"osv man books se fixes so"}; on(){ [[ " $STEPS " == *" $1 "* ]]; }
up(){ gcloud storage cp $W/out/$1 gs://$BUCKET/refs/ >/dev/null 2>&1 && echo "uploaded $1"; }
export DEBIAN_FRONTEND=noninteractive; apt-get install -y -qq p7zip-full man-db git unzip curl python3-venv >/dev/null 2>&1
clone(){ [ -d "$2" ] || git clone -q ${3:---depth 1} "https://github.com/$1" "$2"; }
if on osv; then for e in PyPI Go npm crates.io Maven Linux OSS-Fuzz GIT; do   # (distro bulletins left out: terse, no fix knowledge)
  curl -sfL -o osv_$e.zip "https://osv-vulnerabilities.storage.googleapis.com/$e/all.zip" && python3 $K/build_refs.py osv osv_$e.zip $e out/osv_$e.jsonl.gz && up osv_$e.jsonl.gz; rm -f osv_$e.zip; done; fi
if on man; then [ -d man-pages ] || git clone -q --depth 1 https://git.kernel.org/pub/scm/docs/man-pages/man-pages.git; python3 $K/build_refs.py man man-pages out/man_linux.jsonl.gz && up man_linux.jsonl.gz; fi
if on books; then for r in rust-lang-nursery/rust-cookbook mmcgrana/gobyexample concurrencykit/ck crossbeam-rs/crossbeam urcu/userspace-rcu paulmckrcu/perfbook google/styleguide isocpp/CppCoreGuidelines brendangregg/perf-tools GoogleCloudPlatform/professional-services; do
  n=$(echo $r | tr '/A-Z' '_a-z'); clone $r bk_$n && python3 $K/norm_files.py bk_$n books/$n https://github.com/$r/blob/HEAD/ out/books_$n.jsonl.gz .md,.rst,.txt,.c,.h,.rs,.go,.py,.sh,.tex,.cpp && up books_$n.jsonl.gz; done; fi
if on se; then for s in unix.stackexchange.com serverfault.com security.stackexchange.com dba.stackexchange.com codereview.stackexchange.com superuser.com devops.stackexchange.com softwareengineering.stackexchange.com cs.stackexchange.com; do
  mkdir -p se_$s; ( cd se_$s; curl -sfL -o d.7z "https://archive.org/download/stackexchange/$s.7z" && 7z e -y d.7z Posts.xml >/dev/null && python3 $K/build_refs.py se $s ../out/se_$s.jsonl.gz ); up se_$s.jsonl.gz; rm -rf se_$s; done; fi
if on fixes; then
  fx(){ n=$2; [ -d fx_$n ] || git clone -q --shallow-since=${4:-2023-01-01} "$1" fx_$n; python3 $K/build_refs.py fixes fx_$n $n "$3" out/fixes_$n.jsonl.gz ${4:-2023-01-01} && up fixes_$n.jsonl.gz; rm -rf fx_$n; }
  fx https://github.com/postgres/postgres postgres https://github.com/postgres/postgres 2021-01-01
  fx https://github.com/bminor/glibc glibc https://github.com/bminor/glibc 2020-01-01
  fx https://github.com/kubernetes/kubernetes kubernetes https://github.com/kubernetes/kubernetes 2023-01-01
  fx https://github.com/hashicorp/terraform-provider-google tf_google https://github.com/hashicorp/terraform-provider-google 2023-01-01
  fx https://github.com/googleapis/google-cloud-go gcloud_go https://github.com/googleapis/google-cloud-go 2023-01-01
  fx https://github.com/googleapis/google-cloud-python gcloud_python https://github.com/googleapis/google-cloud-python 2023-01-01
  fx https://github.com/torvalds/linux linux https://github.com/torvalds/linux 2025-01-01
fi
if on so; then [ -x /root/benv/bin/python ] || { python3 -m venv /root/benv; /root/benv/bin/pip -q install "datasets<4" >/dev/null 2>&1; }; /root/benv/bin/python $K/build_refs.py so out/se_stackoverflow.jsonl.gz && up se_stackoverflow.jsonl.gz; fi
echo REFS-DONE
