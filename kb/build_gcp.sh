#!/bin/bash
# Build the GCP + language knowledge corpus and upload it to gs://$BUCKET (run on a VM with storage write scope).
BUCKET=${BUCKET:-YOUR_KB_BUCKET}; K=$(cd "$(dirname "$0")" && pwd); W=/root/kbw; mkdir -p $W/out; cd $W
STEPS=${STEPS:-"1 2 3 4 5"}; on(){ [[ " $STEPS " == *" $1 "* ]]; }
up(){ gcloud storage cp "$1" gs://$BUCKET/$2 >/dev/null 2>&1 && echo "uploaded $2"; }
export DEBIAN_FRONTEND=noninteractive; apt-get update -qq; apt-get install -y -qq git python3 curl bzip2 apt-transport-https ca-certificates gnupg >/dev/null
# 1. every REST API (Discovery)
on 1 && python3 $K/norm_discovery.py out/gcp_discovery.jsonl.gz && up out/gcp_discovery.jsonl.gz gcp/
# 2. Python docs (text build)
on 2 && curl -sL https://docs.python.org/3.13/archives/python-3.13-docs-text.tar.bz2 | tar xj && python3 $K/norm_files.py python-3.13-docs-text python/docs https://docs.python.org/3.13/ out/python_docs.jsonl.gz .txt && up out/python_docs.jsonl.gz lang/
on 3 && for _ in 1; do
# 3. repos: API definitions, samples, Terraform provider docs, architecture/reference repos
clone(){ [ -d "$2" ] || git clone -q --depth 1 "https://github.com/$1" "$2"; }
for r in googleapis/googleapis GoogleCloudPlatform/python-docs-samples GoogleCloudPlatform/golang-samples GoogleCloudPlatform/nodejs-docs-samples \
         GoogleCloudPlatform/java-docs-samples GoogleCloudPlatform/generative-ai GoogleCloudPlatform/kubernetes-engine-samples GoogleCloudPlatform/cloud-foundation-fabric \
         GoogleCloudPlatform/professional-services GoogleCloudPlatform/terraform-google-examples hashicorp/terraform-provider-google; do
  n=$(echo $r | tr / _); clone $r repos/$n
  case $r in
    googleapis/googleapis) python3 $K/norm_files.py repos/$n/google gcp/protos https://github.com/googleapis/googleapis/blob/master/google/ out/$n.jsonl.gz .proto,.yaml,.md ;;
    hashicorp/terraform-provider-google) python3 $K/norm_files.py repos/$n/website/docs gcp/terraform https://registry.terraform.io/providers/hashicorp/google/latest/docs/ out/$n.jsonl.gz .markdown,.md ;;
    *) python3 $K/norm_files.py repos/$n gcp/samples https://github.com/$r/blob/HEAD/ out/$n.jsonl.gz ;;
  esac; up out/$n.jsonl.gz gcp/repos/
done
done
# 4. full gcloud CLI reference (GA + beta + alpha) from the CLI itself (the image's snap gcloud includes alpha/beta)
if on 4; then
true || curl -s https://packages.cloud.google.com/apt/doc/apt-key.gpg | gpg --dearmor -o /usr/share/keyrings/cloud.google.gpg 2>/dev/null
echo "deb [signed-by=/usr/share/keyrings/cloud.google.gpg] https://packages.cloud.google.com/apt cloud-sdk main" > /etc/apt/sources.list.d/google-cloud-sdk.list
true || apt-get install -y -qq google-cloud-cli >/dev/null 2>&1
G=$(command -v gcloud); rm -rf gcloud_md; mkdir gcloud_md
if $G meta generate-help-docs --markdown-dir=gcloud_md >/dev/null 2>gcloud_md.err && [ "$(ls gcloud_md | wc -l)" -gt 100 ]; then echo "gcloud help docs: $(ls gcloud_md | wc -l) files"
else echo "generate-help-docs failed: $(tail -1 gcloud_md.err)"; fi
python3 $K/norm_files.py gcloud_md gcp/gcloud https://cloud.google.com/sdk/gcloud/reference/ out/gcloud_reference.jsonl.gz .md && up out/gcloud_reference.jsonl.gz gcp/
fi
# 5. docs.cloud.google.com (polite crawl, uploads each 5000-page batch as it completes)
on 5 && python3 $K/crawl.py crawl "bash -c 'python3 $K/norm_html.py \$0 gcp/docs out/docs_\$(basename \$0).jsonl.gz && gcloud storage cp out/docs_\$(basename \$0).jsonl.gz gs://$BUCKET/gcp/docs/ >/dev/null 2>&1 && rm -f \$0/*.html'"
echo BUILD-GCP-DONE
