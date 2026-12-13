#!/usr/bin/env bash
# Publish one branch of the GitLab project root/llmasm to GitHub paracoding-ai/llmasm.
# GitLab is the source of truth ; GitHub is publish-only and changes ONLY here.
# The push is fast-forward only: no --force, so a GitHub branch that has diverged makes this
# job fail instead of losing anything. The GitHub token is read from Secret Manager through
# the VM's metadata identity, used as an HTTP header, and never printed.
set -euo pipefail
BRANCH="${1:?branch}"
SHA="${2:?sha}"
MD=http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default
SM=https://secretmanager.googleapis.com/v1/projects/paracoding-fleet-prod/secrets/github-token-default/versions/latest:access
AT=$(curl -fsS -H 'Metadata-Flavor: Google' "$MD/token" | python3 -c 'import sys,json;print(json.load(sys.stdin)["access_token"])')
TOK=$(curl -fsS -H "Authorization: Bearer $AT" "$SM" | python3 -c 'import sys,json,base64;print(base64.b64decode(json.load(sys.stdin)["payload"]["data"]).decode().strip())')
unset AT
HDR=$(printf 'x-access-token:%s' "$TOK" | base64 -w0)
unset TOK
git -c http.extraHeader="Authorization: Basic $HDR" push --porcelain \
  https://github.com/paracoding-ai/llmasm.git "$SHA:refs/heads/$BRANCH" 2>&1 \
  | sed -E 's/Basic [A-Za-z0-9+\/=]+/Basic [redacted]/g'
unset HDR
echo "published $SHA to paracoding-ai/llmasm $BRANCH"
