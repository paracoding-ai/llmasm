#!/bin/bash
# after.sh <model name> <command...> : wait until training has saved models/<name>.pt, then run the command
cd /srv/wave; name=$1; shift; until [ -s models/$name.pt ]; do sleep 30; done; sleep 5; exec "$@"
