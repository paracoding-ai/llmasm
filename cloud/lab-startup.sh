#!/bin/bash
# llmasm lab VM startup: safety stop only. Work is shipped by lab/sync-vm.sh (git) and started explicitly.
# No lab VM outlives 10 hours after boot (cost guard); stop VMs explicitly at the end of a session.
exec >>/var/log/asm-lab.log 2>&1
echo "=== asm-lab boot $(date -u +%FT%TZ)"
shutdown -h +600
