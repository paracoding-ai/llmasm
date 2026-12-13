#!/bin/bash
# One-time setup for training the wave model on a machine: a Python environment with PyTorch (CPU build), an unprivileged
# user to run it as, and a work folder. Safe to run again.
set -euo pipefail
id wave >/dev/null 2>&1 || useradd --system --create-home --home-dir /srv/wave --shell /bin/bash wave
mkdir -p /srv/wave && chown wave:wave /srv/wave
[ -x /opt/wave-venv/bin/python3 ] || python3 -m venv /opt/wave-venv
/opt/wave-venv/bin/pip install -q --upgrade pip
/opt/wave-venv/bin/pip install -q torch --index-url https://download.pytorch.org/whl/cpu
/opt/wave-venv/bin/pip install -q numpy pyarrow
/opt/wave-venv/bin/python3 -c "import torch, pyarrow; print('torch', torch.__version__, 'threads', torch.get_num_threads())"
