#!/bin/bash
cd /srv/wave/gemma; /opt/wave-venv/bin/python vocab_roots.py g270.gw g270.roots 128 > /srv/wave/out/roots_build.log 2>&1
