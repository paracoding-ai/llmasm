#!/bin/bash
# strings.sh : measure each head's pattern on one text, then score another text exactly and with strings carrying all but the
# strongest matches. Log: /srv/wave/out/gemma_strings.log
cd /srv/wave/gemma
{
THREADS=4 ./gemmawave g270.gw learn cal4k.bin patterns.bin | tail -n 2
echo -n "exact: "; THREADS=4 ./gemmawave g270.gw eval val4k.bin | tail -n 1
for k in 32 16 8; do echo -n "strings + $k strongest matches per head: "; THREADS=4 SHARP=$k PAT=patterns.bin ./gemmawave g270.gw eval val4k.bin | tail -n 1; done
echo ALL DONE
} > ../out/gemma_strings.log 2>&1
