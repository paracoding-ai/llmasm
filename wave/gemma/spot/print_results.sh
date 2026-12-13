#!/bin/bash
# second boot of the island machine: print the results kept on its disk to the serial port, then power off
{ echo "boot 2: results from the first run"; grep -h "RESULT\|all islands\|evolution stopped\|equation leaves\|Error\|Traceback" /work/out/1.log | cut -c1-700
  echo "islands with a Traceback: $(grep -l Traceback /work/out/*.log 2>/dev/null | wc -l)"; grep -h "ALL DONE" /work/out/*.log | head -1; ls /work/isl | wc -l; tail -3 /work/out/1.log | cut -c1-400; echo PRINTED; } | sed 's/^/WAVE2 /' > /dev/ttyS0
sleep 240; poweroff
