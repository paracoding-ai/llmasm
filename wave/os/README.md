# Booting straight into the engine

A disk image whose only job is to run gemmafast. The kernel starts `init` (a 25-line script); `init` starts the engine.
There is no systemd, no login, no network and no other process. Stage 1 of three: it still uses the Linux kernel
(for the disk, the cores and memory), but nothing of the Linux system around it.

- `build_image.sh` builds the image on the box: a boot partition (GRUB as one file, the kernel, a 1.9 MB start-up
  archive holding busybox, the engine built as one static file, and `init`) and a data partition with the weights.
- `init` mounts the weights, runs the engine, prints to the serial port and powers the machine off.

First boot (24 Nov, Spot c4-standard-4 in the test project, no public address, deleted afterwards):
`init` reached 1.7 s after the kernel started; first token written at 8.4 s (most of that is reading 1.07 GB of weights
from disk). Speeds were in the same range as on the box and varied between runs in the same way, so the variation
comes from the host, not from Linux services. Numbers: `results/first_boot.txt`.
