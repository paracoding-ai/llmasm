#!/bin/bash
# Build the boot-into-the-27B-shape-test image on the box (as root). Output: /srv/wave/osb/wave-bench.tar.gz
set -e
SRC=/opt/llmasm/repo/wave; W=/srv/wave/osb; rm -rf $W; mkdir -p $W/rd/bin $W/rd/dev $W/rd/proc $W/rd/sys $W/mnt; cd $W
gcc -O3 -march=native -mamx-tile -mamx-int8 -fopenmp -static -w -o rd/bin/bench_big $SRC/os/bench_big.c
cp /usr/bin/busybox rd/bin/busybox; cp $SRC/os/init_bench rd/init; chmod +x rd/init
(cd rd && find . | cpio -o -H newc 2>/dev/null | gzip -1 > ../initrd.img)
grub-mkstandalone -O x86_64-efi -o BOOTX64.EFI --modules="part_gpt fat normal linux search search_fs_file serial" "boot/grub/grub.cfg=$SRC/os/grub.cfg" 2>/dev/null
truncate -s 200M disk.raw; sgdisk -n1:1M:0 -t1:ef00 disk.raw >/dev/null
LOOP=$(losetup --show -fP disk.raw); udevadm settle; sleep 1; [ -b ${LOOP}p1 ] || partx -a $LOOP; mkfs.vfat -n BOOT ${LOOP}p1 >/dev/null
mount ${LOOP}p1 mnt; mkdir -p mnt/EFI/BOOT; cp BOOTX64.EFI mnt/EFI/BOOT/; cp /boot/vmlinuz-$(uname -r) mnt/vmlinuz; cp initrd.img mnt/; umount mnt; losetup -d $LOOP
tar --format=oldgnu -Scf - disk.raw | gzip -1 > wave-bench.tar.gz; rm disk.raw; chmod -R a+rX $W; ls -la $W/wave-bench.tar.gz | cut -c20-90
