#!/bin/bash
# Build the boot-into-the-engine disk image on the box (as root). Output: /srv/wave/os/wave-os.tar.gz (a GCE image source).
# The disk holds: a boot partition (GRUB as one file, the kernel, a tiny start-up archive with busybox + the engine + init)
# and a data partition with the weights and test files. Nothing else: no systemd, no shell logins, no network.
set -e
SRC=/opt/llmasm/repo/wave; W=/srv/wave/os; G=/srv/wave/gemma; rm -rf $W; mkdir -p $W/rd/bin $W/rd/dev $W/rd/proc $W/rd/sys $W/rd/data $W/mnt; cd $W
gcc -O3 -march=native -mamx-tile -mamx-int8 -ffast-math -fopenmp -static -w -o rd/bin/gemmafast $SRC/gemma/gemmafast.c -lm
cp /usr/bin/busybox rd/bin/busybox; cp $SRC/os/init rd/init; chmod +x rd/init
(cd rd && find . | cpio -o -H newc 2>/dev/null | gzip -1 > ../initrd.img)
grub-mkstandalone -O x86_64-efi -o BOOTX64.EFI --modules="part_gpt fat normal linux search search_fs_file serial" "boot/grub/grub.cfg=$SRC/os/grub.cfg" 2>/dev/null
truncate -s 1800M disk.raw; sgdisk -n1:1M:+120M -t1:ef00 -n2:0:0 -t2:8300 disk.raw >/dev/null
LOOP=$(losetup --show -fP disk.raw); udevadm settle; sleep 1; [ -b ${LOOP}p1 ] || partx -a $LOOP; mkfs.vfat -n BOOT ${LOOP}p1 >/dev/null; mkfs.ext4 -q -L data -m 0 ${LOOP}p2
mount ${LOOP}p1 mnt; mkdir -p mnt/EFI/BOOT; cp BOOTX64.EFI mnt/EFI/BOOT/; cp /boot/vmlinuz-$(uname -r) mnt/vmlinuz; cp initrd.img mnt/; umount mnt
mount ${LOOP}p2 mnt; cp $G/g270.gw $G/g270.roots $G/vocab_order.npy $G/prompt.bin $G/val4k.bin mnt/; umount mnt; losetup -d $LOOP
tar --format=oldgnu -Scf - disk.raw | gzip -1 > wave-os.tar.gz; rm disk.raw; chmod -R a+rX $W; ls -la $W | cut -c20-90
