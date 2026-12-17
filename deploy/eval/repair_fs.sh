#!/usr/bin/env bash
# Check, or with --repair fix in place, the ext4 file systems inside a qcow2 image, without booting it.
#
#   sudo deploy/eval/repair_fs.sh --repair <image.qcow2>    # e2fsck -fy, then a read-only pass that must be clean
#   sudo deploy/eval/repair_fs.sh <image.qcow2>             # the read-only pass alone (the image is attached read-only)
#
# Why: the public OSWorld base image (Ubuntu.qcow2) carries one damaged inode. Its checksum is wrong; the file is a
# translation of VS Code that no task needs. But the guest's /etc/fstab says errors=remount-ro, so the first program that
# touches this inode (a find, an indexer) turns the root file system read-only, the console can no longer write its export,
# and the episode is lost. Every image built from that base inherits it; the images of v1 and v2 have it. Repair the base
# before a build (IMAGE.md), or an image that is already built.
#
# Needs root (the image is attached as a block device, /dev/nbdN), the nbd kernel module, qemu-utils, e2fsprogs and
# util-linux. Nothing else may use the image meanwhile.
#
# Exit status: 0 clean, or repaired and then clean; 1 errors found or left; 2 bad usage or something is missing.
set -euo pipefail

usage() { sed -n '2,/^set -euo/p' "$0" | sed 's/^# \{0,1\}//' | head -n -1; }
die() { echo "repair_fs: $*" >&2; exit 2; }

REPAIR=0; IMG=""
while [ $# -gt 0 ]; do
  case "$1" in
    --repair) REPAIR=1;;
    -h|--help) usage; exit 0;;
    -*) die "unknown argument: $1 (see --help)";;
    *) [ -z "$IMG" ] || die "one image at a time"; IMG=$1;;
  esac
  shift
done
[ -n "$IMG" ] || die "no image given (see --help)"
[ -f "$IMG" ] || die "no such image: $IMG"
for tool in qemu-img qemu-nbd e2fsck blkid lsblk partx modprobe; do
  command -v "$tool" >/dev/null 2>&1 || die "$tool is not installed"
done
[ "$(id -u)" = 0 ] || die "needs root: the image is attached as a block device"
INFO=$(qemu-img info "$IMG") || die "qemu-img cannot read the image (is something using it?)"
case "$INFO" in *"file format: qcow2"*) ;; *) die "not a qcow2 image";; esac
case "$INFO" in *"backing file"*) die "the image has a backing file: repair the image it is based on";; esac

[ -d /sys/module/nbd ] || modprobe nbd max_part=16 || die "the kernel has no nbd module"
DEV=""
for s in /sys/block/nbd*; do
  if [ ! -e "$s/pid" ]; then DEV=/dev/${s##*/}; break; fi
done
[ -n "$DEV" ] || die "no free /dev/nbd device"

detach() {
  qemu-nbd --disconnect "$DEV" >/dev/null 2>&1 || true
  # the server keeps the image locked until everything is written: leave only when the image can be opened again
  for _ in $(seq 1 600); do
    if qemu-img info "$IMG" >/dev/null 2>&1; then return 0; fi
    sleep 0.2
  done
  echo "repair_fs: the image is still locked after 2 min" >&2
}
trap detach EXIT
ARGS=(--connect="$DEV" --format=qcow2)
[ "$REPAIR" = 1 ] || ARGS+=(--read-only)
qemu-nbd "${ARGS[@]}" "$IMG"
for _ in $(seq 1 50); do                                   # the partitions appear a moment later
  [ "$(lsblk -nro NAME "$DEV" 2>/dev/null | wc -l)" -gt 1 ] && break
  partx -u "$DEV" >/dev/null 2>&1 || true
  sleep 0.2
done

FOUND=0; BAD=0
for part in $(lsblk -nrpo NAME "$DEV"); do
  [ "$(blkid -p -o value -s TYPE "$part" 2>/dev/null || true)" = ext4 ] || continue
  FOUND=1
  if [ "$REPAIR" = 1 ]; then
    rc=0; e2fsck -fy "$part" || rc=$?
    echo "$part: e2fsck -fy exit $rc (0 clean, 1 corrected)"
    [ "$rc" -lt 4 ] || { BAD=1; continue; }
  fi
  rc=0; e2fsck -fn "$part" || rc=$?
  echo "$part: e2fsck -fn exit $rc (0 clean)"
  [ "$rc" = 0 ] || BAD=1
done
[ "$FOUND" = 1 ] || die "no ext4 file system in the image"
if [ "$BAD" = 0 ]; then echo "RESULT: clean"; else echo "RESULT: errors"; exit 1; fi
