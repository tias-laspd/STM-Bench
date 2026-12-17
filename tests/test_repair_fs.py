"""deploy/eval/repair_fs.sh on a small image damaged like the public OSWorld base image: one inode with a wrong checksum.

The script attaches the image as a block device, so the full test needs Linux, root, qemu-utils, e2fsprogs and the nbd
kernel module. The image-tools job of .github/workflows/tests.yml runs it under sudo; elsewhere it skips."""
import os
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "deploy" / "eval" / "repair_fs.sh"
MIB = 1 << 20
#: struct ext2_inode: the low half of the inode's checksum (osd2.linux2.l_i_checksum_lo)
CHECKSUM_LO = 0x7C

pytestmark = [
    pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only"),
    pytest.mark.skipif(any(shutil.which(t) is None for t in ("qemu-img", "qemu-nbd", "mke2fs", "debugfs", "e2fsck")),
                       reason="needs qemu-utils and e2fsprogs"),
]
as_root = pytest.mark.skipif(sys.platform.startswith("linux") and os.geteuid() != 0, reason="needs root")


def sh(*cmd, **kw):
    return subprocess.run([str(c) for c in cmd], capture_output=True, text=True, **kw)


def repair_fs(*args):
    return sh("bash", SCRIPT, *args)


def ok(p):
    assert p.returncode == 0, p.stdout + p.stderr
    return p.stdout


def damaged_disk(tmp_path):
    """A 64 MiB disk: a partition without a file system, then an ext4 one whose file victim.json has a wrong inode checksum."""
    files = tmp_path / "files"
    files.mkdir()
    (files / "victim.json").write_text('{"a": "translation"}\n')
    (files / "other.txt").write_text("untouched\n")
    part = tmp_path / "part.img"
    ok(sh("mke2fs", "-q", "-F", "-t", "ext4", "-O", "metadata_csum", "-d", files, part, "48M"))
    where = ok(sh("debugfs", "-R", "imap victim.json", part))
    block, offset = re.search(r"located at block (\d+), offset (0x[0-9a-f]+)", where).groups()
    size = int(re.search(r"Block size:\s+(\d+)", ok(sh("dumpe2fs", "-h", part))).group(1))
    raw = bytearray(part.read_bytes())
    raw[int(block) * size + int(offset, 16) + CHECKSUM_LO] ^= 0xFF
    part.write_bytes(raw)
    assert sh("e2fsck", "-fn", part).returncode == 4           # errors left uncorrected: the damage is there

    def entry(kind, first, n):                                 # one line of a DOS partition table
        return struct.pack("<B3sB3sII", 0, b"\xfe\xff\xff", kind, b"\xfe\xff\xff", first // 512, n // 512)

    disk = bytearray(64 * MIB)
    disk[446:510] = entry(0x83, MIB, 4 * MIB) + entry(0x83, 8 * MIB, 48 * MIB) + bytes(32)
    disk[510:512] = b"\x55\xaa"
    disk[8 * MIB:8 * MIB + len(raw)] = raw
    (tmp_path / "disk.raw").write_bytes(disk)
    image = tmp_path / "disk.qcow2"
    ok(sh("qemu-img", "convert", "-f", "raw", "-O", "qcow2", tmp_path / "disk.raw", image))
    return image


def files_of(image, tmp_path):
    raw = tmp_path / "after.raw"
    ok(sh("qemu-img", "convert", "-f", "qcow2", "-O", "raw", image, raw))
    part = tmp_path / "after.img"
    part.write_bytes(raw.read_bytes()[8 * MIB:56 * MIB])
    return {n: ok(sh("debugfs", "-R", f"cat {n}", part)) for n in ("victim.json", "other.txt")}


def attached():
    return [p for p in Path("/sys/block").glob("nbd*/pid")]


@as_root
def test_the_damaged_inode_is_found_and_repaired(tmp_path):
    image = damaged_disk(tmp_path)
    before = image.read_bytes()

    found = repair_fs(image)                                   # the check alone: says so, and changes nothing
    assert found.returncode == 1, found.stdout + found.stderr
    assert "RESULT: errors" in found.stdout and image.read_bytes() == before

    fixed = repair_fs("--repair", image)
    assert fixed.returncode == 0, fixed.stdout + fixed.stderr
    assert "RESULT: clean" in fixed.stdout and "e2fsck -fy exit 1" in fixed.stdout

    again = repair_fs(image)
    assert again.returncode == 0 and "RESULT: clean" in again.stdout
    assert files_of(image, tmp_path) == {"victim.json": '{"a": "translation"}\n', "other.txt": "untouched\n"}
    assert attached() == []                                    # nothing left attached


@as_root
def test_images_it_must_not_touch_are_refused(tmp_path):
    image = damaged_disk(tmp_path)
    overlay = tmp_path / "overlay.qcow2"
    ok(sh("qemu-img", "create", "-f", "qcow2", "-F", "qcow2", "-b", image, overlay))
    for args, why in (((overlay,), "backing file"), ((tmp_path / "disk.raw",), "not a qcow2"),
                      ((tmp_path / "none.qcow2",), "no such image"), ((), "no image"), (("--fix", image), "unknown argument")):
        p = repair_fs("--repair", *args) if args else repair_fs()
        assert p.returncode == 2 and why in p.stderr, (args, p.stderr)
    assert attached() == []


@pytest.mark.skipif(sys.platform.startswith("linux") and os.geteuid() == 0, reason="for an ordinary account")
def test_an_ordinary_account_is_told_that_root_is_needed(tmp_path):
    image = tmp_path / "x.qcow2"
    ok(sh("qemu-img", "create", "-f", "qcow2", image, "1M"))
    p = repair_fs(image)
    assert p.returncode == 2 and "needs root" in p.stderr
