"""OSWorld-Science ``module_metric`` adapter for STM-Bench.

The harness imports this file by path and calls :func:`grade_episode` as
``fn(result_path, {"type": "rule", "rules": {"oracle_dir": <dir>}})``. ``result_path`` is the
collected ``actions.jsonl``; the rest of the export (``session.json``, ``digests.jsonl``,
``report.json``) was collected beside it. ``oracle_dir`` holds ``gt.json``::

    {"scenario": "P4_atom_positioning_cu111", "seed": 0, "grader_image": "stmbench-grader:<tag>"}

The runner requires only Python 3.11 and brings its own dependencies, while STM-Bench needs
Python 3.13 and numpy 2. So this module only runs the real grader (``python -m stmbench.cli
grade``) as a separate process and reads its JSON: in the Docker image ``grader_image`` names (no
network, the export mounted read-only) or, when ``STMBENCH_GRADER_CMD`` is set, through that
command prefix (``<python> -m stmbench.cli``, split like a shell would). Standard library only.

Two kinds of outcome. A grade that was made returns ``(score, note)``; an inconsistent replay or
a failed claim is a real ``0.0``, and so is a damaged submission (the grader scores it 0 and exits 0: an
export that cannot be verified is not a reproduction). A fault on the grading side (no Docker, no image, a timeout, a
crash, a grader exit status other than 0 - an export file the grader's account cannot read is one - output that
is not a result, no readable ``gt.json``)
says nothing about the submission, so it returns ``{"score": 0.0, "pending": <reason>, "note":
...}``: the runner's scoring turns a ``pending`` detail into "no score, no verdict" rather than a
zero. The adapter never raises.

File modes. The container's user is not the host's: a host that wrote the export under ``umask 077``
leaves files only its own account can read, and the grader would fail on them. In Docker mode an export
whose directory lacks the "others" read and search bits (``0o005``) or one of whose four files
(``session.json``, ``actions.jsonl``, ``digests.jsonl``, ``report.json``) lacks the "others" read bit
(``0o004``) is therefore mounted as a temporary copy of those four files (directory 0755, files 0644),
made beside the export (some Docker installations do not see the host's ``/tmp``) and removed afterwards
whatever happens; a readable export is mounted as it is, and the original's modes are
never changed. With ``STMBENCH_GRADER_CMD`` the grader is the same account and nothing is copied. The
image is never pulled (``--pull never``): a missing image is reported at once as a grader fault.
A grader that calls an export file missing while this host has them all was given an empty or a closed
directory (a Docker daemon on another machine or in another file-system view): a grader fault too, not a 0.
Graders built before 2026-12-17 say the same of a file they cannot read, so this holds for them as well.

The seed is on the host's command line while the grader runs (``--seed N``, also inside ``docker
run``): anyone who can read the host's process list can see it, and only there. It is replaced by
``<seed>`` in everything this module returns (notes, reasons, the grader's stderr).
"""
from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import stat
import subprocess
import tempfile
import uuid
from pathlib import Path

CMD_ENV = "STMBENCH_GRADER_CMD"
#: a replay of a long episode takes minutes; a hung one must not hold the harness for ever
TIMEOUT_S = 30 * 60
_CLIP = 300


def _scrub(text, seed: str | None) -> str:
    """``text`` with the seed's digits replaced by ``<seed>``. A seed of fewer than four digits is replaced
    only where it stands alone (it would otherwise mangle every number of the text)."""
    s = str(text)
    if seed:
        s = s.replace(seed, "<seed>") if len(seed) >= 4 else re.sub(rf"(?<!\d){re.escape(seed)}(?!\d)", "<seed>", s)
    return s


def _clip(x, seed: str | None = None) -> str:
    s = " ".join(_scrub(x, seed).split())
    return s if len(s) <= _CLIP else s[:_CLIP - 3] + "..."


#: the files of an export; the grader reads the first three
_EXPORT_FILES = ("session.json", "actions.jsonl", "digests.jsonl", "report.json")
#: how the grader's ``replay.damaged`` starts when it did not find a file (older graders: or could not read one)
_MISSING = "an export file is missing"


def _others_cannot_read(export_dir: Path) -> bool:
    """Whether the export's directory or one of its files is closed to the container's user (POSIX modes)."""
    if os.name != "posix":
        return False                        # no mode bits to go by (and Docker Desktop mounts as it is)
    if stat.S_IMODE(export_dir.stat().st_mode) & 0o005 != 0o005:
        return True
    return any(stat.S_IMODE((export_dir / n).stat().st_mode) & 0o004 == 0
               for n in _EXPORT_FILES if (export_dir / n).exists())


class _Fault(Exception):
    """A fault on the grading side; the text is the reason (already free of the seed)."""


def grade_episode(result_path, expected):
    seed = None
    try:
        gt = _read_gt(expected)
        seed = str(int(gt["seed"]))
    except Exception as exc:  # noqa: BLE001 - no usable gt.json: the grading side is broken
        return _pending(f"no usable gt.json: {_clip(exc) or type(exc).__name__}", None)
    try:
        return _grade(Path(result_path), gt, seed)
    except _Fault as fault:
        return _pending(str(fault), seed)
    except Exception as exc:  # noqa: BLE001 - never raises: an unexpected failure is a grader fault
        return _pending(_clip(exc, seed) or type(exc).__name__, seed)


def _pending(reason: str, seed: str | None) -> dict:
    reason = _clip(reason, seed)
    return {"score": 0.0, "pending": f"grader fault: {reason}", "note": f"grader fault: {reason}"}


def _read_gt(expected: dict) -> dict:
    oracle_dir = Path(expected["rules"]["oracle_dir"])
    gt = json.loads((oracle_dir / "gt.json").read_text(encoding="utf-8"))
    str(gt["scenario"]), int(gt["seed"])
    return gt


def _grade(result_path: Path, gt: dict, seed: str) -> tuple[float, str]:
    export_dir = result_path.resolve().parent
    scenario = str(gt["scenario"])
    prefix = os.environ.get(CMD_ENV, "").strip()
    container = None
    scratch = None
    try:
        if prefix:
            cmd = [*shlex.split(prefix), "grade", str(export_dir), "--scenario", scenario, "--seed", seed]
        else:
            container = f"stmbench-grade-{uuid.uuid4().hex[:12]}"
            mount = export_dir
            if _others_cannot_read(export_dir):
                try:
                    scratch = _beside(export_dir)
                    os.chmod(scratch, 0o755)
                    for n in _EXPORT_FILES:
                        if (export_dir / n).exists():
                            shutil.copyfile(export_dir / n, scratch / n)
                            os.chmod(scratch / n, 0o644)
                except OSError as exc:      # this account cannot read it either: nothing to grade here
                    raise _Fault(f"the export could not be copied for the grader: {_clip(exc, seed)}") from None
                mount = scratch
            cmd = ["docker", "run", "--rm", "--pull", "never", "--name", container, "--network", "none",
                   "-v", f"{mount}:/export:ro", str(gt["grader_image"]),
                   "grade", "/export", "--scenario", scenario, "--seed", seed]
        return _run(cmd, container, seed, export_dir)
    finally:
        if scratch is not None:
            shutil.rmtree(scratch, ignore_errors=True)


def _beside(export_dir: Path) -> Path:
    """A new directory beside the export, which Docker can mount when it can mount the export; the system's temporary
    directory only when that place is not writable."""
    try:
        return Path(tempfile.mkdtemp(prefix=".stmbench-export-", dir=export_dir.parent))
    except OSError:
        return Path(tempfile.mkdtemp(prefix="stmbench-export-"))


def _run(cmd: list[str], container: str | None, seed: str, export_dir: Path) -> tuple[float, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        if container:                       # the timeout kills the docker client, not the container
            try:
                subprocess.run(["docker", "kill", container], capture_output=True, timeout=60)
            except Exception:  # noqa: BLE001 - best effort
                pass
        raise _Fault(f"no result within {TIMEOUT_S // 60} min") from None
    except OSError as exc:
        raise _Fault(f"the grader could not be started: {_clip(exc, seed)}") from None
    if proc.returncode != 0:
        # the last line that says something: a Docker client ends its errors with a hint about its own help
        lines = [ln for ln in (proc.stderr or proc.stdout).splitlines() if ln.strip() and "docker run --help" not in ln]
        raise _Fault(f"exit {proc.returncode}: {_clip(lines[-1], seed) if lines else 'no output'}")
    try:
        res = json.loads(proc.stdout)
        score = float(res["score"])
        note = str(res["note"])
    except (ValueError, KeyError, TypeError):
        raise _Fault("the grader's output is not a result") from None
    if not math.isfinite(score) or not 0.0 <= score <= 1.0:
        raise _Fault("the grader returned a score outside the unit interval")
    replay = res.get("replay")
    damaged = replay.get("damaged") if isinstance(replay, dict) else None
    if str(damaged).startswith(_MISSING) and all((export_dir / n).is_file() for n in _EXPORT_FILES[:3]):
        raise _Fault("the grader could not find or read an export file that this host has")
    return score, _scrub(note, seed)
