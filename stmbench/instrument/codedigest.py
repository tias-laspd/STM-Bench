"""A fingerprint of the code that decides what a replay measures (written into ``session.json``).

Why. A guest that wrote an export and a grader that replays it must run the same simulator. When they were built
from different commits, both can write and read the same export version, yet the replay measures other numbers, the
grade comes out a real 0, and nothing in the result says the pairing was wrong. The manual ``EXPORT_VERSION``
only guards a change somebody remembered to declare. This digest covers every file whose edit can move a replay, so
the grader can tell "the export was written by other simulator code" (an error, reported as pending) from "the agent's
episode does not replay" (a 0).

The files, found from the imported packages' own directories (so a source checkout and an installed package give the
same digest):

* ``stmsim/**/*.py``: the simulator;
* ``stmsim/profiles/*.yaml`` and ``stmsim/spec/*.json``: the data files a pip install of ``stmsim`` carries
  (``[tool.setuptools.package-data]`` in pyproject.toml);
* ``stmbench/instrument/**/*.py``: the instrument that runs the calls and the replay;
* ``stmbench/trackB/scenarios/*.yaml``: the worlds and the rules.

The hash covers, in order of the relative path (POSIX separators, rooted at the package name), the path and the bytes
of each file with CRLF read as LF, so a checkout with other line endings gives the same digest. Computed once per
process: the files do not change while it runs.
"""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

#: (package, glob patterns relative to its directory) of the files that determine a replay
_PARTS = (("stmsim", ("**/*.py", "profiles/*.yaml", "spec/*.json")),
          ("stmbench", ("instrument/**/*.py", "trackB/scenarios/*.yaml")))


def normalise_bytes(data: bytes) -> bytes:
    """A file's bytes with CRLF (and a bare CR) read as LF."""
    return data.replace(b"\r\n", b"\n").replace(b"\r", b"\n")


def _files() -> list[tuple[str, Path]]:
    import stmbench
    import stmsim
    roots = {"stmsim": Path(stmsim.__file__).resolve().parent, "stmbench": Path(stmbench.__file__).resolve().parent}
    found: dict[str, Path] = {}
    for package, patterns in _PARTS:
        root = roots[package]
        for pattern in patterns:
            for path in root.glob(pattern):
                if path.is_file() and "__pycache__" not in path.parts:
                    found[f"{package}/{path.relative_to(root).as_posix()}"] = path
    return sorted(found.items())


def digest_of(items: list[tuple[str, bytes]]) -> str:
    """The sha256 over ``(relative path, bytes)`` pairs in the order of the path, bytes normalised."""
    h = hashlib.sha256()
    for rel, data in sorted(items, key=lambda it: it[0]):
        h.update(rel.encode("utf-8") + b"\0")
        body = normalise_bytes(data)
        h.update(str(len(body)).encode("ascii") + b"\0" + body)
    return h.hexdigest()


@lru_cache(maxsize=1)
def replay_code_digest() -> str:
    """The sha256 (hex) of the files listed in the module docstring, computed once per process."""
    return digest_of([(rel, path.read_bytes()) for rel, path in _files()])


__all__ = ["digest_of", "normalise_bytes", "replay_code_digest"]
