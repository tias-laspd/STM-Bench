"""The digest of the code that decides a replay (stmbench.instrument.codedigest) and its place in an export."""
from __future__ import annotations

import json

from stmbench.instrument import Instrument
from stmbench.instrument import codedigest as cd
from stmbench.instrument.export import EXPORT_VERSION, ExportWriter, read_export

P4 = "P4_atom_positioning_cu111"


def test_crlf_and_lf_copies_of_a_file_give_the_same_digest():
    lf = b"def f():\n    return 1\n"
    crlf = lf.replace(b"\n", b"\r\n")
    assert cd.normalise_bytes(crlf) == lf
    assert cd.digest_of([("stmsim/a.py", crlf)]) == cd.digest_of([("stmsim/a.py", lf)])
    assert cd.digest_of([("stmsim/a.py", lf)]) != cd.digest_of([("stmsim/b.py", lf)])        # the path counts
    assert cd.digest_of([("stmsim/a.py", lf + b"#")]) != cd.digest_of([("stmsim/a.py", lf)])  # so do the bytes
    two = [("stmsim/a.py", lf), ("stmbench/b.py", lf)]
    assert cd.digest_of(two) == cd.digest_of(two[::-1])                                      # sorted by path


def test_the_digest_covers_the_files_a_replay_depends_on_and_is_cached():
    rels = [rel for rel, _ in cd._files()]
    assert "stmsim/physics/world.py" in rels and "stmsim/profiles/reference-stm.yaml" in rels
    assert "stmsim/spec/command_registry.json" in rels and "stmbench/instrument/core.py" in rels
    assert "stmbench/trackB/scenarios/P4_atom_positioning_cu111.yaml" in rels
    assert all("\\" not in r and "__pycache__" not in r for r in rels) and rels == sorted(rels)
    assert not any(r.startswith("stmbench/gui") or r.startswith("stmbench/trackB/claims") for r in rels)
    d = cd.replay_code_digest()
    assert len(d) == 64 and cd.replay_code_digest() is d


def test_the_writer_records_the_digest_and_the_reader_takes_it_or_its_absence(tmp_path):
    inst = Instrument(P4, 0)
    exp = ExportWriter(inst, tmp_path / "export")
    inst.act("wait", seconds=1.0)
    exp.sync()
    got = read_export(tmp_path / "export")
    assert got["session"]["code_digest"] == cd.replay_code_digest() and got["session"]["version"] == EXPORT_VERSION == 3
    s = tmp_path / "export" / "session.json"
    data = json.loads(s.read_text(encoding="utf-8"))
    del data["code_digest"]
    s.write_text(json.dumps(data), encoding="utf-8")
    assert "code_digest" not in read_export(tmp_path / "export")["session"]
