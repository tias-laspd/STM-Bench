"""The export directory (stmbench.instrument.export): what leaves a screen agent's machine to be
graded. It is written as the episode happens, holds the records the run directory's ledger holds
and the hashes of every saved frame and spectrum, and nothing the agent may not see."""
from __future__ import annotations

import json

import pytest

from stmbench.instrument import API_VERSION, ActionError, Instrument
from stmbench.instrument.export import ExportWriter, read_export

P4 = "P4_atom_positioning_cu111"
#: a seed whose digits cannot turn up in a record by chance
SEED = 913275
SCAN = {"center_x_nm": 0.0, "center_y_nm": 0.0, "size_nm": 8.0, "pixels": 32}
SECRET_KEYS = {"truth", "truth_before", "truth_after", "verdict", "success", "partial", "hidden", "seed"}


def _keys(o):
    if isinstance(o, dict):
        for k, v in o.items():
            yield k
            yield from _keys(v)
    elif isinstance(o, list):
        for v in o:
            yield from _keys(v)


def _episode(tmp_path, finish: bool = True):
    inst = Instrument(P4, SEED, out_dir=tmp_path / "run")
    exp = ExportWriter(inst, tmp_path / "export")
    frame = inst.act("scan", **SCAN)["frame"]
    exp.sync()
    with pytest.raises(ActionError):
        inst.act("scan", center_x_nm=0.0)
    exp.sync()
    inst.status()
    inst.frame(frame)
    exp.sync()
    inst.act("sts", v_start=-0.1, v_end=0.1, points=32)
    exp.sync()
    inst.report("target_site", 1.0, x_nm=1.0, y_nm=0.0, frame=frame, evidence=[frame])
    exp.sync()
    if finish:
        inst.finish()
        exp.sync()
    return inst


def test_the_export_holds_the_ledgers_records_and_the_hashes_of_what_was_measured(tmp_path):
    inst = _episode(tmp_path)
    got = read_export(tmp_path / "export")
    ledger = [json.loads(line) for line in (tmp_path / "run" / "actions.jsonl").read_text(encoding="utf-8").splitlines()]
    assert got["records"] == ledger and not got["torn"]
    assert [r["kind"] for r in ledger] == ["act", "refused", "observe", "observe", "act", "report", "finish"]
    s = got["session"]
    assert s["finished"] and s["scenario_id"] == P4 and s["records"] == len(ledger)
    ep = json.loads((tmp_path / "run" / "episode.json").read_text(encoding="utf-8"))
    assert s["api_version"] == ep["api_version"] == API_VERSION and s["rules_version"] == ep["rules_version"]
    d = inst.digest()
    assert {x["frame"]: x["digest"] for x in got["digests"] if "frame" in x} == d["frames"]
    assert {x["spectrum"]: x["digest"] for x in got["digests"] if "spectrum" in x} == d["spectra"]
    assert all(ledger[x["i"]]["kind"] == "act" for x in got["digests"])
    report = json.loads((tmp_path / "export" / "report.json").read_text(encoding="utf-8"))
    assert report == json.loads((tmp_path / "run" / "report.json").read_text(encoding="utf-8"))


def test_the_export_carries_no_seed_truth_or_verdict(tmp_path):
    _episode(tmp_path)
    for p in sorted((tmp_path / "export").iterdir()):
        text = p.read_text(encoding="utf-8")
        assert str(SEED) not in text, p.name
        docs = [json.loads(line) for line in text.splitlines()] if p.suffix == ".jsonl" else [json.loads(text)]
        assert not SECRET_KEYS & set(_keys(docs)), p.name
    # the private ledger beside it does hold them
    assert str(SEED) in (tmp_path / "run" / "episode.json").read_text(encoding="utf-8")


def test_an_episode_that_never_finishes_is_on_record_as_it_stands(tmp_path):
    inst = _episode(tmp_path, finish=False)
    got = read_export(tmp_path / "export")
    assert len(got["records"]) == len(inst.log) and got["records"][-1]["kind"] == "report"
    assert not got["session"]["finished"]
    assert json.loads((tmp_path / "export" / "report.json").read_text(encoding="utf-8")) == inst.sink.folded()


def test_a_line_cut_off_mid_write_is_left_out_and_said_so(tmp_path):
    _episode(tmp_path, finish=False)
    p = tmp_path / "export" / "actions.jsonl"
    clean = p.read_text(encoding="utf-8")
    whole = read_export(tmp_path / "export")["records"]
    p.write_text(clean + '{"i": 7, "kind": "act", "na', encoding="utf-8")
    got = read_export(tmp_path / "export")
    assert got["torn"] and got["records"] == whole
    # a damaged line before the last is not a cut-off write
    lines = clean.splitlines()
    lines[1] = lines[1][:10]
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_export(tmp_path / "export")
    # nor is a record missing from the middle
    p.write_text("\n".join(clean.splitlines()[:1] + clean.splitlines()[2:]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_export(tmp_path / "export")


def test_an_export_directory_holds_one_episode(tmp_path):
    _episode(tmp_path, finish=False)
    with pytest.raises(FileExistsError):
        ExportWriter(Instrument(P4, 1), tmp_path / "export")


def test_a_moves_trace_is_kept_like_a_spectrum_and_has_its_digest_line(tmp_path):
    """``move_tip`` replies with the file name of the trace it recorded, not with a ``spectrum``
    key: the export writes its digest line all the same, and the grader re-checks it."""
    inst = Instrument(P4, SEED, out_dir=tmp_path / "run")
    exp = ExportWriter(inst, tmp_path / "export")
    r = inst.act("move_tip", x_nm=2.0, y_nm=1.0, speed_nm_s=50.0)
    exp.sync()
    inst.act("move_tip", x_nm=0.0, y_nm=0.0, speed_nm_s=50.0)
    exp.sync()
    got = read_export(tmp_path / "export")
    lines = [x for x in got["digests"] if x.get("spectrum") == r["trace"]]
    assert len(lines) == 1 and lines[0]["i"] == 0
    assert lines[0]["digest"] == inst.spectrum_digest(r["trace"]) and set(lines[0]["digest"]) == {"t", "dist", "z_abs", "i"}
    assert {x["spectrum"] for x in got["digests"]} == set(inst.spectra) and len(inst.spectra) == 2


# ── what is written when (fsync) and what a failed write leaves ──
FILES = ("session.json", "actions.jsonl", "digests.jsonl", "report.json")


def _count_fsync(monkeypatch, fail_on=()):
    """Count ``os.fsync`` calls; the n-th call (from 1) listed in ``fail_on`` raises OSError instead."""
    import stmbench.instrument.export as ex
    real, calls = ex.os.fsync, []

    def fsync(fd):
        calls.append(fd)
        if len(calls) in fail_on:
            raise OSError(28, "No space left on device")
        real(fd)
    monkeypatch.setattr(ex.os, "fsync", fsync)
    return calls


def _bytes(path):
    return {n: (path / n).read_bytes() for n in FILES}


def test_a_look_is_written_at_once_without_waiting_for_the_disk(tmp_path, monkeypatch):
    inst = Instrument(P4, SEED)
    exp = ExportWriter(inst, tmp_path / "export")
    calls = _count_fsync(monkeypatch)
    frame = inst.act("scan", **SCAN)["frame"]
    assert exp.sync() == 1 and len(calls) == 2                    # actions.jsonl and digests.jsonl
    spectrum = inst.act("sts", v_start=-0.1, v_end=0.1, points=16)["spectrum"]
    exp.sync()
    del calls[:]
    before = _bytes(tmp_path / "export")
    inst.status()
    inst.frame(frame)
    inst.spectrum(spectrum)
    assert exp.sync() == 3 and calls == [] and exp.sync() == 0
    after = _bytes(tmp_path / "export")
    assert {n for n in FILES if after[n] != before[n]} == {"actions.jsonl"}       # session.json does not count them yet
    assert [r["kind"] for r in read_export(tmp_path / "export")["records"]][-3:] == ["observe"] * 3
    inst.act("wait", seconds=5.0)
    assert exp.sync() == 1 and len(calls) == 1
    got = read_export(tmp_path / "export")
    assert [r["kind"] for r in got["records"]][-4:] == ["observe", "observe", "observe", "act"]
    assert got["session"]["records"] == len(inst.log) and [r["i"] for r in got["records"]] == list(range(len(inst.log)))


def test_looks_after_the_last_action_are_in_the_log_and_change_nothing_in_the_grade(tmp_path):
    """The count stays behind them, so a machine that loses them never leaves a count above the log (damage)."""
    from stmbench.instrument.grade import grade_export
    inst = Instrument(P4, SEED)
    exp = ExportWriter(inst, tmp_path / "export")
    inst.act("wait", seconds=5.0)
    exp.sync()
    want = grade_export(tmp_path / "export", P4, SEED)
    kept = (tmp_path / "export" / "actions.jsonl").read_bytes()
    inst.status()
    exp.sync()
    inst.status()
    exp.sync()
    got = read_export(tmp_path / "export")
    assert [r["kind"] for r in got["records"]] == ["act", "observe", "observe"] and got["session"]["records"] == 1
    assert want["replay"]["consistent"] is True and grade_export(tmp_path / "export", P4, SEED) == want
    (tmp_path / "export" / "actions.jsonl").write_bytes(kept)     # the machine died before they were on the disk
    assert grade_export(tmp_path / "export", P4, SEED) == want


def test_a_failed_write_is_redone_not_repeated(tmp_path, monkeypatch):
    from stmbench.instrument.grade import grade_export
    inst = Instrument(P4, SEED)
    exp = ExportWriter(inst, tmp_path / "export")
    inst.act("wait", seconds=5.0)
    exp.sync()
    calls = _count_fsync(monkeypatch, fail_on=(1,))               # the first fsync, of actions.jsonl
    inst.act("scan", **SCAN)
    with pytest.raises(OSError):
        exp.sync()
    monkeypatch.undo()
    calls = _count_fsync(monkeypatch, fail_on=(2,))               # then of digests.jsonl, after actions.jsonl is whole
    with pytest.raises(OSError):
        exp.sync()
    monkeypatch.undo()
    inst.act("wait", seconds=5.0)
    exp.sync()
    got = read_export(tmp_path / "export")
    assert [r["i"] for r in got["records"]] == [0, 1, 2] == list(range(len(inst.log)))
    assert got["session"]["records"] == 3 and len(got["digests"]) == 1 and got["digests"][0]["i"] == 1
    assert grade_export(tmp_path / "export", P4, SEED)["replay"]["consistent"] is True
