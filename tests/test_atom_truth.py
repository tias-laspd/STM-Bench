"""Au-atom truth reaches the ledger only: the truth dict, never an action reply, a spectrum, an info or a data header."""
from __future__ import annotations

import json

import pytest

import numpy as np

from stmbench.instrument import Instrument
from stmsim.scenario import Scenario
from tests.test_atom_switching import Fake
from tests.test_atom_traps import FakeTrap
from tests.test_kpfm_world import kpfm_scenario

FORBIDDEN = ("atom", "minus", "au_", "charge_switch", "atoms_in_kernel", "state_changed", "switch_points", "row_sim_s", "hop",
             "dz_ref", "tip_change", "gap_film", "vstar_model")


def _inst(tmp_path):
    return Instrument(Scenario.load(kpfm_scenario(tmp_path, paper=True, nacl=True, atoms=True)), 0, tmp_path / "o")


def _near_atom(w):
    reg = w.atom_registry()
    idx = np.flatnonzero(~reg.minus)
    k = int(idx[np.argmin(np.hypot(reg.xy[idx, 0], reg.xy[idx, 1]))])
    ox, oy, _ = w.drift_offset(w.clock.sim())
    return reg, k, (reg.xy[k, 0] - ox) * 1e9, (reg.xy[k, 1] - oy) * 1e9


def test_the_truth_lists_counts_nearby_changed_and_kernel_atoms_with_their_states(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    reg, k, cx, cy = _near_atom(w)
    inst.act("move_tip", x_nm=cx, y_nm=cy)
    t = w.truth()["kpfm"]["atoms"]
    assert t["n"] == reg.n and t["n_on_tip"] == 0 and t["n_lost"] == 0 and t["changed"] == []
    assert any(r["id"] == reg.atoms[k].id for r in t["near_tip"])
    w.rng_au_switch = Fake(1e-9)
    w.rng_au_trap = Fake(1e9)
    inst.act("set_bias", bias_v=1.2)
    t2 = w.truth()["kpfm"]["atoms"]
    assert [r["id"] for r in t2["changed"]] == [reg.atoms[k].id]
    assert t2["changed"][0]["state"] != t2["changed"][0]["state0"] and t2["changed"][0]["n_events"] >= 1
    json.dumps(w.truth())                                            # serialisable


def test_a_world_without_atoms_has_no_atoms_key_in_the_truth(tmp_path):
    inst = Instrument(Scenario.load(kpfm_scenario(tmp_path, paper=True, nacl=True, atoms=False)), 0, tmp_path / "o")
    assert "atoms" not in inst.world.truth()["kpfm"]


def test_no_action_reply_info_or_spectrum_carries_atom_or_switch_information(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    reg, k, cx, cy = _near_atom(w)
    w.rng_au_switch = Fake(1e-9)
    w.rng_au_trap = FakeTrap(1e-30, 0.3)
    replies = [inst.info()]
    replies.append(inst.act("move_tip", x_nm=cx, y_nm=cy))
    replies.append(inst.act("set_bias", bias_v=1.2))
    replies.append(inst.act("scan", center_x_nm=cx, center_y_nm=cy, size_nm=6.0, pixels=24, line_time_s=0.05))
    replies.append(inst.act("wait", seconds=1.0))
    assert any(e["kind"] in ("charge_switch", "atom_hop", "atom_picked") for e in w.atom_events)      # something did happen
    for r in replies:
        text = json.dumps(r, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)).lower()
        for tok in FORBIDDEN:
            assert tok not in text, (tok, text[:200])


def test_a_spectrum_taken_over_a_switching_atom_leaks_nothing_in_its_reply_object_or_files(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    reg, k, cx, cy = _near_atom(w)
    inst.act("move_tip", x_nm=cx, y_nm=cy)
    w.rng_au_switch = Fake(1e-9)
    w.rng_au_trap = FakeTrap(1e9, 0.3)
    rep = inst.act("sts", v_start=-0.9, v_end=1.2, points=40, backward=True)
    assert any(e["kind"] == "charge_switch" for e in w.atom_events)
    name = rep["spectrum"]
    texts = [json.dumps(rep, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)).lower()]
    sp = inst.spectrum(name)
    texts.append(json.dumps(sp, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)).lower())
    for p in (tmp_path / "o").rglob("*"):
        if p.suffix.lower() in (".dat", ".sxm", ".json") and p.is_file() and "ledger" not in p.name and "episode" not in p.name \
                and "events" not in p.name and "truth" not in p.name:
            texts.append(p.read_bytes().decode("latin-1").lower())
    for text in texts:
        for tok in ("charge_switch", "atoms_in_kernel", "state_changed", "switch_points", "atom_hop", "au_atom", "dz_ref", "tip_change", "gap_film"):
            assert tok not in text, tok


def test_the_recorded_film_gap_does_not_depend_on_the_atoms_state_at_one_real_height(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    reg, k, cx, cy = _near_atom(w)
    inst.act("move_tip", x_nm=cx, y_nm=cy)
    w.rng_au_switch = Fake(1e9)
    w.rng_au_trap = FakeTrap(1e9, 0.3)
    if bool(reg.minus[k]):
        reg.set_state(k, False, w.clock.sim(), "test")
    w.achievable_z_tip()
    w.zctrl.on = False                                              # hold the real height
    got = {}
    for state in (False, True):
        reg.set_state(k, state, w.clock.sim(), "test")
        inst.act("sts", v_start=-0.3, v_end=0.3, points=20, backward=False)
        ev = [e for e in w.events if e["kind"] == "sts"][-1]
        got[state] = (ev["gap_film_m"], ev["gap_m"])
    assert got[False][0] == pytest.approx(got[True][0], abs=2e-11)    # the film reference: same real height, same gap (drift: 0.1 A)
    assert abs(got[False][1] - got[True][1]) > 0.5e-10             # (gap_m includes the atom's apparent height)
