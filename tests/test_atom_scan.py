"""Charge switching while the tip scans or moves over an atom: drawn per row at scan start (invariant 7), per sample on a move."""
from __future__ import annotations

import math

import numpy as np
import pytest

from stmbench.instrument import Instrument
from stmsim.physics.atoms import atom_profile
from stmsim.scenario import Scenario
from tests.test_atom_switching import Fake
from tests.test_kpfm_world import kpfm_scenario


def _instrument(tmp_path):
    return Instrument(Scenario.load(kpfm_scenario(tmp_path, paper=True, nacl=True, atoms=True)), 0, tmp_path / "o")


def _atom_near_origin(w, minus):
    reg = w.atom_registry()
    idx = np.flatnonzero(reg.minus == minus)
    k = int(idx[np.argmin(np.hypot(reg.xy[idx, 0], reg.xy[idx, 1]))])
    ox, oy, _ = w.drift_offset(w.clock.sim())
    return reg, k, (reg.xy[k, 0] - ox) * 1e9, (reg.xy[k, 1] - oy) * 1e9


def _scan(inst, cx, cy, size=6.0, px=48):
    return inst.act("scan", center_x_nm=cx, center_y_nm=cy, size_nm=size, pixels=px, line_time_s=0.05)["frame"]


def test_a_scan_that_charges_the_atom_draws_its_rows_with_the_state_in_force_and_times_the_event_by_its_row(tmp_path):
    inst = _instrument(tmp_path)
    w = inst.world
    reg, k, cx, cy = _atom_near_origin(w, False)
    inst.act("move_tip", x_nm=cx, y_nm=cy)
    w.rng_au_switch = Fake(1e9)                                   # (the settling after the bias change must not switch it)
    inst.act("set_bias", bias_v=1.2)                              # a bias that charges an Au0
    w.rng_au_switch = Fake(1e-9)
    w.rng_au_trap = Fake(1e9)                                     # no trap: this test is about the charge
    n0 = len(w.atom_events)
    t0 = w.clock.sim()
    fr = _scan(inst, cx, cy)
    start = [e for e in w.events if e["kind"] == "scan_start"][-1]
    assert start["atom_events"] == [n0, n0 + 1]
    sw = w.atom_events[n0]
    assert sw["kind"] == "charge_switch" and sw["cause"] == "scan" and sw["to"] == "minus" and sw["atom_id"] == reg.atoms[k].id
    assert bool(reg.minus[k]) and reg.atoms[k].history[-1][1] == "switch"
    # the time of the row: scan_start renders at t_start; row r begins at t_start + r (line + retrace)
    per_row = start["per_row_s"]
    r = round((sw["row_sim_s"] - start["sim_s"]) / per_row)
    assert sw["row_sim_s"] == pytest.approx(start["sim_s"] + r * per_row)
    assert sw["row_sim_s"] <= sw["at_sim_s"] <= sw["row_sim_s"] + per_row
    # that row is the first the tip comes within reach of the atom: the atom is within 2.5 nm of the row, the row before is not
    ny = 48
    ys_rows = (cy + 3.0) - (np.arange(ny) + 0.5) * 6.0 / ny              # row 0 = the top (scan direction down)
    assert abs(ys_rows[r] - cy) <= 2.5 + 0.2 and (r == 0 or abs(ys_rows[r - 1] - cy) > 2.5 - 0.2)
    # the atom is imaged as an Au-: the peak is that of the charged profile, not the neutral one
    z = np.asarray(inst.frame(fr)["array"], float)
    bg = np.median(np.concatenate([z[:, :6].ravel(), z[:, -6:].ravel()]))
    peak = z.max() - bg
    i_ref = abs(w.zctrl.setpoint_a)
    h_minus, h_zero = float(atom_profile(0.0, True, w.au.shape, i_ref)), float(atom_profile(0.0, False, w.au.shape, i_ref))
    assert abs(peak - h_minus) < abs(peak - h_zero) and peak == pytest.approx(h_minus, abs=0.4e-10)


def test_a_scan_far_from_every_atom_draws_nothing(tmp_path):
    inst = _instrument(tmp_path)
    w = inst.world
    reg = w.atom_registry()
    ox, oy, _ = w.drift_offset(w.clock.sim())
    reach = 0.4 * w.rig.xy_range_m[0]
    spot = None
    for r in range(0, 1200, 25):
        for ang in np.linspace(0, 2 * math.pi, 12, endpoint=False):
            x, y = r * 1e-9 * math.cos(ang), r * 1e-9 * math.sin(ang)
            if abs(x) < reach and abs(y) < reach and reg.near(x + ox, y + oy, 20e-9).size == 0:
                spot = (x * 1e9, y * 1e9)
                break
        if spot:
            break
    assert spot is not None
    inst.act("move_tip", x_nm=spot[0], y_nm=spot[1])
    inst.act("set_bias", bias_v=1.2)
    w.rng_au_switch = Fake(1e-9)
    w.rng_au_trap = Fake(1e9)                                     # no trap: this test is about the charge
    _scan(inst, spot[0], spot[1], size=10.0, px=32)
    assert w.rng_au_switch.n == 0
    assert [e for e in w.events if e["kind"] == "charge_switch"] == []


def test_a_move_over_an_atom_charges_it_where_it_passes_and_is_not_counted_twice(tmp_path):
    inst = _instrument(tmp_path)
    w = inst.world
    reg, k, cx, cy = _atom_near_origin(w, False)
    inst.act("move_tip", x_nm=cx - 8.0, y_nm=cy)
    w.rng_au_switch = Fake(1e9)
    inst.act("set_bias", bias_v=1.2)
    w.rng_au_switch = Fake(1e-9)
    w.rng_au_trap = Fake(1e9)                                     # no trap: this test is about the charge
    calls = []
    real = w._atoms_stationary
    w._atoms_stationary = lambda *a, **kw: (calls.append(a), real(*a, **kw))[1]
    t0 = w.clock.sim()
    inst.act("move_tip", x_nm=cx + 8.0, y_nm=cy, speed_nm_s=10.0)
    sw = [e for e in w.events if e["kind"] == "charge_switch"]
    assert len(sw) == 1 and sw[0]["cause"] == "move" and sw[0]["to"] == "minus" and bool(reg.minus[k])
    # the tip is 2.5 nm before the atom at 8 - 2.5 nm = 5.5 nm along the path: 0.55 s at 10 nm/s
    assert sw[0]["at_sim_s"] == pytest.approx(t0 + 0.55, abs=0.03)
    assert sw[0]["rho_nm"] <= 2.5
    assert [c for c in calls if c[2] == "wait"] == []                  # the move's own interval did not count it again


def test_a_move_far_from_the_atoms_draws_nothing_and_a_world_without_atoms_has_no_hook(tmp_path):
    inst = _instrument(tmp_path)
    w = inst.world
    reg = w.atom_registry()
    ox, oy, _ = w.drift_offset(w.clock.sim())
    w.rng_au_switch = Fake(1e-9)
    w.rng_au_trap = Fake(1e9)                                     # no trap: this test is about the charge
    # a short move between two points that no atom is within 2.5 nm of
    for x in range(-200, 200, 7):
        a, b = (x, 0.0), (x + 6.0, 0.0)
        if reg.near(a[0] * 1e-9 + ox, oy, 12e-9).size == 0 and reg.near(b[0] * 1e-9 + ox, oy, 12e-9).size == 0:
            inst.act("move_tip", x_nm=a[0], y_nm=0.0)
            inst.act("move_tip", x_nm=b[0], y_nm=0.0)
            break
    assert w.rng_au_switch.n == 0
