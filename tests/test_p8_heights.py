"""The rule card's height reference (bare NaCl, 2 pA, 50 mV = 5.0 A) and the ledger fields the judge reads it from."""
from __future__ import annotations

import math

import numpy as np
import pytest

from stmbench.instrument import Instrument
from stmsim.scenario import Scenario
from tests.test_atom_switching import Fake
from tests.test_atom_traps import FakeTrap
from tests.test_kpfm_world import kpfm_scenario


def _inst(tmp_path):
    return Instrument(Scenario.load(kpfm_scenario(tmp_path, paper=True, nacl=True, atoms=True)), 0, tmp_path / "o")


def _quiet(w):
    w.rng_au_switch = Fake(1e9)
    w.rng_au_trap = FakeTrap(1e9, 0.3)


def _over(inst, minus):
    w = inst.world
    reg = w.atom_registry()
    idx = np.flatnonzero((reg.minus == minus) & reg.alive)
    k = int(idx[np.argmin(np.hypot(reg.xy[idx, 0], reg.xy[idx, 1]))])
    return reg, k


def _place(w, reg, k):
    ox, oy, _ = w.drift_offset(w.clock.sim())
    w.tip_x, w.tip_y = float(reg.xy[k, 0] - ox), float(reg.xy[k, 1] - oy)


def test_the_reference_gap_is_where_the_loop_holds_the_tip_at_2_pa_and_50_mv(tmp_path):
    w = _inst(tmp_path).world
    w.set_bias(0.05)
    w.set_setpoint(2e-12)
    assert w.gap_ref_m() == pytest.approx(w.equilibrium_gap(), rel=1e-9)
    # and a tip held there is at dz_ref 5.0 A by construction
    assert w.dz_ref_A(w.gap_ref_m()) == pytest.approx(5.0, abs=1e-9)
    assert w.dz_ref_A(w.gap_ref_m() + 0.1e-9) == pytest.approx(6.0, abs=1e-6)


def test_the_gap_reference_follows_the_tip_not_the_loop_or_the_bias(tmp_path):
    w = _inst(tmp_path).world
    g0 = w.gap_ref_m()
    w.set_bias(0.4)
    w.set_setpoint(50e-12)
    assert w.gap_ref_m() == g0                                      # it asks about 2 pA / 50 mV, whatever is set
    w.tip.phi_ev -= 0.3
    assert w.gap_ref_m() > g0                                       # a lower work function: a larger gap for the same current


def test_dz_ref_is_state_independent_at_one_real_height_and_sts_events_carry_it(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    _quiet(w)
    reg, k = _over(inst, False)
    _place(w, reg, k)
    w.set_bias(0.05)
    w.set_setpoint(2e-12)
    w.achievable_z_tip()
    w.zctrl.on = False
    got = {}
    for state in (False, True):
        reg.set_state(k, state, w.clock.sim(), "test")
        inst.act("sts", v_start=-0.3, v_end=0.3, points=20, backward=False)
        ev = [e for e in w.events if e["kind"] == "sts"][-1]
        got[state] = ev["dz_ref_A"]
    assert got[False] == pytest.approx(got[True], abs=0.05)         # drift between the two sweeps is 0.01 A
    assert got[False] > 5.0                                          # over the atom the loop had lifted the tip


def test_dz_ref_of_a_sweep_over_bare_film_at_the_set_point_is_the_reference_5_0_a(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    _quiet(w)
    reg = w.atom_registry()
    # a bare spot on an island, 5 nm from every atom, within the scan range
    ox, oy, _ = w.drift_offset(w.clock.sim())
    reach = 0.4 * w.rig.xy_range_m[0]
    spot = None
    for ix in np.arange(-reach, reach, 3e-9):
        for iy in np.arange(-reach, reach, 3e-9):
            if reg.near(ix + ox, iy + oy, 5e-9).size == 0 and w.surface.island_chi(np.array([ix + ox]), np.array([iy + oy]))[0] > 0.99:
                spot = (ix, iy)
                break
        if spot:
            break
    assert spot is not None
    inst.act("move_tip", x_nm=float(spot[0] * 1e9), y_nm=float(spot[1] * 1e9))
    inst.act("pll", on=False)                         # the reference is the not oscillating set point (an oscillating tip
    inst.act("set_bias", bias_v=0.05)                 # reads a larger mean current at the same height: 0.12 A higher)
    inst.act("set_setpoint", current_pa=2.0)
    w.achievable_z_tip()
    w.zctrl.on = False
    inst.act("sts", v_start=-0.3, v_end=0.3, points=20, backward=False)
    ev = [e for e in w.events if e["kind"] == "sts"][-1]
    assert ev["dz_ref_A"] == pytest.approx(5.0, abs=0.05)


def test_tip_change_n_counts_only_events_that_change_the_tip(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    _quiet(w)
    n0 = w.tip_change_n()
    inst.act("pulse", bias_v=-1.0, width_ms=100.0, z_hold=True)             # a switching pulse: no effect on the tip
    assert w.tip.events[-1].kind == "pulse" and w.tip_change_n() == n0
    w.tip.poke(w.clock.sim(), 0.3e-9, 0.05)
    assert w.tip_change_n() == n0 + 1


def test_example_dvstar_is_finite_restores_the_world_and_matches_the_sweeps_own_vstar_difference(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    _quiet(w)
    reg = w.atom_registry()
    state = (reg.minus.copy(), reg.alive.copy(), w.tip_x, w.tip_y)
    ex = w.example_dvstar_mv()
    assert ex is not None and np.isfinite(ex) and 5.0 < ex < 200.0
    assert (reg.minus == state[0]).all() and (reg.alive == state[1]).all() and (w.tip_x, w.tip_y) == state[2:]
    # the same quantity from two real sweeps at one height over that atom
    ox, oy, _ = w.drift_offset(w.clock.sim())
    idx = np.flatnonzero(reg.minus & reg.alive)
    k = int(idx[np.argmin(np.hypot(reg.xy[idx, 0] - ox, reg.xy[idx, 1] - oy))])
    _place(w, reg, k)
    inst.act("pll", on=True, amplitude_pm=60.0)
    w.set_bias(0.05)
    w.achievable_z_tip()
    w.zctrl.on = False
    z_tip = w.achievable_z_tip()
    vals = {}
    for s in (True, False):
        reg.set_state(k, s, w.clock.sim(), "test")
        gap_film_now = z_tip - (w.surface_height_here() - w.atom_lift_here())
        off_nm = (w.dz_ref_A_to_gap_film(5.8) - gap_film_now) * 1e9
        inst.act("sts", v_start=-0.9, v_end=0.9, points=40, backward=False, z_offset_nm=float(off_nm))
        vals[s] = [e for e in w.events if e["kind"] == "sts"][-1]
    assert vals[True]["dz_ref_A"] == pytest.approx(5.8, abs=0.03) and vals[False]["dz_ref_A"] == pytest.approx(5.8, abs=0.03)
    d = (vals[True]["vstar_model_v"] - vals[False]["vstar_model_v"]) * 1e3
    assert d == pytest.approx(ex, abs=0.5)                                    # drift in the real height between the sweeps


def test_a_switching_pulse_does_not_move_the_tip_between_two_parabolas(tmp_path):
    """Design page 21.1: the sub-threshold pulse draws no Z jump here. Before it, one pulse moved the tip's length by
    about 31 pm (sd), so the second parabola's gap_film_m differed from the first's by more than the judge's 0.02 nm
    in half the pairs."""
    inst = _inst(tmp_path)
    w = inst.world
    _quiet(w)
    reg, k = _over(inst, True)
    _place(w, reg, k)
    inst.act("pll", on=True, amplitude_pm=60.0)
    inst.act("feedback", on=False)
    gaps, lengths = [], []
    for _ in range(3):
        r = inst.act("sts", v_start=-0.3, v_end=0.3, points=40, settle_ms=5.0, integration_ms=5.0, z_offset_nm=0.0, backward=False)
        ev = next(e for e in reversed(w.events) if e.get("kind") == "sts" and e.get("idx") == inst.spectrum(r["spectrum"])["index"])
        gaps.append(ev["gap_film_m"])
        lengths.append(w.tip.length_m)
        inst.act("pulse", bias_v=-1.0, width_ms=500.0, z_hold=True)
    assert lengths[0] == lengths[1] == lengths[2]
    assert max(gaps) - min(gaps) < 2e-11                    # the sample's Z drift (up to 8 pm/s here) between them, not the pulse (sd 31 pm each before)


def _film_gap(w, z, reg, k, state):
    reg.minus[k] = state
    reg.epoch += 1
    return w._au_height_fields(z - w.surface_height_here())["gap_film_m"]


def test_the_film_reference_does_not_depend_on_the_charge_state_for_a_double_tip(tmp_path):
    """Design page 21.2: gap_film_m is the tip's distance to the film alone. It was the gap to the apparent surface plus the
    atom's height at the tip's centre, which cancels only for a single centred apex (0.031 nm between the two states on a
    double tip, seed 2)."""
    from stmsim.physics.tip import Apex
    inst = _inst(tmp_path)
    w = inst.world
    reg, k = _over(inst, True)
    _place(w, reg, k)
    w.tip.apexes = [Apex(0.0, 0.0, 0.0, 1.0), Apex(0.9e-9, 0.4e-9, -5e-11, 0.6)]
    z = w.achievable_z_tip()                       # one real height: the loop is not allowed to follow the atom's change
    gaps = [_film_gap(w, z, reg, k, s) for s in (True, False)]
    assert gaps[0] == pytest.approx(gaps[1], abs=1e-15)
    # the old reference (the atom's height at the centre only) tells the two states apart on this tip
    old = []
    for s in (True, False):
        reg.minus[k] = s
        reg.epoch += 1
        old.append(z - w.surface_height_here() + w.atom_lift_here())
    assert abs(old[0] - old[1]) > 1e-12


def test_a_single_centred_tip_has_the_old_film_reference_bit_for_bit(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    reg, k = _over(inst, True)
    _place(w, reg, k)
    assert len(w.tip.apexes) == 1 and w.tip.apexes[0].dx == 0 and w.tip.apexes[0].dy == 0
    for s in (True, False):
        reg.minus[k] = s
        reg.epoch += 1
        assert w.atom_lift_in_height_here() == w.atom_lift_here()
        assert w.film_height_here() == w.surface_height_here() - w.atom_lift_here()


def _dvstar_mv(w, reg, k, rho_nm, direction, amp=60e-12, dz_ref_a=5.8):
    """Delta V* (mV) of the atom's two states at one real height, as :meth:`World.example_dvstar_mv` takes it, with the tip
    ``rho_nm`` away from the atom along ``direction`` (radians)."""
    ox, oy, _ = w.drift_offset(w.clock.sim())
    w.tip_x = float(reg.xy[k, 0] + math.cos(direction) * rho_nm * 1e-9 - ox)
    w.tip_y = float(reg.xy[k, 1] + math.sin(direction) * rho_nm * 1e-9 - oy)
    gap_film = w.dz_ref_A_to_gap_film(dz_ref_a)
    vals = {}
    for state in (True, False):
        reg.minus[k] = state
        reg.epoch += 1
        vals[state] = w.expected_kelvin_now(gap_film - w.atom_lift_in_height_here(), amp)[0]
    return (vals[True] - vals[False]) * 1e3


def test_a_single_centred_apex_atom_height_is_the_centre_height_bit_for_bit(tmp_path):
    """The force law and the CPD shift now use the apex-weighted atom height; where one apex is centred it is the old
    centre height, so such a world is unchanged (no float value of this machine is hard-coded)."""
    inst = _inst(tmp_path)
    w = inst.world
    reg, k = _over(inst, True)
    _place(w, reg, k)
    assert len(w.tip.apexes) == 1 and w.tip.apexes[0].dx == 0 and w.tip.apexes[0].dy == 0
    sx, sy = w.sample_xy()
    for rho in (0.0, 0.3e-9, 0.8e-9):
        w.tip_x += rho if rho else 0.0
        sx, sy = w.sample_xy()
        assert w.atom_lift_in_height_here() == float(w.surface.atom_height(np.array([sx]), np.array([sy]))[0])


def test_a_double_tip_has_no_ring_in_delta_vstar_around_the_atom(tmp_path):
    """The apparent surface (Tip.height_parts) holds the apex-weighted atom height; the force-law planes and the CPD shift
    took the height at the tip's centre instead, so a second apex far from the atom halved Delta V* over it (development
    seed 2: 13.9 mV over the atom, a minimum on a ring at 0.5 nm; 26.4 mV and smooth with one height)."""
    from stmsim.physics.tip import Apex
    inst = _inst(tmp_path)
    w = inst.world
    reg, k = _over(inst, True)
    keep = list(w.tip.apexes)
    single = _dvstar_mv(w, reg, k, 0.0, 0.0)
    w.tip.apexes = keep + [Apex(20e-9, 0.0, -4.8e-11, 0.76)]
    rhos = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
    for direction in (0.0, math.pi / 2, math.pi, 1.5 * math.pi):
        d = [_dvstar_mv(w, reg, k, r, direction) for r in rhos]
        assert all(d[i + 1] <= d[i] + 0.5 for i in range(len(d) - 1)), (direction, d)       # no minimum inside 1 nm
        if direction == 0.0:
            assert d[0] == pytest.approx(single, rel=0.2)
