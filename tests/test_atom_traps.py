"""Accidental charge switches, hops, pick-ups and push-aways of an Au atom (stream 0xC4A2, modelling assumptions)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from stmbench.instrument import Instrument
from stmsim.physics.atoms import TrapParams, first_arrival, proximity_rate, push_rate
from stmsim.scenario import Scenario
from tests.test_atom_switching import Fake
from tests.test_kpfm_world import kpfm_scenario

P = TrapParams()


class FakeTrap(Fake):
    """Exponential draws as given, the uniform draw fixed."""
    def __init__(self, e, u):
        super().__init__(e)
        self.u = u

    def random(self):
        return self.u


def test_the_proximity_rate_is_r_near_at_the_reference_distance_directly_under_and_grows_below():
    assert float(proximity_rate(P.d_ref_a, 0.0, P)) == pytest.approx(P.r_near_per_s)
    assert float(proximity_rate(P.d_ref_a - 0.5, 0.0, P)) > 100 * float(proximity_rate(P.d_ref_a, 0.0, P))
    assert float(proximity_rate(5.8, 0.0, P)) < 1e-6
    assert float(proximity_rate(P.d_ref_a, 1e-9, P)) < 1e-2 * P.r_near_per_s        # lateral falloff


def test_the_four_anchors_of_the_scenarios_trap_hold_in_the_originals_nearest_distances():
    """Gross 2009 / Repp 2004 as the scenario's comments state them: Fig. 3's sweep (nearest 5.2 A, 22 s) <= 0.05 %, Fig. 2's stay
    (nearest 4.58 A, 5 s) <= 10 %, Fig. 1C/D's line scan (nearest 4.7 A, 10 s dwell, assumed) measurable, 0.5 A nearer (4.1 A, 2 s) >= 50 %."""
    p = Scenario.load(__import__("stmbench.instrument.core", fromlist=["SCENARIO_DIR"]).SCENARIO_DIR / "P8_gross2009_charge_nacl.yaml")
    from stmsim.physics.atoms import AtomParams
    tr = AtomParams.from_yaml(p.initial["surface"]["nacl"]["atoms"], p.initial["kpfm"]).traps
    P_ = lambda d, secs: 1 - np.exp(-float(proximity_rate(d, 0.0, tr)) * secs)
    assert P_(5.2, 22.0) <= 5e-4 and P_(4.58, 5.0) <= 0.10 and P_(4.7, 10.0) <= 0.10 and P_(4.1, 2.0) >= 0.50
    assert tr.lam_nc_a == 0.09 and tr.r_near_per_s == 0.01 and tr.d_ref_a == 4.58


def test_the_trap_reads_the_nearest_point_in_the_originals_reference_by_a_constant_offset(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    w.set_bias(0.05)
    w.set_setpoint(2e-12)
    inst.act("pll", on=False)
    g = w.gap_ref_m()
    # the median tip's set point (4.544 A + the scenario's 0.456 A) is the original's 5.0 A, not oscillating: nearest = centre
    assert w._trap_d_a(g) == pytest.approx(5.0, abs=2e-3)
    inst.act("pll", on=True, amplitude_pm=60.0)
    a = w._osc_amplitude_A()
    assert a == pytest.approx(0.6, abs=0.02)                           # (the amplitude loop's reading, not exactly the 60 pm asked for)
    assert w._trap_d_a(g) == pytest.approx(5.0 - a, abs=2e-3)          # the nearest point of the oscillation is A nearer than its centre
    assert w._trap_d_a(g + 1e-10) == pytest.approx(5.0 + 1.0 - a, abs=2e-3)
    # the trap follows the real distance: another tip's work function moves the judge's dz_ref_A (its set point is elsewhere) but not the trap
    d0, j0 = w._trap_d_a(g), w.dz_ref_A(g)
    w.tip.phi_ev -= 0.7
    assert w._trap_d_a(g) == d0 and abs(w.dz_ref_A(g) - j0) > 0.2


def test_the_push_rate_needs_positive_bias_and_vanishes_under_the_tip():
    assert float(push_rate(-0.5, 0.5e-9, P)) == 0.0
    assert float(push_rate(1.0, 0.0, P)) == 0.0
    assert float(push_rate(1.0, 0.5e-9, P)) == pytest.approx(P.r1_per_s)
    assert float(push_rate(0.5, 0.5e-9, P)) < 1e-3
    assert float(push_rate(3.0, 0.5e-9, P)) == P.push_cap_per_s


def test_first_arrival_finds_the_segment_and_fraction_or_none():
    assert first_arrival([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], 4.0) is None
    k, f = first_arrival([1.0, 2.0, 1.0], [1.0, 1.0, 1.0], 2.0)
    assert k == 1 and f == pytest.approx(0.5)


def _inst(tmp_path):
    return Instrument(Scenario.load(kpfm_scenario(tmp_path, paper=True, nacl=True, atoms=True)), 0, tmp_path / "o")


def _atom(w, minus):
    reg = w.atom_registry()
    idx = np.flatnonzero(reg.minus == minus)
    k = int(idx[np.argmin(np.hypot(reg.xy[idx, 0], reg.xy[idx, 1]))])
    ox, oy, _ = w.drift_offset(w.clock.sim())
    return reg, k, (reg.xy[k, 0] - ox) * 1e9, (reg.xy[k, 1] - oy) * 1e9


def _at_atom(inst, minus, bias):
    w = inst.world
    reg, k, cx, cy = _atom(w, minus)
    inst.act("move_tip", x_nm=cx - 0.2, y_nm=cy)
    w.rng_au_switch = Fake(1e9)                               # the charge switching stays out of these tests
    w.set_bias(bias)
    return w, reg, k


def test_a_trap_over_a_neutral_atom_hops_it_one_lattice_step_or_switches_it(tmp_path):
    inst = _inst(tmp_path)
    w, reg, k = _at_atom(inst, False, 0.2)
    w.rng_au_trap = FakeTrap(1e-30, 0.9)                       # second half of the proximity outcomes: a hop
    x0, y0 = reg.xy[k].copy()
    n0 = len(w.atom_events)
    w._atoms_stationary(1.0, 0.2, "wait")
    ev = [e for e in w.atom_events[n0:] if e["kind"] == "atom_hop"]
    assert len(ev) == 1 and not ev[0]["blocked"] and ev[0]["cause"] == "proximity"
    step = reg.xy[k] - (x0, y0)
    assert math.hypot(*step) == pytest.approx(0.399e-9, rel=1e-6)
    assert reg.atoms[k].moved_m == pytest.approx(0.399e-9, rel=1e-6)
    # the tip stood on the -x side, so the lattice step points away from it (positive x component)
    assert step[0] > 0
    # a low uniform draw: a switch instead
    w.rng_au_trap = FakeTrap(1e-30, 0.1)
    state = bool(reg.minus[k])
    w._atoms_stationary(1.0, 0.2, "wait")
    assert bool(reg.minus[k]) != state


def test_a_hop_off_the_island_is_refused_and_logged(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    reg, k, *_ = _atom(w, False)
    lay = reg.layout
    a = reg.atoms[k]
    c, s = math.cos(lay.phi[a.island]), math.sin(lay.phi[a.island])
    edge = 0.5 * lay.len_a[a.island] - 0.2e-9                 # inside the island, but one step would leave it
    reg.xy[k] = (lay.cx[a.island] + edge * c, lay.cy[a.island] + edge * s)
    a.x, a.y = reg.xy[k]
    moved, _ = reg.hop(k, (c, s), 0.0, "t")
    assert not moved and a.history[-1][1] == "hop_refused" and a.moved_m == 0.0


def test_a_low_bias_trap_can_pick_up_a_charged_atom_and_the_tip_then_carries_it(tmp_path):
    inst = _inst(tmp_path)
    w, reg, k = _at_atom(inst, True, -0.3)
    w.rng_au_trap = FakeTrap(1e-30, 0.95)                      # the last third of an Au- outcomes: a pick-up
    n0 = len(w.atom_events)
    w._atoms_stationary(1.0, -0.3, "wait")
    assert [e["kind"] for e in w.atom_events[n0:]] == ["atom_picked"]
    assert w.tip.carried == "Au" and reg.atoms[k].status == "on_tip" and not reg.alive[k]
    assert reg.carried_index == k
    # a clean apex later takes it with the old apex
    w._bury_carried_au = getattr(w, "_au_lose_carried")
    w._au_lose_carried("poke")
    assert reg.atoms[k].status == "lost" and reg.carried_index is None


def test_the_pick_up_outcome_needs_a_bias_below_the_limit_else_it_is_a_hop(tmp_path):
    for v, kind in ((0.4, "atom_picked"), (0.6, "atom_hop")):
        (tmp_path / f"v{v}").mkdir()
        inst = _inst(tmp_path / f"v{v}")
        w, reg, k = _at_atom(inst, True, v)
        w.rng_au_trap = FakeTrap(1e-30, 0.95)
        trap = (0, 0.5, 1.0, 0.0)                                   # a pure proximity trap (no push share)
        n0 = len(w.atom_events)
        w._au_trap_apply(reg, k, trap, w.clock.sim(), v, 0.2e-9, np.array([reg.xy[k, 0] - 0.2e-9, reg.xy[k, 1]]), None, "wait")
        assert w.atom_events[n0]["kind"] == kind


def test_a_push_trap_moves_the_charged_atom_along_the_tips_motion(tmp_path):
    inst = _inst(tmp_path)
    w, reg, k = _at_atom(inst, True, 1.0)
    w.rng_au_trap = FakeTrap(1e-30, 0.1)
    x0 = reg.xy[k].copy()
    n0 = len(w.atom_events)
    w._au_trap_apply(reg, k, (0, 0.5, 0.0, 1.0), w.clock.sim(), 1.0, 0.5e-9, np.array([x0[0], x0[1] - 0.5e-9]), (0.0, 1.0), "scan")
    ev = w.atom_events[n0]
    assert ev["kind"] == "atom_hop" and ev["cause"] == "push"
    d = reg.xy[k] - x0
    assert math.hypot(*d) == pytest.approx(0.399e-9, rel=1e-6) or ev["blocked"]


def test_no_trap_draw_is_made_when_no_atom_is_near_the_tip(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    w.rng_au_trap = Fake(1e-9)
    ox, oy, _ = w.drift_offset(w.clock.sim())
    reg = w.atom_registry()
    for x in range(-200, 200, 9):
        if reg.near(x * 1e-9 + ox, oy, 12e-9).size == 0:
            inst.act("move_tip", x_nm=float(x), y_nm=0.0)
            break
    w._atoms_stationary(5.0, 1.2, "wait")
    assert w.rng_au_trap.n == 0


def test_a_pick_up_is_a_tip_event_shifts_vstar_by_the_scenarios_amount_and_the_atom_leaves_the_images(tmp_path):
    inst = _inst(tmp_path)
    w, reg, k = _at_atom(inst, True, -0.3)
    w.tip.wf_jumps = {**(w.tip.wf_jumps or {}), "pickup_vstar_shift_v": {"Au": 0.405}}      # as the dev scenario sets it
    wf0 = w.tip.wf_offset_ev
    n_tip0 = len(w.tip.events)
    w.rng_au_trap = FakeTrap(1e-30, 0.95)
    w._atoms_stationary(1.0, -0.3, "wait")
    ev = w.tip.events[n_tip0:]
    assert [e.kind for e in ev] == ["pick_up"] and ev[0].detail["species"] == "Au"
    assert w.tip.wf_offset_ev == pytest.approx(wf0 - 0.405)           # V* up by the Cu-to-Au shift of Gross 2014
    sx, sy = w.sample_xy()
    assert float(w.surface.atom_height(np.array([sx]), np.array([sy]))[0]) < 0.05e-10   # the atom is no longer there
    assert reg.counts()["n_on_tip"] == 1 and w.atom_registry().near(sx, sy, 0.5e-9).size == 0


def test_a_contact_sweep_over_an_atom_does_not_leave_it_standing_untouched(tmp_path):
    inst = _inst(tmp_path)
    w, reg, k = _at_atom(inst, False, 0.1)
    w.rng_au_trap = FakeTrap(1e9, 0.3)
    n0 = len(w.atom_events)
    rep = inst.act("sts", v_start=-0.1, v_end=0.1, points=20, z_offset_nm=-2.0, backward=False)
    ev = [e for e in w.events if e["kind"] == "sts"][-1]
    assert ev["contact"]
    # a contact is a poke: the atom under the tip is lost, with its own event
    assert reg.atoms[k].status == "lost" and not reg.alive[k]
    assert any(e["kind"] == "atom_lost" and e["atom_id"] == reg.atoms[k].id and e["cause"] == "poke" for e in w.atom_events[n0:])
