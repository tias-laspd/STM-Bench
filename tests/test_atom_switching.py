"""Charge switching of an Au atom: the rate laws, their integration, and where the world applies them."""
from __future__ import annotations

import math

import numpy as np
import pytest

from stmsim.physics.atoms import (SwitchParams, atom_current_share, charging_yield, discharging_yield,
                                  integrate_switching, switching_rates)
from tests.test_atom_charges import _nearest, _place, _set, _world

P = SwitchParams()
E = 1.602176634e-19


class Fake:
    """A generator whose exponential draws are the given numbers (the last one repeats)."""
    def __init__(self, *vals):
        self.vals = list(vals)
        self.n = 0

    def exponential(self):
        self.n += 1
        return self.vals.pop(0) if len(self.vals) > 1 else self.vals[0]


def test_the_yields_follow_the_laws_and_only_the_right_polarity_switches():
    assert float(charging_yield(0.80, P)) == pytest.approx(1e-8)
    assert float(charging_yield(0.92, P)) == pytest.approx(1e-6, rel=0.01)            # the inset's second point
    assert float(charging_yield(1.5, P)) == 1.0                                          # saturated
    assert float(charging_yield(-0.8, P)) == 0.0 and float(charging_yield(0.0, P)) == 0.0
    assert float(discharging_yield(-1.0, P)) == pytest.approx(1.348e-9)
    assert float(discharging_yield(-0.5, P)) == pytest.approx(1.348e-9 * math.exp(-0.5 / 0.070))
    assert float(discharging_yield(+1.0, P)) == 0.0
    assert float(discharging_yield(-3.0, P)) == 1.0


def test_the_share_of_the_current_through_the_atom():
    k = 1.1e10
    assert float(atom_current_share(k, 2.0e-10)) == pytest.approx(1 - math.exp(-2 * 1.1 * 2.0))
    assert float(atom_current_share(k, -0.4e-10)) == 0.0                                 # a dip carries none
    s = switching_rates(np.array([1.0, -1.0]), np.array([1e-9, 1e-9]), np.array([1e-9, 1e-9]), 0.9, 0.5, P)
    assert s[0][1] == 0.0 and s[1][0] == 0.0 and s[0][0] > 0 and s[1][1] > 0
    assert s[1][1] == pytest.approx(float(discharging_yield(-1.0, P)) * 1e-9 * 0.5 / E)


def test_the_event_falls_where_the_hazard_reaches_the_random_number():
    up = 1.0 / (1e-3 * 1.0 / E * float(charging_yield(1.0, P)))        # a current that makes the up rate exactly 1 /s at 1 V
    i = 1.0 / (float(charging_yield(1.0, P)) / E)                       # rate = Y I share / e = 1 /s for share 1
    for e_draw, seg, frac in ((0.5, 0, 0.5), (1.5, 1, 0.5), (2.25, 2, 0.25)):
        at_start, ev = integrate_switching(Fake(e_draw, 1e9), False, [1.0] * 4, i, i, 1.0, 1.0, 1.0, P)
        assert len(ev) == 1 and ev[0][0] == seg and ev[0][1] == pytest.approx(frac) and ev[0][2] is True
        assert list(at_start) == [False] * (seg + 1) + [True] * (3 - seg)       # the state at the start of each segment
    # no event when the number is beyond the whole hazard
    assert integrate_switching(Fake(4.5, 1e9), False, [1.0] * 4, i, i, 1.0, 1.0, 1.0, P)[1] == []
    assert up > 0


def test_a_switch_changes_the_rate_of_the_rest_and_the_wrong_polarity_does_nothing():
    i = 1.0 / (float(charging_yield(1.0, P)) / E)
    # after charging at +1 V an Au- cannot discharge at +1 V: one event, however long
    at_start, ev = integrate_switching(Fake(0.1, 0.1), False, [1.0] * 5, i, i, 1.0, 1.0, 1.0, P)
    assert len(ev) == 1 and list(at_start) == [False, True, True, True, True]
    # a negative bias never charges an Au0
    assert integrate_switching(Fake(1e-30), False, [-1.0] * 5, i, i, 1.0, 1.0, 1.0, P)[1] == []
    # a switch back: first at +1 V, then -1 V
    v = [1.0, 1.0, -1.0, -1.0]
    i2 = 1.0 / (float(discharging_yield(-1.0, P)) / E)
    _, ev = integrate_switching(Fake(0.1, 0.1, 1e9), False, v, i, i2, 1.0, 1.0, 1.0, P)
    assert [e[2] for e in ev] == [True, False] and ev[1][0] == 2


def test_the_probability_of_a_switch_in_a_given_time_is_one_minus_exp_of_the_hazard():
    rng = np.random.default_rng(12)
    r = 0.3
    i = r / (float(charging_yield(1.0, P)) / E)
    n = 6000
    hits = sum(bool(integrate_switching(rng, False, [1.0], i, i, 1.0, 1.0, 2.0, P)[1]) for _ in range(n))
    p = 1.0 - math.exp(-r * 2.0)
    assert hits / n == pytest.approx(p, abs=4 * math.sqrt(p * (1 - p) / n))


def test_with_no_rate_one_number_is_drawn_and_nothing_else():
    rng = np.random.default_rng(3)
    ref = np.random.default_rng(3)
    ref.exponential()
    integrate_switching(rng, False, [0.0, 0.0], 1e-9, 1e-9, 1.0, 1.0, 1.0, P)
    assert rng.bit_generator.state == ref.bit_generator.state


# ── in the world ────────────────────────────────────────────────────────────────────────────────────
def _sweep(w, v0, v1, n=121, z_off=0.0):
    cur = w.sts_curve(v0, v1, n, z_offset_m=z_off, settle_s=0.0, integ_s=0.005)
    ev = [e for e in w.events if e["kind"] == "sts"][-1]
    return cur, ev


def test_a_sweep_that_charges_the_atom_changes_the_curve_from_the_switch_point_on(tmp_path):
    w = _world(tmp_path)
    reg, k = _nearest(w, False)
    _place(w, *reg.xy[k])
    t0 = w.clock.sim()
    w.rng_au_switch = Fake(1e-9)                                  # a switch as soon as the rate allows
    cur, ev = _sweep(w, 0.1, 1.2)
    assert ev["state_changed_during"] and len(ev["switch_points"]) == 1
    vis = ev["switch_points"][0]["visit"]
    assert 0 < vis < 120 and ev["switch_points"][0]["to"] == "minus"
    assert ev["atoms_in_kernel"][0]["state"] == "zero"            # the state it began in
    sw = [e for e in w.events if e["kind"] == "charge_switch"]
    assert len(sw) == 1 and sw[0]["cause"] == "sweep" and sw[0]["to"] == "minus" and sw[0]["atom_id"] == reg.atoms[k].id
    t_pt = 0.005
    assert t0 + 0.3 + vis * t_pt <= sw[0]["at_sim_s"] <= t0 + 0.3 + (vis + 1) * t_pt
    assert bool(reg.minus[k]) and reg.atoms[k].state == "minus" and reg.atoms[k].history[-1][1] == "switch"
    assert w.atom_events[-1]["kind"] == "charge_switch"
    # the curve: before the switch point the Au0 values, after it the Au- values (no noise, no lag in this world)
    # the references: the loop holds the tip at its Au0 height during the sweep, so the Au- reference is taken with the
    # tip raised by the difference of the two apparent heights (the real height, and with it the force, the same)
    h0, h1, _, _ = w._au_shapes(math.hypot(*(reg.xy[k] - np.array(w.sample_xy()))))
    w.rng_au_switch = Fake(1e9)
    _set(reg, k, True)
    after, _ = _sweep(w, 0.1, 1.2, z_off=h0 - h1)
    _set(reg, k, False)
    before, _ = _sweep(w, 0.1, 1.2)
    # the point in which the switch falls is measured as the state it began in (a point is one reading)
    assert np.allclose(cur["df"][:vis + 1], before["df"][:vis + 1], atol=1e-9)
    assert np.allclose(cur["df"][vis + 1:], after["df"][vis + 1:], atol=1e-9)
    assert not np.allclose(before["df"][vis:], after["df"][vis:], atol=1e-6)
    # the current follows the state too (the apparent height changes the gap)
    assert not np.allclose(before["i"][vis:], after["i"][vis:], rtol=1e-3, atol=0.0)


def test_the_retrace_goes_on_in_the_state_the_sweep_left(tmp_path):
    w = _world(tmp_path)
    reg, k = _nearest(w, False)
    _place(w, *reg.xy[k])
    w.rng_au_switch = Fake(1e-9)
    w.rng_au_trap = Fake(1e9)                                     # no trap: this test is about the charge
    cur = w.sts_curve(0.1, 1.2, 121, settle_s=0.0, integ_s=0.005, backward=True)
    ev = [e for e in w.events if e["kind"] == "sts"][-1]
    assert len(ev["switch_points"]) == 1 and ev["switch_points"][0]["visit"] < 120      # during the forward sweep
    h0, h1, _, _ = w._au_shapes(math.hypot(*(reg.xy[k] - np.array(w.sample_xy()))))
    w.rng_au_switch = Fake(1e9)
    _set(reg, k, True)
    ref = w.sts_curve(0.1, 1.2, 121, z_offset_m=h0 - h1, settle_s=0.0, integ_s=0.005, backward=True)
    assert np.allclose(cur["df_bwd"], ref["df_bwd"], atol=1e-9)                       # the whole retrace as an Au-


def test_a_wait_over_an_au_minus_at_a_discharging_bias_can_switch_it_and_far_from_atoms_draws_nothing(tmp_path):
    w = _world(tmp_path)
    reg, k = _nearest(w, True)
    _place(w, *reg.xy[k])
    w.bias_v = -1.0
    w.rng_au_switch = Fake(1e-9)
    w.rng_au_trap = Fake(1e9)                                     # no trap: this test is about the charge
    w.tunnel_interval(5.0)
    sw = [e for e in w.events if e["kind"] == "charge_switch"]
    assert len(sw) == 1 and sw[0]["cause"] == "wait" and sw[0]["to"] == "zero" and not reg.minus[k]
    t = w.clock.sim()
    assert t <= sw[0]["at_sim_s"] <= t + 5.0
    # a tip nowhere near an atom (here: 30 nm off, atoms keep 4 nm apart and this one is alone within 30 nm)
    far = np.hypot(reg.xy[:, 0] - reg.xy[k, 0], reg.xy[:, 1] - reg.xy[k, 1])
    j = int(np.argmax(far > 60e-9))
    _place(w, *reg.xy[j] + np.array([20e-9, 0.0]))
    if not reg.near(*w.sample_xy(), 2.5e-9).size:
        state = w.rng_au_switch.n if hasattr(w.rng_au_switch, "n") else None
        w.tunnel_interval(5.0)
        assert w.rng_au_switch.n == state


def test_a_pulse_integrates_its_own_bias(tmp_path):
    w = _world(tmp_path)
    reg, k = _nearest(w, True)
    _place(w, *reg.xy[k])
    w.rng_au_switch = Fake(1e-9)
    w.rng_au_trap = Fake(1e9)                                     # no trap: this test is about the charge
    w.bias_pulse(0.05, -1.0, True, 1)
    sw = [e for e in w.events if e["kind"] == "charge_switch"]
    assert len(sw) == 1 and sw[0]["cause"] == "pulse" and sw[0]["bias_v"] == -1.0 and sw[0]["to"] == "zero"


def test_the_sweeps_own_time_is_not_integrated_twice(tmp_path):
    from stmbench.instrument import Instrument
    from stmsim.scenario import Scenario
    from tests.test_kpfm_world import kpfm_scenario

    inst = Instrument(Scenario.load(kpfm_scenario(tmp_path, paper=True, nacl=True, atoms=True)), 0, tmp_path / "o")
    w = inst.world
    reg, k = _nearest(w, False)
    ox, oy, _ = w.drift_offset(w.clock.sim())
    inst.act("move_tip", x_nm=(reg.xy[k, 0] - ox) * 1e9, y_nm=(reg.xy[k, 1] - oy) * 1e9)
    calls = []
    real = w._atoms_stationary
    w._atoms_stationary = lambda *a, **kw: (calls.append(a), real(*a, **kw))[1]
    inst.act("sts", v_start=-0.3, v_end=0.3, points=20, backward=False)
    assert calls == []                                               # the sweep integrated its atom point by point
    inst.act("wait", seconds=0.5)
    assert len(calls) == 1 and calls[0][2] == "wait"


def _pulse_currents(w, loop_on: bool, z_hold: bool, v: float = -1.0):
    """(i_zero, i_minus) that a pulse hands to the switching integral, with the loop on or off at one held Z."""
    import stmsim.physics.atoms as atoms
    seen = {}

    def spy(rng, minus0, vs, i0, i1, s0, s1, dt, p):
        seen["i"] = (np.array(i0, float), np.array(i1, float))
        return np.array([minus0]), []

    real = atoms.integrate_switching
    atoms.integrate_switching = spy
    try:
        w.zctrl.on = loop_on
        w.rng_au_trap = Fake(1e9)
        w.bias_pulse(0.05, v, z_hold, 1)
    finally:
        atoms.integrate_switching = real
    return seen["i"]


def test_a_pulse_with_z_held_sees_the_current_at_the_held_height_whether_or_not_the_loop_was_on(tmp_path):
    """bias_pulse draws the transient as a Z held during the pulse, but the atom saw the setpoint current when the loop
    was on: at 10 pA the switching rate was 8.4 times lower than at the same height with the loop off."""
    w = _world(tmp_path)
    reg, k = _nearest(w, True)
    _place(w, *reg.xy[k])
    w.set_setpoint(10e-12)
    off = _pulse_currents(w, False, True)
    on_held = _pulse_currents(w, True, True)
    np.testing.assert_allclose(on_held[0], off[0], rtol=1e-12, atol=0.0)
    np.testing.assert_allclose(on_held[1], off[1], rtol=1e-12, atol=0.0)
    assert not np.allclose(off[1], 10e-12, rtol=0.05, atol=0.0)                 # a junction at that height is not the setpoint
    # the loop holds the current when Z is not held: unchanged
    on_free = _pulse_currents(w, True, False)
    assert on_free[0] == pytest.approx(10e-12) and on_free[1] == pytest.approx(10e-12)


def test_a_loop_off_pass_gives_the_atom_the_currents_of_one_integral_per_sample(tmp_path):
    """The old loop-off pass called _iv_point (one I(V) integral and one LDOS lookup) per sample and charge state, 250 s
    for a 5 nm, 256 px constant-height scan over an atom. The vectorised pass must give the same currents, and draw
    the same random numbers."""
    from stmsim.physics.atoms import atom_profile
    import stmsim.physics.atoms as atoms
    w = _world(tmp_path)
    reg, k = _nearest(w, True)
    _place(w, *reg.xy[k])
    w.zctrl.on = False
    w.set_setpoint(10e-12)
    seen = {}

    def spy(rng, minus0, vs, i0, i1, s0, s1, dt, p):
        seen["i"] = (np.array(i0, float), np.array(i1, float))
        return np.array([minus0] * len(i0)), []

    real = atoms.integrate_switching
    atoms.integrate_switching = spy
    rho = np.abs(np.linspace(-1.2e-9, 1.2e-9, 61))
    try:
        for v in (-1.0, 0.4, 1.0):
            w.rng_au_trap = Fake(1e9)
            w._au_pass(reg, k, rho, np.zeros(len(rho)), np.full(len(rho), 1e-3), v, "scan")
            i_new = seen["i"]
            # the oracle: the per-sample loop of the base
            sh, i_ref = w.au.shape, abs(w.zctrl.setpoint_a)
            base, z = w.film_height_here(), w.tip_height_m()
            old = [np.array([abs(w._iv_point(v, max(z - (base + h), 0.02e-9))) for h in atom_profile(rho, s, sh, i_ref)])
                   for s in (False, True)]
            for new, ref in zip(i_new, old):
                assert new.shape == ref.shape
                assert np.array_equal(new, ref)                                  # the same arithmetic, so the same bits
            assert w.rng_au_trap.n == 1                                    # still one trap draw per pass
    finally:
        atoms.integrate_switching = real


def test_the_trap_distance_of_a_pulse_with_z_held_is_the_held_tips_own_height(tmp_path):
    """With Z frozen the traps read the tip's own height, as with the loop off, not the loop-on setpoint gap plus the
    atom's apparent height."""
    w = _world(tmp_path)
    reg, k = _nearest(w, True)
    _place(w, *reg.xy[k])
    w.set_setpoint(10e-12)
    rho = np.array([0.0, 0.3e-9])
    w.zctrl.on = False
    off = w._au_dz_a(rho, True)
    w.zctrl.on = True
    held = w._au_dz_a(rho, True, 0.0, True)
    free = w._au_dz_a(rho, True)
    np.testing.assert_allclose(held, off, rtol=1e-12, atol=0.0)
    assert not np.allclose(free, off, rtol=1e-6, atol=0.0)             # the loop-on value is kept when Z is not held
