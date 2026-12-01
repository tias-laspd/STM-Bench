"""The charge of an Au⁻ in the world's Kelvin-probe model: which atoms are charges, what they do to V* and Δf*."""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from stmsim.physics.atoms import ChargeParams
from tests.test_kpfm_world import build

CH = ChargeParams()


def _world(tmp_path, noiseless=True):
    w = build(tmp_path, nacl=True, atoms=True)
    w.clock.advance(5.0)                                    # the sensor rings up
    if noiseless:
        w.force = dataclasses.replace(w.force, sigma_df_hz=0.0)
        w.pll.phas_bw_hz = 1.0e9                            # no PLL lag
    return w


def _nearest(w, minus):
    reg = w.atom_registry()
    idx = np.flatnonzero(reg.minus == minus)
    return reg, int(idx[np.argmin(np.hypot(reg.xy[idx, 0], reg.xy[idx, 1]))])


def _set(reg, k, minus):
    reg.minus[k] = minus
    reg.atoms[k].state = "minus" if minus else "zero"


def _place(w, x, y):
    ox, oy, _ = w.drift_offset(w.clock.sim())
    w.tip_x, w.tip_y = x - ox, y - oy
    w.achievable_z_tip()


def test_the_charges_of_the_model_are_the_minus_atoms_in_the_body_kernel(tmp_path):
    w = _world(tmp_path)
    reg, k = _nearest(w, True)
    x, y = reg.xy[k]
    _place(w, x, y)
    m = w.electrostatic_model()
    r_body = w.kpfm.body_radius_m * math.cos(w.kpfm.cone_half_angle_rad)
    inside = reg.near(x, y, r_body)
    assert len(m.charges) == int(reg.minus[inside].sum()) > 0
    assert any(abs(q.x - x) < 1e-12 and abs(q.y - y) < 1e-12 for q in m.charges)
    q = next(q for q in m.charges if abs(q.x - x) < 1e-12)
    assert (q.q_eff, q.h_eff, q.h) == pytest.approx((CH.q_eff_c, CH.h_e_m, CH.z_c_m))
    assert m.image_range_m == w.IMAGE_RANGE_M
    # the atom that is picked up (or lost) is no charge any more
    reg.atoms[k].status = "on_tip"
    reg.alive[k] = False
    assert len(w.electrostatic_model().charges) == len(m.charges) - 1


def test_a_world_without_atoms_has_no_charges(tmp_path):
    w = build(tmp_path, nacl=True)
    assert w.electrostatic_model().charges == ()


def test_over_an_au_minus_the_vertex_is_higher_and_the_shift_decays_with_the_distance(tmp_path):
    w = _world(tmp_path)
    reg, k = _nearest(w, True)
    x, y = reg.xy[k]
    height, amp = 1.2e-9, 50e-12                  # the tip's height above the metal's apparent level; the same in both states
    shifts = []
    for dx in (0.0, 1.0e-9, 3.0e-9, 12.0e-9):
        _place(w, x + dx, y)
        v = []
        for minus in (True, False):
            _set(reg, k, minus)
            v.append(w.expected_kelvin_now(height - w.atom_lift_here(), amp)[0])   # gap to the apparent surface, atom included
        _set(reg, k, True)
        shifts.append(v[0] - v[1])
    assert shifts[0] > 0.0                                          # a negative charge raises V*
    assert all(b < a for a, b in zip(shifts, shifts[1:])) and shifts[-1] < 0.02 * shifts[0]


def test_a_noiseless_sweep_finds_the_vertex_the_model_expects_and_the_charge_moves_it(tmp_path):
    w = _world(tmp_path)
    reg, k = _nearest(w, True)
    _place(w, *reg.xy[k])
    vs = {}
    for minus in (True, False):
        _set(reg, k, minus)
        cur = w.sts_curve(-0.9, 0.1, 101, settle_s=0.0, integ_s=0.005)   # the vertex is at about -0.4 V; no positive bias that charges
        c = np.polyfit(cur["v"], cur["df"], 2)
        ev = [e for e in w.events if e["kind"] == "sts"][-1]
        vs[minus] = (-c[1] / (2 * c[0]), float(np.polyval(c, -c[1] / (2 * c[0]))), ev["vstar_model_v"], ev["dfstar_model_hz"])
    # the fitted vertex is the model's, with and without the charge
    for minus in (True, False):
        assert vs[minus][0] == pytest.approx(vs[minus][2], abs=1e-6)
        assert vs[minus][1] == pytest.approx(vs[minus][3], abs=1e-6)
    assert vs[True][0] - vs[False][0] > 0.0
    # the sweep's own base force carries the image force: the fitted delta-f* equals the model's (above, to 1e-6 Hz) in
    # both states, and the two states' values differ
    assert vs[True][1] != pytest.approx(vs[False][1], abs=1e-4)


def test_the_apparent_surface_under_the_tip_counts_the_atoms_height(tmp_path):
    w = _world(tmp_path)
    reg, k = _nearest(w, False)
    _place(w, *reg.xy[k])
    lift = w.atom_lift_here()
    assert lift == pytest.approx(float(w.surface.atom_height(np.array([reg.xy[k, 0]]), np.array([reg.xy[k, 1]]))[0]))
    assert lift > 1.5e-10
    sx, sy = w.sample_xy()
    far = w.surface.atom_height(np.array([sx + 5e-9]), np.array([sy]))[0]
    chi_c = float(w.surface.island_chi(np.array([sx]), np.array([sy]))[0])
    m = w.electrostatic_model()
    assert m.cpd.shift_m == pytest.approx(w.surface.nacl[0].h_app_m(w.bias_v) * chi_c + lift)
    law = w.force_law_here()
    isl = law.base.base                                             # BodyVdwLaw -> IslandForceLaw
    assert isl.shift_vdw_m == pytest.approx(w.surface.nacl[0].h_app_m(w.bias_v) * chi_c + lift)
    assert far < 1e-12 and law.base.protrusion_m == pytest.approx(w.kpfm.tip_protrusion_m + isl.shift_vdw_m)


def test_the_charged_state_changes_what_a_z_spectrum_sees(tmp_path):
    w = _world(tmp_path)
    reg, k = _nearest(w, True)
    _place(w, *reg.xy[k])
    amp = w.pll.amplitude_now(w.clock.wall())
    gap = w.current_z_tip() - w.surface_height_here()
    _set(reg, k, True)
    f1 = w.df_physical(gap, amp)
    _set(reg, k, False)
    f0 = w.df_physical(gap, amp)
    assert f1 != f0 and abs(f1 - f0) < 1.0
