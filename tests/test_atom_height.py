"""The apparent height of an Au atom: its shape, its dependence on the current, where it enters the image."""
from __future__ import annotations

import math

import numpy as np
import pytest

from stmsim.physics.atoms import ShapeParams, atom_profile
from stmsim.physics.tip import Apex
from tests.test_kpfm_world import build

S = ShapeParams()


def _profile(minus, current=2e-12, n=3201, rmax=1.6e-9):
    r = np.linspace(0.0, rmax, n)
    return r, atom_profile(r, minus, S, current)


def _half_width(r, h):
    return 2.0 * r[int(np.argmax(h < 0.5 * h[0]))]


def test_au0_is_a_gaussian_of_the_figures_height_and_width():
    r, h = _profile(False)
    assert h[0] == pytest.approx(2.16e-10, rel=1e-12)
    assert _half_width(r, h) == pytest.approx(8.9e-10, rel=2e-3)
    assert h.min() >= 0.0                                         # no depression around a neutral atom


def test_au_minus_is_lower_narrower_and_has_the_ring_where_the_figure_puts_it():
    r, h = _profile(True)
    assert h[0] == pytest.approx(1.4345e-10, rel=1e-6)
    assert _half_width(r, h) == pytest.approx(6.0e-10, rel=0.015)
    assert r[int(np.argmin(h))] == pytest.approx(0.57e-9, abs=0.015e-9)
    assert h.min() == pytest.approx(-0.43e-10, abs=0.015e-10)
    assert h.min() < 0                                            # the depression only the charged one has
    # and it recovers to the background far out
    assert abs(h[-1]) < 1e-14


def test_the_height_follows_the_current_by_the_slope_of_repp_and_the_anchor_of_gross():
    for minus in (False, True):
        h2 = atom_profile(0.0, minus, S, 2e-12)
        assert float(atom_profile(0.0, minus, S, 2e-12)) == pytest.approx(float(h2))
        gain = float(atom_profile(0.0, minus, S, 200e-12) - atom_profile(0.0, minus, S, 10e-12))
        assert gain == pytest.approx(0.5e-10, rel=0.01)           # 0.5 A from 10 pA to 0.2 nA
    assert float(atom_profile(0.0, False, S, 10e-12)) == pytest.approx(2.16e-10 + 0.385e-10 * math.log10(5), rel=1e-9)
    # the neutral atom stays the higher one at any current
    assert float(atom_profile(0.0, False, S, 5e-11)) > float(atom_profile(0.0, True, S, 5e-11))


def test_the_shape_block_rejects_unknown_keys_and_nonsense():
    with pytest.raises(ValueError, match="unknown"):
        ShapeParams.from_yaml({"typo": 1})
    with pytest.raises(ValueError, match="positive"):
        ShapeParams.from_yaml({"h_zero_a": 0.0})
    assert ShapeParams.from_yaml({"h_zero_a": 2.0}).h_zero_a == 2.0


def _atom(w, minus):
    """The atom of the wanted state nearest the origin (inside the piezo's reach, with islands about)."""
    reg = w.atom_registry()
    idx = np.flatnonzero(reg.minus == minus)
    k = int(idx[np.argmin(np.hypot(reg.xy[idx, 0], reg.xy[idx, 1]))])
    return reg, k


def _heights(w, x, y):
    return w.tip.height_parts(w.surface, np.asarray(x, float), np.asarray(y, float), w.kappa_m(), bias_v=w.bias_v)


def test_an_atom_adds_its_profile_to_the_atomic_channel_only(tmp_path):
    w = build(tmp_path, nacl=True, atoms=True)
    for minus in (False, True):
        reg, k = _atom(w, minus)
        x0, y0 = reg.xy[k]
        x = np.array([x0, x0 + 0.3e-9, x0 + 3e-9])
        y = np.array([y0, y0, y0])
        with_atoms = _heights(w, x, y)
        saved, w.surface.au_atoms = w.surface.au_atoms, None
        without = _heights(w, x, y)
        w.surface.au_atoms = saved
        assert np.array_equal(with_atoms[0], without[0])                 # the smooth channel (blurred by R) is untouched
        expect = atom_profile(np.hypot(x - x0, y - y0), minus, S, abs(w.zctrl.setpoint_a))
        # other atoms are >= 4 nm away: nothing at the points but this atom
        assert np.allclose(with_atoms[1] - without[1], expect, atol=1e-16)


def test_a_double_tip_images_the_atom_twice_each_at_its_weight(tmp_path):
    w = build(tmp_path, nacl=True, atoms=True)
    reg, k = _atom(w, False)
    x0, y0 = reg.xy[k]
    w.tip.apexes = [Apex(0.0, 0.0, 0.0, 1.0), Apex(1.2e-9, 0.0, -0.2354e-9, 0.5)]
    x, y = np.array([x0, x0 + 0.6e-9]), np.array([y0, y0])
    with_atoms = _heights(w, x, y)
    saved, w.surface.au_atoms = w.surface.au_atoms, None
    without = _heights(w, x, y)
    w.surface.au_atoms = saved
    i = abs(w.zctrl.setpoint_a)
    expect = (1.0 * atom_profile(np.hypot(x - x0, y - y0), False, S, i)
              + 0.5 * atom_profile(np.hypot(x + 1.2e-9 - x0, y - y0), False, S, i)) / 1.5
    assert np.allclose(with_atoms[1] - without[1], expect, atol=1e-16)


def test_a_world_without_atoms_gives_the_heights_it_gave_before(tmp_path):
    w = build(tmp_path, nacl=True)
    x = np.linspace(-3e-9, 3e-9, 25)
    y = np.linspace(-1e-9, 2e-9, 25)
    smooth, atomic = _heights(w, x, y)
    base = w.surface.height_smooth(x, y) + w.tip.apexes[0].dz + w.tip.length_m
    assert np.array_equal(smooth, base + w.surface.island_height(x, y, w.bias_v))
    saved, w.surface.nacl = w.surface.nacl, None
    atomic_plain = _heights(w, x, y)[1]
    w.surface.nacl = saved
    assert np.array_equal(atomic, atomic_plain)


def _place(w, x, y):
    ox, oy, _ = w.drift_offset(w.clock.sim())
    w.tip_x, w.tip_y = x - ox, y - oy


def test_at_a_fixed_height_the_neutral_atom_carries_the_larger_current(tmp_path):
    w = build(tmp_path, nacl=True, atoms=True)
    reg, k = _atom(w, False)
    _place(w, *reg.xy[k])
    w.tip.apexes = [Apex(0.0, 0.0, 0.0, 1.0)]
    w.achievable_z_tip()                       # the loop settles over the neutral atom, then holds that height
    w.zctrl.on = False
    i0 = abs(w._dc_current())
    reg.minus[k] = True
    i_minus = abs(w._dc_current())
    reg.minus[k] = False
    assert i0 > i_minus
    i_ref = abs(w.zctrl.setpoint_a)
    dh = float(atom_profile(0.0, False, S, i_ref) - atom_profile(0.0, True, S, i_ref))
    assert i0 / i_minus == pytest.approx(math.exp(2 * w.kappa_m() * dh), rel=0.15)


def test_a_constant_current_scan_images_the_atom_at_the_figures_height_and_width(tmp_path):
    """A 6 nm frame at 64 px over a neutral atom at the loop's setpoint (10 pA here: 2.43 A by the slope of the current):
    the peak above the surroundings and the width along the row follow the profile, no matter the 4 nm radius of the tip."""
    from stmbench.instrument import Instrument
    from stmsim.scenario import Scenario
    from tests.test_kpfm_world import kpfm_scenario

    inst = Instrument(Scenario.load(kpfm_scenario(tmp_path, paper=True, nacl=True, atoms=True)), 0, tmp_path / "o")
    w = inst.world
    reg, k = _atom(w, False)
    x0, y0 = reg.xy[k]
    ox, oy, _ = w.drift_offset(w.clock.sim())
    cx, cy = (x0 - ox) * 1e9, (y0 - oy) * 1e9
    assert max(abs(cx), abs(cy)) < 0.45 * w.rig.xy_range_m[0] * 1e9, "the atom is out of the piezo's reach"
    inst.act("move_tip", x_nm=cx, y_nm=cy)
    fr = inst.act("scan", center_x_nm=cx, center_y_nm=cy, size_nm=6.0, pixels=64, line_time_s=0.05)["frame"]
    z = np.asarray(inst.frame(fr)["array"], float)
    jrow = int(np.unravel_index(np.argmax(z), z.shape)[0])
    row = z[jrow]
    bg = np.median(np.concatenate([z[:, :6].ravel(), z[:, -6:].ravel()]))
    peak = row.max() - bg
    expect = float(atom_profile(0.0, False, S, abs(w.zctrl.setpoint_a)))
    assert peak == pytest.approx(expect, abs=0.4e-10)
    half = np.flatnonzero(row - bg > 0.5 * peak)
    width = (half[-1] - half[0] + 1) * 6.0e-9 / 64
    assert width == pytest.approx(8.9e-10, abs=2.5e-10)
