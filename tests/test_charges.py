"""Point charges in the Kelvin-probe model: the linear (vertex) term and the V-independent image force.

Generic configurations only (R 10 nm, gaps of 1.5 nm, arbitrary q h): none of the numbers of a
registered comparison with an experiment is computed here."""
from __future__ import annotations

import math

import numpy as np
import pytest

from stmsim.physics.charges import EPS0, PointCharge, image_energy, image_force, linear_term
from stmsim.physics.electrostatics import (ElectrostaticModel, IslandCpd, KpfmParams, df_parabola,
                                           expected_kelvin)
from stmsim.physics.forces import delta_f

E = 1.602176634e-19
F0, K = 23000.0, 1800.0


def _model(charges=(), radius=10e-9, hp=5e-9, hp_far=False, shift=0.0, chi=0.0, dphi=0.9):
    p = KpfmParams(tip_wf_offset_ev=-0.1, tip_protrusion_m=1e-3 if hp_far else hp, body_radius_m=500e-9,
                   cone_length_m=1.0 if hp_far else 10e-6)
    cpd = IslandCpd(chi_fn=lambda x, y: np.full_like(np.asarray(x, float), chi), apex_xy=((0.0, 0.0),),
                    vstar_bare_v=0.1, dphi_v=dphi, coverage=0.0, thickness_m=0.564e-9, eps_r=5.9, shift_m=shift)
    return ElectrostaticModel(p, radius, 0.3e-9, cpd=cpd, charges=charges)


def _shift(m, z=1.2e-9, amp=1e-14):
    d = df_parabola(m, None, np.array([z]), amp, F0, K)
    return float(d["vertex"][0])


def _tip_only(charges=(), **kw):
    return _model(charges, hp_far=True, **kw)


def test_the_linear_term_is_exactly_linear_in_the_dipole_and_depends_on_nothing_else():
    d = np.array([1.5e-9])
    base = _model().moments_by_piece(d)
    m1 = [_model((PointCharge(0.0, 0.0, -E * f, 0.4e-9, 0.8e-9),)).moments_by_piece(d)[0][1] - base[0][1]
          for f in (1.0, 2.0, 3.0)]
    assert m1[1] == pytest.approx(2 * m1[0], rel=1e-12) and m1[2] == pytest.approx(3 * m1[0], rel=1e-12)
    # only the product q_eff h_eff counts
    a = _model((PointCharge(0.0, 0.0, -E, 0.4e-9, 0.8e-9),)).moments_by_piece(d)
    b = _model((PointCharge(0.0, 0.0, -2 * E, 0.2e-9, 0.8e-9),)).moments_by_piece(d)
    assert all(np.array_equal(x, y) for pa, pb in zip(a, b) for x, y in zip(pa, pb))
    # the dipole's own units: p/g^2 in C/m, g the gap at the charge (here 1.5 nm + 0.3 nm z0 ... via D)
    assert float(linear_term(-E * 0.4e-9, 1.8e-9)) == pytest.approx(-E * 0.4e-9 / 1.8e-9 ** 2, rel=1e-12)


def test_a_negative_charge_makes_the_vertex_positive_and_a_positive_one_negative():
    v0 = _shift(_model())
    neg = _shift(_model((PointCharge(0.0, 0.0, -E, 0.4e-9, 0.8e-9),)))
    pos = _shift(_model((PointCharge(0.0, 0.0, +E, 0.4e-9, 0.8e-9),)))
    assert neg > v0 > pos
    assert neg - v0 == pytest.approx(v0 - pos, rel=5e-3)            # odd in the charge (second order in p is small)


def test_the_vertex_shift_matches_the_closed_form_two_p_over_g3_c2():
    """Small amplitude, the tip sphere alone (body and cone far away): shift = -2 p / (D^3 C'') with D the
    capacitor gap (z + z0) and C'' the sphere's d2C/dz2 (units: C m / (m^3 F/m^2) = V)."""
    from stmsim.physics.electrostatics import c_sphere
    z = 1.2e-9
    D = z + 0.3e-9
    p = -E * 0.4e-9
    m = _tip_only((PointCharge(0.0, 0.0, -E, 0.4e-9, 0.8e-9),))
    h = 1e-13
    c2 = float(c_sphere(D + h, 10e-9, math.radians(15)) - c_sphere(D - h, 10e-9, math.radians(15))) / (2 * h)
    expect = -2.0 * p / (D ** 3 * c2)
    got = _shift(m, z) - _shift(_tip_only(), z)
    assert got == pytest.approx(expect, rel=0.01)


def test_a_charge_off_the_axis_is_felt_with_the_gap_cubed_of_the_kernel():
    z, amp = 1.2e-9, 1e-14
    D = z + 0.3e-9
    base = _shift(_tip_only(), z, amp)
    s0 = _shift(_tip_only((PointCharge(0.0, 0.0, -E, 0.4e-9, 0.8e-9),)), z, amp) - base
    last = s0
    for rho in (1e-9, 2e-9, 4e-9, 8e-9):
        s = _shift(_tip_only((PointCharge(rho, 0.0, -E, 0.4e-9, 0.8e-9),)), z, amp) - base
        g0, g = D, D + rho * rho / (2 * 10e-9)
        assert s == pytest.approx(s0 * (g0 / g) ** 3, rel=2e-3)
        assert 0 < s < last
        last = s


def test_with_no_charge_everything_is_what_it_was_bit_for_bit():
    d = np.array([1.0e-9, 1.7e-9])
    a, b = _model().moments_by_piece(d), _model(charges=()).moments_by_piece(d)
    assert all(np.array_equal(x, y) for pa, pb in zip(a, b) for x, y in zip(pa, pb))
    base_force = lambda z: -1e-10 / (1.0 + np.asarray(z, float) * 1e9) ** 2
    e1 = expected_kelvin(_model(), None, base_force, 1.0e-9, 60e-12, F0, K)
    e2 = expected_kelvin(_model(charges=()), None, base_force, 1.0e-9, 60e-12, F0, K)
    assert e1 == e2


def test_a_charge_changes_neither_the_capacitance_nor_the_cone_and_adds_the_cross_term_to_m2():
    d = np.array([1.5e-9])
    q = PointCharge(0.0, 0.0, -E, 0.4e-9, 0.8e-9)
    a, b = _model().moments_by_piece(d), _model((q,)).moments_by_piece(d)
    assert all(np.array_equal(a[k][0], b[k][0]) for k in range(3))                # M0 untouched
    assert all(np.array_equal(a[1][k], b[1][k]) for k in range(3))                # the cone left out
    v_loc = 0.1 - 0.9 * 0.0
    for k in (0, 2):                                                              # the apex sphere and the body
        dm1, dm2 = b[k][1] - a[k][1], b[k][2] - a[k][2]
        assert float(dm2[0]) == pytest.approx(2 * v_loc * float(dm1[0]), rel=1e-12)
        assert float(dm1[0]) < 0                                                     # p < 0 gives M1_c < 0


def test_the_body_sees_the_charge_and_the_film_under_it_shortens_the_gap():
    d = np.array([1.5e-9])
    q = PointCharge(0.0, 0.0, -E, 0.4e-9, 0.8e-9)
    bare = _model((q,), chi=0.0).moments_by_piece(d)[0][1] - _model(chi=0.0).moments_by_piece(d)[0][1]
    film = _model((q,), chi=1.0).moments_by_piece(d)[0][1] - _model(chi=1.0).moments_by_piece(d)[0][1]
    assert abs(float(film[0])) > abs(float(bare[0]))                       # g smaller by t (1 - 1/eps) on the film
    body = _model((q,)).moments_by_piece(d)[2][1] - _model().moments_by_piece(d)[2][1]
    assert float(body[0]) < 0 and abs(float(body[0])) < abs(float(bare[0]))   # the body is much further away


def test_charges_need_the_map_that_gives_their_position():
    p = KpfmParams(tip_wf_offset_ev=0.1, tip_protrusion_m=5e-9)
    with pytest.raises(ValueError, match="contact-potential map"):
        ElectrostaticModel(p, 4e-9, 0.3e-9, charges=(PointCharge(0, 0, -E, 0.4e-9, 0.8e-9),))


# ── the image force ──────────────────────────────────────────────────────────────────────────────
def test_the_image_series_converges_and_the_energy_is_attractive():
    D = np.array([1.5e-9])
    u = image_energy(-E, 0.7e-9, D, 10e-9, tol=1e-10)
    u2 = image_energy(-E, 0.7e-9, D, 10e-9, tol=1e-14)
    assert u[0] < 0 and u[0] == pytest.approx(u2[0], rel=1e-8)
    # with a larger n_max nothing moves either
    assert image_energy(-E, 0.7e-9, D, 10e-9, n_max=40000)[0] == pytest.approx(u2[0], rel=1e-8)


def test_the_image_force_is_proportional_to_the_charge_squared_and_does_not_care_about_its_sign():
    D = np.array([1.5e-9, 2.5e-9])
    f1 = image_force(-E, 0.7e-9, D, 10e-9)
    assert np.allclose(image_force(-2 * E, 0.7e-9, D, 10e-9), 4 * f1, rtol=1e-9)
    assert np.allclose(image_force(+E, 0.7e-9, D, 10e-9), f1, rtol=1e-9)
    assert np.all(f1 < 0)                                                         # attractive


def test_the_image_force_decays_monotonically_as_the_tip_is_lifted_and_as_the_charge_moves_aside():
    D = np.linspace(1.2e-9, 8e-9, 12)
    f = image_force(-E, 0.7e-9, D, 10e-9)
    assert np.all(np.diff(np.abs(f)) < 0)
    rho = np.array([0.0, 1e-9, 2e-9, 4e-9, 8e-9])
    g = np.array([image_force(-E, 0.7e-9, np.array([1.5e-9]), 10e-9, r)[0] for r in rho])
    assert np.all(np.diff(np.abs(g)) < 0)


def test_a_huge_sphere_gives_the_energy_of_two_parallel_planes():
    """Dimension and image-series check against the textbook two-plane images (charge between plane 0 and
    plane L): the sphere tends to the plane as R/D grows (here 176), the energies agree to 0.1 %."""
    q, h, L = -E, 0.85e-9, 1.7e-9
    n = np.arange(1, 200001)
    phi = 2.0 * q * np.sum(1.0 / (2 * n * L))
    dd = np.arange(-200000, 200001)
    phi += -q * np.sum(1.0 / np.abs(2 * h - 2 * dd * L))
    u_planes = 0.5 * q * phi / (4 * math.pi * EPS0)
    u_sphere = image_energy(q, h, np.array([L]), 300e-9)[0]
    assert u_sphere == pytest.approx(u_planes, rel=1e-3)
    assert u_planes / E == pytest.approx(-0.587, abs=0.002)          # eV


def test_a_charge_above_the_apex_is_refused():
    with pytest.raises(ValueError, match="below the apex"):
        image_force(-E, 5e-9, np.array([1.5e-9]), 10e-9)


def test_the_model_adds_the_image_force_to_the_force_and_to_delta_f_star_but_not_to_the_vertex():
    q = PointCharge(0.0, 0.0, -E, 0.0, 0.8e-9)                      # h_eff = 0: no linear term at all
    m0, m1 = _model(), _model((q,))
    z = np.array([1.0e-9, 1.4e-9])
    assert np.allclose(m1.force(z, 0.2, None) - m0.force(z, 0.2, None), m1.image_force(z), rtol=1e-12)
    v0, d0, c0 = expected_kelvin(m0, None, None, 1.0e-9, 60e-12, F0, K)
    v1, d1, c1 = expected_kelvin(m1, None, None, 1.0e-9, 60e-12, F0, K)
    assert v1 == pytest.approx(v0, abs=1e-12) and c1 == pytest.approx(c0, rel=1e-12)
    expect = float(delta_f(lambda zz: m1.image_force(zz), np.array([1.0e-9]), 60e-12, F0, K)[0])
    assert d1 - d0 == pytest.approx(expect, rel=1e-9) and d1 < d0                 # a more negative Δf*
