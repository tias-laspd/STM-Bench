"""The Kelvin-parabola fit: vertex, window, refusals, and the lag-free mean of a sweep and its retrace."""
from __future__ import annotations

import numpy as np

from stmbench.analysis.kelvin import fit_kelvin_parabola, lag_free_vertex


def _sweep(vs=0.123, dfs=-1.5, c=-2.3, lo=-0.5, hi=0.7, n=300, sigma=0.0, seed=0):
    v = np.linspace(lo, hi, n)
    return v, dfs + c * (v - vs) ** 2 + np.random.default_rng(seed).normal(0, sigma, n)


def test_a_clean_parabola_is_recovered_exactly():
    v, y = _sweep()
    r = fit_kelvin_parabola(v, y, min_side_v=0.2)
    assert r["ok"] and abs(r["v_star_v"] - 0.123) < 1e-9 and abs(r["df_star_hz"] + 1.5) < 1e-9
    assert abs(r["curv_hz_v2"] + 2.3) < 1e-9


def test_noisy_vertex_is_within_its_own_uncertainty():
    errs = []
    for s in range(40):
        v, y = _sweep(sigma=0.08, seed=s)
        r = fit_kelvin_parabola(v, y, min_side_v=0.2)
        assert r["ok"]
        errs.append((r["v_star_v"] - 0.123) / r["v_star_sigma_v"])
    assert abs(np.mean(errs)) < 0.5 and 0.6 < np.std(errs) < 1.5


def test_a_window_follows_the_vertex_and_ignores_a_far_distortion():
    v, y = _sweep(lo=-1.0, hi=1.0)
    y = y + np.where(v > 0.65, 3.0 * (v - 0.65) ** 3 * 50, 0.0)          # not a parabola far from the vertex
    wide = fit_kelvin_parabola(v, y)
    near = fit_kelvin_parabola(v, y, center_v=0.0, half_width_v=0.3, min_side_v=0.2)
    assert near["ok"] and abs(near["v_star_v"] - 0.123) < 2e-3 and abs(wide["v_star_v"] - 0.123) > abs(near["v_star_v"] - 0.123)


def test_refusals():
    v, y = _sweep()
    assert fit_kelvin_parabola(v[:5], y[:5])["reason"] == "too_few_points"
    assert fit_kelvin_parabola(v, np.full_like(v, 1.0))["reason"] == "flat_curvature"
    # vertex too near the end of the data for 0.2 V on each side
    v2, y2 = _sweep(vs=0.6, hi=0.7)
    assert fit_kelvin_parabola(v2, y2, center_v=0.6, half_width_v=0.5, min_side_v=0.2)["reason"] == "vertex_not_bracketed"
    # vertex far outside the data
    v3, y3 = _sweep(vs=2.0)
    assert not fit_kelvin_parabola(v3, y3)["ok"]
    # curvature lost in the noise
    v4, y4 = _sweep(c=-0.01, sigma=0.5)
    assert fit_kelvin_parabola(v4, y4)["reason"] in ("curvature_not_resolved", "vertex_outside_data", "flat_curvature")
    # NaN points are dropped
    y5 = y.copy(); y5[::7] = np.nan
    assert fit_kelvin_parabola(v, y5)["ok"]


def test_the_mean_of_a_sweep_and_its_retrace_cancels_the_lag():
    lag = 0.0007
    v, _ = _sweep()
    f = 0.0 - 2.3 * (v - (0.123 + lag)) ** 2           # the vertex trails the voltage going up ...
    b = 0.0 - 2.3 * (v - (0.123 - lag)) ** 2           # ... and leads it coming back
    r = lag_free_vertex(v, f, v, b, min_side_v=0.2)
    assert r["ok"] and abs(r["v_star_v"] - 0.123) < 1e-9 and abs(r["lag_v"] - lag) < 1e-9
    assert not lag_free_vertex(v, f, v[:4], b[:4])["ok"]
