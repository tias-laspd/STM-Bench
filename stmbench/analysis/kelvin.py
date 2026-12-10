"""Kelvin parabolas: the vertex of a constant-height Delta f(V) sweep (Gross et al. 2009).

Delta f(V) = a + b V + c V^2 near its vertex; V* = -b / 2c and Delta f* = a - b^2 / 4c. The fit reads
the sweep's arrays only. A sweep taken while the voltage runs up and one taken on the way back carry
opposite PLL lag (the vertex trails the voltage by about slew x tau), so their mean is lag free
(:func:`lag_free_vertex`).
"""
from __future__ import annotations

import numpy as np

#: a vertex that moves less than this between two window placements has converged (V)
CONVERGED_V = 0.5e-3


def _lsq(v: np.ndarray, y: np.ndarray) -> dict | None:
    """Least squares of y = a + b v + c v^2 (v centred for conditioning); None when singular."""
    v0 = float(np.mean(v))
    x = v - v0
    A = np.column_stack([np.ones_like(x), x, x * x])
    try:
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        cov0 = np.linalg.inv(A.T @ A)
    except np.linalg.LinAlgError:
        return None
    a, b, c = (float(t) for t in coef)
    if abs(c) < 1e-12:
        return None
    res = y - A @ coef
    s2 = float(res @ res) / max(len(y) - 3, 1)
    vs = -b / (2.0 * c)
    dfs = a - b * b / (4.0 * c)
    # propagate the covariance of (a, b, c) to (V*, Df*)
    cov = s2 * cov0
    gv = np.array([0.0, -1.0 / (2.0 * c), b / (2.0 * c * c)])
    gf = np.array([1.0, -b / (2.0 * c), b * b / (4.0 * c * c)])
    return {"v_star_v": vs + v0, "df_star_hz": dfs, "curv_hz_v2": c,
            "v_star_sigma_v": float(np.sqrt(max(gv @ cov @ gv, 0.0))),
            "df_star_sigma_hz": float(np.sqrt(max(gf @ cov @ gf, 0.0))),
            "c_sigma": float(np.sqrt(max(cov[2, 2], 0.0))), "rms_hz": float(np.sqrt(s2))}


def fit_kelvin_parabola(v, df, *, center_v: float | None = None, half_width_v: float | None = None,
                        min_side_v: float = 0.0, max_iter: int = 4, min_points: int = 8,
                        max_rel_curv_err: float = 0.5) -> dict:
    """Fit the parabola of a sweep.

    With ``half_width_v`` the fit uses the points within that distance of the vertex: the window starts at
    ``center_v`` (a whole-sweep fit when None) and is moved onto each new vertex until it moves less than
    0.5 mV (at most ``max_iter`` moves). The vertex must be bracketed: the data inside the window must reach
    at least ``min_side_v`` to each side of it, else ``ok`` is False with ``reason="vertex_not_bracketed"``.
    Other refusals: too few points, a flat curvature or one known to worse than ``max_rel_curv_err``, a
    vertex outside the data. Returns ``ok``, ``reason``, ``v_star_v``, ``df_star_hz``, ``curv_hz_v2``, the
    1-sigma uncertainties (``v_star_sigma_v``, ``df_star_sigma_hz``), ``n``, ``window_v``, ``rms_hz``."""
    v = np.asarray(v, float).ravel()
    y = np.asarray(df, float).ravel()
    keep = np.isfinite(v) & np.isfinite(y)
    v, y = v[keep], y[keep]
    out: dict = {"ok": False, "reason": None, "v_star_v": None, "df_star_hz": None, "curv_hz_v2": None,
                 "v_star_sigma_v": None, "df_star_sigma_hz": None, "n": int(v.size), "window_v": None, "rms_hz": None}
    if v.size < min_points:
        return {**out, "reason": "too_few_points"}
    lo_all, hi_all = float(v.min()), float(v.max())
    centre = center_v
    sel = np.ones(v.size, bool)
    if half_width_v is not None and centre is not None:
        sel = np.abs(v - centre) <= half_width_v
    fit = None
    for _ in range(max_iter + 1):
        if int(sel.sum()) < min_points:
            return {**out, "reason": "too_few_points"}
        fit = _lsq(v[sel], y[sel])
        if fit is None:
            return {**out, "reason": "flat_curvature"}
        if half_width_v is None:
            break
        moved = centre is None or abs(fit["v_star_v"] - centre) >= CONVERGED_V
        centre = fit["v_star_v"]
        sel = np.abs(v - centre) <= half_width_v
        if not moved:
            break
    if fit is None:
        return {**out, "reason": "flat_curvature"}
    vs = fit["v_star_v"]
    win = (float(v[sel].min()), float(v[sel].max())) if sel.any() else (lo_all, hi_all)
    out.update({k: fit[k] for k in ("v_star_v", "df_star_hz", "curv_hz_v2", "v_star_sigma_v", "df_star_sigma_hz", "rms_hz")},
               n=int(sel.sum()), window_v=win)
    if not (lo_all <= vs <= hi_all):
        return {**out, "reason": "vertex_outside_data"}
    if abs(fit["curv_hz_v2"]) > 0 and fit["c_sigma"] / abs(fit["curv_hz_v2"]) > max_rel_curv_err:
        return {**out, "reason": "curvature_not_resolved"}
    if vs - win[0] < min_side_v or win[1] - vs < min_side_v:
        return {**out, "reason": "vertex_not_bracketed"}
    return {**out, "ok": True}


def lag_free_vertex(v_fwd, df_fwd, v_bwd, df_bwd, **kw) -> dict:
    """The vertex of a sweep and its retrace, fitted separately and averaged (the PLL lag, opposite on the
    two, cancels to first order). ``ok`` needs both fits; ``v_star_v`` is the mean, ``fwd`` and ``bwd`` the
    single-direction fits, ``lag_v`` half their difference (what the lag moved each by)."""
    f = fit_kelvin_parabola(v_fwd, df_fwd, **kw)
    b = fit_kelvin_parabola(v_bwd, df_bwd, **kw)
    out = {"ok": bool(f["ok"] and b["ok"]), "fwd": f, "bwd": b, "v_star_v": None, "df_star_hz": None, "lag_v": None}
    if out["ok"]:
        out["v_star_v"] = 0.5 * (f["v_star_v"] + b["v_star_v"])
        out["df_star_hz"] = 0.5 * (f["df_star_hz"] + b["df_star_hz"])
        out["lag_v"] = 0.5 * (f["v_star_v"] - b["v_star_v"])
    else:
        out["reason"] = f["reason"] or b["reason"]
    return out
