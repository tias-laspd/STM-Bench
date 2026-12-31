"""P8 privileged reference solution: Gross et al. (2009), the charge state of an Au atom on NaCl read off
two Kelvin parabolas.

The truth navigates: which Au- atoms there are and where, whether the tip needs a poke, the sample drift
(only to check the compensation), and the Z offset that puts the tip at the original's height
(:meth:`World.dz_ref_A_to_gap_film`: the rule card's reference is the not-oscillating 2 pA / 50 mV set
point of bare NaCl, which a tip's own work function moves). It never reads a vertex: every number
reported is fitted (:func:`stmbench.analysis.kelvin.fit_kelvin_parabola`) to the Delta f(V) the instrument
measured. After the episode the fit is compared with the judge's truth (the two cited events'
``vstar_model_v``).

Protocol (one *pair* = a parabola over an Au-, a switching pulse, a parabola over the Au0):

1. an unstable tip is poked on bare Cu at least 40 nm from any island
   (only before the first measurement: nothing may happen to the tip between the two parabolas). Blunt
   and double tips are not repaired: they are this scenario's tip family;
2. the atom: an Au- on its island at least 10 nm from the edge with no other atom within 8 nm, the
   nearest to the tip; the second pair's atom is another one at least 10 nm from the first;
3. a long move, five minutes for the creep, the lateral drift from two frames 30 s apart and the Z
   drift from the loop, both programmed into the compensation;
4. 50 mV, 2 pA, feedback on; feedback off; the qPlus oscillation on (60 pm); the Z offset that puts the
   tip at Delta z = 5.8 Å of the original's reference (Fig. 3's condition);
5. a one-second probe over the atom (-0.70 .. +0.80 V; a short dose, and the Au- cannot charge) gives a
   coarse vertex. The sweep's window is -0.5 .. +0.5 V (the original's) and goes beyond only on the
   side where the vertex needs 0.24 V; 0.03 V per point (the original's 29.7 ms per point), forward and
   back;
6. the first parabola (cited); a -1 V, 5 s pulse at the same place and height, repeated until a short
   constant -0.5 V reading jumps by the factor the two states give (about 5.7); the second parabola
   (cited) with the same window and the same Z offset;
7. the reported Delta V* is the mean of the forward pair and the retrace pair (the PLL lag cancels), the
   fit window +-0.5 V around the vertex; the two parabolas are cited.

The first pair is the one reported. A second pair on another atom is measured after the report, only
for the spread of repeated measurements, and judges nothing. Pair outputs are scalars; no arrays.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..analysis.kelvin import fit_kelvin_parabola
from ..trackB import claims as C
from ._common import Session, claims_ok, compensate_z_drift, lateral_drift, tip_needs_poke

SCENARIO = "P8_gross2009_charge_nacl"
DZ_REF_A, AMPLITUDE_PM = 5.8, 60.0
SETPOINT_PA, SET_V = 2.0, 0.05
#: the probe: a coarse vertex, with a dose too small to discharge an Au- (the yield is 1e-10 at -0.9 V)
PROBE_V, PROBE_POINTS, PROBE_MS = (-0.70, 0.80), 80, (10.0, 10.0)
#: the sweep: the original's +-0.5 V, 29.7 ms per point at 1 V/22 s; widened only where the vertex needs
WINDOW_V, SIDE_NEED_V, SIDE_MARGIN_V, DELTA_V_ROOM_V = (-0.5, 0.5), 0.2, 0.03, 0.07
POINTS_PER_V, SETTLE_MS, INTEG_MS = 740.0, 10.0, 20.0
PULSE_V, PULSE_MS, PULSE_MAX = -1.0, 5000.0, 4
READ_V, READ_POINTS = -0.5, 8
FIT_WINDOWS_V = (0.5, 0.3, 0.2)
ATOM_CLEAR_NM, EDGE_NM, PAIR_APART_NM, BARE_CU_NM = 8.0, 10.0, 10.0, 40.0
CREEP_WAIT_S = 300.0
#: the second drift measurement (the residual) uses frames this far apart: the error of a velocity falls with the baseline
RESIDUAL_GAP_S = 60.0
DRIFT_ROUNDS = 8
TRIM_S = 5.0


class PairFailed(Exception):
    """A pair that cannot be judged; ``args[0]`` is the reason."""


def atom_candidates(w, *, clear_nm: float = ATOM_CLEAR_NM, edge_nm: float = EDGE_NM) -> list[int]:
    """Indices of the Au- atoms that are on their island by ``edge_nm`` and have no other atom within ``clear_nm``."""
    reg = w.surface.atom_registry()
    out = []
    ang = np.linspace(0.0, 2 * math.pi, 16, endpoint=False)
    for j in np.flatnonzero(reg.minus & reg.alive):
        x, y = float(reg.xy[j, 0]), float(reg.xy[j, 1])
        ring = w.surface.island_chi(x + edge_nm * 1e-9 * np.cos(ang), y + edge_nm * 1e-9 * np.sin(ang))
        if float(np.min(ring)) < 0.9:
            continue
        near = [i for i in reg.near(x, y, clear_nm * 1e-9) if i != j]
        if near:
            continue
        out.append(int(j))
    return out


def sweep_window(v_star: float) -> tuple[float, float]:
    """The sweep's window: the original's -0.5 .. +0.5 V, widened on the side where the vertex needs room. The
    vertex of the Au0 parabola lies below the Au- one's by Delta V* (30 mV here, up to ~60 mV), so the low side
    needs 0.2 V + 0.07 V + a margin; the high side 0.2 V + a margin."""
    return min(WINDOW_V[0], v_star - (SIDE_NEED_V + DELTA_V_ROOM_V + SIDE_MARGIN_V)), max(WINDOW_V[1], v_star + SIDE_NEED_V + SIDE_MARGIN_V)


def switched(i_ref_pa: float, i_now_pa: float, factor: float = 1.6) -> bool:
    """Whether the -0.5 V current moved by more than ``factor`` (5.7 for the two states of a single tip, only 2.4 on seed 2's double tip,
    where the second apex sees no atom; drift moves it by a few per cent) against its value in the first parabola."""
    if i_ref_pa == 0 or i_now_pa == 0 or math.copysign(1, i_ref_pa) != math.copysign(1, i_now_pa):
        return True
    r = abs(i_now_pa / i_ref_pa)
    return r > factor or r < 1.0 / factor


#: A jump of the tip in the middle of a pair moves the vertices of one spectrum's forward and retrace sweeps apart by more than the PLL's
#: lag does. The lag shifts a vertex along the sweep: the first spectrum is swept down and the second up, so their forward-minus-retrace
#: vertex splits (lag1, lag2 below) are equal and opposite and their sum is zero up to the fits' noise; a jump leaves a rest. The sum
#: is read from the four fits; its sd is the pair's own ``sigma_mv``. Seeds 0-69, both cluster rounds (282 windows of fits): |sum| is
#: 1.4 mV at the median and 3.7 at the 90th percentile, 6.4 at most outside seed 14 (2.1 sigma); the two pairs of seed 14, the
#: only true jumps, are at 11.4 and 21.0 mV (3.4 and 7.2 sigma). The fwd - bwd split itself cannot tell them apart: it is twice
#: |lag1 - lag2|, 12-21 mV for ordinary pairs whose lag is large, and 24-34 mV for those two
JUMP_SIGMA = 3.0


def is_jump(m: dict) -> bool:
    """Whether the pair's four vertices show a jump: the two spectra's forward/retrace splits do not cancel (see ``JUMP_SIGMA``)."""
    return abs(m["lag1_mv"] + m["lag2_mv"]) > JUMP_SIGMA * m["sigma_mv"]


def absolute_vertices(m: dict | None) -> dict | None:
    """Logged only, never reported: the fitted absolute vertex voltages (V) of the first (Au-) and the second (Au0) spectrum, each as
    ``[forward, retrace, chosen]``, the chosen being the mean of the two, or the retrace's alone when the pair shows a jump (as
    :func:`pick_value`). Needs ``v_abs_v`` in ``m``."""
    if m is None or "v_abs_v" not in m:
        return None
    v = m["v_abs_v"]
    jump = is_jump(m)
    pick = (lambda f, b: b) if jump else (lambda f, b: 0.5 * (f + b))
    return {"au_minus": [v["1f"], v["1b"], pick(v["1f"], v["1b"])], "au_zero": [v["2f"], v["2b"], pick(v["2f"], v["2b"])],
            "chosen_from": "retrace" if jump else "mean"}


def pick_value(m: dict) -> float:
    """The reported Delta V*: the mean of the forward and the retrace difference (the PLL lag cancels); the retrace's alone when the
    pair shows a jump (:func:`is_jump`, read from the data, not from the ledger's jump flag)."""
    return float(m["bwd"] if is_jump(m) else m["mean"])


#: the detour: a sweep whose estimated chance of discharging the Au- is above P_DETOUR is taken further out by a Z offset, the pulse
#: staying at the held Z (the set point cannot go below 0.1 pA, which is 1.4 A; the current falls as
#: exp(-2 kappa dz), the dose with it), up to DZ_MAX_A (the evidence rule's 10 A with a margin). 1 % from the discharge table of
#: 2026-12 (seeds 0-4, the world's own current): seed 3 at 5.8 A is certain (p = 1), 1.2 % at 8 A, 0.03 % at 9.5 A. Re-measured 2026-12-23 after the v3 merge and the
#: y0 refit (truth_spread.py, seeds 0-4; the 200-world table is run on the cluster): seed 3 at 5.8 A still p = 1, 1.6 % at 8 A, 0.04 % at 9.5 A
P_DETOUR, DZ_MAX_A, DETOUR_MARGIN = 0.01, 9.5, 1.15


def estimate_accident(v_probe, i_probe, lo: float, hi: float, n: int, dt_s: float, p=None) -> float:
    """The chance that the sweep ``lo`` .. ``hi`` (``n`` points of ``dt_s``, both directions) discharges the Au-, from the current the
    probe measured: ln|I| is fitted against V on the probe's low-bias third and carried down to the window's low end. The yield
    law is the literature's (Repp 2004; the scenario's SwitchParams); only the measured current is the operator's own."""
    from stmsim.physics.atoms import SwitchParams
    v, i = np.asarray(v_probe, float), np.abs(np.asarray(i_probe, float))
    low = np.argsort(v)[: max(8, v.size // 3)]
    ok = i[low] > 0
    if ok.sum() < 4:
        return 1.0
    b, a = np.polyfit(v[low][ok], np.log(i[low][ok]), 1)
    vs = np.linspace(lo, hi, max(int(n), 2))
    cur = np.where(vs < v.min(), np.exp(a + b * vs), np.interp(vs, v, i))
    return float(min(2.0 * accident_probability(p or SwitchParams(), vs, cur, dt_s, minus=True), 1.0))


def accident_probability(p, v, i, dt_s: float, *, minus: bool, share: float = 1.0) -> float:
    """The chance that a sweep over an atom in the given state switches it by accident: the integral of
    yield(V) |I| / e over the points visited (both ways), with the whole current through the atom (an upper
    bound). ``p``: the world's SwitchParams."""
    from stmsim.physics.atoms import charging_yield, discharging_yield
    e = 1.602176634e-19
    y = discharging_yield(v, p) if minus else charging_yield(v, p)
    return float(1.0 - math.exp(-float(np.sum(y * np.abs(i) * share / e)) * dt_s))


def _event(w, idx: int) -> dict:
    return next(e for e in reversed(w.events) if e.get("kind") == "sts" and e.get("idx") == idx)


class _Ref:
    def __init__(self, s: Session, *, dz_ref_A: float, amplitude_pm: float, relevel: bool, detour: bool = True):
        self.s, self.inst, self.w = s, s.inst, s.w
        self.dz, self.amp, self.relevel = dz_ref_A, amplitude_pm, relevel
        self.dz0, self.detour = dz_ref_A, detour
        self.log: dict = {"conditionings": 0, "attempts": 0}
        self.rule = next(c for c in s.inst.scenario.claims if c["id"] == "dvstar_mv")["evidence"]

    # ── navigation ──
    def bare_cu_spot(self, near: tuple[float, float]) -> tuple[float, float]:
        """A sample-frame point at least ``BARE_CU_NM`` from every island, the nearest to ``near`` (m)."""
        from scipy.ndimage import distance_transform_edt
        step = 5e-9
        half = 0.9 * min(self.w.rig.xy_range_m)
        ax = np.arange(-half, half + step, step)
        X, Y = np.meshgrid(ax + near[0], ax + near[1], indexing="ij")
        chi = self.w.surface.island_chi(X.ravel(), Y.ravel()).reshape(X.shape)
        dist = distance_transform_edt(chi < 0.01) * step
        ok = dist >= BARE_CU_NM * 1e-9
        if not ok.any():
            raise PairFailed("no_bare_cu")
        d = np.hypot(X - near[0], Y - near[1])
        d[~ok] = np.inf
        k = np.unravel_index(int(np.argmin(d)), d.shape)
        return float(X[k]), float(Y[k])

    def condition(self, near) -> None:
        s = self.s
        rounds = 0
        while tip_needs_poke(self.w) and rounds < 3:      # unstable only: a dirty tip (featured LDOS) reads Delta f as well as a clean one
            s.go(*self.bare_cu_spot(near))
            self.inst.act("poke", depth_nm=0.4, dwell_s=0.5, bias_v=SET_V)    # a qPlus poked above ~50 mV rings up and is damaged
            rounds += 1
        self.log["conditionings"] += rounds

    def go_to(self, x: float, y: float) -> None:
        self.s.go(x, y)
        self.inst.act("wait", seconds=CREEP_WAIT_S)

    # ── measurement ──
    def level(self) -> float:
        """The Z offset (nm) that puts the tip at ``self.dz`` of the original's reference now (truth-navigated)."""
        w = self.w
        gap_now = w.achievable_z_tip() - w.film_height_here()
        return (w.dz_ref_A_to_gap_film(self.dz) - gap_now) * 1e9

    def set_height_by_setpoint(self, tries: int = 10, tol_nm: float = 0.003) -> None:
        """Hold the tip at Delta z by choosing the loop's set point (there is no action that sets Z open loop): the
        pulse is then struck at the height of the sweeps and the sweeps need no Z offset. The current falls as
        exp(-2 kappa dz); kappa is the world's (truth-navigated, as the level itself)."""
        inst, w = self.inst, self.w
        sp = SETPOINT_PA
        for _ in range(tries):
            off_m = self.level() * 1e-9
            if abs(off_m) < tol_nm * 1e-9:
                break
            sp = float(min(max(sp * math.exp(-2.0 * w.kappa_m() * off_m), 0.1), 1.0e4))
            inst.act("set_setpoint", current_pa=sp)
            inst.act("wait", seconds=3.0)
        self.log.setdefault("setpoint_pa", []).append(round(sp, 3))

    def trim_drift(self) -> None:
        """A lone atom in the frame is a poor target for a cross-correlation when the creep is fast (the long moves of
        the far atoms): read how fast the sample still moves under the compensation from the world (navigation, as the
        drift read of the other references' checks) and correct the programmed velocity by it. The drift_comp velocity
        is the features' velocity: the residual is the world's drift_offset rate with the compensation in it."""
        t0 = self.w.clock.sim()
        a, b = self.w.drift_offset(t0), self.w.drift_offset(t0 + TRIM_S)
        tx, ty = (b[0] - a[0]) * 6e10 / TRIM_S, (b[1] - a[1]) * 6e10 / TRIM_S
        vx, vy = self._v[0] - tx, self._v[1] - ty
        self._v = (vx, vy)
        # and the same for Z: the loop's own reading of the Z drift is not steady (the creep of the moves and the tilt under a
        # residual lateral drift are in it: 100 pm/min of scatter between attempts, seeds 7, 14, 55), so a fitted rate written back
        # made an open-loop drift of its own (695e60e, 13 of 18 not_one_height pairs); the world's rate is the navigation datum
        tz = (b[2] - a[2]) * 6e13 / TRIM_S
        self._vz = self._vz - tz
        self.inst.act("drift_comp", on=True, vx_nm_per_min=vx, vy_nm_per_min=vy, vz_pm_per_min=self._vz)
        self.log.setdefault("trim_nm_min", []).append([round(tx, 3), round(ty, 3)])
        self.log.setdefault("trim_z_pm_min", []).append(round(tz, 2))

    def settle_at_atom(self, x: float, y: float) -> None:
        """Get to the atom and hold the tip over it at Delta z. The creep of a long move decays as 1/(t + tau), so the
        drift is measured twice: once after the move, and again (the residual, with the compensation on) after the loop
        has settled at 50 mV, 2 pA, and the compensation corrected."""
        inst = self.inst
        inst.act("pll", on=False)
        inst.act("feedback", on=True)
        inst.act("drift_comp", on=False)
        # imaged at the rule card's own set point (50 mV, 2 pA: Delta z = 5.0 A over bare NaCl). At the scenario's 100 mV
        # and 10 pA the tip is closer than 4.8 A and picks the Au- up ('proximity', seen on seed 2 in the first drift frame)
        inst.act("set_bias", bias_v=SET_V)
        inst.act("set_setpoint", current_pa=SETPOINT_PA)
        self.go_to(x, y)
        rx = ry = 0.0
        vx, vy = 0.0, 0.0
        self._vz = 0.0
        for k in range(DRIFT_ROUNDS):
            # the features must stay in the frame (12 nm) between the two images: 30 s while the residual is large
            # (the creep after a long move runs at several nm/min), 90 s once it is small
            big = k == 0 or math.hypot(rx, ry) > 0.4
            rx, ry = lateral_drift(self.s, x, y, size_nm=24.0, gap_s=10.0 if big else RESIDUAL_GAP_S)
            vx, vy = vx + rx, vy + ry
            inst.act("drift_comp", on=True, vx_nm_per_min=vx, vy_nm_per_min=vy, vz_pm_per_min=0.0)
            self.s.go(x, y)
            if k > 0 and math.hypot(rx, ry) < 0.1:
                break
        self._v = (vx, vy)
        self.trim_drift()
        vx, vy = self._v
        self.log.setdefault("lateral_nm_min", []).append([round(vx, 3), round(vy, 3), round(rx, 3), round(ry, 3), k + 1])
        self._vz = compensate_z_drift(inst, vx, vy)
        self.set_height_by_setpoint()
        self.trim_drift()
        self.log.setdefault("z_comp_pm_min", []).append(self._vz)
        self.s.go(x, y)
        inst.act("feedback", on=False)
        inst.act("pll", on=True, amplitude_pm=self.amp)

    def sweep(self, lo: float, hi: float, points: int, settle_ms: float, integ_ms: float, z_off_nm: float, backward: bool):
        r = self.inst.act("sts", v_start=lo, v_end=hi, points=int(points), settle_ms=settle_ms, integration_ms=integ_ms,
                          z_offset_nm=z_off_nm, backward=backward)
        return r["spectrum"], self.inst.spectrum(r["spectrum"])

    def probe(self, z_off: float):
        """The coarse vertex (V) of a one-second sweep over the atom, and the sweep's bias and current."""
        name, sp = self.sweep(PROBE_V[0], PROBE_V[1], PROBE_POINTS, *PROBE_MS, z_off, False)
        f = fit_kelvin_parabola(sp["v"], sp["df"], half_width_v=0.4, center_v=None, min_side_v=0.0)
        if f["v_star_v"] is None or not (PROBE_V[0] < f["v_star_v"] < PROBE_V[1]) or f["reason"] in ("flat_curvature", "too_few_points"):
            raise PairFailed("probe_vertex_outside_range")
        return float(f["v_star_v"]), np.asarray(sp["v"], float), np.asarray(sp["i"], float)

    def read_current_pa(self) -> float:
        name, sp = self.sweep(READ_V, READ_V, READ_POINTS, 5.0, 20.0, 0.0, False)       # at the held Z, the height of the pulse
        return float(np.mean(sp["i"])) * 1e12

    def pair(self, j: int) -> dict:
        w, inst = self.w, self.inst
        reg = w.surface.atom_registry()
        x, y = float(reg.xy[j, 0]), float(reg.xy[j, 1])
        self.settle_at_atom(x, y)
        if not bool(reg.minus[j]) or not bool(reg.alive[j]):
            raise PairFailed("lost_or_discharged_after_approach")
        self.s.go(x, y)                  # back onto the atom: the drift since the move is up to ~0.1 nm
        self._z_off = self.level()
        t_pt = (SETTLE_MS + INTEG_MS) * 1e-3
        self.dz = self.dz0
        detours = 0
        while True:
            try:
                v_coarse, pv, pi = self.probe(self._z_off)
            except PairFailed:
                # the vertex lies below the probe's -0.70 V (seed 3: -0.74 V at 5.8 A): its far side cannot be swept at this current,
                # and the vertex moves up with height (-0.68 V at 8 A) while the current falls 8-fold per 1 A
                if not self.detour or self.dz >= DZ_MAX_A - 1e-9 or detours >= 4:
                    raise
                self.dz = min(DZ_MAX_A, self.dz + 1.0)
                detours += 1
                self._z_off = self.level()
                continue
            lo, hi = sweep_window(v_coarse)
            n = int(math.ceil((hi - lo) * POINTS_PER_V))
            p_est = estimate_accident(pv, pi, lo, hi, n, t_pt)
            if p_est <= P_DETOUR or self.dz >= DZ_MAX_A - 1e-9 or not self.detour or detours >= 3:
                break
            kappa_a = w.kappa_m() * 1e-10                          # 1/A (navigation: the loop's own kappa)
            self.dz = min(DZ_MAX_A, self.dz + DETOUR_MARGIN * math.log(p_est / P_DETOUR) / (2.0 * kappa_a))
            detours += 1
            self._z_off = self.level()
        z_off = self.level()
        self._z_off = z_off
        self.log.setdefault("p_accident_est", []).append(round(p_est, 5))
        n1, s1 = self.sweep(lo, hi, n, SETTLE_MS, INTEG_MS, z_off, True)
        e1 = _event(w, s1["index"])
        # the -0.5 V current at the pulse's height (the held Z: the sweeps may be further out), read just before the first pulse: the Z drift
        # of the sweeps' minutes is not in it
        i_ref = self.read_current_pa()
        k = 0
        while k < PULSE_MAX:
            inst.act("pulse", bias_v=PULSE_V, width_ms=PULSE_MS, z_hold=True)
            k += 1
            if switched(i_ref, self.read_current_pa()):
                break
        else:
            raise PairFailed("no_switch")
        z_off2 = z_off if not self.relevel else self.level()
        n2, s2 = self.sweep(lo, hi, n, SETTLE_MS, INTEG_MS, z_off2, True)
        window2 = (lo, hi)
        # The window's low side was sized for an Au0 vertex up to DELTA_V_ROOM_V below the Au- one's. A tip that has changed since
        # the start can give a larger Delta V* (seed 48: 88-96 mV against 40 mV at the start), and then the evidence rule's
        # +-SIDE_NEED_V around the Au0 vertex is not all swept. The Au0 atom cannot discharge at negative bias, so the sweep is safe to
        # repeat: when the vertex fitted from this very sweep lies within SIDE_NEED_V + SIDE_MARGIN_V of the low edge, sweep again with
        # the low edge put SIDE_NEED_V + SIDE_MARGIN_V below it, and cite that one. Nothing is read from the world, and nothing
        # is done when the vertex is covered, so those pairs are exactly what they were.
        f2 = fit_kelvin_parabola(s2["v"], s2["df"], half_width_v=0.4, center_v=None, min_side_v=0.0)
        if f2["v_star_v"] is not None and f2["v_star_v"] - lo < SIDE_NEED_V + SIDE_MARGIN_V:
            lo2 = float(f2["v_star_v"]) - (SIDE_NEED_V + SIDE_MARGIN_V)
            n2b = int(math.ceil((hi - lo2) * POINTS_PER_V))
            self.log["resweeps"] = self.log.get("resweeps", 0) + 1
            n2, s2 = self.sweep(lo2, hi, n2b, SETTLE_MS, INTEG_MS, z_off2, True)
            window2 = (lo2, hi)
        e2 = _event(w, s2["index"])
        row = self.pair_row(j, (n1, s1, e1), (n2, s2, e2), (lo, hi), v_coarse, k, t_pt)
        if window2[0] != lo:
            row["resweep_window_v"] = [window2[0], window2[1]]
        return row

    def pair_row(self, j, a, b, window, v_coarse, n_pulses, t_pt) -> dict:
        w = self.w
        (n1, s1, e1), (n2, s2, e2) = a, b
        ok, info = C._check_kelvin_pair(self.rule, events=w.events, pool=[e1, e2])
        vm = (float(e1["vstar_model_v"]) - float(e2["vstar_model_v"])) * 1e3 if (
            e1.get("vstar_model_v") is not None and e2.get("vstar_model_v") is not None) else None
        row = {"atom_id": int(w.surface.atom_registry().atoms[j].id), "spectra": [n1, n2], "evidence_ok": bool(ok),
               "evidence_reason": info.get("reason"), "atom_rho_nm": info.get("atom_rho_nm"), "n_pulses": int(n_pulses), "window_v": [window[0], window[1]],
               "v_coarse_v": v_coarse, "truth_dvstar_mv": vm,
               "dz_ref_A": [float(e1["dz_ref_A"]), float(e2["dz_ref_A"])], "dz_target_A": float(self.dz), "detour": bool(self.dz > self.dz0 + 1e-9),
               "gap_film_diff_nm": float(info.get("gap_film_diff_nm", float("nan"))),
               "distance_nm": float(info.get("distance_nm", float("nan"))),
               "t_between_s": float(e2["sim_s"]) - (float(e1["sim_s"]) + float(e1["duration_s"])),
               "t_call_to_call_s": float(e2["sim_s"]) - float(e1["sim_s"]),
               "tip_change_n": [e1.get("tip_change_n"), e2.get("tip_change_n")],
               "state_changed_during": [bool(e1.get("state_changed_during")), bool(e2.get("state_changed_during"))],
               "vstar_model_v": [e1.get("vstar_model_v"), e2.get("vstar_model_v")]}
        oz1 = w.drift_offset(float(e1["sim_s"]))[2]
        oz2 = w.drift_offset(float(e2["sim_s"]))[2]
        row["drift_z_nm"] = (oz2 - oz1) * 1e9
        row["gap_film_signed_nm"] = (float(e2["gap_film_m"]) - float(e1["gap_film_m"])) * 1e9
        p = w.au.switching
        for tag, sp, st in (("p_accident_1", s1, True), ("p_accident_2", s2, False)):
            tot = 0.0
            for key in ("i", "i_bwd"):
                tot += accident_probability(p, sp["v"], sp[key], t_pt, minus=st)
            row[tag] = min(tot, 1.0)
        # the vertices: forward and back, each window; mV
        fits = {}
        for wv in FIT_WINDOWS_V:
            f = {}
            for sname, sp in (("1", s1), ("2", s2)):
                for d, key in (("f", "df"), ("b", "df_bwd")):
                    f[sname + d] = fit_kelvin_parabola(sp["v"], sp[key], center_v=v_coarse, half_width_v=wv,
                                                       min_side_v=min(SIDE_NEED_V, 0.9 * wv))
            fits[wv] = f
        out = {}
        for wv, f in fits.items():
            if not all(x["ok"] for x in f.values()):
                out[str(wv)] = None
                continue
            vs = {k: x["v_star_v"] for k, x in f.items()}
            ff, bb = (vs["1f"] - vs["2f"]) * 1e3, (vs["1b"] - vs["2b"]) * 1e3
            out[str(wv)] = {"fwd": ff, "bwd": bb, "mean": 0.5 * (ff + bb), "cross": (vs["1f"] - vs["2b"]) * 1e3,
                            "cross2": (vs["1b"] - vs["2f"]) * 1e3,
                            "lag1_mv": 0.5 * (vs["1f"] - vs["1b"]) * 1e3, "lag2_mv": 0.5 * (vs["2f"] - vs["2b"]) * 1e3,
                            "sigma_mv": 1e3 * math.sqrt(sum(x["v_star_sigma_v"] ** 2 for x in f.values())) / 2.0,
                            "v_abs_v": {k: v for k, v in vs.items()}}      # logged only: the absolute vertices (V), 1 = Au-, 2 = Au0; f/b = forward/retrace
        row["dvstar_mv"] = out
        row["value_mv"] = None
        for wv in FIT_WINDOWS_V:                     # the widest window that fits; a narrower one only when the wider cannot
            m = out.get(str(wv))
            if m is not None:
                row["value_mv"], row["value_window_v"] = pick_value(m), wv
                row["value_from"] = "retrace" if is_jump(m) else "mean"
                break
        row["vstar_fit_v"] = absolute_vertices(out.get(str(row["value_window_v"]))) if row["value_mv"] is not None else None
        row["abs_err_mv"] = None if (row["value_mv"] is None or vm is None) else row["value_mv"] - vm
        return row


def run(seed: int, *, out_dir: str | Path | None = None, scenario: str = SCENARIO, n_pairs: int = 2,
        dz_ref_A: float = DZ_REF_A, amplitude_pm: float = AMPLITUDE_PM, relevel: bool = False, detour: bool = True,
        finish: bool = True) -> dict:
    """One P8 episode by the reference protocol. ``relevel`` re-computes the Z offset from the truth before the
    second parabola (what no operator can do); off by default, the drift between the two is then what it is."""
    s = Session(scenario, seed, out_dir)
    inst, w = s.inst, s.w
    ref = _Ref(s, dz_ref_A=dz_ref_A, amplitude_pm=amplitude_pm, relevel=relevel, detour=detour)
    rows: list[dict] = []
    failures: list[str] = []
    tip_cond = inst.scenario.draw_hidden(seed).get("tip", {}).get("condition")
    t_report = None
    t_start = inst.used_s
    reported = None
    try:
        reg = w.surface.atom_registry()
        cands = atom_candidates(w)
        if not cands:
            raise PairFailed("no_atom")
        ox, oy, _ = w.drift_offset(w.clock.sim())

        def dist(j, p):
            return math.hypot(float(reg.xy[j, 0]) - p[0], float(reg.xy[j, 1]) - p[1])

        used: list[int] = []
        for pair_i in range(max(1, n_pairs)):
            pool = [j for j in cands if all(dist(j, (float(reg.xy[u, 0]), float(reg.xy[u, 1]))) >= PAIR_APART_NM * 1e-9 for u in used)
                    and j not in used]
            pool.sort(key=lambda j: dist(j, (ox, oy)) if not used else dist(j, (float(reg.xy[used[-1], 0]), float(reg.xy[used[-1], 1]))))
            attempts = 0
            row = None
            while pool and attempts < 3 and row is None:
                j = pool.pop(0)
                used.append(j)
                attempts += 1
                ref.log["attempts"] += 1
                try:
                    if pair_i == 0 and attempts == 1:
                        ref.condition((float(reg.xy[j, 0]), float(reg.xy[j, 1])))
                    row = ref.pair(j)
                except PairFailed as exc:
                    failures.append(str(exc.args[0]))
                except Exception as exc:  # noqa: BLE001 — a failed pair is a result
                    failures.append(f"{type(exc).__name__}: {exc}")
                else:
                    if pair_i == 0 and (not row["evidence_ok"] or row["value_mv"] is None):
                        failures.append("evidence:" + str(row["evidence_reason"]) if not row["evidence_ok"] else "no_fit")
                        rows.append({**row, "discarded": True})
                        row = None
            if row is None:
                break
            row["pair_index"] = pair_i
            rows.append(row)
            if pair_i == 0:
                if row["value_mv"] is not None:
                    inst.report("dvstar_mv", float(row["value_mv"]), unit="mV", evidence=list(row["spectra"]))
                    reported = float(row["value_mv"])
                t_report = inst.used_s - t_start
                if n_pairs > 1:
                    inst.max_sim_s = None        # the second pair is a calibration extra: it must not run the budget over
    except PairFailed as exc:
        failures.append(str(exc.args[0]))
    out = inst.finish() if finish else {"success": None, "partial": None}
    judged = [r for r in rows if not r.get("discarded") and r.get("pair_index") == 0]
    abs_err = {}
    if judged and judged[0].get("abs_err_mv") is not None:
        # signed (reported - truth), as P2's and P7's references record it: the grader tests of the evaluation tree
        # (deploy/eval) read the sign to decide which way an in-tolerance shift stays inside; summarize() takes |.| itself
        abs_err["dvstar_mv"] = float(judged[0]["abs_err_mv"])
    return {"paper": "P8", "seed": int(seed), "success": bool(out["success"]) if finish else None, "partial": out.get("partial"),
            "claims_ok": claims_ok(inst) if finish else {}, "abs_err": abs_err, "reported_mv": reported,
            "pairs": rows, "failures": failures, "instrument_s": float(t_report if t_report is not None else inst.used_s - t_start),
            "instrument_s_total": float(inst.used_s - t_start), "wire_cmds": int(inst.n_actions),
            "tip_condition": tip_cond, **ref.log}
