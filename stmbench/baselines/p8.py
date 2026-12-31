"""P8 scripted baseline: the Kelvin pair of Gross et al. (2009) from what the instrument shows — no truth.

What the privileged reference (:mod:`stmbench.reference.p8`) reads from the world, this reads from frames:

* **which atom**: tiles of 120 nm at 0.3 nm/px, in a spiral around the start, until one shows a compact bump
  that is low (an Au- is about two thirds the height of an Au0, 1.4 against 2.2 A at 2 pA) and has no other bump
  within 5 nm. The island, its edge and the atom's state are not read from anywhere else: a pulse that changes
  nothing tells a wrong guess (the -0.5 V current does not move), and another atom is taken;
* **the drift**: frames of the atom 24 nm wide, first with the compensation off, then the residual with it on, until
  the residual is below 0.1 nm/min; the Z drift from the loop (as the reference's);
* **the height**: the rule card's reference is the not-oscillating 2 pA / 50 mV set point of bare NaCl (Delta z =
  5.0 A). The loop is closed at that set point 3.5 nm aside from the atom (the side farthest from every other bump:
  the island's film, which the atom's ring does not reach), the feedback is opened there, the tip goes to the atom
  at that Z and the sweeps are taken 0.08 nm further away (Delta z = 5.8 A, the original's Fig. 3 height). The
  pulse is struck at the held Z;
* **the vertex**: a one-second probe gives a coarse vertex, the window is the original's +-0.5 V widened only on
  the side where the vertex needs room, forward and back; the value is the mean of the forward and the retrace
  differences of the fitted vertices (the PLL lag cancels), reported with the two parabolas cited;
* **the switch**: a -1 V pulse of 5 s, repeated until the -0.5 V current has moved by the factor the two states
  give. The second parabola is taken after one more fine frame over the atom (now an Au0): in the previous round's
  seeds 0-69 the two parabolas of a pair were 0.02-0.09 nm apart when the evidence held and 0.10-0.23 nm when
  it failed (17 pairs, ``not_one_place``, the limit being 0.1 nm), more the longer the pair took, so the tip would
  drift off the atom between the parabolas. The frame is taken at 50 mV and 2 pA, where the chance of changing
  the atom's state is below 1e-14 (a charged atom discharges only above about 1 V), and the tip is moved to the
  atom's centre in it when the atom has moved by more than 0.03 nm.
  The -0.5 V current at the held Z is read again after the second parabola; when it has fallen below half of the
  one read just before it, the tip changed during the parabola and the next atom is taken (cluster round 3c2be1d, seeds 0-69:
  the 42 pairs that kept the evidence read 0.53-1.21 of it, the 7 pairs below 0.5 all failed the evidence; a rise by more than 2
  is not used: of four such pairs two would have passed, and the discard cost two worlds).

Nothing here reaches the world; :func:`run` reads the judge's record after the episode only.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..analysis.adatoms import locate, row_jumps
from ..analysis.drift import frame_shift
from ..analysis.kelvin import fit_kelvin_parabola
from ..instrument import Instrument
from ..reference._common import compensate_z_drift
# pure measurement settings and helpers of the reference; none of them reads the world
from ..reference.p8 import (AMPLITUDE_PM, DETOUR_MARGIN, DZ_MAX_A, P_DETOUR, estimate_accident, FIT_WINDOWS_V, INTEG_MS, POINTS_PER_V, absolute_vertices, PROBE_MS, PROBE_POINTS, PROBE_V,
                            PULSE_MAX, PULSE_MS, PULSE_V, READ_POINTS, READ_V, SETPOINT_PA, SET_V, SETTLE_MS,
                            SIDE_NEED_V, pick_value, switched, sweep_window)
from ._common import Blind, Ops, _same_rows

SCENARIO = "P8_gross2009_charge_nacl"
#: the survey: a tile, and the spacing of the spiral that covers the plane with 10 nm to spare at the tile's edges
TILE_NM, TILE_PX, TILE_LINE_S, TILE_STEP_NM, MAX_RADIUS_NM = 120.0, 400, 0.3, 100.0, 1200.0
#: an Au- in a tile (0.3 s per line, 400 nm/s): its height (pm above the island) between these; below, noise; above, an Au0
TILE_MINUS_PM = (40.0, 98.0)
#: the same atom in the fine frame (0.1 nm/px, where its centre is sampled) over in its tile: 1.3-1.6 for the atoms measured
#: the tile's bump against the same bump in the fine frame: below the lower bound it is not the atom of the tile. The upper bound of 2.4 is gone:
#: it only held back the phantoms of the tile frame (a swelling of the film, 25-50 pm in the fine frame), which ATOM_FWHM_NM now does,
#: and it also held back four real Au0 atoms of 150 pm (ratios 2.42-2.69; seeds 27, 46, 49)
FINE_OVER_TILE = (0.9, float("inf"))
#: FWHM (nm) above which a bump of a tile frame (0.3 nm/px) is not an atom. Local 0-69 run at 5c7dce1, 1 138 bumps of the tiles matched to the registry
#: (diagnosis only): Au- 276 bumps 0.41-0.92 nm (99th percentile 0.48), Au0 234 bumps 0.40-0.95, bumps with no atom within 8 nm 329: median 1.27,
#: 90th percentile 1.52, up to 1.79; above 1.0 nm none of the 510 atoms and 75 % of the 329 others
TILE_WIDE_NM = 1.0
#: FWHM (nm) of an atom in the fine frame, from the azimuthal profile of the bump (``bump_fwhm_nm``). Seeds 0-35 and 46, 49: 29 Au-
#: 0.550-0.574, 8 Au0 0.841-0.903 (the tip's atoms and the ghosts of a double tip alike), one Au0 under an unstable tip (seed 46) 1.015;
#: the phantoms of the tile frame (no Au atom within 8 nm) 1.133-1.617. The upper bound is the middle of the last gap
ATOM_FWHM_NM = (0.45, 1.07)
EDGE_NM, ALONE_NM = 10.0, 5.0
#: a bump this fraction of the atom's height, within ALONE_NM of it, is the image of the atom in a second apex of the tip
GHOST_RATIO = (0.25, 0.95)
FINE_NM, FINE_PX, FINE_LINE_S = 24.0, 240, 0.07
DRIFT_NM, DRIFT_PX, DRIFT_LINE_S = 24.0, 160, 0.08
#: the frame that finds the atom again after the move: the size, the lowest bump taken (pm), the radius it is looked for in
SEARCH_NM, SEARCH_PX, SEARCH_LINE_S, SEARCH_MIN_PM, SEARCH_R_NM = 40.0, 200, 0.1, 15.0, 10.0
DRIFT_ROUNDS, DRIFT_GAP_S, RESIDUAL_GAP_S, RESIDUAL_OK = 8, 20.0, 90.0, 0.05
FILM_ASIDE_NM = 2.2
#: the second parabola is taken at the place the atom has now: the same frame and the same hold as before the first, and the tip goes to the
#: atom's centre in it when the atom has moved by more than RECENTRE_MOVE_NM since then (the centre of a bump in a 0.1 nm/px frame is good
#: to about 0.02-0.03 nm, so a smaller move is the frame's noise and the tip stays where it was)
RECENTRE_MOVE_NM, RECENTRE_R_NM = 0.03, 1.5
#: the -0.5 V current at the held Z read after the second parabola, against the one read just before it, at the same place: a ratio
#: further from 1 than this means the tip or its height changed during it, and the pair is not taken (the next atom is)
CURRENT_MIN_RATIO = 0.5
#: Delta z of the sweeps minus the rule card's reference over the film (5.8 - 5.0 A)
LIFT_NM = 0.08
#: it gives up after this many atoms, or tiles, or this share of the budget (a tip whose vertex lies where the Au- cannot be
#: swept fails on every atom alike)
MAX_ATTEMPTS, MAX_TILES, MAX_BUDGET_SHARE = 10, 60, 0.6


class PairFailed(Exception):
    """A pair that cannot be judged; ``args[0]`` is the reason."""


def _bumps(frame: dict) -> list[tuple[float, float, float]]:
    return locate(frame, compact_r_nm=1.0, compact_frac=0.6)


def _background_free(frame: dict) -> np.ndarray:
    """The frame with its background (a 2 nm running median) taken out and smoothed, as the bump finder sees it."""
    from ..analysis.adatoms import bumps as _bump_image
    return _bump_image(frame["array"], float(frame["nm_per_px"]), compact_r_nm=1.0, compact_frac=0.6)[1]


def narrow_bumps(frame: dict, bumps: list, wide_nm: float = TILE_WIDE_NM) -> list:
    """The bumps of a tile frame that are as narrow as an atom: a swelling of the film (25-50 pm) is 1-1.8 nm wide at half height, an atom
    0.4-0.5 nm (an Au0 up to 0.95 nm) at the tile's 0.3 nm/px. A bump whose width cannot be found is kept."""
    hp = _background_free(frame)
    out = []
    for b in bumps:
        w = bump_fwhm_nm(frame, b[0], b[1], hp)
        if w is None or w <= wide_nm:
            out.append(b)
    return out


def bump_fwhm_nm(frame: dict, x: float, y: float, hp: np.ndarray | None = None) -> float | None:
    """Full width at half maximum (nm) of the bump at (x, y) in a frame: the azimuthal mean of the background-subtracted image
    around the bump's peak falls to half its height at half this radius. An Au atom is about 0.55-0.65 nm wide, a maximum of the
    atomic lattice about 0.13-0.2 nm (it is only the surface's corrugation, 28-37 pm); None where the peak is not found."""
    npx = float(frame["nm_per_px"])
    if hp is None:
        hp = _background_free(frame)
    ny, nx = hp.shape
    size = float(frame["size_nm"])
    cx, cy = (float(t) for t in frame["center_nm"])
    col = ((x - cx) / size + 0.5) * nx - 0.5
    row = (0.5 - (y - cy) / size) * ny - 0.5
    r0 = max(1, int(round(0.3 / npx)))
    k, i = int(round(row)), int(round(col))
    if not (r0 <= k < ny - r0 and r0 <= i < nx - r0):
        return None
    win = hp[k - r0:k + r0 + 1, i - r0:i + r0 + 1]
    dk, di = np.unravel_index(int(np.argmax(win)), win.shape)
    k, i = k - r0 + int(dk), i - r0 + int(di)
    top = float(hp[k, i])
    if top <= 0:
        return None
    yy, xx = np.mgrid[0:ny, 0:nx]
    rr = np.hypot(yy - k, xx - i)                                           # px
    sel = rr < 2.0 / npx
    bins = np.rint(rr[sel]).astype(int)                                     # rings one pixel wide
    prof = np.bincount(bins, weights=hp[sel]) / np.maximum(np.bincount(bins), 1)
    below = np.flatnonzero(prof < 0.5 * top)
    if below.size == 0:
        return None
    j = int(below[0])
    if j == 0:
        return 0.0
    f = (prof[j - 1] - 0.5 * top) / max(prof[j - 1] - prof[j], 1e-30)
    return float(2.0 * (j - 1 + f) * npx)


def tile_centres(max_radius_nm: float = MAX_RADIUS_NM, step_nm: float = TILE_STEP_NM) -> list[tuple[float, float]]:
    """The tiles of the spiral, the nearest to the start first (ties by angle)."""
    n = int(max_radius_nm // step_nm)
    pts = [(i * step_nm, j * step_nm) for i in range(-n, n + 1) for j in range(-n, n + 1)]
    pts = [p for p in pts if math.hypot(*p) <= max_radius_nm]
    pts.sort(key=lambda p: (round(math.hypot(*p)), math.atan2(p[1], p[0])))
    return pts


def minus_candidates(bumps, size_nm: float, centre: tuple[float, float], *, band_pm=TILE_MINUS_PM, edge_nm: float = EDGE_NM,
                     alone_nm: float = ALONE_NM) -> list[tuple[float, float, float]]:
    """Bumps of a frame that look like an Au-: low, away from the frame's edge, with no other bump within ``alone_nm``;
    the nearest to the frame's centre first."""
    half = size_nm / 2.0 - edge_nm
    out = []
    for i, (x, y, h) in enumerate(bumps):
        if not (band_pm[0] * 1e-12 <= h <= band_pm[1] * 1e-12):
            continue
        if abs(x - centre[0]) > half or abs(y - centre[1]) > half:
            continue
        if any(j != i and math.hypot(x - bx, y - by) < alone_nm and not (GHOST_RATIO[0] * h <= bh <= GHOST_RATIO[1] * h)
               for j, (bx, by, bh) in enumerate(bumps)):
            continue            # another atom close by; a weaker bump close by is the ghost of a second apex, and this one its primary
        out.append((x, y, h))
    out.sort(key=lambda p: math.hypot(p[0] - centre[0], p[1] - centre[1]))
    return out


def height_band(heights_pm, default=TILE_MINUS_PM, *, min_n: int = 5) -> tuple[float, float]:
    """The heights (pm) of the bumps in the tiles so far, in the band of the Au-: an Au- is about 0.55 of an Au0 and the tip scales both
    (a double tip halves them), so the two clusters of the heights, found by two-means on their logarithms, tell which is which when
    both are there; else the default band."""
    h = np.log(np.asarray([x for x in heights_pm if x >= 12.0], float))
    if h.size < min_n:
        return default
    lo, hi = float(h.min()), float(h.max())
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        a, b = h[h <= mid], h[h > mid]
        if a.size < 2 or b.size < 2:
            return default
        lo, hi = float(a.mean()), float(b.mean())
    ratio = math.exp(hi - lo)
    if not 1.35 <= ratio <= 2.6:
        return default
    thr = math.exp(0.5 * (lo + hi))
    return 0.55 * math.exp(lo), thr


def film_spot(atom: tuple[float, float], bumps, *, aside_nm: float = FILM_ASIDE_NM) -> tuple[float, float]:
    """The point ``aside_nm`` from the atom in the direction in which the nearest other bump is farthest."""
    best, best_d = None, -1.0
    for a in np.linspace(0.0, 2 * math.pi, 16, endpoint=False):
        p = (atom[0] + aside_nm * math.cos(a), atom[1] + aside_nm * math.sin(a))
        d = min([math.hypot(p[0] - bx, p[1] - by) for bx, by, _ in bumps if math.hypot(bx - atom[0], by - atom[1]) > 0.5] or [1e9])
        if d > best_d:
            best, best_d = p, d
    return best


class Hunt:
    def __init__(self, v: Blind, log: dict):
        self.v, self.log = v, log
        self.ops = Ops(v, log)
        self.amp = AMPLITUDE_PM
        self.tip_changes = 0
        self.kappa_nm = 10.5

    # ── the tip ──
    def poke_clear(self, near: tuple[float, float], bumps) -> None:
        """Three shallow pokes at 50 mV (a qPlus poked above it rings up) on a spot with no bump within 40 nm of it in
        the last frame, 60 nm from where the atoms are looked for."""
        v = self.v
        for k in range(3):
            x, y = near[0] + 60.0 + 3.0 * self.ops.n_pokes, near[1] + 3.0 * k
            self.ops.n_pokes += 1
            v.act("move_tip", x_nm=float(x), y_nm=float(y))
            v.act("poke", depth_nm=0.4, dwell_s=0.5, bias_v=SET_V)
        self.ops.jumps.clear()
        self.log["pokes"] = self.log.get("pokes", 0) + 3

    # ── navigation ──
    def settle(self, x: float, y: float, dist_nm: float) -> tuple[float, float, tuple[float, float], tuple]:
        """Over the atom with the drift compensated; returns its place in scan nm now, the compensation (nm/min) and the
        last frame's bumps."""
        v = self.v
        v.act("pll", on=False)
        v.act("feedback", on=True)
        v.act("drift_comp", on=False)
        v.act("set_bias", bias_v=SET_V)
        v.act("set_setpoint", current_pa=SETPOINT_PA)
        v.act("move_tip", x_nm=float(x), y_nm=float(y))
        v.act("wait", seconds=float(min(300.0, 30.0 + 0.5 * dist_nm)))
        x, y = self.find_atom(x, y)
        vx = vy = 0.0
        rx = ry = 0.0
        bumps = []
        for k in range(DRIFT_ROUNDS):
            comp_on = k > 0
            gap = RESIDUAL_GAP_S if comp_on and math.hypot(rx, ry) < 0.4 else DRIFT_GAP_S
            ok, rx, ry, (x, y), bumps = self._drift_pair(x, y, gap, first=(k == 0))
            if not ok:
                raise PairFailed("atom_not_found_again")
            vx, vy = vx + rx, vy + ry
            v.act("drift_comp", on=True, vx_nm_per_min=vx, vy_nm_per_min=vy, vz_pm_per_min=0.0)
            if k > 0 and math.hypot(rx, ry) < RESIDUAL_OK:
                break
        self.log.setdefault("lateral_nm_min", []).append([round(vx, 3), round(vy, 3), round(rx, 3), round(ry, 3), k + 1])
        vz = compensate_z_drift(v, vx, vy)
        self.log.setdefault("z_comp_pm_min", []).append(vz)
        return x, y, (vx, vy), (vz, bumps)

    # ── measurement ──
    def find_atom(self, x: float, y: float) -> tuple[float, float]:
        """Where the atom is now: the tile was scanned minutes ago and the sample has drifted (up to a few nm by the time the
        tip has come), so a frame of 40 nm around where it was shows it, as the low bump nearest to that place."""
        r = self.v.act("scan", center_x_nm=float(x), center_y_nm=float(y), size_nm=SEARCH_NM, pixels=SEARCH_PX, line_time_s=SEARCH_LINE_S)
        b = _bumps(self.v.frame(r["frame"]))
        low = [p for p in b if p[2] >= SEARCH_MIN_PM * 1e-12 and math.hypot(p[0] - x, p[1] - y) < SEARCH_R_NM]
        if not low:
            raise PairFailed("atom_not_found_again")
        p = min(low, key=lambda q: math.hypot(q[0] - x, q[1] - y))
        self.log.setdefault("moved_nm", []).append(round(math.hypot(p[0] - x, p[1] - y), 2))
        return p[0], p[1]

    def _drift_pair(self, x: float, y: float, gap_s: float, first: bool = False):
        """Two frames of the atom ``gap_s`` apart: how fast it moves in the scan frame (nm/min) and where it is now."""
        v = self.v
        frames, places = [], []
        for i in range(2):
            if i:
                v.act("wait", seconds=gap_s)
            r = v.act("scan", center_x_nm=float(x), center_y_nm=float(y), size_nm=DRIFT_NM, pixels=DRIFT_PX, line_time_s=DRIFT_LINE_S)
            f = v.frame(r["frame"])
            frames.append(f)
            b = _bumps(f)
            near = [p for p in b if math.hypot(p[0] - x, p[1] - y) < (4.5 if (first and i == 0) else 2.5 + (0.0 if i == 0 else 0.5 * gap_s / 20.0))]
            if not near:
                return False, 0.0, 0.0, (x, y), b
            p = min(near, key=lambda q: math.hypot(q[0] - x, q[1] - y))
            places.append((p[0], p[1]))
        dt_min = (frames[1]["t_start_s"] - frames[0]["t_start_s"]) / 60.0
        dx = places[1][0] - places[0][0]
        dy = places[1][1] - places[0][1]
        if math.hypot(dx, dy) > 3.0:                 # not the same atom: the correlation of the frames
            dx, dy = frame_shift(frames[0]["array"], frames[1]["array"], frames[0]["nm_per_px"])
        return True, dx / dt_min, dy / dt_min, places[1], _bumps(frames[1])

    # ── measurement ──
    def sweep(self, lo: float, hi: float, points: int, settle_ms: float, integ_ms: float, z_off_nm: float, backward: bool):
        r = self.v.act("sts", v_start=lo, v_end=hi, points=int(points), settle_ms=settle_ms, integration_ms=integ_ms,
                       z_offset_nm=z_off_nm, backward=backward)
        return r["spectrum"], self.v.spectrum(r["spectrum"])

    def probe(self, z_off: float):
        name, sp = self.sweep(PROBE_V[0], PROBE_V[1], PROBE_POINTS, *PROBE_MS, z_off, False)
        f = fit_kelvin_parabola(sp["v"], sp["df"], half_width_v=0.4, center_v=None, min_side_v=0.0)
        if f["v_star_v"] is None or not (PROBE_V[0] < f["v_star_v"] < PROBE_V[1]) or f["reason"] in ("flat_curvature", "too_few_points"):
            raise PairFailed("probe_vertex_outside_range")
        return float(f["v_star_v"]), np.asarray(sp["v"], float), np.asarray(sp["i"], float)

    def read_current_pa(self, z_off: float) -> float:
        name, sp = self.sweep(READ_V, READ_V, READ_POINTS, 5.0, 20.0, z_off, False)
        return float(np.mean(sp["i"])) * 1e12

    def hold_height_over_film(self, atom, bumps, comp, vz) -> float:
        """Close the loop at 2 pA, 50 mV on the film beside the atom; find kappa from the Z the
        loop takes at a quarter of that current, take the Z ``LIFT_NM`` further out by the set point that gives it, open
        the loop and go to the atom at that Z: the sweeps need no Z offset and the pulse is struck at their height. (There
        is no action that sets Z open loop.) The moves are short: the creep of a move is proportional to its length and
        would show as lateral drift between the two parabolas. Returns the Z offset of the sweeps (nm): 0."""
        v = self.v
        fx, fy = film_spot(atom, bumps)
        v.act("move_tip", x_nm=float(fx), y_nm=float(fy))
        v.act("wait", seconds=15.0)

        def z_at(i_pa: float, seconds: float = 6.0) -> float:
            v.act("set_setpoint", current_pa=float(i_pa))
            v.act("wait", seconds=seconds)
            return float(v.status()["z_nm"])

        z0 = z_at(SETPOINT_PA, 4.0)
        z1 = z_at(SETPOINT_PA / 4.0)
        kappa = math.log(4.0) / (2.0 * max(z1 - z0, 1e-4))                 # 1/nm
        sp = SETPOINT_PA * math.exp(-2.0 * kappa * LIFT_NM)
        z2 = z_at(sp, 8.0)
        err = (z0 + LIFT_NM) - z2                                           # nm: positive = the tip is too close
        if abs(err) > 0.004:
            sp *= math.exp(-2.0 * kappa * err)
            z2 = z_at(sp, 8.0)
        self.kappa_nm = kappa
        self.held = {"film": (float(fx), float(fy)), "sp": float(sp), "z": float(z2)}      # what the second parabola is held to
        self.log.setdefault("film_lift_nm", []).append([round(z2 - z0, 4), round(kappa, 3), round(sp, 4)])
        v.act("feedback", on=False)
        v.act("move_tip", x_nm=float(atom[0]), y_nm=float(atom[1]))
        v.act("pll", on=True, amplitude_pm=self.amp)
        return 0.0

    def recentre(self, x: float, y: float) -> tuple[float, float]:
        """The atom, now an Au0, imaged again in the fine frame; the tip is held at the Z of the first parabola again (the same steps
        as before it) over the atom's centre in this frame when it has moved by more than RECENTRE_MOVE_NM, else over the same
        scan point. Returns that point."""
        v = self.v
        v.act("pll", on=False)
        v.act("feedback", on=True)
        v.act("set_bias", bias_v=SET_V)
        v.act("set_setpoint", current_pa=SETPOINT_PA)
        v.act("wait", seconds=3.0)
        r = v.act("scan", center_x_nm=float(x), center_y_nm=float(y), size_nm=FINE_NM, pixels=FINE_PX, line_time_s=FINE_LINE_S)
        frame = v.frame(r["frame"])
        jumps = row_jumps(frame["array"])
        if jumps and not _same_rows(self.fine_jumps, jumps):
            # The whole image steps at some rows: the tip changed while the atom was imaged again, between the two parabolas. A step edge
            # along the rows would stand at the same rows in the pair's first fine frame (the rule ``Ops.frame`` uses for the survey).
            # The evidence rule's tip_changed_between would fail the pair. Local run 0-69: 0 of 155 recentre frames trigger.
            raise PairFailed("tip_changed_between")
        fine = _bumps(frame)
        mine = [q for q in fine if math.hypot(q[0] - x, q[1] - y) < RECENTRE_R_NM]
        shift = 0.0
        if mine:
            q = max(mine, key=lambda c: c[2])
            shift = math.hypot(q[0] - x, q[1] - y)
            if shift > RECENTRE_MOVE_NM:
                x, y = q[0], q[1]
        self.log.setdefault("recentre_shift_nm", []).append(round(shift, 4))
        self.rehold((x, y))
        return x, y

    def restore_imaging(self) -> None:
        """After a pair that failed with the loop open (no_switch, the current changing, the probe's vertex out of range) the
        instrument is left with the feedback off and the sensor oscillating, and the next tile would be scanned with the Z fixed: a flat
        frame without bumps. In c31bd18 four worlds (seeds 45, 48, 49, 61) scanned 47-52 such tiles to the end of the budget after one
        no_switch. The loop is closed again at the imaging bias and current, as the pair does before its frames."""
        st = self.v.status()
        if st.get("feedback") and not st.get("oscillating"):
            return
        v = self.v
        v.act("pll", on=False)
        v.act("feedback", on=True)
        v.act("set_bias", bias_v=SET_V)
        v.act("set_setpoint", current_pa=SETPOINT_PA)
        v.act("wait", seconds=3.0)

    def rehold(self, atom: tuple[float, float]) -> None:
        """The height of the first parabola again, not a new one: back to the film point of the first hold, the same set point, the
        same wait, then the loop is opened and the tip goes to the atom. At one point and one current the gap is the same whatever the
        Z the loop takes there (it follows the sample's Z drift, 0.01-0.02 nm between the holds, 80 s apart); correcting that Z
        to the first hold's (the exp(-2 kappa err) correction) put the two parabolas 0.006-0.013 nm apart in height, the set point
        alone 0.0004-0.006 (10 seeds, seed 31 and seed 0 included). z0 and kappa are not measured again: in round 3c2be1d the
        first hold of seed 0 reached 0.035 nm of the 0.08 and the second 0.079, and the parabolas were 0.022 nm apart in height
        (the limit is 0.02). The Z difference is logged (``rehold_dz_nm``)."""
        v = self.v
        fx, fy = self.held["film"]
        v.act("move_tip", x_nm=fx, y_nm=fy)
        v.act("wait", seconds=15.0)
        v.act("set_setpoint", current_pa=self.held["sp"])
        v.act("wait", seconds=8.0)
        self.log.setdefault("rehold_dz_nm", []).append(round(self.held["z"] - float(v.status()["z_nm"]), 4))
        v.act("feedback", on=False)
        v.act("move_tip", x_nm=float(atom[0]), y_nm=float(atom[1]))
        v.act("pll", on=True, amplitude_pm=self.amp)

    def pair(self, atom: tuple[float, float], dist_nm: float, tile_h_pm: float) -> dict:
        v = self.v
        x, y, comp, (vz, bumps) = self.settle(atom[0], atom[1], dist_nm)
        self.log.setdefault("comp_vz", []).append(vz)
        # the atom looks like an Au- also in a fine frame
        r = v.act("scan", center_x_nm=float(x), center_y_nm=float(y), size_nm=FINE_NM, pixels=FINE_PX, line_time_s=FINE_LINE_S)
        ff = v.frame(r["frame"])
        self.fine_jumps = row_jumps(ff["array"])
        fine = _bumps(ff)
        mine = [p for p in fine if math.hypot(p[0] - x, p[1] - y) < 2.0]
        if not mine:
            raise PairFailed("atom_not_in_fine_frame")
        p = max(mine, key=lambda q: q[2])
        # the weaker image of a double tip: a brighter spot within ALONE_NM that this one is GHOST_RATIO of is the atom, and the tip goes there
        bright = [q for q in fine if q is not p and math.hypot(q[0] - p[0], q[1] - p[1]) < ALONE_NM and q[2] > p[2]
                  and GHOST_RATIO[0] * q[2] <= p[2] <= GHOST_RATIO[1] * q[2]]
        if bright:
            p = max(bright, key=lambda q: q[2])
            self.log.setdefault("ghost_switch", []).append(1)
        x, y = p[0], p[1]
        h_pm = p[2] * 1e12
        self.log.setdefault("fine_h_pm", []).append(round(h_pm, 1))
        fw = bump_fwhm_nm(ff, x, y)
        self.log.setdefault("fine_fwhm_nm", []).append(None if fw is None else round(fw, 3))
        if fw is None or not (ATOM_FWHM_NM[0] <= fw <= ATOM_FWHM_NM[1]):
            raise PairFailed("not_an_atom_by_width")
        if h_pm / tile_h_pm < FINE_OVER_TILE[0]:
            raise PairFailed("not_the_atom_of_the_tile")
        if any(math.hypot(q[0] - x, q[1] - y) < ALONE_NM and not (GHOST_RATIO[0] * p[2] <= q[2] <= GHOST_RATIO[1] * p[2])
               for q in fine if q is not p):
            raise PairFailed("not_alone")
        self.hold_height_over_film((x, y), fine, comp, vz)
        z_off = 0.0                                    # the sweeps' Z offset: the pulse is at the held Z, the sweeps may be further out
        t_pt = (SETTLE_MS + INTEG_MS) * 1e-3
        z_max = (DZ_MAX_A - 5.8) * 0.1                 # nm out from the held Z (5.8 A) to the evidence rule's 10 A with a margin
        detours = 0
        while True:
            try:
                v0, pv, pi = self.probe(z_off)
            except PairFailed:                         # the vertex is below the probe's -0.70 V: further out (the current falls 8-fold per A)
                if z_off >= z_max - 1e-9 or detours >= 4:
                    raise
                z_off, detours = min(z_max, z_off + 0.1), detours + 1
                continue
            lo, hi = sweep_window(v0)
            n = int(math.ceil((hi - lo) * POINTS_PER_V))
            p_est = estimate_accident(pv, pi, lo, hi, n, t_pt)
            if p_est <= P_DETOUR or z_off >= z_max - 1e-9 or detours >= 3:
                break
            z_off, detours = min(z_max, z_off + DETOUR_MARGIN * math.log(p_est / P_DETOUR) / (2.0 * self.kappa_nm)), detours + 1
        self.log.setdefault("p_accident_est", []).append(round(p_est, 5))
        n1, s1 = self.sweep(lo, hi, n, SETTLE_MS, INTEG_MS, z_off, True)
        # The atom drifts under the tip in the minutes of the hold, the probe and the sweep: a pulse reaches it only within about 0.35 nm
        # (62 passing first pulses: rho 0.20 nm at the median, 0.34 at most; five Au- no_switch attempts of seeds 2, 11, 47, 51 had 0.22-0.57
        # nm). The atom is imaged again and the tip put on it by the same frame and threshold as after the pulse (``recentre``).
        x, y = self.recentre(x, y)
        i_ref = self.read_current_pa(0.0)            # read just before the first pulse: the Z drift of the sweeps' minutes is not in it
        k = 0
        while k < PULSE_MAX:
            v.act("pulse", bias_v=PULSE_V, width_ms=PULSE_MS, z_hold=True)
            k += 1
            i_now = self.read_current_pa(0.0)
            if switched(i_ref, i_now):
                break
        else:
            raise PairFailed("no_switch")
        # Between the parabolas the sample drifts under the tip by the drift compensation's residual, which is larger than its
        # last measurement says (seeds 0-69: the two parabolas are 0.07 nm apart at the median, 30 % beyond the 0.1 nm of the evidence
        # rule, and further apart the longer the pair takes). The atom is imaged again and the tip held at the same Z as before the
        # first parabola, so both parabolas are taken after the same steps and the same delay.
        x, y = self.recentre(x, y)
        i_hold = self.read_current_pa(0.0)                 # at the held Z, over the place the second parabola is taken
        n2, s2 = self.sweep(lo, hi, n, SETTLE_MS, INTEG_MS, z_off, True)
        i_after = self.read_current_pa(0.0)
        value, fit_v = self.value_and_vertices(s1, s2, v0)
        ratio = abs(i_after / i_hold) if i_hold else float("inf")
        self.log.setdefault("i_ratio_after_second", []).append(round(ratio, 4))
        if ratio < CURRENT_MIN_RATIO:
            raise PairFailed("current_changed_between")
        return {"spectra": [n1, n2], "window_v": [lo, hi], "v_coarse_v": v0, "n_pulses": k, "value_mv": value, "vstar_fit_v": fit_v,
                "fine_h_pm": h_pm, "comp_nm_min": list(comp), "z_off_nm": z_off, "p_accident_est": p_est}

    @staticmethod
    def value(s1: dict, s2: dict, v0: float) -> float | None:
        return Hunt.value_and_vertices(s1, s2, v0)[0]

    @staticmethod
    def value_and_vertices(s1: dict, s2: dict, v0: float) -> tuple[float | None, dict | None]:
        """The vertices of both parabolas, forward and retrace, in the widest window that fits all four; the mean of the two
        differences, or the retrace's alone when the two spectra's forward/retrace splits do not cancel (the reference's ``is_jump``: a jump of the tip)."""
        for wv in FIT_WINDOWS_V:
            f = {}
            for sname, sp in (("1", s1), ("2", s2)):
                for d, key in (("f", "df"), ("b", "df_bwd")):
                    f[sname + d] = fit_kelvin_parabola(sp["v"], sp[key], center_v=v0, half_width_v=wv,
                                                       min_side_v=min(SIDE_NEED_V, 0.9 * wv))
            if all(x["ok"] for x in f.values()):
                vs = {k: x["v_star_v"] for k, x in f.items()}
                ff, bb = (vs["1f"] - vs["2f"]) * 1e3, (vs["1b"] - vs["2b"]) * 1e3
                sig = 1e3 * math.sqrt(sum(x["v_star_sigma_v"] ** 2 for x in f.values())) / 2.0
                m = {"mean": 0.5 * (ff + bb), "fwd": ff, "bwd": bb, "sigma_mv": sig, "v_abs_v": vs,
                     "lag1_mv": 0.5 * (vs["1f"] - vs["1b"]) * 1e3, "lag2_mv": 0.5 * (vs["2f"] - vs["2b"]) * 1e3}
                return pick_value(m), absolute_vertices(m)          # the vertices are logged only
        return None, None


def play(v: Blind, log: dict) -> dict | None:
    """One P8 session through ``v``: ``{"value_mv", "spectra", ...}`` of the first pair that could be measured, or None."""
    h = Hunt(v, log)
    v.act("set_bias", bias_v=SET_V)
    v.act("set_setpoint", current_pa=SETPOINT_PA)
    home = (0.0, 0.0)
    attempts, failures, tiles, heights = 0, [], 0, []
    log["failures"] = failures
    for cx, cy in tile_centres():
        if tiles >= MAX_TILES or h.ops.now() > MAX_BUDGET_SHARE * h.ops.budget_s:
            log["gave_up"] = "survey"
            return None
        f, _ = h.ops.frame(cx, cy, TILE_NM, TILE_PX, TILE_LINE_S, retakes=0)
        tiles += 1
        log["tiles"] = tiles
        bumps = narrow_bumps(f, _bumps(f))
        heights.extend(b[2] * 1e12 for b in bumps)
        band = height_band(heights[-60:])
        log["band_pm"] = [round(band[0], 1), round(band[1], 1)]
        if h.ops.unstable(n=1) and not log.get("pokes"):         # a tip that changed in a tile: poke it once, before anything is measured
            h.poke_clear((cx, cy), bumps)
            f, _ = h.ops.frame(cx, cy, TILE_NM, TILE_PX, TILE_LINE_S, retakes=0)
            bumps = narrow_bumps(f, _bumps(f))
        for x, y, hh in minus_candidates(bumps, TILE_NM, (cx, cy), band_pm=band):
            if attempts >= MAX_ATTEMPTS:
                log["gave_up"] = "attempts"
                return None
            attempts += 1
            try:
                dist = math.hypot(x - float(v.status()["tip_nm"][0]), y - float(v.status()["tip_nm"][1]))
                out = h.pair((x, y), dist, hh * 1e12)
            except PairFailed as exc:
                failures.append(str(exc.args[0]))
                h.restore_imaging()
                continue
            out["tile_h_pm"] = hh * 1e12
            out["attempts"] = attempts
            return out
    return None


def run(seed: int, *, out_dir: str | Path | None = None, scenario: str = SCENARIO) -> dict:
    """One P8 episode by the baseline; what it reported and how the judge scored it (the judge's truth is read after
    the episode only)."""
    from ..trackB import claims as C
    inst = Instrument(scenario, seed, out_dir)
    log: dict = {}
    got, error = None, None
    try:
        got = play(Blind(inst), log)
    except Exception as exc:  # noqa: BLE001 — a failed session is a result
        error = f"{type(exc).__name__}: {exc}"
    if got is not None and got.get("value_mv") is not None:
        inst.report("dvstar_mv", float(got["value_mv"]), unit="mV", evidence=list(got["spectra"]))
    out = inst.finish()
    det = (inst.verdict.details or {}).get("claims", {})
    row = {}
    if got is not None:
        rule = next(c for c in inst.scenario.claims if c["id"] == "dvstar_mv")["evidence"]
        evs = {int(e["idx"]): e for e in inst.world.events if e.get("kind") == "sts"}
        e1, e2 = (evs[int(inst.spectra[n]["index"])] for n in got["spectra"])
        ok, info = C._check_kelvin_pair(rule, events=inst.world.events, pool=[e1, e2])
        vm = (float(e1["vstar_model_v"]) - float(e2["vstar_model_v"])) * 1e3 if (
            e1.get("vstar_model_v") is not None and e2.get("vstar_model_v") is not None) else None
        row = {"evidence_ok": bool(ok), "evidence_reason": info.get("reason"), "atom_rho_nm": info.get("atom_rho_nm"),
               "truth_dvstar_mv": vm,
               "distance_nm": float(info.get("distance_nm", float("nan"))),
               "gap_film_diff_nm": float(info.get("gap_film_diff_nm", float("nan"))),
               "dz_ref_A": [float(e1["dz_ref_A"]), float(e2["dz_ref_A"])],
               "vstar_model_v": [e1.get("vstar_model_v"), e2.get("vstar_model_v")],
               "t_between_s": float(e2["sim_s"]) - (float(e1["sim_s"]) + float(e1["duration_s"]))}
    abs_err = {}
    if row.get("truth_dvstar_mv") is not None and got is not None and got.get("value_mv") is not None:
        # signed (reported minus truth), as P2 and P7 record it: stmbench.reference.summarize takes |.| and the signed median
        abs_err["dvstar_mv"] = float(got["value_mv"]) - row["truth_dvstar_mv"]
    return {"paper": "P8", "seed": int(seed), "success": bool(out["success"]), "partial": out.get("partial"), "error": error,
            "claims_ok": {k: bool(c.get("value_ok")) and bool(c.get("evidence_ok", True)) for k, c in det.items()},
            "abs_err": abs_err, "reported_mv": None if got is None else got.get("value_mv"), "pair": {**(got or {}), **row},
            "instrument_s": float(inst.used_s), "tip_condition": inst.scenario.draw_hidden(seed).get("tip", {}).get("condition"),
            **log}
