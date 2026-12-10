"""The scripted P8 baseline: a Kelvin pair from what the instrument shows, no truth."""
from __future__ import annotations

import math

from stmbench.baselines import p8
from stmbench.baselines._common import Blind
from stmbench.instrument import Instrument


class _NoWorld:
    """An instrument whose simulator cannot be reached: what an agent over MCP has."""

    def __init__(self, inst):
        self._inst = inst

    def __getattr__(self, name):
        if name in ("act", "frame", "spectrum", "status", "info", "task", "report"):
            return getattr(self._inst, name)
        raise AttributeError(f"the baseline reached for {name!r}")


def test_the_spiral_starts_at_home_and_stays_inside_the_radius():
    t = p8.tile_centres(300.0, 100.0)
    assert t[0] == (0.0, 0.0) and all(math.hypot(*p) <= 300.0 for p in t)
    assert [math.hypot(*p) for p in t] == sorted(math.hypot(*p) for p in t)


def test_an_au_minus_is_a_low_bump_in_the_frame_and_alone():
    bumps = [(0.0, 0.0, 65e-12), (20.0, 0.0, 120e-12), (22.0, 3.0, 66e-12), (-30.0, 10.0, 66e-12), (59.0, 0.0, 65e-12)]
    c = p8.minus_candidates(bumps, 120.0, (0.0, 0.0))
    assert [(x, y) for x, y, _ in c] == [(0.0, 0.0), (-30.0, 10.0)]    # the one 3.6 nm from an Au0 and the one at the edge are not


def test_the_film_spot_is_on_the_side_away_from_other_bumps():
    x, y = p8.film_spot((0.0, 0.0), [(0.0, 0.0, 1.0), (5.0, 0.0, 1.0)], aside_nm=2.2)
    assert x < 0 and abs(math.hypot(x, y) - 2.2) < 1e-9


def test_the_baseline_pairs_an_au_minus_through_what_an_agent_gets():
    """Seed 4 (good tip): the first tile shows an Au-, the pair is measured and judged (development seed)."""
    inst = Instrument(p8.SCENARIO, 4)
    log: dict = {}
    got = p8.play(Blind(_NoWorld(inst)), log)
    assert got is not None and got["value_mv"] is not None and len(got["spectra"]) == 2
    inst.report("dvstar_mv", float(got["value_mv"]), unit="mV", evidence=list(got["spectra"]))
    out = inst.finish()
    det = inst.verdict.details["claims"]["dvstar_mv"]
    assert det["evidence_ok"] and out["success"], det


def test_a_weaker_bump_beside_an_atom_is_its_ghost_not_a_neighbour():
    """A double tip images every atom twice, the second at its apex's weight."""
    bumps = [(0.0, 0.0, 65e-12), (2.5, 1.0, 40e-12)]
    assert [(x, y) for x, y, _ in p8.minus_candidates(bumps, 120.0, (0.0, 0.0))] == [(0.0, 0.0)]


def test_the_band_of_an_au_minus_follows_the_tip_that_scales_the_heights():
    single = [125, 128, 122, 68, 66, 70, 124]
    double = [60, 62, 58, 33, 34, 32, 61]
    lo1, hi1 = p8.height_band(single)
    lo2, hi2 = p8.height_band(double)
    assert 70 < hi1 < 124 and 35 < hi2 < 60 and lo1 > 30
    assert p8.height_band([60.0, 61.0]) == p8.TILE_MINUS_PM                    # too few bumps: the default


def test_a_step_in_a_frame_is_seen_and_a_bump_is_not():
    import numpy as np
    n, npx = 120, 0.2
    yy, xx = np.mgrid[0:n, 0:n]
    flat = np.zeros((n, n)) + 3e-12 * np.sin(xx / 7.0)
    bump = flat + 0.1e-9 * np.exp(-((xx - 60) ** 2 + (yy - 60) ** 2) * npx ** 2 / 0.5)
    step = flat + 0.15e-9 * (xx > 80)
    frame = lambda z: {"array": z, "nm_per_px": npx, "center_nm": [0.0, 0.0]}
    atom = [(0.0, 0.0, 100e-12)]                    # the bump at the centre of the frame
    assert not p8.has_step(frame(bump), atom) and p8.has_step(frame(step), atom)
