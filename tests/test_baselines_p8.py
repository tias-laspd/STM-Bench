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



def _gauss_frame(fwhm_nm, height_m=100e-12, size_nm=24.0, px=240):
    import numpy as np
    npx = size_nm / px
    yy, xx = np.mgrid[0:px, 0:px]
    r = np.hypot(yy - px / 2, xx - px / 2) * npx
    sig = fwhm_nm / 2.3548
    return {"array": height_m * np.exp(-0.5 * (r / sig) ** 2), "nm_per_px": npx, "size_nm": size_nm, "center_nm": (0.0, 0.0)}


def test_the_width_of_a_bump_tells_an_atom_from_a_swelling_of_the_film():
    from stmbench.baselines.p8 import ATOM_FWHM_NM, bump_fwhm_nm
    for fwhm, is_atom in ((0.56, True), (0.9, True), (1.4, False)):
        w = bump_fwhm_nm(_gauss_frame(fwhm), 0.0, 0.0)
        assert w is not None and abs(w - fwhm) < 0.2   # the 2 nm background takes some of a wide bump
        assert (ATOM_FWHM_NM[0] <= w <= ATOM_FWHM_NM[1]) == is_atom


def test_a_failed_pair_leaves_the_loop_closed_for_the_next_tile():
    """After no_switch the feedback was left off and the sensor oscillating: every later tile was a flat frame (seeds 45, 48, 49, 61 of round c31bd18)."""
    from stmbench.baselines.p8 import Hunt

    class Stub:
        def __init__(self):
            self.acts, self.st = [], {"feedback": False, "oscillating": True}

        def status(self):
            return dict(self.st)

        def act(self, name, **kw):
            self.acts.append((name, kw))
            return {}

    h = Hunt.__new__(Hunt)
    h.v = Stub()
    h.restore_imaging()
    names = [a[0] for a in h.v.acts]
    assert names[:3] == ["pll", "feedback", "set_bias"] and ("feedback", {"on": True}) in h.v.acts
    h.v = Stub()
    h.v.st = {"feedback": True, "oscillating": False}
    h.restore_imaging()
    assert h.v.acts == []


def test_a_row_jump_in_the_recentre_frame_discards_the_pair_unless_the_fine_frame_has_it_too():
    import numpy as np
    from stmbench.baselines.p8 import Hunt, PairFailed

    z = np.zeros((240, 240))
    z[60:, :] += 30e-12                                   # the whole image steps up at row 60: a tip change in the frame

    class Stub:
        def act(self, name, **kw):
            return {"frame": "f"}

        def frame(self, name):
            return {"array": z, "nm_per_px": 0.1, "size_nm": 24.0, "center_nm": (0.0, 0.0)}

    h = Hunt.__new__(Hunt)
    h.v, h.fine_jumps = Stub(), []
    try:
        h.recentre(0.0, 0.0)
        raised = False
    except PairFailed as exc:
        raised = exc.args[0] == "tip_changed_between"
    assert raised
    h.fine_jumps = [60]                                   # a step edge along the rows: the fine frame has it at the same row
    try:
        h.recentre(0.0, 0.0)
    except PairFailed as exc:
        assert exc.args[0] != "tip_changed_between"
    except Exception:
        pass                                              # the stub has no instrument behind the later calls


def test_the_tile_frame_drops_the_wide_bumps_and_keeps_the_atoms():
    import numpy as np
    from stmbench.baselines.p8 import narrow_bumps

    px, npx = 400, 0.3
    yy, xx = np.mgrid[0:px, 0:px]

    def blob(cx, cy, fwhm_nm, h):
        r = np.hypot(yy - cy, xx - cx) * npx
        return h * np.exp(-0.5 * (r / (fwhm_nm / 2.3548)) ** 2)

    z = blob(100, 100, 0.5, 60e-12) + blob(300, 300, 1.6, 35e-12)
    frame = {"array": z, "nm_per_px": npx, "size_nm": px * npx, "center_nm": (0.0, 0.0)}
    atom = (-60.0 + 100 * npx, 60.0 - 100 * npx, 60e-12)
    swelling = (-60.0 + 300 * npx, 60.0 - 300 * npx, 35e-12)
    kept = narrow_bumps(frame, [atom, swelling])
    assert kept == [atom]
