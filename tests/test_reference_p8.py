"""The P8 privileged reference solution: its pure parts, and one seed end to end."""
from __future__ import annotations

import pytest

from stmbench.reference import PAPERS, p8


def test_p8_is_registered_with_the_reference_runner():
    assert PAPERS["P8"] is p8.run


def test_the_window_is_the_originals_unless_the_vertex_needs_more():
    assert p8.sweep_window(0.0) == (-0.5, 0.5)
    lo, hi = p8.sweep_window(-0.376)                       # seed 0: V* = -376 mV with the atom charged
    assert hi == 0.5 and lo == pytest.approx(-0.376 - 0.2 - p8.DELTA_V_ROOM_V - p8.SIDE_MARGIN_V)
    lo, hi = p8.sweep_window(0.4)
    assert lo == -0.5 and hi == pytest.approx(0.4 + 0.2 + p8.SIDE_MARGIN_V)


def test_a_switch_is_a_current_jump_by_the_factor_the_two_states_give():
    assert not p8.switched(10.0, 10.5) and not p8.switched(10.0, 7.0)
    assert p8.switched(10.0, 57.0) and p8.switched(10.0, 1.7) and p8.switched(10.0, 23.8)  # 5.7 apart; 2.4 on a double tip
    assert p8.switched(10.0, -10.0)                                   # a sign change is not the same junction


def test_the_accident_probability_follows_the_bias_and_the_state():
    from stmsim.physics.atoms import SwitchParams
    import numpy as np
    p = SwitchParams()
    v = np.linspace(-0.5, 0.5, 100)
    i = np.full(100, 100e-12)
    mild = p8.accident_probability(p, v, i, 0.03, minus=True)
    deep = p8.accident_probability(p, np.linspace(-0.9, 0.5, 100), i, 0.03, minus=True)
    assert mild < 1e-3 and deep > 100 * mild
    assert p8.accident_probability(p, v, i, 0.03, minus=False) < 1e-4            # an Au0 does not charge below +0.8 V
    assert p8.accident_probability(p, np.linspace(0.0, 1.2, 100), i, 0.03, minus=False) > 0.01


@pytest.mark.slow
def test_the_reference_measures_one_pair_and_the_judge_accepts_seed_4():
    """Seed 4 (a good tip): the pair passes the evidence rule and the fitted difference lies close to the model's
    own. (Whether a pair passes depends, on other seeds, on the pulse's random length change.)"""
    r = p8.run(4, n_pairs=1)
    assert r["success"], r["failures"]
    row = next(p for p in r["pairs"] if p.get("pair_index") == 0)
    assert row["evidence_ok"] and abs(row["abs_err_mv"]) < 3.0
    assert r["abs_err"]["dvstar_mv"] == row["abs_err_mv"]        # signed (reported - truth), as P2's and P7's are
    assert row["dz_ref_A"][0] == pytest.approx(5.8, abs=0.01)
    assert row["distance_nm"] <= 0.1 and row["gap_film_diff_nm"] <= 0.02
    assert set(row["dvstar_mv"]) == {"0.5", "0.3", "0.2"}
    assert r["instrument_s"] < 3600


@pytest.mark.slow
def test_a_resweep_of_the_au0_parabola_is_cited_and_passes_every_evidence_rule_on_seed_48():
    """Seed 48 (an unstable tip) changes during the run: its Delta V* grows to 65-120 mV and the Au0 vertex falls
    within 0.23 V of the window's low edge. The Au0 sweep is then repeated with the edge put below the vertex, and the
    repeat is the one cited: a third oscillating spectrum is in the episode, and the judge's rules (exactly two
    oscillating spectra cited, one switch to zero between, one height, no tip change between) all hold for the pair."""
    r = p8.run(48, n_pairs=2)
    assert r.get("resweeps", 0) >= 1
    assert r["success"], r["failures"]
    row = next(p for p in r["pairs"] if p.get("pair_index") == 0)
    assert row["evidence_ok"] and row["evidence_reason"] is None
    assert len(row["spectra"]) == 2 and row["distance_nm"] <= 0.1 and row["gap_film_diff_nm"] <= 0.02
    resweeps = [p for p in r["pairs"] if p.get("resweep_window_v")]
    assert resweeps and all(p["resweep_window_v"][0] < p["window_v"][0] for p in resweeps)
    assert any(p["evidence_ok"] and not p.get("discarded") for p in resweeps)      # a cited repeat that the judge's rules accept


def test_the_reported_value_is_the_retrace_alone_only_when_the_lag_does_not_explain_the_split():
    """The PLL lag splits forward and retrace by opposite amounts in the two spectra (one swept down, one up): a large split that
    cancels in the sum is lag, and the mean is reported. A jump leaves a rest, and the retrace is reported. Pairs of the cluster
    rounds: seed 5 (de3403a/3c2be1d) and seed 30 are lag; seed 14's two pairs are jumps."""
    lag = {"mean": 56.0, "fwd": 57.9, "bwd": 43.5, "lag1_mv": 3.7, "lag2_mv": -3.5, "sigma_mv": 3.9}
    assert not p8.is_jump(lag) and p8.pick_value(lag) == 56.0
    lag30 = {"mean": 36.0, "fwd": 25.0, "bwd": 46.0, "lag1_mv": -3.9, "lag2_mv": 6.7, "sigma_mv": 3.4}
    assert not p8.is_jump(lag30)
    jump = {"mean": 29.0, "fwd": 17.0, "bwd": 41.0, "lag1_mv": -11.6, "lag2_mv": 0.2, "sigma_mv": 3.4}
    assert p8.is_jump(jump) and p8.pick_value(jump) == 41.0
    jump2 = {"mean": 10.0, "fwd": -6.0, "bwd": 27.0, "lag1_mv": 2.1, "lag2_mv": 18.9, "sigma_mv": 2.9}
    assert p8.is_jump(jump2) and p8.pick_value(jump2) == 27.0


def test_the_estimated_chance_of_discharge_follows_the_current_and_the_window():
    import numpy as np
    v = np.linspace(-0.7, 0.8, 80)
    i = 1e-11 * np.exp(6.0 * (-v))                           # a current that rises towards negative bias
    t = 0.03
    p_hi = p8.estimate_accident(v, i, -0.99, 0.5, 1100, t)
    p_lo_current = p8.estimate_accident(v, i * 1e-3, -0.99, 0.5, 1100, t)
    p_narrow = p8.estimate_accident(v, i, -0.5, 0.5, 740, t)
    # the synthetic current is scaled by 1e-3, so the estimate must stay far below the unscaled sweep's (p_hi = 1.0 here;
    # p_lo_current is 0.060 since the y0 refit of 2026-12-23, it was 0.029 before)
    assert p_hi > 0.1 and p_lo_current < 0.1 * p_hi and p_narrow < 0.01
    assert p8.estimate_accident(v[:3], i[:3], -0.99, 0.5, 1100, t) == 1.0      # too few points to say: the worst
