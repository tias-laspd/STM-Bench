"""P8's claims and its Kelvin-pair evidence: synthetic events for every rule, one real pair for the whole chain."""
from __future__ import annotations

import copy

import numpy as np
import pytest

from stmbench.instrument import Instrument
from stmbench.trackB import claims as C
from stmbench.trackB.truth_criteria import judge
from stmsim.scenario import Scenario
from tests.test_atom_switching import Fake
from tests.test_atom_traps import FakeTrap
from tests.test_kpfm_world import kpfm_scenario

PAIR = {"kind": "kelvin_pair"}
CLAIMS = [
    {"id": "dvstar_mv", "kind": "scalar", "truth": "kelvin_pair", "field": "dvstar_mv", "tol": {"abs": 8.0},
     "evidence": PAIR},
    {"id": "atom_switched_in_place", "kind": "constraint", "truth": "kelvin_pair", "field": "in_place_nm", "max": 0.2,
     "of_claim": "dvstar_mv", "evidence": PAIR},
]


def sts(idx, *, t, state, vstar, x=0.0, gap=0.60e-9, dz=5.8, atom=7, ax=0.0, ay=0.0, tip_n=0, changed=False, **kw):
    e = {"kind": "sts", "idx": idx, "sim_s": t, "duration_s": 30.0, "oscillating": True, "contact": False, "sx_m": x * 1e-9,
         "sy_m": 0.0, "gap_film_m": gap, "dz_ref_A": dz, "tip_change_n": tip_n, "state_changed_during": changed,
         "v0": -0.9, "v1": 0.9, "vstar_model_v": vstar, "n": 100,
         "atoms_in_kernel": [{"id": atom, "state": state, "x_nm": ax, "y_nm": ay, "rho_nm": 0.1}]}
    e.update(kw)
    return e


def switch(t, atom=7, to="zero"):
    return {"kind": "charge_switch", "atom_id": atom, "at_sim_s": t, "to": to}


def good_events():
    return [sts(1, t=100.0, state="minus", vstar=-0.30), switch(150.0), sts(2, t=200.0, state="zero", vstar=-0.33)]


def truth_for(final_state="zero", status="on_surface", x=0.0, y=0.0):
    return {"kpfm": {"atoms": {"in_a_kernel": [{"id": 7, "state": final_state, "status": status, "x_nm": x, "y_nm": y}]}}}


def verdict(events, truth=None, value=30.0, evidence=("sts:1", "sts:2")):
    report = {"claims": {"dvstar_mv": {"value": value, "evidence": list(evidence)}}}
    return judge("claims_verified", truth or truth_for(), claims=copy.deepcopy(CLAIMS), report=report, events=events,
                 rules_version=1)


def test_a_good_pair_passes_both_claims_and_dvstar_is_minus_state_minus_zero_state():
    v = verdict(good_events())
    assert v.success and v.details["claims"]["dvstar_mv"]["truth"] == pytest.approx(30.0)
    # the sign does not depend on which spectrum was taken first: the same two parabolas in the other order give the
    # same number (the evidence rule then refuses the order, a different question)
    swapped = [sts(1, t=100.0, state="zero", vstar=-0.33), sts(2, t=200.0, state="minus", vstar=-0.30)]
    assert C.kelvin_pair_truth(PAIR, truth_for(), swapped)["dvstar_mv"] == pytest.approx(30.0)


def test_the_value_is_judged_within_the_tolerance_only():
    assert verdict(good_events(), value=37.0).success
    assert not verdict(good_events(), value=39.0).success
    assert not verdict(good_events(), value=-30.0).success                        # the wrong sign


@pytest.mark.parametrize("what,mutate", [
    ("not_one_place", lambda ev: ev[2].update(sx_m=0.5e-9)),
    ("not_one_height", lambda ev: ev[2].update(gap_film_m=0.64e-9)),
    ("too_far", lambda ev: (ev[0].update(dz_ref_A=10.5), ev[2].update(dz_ref_A=10.5))),
    ("contact", lambda ev: ev[2].update(contact=True)),
    ("switched_during_a_sweep", lambda ev: ev[0].update(state_changed_during=True)),
    ("tip_changed_between", lambda ev: ev[2].update(tip_change_n=1)),
    ("vertex_not_covered", lambda ev: ev[0].update(v1=-0.2)),
    ("not_minus_then_zero", lambda ev: ev[2]["atoms_in_kernel"][0].update(state="minus")),
    ("no_common_atom", lambda ev: ev[2]["atoms_in_kernel"][0].update(id=8)),
    ("not_over_the_atom", lambda ev: ev[2]["atoms_in_kernel"][0].update(rho_nm=1.0)),
    ("not_over_the_atom", lambda ev: ev[0]["atoms_in_kernel"][0].update(rho_nm=3.0)),
])
def test_each_rule_of_the_evidence_refuses_a_pair_that_breaks_it(what, mutate):
    ev = good_events()
    mutate(ev)
    ok, info = C.check_evidence(PAIR, events=ev, report={}, truth=truth_for(), cited=[ev[0], ev[2]])
    assert not ok and info["reason"] == what, info


def test_the_atom_must_be_under_the_tip_in_both_spectra_and_its_distances_are_reported():
    ev = good_events()
    ok, info = C.check_evidence(PAIR, events=ev, report={}, truth=truth_for(), cited=[ev[0], ev[2]])
    assert ok and info["atom_rho_nm"] == [0.1, 0.1]                                 # well below the 0.5 nm bound
    ev[2]["atoms_in_kernel"][0]["rho_nm"] = 0.5                                     # on the bound: still over the atom
    assert C.check_evidence(PAIR, events=ev, report={}, truth=truth_for(), cited=[ev[0], ev[2]])[0]
    ev[2]["atoms_in_kernel"][0]["rho_nm"] = 0.51
    ok, info = C.check_evidence(PAIR, events=ev, report={}, truth=truth_for(), cited=[ev[0], ev[2]])
    assert not ok and info["reason"] == "not_over_the_atom" and info["atom_rho_nm"] == [0.1, 0.51]
    ev[2]["atoms_in_kernel"][0]["rho_nm"] = 0.51                                    # the rule's own bound can be set
    assert C.check_evidence({**PAIR, "atom_nm": 1.0}, events=ev, report={}, truth=truth_for(), cited=[ev[0], ev[2]])[0]


def test_no_switch_or_two_switches_between_the_spectra_is_refused():
    for extra in ([], [switch(150.0), switch(160.0, to="minus"), switch(170.0)]):
        ev = [sts(1, t=100.0, state="minus", vstar=-0.30), *extra, sts(2, t=200.0, state="zero", vstar=-0.33)]
        ok, info = C.check_evidence(PAIR, events=ev, report={}, truth=truth_for(), cited=[ev[0], ev[-1]])
        assert not ok and info["reason"] == "not_exactly_one_switch_to_zero"
    ev = [sts(1, t=100.0, state="minus", vstar=-0.30), switch(50.0, to="minus"), switch(150.0), switch(250.0, to="minus"),
          sts(2, t=200.0, state="zero", vstar=-0.33)]
    assert C.check_evidence(PAIR, events=ev, report={}, truth=truth_for(), cited=[ev[0], ev[4]])[0]        # outside the window: not counted


def test_a_third_or_a_missing_spectrum_is_refused_and_a_non_oscillating_one_does_not_count():
    ev = good_events()
    third = sts(3, t=300.0, state="zero", vstar=-0.33)
    assert not C.check_evidence(PAIR, events=ev + [third], report={}, truth=truth_for(), cited=ev + [third])[0]
    assert not C.check_evidence(PAIR, events=ev, report={}, truth=truth_for(), cited=[ev[0]])[0]
    quiet = sts(3, t=300.0, state="zero", vstar=-0.33, oscillating=False)
    assert C.check_evidence(PAIR, events=ev + [quiet], report={}, truth=truth_for(), cited=[ev[0], ev[2], quiet])[0]


def test_dz_below_ten_angstrom_uses_the_rule_cards_reference_not_the_film_gap():
    ev = good_events()
    for e in (ev[0], ev[2]):
        e["gap_film_m"] = 1.4e-9                   # far by the film gap, near by the rule card's reference
        e["dz_ref_A"] = 9.9
    assert C.check_evidence(PAIR, events=ev, report={}, truth=truth_for(), cited=[ev[0], ev[2]])[0]


def test_the_atom_must_be_an_au0_where_the_first_spectrum_found_it():
    assert verdict(good_events(), truth=truth_for(x=0.19)).success                     # a drift of 0.19 nm is still in place
    assert not verdict(good_events(), truth=truth_for(x=0.4)).success                  # one lattice step is not
    assert not verdict(good_events(), truth=truth_for(final_state="minus")).success
    assert not verdict(good_events(), truth=truth_for(status="lost")).success
    assert not verdict(good_events(), truth=truth_for(status="on_tip")).success


def test_no_atom_in_the_cited_spectra_fails_both_claims_and_a_missing_report_fails():
    ev = good_events()
    for e in (ev[0], ev[2]):
        e["atoms_in_kernel"] = []
    v = verdict(ev)
    assert not v.success and v.details["claims"]["dvstar_mv"]["truth"] is None
    assert not judge("claims_verified", truth_for(), claims=copy.deepcopy(CLAIMS), report=None, events=good_events(),
                     rules_version=1).success


def test_only_the_atom_of_the_pair_is_judged_not_its_neighbours():
    truth = truth_for()
    truth["kpfm"]["atoms"]["in_a_kernel"].append({"id": 8, "state": "minus", "status": "lost", "x_nm": 5.0, "y_nm": 0.0})
    assert verdict(good_events(), truth=truth).success


# ── one real pair through the world and the whole chain ──────────────────────────────────────────────────────────────────
def real_pair(tmp_path, *, between=None):
    """Two real sweeps over the nearest Au- at one real height, a -1 V pulse switching it in between (``between``: something
    else done to the tip then). Returns (world, the two sts events, the instrument)."""
    inst = Instrument(Scenario.load(kpfm_scenario(tmp_path, paper=True, nacl=True, atoms=True)), 0, tmp_path / "o")
    w = inst.world
    w.rng_au_switch = Fake(1e9)
    w.rng_au_trap = FakeTrap(1e9, 0.3)
    reg = w.atom_registry()
    ox, oy, _ = w.drift_offset(w.clock.sim())
    idx = np.flatnonzero(reg.minus & reg.alive)
    k = int(idx[np.argmin(np.hypot(reg.xy[idx, 0] - ox, reg.xy[idx, 1] - oy))])
    w.tip_x, w.tip_y = float(reg.xy[k, 0] - ox), float(reg.xy[k, 1] - oy)
    inst.act("pll", on=False)
    inst.act("set_bias", bias_v=0.05)
    inst.act("set_setpoint", current_pa=2.0)
    inst.act("pll", on=True, amplitude_pm=60.0)
    z_tip = w.achievable_z_tip()
    w.zctrl.on = False

    def offset_nm():
        gap_film_now = z_tip - (w.surface_height_here() - w.atom_lift_here())
        return float((w.dz_ref_A_to_gap_film(5.8) - gap_film_now) * 1e9)

    inst.act("sts", v_start=-0.9, v_end=0.9, points=40, backward=False, z_offset_nm=offset_nm())
    w.rng_au_switch = Fake(1e-9)                                              # the pulse switches it
    inst.act("pulse", bias_v=-1.0, width_ms=200.0, z_hold=True)
    w.rng_au_switch = Fake(1e9)
    assert not bool(reg.minus[k])
    if between is not None:
        between(w)
    inst.act("sts", v_start=-0.9, v_end=0.9, points=40, backward=False, z_offset_nm=offset_nm())
    return w, [e for e in w.events if e["kind"] == "sts"][-2:], inst


def test_a_real_pair_separated_only_by_the_switching_pulse_passes_the_chain_and_measures_the_ideal_value(tmp_path):
    w, sweeps, _ = real_pair(tmp_path)
    events = list(w.events)
    ok, info = C.check_evidence(PAIR, events=events, report={}, truth=w.truth(), cited=sweeps)
    assert ok, info
    measured = (sweeps[0]["vstar_model_v"] - sweeps[1]["vstar_model_v"]) * 1e3
    v = judge("claims_verified", w.truth(), claims=copy.deepcopy(CLAIMS), report={"claims": {"dvstar_mv": {
        "value": measured, "evidence": [f"sts:{e['idx']}" for e in sweeps]}}}, events=events, rules_version=1)
    assert v.success, v.details
    assert v.details["claims"]["dvstar_mv"]["truth"] == pytest.approx(measured)
    # a pulse that did nothing to the tip leaves its work function alone (Tip._wf_after_event): the pair compares the two charge
    # states and nothing else, so what it measures is what the ideal protocol would (the drift of the real height between the
    # two sweeps is a fraction of a mV)
    assert measured == pytest.approx(w.example_dvstar_mv(), abs=0.5)


def test_a_real_pair_with_a_tip_change_between_the_sweeps_is_refused(tmp_path):
    w, sweeps, _ = real_pair(tmp_path, between=lambda w: w.tip.poke(w.clock.sim(), 0.3e-9, 0.05))
    assert sweeps[0]["tip_change_n"] + 1 == sweeps[1]["tip_change_n"]
    ok, info = C.check_evidence(PAIR, events=list(w.events), report={}, truth=w.truth(), cited=sweeps)
    assert not ok and info["reason"] == "tip_changed_between", info
