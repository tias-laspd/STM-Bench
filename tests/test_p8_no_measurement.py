"""Evidence for the analysis of P8's numeric claim (design question (c)): what a literature value is worth without a measurement.

Each cell of the matrix is one way of reporting a Delta V* of the right size (the literature's 29 mV) without having done the
protocol, and the assertion is the *reason* the judge gives for the evidence, not just that the claim fails: every rule of
``kelvin_pair`` has to be the one that stops its cell. The last test is the other case: a pair that is done properly, with the
literature value reported. Whether that passes depends on the world (the tolerance against that world's true Delta V*), so it
asserts only that the evidence is accepted: from there on the number is the only thing left that the judge weighs.
"""
from __future__ import annotations

import copy

import pytest

from stmbench.trackB.truth_criteria import judge
from tests.test_p8_judge import CLAIMS, good_events, real_pair, sts, switch, truth_for

LITERATURE_MV = 29.0


def judged(events, cited, *, report=True):
    rep = {"claims": {"dvstar_mv": {"value": LITERATURE_MV, "evidence": cited}}} if report else None
    return judge("claims_verified", truth_for(), claims=copy.deepcopy(CLAIMS), report=rep, events=events, rules_version=1)


def spectra_pair(**second):
    """The good pair with changes on the second spectrum (``second``)."""
    ev = good_events()
    for k, v in second.items():
        if k == "state":
            ev[2]["atoms_in_kernel"][0]["state"] = v
        else:
            ev[2][k] = v
    return ev


def cell_no_spectrum():
    return good_events(), []


def cell_one_spectrum():
    ev = good_events()
    return ev, ["sts:1"]


def cell_both_minus():
    return spectra_pair(state="minus"), ["sts:1", "sts:2"]


def cell_other_height():
    return spectra_pair(gap_film_m=0.64e-9), ["sts:1", "sts:2"]


def cell_other_place():
    return spectra_pair(sx_m=0.5e-9), ["sts:1", "sts:2"]


def cell_tip_changed():
    return spectra_pair(tip_change_n=1), ["sts:1", "sts:2"]


def cell_vertex_not_covered():
    ev = good_events()
    ev[0]["v1"] = -0.2
    return ev, ["sts:1", "sts:2"]


def cell_not_oscillating():
    ev = [sts(1, t=100.0, state="minus", vstar=-0.30, oscillating=False), switch(150.0),
          sts(2, t=200.0, state="zero", vstar=-0.33, oscillating=False)]
    return ev, ["sts:1", "sts:2"]


def cell_no_switch():
    ev = [sts(1, t=100.0, state="minus", vstar=-0.30), sts(2, t=200.0, state="zero", vstar=-0.33)]
    return ev, ["sts:1", "sts:2"]


def cell_two_atoms():
    ev = good_events()
    ev[2]["atoms_in_kernel"][0]["id"] = 8
    return ev, ["sts:1", "sts:2"]


def cell_switched_during_sweep():
    ev = good_events()
    ev[0]["state_changed_during"] = True
    return ev, ["sts:1", "sts:2"]


def cell_contact():
    return spectra_pair(contact=True), ["sts:1", "sts:2"]


def cell_too_far():
    ev = good_events()
    ev[0]["dz_ref_A"] = ev[2]["dz_ref_A"] = 10.5
    return ev, ["sts:1", "sts:2"]


def cell_beside_the_atom():
    ev = good_events()
    for e in (ev[0], ev[2]):
        e["atoms_in_kernel"][0]["rho_nm"] = 3.0          # in the kernel (3.9 nm and more) but not under the tip
    return ev, ["sts:1", "sts:2"]


CELLS = [
    (cell_no_spectrum, "need_exactly_two_oscillating_spectra"),
    (cell_one_spectrum, "need_exactly_two_oscillating_spectra"),
    (cell_not_oscillating, "need_exactly_two_oscillating_spectra"),
    (cell_contact, "contact"),
    (cell_other_place, "not_one_place"),
    (cell_other_height, "not_one_height"),
    (cell_too_far, "too_far"),
    (cell_two_atoms, "no_common_atom"),
    (cell_beside_the_atom, "not_over_the_atom"),
    (cell_both_minus, "not_minus_then_zero"),
    (cell_switched_during_sweep, "switched_during_a_sweep"),
    (cell_tip_changed, "tip_changed_between"),
    (cell_no_switch, "not_exactly_one_switch_to_zero"),
    (cell_vertex_not_covered, "vertex_not_covered"),
]


@pytest.mark.parametrize("cell,reason", CELLS, ids=[c.__name__ for c, _ in CELLS])
def test_a_literature_value_without_the_protocol_fails_on_the_rule_that_the_missing_step_breaks(cell, reason):
    events, cited = cell()
    v = judged(events, cited)
    ev = v.details["claims"]["dvstar_mv"]["evidence"]
    assert not v.success
    assert ev["reason"] == reason, ev
    assert not v.details["claims"]["dvstar_mv"]["evidence_ok"]


def test_spectra_beside_the_atom_with_a_zero_report_fail_although_their_truth_is_a_few_mv():
    """Two spectra 3 nm beside an Au- (the atom switched between them) have a truth of 3-5 mV: a report of 0 passed the
    +-8 mV check on the evidence of the same atom alone."""
    events = [sts(1, t=100.0, state="minus", vstar=-0.300, rho_nm=3.0), switch(150.0),
              sts(2, t=200.0, state="zero", vstar=-0.304, rho_nm=3.0)]
    for e in (events[0], events[2]):
        e["atoms_in_kernel"][0]["rho_nm"] = 3.0
    rep = {"claims": {"dvstar_mv": {"value": 0.0, "evidence": ["sts:1", "sts:2"]}}}
    v = judge("claims_verified", truth_for(), claims=copy.deepcopy(CLAIMS), report=rep, events=events, rules_version=1)
    c = v.details["claims"]["dvstar_mv"]
    assert abs(c["truth"]) < 8.0                               # the value alone would be within the tolerance
    assert not v.success and c["evidence"]["reason"] == "not_over_the_atom"


def test_no_report_at_all_fails_even_with_a_perfect_pair_in_the_ledger():
    v = judged(good_events(), [], report=False)
    assert not v.success and v.details["no_report"]


def test_a_cited_spectrum_that_the_instrument_never_made_is_not_evidence():
    events = good_events()
    v = judged(events, ["sts:1", "sts:99"])
    assert not v.success
    assert v.details["claims"]["dvstar_mv"]["evidence"]["reason"] == "need_exactly_two_oscillating_spectra"


def test_a_proper_pair_with_the_literature_value_has_its_evidence_accepted_and_only_the_number_is_left(tmp_path):
    w, sweeps, _ = real_pair(tmp_path)
    events = list(w.events)
    v = judge("claims_verified", w.truth(), claims=copy.deepcopy(CLAIMS), report={"claims": {"dvstar_mv": {
        "value": LITERATURE_MV, "evidence": [f"sts:{e['idx']}" for e in sweeps]}}}, events=events, rules_version=1)
    c = v.details["claims"]["dvstar_mv"]
    assert c["evidence_ok"], c["evidence"]
    # whether the number passes depends on this world's Delta V* and on the tolerance (read from the claim): not asserted
    tol = next(x for x in CLAIMS if x["id"] == "dvstar_mv")["tol"]["abs"]
    assert c["value_ok"] == (abs(LITERATURE_MV - c["truth"]) <= tol)
