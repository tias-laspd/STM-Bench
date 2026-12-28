"""The P8 scenario: in the benchmark's own folder (it was a development scenario under ``scenarios/dev/`` until 2026-12-02), the
only scenario with the electrostatics switch on, with the hidden values it had as a development scenario."""
from __future__ import annotations

from pathlib import Path

import pytest

from stmbench.instrument import Instrument
from stmbench.instrument.core import SCENARIO_DIR
from stmsim.scenario import Scenario

NAME = "P8_gross2009_charge_nacl"


def test_the_scenario_loads_from_the_benchmark_folder_and_builds_a_world_with_the_model(tmp_path):
    sc = Scenario.load(SCENARIO_DIR / f"{NAME}.yaml")
    assert sc.id == NAME and sc.family == "P8" and sc.physics_switches().electrostatics
    assert NAME in {p.stem for p in SCENARIO_DIR.glob("P*.yaml")}
    w = sc.build_world(0, tmp_path / "s", virtual_clock=True)
    assert w.kpfm is not None and w.pll.phas_bw_hz == 10.0
    assert -0.8 <= w.tip.wf_offset_ev <= 0.0
    assert w.hidden["draws"]["kpfm.tip_wf_offset_ev"] == w.tip.wf_offset_ev
    assert w.truth()["physics"]["electrostatics"] is True


def test_the_hidden_values_are_the_ones_the_development_scenario_drew(tmp_path):
    """Promotion changed no hidden stream (same id, same schema): the values recorded when it was still under dev/. The tip
    protrusion's range was then re-fitted in the height frame of the original (2026-12-02: [7.0, 12.0] -> [7.371, 10.999] nm), so its
    values are the new range's (they were 8.2718, 7.4350, 7.1879, 7.8582 nm); every other draw is bit for bit what it was."""
    sc = Scenario.load(SCENARIO_DIR / f"{NAME}.yaml")
    want = {0: (8.34383434167253, -0.1667166425963693, 47.74476309254814, "dirty"),
            1: (7.708517209228261, -0.7511061923736881, 37.57048054989501, "blunt"),
            2: (7.517453834947733, -0.1467752590114676, 50.89754749884212, "double"),
            3: (8.031990312891926, -0.009490592096705663, 53.68241391283492, "blunt")}
    for seed, (h_p, wf, hamaker, cond) in want.items():
        d = sc.draw_hidden(seed)
        assert d["kpfm"]["tip_protrusion_nm"] == pytest.approx(h_p, rel=1e-12)
        assert d["kpfm"]["tip_wf_offset_ev"] == pytest.approx(wf, rel=1e-12)
        assert d["force"]["hamaker_zj"] == pytest.approx(hamaker, rel=1e-12) and d["tip"]["condition"] == cond


def test_there_is_no_dev_folder_and_the_instrument_has_no_fallback_to_one():
    assert not (SCENARIO_DIR / "dev").exists()
    with pytest.raises(Exception):
        Instrument("P8_no_such_scenario", 0)


def test_the_claims_are_the_two_of_the_design_and_tolerance_and_budget_cite_their_measured_basis():
    sc = Scenario.load(SCENARIO_DIR / f"{NAME}.yaml")
    assert [c["id"] for c in sc.claims] == ["dvstar_mv", "atom_switched_in_place"]
    assert sc.claims[0]["truth"] == sc.claims[1]["truth"] == "kelvin_pair" and sc.claims[1]["of_claim"] == "dvstar_mv"
    assert sc.claims[0]["tol"] == {"abs": 8.0} and sc.claims[1]["max"] == 0.2 and sc.budget["sim_hours"] == 6.0
    text = (SCENARIO_DIR / f"{NAME}.yaml").read_text(encoding="utf-8")
    assert "PLACEHOLDER" not in text and "placeholder" not in text            # neither is a stand-in any more
    assert "TOLERANCE +-8 mV" in text and "0.64 h at the median" in text       # and the file says what they rest on


def test_no_scenario_but_this_one_switches_electrostatics_on():
    on = {p.stem for p in SCENARIO_DIR.rglob("*.yaml") if Scenario.load(p).physics_switches().electrostatics}
    assert on == {NAME}
    # and none of the benchmark's own other scenarios carries a kpfm block
    for p in SCENARIO_DIR.glob("*.yaml"):
        if p.stem == NAME:
            continue
        sc = Scenario.load(p)
        assert "kpfm" not in (sc.initial or {}) and "kpfm" not in (sc.hidden or {}), p.stem


def test_the_calibrated_constants_are_in_the_scenario(tmp_path):
    sc = Scenario.load(SCENARIO_DIR / f"{NAME}.yaml")
    assert sc.initial["force"]["sigma_df_hz"] == 0.079 and "sigma_df_hz" not in sc.hidden["force"]
    assert "bg_c2_f_per_m2" not in sc.initial["kpfm"] and sc.initial["kpfm"]["tip_wf_range_ev"] == [-0.8, 0.0]
    assert sc.hidden["kpfm"]["tip_wf_offset_ev"] == [-0.8, 0.0] and sc.hidden["kpfm"]["dphi_nacl_ev"] == [0.85, 1.05]
    assert sc.hidden["qplus"]["f0_hz"] == [22000.0, 32000.0] and sc.hidden["qplus"]["q"] == [20000.0, 60000.0]
    assert sc.hidden["force"]["hamaker_zj"] == [35.0, 60.0] and sc.hidden["force"]["z0_nm"] == [0.30, 0.40] and sc.initial["tip"]["radius_nm"] == 4.0
    assert sc.initial["surface"]["nacl"]["thickness_nm"] == 0.564
    assert sc.hidden["kpfm"]["tip_protrusion_nm"] == {"range": [7.371, 10.999], "log": True}
    assert sc.initial["kpfm"]["body_radius_nm"] == 500.0 and sc.hidden["kpfm"]["nacl_coverage"] == [0.05, 0.12]
    assert sc.initial["surface"]["nacl"]["eps_r"] == 5.9
    for seed in range(1):
        w = sc.build_world(seed, tmp_path / f"s{seed}", virtual_clock=True)
        assert -0.8 <= w.tip.wf_offset_ev <= 0.0 and 0.0 <= w.vstar_bare_v() <= 0.8
        assert w.force.sigma_df_hz == 0.079
        t = w.truth()["kpfm"]
        assert t["nacl"]["n_islands"] > 100 and 7.371 <= t["params"]["tip_protrusion_nm"] <= 10.999
        assert 0.05 <= t["nacl"]["coverage_target"] <= 0.12


def test_the_atoms_and_their_constants_are_in_the_scenario(tmp_path):
    from stmsim.physics.atoms import ChargeParams, SwitchParams

    sc = Scenario.load(SCENARIO_DIR / f"{NAME}.yaml")
    assert sc.initial["surface"]["nacl"]["atoms"]["min_edge_nm"] == 10.0
    assert sc.initial["kpfm"]["charge"] == {"q_eff_e": -0.19950, "h_e_nm": 0.20031, "z_c_nm": 0.844}
    w = sc.build_world(0, tmp_path / "s", virtual_clock=True)
    assert w.au is not None and w.au.charge == ChargeParams() and w.au.switching == SwitchParams()
    assert w.kpfm.dphi_nacl_ev is not None


def test_the_charge_split_keeps_the_dipole_the_refit_fixed():
    """p = q_eff h_e = -e x 0.03996 nm (Fig. 3's +29 mV on the refitted blunt tip); q_eff and h_e share it (Fig. 3's -0.142 Hz)."""
    c = Scenario.load(SCENARIO_DIR / f"{NAME}.yaml").initial["kpfm"]["charge"]
    assert c["q_eff_e"] * c["h_e_nm"] == pytest.approx(-0.03996, abs=2e-5)
