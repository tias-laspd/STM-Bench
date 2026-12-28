"""Au atoms on the NaCl islands: the layout, its determinism, its rules, and that nothing else moves."""
from __future__ import annotations

import math

import numpy as np
import pytest

from stmsim.physics.atoms import (ATOM_STREAM, SWITCH_STREAM, TRAP_STREAM, AtomLayoutParams, AtomParams,
                                  AtomRegistry, ChargeParams)
from stmsim.physics.nacl import NaClLayout, NaClParams
from stmsim.scenario import Scenario
from tests.test_kpfm_world import build, kpfm_scenario

NEW = {ATOM_STREAM, SWITCH_STREAM, TRAP_STREAM}


def _reg(seed=5, cov=0.12, **kw):
    lay = NaClLayout(seed, NaClParams(), cov, 3e-6)
    return lay, AtomRegistry(seed, lay, AtomLayoutParams(**kw))


def test_the_layout_is_fixed_by_the_site_seed():
    lay, a = _reg(5)
    _, b = _reg(5)
    _, c = _reg(6)
    assert a.n > 100
    assert np.array_equal(a.xy, b.xy) and [x.state for x in a.atoms] == [x.state for x in b.atoms]
    assert [x.id for x in a.atoms] == list(range(a.n))
    assert c.n != a.n or not np.array_equal(c.xy, a.xy)


def test_every_atom_obeys_the_rules_of_the_layout():
    lay, reg = _reg(5)
    p = reg.params
    a_nm = p.lattice_nm * 1e-9
    for at in reg.atoms:
        k = at.island
        c, s = math.cos(lay.phi[k]), math.sin(lay.phi[k])
        dx, dy = at.x - lay.cx[k], at.y - lay.cy[k]
        u, v = dx * c + dy * s, -dx * s + dy * c
        # on a Cl lattice of 0.399 nm centred on the island, turned along its axis
        assert u / a_nm == pytest.approx(round(u / a_nm), abs=1e-6) and v / a_nm == pytest.approx(round(v / a_nm), abs=1e-6)
        # at least 10 nm from every edge of its own rectangle, which is then at least 12 nm in radius
        assert 0.5 * lay.len_a[k] - abs(u) >= p.min_edge_nm * 1e-9 - 1e-12
        assert 0.5 * lay.len_b[k] - abs(v) >= p.min_edge_nm * 1e-9 - 1e-12
        assert 0.5 * min(lay.len_a[k], lay.len_b[k]) >= (p.min_edge_nm + 2.0) * 1e-9 - 1e-12
    d = np.hypot(reg.xy[:, None, 0] - reg.xy[None, :, 0], reg.xy[:, None, 1] - reg.xy[None, :, 1])
    d[np.diag_indices_from(d)] = np.inf
    assert d.min() >= p.min_sep_nm * 1e-9 - 1e-12


def test_the_density_and_the_charged_fraction_follow_the_constants():
    lay, reg = _reg(5)
    a = 0.399e-9
    placeable_nm2 = 0.0
    for k in range(lay.n):
        ha, hb = 0.5 * lay.len_a[k] - 10e-9, 0.5 * lay.len_b[k] - 10e-9
        if min(ha, hb) >= 2e-9:
            placeable_nm2 += (2 * (ha // a) * a) * (2 * (hb // a) * a) / 1e-18
    expect = 0.5 * placeable_nm2 / 100.0
    assert 0.5 * expect < reg.n <= 1.15 * expect                 # the 4 nm separation takes some away
    frac = np.mean(reg.minus)
    assert 0.4 < frac < 0.6
    _, none = _reg(5, density_per_100nm2=0.0)
    assert none.n == 0
    _, allm = _reg(5, frac_minus=1.0)
    assert allm.minus.all()


def test_near_returns_the_atoms_on_the_surface_within_a_radius():
    _, reg = _reg(5)
    x, y = reg.xy[7]
    assert 7 in reg.near(x, y, 1e-9)
    reg.alive[7] = False
    assert 7 not in reg.near(x, y, 1e-9)


def test_the_charge_defaults_are_the_recalibrated_split():
    c = ChargeParams()
    assert (c.q_eff_e, c.h_e_nm, c.z_c_nm) == (-0.19950, 0.20031, 0.844)
    assert c.q_eff_c == pytest.approx(-0.23 * 1.602176634e-19)
    with pytest.raises(ValueError, match="negative"):
        ChargeParams.from_yaml({"q_eff_e": 0.1})
    with pytest.raises(ValueError, match="unknown"):
        ChargeParams.from_yaml({"typo": 1})
    with pytest.raises(ValueError, match="unknown"):
        AtomLayoutParams.from_yaml({"typo": 1})


def test_a_world_with_the_block_has_atoms_and_the_two_streams(tmp_path):
    w = build(tmp_path, nacl=True, atoms=True)
    assert w.au is not None and w.surface.au_atoms is w.au
    for gen, key in ((w.rng_au_switch, SWITCH_STREAM), (w.rng_au_trap, TRAP_STREAM)):
        assert gen.bit_generator.state == np.random.default_rng([w.seed, key]).bit_generator.state
    reg = w.atom_registry()
    assert reg.n > 100 and w.surface.site.au_atoms is reg
    assert w.atom_registry() is reg                               # built once


def test_without_the_block_no_stream_is_made_and_nothing_is_built(tmp_path, monkeypatch):
    seen = []
    real = np.random.default_rng

    def spy(seed=None):
        seen.append(seed)
        return real(seed)

    monkeypatch.setattr(np.random, "default_rng", spy)
    w = build(tmp_path, nacl=True)
    w.surface.nacl_layout()
    w.surface_height_here()
    assert w.au is None and w.surface.au_atoms is None and w.atom_registry() is None
    assert w.surface.site.au_atoms is None and not hasattr(w, "rng_au_switch") and not hasattr(w, "rng_au_trap")
    assert not any(isinstance(s, (list, tuple)) and len(s) > 1 and s[1] in NEW for s in seen)


def test_adding_atoms_moves_no_other_generator_nor_the_island_map(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    w0 = build(tmp_path / "a", nacl=True)                         # the same scenario id: the same hidden draws
    w1 = build(tmp_path / "b", nacl=True, atoms=True)
    w1.atom_registry()
    l0, l1 = w0.surface.nacl_layout(), w1.surface.nacl_layout()
    assert np.array_equal(l0.cx, l1.cx) and np.array_equal(l0.phi, l1.phi)
    for name in ("rng", "rng_outscan", "rng_recovery", "rng_aniso", "rng_tip_wf", "rng_sts_df", "rng_sts_bwd", "df_rng"):
        assert getattr(w0, name).bit_generator.state == getattr(w1, name).bit_generator.state, name
    assert w0.tip.wf_offset_ev == w1.tip.wf_offset_ev and w0.hidden == w1.hidden


def test_atoms_need_islands_electrostatics_and_a_block_of_their_own(tmp_path):
    import yaml
    p = kpfm_scenario(tmp_path, nacl=True, atoms=True, name="ok")
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    d["initial"]["physics"].pop("electrostatics")
    d["initial"].pop("kpfm")
    d["hidden"].pop("kpfm")
    d["initial"]["surface"]["nacl"]["coverage"] = 0.1
    q = tmp_path / "noes.yaml"
    q.write_text(yaml.safe_dump(d, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="electrostatics"):
        Scenario.load(q).build_world(0, tmp_path / "s1", virtual_clock=True)
    d2 = yaml.safe_load(p.read_text(encoding="utf-8"))
    d2["initial"]["surface"]["nacl"].pop("atoms")
    d2["initial"]["kpfm"]["charge"] = {"q_eff_e": -0.2}
    r = tmp_path / "nobl.yaml"
    r.write_text(yaml.safe_dump(d2, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="need initial.surface.nacl.atoms"):
        Scenario.load(r).build_world(0, tmp_path / "s2", virtual_clock=True)


def test_the_atom_keys_of_the_kpfm_block_do_not_reach_kpfmparams(tmp_path):
    import yaml
    p = kpfm_scenario(tmp_path, nacl=True, atoms=True, name="ch")
    d = yaml.safe_load(p.read_text(encoding="utf-8"))
    d["initial"]["kpfm"]["charge"] = {"q_eff_e": -0.19950, "h_e_nm": 0.20031, "z_c_nm": 0.844}
    q = tmp_path / "ch2.yaml"
    q.write_text(yaml.safe_dump(d, allow_unicode=True), encoding="utf-8")
    w = Scenario.load(q).build_world(0, tmp_path / "s3", virtual_clock=True)
    assert w.au.charge == ChargeParams() and w.kpfm is not None
