"""The Au atom's own short-range force: fitted to Fig. S1A, state independent, only near atoms."""
from __future__ import annotations

import numpy as np
import pytest

from stmbench.instrument import Instrument
from stmsim.physics.atoms import AtomForceParams
from stmsim.physics.forces import delta_f
from stmsim.scenario import Scenario
from tests.test_kpfm_world import kpfm_scenario

DZ = np.array([4.8, 5.0, 5.15, 5.3, 5.5, 5.7, 6.0, 6.5, 7.0]) * 1e-10
S1 = np.array([-1.37, -0.99, -0.76, -0.57, -0.42, -0.31, -0.20, -0.10, -0.065])


def test_the_default_force_reproduces_the_supplements_au0_minus_nacl_curve_within_the_reading_error():
    """In the original's frame: its dz is the oscillation's centre relative to the set point, our height = original - 0.456 A (median
    tip), the closest approach (the term's argument) is that minus the amplitude 0.22 A."""
    p = AtomForceParams()
    closest = DZ - 0.456e-10 - 0.22e-10
    df = delta_f(lambda z: -p.f_a_n * np.exp(-z / (p.lam_a_a * 1e-10)), closest, 0.22e-10, 23e3, 1800.0)
    assert np.sqrt(np.mean((df - S1) ** 2)) < 0.02 and np.abs(df - S1).max() < 0.035


def test_unknown_or_bad_force_keys_are_refused():
    with pytest.raises(Exception):
        AtomForceParams.from_yaml({"nope": 1})
    with pytest.raises(ValueError):
        AtomForceParams.from_yaml({"lam_a_a": 0.0})


def test_the_world_force_over_an_atom_is_stronger_than_beside_it_and_equal_for_both_states(tmp_path):
    inst = Instrument(Scenario.load(kpfm_scenario(tmp_path, paper=True, nacl=True, atoms=True)), 0, tmp_path / "o")
    w = inst.world
    reg = w.atom_registry()
    idx = np.flatnonzero(~reg.minus)
    k = int(idx[np.argmin(np.hypot(reg.xy[idx, 0], reg.xy[idx, 1]))])
    sx, sy = reg.xy[k]
    t_on = w._au_force_term(sx, sy)
    t_off = w._au_force_term(sx + 1.2e-9, sy)
    assert t_on[2] == pytest.approx(1.0, abs=1e-6)
    assert t_off is None or t_off[2] < 1e-3
    reg.set_state(k, True, 0.0, "test")
    assert w._au_force_term(sx, sy) == t_on                    # the same for Au-
