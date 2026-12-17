"""The noise model's transient spikes: dead ones are skipped, the numbers stay the same."""
from __future__ import annotations

import numpy as np

from stmsim.physics.noise import NoiseModel


def _model(spikes):
    m = NoiseModel(np.random.default_rng(11))
    m.spikes = list(spikes)
    return m


def test_spikes_that_add_exactly_nothing_change_no_bit_and_are_not_evaluated(monkeypatch):
    t = 100.0 + np.arange(256) * 0.002                       # one scan line
    live = [(100.1, 3e-12, 0.02), (99.9, -2e-12, 0.05)]       # one starts inside the line, one is decaying
    dead = [(t[-1] + 0.001 + 0.01 * i, 1e-12, 0.02) for i in range(2000)] \
        + [(100.0 - 750.0 * 0.02 - 1.0 - i, 1e-12, 0.02) for i in range(3000)]    # not yet started / over 750 tau ago
    want = _model(live).current_series(1e-9, t)
    sizes = []
    real = np.exp
    monkeypatch.setattr(np, "exp", lambda x, *a, **k: sizes.append(np.size(x)) or real(x, *a, **k))
    m = _model(live + dead)
    got = m.current_series(1e-9, t)
    monkeypatch.setattr(np, "exp", real)
    assert np.array_equal(got, want)
    assert sum(sizes) <= 2 * t.size                          # the live ones only, never thousands of dead ones
    assert len(m.spikes) == len(live) + len(dead)            # the list itself is kept


def test_a_dead_spike_still_acts_when_a_later_call_asks_for_an_earlier_time():
    t_late, t_early = 100.0 + np.arange(8) * 0.002, 50.0 + np.arange(8) * 0.002
    with_spike, without = _model([(50.0, 5e-12, 0.02)]), _model([])
    with_spike.current_series(0.0, t_late)                   # long after it: nothing, and the list keeps it
    without.current_series(0.0, t_late)
    diff = with_spike.current_series(0.0, t_early) - without.current_series(0.0, t_early)
    assert np.allclose(diff, 5e-12 * np.exp(-(t_early - 50.0) / 0.02), rtol=1e-6, atol=1e-21)
