"""A tip event whose outcome is no_effect leaves the work function alone and draws nothing from its stream."""
from __future__ import annotations

import numpy as np
import pytest

from stmbench.instrument import Instrument
from stmsim.scenario import Scenario
from tests.test_atom_switching import Fake
from tests.test_atom_traps import FakeTrap
from tests.test_kpfm_world import kpfm_scenario


def _inst(tmp_path):
    return Instrument(Scenario.load(kpfm_scenario(tmp_path, paper=True, nacl=True, atoms=True)), 0, tmp_path / "o")


def test_a_minus_1_v_pulse_with_no_effect_changes_neither_vstar_nor_the_work_function_nor_the_stream(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    w.rng_au_switch = Fake(1e9)
    w.rng_au_trap = FakeTrap(1e9, 0.3)
    inst.act("pll", on=True, amplitude_pm=60.0)
    w.achievable_z_tip()
    w.zctrl.on = False                                            # open loop, oscillating

    gap = w.tip_height_m() - w.surface_height_here()               # the same gap asked of the model before and after (the
    before = (w.expected_kelvin_now(gap, 60e-12), w.tip.wf_offset_ev, w.tip.wf_rng.bit_generator.state, w.vstar_bare_v())
    inst.act("pulse", bias_v=-1.0, width_ms=100.0, z_hold=True)
    assert w.tip.events[-1].kind == "pulse" and w.tip.events[-1].detail["outcome"] == "no_effect"
    after = (w.expected_kelvin_now(gap, 60e-12), w.tip.wf_offset_ev, w.tip.wf_rng.bit_generator.state, w.vstar_bare_v())
    assert after[1] == before[1] and after[3] == before[3]        # the work function and the bare V*: bit for bit
    assert after[2] == before[2]                                  # not one number drawn from the stream
    # V*, delta f*, curvature at the same gap: the sample drifts laterally under the tip during the pulse's 0.1 s + settling
    # (the island map under the tip moves), a few microvolts; a 20 mV work-function jump would be four orders larger
    assert after[0][0] == pytest.approx(before[0][0], abs=2e-5)
    assert after[0][1] == pytest.approx(before[0][1], abs=1e-4) and after[0][2] == pytest.approx(before[0][2], rel=1e-3)


def test_an_event_that_does_change_the_tip_still_redraws_the_local_jump(tmp_path):
    inst = _inst(tmp_path)
    w = inst.world
    state0 = w.tip.wf_rng.bit_generator.state
    wf0 = w.tip.wf_offset_ev
    w.tip.spontaneous_change(w.clock.sim(), rng=np.random.default_rng(1))          # a rearrangement of the apex
    assert w.tip.wf_rng.bit_generator.state != state0 and w.tip.wf_offset_ev != wf0


def test_only_the_static_subthreshold_pulse_is_exempt_from_the_work_function_draw():
    """_wf_after_event returned early for every no_effect event; the exemption belongs to P8's switching pulse
    (static_subthreshold_pulse). Without the flag a no_effect event draws the local jump like any other event."""
    from stmsim.physics.tip import Tip
    jumps = {"range_ev": (-0.3, 0.3), "local_max_ev": 0.02, "pickup_vstar_shift_v": {}}

    def tip(static):
        t = Tip(rng=np.random.default_rng(3))
        t.wf_offset_ev = 0.1
        t.wf_rng = np.random.default_rng([0, 0x71D4])
        t.wf_jumps = dict(jumps)
        t.static_subthreshold_pulse = static
        return t

    t = tip(False)
    state, wf = t.wf_rng.bit_generator.state, t.wf_offset_ev
    out = t.pulse(1.0, -1.0, 0.1)
    assert out["outcome"] == "no_effect"
    assert t.wf_rng.bit_generator.state != state and t.wf_offset_ev != wf          # drew its local jump
    assert abs(t.wf_offset_ev - wf) <= jumps["local_max_ev"]
    t = tip(True)                                                                  # P8: as before, bit for bit
    state, wf = t.wf_rng.bit_generator.state, t.wf_offset_ev
    assert t.pulse(1.0, -1.0, 0.1)["outcome"] == "no_effect"
    assert t.wf_rng.bit_generator.state == state and t.wf_offset_ev == wf
