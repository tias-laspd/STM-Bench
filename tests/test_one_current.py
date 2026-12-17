"""One junction, one current (DESIGN round v3, FIDELITY's "Junction and electronics").

Until 2026-12 the loop, the status and the images took the current from ``current_metal``, while a
bias spectrum took it from ``iv_curve``, which also carries the densities of states (about 1.6 near
the Fermi energy on Cu(111) and Au(111); the standing waves counted twice in P2 and P3). A spectrum
at the loop's own height and bias read 1.1 to 1.9 times the setpoint. With the qPlus sensor
oscillating the loop holds the cycle average, but the status with the loop open, an image's
current channel, the settling transients and a spectrum left it out.

Now ``World.junction_current`` decides the current at a height and ``World.spectrum_current`` scales
the shape of ``iv_curve`` so that at the bias set now it carries that current."""
from __future__ import annotations

import math

import numpy as np
import pytest

from stmbench.instrument import Instrument
from stmsim.physics.junction import current_metal, iv_curve
from stmsim.physics.tip import Apex
from stmsim.physics.world import World

P1 = "P1_barth1990_au111"
P2 = "P2_standing_waves_cu111"
P3 = "P3_corral_cu111"
P4 = "P4_atom_positioning_cu111"
P5 = "P5_sader_jarvis_qplus"
SEED = 2
SETPOINT_PA = 200.0
SECOND = Apex(1.2e-9, 0.4e-9, -0.03e-9, 0.8)


def _noise_off(w) -> None:
    """The electrometer reads the model's current exactly (the clamp stays)."""
    w.noise.current_series = lambda i, t: np.array(np.broadcast_to(np.asarray(i, float), np.shape(t)))
    w.noise.current_sample = lambda i, t: float(i)


def _quiet(tip) -> None:
    tip.lambda_per_s = 0.0
    tip.metastable = False


def _sharp(tip):
    tip.apexes = [Apex(0.0, 0.0, 0.0, 1.0)]


def _blunt(tip):
    _sharp(tip)
    tip.apply_condition("blunt", 0.6)


def _dirty(tip):
    _sharp(tip)
    tip.apply_condition("dirty", 0.7)


def _double(tip):
    tip.apexes = [Apex(0.0, 0.0, 0.0, 1.0), Apex(*SECOND.as_tuple())]


def _world(tmp_path, scenario: str, make_tip=_sharp):
    inst = Instrument(scenario, SEED, tmp_path / "run")
    w = inst.world
    make_tip(w.tip)
    _quiet(w.tip)
    _noise_off(w)
    inst.act("set_setpoint", current_pa=SETPOINT_PA)
    return inst, w


def _read_at_set_bias(w, z_offset_m: float = 0.0) -> tuple[float, float]:
    """(the spectrum's value at the bias set now, the junction's current at the sweep's gap)."""
    b = w.bias_v
    c = w.sts_curve(b - 0.02, b + 0.02, 41, z_offset_m=z_offset_m, integ_s=0.005)
    assert c["v"][20] == pytest.approx(b, abs=1e-12)
    return float(c["i"][20]), float(w.junction_current(c["gap_m"]))


@pytest.mark.parametrize("scenario", [P1, P2, P3, P4, P5])
@pytest.mark.parametrize("make_tip", [_sharp, _blunt, _dirty, _double], ids=["sharp", "blunt", "dirty", "double"])
def test_a_spectrum_reads_the_junctions_current_at_the_set_bias(tmp_path, scenario, make_tip):
    """Noise off, the spectrum at the bias set now equals ``junction_current`` at its own gap, to 1e-9
    relative, loop closed or open, at the setpoint height and 0.1 nm away, at +50 mV, -0.3 V and
    +0.5 V; with the loop closed at zero offset that is the setpoint itself, and open at zero
    offset it is what the status reads."""
    inst, w = _world(tmp_path, scenario, make_tip)
    for bias in (0.05, -0.3, 0.5):
        inst.act("set_bias", bias_v=bias)
        for closed in (True, False):
            inst.act("feedback", on=closed)
            for off in (0.0, 0.1e-9):
                got, want = _read_at_set_bias(w, off)
                assert got == pytest.approx(want, rel=1e-9), (scenario, bias, closed, off)
                if off == 0.0 and closed:
                    assert got == pytest.approx(math.copysign(SETPOINT_PA * 1e-12, bias), rel=1e-6), (bias, got)
                if off == 0.0 and not closed:
                    assert got == pytest.approx(w._dc_current(), rel=1e-9), (bias, got)
                if off > 0.0:
                    assert abs(got) < abs(w._dc_current())            # farther away, less current
        inst.act("feedback", on=True)


@pytest.mark.parametrize("scenario", [P2, P3])
def test_a_spectrum_reads_the_setpoint_at_a_bright_and_a_dark_place_of_the_standing_waves(tmp_path, scenario):
    """The local density of states changes the shape of a spectrum, not what the loop has fixed at its
    bias: at the brightest and the darkest place of a stretch of the standing waves it reads the setpoint."""
    inst, w = _world(tmp_path, scenario)
    bias = 0.05
    inst.act("set_bias", bias_v=bias)
    ox, oy, _ = w.drift_offset(w.clock.sim())
    if scenario == P3:
        cx, cy = w.surface.site.adatoms.ring["centre_nm"]
        pts = [(cx - ox * 1e9 + d, cy - oy * 1e9) for d in np.linspace(-3.0, 3.0, 25)]
    else:
        pts = [(d, 0.0) for d in np.linspace(-6.0, 6.0, 49)]
    rho = [float(w.surface.ldos_at((x * 1e-9) + ox, (y * 1e-9) + oy).rho(np.array([bias]))[0]) for x, y in pts]
    bright, dark = pts[int(np.argmax(rho))], pts[int(np.argmin(rho))]
    assert max(rho) / min(rho) > 1.02                  # there is something to tell apart
    seen = []
    for x, y in (bright, dark):
        inst.act("move_tip", x_nm=x, y_nm=y, speed_nm_s=2000.0)
        inst.act("wait", seconds=1.0)
        got, want = _read_at_set_bias(w)
        assert got == pytest.approx(want, rel=1e-9)
        assert got == pytest.approx(SETPOINT_PA * 1e-12, rel=1e-3), (x, y, got)
        seen.append(got)
    assert seen[0] == pytest.approx(seen[1], rel=1e-3)


def test_the_new_curve_is_the_old_curve_times_one_number(tmp_path):
    """The shape of a spectrum, and so every band edge and peak, is as it was: new / old is one number
    over the whole sweep (and the normalised dI/dV with it)."""
    inst, w = _world(tmp_path, P3)
    cx, cy = w.surface.site.adatoms.ring["centre_nm"]
    sx, sy = cx * 1e-9, cy * 1e-9
    vs = np.linspace(-0.6, 0.6, 64)                    # an even count: no point at exactly 0 V
    for bias in (0.05, -0.4, 0.3):
        inst.act("set_bias", bias_v=bias)
        for gap in (0.45e-9, 0.7e-9):
            rho = w.ldos_under_tip(sx, sy)
            old = iv_curve(vs, gap, w.phi_junction(), rho, w.tip.ldos)
            new = w.spectrum_current(vs, gap, rho)
            ratio = new / old
            np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12, atol=0.0)
            np.testing.assert_allclose(np.gradient(new, vs) / np.max(np.abs(np.gradient(new, vs))),
                                       np.gradient(old, vs) / np.max(np.abs(np.gradient(old, vs))),
                                       rtol=1e-12, atol=1e-15)
    far = w.spectrum_current(vs, 40e-9, w.ldos_under_tip(sx, sy))      # beyond about 34 nm: no current
    assert not far.any()


@pytest.mark.parametrize("amp_pm", [50.0, 100.0])
def test_with_the_sensor_oscillating_every_reading_of_the_junction_agrees(tmp_path, amp_pm):
    """At 50 and 100 pm the loop holds the cycle average, and the status with the loop closed, the status
    right after opening it, an image's current channel, a settled transient, the first point of a Z
    spectrum and a spectrum at the set bias all say the setpoint (they said 84, 82, 134 and 209 pA of a
    200 pA setpoint at 100 pm before)."""
    inst, w = _world(tmp_path, P5)
    inst.act("set_bias", bias_v=0.05)
    inst.act("pll", on=True, amplitude_pm=amp_pm)
    inst.act("wait", seconds=5.0)
    assert w.osc_factor() > 1.1
    want = SETPOINT_PA * 1e-12
    r = inst.act("scan", center_x_nm=0.0, center_y_nm=0.0, size_nm=5.0, pixels=48, line_time_s=0.5)
    img = np.asarray(inst.frame(r["frame"], "current")["array"], float)
    img = img if abs(np.median(img)) < 1e-6 else img * 1e-12          # a frame may be in pA
    assert float(np.median(img)) == pytest.approx(want, rel=2e-2)
    readings = {"status, loop closed": w._dc_current()}
    w._schedule_step_transient("probe")
    readings["settled transient"] = float(w.transients[-1].i[-1])
    inst.act("feedback", on=False)                       # opened at the height it held
    readings["status, loop open"] = w._dc_current()
    got, _ = _read_at_set_bias(w)
    readings["spectrum at the set bias"] = got
    z = w.zspec_curve(21, 1e-11, 0.0)
    readings["first point of a Z spectrum"] = float(np.asarray(z["i"], float)[0])
    closed = {k: v for k, v in readings.items() if "open" not in k and "spectrum" not in k and "Z spectrum" not in k}
    for name, i in closed.items():
        assert i == pytest.approx(want, rel=2e-3), (name, i)
    # opened, the tip sits where the loop's Z left it, a few picometres off the setpoint height
    # (the loop's own Z noise and creep), and every reading of it says the same
    opened = [v for k, v in readings.items() if k not in closed]
    assert opened[0] == pytest.approx(want, rel=0.08)
    for i in opened[1:]:
        assert i == pytest.approx(opened[0], rel=5e-3), readings


def _session(tmp_path, tag: str, before: bool) -> dict:
    """A scan, a move, a pulse, a poke, a Z spectrum and a scan with a sensor that does not oscillate,
    with the current taken from ``junction_current`` or, ``before``, from ``current_metal`` where
    each call site took it."""
    with pytest.MonkeyPatch.context() as mp:
        if before:
            def old(self, gap_m, *, bias_v=None, phi_ev=None, osc=None):
                return current_metal(gap_m, self.bias_v if bias_v is None else bias_v,
                                     self.phi_junction() if phi_ev is None else phi_ev)
            mp.setattr(World, "junction_current", old)
        inst = Instrument(P4, 5, tmp_path / f"{tag}_{'before' if before else 'now'}")
        w = inst.world
        _quiet(w.tip)
        inst.act("set_setpoint", current_pa=SETPOINT_PA)
        out = {"frames": []}
        out["frames"].append(inst.frame(inst.act("scan", center_x_nm=0.0, center_y_nm=0.0, size_nm=6.0,
                                                  pixels=32)["frame"], "current")["array"])
        m = inst.act("move_tip", x_nm=1.0, y_nm=0.5, speed_nm_s=300.0)
        out["move"] = {k: np.asarray(v, float) for k, v in inst.spectrum(m["trace"]).items()
                       if isinstance(v, (np.ndarray, list)) and k in ("t", "i", "z_abs", "dist")}
        inst.act("pulse", bias_v=3.0, width_ms=20.0)
        inst.act("poke", depth_nm=0.3, dwell_s=0.1)
        z = inst.act("zspec", sweep_nm=0.2, points=21)
        out["zspec"] = inst.spectrum(z["spectrum"])["i"]
        out["frames"].append(inst.frame(inst.act("scan", center_x_nm=0.0, center_y_nm=0.0, size_nm=6.0,
                                                  pixels=32)["frame"], "current")["array"])
        out["transients"] = [(t.i.copy(), t.z.copy()) for t in w.transients]
        out["digest"] = inst.digest()
        gens = {"world": w.rng, "tip": w.tip.rng, "noise": w.noise.rng, "df": w.df_rng,
                "move": w.move_rng, "outscan": w.rng_outscan, "recovery": w.rng_recovery}
        out["states"] = {k: g.bit_generator.state for k, g in gens.items()}
        return out


def test_with_a_still_sensor_nothing_moves_by_a_bit(tmp_path):
    """A session with a scan, a move, a pulse, a poke, a Z spectrum and a scan has the same arrays, the
    same hashes of everything measured and the same random streams as with the current taken where
    each call site took it before."""
    old = _session(tmp_path, "s", before=True)
    new = _session(tmp_path, "s", before=False)
    for a, b in zip(old["frames"], new["frames"]):
        assert np.array_equal(a, b)
    assert np.array_equal(old["zspec"], new["zspec"])
    assert old["move"].keys() == new["move"].keys() and old["move"]
    for k in old["move"]:
        assert np.array_equal(old["move"][k], new["move"][k]), k
    assert len(old["transients"]) == len(new["transients"])
    for (ia, za), (ib, zb) in zip(old["transients"], new["transients"]):
        assert np.array_equal(ia, ib) and np.array_equal(za, zb)
    assert old["digest"] == new["digest"]
    assert old["states"] == new["states"]
