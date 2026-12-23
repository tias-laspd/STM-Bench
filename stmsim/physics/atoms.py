"""Single Au adatoms on the NaCl islands (P8 phase 2): where they are, their charge state, their bookkeeping.

A scenario with an ``initial.surface.nacl.atoms`` block puts Au atoms on the islands of
:mod:`stmsim.physics.nacl`. Each is neutral (Au⁰) or negatively charged (Au⁻, one extra electron, as
in Repp et al., PRL 92, 2004; Gross et al., Science 324, 1428, 2009). Their positions and states are
the world's state, not hidden draws, and the map is built lazily for every site from a generator of its
own, ``default_rng([site.seed, ATOM_STREAM])``, only when a scenario has the block.

**Where.** On Cl⁻ sites, i.e. a square lattice of 0.399 nm (NaCl(100): Cl–Cl, Bombis et al. 2010) turned
along the island's long axis and centred on the island's centre (the Au atom sits above a Cl⁻, Repp 2004).
Only an island whose inscribed radius is at least ``min_edge + 2 nm`` can hold one, and an atom keeps
``min_edge`` (10 nm) from every island edge: at 10 nm the gradient of the contact potential from the
edge, ~4 mV/nm in the model, times the 0.1 nm pair tolerance is 0.4 mV, far below the 1 mV pair
scatter (P8 design page, section 1). Two atoms are at least ``min_sep`` (4 nm) apart so that one's charge
stays out of the other's kernel. With overlapping islands the distance to the edge is measured against
the single rectangle that holds the atom (conservative: the edge of the union is never nearer than that). Numbers of atoms: ``density`` per 100 nm² of the placeable area,
a Poisson count per island; the initial charge state is Au⁻ with probability ``frac_minus``. Density and
fraction are scenario constants (modelling assumptions).

**Apparent height** (:class:`ShapeParams`, :func:`atom_profile`). In a constant-current image at −50 mV and 2 pA an
Au⁰ is a Gaussian bump, 2.16 Å high with a FWHM of 8.9 Å, and an Au⁻ a lower, narrower one (1.42 Å, 6.1 Å) with a
ring of depression around it, a "Mexican hat" (Gross et al. 2009, Fig. 1; the numbers are read off the figure,
CALIBRATION 10.5, 10.7): the ring's lowest point is 0.55 nm from the centre, ≈0.45 Å below the background. The model's
Au⁻ is a Gaussian core minus a Gaussian ring. The five Au⁻ numbers (core 1.4345 Å high, σ 3.276 Å; ring 0.7865 Å deep,
at 0.5239 nm, σ 0.1432 nm) are a least-squares fit to the full digitised vector profile of Fig. 1B (718 points, both sides
folded, rms 0.106 Å; briefs/kpfm/p8/p2m2/fig1B_profile_fit.py, 2c's extraction): the profile is 1.43 Å high, 5.97 Å wide at
half maximum and has its minimum of −0.43 Å at 0.57 nm, i.e. it reproduces the three read-off numbers (1.42 Å, 6.1 Å,
−0.45 Å at 0.55 nm) without the very narrow ring (σ 0.057 nm) that a fit to those three alone forced. The Au⁰ Gaussian
stays at the figure's own extremum and FWHM (2.16 Å, 8.9 Å): a least-squares Gaussian to the whole profile gives 2.31 Å and
7.9 Å (rms 0.147 Å against 0.19 Å for these numbers), because the profile is not Gaussian; this is reported, not adopted. The height grows with the current, 0.385 Å per decade (Repp et al.
2004: 2.0 Å at 10 pA to 2.5 Å at 0.2 nA, another tip; the slope is taken from it, the 2 pA anchor from Gross), the same
for both states (a modelling assumption). There is no dependence on the bias. The profile enters the tip's *atomic*
channel (:meth:`stmsim.physics.tip.Tip.height_parts`), not the smooth one: the figure's widths are the measured image of an
atom, and the smooth channel is blurred by the tip's mesoscopic radius kernel (σ_eff = √(R/2κ), 0.4 nm for R = 4 nm), which
would widen an 8.9 Å atom to 1.4 nm. The junction's gap, the current and the images follow from the height.

**Switching** (:class:`SwitchParams`, :func:`integrate_switching`). Repp et al. 2004: an Au⁰ under a positive bias of
about 0.8 V and more takes up an electron from the tip at a rate "quantum yield × current": Y(V) = Y_a·exp((V − 0.80 V)/λ_c),
capped at 1; an Au⁻ gives it back under a negative bias of about −1 V, which the model writes the same way,
Y⁻(V) = Y₀·exp((|V| − 1 V)/λ_d). The current that matters is the part that goes through the atom, the total times
1 − exp(−2κ h_atom), h_atom the atom's apparent height under the tip. The rate is integrated piecewise over the segments
of an action (the points of a sweep, a pulse, a wait): one exponential random number per switch, the event at the segment
where the accumulated hazard crosses it. (Y_a, λ_c) and (Y₀, λ_d) are in the scenario; how they were calibrated is in the
scenario's comments (P2-M2 report).

**Traps** (:class:`TrapParams`; every number is a modelling assumption, only the qualitative statements of the papers
anchor them). Gross et al. 2009 (p. 1429): closer than the 4.8 Å of Fig. 2, charge switches and lateral hops of the atom
set in unexpectedly. Repp et al. 2004 (p. 493): at about +1 V an Au⁻ is pushed aside by a tip that comes near laterally;
at lower or negative bias it is often picked up. The model: *proximity*, a hazard r₀·exp((4.58 Å − d)/λ)·exp(−ρ²/2σ²)
for either state at any bias (d the tip's NEAREST point of the oscillation above the film, in the original's reference: the
oscillation's centre relative to the not-oscillating 2 pA / 50 mV set point of bare NaCl = 5.0 Å, minus the amplitude; ρ the
lateral distance; 4a's parametrization of 2026-12-02: λ = 0.09 Å, r₀ = 0.01 s⁻¹ at 4.58 Å; the anchors are in the scenario), whose
outcome is for an Au⁰ a switch or a hop (half and half) and for an Au⁻ a switch, a hop or a pick-up (thirds; a pick-up
needs V < +0.5 V, else a hop); and a *push*, for an Au⁻ at V > 0 only, r₁·exp((V − 1 V)/λ_p)·f(ρ) with
f(ρ) = (ρ/σ)² exp(1 − (ρ/σ)²) (zero straight under the tip, where the field is vertical, one at ρ = σ), capped at 100/s, whose outcome is
a hop along the tip's lateral motion (away from the tip when it stands still). A hop is one lattice step (0.399 nm) along
the nearest of the island's four lattice directions; it is refused when it would leave the island or land on another atom.

**Charge** (:class:`ChargeParams`): the screened point charge of P2-M1's registered model: a dipole
p = q_eff·h_e at the geometric height z_c above the metal. The values in the P8 scenario are the ones of the
re-calibration of section 17.10 of the phase-2 design page (p from Fig. 3's +29 mV, q_eff from its
Δ(Δf*) = −0.142 Hz), made after the validation of section 17.8.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

ATOM_STREAM = 0xC1A2          # [site.seed, ATOM_STREAM]: the atom map of a site
SWITCH_STREAM = 0xC4A1        # [seed, SWITCH_STREAM]: charge switching (world level)
TRAP_STREAM = 0xC4A2          # [seed, TRAP_STREAM]: proximity, push-away and pick-up (world level)

E_CHARGE = 1.602176634e-19


def _only_known(cfg: dict, keys: tuple[str, ...], where: str) -> None:
    unknown = sorted(set(cfg) - set(keys))
    if unknown:
        raise ValueError(f"{where}: unknown key(s) {unknown} (known: {list(keys)})")


@dataclass(frozen=True)
class ChargeParams:
    """The charge of an Au⁻: effective charge (units of e, negative), electrical height of the dipole and
    geometric height above the metal. Defaults: the split of section 17.10 refitted in the height frame of the original (P2-M3,
    p = −e × 0.03996 nm from Fig. 3's +29 mV, q_eff from Fig. 3's ΔΔf* = −0.142 Hz, both with the refitted blunt tip, h_p 7.371 nm;
    z_c = t + 0.28 nm from Repp's DFT geometry). Before the refit: −0.2300 e, 0.2016 nm, p = −e × 0.0464 nm."""
    q_eff_e: float = -0.19950
    h_e_nm: float = 0.20031
    z_c_nm: float = 0.844

    _KEYS = ("q_eff_e", "h_e_nm", "z_c_nm")

    @classmethod
    def from_yaml(cls, cfg: dict[str, Any] | None) -> "ChargeParams":
        cfg = dict(cfg or {})
        _only_known(cfg, cls._KEYS, "kpfm.charge")
        p = cls(**{k: float(v) for k, v in cfg.items()})
        if not (p.q_eff_e < 0 and p.h_e_nm > 0 and p.z_c_nm > 0):
            raise ValueError("kpfm.charge: q_eff_e must be negative, h_e_nm and z_c_nm positive")
        return p

    @property
    def q_eff_c(self) -> float:
        return self.q_eff_e * E_CHARGE

    @property
    def h_e_m(self) -> float:
        return self.h_e_nm * 1e-9

    @property
    def z_c_m(self) -> float:
        return self.z_c_nm * 1e-9

    def as_truth(self) -> dict:
        return {"q_eff_e": self.q_eff_e, "h_e_nm": self.h_e_nm, "z_c_nm": self.z_c_nm}


@dataclass(frozen=True)
class AtomLayoutParams:
    density_per_100nm2: float = 0.5       # modelling assumption (phase-2 design page, section 1)
    frac_minus: float = 0.5               # modelling assumption
    lattice_nm: float = 0.399             # NaCl(100) Cl-Cl distance (Bombis et al. 2010)
    min_edge_nm: float = 10.0             # see the module docstring
    min_sep_nm: float = 4.0               # two kernels (a ~ sqrt(2 R g) = 2.8 nm) apart

    _KEYS = ("density_per_100nm2", "frac_minus", "lattice_nm", "min_edge_nm", "min_sep_nm")

    @classmethod
    def from_yaml(cls, cfg: dict[str, Any]) -> "AtomLayoutParams":
        cfg = dict(cfg)
        _only_known(cfg, cls._KEYS + ("shape",), "nacl.atoms")
        cfg.pop("shape", None)
        p = cls(**{k: float(v) for k, v in cfg.items()})
        if p.density_per_100nm2 < 0 or not (0.0 <= p.frac_minus <= 1.0) or p.lattice_nm <= 0:
            raise ValueError("nacl.atoms: density >= 0, frac_minus in [0, 1], lattice_nm > 0")
        if p.min_edge_nm < 0 or p.min_sep_nm < 0:
            raise ValueError("nacl.atoms: min_edge_nm and min_sep_nm must not be negative")
        return p


@dataclass(frozen=True)
class ShapeParams:
    """The atoms' apparent height in the tip's height channel (see the module docstring for the sources)."""
    h_zero_a: float = 2.16            # Au0: height (Angstrom) at the reference current
    fwhm_zero_a: float = 8.9
    h_minus_a: float = 1.4345         # Au-: core height (fit to the full profile of Fig. 1B, see the module docstring)
    fwhm_minus_a: float = 7.7146      # the core's own FWHM (sigma 3.276 A); the profile with the ring is 5.97 A wide
    ring_amp_a: float = 0.7864961     # the Au- ring, same fit
    ring_rho_nm: float = 0.5238961
    ring_sigma_nm: float = 0.1432321
    ref_current_pa: float = 2.0       # the current of the heights above (Gross 2009)
    slope_a_per_decade: float = 0.385  # Repp 2004: +0.5 A from 10 pA to 0.2 nA (1.3 decades)

    _KEYS = ("h_zero_a", "fwhm_zero_a", "h_minus_a", "fwhm_minus_a", "ring_amp_a", "ring_rho_nm", "ring_sigma_nm",
             "ref_current_pa", "slope_a_per_decade")

    @classmethod
    def from_yaml(cls, cfg: dict[str, Any] | None) -> "ShapeParams":
        cfg = dict(cfg or {})
        _only_known(cfg, cls._KEYS, "nacl.atoms.shape")
        p = cls(**{k: float(v) for k, v in cfg.items()})
        if min(p.h_zero_a, p.fwhm_zero_a, p.h_minus_a, p.fwhm_minus_a, p.ring_rho_nm, p.ring_sigma_nm, p.ref_current_pa) <= 0:
            raise ValueError("nacl.atoms.shape: heights, widths and the reference current must be positive")
        return p

    @property
    def sigma_zero_m(self) -> float:
        return self.fwhm_zero_a * 1e-10 / 2.3548200450309493

    @property
    def sigma_minus_m(self) -> float:
        return self.fwhm_minus_a * 1e-10 / 2.3548200450309493


def atom_profile(rho, minus, shape: ShapeParams, current_a: float):
    """Apparent height (m) of an Au atom at lateral distance ``rho`` (m, array) from its centre: ``minus`` (array of
    bool, or one bool) selects Au⁻ (core minus ring) or Au⁰ (core); the heights of both cores move with the current by
    ``slope`` per decade from the reference current (the ring does not)."""
    rho = np.asarray(rho, float)
    shift = shape.slope_a_per_decade * 1e-10 * math.log10(max(abs(current_a), 1e-15) / (shape.ref_current_pa * 1e-12))
    zero = (shape.h_zero_a * 1e-10 + shift) * np.exp(-0.5 * (rho / shape.sigma_zero_m) ** 2)
    core = (shape.h_minus_a * 1e-10 + shift) * np.exp(-0.5 * (rho / shape.sigma_minus_m) ** 2)
    ring = shape.ring_amp_a * 1e-10 * np.exp(-0.5 * ((rho - shape.ring_rho_nm * 1e-9) / (shape.ring_sigma_nm * 1e-9)) ** 2)
    return np.where(minus, core - ring, zero)


@dataclass(frozen=True)
class SwitchParams:
    y_a: float = 1.0e-8               # Y(V) at v_charge_v: Repp 2004, Fig. 3 inset (1e-8 per electron at 0.80 V)
    v_charge_v: float = 0.80
    lam_c_v: float = 0.02606          # 26 mV: the inset's two points (0.80 V: 1e-8, 0.92 V: 1e-6)
    # Y⁻ at -v_discharge_v. Anchor: 0.5 /s at -1 V, 5.8 A over an Au⁻, loop open (Gross 2009: "a few seconds"), with the world model's
    # own current (seed 0, 50 mV / 2 pA set point). 2026-12-23, after the v3 merge (one current per junction, World.spectrum_current):
    # that current at the anchor fell from 132.1 pA to 62.9 pA, so y0 went from 6.42e-10 to 1.348e-9 (= 0.5 e / (I share), share 0.945;
    # procedure of briefs/kpfm/p8/p2m2/switch_cal.py through spectrum_current). Other tips carry less current (seeds 1-4: 49.0 pA, 0.39 /s).
    y0: float = 1.348e-9
    v_discharge_v: float = 1.0
    lam_d_v: float = 0.070            # modelling assumption (the largest value with < 0.05 % accidental discharge)

    _KEYS = ("y_a", "v_charge_v", "lam_c_v", "y0", "v_discharge_v", "lam_d_v")

    @classmethod
    def from_yaml(cls, cfg: dict[str, Any] | None) -> "SwitchParams":
        cfg = dict(cfg or {})
        _only_known(cfg, cls._KEYS, "kpfm.switching")
        p = cls(**{k: float(v) for k, v in cfg.items()})
        if min(p.y_a, p.lam_c_v, p.y0, p.lam_d_v) <= 0:
            raise ValueError("kpfm.switching: y_a, lam_c_v, y0 and lam_d_v must be positive")
        return p


def charging_yield(v, p: SwitchParams):
    """Au⁰ → Au⁻ quantum yield per tunnelling electron (positive sample bias only)."""
    v = np.asarray(v, float)
    y = np.minimum(1.0, p.y_a * np.exp((v - p.v_charge_v) / p.lam_c_v))
    return np.where(v > 0.0, y, 0.0)


def discharging_yield(v, p: SwitchParams):
    """Au⁻ → Au⁰ quantum yield per tunnelling electron (negative sample bias only)."""
    v = np.asarray(v, float)
    y = np.minimum(1.0, p.y0 * np.exp((np.abs(v) - p.v_discharge_v) / p.lam_d_v))
    return np.where(v < 0.0, y, 0.0)


def atom_current_share(kappa_per_m: float, h_atom_m) -> np.ndarray:
    """The part of the tunnelling current that goes through an atom of apparent height ``h_atom`` under the tip:
    1 − exp(−2κ h) (nothing for a dip)."""
    return 1.0 - np.exp(-2.0 * kappa_per_m * np.maximum(np.asarray(h_atom_m, float), 0.0))


def switching_rates(v, i_zero, i_minus, share_zero, share_minus, p: SwitchParams):
    """(rate of an Au⁰ charging, rate of an Au⁻ discharging) in 1/s for segments of bias ``v`` and currents ``i_zero``,
    ``i_minus`` (A: the total current with the atom in that state), each times its atom's share."""
    e = E_CHARGE
    up = charging_yield(v, p) * np.abs(i_zero) * share_zero / e
    down = discharging_yield(v, p) * np.abs(i_minus) * share_minus / e
    return up, down


def integrate_switching(rng, minus0: bool, v, i_zero, i_minus, share_zero, share_minus, dt, p: SwitchParams):
    """Walk an atom through consecutive segments of length ``dt`` (scalar or array, s) of bias ``v``, with the currents
    ``i_zero``/``i_minus`` the junction would carry in each state. Returns ``(minus_at_start, events)``: for every
    segment the atom's state at its start (bool array), and the switches ``(segment, fraction_of_segment, to_minus)``.

    One exponential random number per switch (the first is drawn at the start): the hazard accumulates segment by segment
    and the event falls where it reaches the number, inside the segment at the fraction where the rate has made up the
    difference; the atom's new state sets the rate of the rest of that segment and of the later ones."""
    v = np.atleast_1d(np.asarray(v, float))
    n = v.size
    dt = np.broadcast_to(np.asarray(dt, float), (n,))
    up, down = switching_rates(v, np.broadcast_to(i_zero, (n,)), np.broadcast_to(i_minus, (n,)),
                               np.broadcast_to(share_zero, (n,)), np.broadcast_to(share_minus, (n,)), p)
    minus = bool(minus0)
    budget = float(rng.exponential())
    at_start = np.empty(n, bool)
    events: list[tuple[int, float, bool]] = []
    for k in range(n):
        at_start[k] = minus
        left = float(dt[k])
        while True:
            rate = float(down[k] if minus else up[k])
            h = rate * left
            if rate <= 0.0 or h < budget:
                budget -= h
                break
            used = budget / rate
            frac = 1.0 - (left - used) / float(dt[k])
            minus = not minus
            events.append((k, frac, minus))
            left -= used
            budget = float(rng.exponential())
            if len(events) >= 64:                     # a pathological rate: stop where it is
                left = 0.0
                break
    return at_start, events


@dataclass(frozen=True)
class TrapParams:
    # proximity: r(d) = r_near exp((d_ref - d)/lam), d the nearest point of the oscillation in the original's reference (A)
    r_near_per_s: float = 0.01
    d_ref_a: float = 4.58
    lam_nc_a: float = 0.09
    # the original's reference minus ours, for the MEDIAN tip: its 2 pA / 50 mV set point is 4.544 A in the old convention (film top
    # + 1.3 A), the original calls it 5.0 A. A constant of the scenario, not each tip's own set point: the hazard follows the real
    # distance, which does not change with a tip's work function (4a, 2026-12-02); the judge's dz_ref_A does use each tip's own
    frame_offset_a: float = 0.456
    sigma_nc_nm: float = 0.3
    # push-away of an Au- at positive bias
    r1_per_s: float = 5.0
    v_push_v: float = 1.0
    lam_p_v: float = 0.05
    sigma_p_nm: float = 0.5
    push_cap_per_s: float = 100.0
    # a pick-up needs a bias below this
    v_pickup_max_v: float = 0.5
    reach_nm: float = 2.5

    _KEYS = ("r_near_per_s", "d_ref_a", "lam_nc_a", "frame_offset_a", "sigma_nc_nm", "r1_per_s", "v_push_v", "lam_p_v", "sigma_p_nm", "push_cap_per_s",
             "v_pickup_max_v", "reach_nm")

    @classmethod
    def from_yaml(cls, cfg: dict[str, Any] | None) -> "TrapParams":
        cfg = dict(cfg or {})
        _only_known(cfg, cls._KEYS, "kpfm.traps")
        p = cls(**{k: float(v) for k, v in cfg.items()})
        if min(p.lam_nc_a, p.sigma_nc_nm, p.lam_p_v, p.sigma_p_nm, p.push_cap_per_s) <= 0 or p.r_near_per_s < 0 or p.r1_per_s < 0:
            raise ValueError("kpfm.traps: widths and the cap must be positive, rates not negative")
        return p


def proximity_rate(d_a, rho_m, p: TrapParams):
    """Hazard (1/s) of an accidental switch, hop or pick-up from a tip whose oscillation comes ``d_a`` Å (nearest point, in the
    original's reference) above the film and ``rho_m`` aside. Capped at 1e4/s (the tip is then in the sample)."""
    dz = np.asarray(d_a, float)
    r = p.r_near_per_s * np.exp(np.minimum((p.d_ref_a - dz) / p.lam_nc_a, 30.0)) * np.exp(-0.5 * (np.asarray(rho_m, float) / (p.sigma_nc_nm * 1e-9)) ** 2)
    return np.minimum(r, 1.0e4)


def push_rate(v, rho_m, p: TrapParams):
    """Hazard (1/s) that the tip pushes an Au⁻ aside at the positive bias ``v``, ρ aside (zero for v ≤ 0 and under the tip)."""
    v = np.asarray(v, float)
    x = (np.asarray(rho_m, float) / (p.sigma_p_nm * 1e-9)) ** 2
    r = p.r1_per_s * np.exp(np.minimum((v - p.v_push_v) / p.lam_p_v, 30.0)) * x * np.exp(1.0 - x)
    return np.where(v > 0.0, np.minimum(r, p.push_cap_per_s), 0.0)


def first_arrival(rate, dt, budget: float):
    """Where a hazard ``rate`` (1/s per segment) over segments of ``dt`` seconds first accumulates to ``budget``:
    ``(segment, fraction of it)`` or None."""
    rate = np.atleast_1d(np.asarray(rate, float))
    dt = np.broadcast_to(np.asarray(dt, float), rate.shape)
    h = rate * dt
    cum = np.cumsum(h)
    if cum.size == 0 or cum[-1] < budget:
        return None
    k = int(np.argmax(cum >= budget))
    before = cum[k] - h[k]
    return k, float((budget - before) / h[k]) if h[k] > 0 else 0.0


@dataclass(frozen=True)
class AtomForceParams:
    """The Au atom's own short-range force, F = -F_a exp(-dz/lam_a) exp(-rho^2/2 sigma_a^2), independent of the bias and
    the same for both charge states (so it touches neither the vertex of the Kelvin parabola nor the force difference
    that fixes the charge split). ``dz`` is the papers' convention (height above the film's top + 1.3 A).
    F_a, lam_a: least-squares fit of the model's own FM integral to Gross 2009 supplement Fig. S1A, Au0 minus NaCl, nine
    points 4.8-7.0 A (2c's reading, +-0.02 Hz; V = -2 mV, A = 0.22 A, f0 = 23 kHz, k = 1800 N/m): rms 0.016 Hz,
    chi2 5.66 for 9 points (briefs/kpfm/p8/p2m3/refit_chain.py step 4). The original's dz of those points is the oscillation's
    CENTRE relative to the 2 pA / 50 mV set point (our height = original - 0.456 A for the median tip), so the closest approach
    of the term's argument is original - 0.456 A - A. (The first fit, F_a 5.275e-8 N, took the original dz as the closest
    approach, a misreading; lam_a does not depend on it.) sigma_a: modelling assumption, Fig. 1D's Au0 FWHM 6.6 A at
    dz = 5.0 A taken as that of a Gaussian in rho (FWHM = 2.355 sigma), no tip convolution. Not modelled (FIDELITY): the
    stronger short-range term of Au-, and its 0.4 A sinking."""
    f_a_n: float = 1.7173e-8
    lam_a_a: float = 0.6023
    sigma_a_nm: float = 0.280
    dz_offset_a: float = 1.3

    _KEYS = ("f_a_n", "lam_a_a", "sigma_a_nm", "dz_offset_a")

    @classmethod
    def from_yaml(cls, cfg: dict[str, Any] | None) -> "AtomForceParams":
        cfg = dict(cfg or {})
        _only_known(cfg, cls._KEYS, "kpfm.atom_force")
        p = cls(**{k: float(v) for k, v in cfg.items()})
        if p.f_a_n < 0 or p.lam_a_a <= 0 or p.sigma_a_nm <= 0:
            raise ValueError("kpfm.atom_force: f_a_n >= 0, lam_a_a > 0 and sigma_a_nm > 0 are needed")
        return p


@dataclass(frozen=True)
class AtomParams:
    """Everything a scenario says about its atoms (blocks ``nacl.atoms`` and ``kpfm.charge``)."""
    layout: AtomLayoutParams
    charge: ChargeParams = field(default_factory=ChargeParams)
    shape: ShapeParams = field(default_factory=ShapeParams)
    switching: SwitchParams = field(default_factory=SwitchParams)
    traps: TrapParams = field(default_factory=TrapParams)
    force: AtomForceParams = field(default_factory=AtomForceParams)

    @classmethod
    def from_yaml(cls, atoms_cfg: dict, kpfm_cfg: dict | None) -> "AtomParams":
        kpfm_cfg = kpfm_cfg or {}
        return cls(layout=AtomLayoutParams.from_yaml(atoms_cfg), charge=ChargeParams.from_yaml(kpfm_cfg.get("charge")),
                   shape=ShapeParams.from_yaml(atoms_cfg.get("shape")),
                   switching=SwitchParams.from_yaml(kpfm_cfg.get("switching")),
                   traps=TrapParams.from_yaml(kpfm_cfg.get("traps")),
                   force=AtomForceParams.from_yaml(kpfm_cfg.get("atom_force")))


#: the keys of ``initial.kpfm`` that belong to the atoms, not to :class:`KpfmParams`
KPFM_ATOM_KEYS = ("charge", "switching", "traps", "atom_force")


@dataclass
class AuAtom:
    """One Au atom. ``state`` is "minus" or "zero"; ``status`` "on_surface", "on_tip" (picked up) or "lost"."""
    id: int
    island: int
    ij: tuple[int, int]
    x: float
    y: float
    x0: float
    y0: float
    state: str
    state0: str
    moved_m: float = 0.0
    status: str = "on_surface"
    history: list[tuple] = field(default_factory=list)       # (sim_s, kind, detail)

    def snapshot(self) -> dict:
        return {"id": self.id, "x_nm": self.x * 1e9, "y_nm": self.y * 1e9, "state": self.state,
                "state0": self.state0, "moved_nm": self.moved_m * 1e9, "status": self.status,
                "n_events": len(self.history)}


class AtomRegistry:
    """The atoms of one site and fast queries over them."""

    def __init__(self, site_seed: int, nacl_layout, params: AtomLayoutParams):
        self.params = params
        self.layout = nacl_layout
        self.atoms: list[AuAtom] = []
        self._build(int(site_seed), nacl_layout)
        self.xy = np.array([[a.x, a.y] for a in self.atoms], float).reshape(-1, 2)
        self.minus = np.array([a.state == "minus" for a in self.atoms], bool)
        self.alive = np.ones(len(self.atoms), bool)
        self.epoch = 0
        self.carried_index: int | None = None          # the atom the tip carries (picked up), if any

    # ── layout ──
    def _build(self, site_seed: int, lay) -> None:
        p = self.params
        a = p.lattice_nm * 1e-9
        edge = p.min_edge_nm * 1e-9
        sep = p.min_sep_nm * 1e-9
        rng = np.random.default_rng([site_seed, ATOM_STREAM])
        cell = max(sep, 1e-12)
        grid: dict[tuple[int, int], list[tuple[float, float]]] = {}

        def free(x: float, y: float) -> bool:
            cx, cy = int(math.floor(x / cell)), int(math.floor(y / cell))
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for (qx, qy) in grid.get((cx + dx, cy + dy), ()):
                        if (qx - x) ** 2 + (qy - y) ** 2 < sep * sep:
                            return False
            return True

        accepted: list[tuple[int, int, int, float, float]] = []
        for k in range(lay.n):
            ha, hb = 0.5 * lay.len_a[k] - edge, 0.5 * lay.len_b[k] - edge
            if min(ha, hb) < 2e-9:                      # inscribed radius < min_edge + 2 nm
                continue
            ni, nj = int(ha // a), int(hb // a)
            n_sites = (2 * ni + 1) * (2 * nj + 1)
            area_nm2 = (2 * ni * a) * (2 * nj * a) / 1e-18
            n = min(int(rng.poisson(p.density_per_100nm2 * area_nm2 / 100.0)), n_sites)
            if n <= 0:
                continue
            pick = rng.choice(n_sites, size=n, replace=False)
            c, s = math.cos(lay.phi[k]), math.sin(lay.phi[k])
            for idx in pick:
                i, j = int(idx // (2 * nj + 1)) - ni, int(idx % (2 * nj + 1)) - nj
                x = lay.cx[k] + a * (i * c - j * s)
                y = lay.cy[k] + a * (i * s + j * c)
                if free(x, y):
                    grid.setdefault((int(math.floor(x / cell)), int(math.floor(y / cell))), []).append((x, y))
                    accepted.append((k, i, j, float(x), float(y)))
        accepted.sort(key=lambda t: (t[0], t[1], t[2]))
        minus = rng.random(len(accepted)) < p.frac_minus
        for n_id, (k, i, j, x, y) in enumerate(accepted):
            st = "minus" if bool(minus[n_id]) else "zero"
            self.atoms.append(AuAtom(id=n_id, island=k, ij=(i, j), x=x, y=y, x0=x, y0=y, state=st, state0=st))

    # ── queries ──
    @property
    def n(self) -> int:
        return len(self.atoms)

    def near(self, x: float, y: float, radius: float) -> np.ndarray:
        """Indices of the atoms on the surface within ``radius`` of (x, y)."""
        if not self.n:
            return np.zeros(0, int)
        d2 = (self.xy[:, 0] - x) ** 2 + (self.xy[:, 1] - y) ** 2
        return np.flatnonzero(self.alive & (d2 <= radius * radius))

    def height(self, x, y, shape: ShapeParams, current_a: float):
        """Apparent height (m) of the atoms on the surface at sample-frame points (arrays of one shape)."""
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        out = np.zeros(x.shape)
        if not self.n:
            return out
        r = 2.0e-9                                   # the profile is ~0 beyond ~4 sigma_zero (1.5 nm) and the ring (0.95 nm)
        m = (self.alive & (self.xy[:, 0] >= float(x.min()) - r) & (self.xy[:, 0] <= float(x.max()) + r)
             & (self.xy[:, 1] >= float(y.min()) - r) & (self.xy[:, 1] <= float(y.max()) + r))
        for k in np.flatnonzero(m):
            rho = np.hypot(x - self.xy[k, 0], y - self.xy[k, 1])
            near = rho <= r
            if near.any():
                out[near] += atom_profile(rho[near], bool(self.minus[k]), shape, current_a)
        return out

    def hop(self, k: int, away_xy, sim_s: float, cause: str) -> tuple[bool, tuple[float, float]]:
        """One lattice step of atom ``k`` along the island's lattice direction nearest to ``away_xy`` (a 2-vector). Refused
        (returns False) when the target lies outside the island or within 0.3 nm of another atom. Returns (moved, target)."""
        a = self.atoms[k]
        lay = self.layout
        c, s = math.cos(lay.phi[a.island]), math.sin(lay.phi[a.island])
        step = self.params.lattice_nm * 1e-9
        dirs = np.array([[c, s], [-s, c], [-c, -s], [s, -c]])
        away = np.asarray(away_xy, float)
        d = dirs[int(np.argmax(dirs @ away))] if float(np.hypot(*away)) > 0 else dirs[0]
        tx, ty = a.x + step * d[0], a.y + step * d[1]
        dx, dy = tx - lay.cx[a.island], ty - lay.cy[a.island]
        u, v = dx * c + dy * s, -dx * s + dy * c
        inside = abs(u) <= 0.5 * lay.len_a[a.island] - step and abs(v) <= 0.5 * lay.len_b[a.island] - step
        free = not np.any(self.alive & (np.arange(self.n) != k) & (np.hypot(self.xy[:, 0] - tx, self.xy[:, 1] - ty) < 0.3e-9))
        if not (inside and free):
            a.history.append((float(sim_s), "hop_refused", {"cause": cause}))
            return False, (tx, ty)
        a.history.append((float(sim_s), "hop", {"cause": cause, "from": (a.x, a.y), "to": (tx, ty)}))
        a.moved_m += step
        a.x, a.y = tx, ty
        a.ij = (a.ij[0] + int(round(float((d[0] * c + d[1] * s)))), a.ij[1] + int(round(float((-d[0] * s + d[1] * c)))))
        self.xy[k] = (tx, ty)
        self.epoch += 1
        return True, (tx, ty)

    def pick_up(self, k: int, sim_s: float) -> None:
        a = self.atoms[k]
        a.status = "on_tip"
        self.alive[k] = False
        self.carried_index = k
        a.history.append((float(sim_s), "pickup", {}))
        self.epoch += 1

    def set_state(self, k: int, minus: bool, sim_s: float, cause: str) -> None:
        """Change atom ``k``'s charge state and record it in its history."""
        a = self.atoms[k]
        before = a.state
        a.state = "minus" if minus else "zero"
        self.minus[k] = bool(minus)
        a.history.append((float(sim_s), "switch", {"from": before, "to": a.state, "cause": cause}))
        self.epoch += 1

    def counts(self) -> dict:
        st = [a.status for a in self.atoms]
        return {"n": self.n, "n_minus": int(sum(a.state == "minus" and a.status == "on_surface" for a in self.atoms)),
                "n_on_tip": st.count("on_tip"), "n_lost": st.count("lost")}
