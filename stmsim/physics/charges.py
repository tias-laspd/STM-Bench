"""A point charge on the sample, seen by the Kelvin-probe model (``electrostatics``): pure functions.

A charge q (an Au⁻ adatom on NaCl) does two things to a qPlus sensor's Δf(V):

**1. A term linear in V (it moves the parabola's vertex).** In the nearest-neighbour picture of
:mod:`stmsim.physics.electrostatics` the tip and the sample form a field of parallel plates with local
gap g(ρ) = D + ρ²/2R − t(1 − 1/ε_r)χ, whose force density at bias V is ½ ε0 (V − V*(x))²/g². A
charge at height h above the metal, screened so that it is worth an effective charge q_eff, sits in
the sample's surface layer together with its image charge in the metal: together they are an electric
dipole layer of moment p_eff = q_eff·h_eff (h_eff the electrical height of the charge, the image-plane
distance divided by ε_r through the dielectric layer). A dipole layer of moment per area P steps the
electrostatic potential by P/ε0; so the charge is a point patch of contact potential

    δV*(x) = −(p_eff/ε0)·δ²(x − x_c)             (p_eff = q_eff h_eff; q_eff < 0 raises V*)

The sign: a negative charge outside a metal and its positive image below the surface make a dipole
layer that points into the metal. An electron then needs more energy to leave: the sample's work
function φ_sample rises by |p|/ε0 per unit area, and V* = (φ_sample − φ_tip)/e rises with it. A negative
charge makes V* positive, as Gross et al. 2009 observe (Au⁻ minus Au⁰ = +27 mV).

The area integrals that make the moments of the force are then evaluated at the point (the weight of a
sphere's footprint is c'(ρ) = −ε0/g(ρ)², so ∫c' δV* dA = c'(ρ_c)·(−p/ε0) = +p_eff/g(ρ_c)²):

    M1 += p_eff/g(ρ_c)²       M2 += 2 V*_loc · p_eff/g(ρ_c)²       M0 unchanged

(V*_loc is the contact potential of the surface under the charge: the cross term of V*² in M2; the
square of the delta function is not defined for a point patch and is dropped, which is the same as
treating the patch's width as small against the kernel's.) The tip sphere's term uses g with the
dielectric correction at the charge's own place (χ there), the body's uses its own larger gap and no
dielectric. The cone is left out: its capacitance is spread over the whole shank, so the density it
gives at a point is ε0/g² with g of the order of micrometres, far below the tip's and the body's.

Check on the sign and the size: with M1_c from above, the vertex moves by D1_c/D0 = −2 p_eff/(g³ C″)
for a small amplitude, C″ the tip's d²C/dz² (units: C·m / (m³ · F/m²) = V; tested against the numerical
Δf coefficients).

**2. A term independent of V (it moves Δf\\*).** The charge also attracts itself to the induced charges in
the conductors it sits between, the metal plane and the grounded tip, whatever the bias. The force on the
tip is the derivative of the interaction energy U = ½ q_eff φ_ind(r_c) with respect to the tip's height,
F = −dU/dD, with the charge's place fixed in the sample. φ_ind is the potential of the induced charges
at the charge's own position, taken by the method of images for a point charge between a grounded plane
and a grounded sphere: every image in one conductor is reflected in the other (Kelvin's inversion for the
sphere, q' = −q R/d at R²/d from the centre; the mirror for the plane), the two chains of images going
on until their charges fall below a tolerance. This is a modelling choice (the tip is a sphere over a
plane, the dielectric layer is left out, the charge is q_eff = s·q at the geometric height h): it is the
q² term of the lumped model of Gross et al.'s supplementary material, there a single number C_2 q² per
configuration, here a function of the tip's height. Only the leading apex's sphere is used.

Units: charges in C, lengths in m, potentials in V, energies in J, forces in N; ε0 = 8.8541878128e-12 F/m.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

EPS0 = 8.8541878128e-12


@dataclass(frozen=True)
class PointCharge:
    """A screened point charge on the sample.

    ``x``, ``y``: its sample-frame position (m). ``q_eff``: effective charge s·q (C); ``h_eff``: its
    electrical height (m), so that the dipole is p_eff = q_eff·h_eff; ``h``: its geometric height above
    the metal plane (m), used by the image-force term."""
    x: float
    y: float
    q_eff: float
    h_eff: float
    h: float

    @property
    def p_eff(self) -> float:
        return self.q_eff * self.h_eff


def linear_term(p_eff: float, g):
    """M1 contribution p_eff/g² of a point charge under a sphere whose local gap at the charge is ``g``
    (units: C·m / m² = C/m, those of M1 = C'·V). Negative p_eff gives a negative M1, and a positive
    vertex shift, because M0 is negative too."""
    g = np.asarray(g, float)
    return p_eff / (g * g)


def _images_phi(q: float, h: float, D, R: float, rho: float, tol: float, n_max: int):
    """Potential (V) of all the images of a charge ``q`` at (ρ, 0, h) between the plane z = 0 and a grounded
    sphere of radius R centred at (0, 0, D + R), at the charge's own position. ``D`` is an array (one
    sphere height per entry); the image chains stop when the largest image charge is below ``tol``·|q|."""
    D = np.atleast_1d(np.asarray(D, float))
    cz = D + R
    r0 = np.stack([np.full_like(D, rho), np.zeros_like(D), np.full_like(D, h)], axis=1)
    c = np.stack([np.zeros_like(D), np.zeros_like(D), cz], axis=1)
    d0 = np.linalg.norm(r0 - c, axis=1)
    if np.any(d0 <= R * (1.0 + 1e-12)):
        raise ValueError("the charge is inside the tip's sphere: it must lie below the apex (h < D)")
    total = np.zeros_like(D)
    for first in ("plane", "sphere"):
        qk = np.full_like(D, q)
        rk = r0.copy()
        step = first
        for _ in range(n_max):
            if step == "plane":
                qk = -qk
                rk = rk * np.array([1.0, 1.0, -1.0])
            else:
                v = rk - c
                d = np.linalg.norm(v, axis=1)
                qk = -qk * R / d
                rk = c + v * (R * R / (d * d))[:, None]
            total += qk / np.linalg.norm(r0 - rk, axis=1)
            step = "sphere" if step == "plane" else "plane"
            if np.max(np.abs(qk)) < tol * abs(q):
                break
    return total / (4.0 * math.pi * EPS0)


def image_energy(q: float, h: float, D, radius: float, rho: float = 0.0, tol: float = 1e-12,
                 n_max: int = 20000):
    """Interaction energy U = ½ q φ_ind (J, negative) of a point charge with the induced charges of the
    plane and the tip's sphere, for the sphere's apex at height ``D`` above the plane."""
    return 0.5 * q * _images_phi(q, h, D, radius, rho, tol, n_max)


def image_force(q: float, h: float, D, radius: float, rho: float = 0.0, rel_step: float = 1e-4,
                tol: float = 1e-12, n_max: int = 20000):
    """Force (N, along +z, negative = attractive) of the induced charges on the tip: F = −dU/dD at a
    fixed charge position, by a central difference of :func:`image_energy` in D."""
    D = np.atleast_1d(np.asarray(D, float))
    dd = rel_step * D
    both = image_energy(q, h, np.concatenate([D + dd, D - dd]), radius, rho, tol, n_max)
    n = D.size
    return -(both[:n] - both[n:]) / (2.0 * dd)
