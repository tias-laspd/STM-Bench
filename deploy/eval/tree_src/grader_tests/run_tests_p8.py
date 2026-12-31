#!/usr/bin/env python3
"""Grader tests of the stm tasks of P8 (the charge state of an Au atom on NaCl, two Kelvin parabolas).

The correct submission is the export of an episode the privileged reference solution (stmbench/reference/p8.py, one
pair: ``reference_export.py`` runs it with ``n_pairs=1``) played through the instrument (``fixtures/<id>/export/``). It
must PASS with score 1.0, and so must: the value moved by half the tolerance of the rule card (8 mV), in either
direction where the reference's own error leaves it inside; the two cited spectra together with a spectrum taken with
the oscillation off (rule P8-4: other cited spectra are not counted; left out when the fixture has none); an episode
that never reached ``finish``; a digest hash that differs in its last bits. Must FAIL: the damaged logs of
``stm_cases.common_cases``; the value 3 tolerances off; only one of the two spectra cited; no spectrum cited; and the
negative episode played through the instrument by the reference (``reference_export.py --variant beside``, present
when ``fixtures/<id>/variants/beside/`` exists): each of the two cited sweeps taken 3 nm beside the atom, the atom
switched in between, the reference's own reading reported. Its value is close to the truth of that pair, so only the
judge's bound on the distance to the atom (``atom_nm``) refuses it.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import stm_cases as sc  # noqa: E402
from stm_cases import FAIL, PASS  # noqa: E402

CLAIM = "dvstar_mv"
TOL_MV = 8.0                                 # default if the card cannot be parsed
VARIANTS = (("beside", "both cited sweeps taken 3 nm beside the atom, atom switched in between"),)


def non_oscillating_spectra(e) -> list[str]:
    """The bias spectra the export took while the qPlus was not oscillating (the oscillation starts off; ``pll`` acts
    switch it). The reference oscillates for every sweep it takes, so a fixture usually has none."""
    on, out = False, []
    for r in e.records:
        if r.get("kind") != "act":
            continue
        if r.get("name") == "pll":
            on = bool((r.get("params") or {}).get("on"))
        elif r.get("name") == "sts" and not on and isinstance(r.get("result"), dict) and r["result"].get("spectrum"):
            out.append(r["result"]["spectrum"])
    return out


def cases(task, tasks, fx):
    e = fx[task]
    tol = sc.card_abs_tol(task, CLAIM, "mV", TOL_MV)
    out = sc.common_cases(task, tasks, fx)
    out += sc.abs_shift_cases(e, task, (CLAIM,), tol, "mV")
    ev = sc.evidence_of(e, CLAIM)
    quiet = non_oscillating_spectra(e)
    if quiet:
        out.append(("the two spectra cited with a spectrum taken with the oscillation off (not counted)", PASS,
                    sc.set_evidence(e, [CLAIM], ev + quiet[:1])))
    out += [
        (f"{CLAIM} {3 * tol:g} mV off (3 tolerances)", FAIL, sc.shifted(e, CLAIM, 3 * tol)),
        ("only one of the two spectra cited", FAIL, sc.set_evidence(e, [CLAIM], ev[:1])),
        ("no spectrum cited", FAIL, sc.set_evidence(e, [CLAIM], [])),
    ]
    for kind, label in VARIANTS:
        d = sc.FIXTURES / task / "variants" / kind
        if (d / "export" / "actions.jsonl").is_file():
            note = ""
            if (d / "variant_run.json").is_file():
                vr = json.loads((d / "variant_run.json").read_text(encoding="utf-8"))
                note = (f" [judge when made: reason {vr.get('reason')}, atom_rho_nm {vr.get('atom_rho_nm')}, "
                        f"reported {vr.get('reported_mv')} mV against {vr.get('truth_dvstar_mv')} mV]")
            out.append((label + note, FAIL, sc.Export.load(d / "export")))
    return out


if __name__ == "__main__":
    sys.exit(sc.run_suite("P8", "stm_eval_p8_charge_[0-9][0-9]", cases))
