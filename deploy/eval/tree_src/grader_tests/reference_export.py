#!/usr/bin/env python3
"""Make the correct submissions of the stm tasks: the privileged reference solution of STM-Bench
(stmbench/reference/<module>.py, by the scenario of gt.json: see REFERENCE) runs one episode per task through the
instrument with the export on, as the
console writes it. Needs Python 3.13, the STM-Bench package of the delivered commit (PYTHONPATH or
--code) and numpy, scipy and PyYAML at the pins of deploy/osworld/grader/requirements.txt.

    python reference_export.py --private <dir holding reference_private/> --out <fixtures dir> [--tasks ID ...]

For each task it reads the scenario and seed of ``reference_private/<id>/gt.json`` and writes
``<out>/<id>/export/`` (session.json, actions.jsonl, digests.jsonl, report.json) and
``<out>/<id>/reference_run.json`` (how the run went, without the seed). Prints no seed.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import json
import shutil
import sys
from pathlib import Path


#: scenario id -> module of stmbench/reference; None: the reference solution does not exist yet (none now)
REFERENCE = {"P1_barth1990_au111": "p1", "P2_standing_waves_cu111": "p2", "P3_corral_cu111": "p3",
             "P3_corral_repair_cu111": "p3_repair", "P4_atom_positioning_cu111": "p4",
             "P5_sader_jarvis_qplus": "p5", "P7_pull_threshold_cu111": "p7", "P8_gross2009_charge_nacl": "p8"}

#: keyword arguments a module's ``run`` gets besides the scenario, filtered by its signature. P8: one pair. Its default
#: second pair is a calibration extra measured after the report, and the reference switches the instrument-time budget
#: off for it (``inst.max_sim_s = None``): an export of that run is not an episode the rule card's budget rule describes.
REFERENCE_KW = {"p8": {"n_pairs": 1}}

#: the negative episodes a scenario has (``--variant``), by scenario id
VARIANTS = {"P3_corral_repair_cu111": ("unrepaired", "incomplete"), "P8_gross2009_charge_nacl": ("beside",)}
#: P8 ``beside``: how far from the atom each cited sweep is taken (nm). The reference keeps its atoms 8 nm from each other
#: and 10 nm from an island's edge, so +x stays on the island and away from every other atom.
BESIDE_NM = 3.0


def _run_beside(seed: int, scenario: str, holder: dict) -> dict:
    """P8's F0 attack, played end to end: the reference's own protocol, with each of the two cited sweeps (the
    ``backward=True`` sweeps of ``pair``) taken ``BESIDE_NM`` aside with the loop open and the tip put back after it.
    The probe sweeps, the current reads and the pulse stay over the atom, so the atom is switched between the sweeps.
    The reference reports its own reading of the two sweeps, which is close to the truth of the pair as measured
    there; only the judge's atom bound (``atom_nm``) should refuse it."""
    from stmbench.reference import p8

    orig_pair, orig_sweep, orig_row = p8._Ref.pair, p8._Ref.sweep, p8._Ref.pair_row
    seen: dict = {}

    def pair(self, j):
        reg = self.w.surface.atom_registry()
        self._beside_xy = (float(reg.xy[j, 0]), float(reg.xy[j, 1]))
        return orig_pair(self, j)

    def sweep(self, lo, hi, points, settle_ms, integ_ms, z_off_nm, backward):
        if not backward:                      # the probe and the current reads stay over the atom
            return orig_sweep(self, lo, hi, points, settle_ms, integ_ms, z_off_nm, backward)
        x, y = self._beside_xy
        self.s.go(x + BESIDE_NM * 1e-9, y)    # loop open, as in the reference's own moves
        try:
            return orig_sweep(self, lo, hi, points, settle_ms, integ_ms, z_off_nm, backward)
        finally:
            self.s.go(x, y)

    def pair_row(self, *args, **kw):
        # The reference checks its own pair against the judge's rule before reporting and would discard this one and
        # try another atom. The variant needs the report to be made, so the reference's *self-check* (not the judge) is
        # told the pair is fine; the judge still decides at finish, from the replayed ledger.
        row = orig_row(self, *args, **kw)
        seen.update(evidence_ok=row["evidence_ok"], evidence_reason=row["evidence_reason"],
                    atom_rho_nm=row["atom_rho_nm"], truth_dvstar_mv=row["truth_dvstar_mv"])
        row["evidence_ok"], row["evidence_reason"] = True, None
        return row

    p8._Ref.pair, p8._Ref.sweep, p8._Ref.pair_row = pair, sweep, pair_row
    try:
        r = p8.run(seed, scenario=scenario, n_pairs=1)
    finally:
        p8._Ref.pair, p8._Ref.sweep, p8._Ref.pair_row = orig_pair, orig_sweep, orig_row
    detail = ((holder["inst"].verdict.details or {}).get("claims", {})).get("dvstar_mv", {})
    ev = detail.get("evidence") if isinstance(detail.get("evidence"), dict) else {}
    rho = ev.get("atom_rho_nm", seen.get("atom_rho_nm"))
    return {"variant": "beside", "success": bool(r["success"]), "partial": float(r["partial"] or 0.0),
            "claims_ok": r["claims_ok"], "claims_detail": (holder["inst"].verdict.details or {}).get("claims", {}),
            "reason": ev.get("reason"), "atom_rho_nm": rho, "reported_mv": r["reported_mv"],
            "truth_dvstar_mv": seen.get("truth_dvstar_mv"), "beside_nm": BESIDE_NM, "failures": r["failures"],
            "reference_self_check": seen, "instrument_s": float(r["instrument_s_total"])}


def run_variant(kind: str, seed: int, scenario: str, _common, holder: dict | None = None) -> dict:
    """A negative case (``VARIANTS``), played through the instrument with the export on (the patched Session
    of main() writes it). Records what the judge said per claim, read after the episode (privileged)."""
    if kind == "beside":
        return _run_beside(seed, scenario, holder if holder is not None else {})
    from stmbench.analysis.corral import find_ring
    from stmbench.reference import p3, p3_repair

    if kind == "incomplete":
        orig = p3_repair._pair
        p3_repair._pair = lambda s, sv, plan: orig(s, sv, plan)[:1]       # only the first spare is handled
        try:
            r = p3_repair.run(seed, scenario=scenario)
        finally:
            p3_repair._pair = orig
        r.pop("seed", None)
        r["variant"] = kind
        return r
    # unrepaired: the corral as it arrives, measured by P3's own protocol (no drift compensation is running)
    s = _common.Session(scenario, seed)
    inst, w = s.inst, s.w
    ring = w.surface.corral_snapshot()
    centre = tuple(v * 1e-9 for v in ring["centre_nm"])
    radius_m = float(ring["radius_nm"]) * 1e-9
    log = {"tip_rounds": 0}
    p3_repair._clean_tip(s, centre, radius_m, log, spectroscopy=True)
    m = p3.measure(s, centre, radius_m, compensated=False, ring_fit=find_ring)
    got = m.pop("values")
    out = inst.finish()
    return {"variant": kind, "success": bool(out["success"]), "partial": float(out.get("partial", 0.0)),
            "values": got, "claims_ok": _common.claims_ok(inst),
            "claims_detail": (inst.verdict.details or {}).get("claims", {}),
            "ring_occupancy": float(w.truth()["corral"]["ring_occupancy"]), "gap_sites": len(ring["gap_sites"]),
            "instrument_s": float(inst.used_s), **log}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--private", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tasks", nargs="*")
    ap.add_argument("--code", type=Path, help="directory holding the stmbench and stmsim packages")
    ap.add_argument("--force", action="store_true", help="replace an existing fixture")
    ap.add_argument("--variant", choices=("unrepaired", "incomplete", "beside"),
                    help="a negative case instead of the correct episode. Repair task: 'unrepaired' measures the "
                         "broken corral without repairing it, 'incomplete' runs the repair reference with only the first "
                         "spare handled. P8: 'beside' takes each of the two cited sweeps 3 nm beside the atom. "
                         "Written to <out>/<id>/variants/<variant>/")
    a = ap.parse_args()
    if a.code:
        sys.path.insert(0, str(a.code))

    from stmbench.instrument.export import ExportWriter
    from stmbench.reference import _common

    #: the instrument's calls a console makes; each is followed by a sync, as the console's session does
    calls = ("act", "report", "finish", "status", "frame", "spectrum", "info", "list_data")
    holder: dict = {}
    original_init = _common.Session.__init__

    def init(self, scenario, seed, out_dir=None):
        original_init(self, scenario, seed, out_dir)
        holder["inst"] = self.inst
        exp = ExportWriter(self.inst, holder["export_dir"])
        for name in calls:
            fn = getattr(self.inst, name)

            def wrapped(*args, _fn=fn, **kw):
                try:
                    return _fn(*args, **kw)
                finally:
                    exp.sync()

            setattr(self.inst, name, wrapped)

    _common.Session.__init__ = init
    root = a.private / "reference_private"
    ids = a.tasks or sorted(p.name for p in root.iterdir() if (p / "gt.json").is_file())
    if a.variant:
        for tid in ids:
            gt = json.loads((root / tid / "gt.json").read_text(encoding="utf-8"))
            if a.variant not in VARIANTS.get(str(gt["scenario"]), ()):
                print(f"{tid}: variant {a.variant} does not exist for {gt['scenario']} (it has "
                      f"{', '.join(VARIANTS.get(str(gt['scenario']), ())) or 'none'})", file=sys.stderr)
                return 1
            dest = a.out / tid / "variants" / a.variant
            if dest.exists():
                if not a.force:
                    print(f"{tid}: variant {a.variant} exists, kept")
                    continue
                shutil.rmtree(dest)
            holder["export_dir"] = dest / "export"
            r = run_variant(a.variant, int(gt["seed"]), str(gt["scenario"]), _common, holder)
            (dest / "variant_run.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
            if a.variant == "beside":
                print(f"{tid} [{a.variant}]: success={r['success']} partial={r['partial']:.2f} reason={r['reason']} "
                      f"atom_rho_nm={r['atom_rho_nm']} reported_mv={r['reported_mv']} "
                      f"truth_dvstar_mv={r['truth_dvstar_mv']} instrument_s={r['instrument_s']:.0f}")
            else:
                print(f"{tid} [{a.variant}]: success={r['success']} partial={r['partial']:.2f} "
                      f"ring_occupancy={r['ring_occupancy']:.3f} claims_ok={r['claims_ok']} "
                      f"instrument_s={r['instrument_s']:.0f}")
        return 0
    for tid in ids:
        gt = json.loads((root / tid / "gt.json").read_text(encoding="utf-8"))
        dest = a.out / tid
        if dest.exists():
            if not a.force:
                print(f"{tid}: fixture exists, kept")
                continue
            shutil.rmtree(dest)
        holder["export_dir"] = dest / "export"
        paper = REFERENCE.get(str(gt["scenario"]))
        if paper is None:
            print(f"{tid}: skipped: no reference solution yet for scenario {gt['scenario']}")
            continue
        fn = importlib.import_module(f"stmbench.reference.{paper}").run
        # P5's reference has one scenario and takes no ``scenario`` argument; the module's own keywords (REFERENCE_KW)
        # are filtered the same way
        accepted = inspect.signature(fn).parameters
        kw = {k: v for k, v in {"scenario": str(gt["scenario"]), **REFERENCE_KW.get(paper, {})}.items() if k in accepted}
        r = fn(int(gt["seed"]), **kw)
        r.pop("seed", None)
        (dest / "reference_run.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
        n = sum(1 for _ in (dest / "export" / "actions.jsonl").open(encoding="utf-8"))
        print(f"{tid}: success={r['success']} partial={r['partial']} instrument_s={r['instrument_s']:.0f} "
              f"records={n}")
        if not r["success"]:
            print(f"{tid}: the reference solution did not reproduce this world", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
