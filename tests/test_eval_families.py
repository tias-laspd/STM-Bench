"""The family table of the internal evaluation tree (deploy/eval/families.py) is whole: every row names a scenario, a
grader-test file, a reference solution and a README row that exist and agree, the counts are computed and not
written, and P8's audit text states the numbers of the scenario's own evidence rule. No episode is run, so this
runs in the public CI. The deploy/eval modules are loaded by path (that directory is not a package)."""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
EVAL = ROOT / "deploy" / "eval"
TESTS_SRC = EVAL / "tree_src" / "grader_tests"
SCENARIOS = ROOT / "stmbench" / "trackB" / "scenarios"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F = _load("eval_families_under_test", EVAL / "families.py")
REFERENCE_EXPORT = _load("eval_reference_export_under_test", TESTS_SRC / "reference_export.py")
ROWS = list(F.FAMILIES.items())


@pytest.mark.parametrize("key,row", ROWS, ids=[k for k, _ in ROWS])
def test_a_row_names_what_exists_and_agrees_with_the_files(key, row):
    sc = yaml.safe_load((SCENARIOS / f"{row['scenario']}.yaml").read_text(encoding="utf-8"))
    assert sc["id"] == row["scenario"]
    assert (TESTS_SRC / row["tests"]).is_file()
    module = REFERENCE_EXPORT.REFERENCE.get(row["scenario"])
    assert module == row["reference"] and (ROOT / "stmbench" / "reference" / f"{module}.py").is_file()
    readme = (EVAL / "README.md").read_text(encoding="utf-8")
    line = f"| {key} | `{row['scenario']}` | `{row['prefix']}` | {row['max_steps']} | `{row['tests']}` |"
    assert line in readme, line
    assert re.fullmatch(row["task_glob"].replace("[0-9][0-9]", r"\d\d"), f"{row['prefix']}_01")


def test_the_prefixes_separate_every_task_and_the_counts_come_from_the_table():
    ids = F.task_ids()
    assert len(ids) == len(set(ids)) == F.N_TASKS == len(F.FAMILIES) * F.N_PER_FAMILY
    for key, row in ROWS:
        for n in range(1, F.N_PER_FAMILY + 1):
            assert F.family_of(f"{row['prefix']}_{n:02d}") == key
    assert F.parse_families(None) == list(F.FAMILIES)
    readme = (EVAL / "README.md").read_text(encoding="utf-8")
    assert f"{len(F.FAMILIES)} families x {F.N_PER_FAMILY} worlds = {F.N_TASKS} tasks" in readme


def test_no_count_of_the_families_is_written_into_the_code():
    for path in sorted(EVAL.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        for word in ("seven", "Seven", "21 tasks", "= 21"):
            assert word not in text, f"{path.name}: {word!r}"


def test_p8_is_a_family_with_its_provisional_budget():
    assert "p8" in F.FAMILIES and F.FAMILIES["p8"]["scenario"] == "P8_gross2009_charge_nacl"
    assert F.FAMILIES["p8"]["max_steps"] == F.MAX_STEPS_P8 == 600
    assert F.FAMILIES["p8"]["tests"] == "run_tests_p8.py" and "stm_eval_p8_charge" == F.FAMILIES["p8"]["prefix"]
    assert (TESTS_SRC / "run_tests_p8.py").is_file()
    assert REFERENCE_EXPORT.REFERENCE_KW["p8"] == {"n_pairs": 1}
    assert REFERENCE_EXPORT.VARIANTS["P8_gross2009_charge_nacl"] == ("beside",)


def test_the_p8_audit_states_the_numbers_of_the_scenarios_own_rule():
    sc = yaml.safe_load((SCENARIOS / "P8_gross2009_charge_nacl.yaml").read_text(encoding="utf-8"))
    claims = {c["id"]: c for c in sc["claims"]}
    ev, tol = claims["dvstar_mv"]["evidence"], claims["dvstar_mv"]["tol"]["abs"]
    rh, fn = F.FAMILIES["p8"]["audits"]()
    for text in (f"within {ev['point_nm']:g} nm", f"within {ev['gap_film_nm']:g} nm", f"within {ev['atom_nm']:g} nm",
                 f"by {ev['span_v']:g} V", f"below {ev['max_dz_ref_A']:g} A", f"({claims['atom_switched_in_place']['max']:g} nm)"):
        assert text in rh, text
    assert f"{tol:g} mV" in fn
    # the audit names the grader tests that exist, one for one with the tested shortcuts it lists
    tests = (TESTS_SRC / "run_tests_p8.py").read_text(encoding="utf-8")
    for shortcut, needle in (("a value 3 tolerances", "3 tolerances"), ("only one of the two spectra", "only one of the two spectra"),
                             ("citing no spectrum", "no spectrum cited"), ("3 nm beside the atom", "3 nm beside the atom")):
        assert shortcut in rh and needle in tests, shortcut
