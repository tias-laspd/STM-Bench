"""The Kelvin-pair lines of the rule card: the requirements and the two operational definitions, and nothing about how."""
from __future__ import annotations

import re

import pytest

from stmbench.trackB import rules as R

PAIR = {"id": "dvstar_mv", "kind": "scalar", "truth": "kelvin_pair", "evidence": {"kind": "kelvin_pair"}}
STATE = {"id": "atom_switched_in_place", "kind": "constraint", "truth": "kelvin_pair", "of_claim": "dvstar_mv", "max": 0.2,
         "evidence": {"kind": "kelvin_pair"}}

#: words that would tell the agent how to do it (the card states what is required, not how)
HOW = {"en": ("open loop", "open-loop", "feedback off", "-1 V", "−1 V", "pulse", "retract", "z_offset"),
       "zh": ("开环", "关反馈", "关闭反馈", "−1 V", "-1 V", "脉冲", "回撤")}


def numbers(text):
    return sorted(re.findall(r"\d+(?:\.\d+)?", text))


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_the_pair_line_states_every_number_of_the_rule_and_the_two_definitions(lang):
    text = R._evidence(PAIR, lang)
    for n in ("0.1", "0.02", "10", "0.2", "5.0", "2", "50"):
        assert n in numbers(text), (n, text)
    assert ("2 pA" in text and "50 mV" in text and "Δz = 5.0 Å" in text)
    assert ("oscillation" in text and "centre" in text) if lang == "en" else ("振荡中心" in text and "不振荡" in text)
    assert "turning point" not in text and "下转折点" not in text


def test_the_two_languages_state_the_same_numbers():
    assert numbers(R._evidence(PAIR, "en")) == numbers(R._evidence(PAIR, "zh"))
    assert numbers(R._evidence(STATE, "en")) == numbers(R._evidence(STATE, "zh"))


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_the_card_gives_no_hint_of_how(lang):
    for c in (PAIR, STATE):
        text = R._evidence(c, lang) + R._kelvin_truth(c, lang)
        for word in HOW[lang]:
            assert word not in text, (word, lang)


def test_the_rule_numbers_can_be_changed_in_the_scenario_and_the_card_follows():
    c = dict(PAIR, evidence={"kind": "kelvin_pair", "point_nm": 0.15, "gap_film_nm": 0.05, "max_dz_ref_A": 12, "span_v": 0.3})
    text = R._evidence(c, "en")
    for n in ("0.15", "0.05", "12", "0.3"):
        assert n in numbers(text)


def test_only_the_pair_claim_asks_for_a_citation():
    assert R.asks_citation(PAIR) is True
    assert R.asks_citation(STATE) is False
    assert "no citation needed" in R._evidence(STATE, "en") and "不需要引用" in R._evidence(STATE, "zh")


@pytest.mark.parametrize("lang", ["en", "zh"])
def test_the_card_states_the_atom_bound_and_what_the_judge_does_with_other_cited_spectra(lang):
    """The judge bounds the nearest atom's distance (atom_nm, 0.5 by default) and counts only the oscillating spectra among
    those cited (tests/test_p8_judge.py: a cited non-oscillating third spectrum passes), so the card says both."""
    text = R._evidence(PAIR, lang)
    assert "0.5" in numbers(text), text
    if lang == "en":
        assert "within 0.5 nm of where each spectrum was taken" in text
        assert "other cited spectra are not counted" in text and "do not cite" not in text
    else:
        assert "离两条谱的取谱处都不超过 0.5 nm" in text
        assert "引用的其他谱不计入" in text and "不要引" not in text
