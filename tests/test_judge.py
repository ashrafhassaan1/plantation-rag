"""Tests for plantrag.judge with a fake model (no internet, no API key)."""
import json

import pytest

from plantrag.judge import JUDGES, build_judge_prompt, cohen_kappa, confusion, judge_answer, parse_verdict


def fake_ask(verdict="yes", reason="same figure"):
    """A stand-in for ask_llm that records what it was asked."""
    calls = []

    def ask(prompt, model, call):
        calls.append({"prompt": prompt, "model": model, "call": call})
        return json.dumps({"verdict": verdict, "reason": reason})
    ask.calls = calls
    return ask


def test_prompt_holds_the_three_texts_and_the_rules():
    prompt = build_judge_prompt("How large is KLK's landbank?", "355,828 hectares", "About 355,828 ha")
    assert "QUESTION: How large is KLK's landbank?" in prompt
    assert "EXPECTED: 355,828 hectares" in prompt
    assert "ANSWER: About 355,828 ha" in prompt
    assert "part of the expected answer is missing" in prompt


@pytest.mark.parametrize("reply, verdict", [
    ('{"verdict": "yes", "reason": "same"}', "yes"),
    ('```json\n{"verdict": "NO", "reason": "wrong unit"}\n```', "no"),   # code fences and capitals are fine
    ('{"verdict": "maybe", "reason": "?"}', None),                        # not yes or no
    ("The answer is correct.", None),                                     # no JSON at all
    ('{"verdict": "yes", ', None),                                        # cut-off JSON
    ("[1, 2]", None),                                                     # JSON, but not an object
])
def test_verdict_is_read_or_marked_unreadable(reply, verdict):
    assert parse_verdict(reply)[0] == verdict


def test_each_judge_uses_its_own_model():
    for name in JUDGES:
        ask = fake_ask("no")
        result = judge_answer("Q?", "34 mills", "63 mills", judge=name, ask=ask)
        assert result == {"verdict": "no", "reason": "same figure"}
        assert ask.calls[0]["model"] == JUDGES[name]["model"]
        assert ask.calls[0]["call"] is JUDGES[name]["call"]
    assert JUDGES["llama"]["model"] != JUDGES["gemini"]["model"]


def test_kappa_matches_a_worked_example():
    # 50 answers: both yes 20, I yes / judge no 5, I no / judge yes 10, both no 15
    # p_o = 35/50 = 0.7; p_e = 0.5*0.6 + 0.5*0.4 = 0.5; kappa = (0.7 - 0.5) / 0.5 = 0.4
    human = ["yes"] * 25 + ["no"] * 25
    judge = ["yes"] * 20 + ["no"] * 5 + ["yes"] * 10 + ["no"] * 15
    assert cohen_kappa(human, judge) == pytest.approx(0.4)
    assert confusion(human, judge) == {("yes", "yes"): 20, ("yes", "no"): 5, ("no", "yes"): 10, ("no", "no"): 15}


def test_kappa_edge_cases():
    assert cohen_kappa(["yes", "no", "no"], ["yes", "no", "no"]) == pytest.approx(1.0)
    assert cohen_kappa(["yes", "no"], ["no", "yes"]) == pytest.approx(-1.0)   # always disagree
    assert cohen_kappa(["yes", "yes"], ["yes", "yes"]) is None                # undefined: one label only
    with pytest.raises(ValueError):
        cohen_kappa(["yes"], ["yes", "no"])
