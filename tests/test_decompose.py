"""Tests for splitting comparison questions (plantrag/decompose.py), with a fake model: no internet, no API key."""
import json

from plantrag.answer import answer_question
from plantrag.decompose import build_plan_prompt, parse_plan, passages_for_plan, plan_question
from plantrag.retrieval import Retriever

TWO = ["klk_2025", "ioi_2025"]


def plan_reply(*pairs):
    return json.dumps({"sub_questions": [{"company": c, "question": q} for c, q in pairs]})


def test_prompt_lists_each_company_and_holds_the_question():
    prompt = build_plan_prompt("Which had higher revenue, KLK or IOI?", TWO)
    for part in ("klk_2025: KLK", "ioi_2025: IOI", "Which had higher revenue, KLK or IOI?"):
        assert part in prompt
    assert "sdguthrie_2025" not in prompt


def test_good_plan_comes_back_in_company_order():
    reply = "```json\n" + plan_reply(("ioi_2025", "IOI revenue?"), ("klk_2025", "KLK revenue?")) + "\n```"
    assert parse_plan(reply, TWO) == [("klk_2025", "KLK revenue?"), ("ioi_2025", "IOI revenue?")]


def test_unusable_plans_are_rejected():
    assert parse_plan("not json", TWO) is None
    assert parse_plan(plan_reply(("klk_2025", "KLK revenue?")), TWO) is None                       # a company missing
    assert parse_plan(plan_reply(("klk_2025", "a"), ("klk_2025", "b")), TWO) is None              # the same company twice
    assert parse_plan(plan_reply(("klk_2025", "a"), ("sdguthrie_2025", "b")), TWO) is None        # a company not asked about
    assert parse_plan(plan_reply(("klk_2025", "a"), ("ioi_2025", "  ")), TWO) is None             # an empty question


def test_one_company_question_is_not_split_and_the_model_is_not_asked():
    def ask(prompt):
        raise AssertionError("the planner must not be called")
    assert plan_question("How many mills does KLK operate?", ask) == (None, "none")


def test_bad_model_reply_falls_back_to_the_original_question_per_company():
    plan, how = plan_question("Which is bigger, KLK or IOI?", lambda prompt: "sorry")
    assert how == "fallback"
    assert plan == [("klk_2025", "Which is bigger, KLK or IOI?"), ("ioi_2025", "Which is bigger, KLK or IOI?")]


CHUNKS = [
    {"id": "klk_rev", "company": "klk_2025", "text": "KLK revenue for FY2025 was RM25.02 billion"},
    {"id": "klk_other", "company": "klk_2025", "text": "KLK sustainability and workers welfare"},
    {"id": "ioi_rev", "company": "ioi_2025", "text": "IOI revenue RM11.33 billion"},
    {"id": "ioi_other", "company": "ioi_2025", "text": "IOI biodiversity programme"},
    {"id": "sdg_rev", "company": "sdguthrie_2025", "text": "SD Guthrie revenue RM21 billion"},
]


def test_company_search_returns_only_that_company():
    r = Retriever(CHUNKS, mode="bm25")
    assert [CHUNKS[i]["company"] for i in r.search_company("revenue", "ioi_2025")] == ["ioi_2025", "ioi_2025"]
    assert CHUNKS[r.search_company("revenue", "ioi_2025")[0]]["id"] == "ioi_rev"


def test_each_company_gets_an_equal_share_of_the_passages():
    r = Retriever(CHUNKS, mode="bm25")
    plan = [("klk_2025", "KLK revenue"), ("ioi_2025", "IOI revenue")]
    picked = [CHUNKS[i]["id"] for i in passages_for_plan(plan, r, k=2)]
    assert picked == ["klk_rev", "ioi_rev"]


def test_answer_with_decompose_sends_both_companies_and_keeps_the_original_question():
    r = Retriever(CHUNKS, mode="bm25")
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        if "Rewrite it as exactly one question per company" in prompt:
            return plan_reply(("klk_2025", "What revenue did KLK report?"), ("ioi_2025", "What revenue did IOI report?"))
        return json.dumps({"found": True, "answer": "KLK", "citations": [{"chunk_id": "klk_rev", "page": 4}]})

    for c in CHUNKS:
        c.update(page_start=4, page_end=4)
    result = answer_question("Which had higher revenue, KLK or IOI?", r, k=2, ask=ask, decompose=True)
    assert result["status"] == "answered"
    assert result["retrieved"] == ["klk_rev", "ioi_rev"]
    assert result["sub_questions"]["how"] == "model"
    assert "QUESTION: Which had higher revenue, KLK or IOI?" in prompts[-1]


def test_without_decompose_nothing_changes():
    r = Retriever(CHUNKS, mode="bm25")
    for c in CHUNKS:
        c.update(page_start=4, page_end=4)
    reply = json.dumps({"found": False})
    plain = answer_question("Which had higher revenue, KLK or IOI?", r, k=2, ask=lambda p: reply)
    assert plain["sub_questions"] is None
    assert plain["retrieved"] == [CHUNKS[i]["id"] for i in r.search("Which had higher revenue, KLK or IOI?")[:2]]
