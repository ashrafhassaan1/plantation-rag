"""Tests for plantrag.answer_eval using a fake model and a fake search."""
import json

import pytest

from plantrag.answer_eval import (evaluate_row, load_labels, number_on_cited_page, save_labels, simplify, summarise,
                                  to_grade, verdict)

CHUNKS = [
    {"id": "klk_0", "company": "klk_2025", "page_start": 28, "page_end": 28, "text": "a landbank of\n355,828 hectares"},
    {"id": "ioi_0", "company": "ioi_2025", "page_start": 5, "page_end": 5, "text": "IOI mills text"},
]
ROW = {"id": "q1", "category": "number", "answerable": "yes", "question": "How large?",
       "answer": "355,828 hectares", "evidence": "klk_2025 p.28: a landbank of 355,828 hectares"}
NO_ROW = {**ROW, "id": "q2", "answerable": "no", "answer": "Not stated in the reports",
          "evidence": "ABSENT[klk_2025]: share price"}


class FakeRetriever:
    chunks = CHUNKS

    def search(self, question):
        return [0, 1]


def run(row, found=True, answer="355,828 hectares", chunk_id="klk_0", page=28):
    reply = json.dumps({"found": found, "answer": answer, "citations": [{"chunk_id": chunk_id, "page": page}]})
    return evaluate_row(row, FakeRetriever(), ask=lambda prompt: reply)


def test_harmless_spelling_differences_are_ignored():
    assert simplify("355,828 hectares.") == simplify("355828 ha")
    assert simplify("57 per cent") == simplify("57%")


@pytest.mark.parametrize("a, b", [("RM817.3 million", "RM817.3 billion"), ("34", "63"), ("13.9 years", "139 years")])
def test_real_differences_are_kept(a, b):
    assert simplify(a) != simplify(b)


def test_matching_answer_is_correct_without_a_human():
    record = run(ROW, answer="355828 ha")
    assert verdict(record, {}) == "correct"
    assert (record["evidence_retrieved"], record["evidence_cited_any"], record["evidence_cited_all"]) == ("yes",) * 3


def test_other_wording_waits_for_a_human_label():
    record = run(ROW, answer="The landbank is 355,828 hectares")
    assert verdict(record, {}) == "pending"
    assert verdict(record, {("q1", record["answer"]): "yes"}) == "correct"
    assert verdict(record, {("q1", record["answer"]): "no"}) == "wrong"
    assert verdict(record, {("q1", "a different answer"): "yes"}) == "pending"


def test_citing_the_wrong_passage_is_recorded():
    record = run(ROW, chunk_id="ioi_0", page=5)
    assert (record["evidence_retrieved"], record["evidence_cited_any"]) == ("yes", "no")


def test_page_check_looks_for_the_number_on_the_cited_page():
    cite = [{"company": "klk_2025", "page": 28}]
    pages = {("klk_2025", 28): "a landbank of 355,828 hectares", ("klk_2025", 29): "nothing here"}
    assert number_on_cited_page("355828 ha", cite, pages) == "yes"
    assert number_on_cited_page("355,828 ha", [{"company": "klk_2025", "page": 29}], pages) == "no"
    assert number_on_cited_page("BDO PLT", cite, pages) == ""


def test_summary_counts_refusals_and_invalid_replies():
    records = [run(ROW), run(ROW, found=False), run(ROW, chunk_id="made_up"),
               run(NO_ROW, found=False), run(NO_ROW)]
    s = summarise(records, {})
    assert (s["answerable"], s["correct"], s["wrong"], s["pending"]) == (3, 1, 2, 0)
    assert s["wrongly_refused"] == 1
    assert (s["unanswerable"], s["correctly_refused"], s["unanswerable_answered"]) == (2, 1, 1)
    assert (s["passed_citation_check"], s["replies_with_an_answer"], s["invalid"]) == (2, 3, 1)


def test_only_given_answers_that_code_cannot_decide_are_graded():
    records = [run(ROW, answer="355828 ha"),                        # exact match: code decides
               run(ROW, answer="The landbank is 355,828 hectares"),  # needs a grader
               run(ROW, found=False),                                # refused: decided by status
               run(ROW, chunk_id="made_up"),                         # invalid: decided by status
               run(NO_ROW)]                                          # unanswerable question
    assert [r["answer"] for r in to_grade(records)] == ["The landbank is 355,828 hectares"]


def test_labels_survive_saving_and_loading(tmp_path):
    labels = {("q1", "355,828 ha, roughly"): "yes", ("q2", "Dato' Lee"): "no"}
    save_labels(tmp_path / "labels.csv", labels)
    assert load_labels(tmp_path / "labels.csv") == labels
