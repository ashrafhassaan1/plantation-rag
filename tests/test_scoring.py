import pytest

from plantrag.retrieval import Retriever
from plantrag.scoring import best_rank, evidence_items, summarise, score_rows
from plantrag.textutil import norm

CHUNKS = [
    {"id": "a", "company": "ioi_2025", "text": "The auditor is BDO PLT."},
    {"id": "b", "company": "klk_2025", "text": "The auditor is BDO PLT."},
    {"id": "c", "company": "klk_2025", "text": "Nothing relevant here."},
]


def test_hit_needs_the_right_company_and_the_sentence():
    texts = [norm(c["text"]) for c in CHUNKS]
    assert best_rank([0, 1, 2], CHUNKS, texts, "klk_2025", "the auditor is bdo plt") == 2   # chunk 0 is the WRONG company
    assert best_rank([2], CHUNKS, texts, "klk_2025", "the auditor is bdo plt") is None


def test_evidence_parsing_and_bad_rows():
    row = {"id": "q1", "evidence": "klk_2025 p.2: AUDITORS BDO PLT || ioi_2025 p.88: AUDITORS BDO PLT"}
    assert evidence_items(row) == [("klk_2025", 2, "AUDITORS BDO PLT"), ("ioi_2025", 88, "AUDITORS BDO PLT")]
    with pytest.raises(ValueError):
        evidence_items({"id": "q2", "evidence": "not an evidence string"})


def test_any_vs_all_for_multi_evidence_questions():
    row = {"id": "q1", "split": "dev", "category": "comparison", "question": "auditor bdo plt",
           "evidence": "klk_2025 p.1: The auditor is BDO PLT. || ioi_2025 p.1: The auditor is BDO PLT. || sdguthrie_2025 p.1: not there"}
    res = score_rows([row], Retriever(CHUNKS, "bm25"))[0]
    assert res["rank_any"] is not None and res["rank_all"] is None     # one item is never found, so ALL fails


def test_summarise_metrics():
    rs = [{"rank_any": 1}, {"rank_any": 4}, {"rank_any": None}, {"rank_any": 12}]
    s = summarise(rs)
    assert s["R@1"] == 0.25 and s["R@5"] == 0.5 and s["R@10"] == 0.5
    assert s["MRR"] == pytest.approx((1 + 0.25 + 1 / 12) / 4)
