"""Tests for rewriting questions into report wording (plantrag/rewrite.py), with a fake model: no internet, no API key."""
from plantrag.retrieval import Retriever
from plantrag.rewrite import RewriteRetriever, build_rewrite_prompt, parse_rewrite, rewrite_question

CHUNKS = [
    {"id": "ioi_0", "company": "ioi_2025", "text": "COMPANY SECRETARY TAN CHOONG KHIANG AUDITORS BDO PLT Chartered Accountants"},
    {"id": "ioi_1", "company": "ioi_2025", "text": "Which firm will the group choose for its new mill expansion project"},
    {"id": "klk_0", "company": "klk_2025", "text": "KLK palm oil mills number thirty four across Malaysia and Indonesia"},
]


def test_prompt_holds_the_question():
    assert "Which firm audits IOI?" in build_rewrite_prompt("Which firm audits IOI?")


def test_reply_is_cleaned_to_one_query():
    assert parse_rewrite('"IOI auditors external auditor"\n') == "IOI auditors external auditor"
    assert parse_rewrite("Query: IOI auditors") == "IOI auditors"
    assert parse_rewrite("\n\nIOI auditors\nextra explanation") == "IOI auditors"


def test_unusable_replies_are_rejected():
    assert parse_rewrite("") is None
    assert parse_rewrite("   \n  ") is None
    assert parse_rewrite("x" * 301) is None


def test_bad_reply_falls_back_to_the_original_question():
    assert rewrite_question("Which firm audits IOI?", lambda prompt: "") == ("Which firm audits IOI?", "fallback")
    assert rewrite_question("Which firm audits IOI?", lambda prompt: "IOI AUDITORS") == ("IOI AUDITORS", "model")


def test_rewrite_brings_up_the_labelled_chunk():
    base = Retriever(CHUNKS, mode="bm25")
    assert base.search("Which firm audits IOI?")[0] == 1          # everyday wording finds the wrong chunk first
    R = RewriteRetriever(base, lambda prompt: "IOI AUDITORS Chartered Accountants")
    order = R.search("Which firm audits IOI?")
    assert 0 in order[:2]
    assert R.log["Which firm audits IOI?"] == ("IOI AUDITORS Chartered Accountants", "model")
    assert R.chunks is base.chunks


def test_fallback_keeps_the_original_ranking():
    base = Retriever(CHUNKS, mode="bm25")
    R = RewriteRetriever(base, lambda prompt: "")
    assert R.search("Which firm audits IOI?") == base.search("Which firm audits IOI?")
