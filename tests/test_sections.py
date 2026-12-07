"""Tests for the company and section labels that BM25 can index (plantrag/sections.py)."""
from plantrag.retrieval import Retriever, bm25_text
from plantrag.sections import SECTIONS, chunk_label, section_of


def test_section_lists_are_in_page_order():
    for company, sections in SECTIONS.items():
        starts = [start for start, _ in sections]
        assert starts == sorted(starts) and len(set(starts)) == len(starts), company


def test_page_belongs_to_the_last_section_starting_before_it():
    assert section_of("klk_2025", 2) == "Corporate Information"
    assert section_of("klk_2025", 4) == "Key Indicators"
    assert section_of("klk_2025", 30) == "Management Discussion & Analysis"
    assert section_of("ioi_2025", 88) == "Corporate Information"
    assert section_of("klk_2025", 1) is None            # before the first listed section


def test_label_names_the_company_and_every_section_the_chunk_covers():
    chunk = {"company": "klk_2025", "line_pages": [3, 3, 4, 4, 5], "text": "REVENUE FY2025 RM25.02 billion"}
    label = chunk_label(chunk)
    assert label.startswith("Kuala Lumpur Kepong Berhad (KLK)")
    assert "Key Indicators" in label and "Corporate Profile" in label
    assert label.count("Key Indicators") == 1


def test_label_falls_back_to_page_range():
    assert "Corporate Information" in chunk_label({"company": "ioi_2025", "page_start": 88, "page_end": 88, "text": ""})


def test_labels_change_only_the_bm25_text():
    chunk = {"company": "ioi_2025", "page_start": 88, "page_end": 88, "text": "AUDITORS BDO PLT"}
    assert bm25_text(chunk) == "AUDITORS BDO PLT"
    assert bm25_text(chunk, labels=True).endswith("AUDITORS BDO PLT")
    assert "IOI Corporation Berhad" in bm25_text(chunk, labels=True)


def test_label_lets_bm25_find_a_chunk_that_never_names_the_company():
    chunks = [
        {"id": "ioi_x", "company": "ioi_2025", "page_start": 88, "page_end": 88, "text": "AUDITORS BDO PLT Chartered Accountants"},
        {"id": "klk_x", "company": "klk_2025", "page_start": 2, "page_end": 2, "text": "AUDITORS BDO PLT Chartered Accountants"},
        {"id": "klk_y", "company": "klk_2025", "page_start": 30, "page_end": 30, "text": "palm oil mills in Sabah"},
        {"id": "sdg_y", "company": "sdguthrie_2025", "page_start": 48, "page_end": 48, "text": "estates and refineries"},
    ]
    plain = Retriever(chunks, mode="bm25")
    labelled = Retriever(chunks, mode="bm25", labels=True)
    assert plain.bm25.get_scores(["ioi"])[0] == 0
    assert labelled.search("IOI auditors")[0] == 0
    assert labelled.chunks[0]["text"] == "AUDITORS BDO PLT Chartered Accountants"   # the chunk itself is unchanged
