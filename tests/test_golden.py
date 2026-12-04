"""The golden set must stay clean: parseable evidence, unique ids, and (if the cleaned report text is present) verified."""
import pytest

from plantrag import config
from plantrag.golden import load_pages, validate
from plantrag.scoring import ABSENT, evidence_items, load_golden


def rows():
    return load_golden(split="all", answerable_only=False)


def test_ids_unique_and_fields_valid():
    rs = rows()
    assert len({r["id"] for r in rs}) == len(rs) == 131
    assert {r["split"] for r in rs} <= {"dev", "test"}
    assert {r["answerable"] for r in rs} <= {"yes", "no"}


def test_every_answerable_row_has_parseable_evidence_and_every_unanswerable_row_names_an_absent_term():
    for r in rows():
        if r["answerable"] == "yes":
            assert evidence_items(r)
        else:
            assert ABSENT.match(r["evidence"]), r["id"]


def test_test_split_is_untouched_by_the_original_tuning_questions():
    # q001-q042 were used while tuning, so they must all be in dev
    assert all(r["split"] == "dev" for r in rows() if int(r["id"][1:]) <= 42)


@pytest.mark.skipif(not list(config.CLEAN.glob("*.json")), reason="cleaned report text not present (data/ is not in git)")
def test_golden_set_matches_the_report_text():
    pages, whole = load_pages()
    problems, _ = validate(rows(), pages, whole)
    assert not problems, problems
