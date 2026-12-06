"""Tests for plantrag.calibration using a fake model and a fake search (no internet, no data)."""
import json

from plantrag.answer_eval import write_csv
from plantrag.calibration import answer_all, assign_splits, drop_seen, load_labelled, make_sheet_and_key

CHUNKS = [{"id": "klk_0", "company": "klk_2025", "page_start": 28, "page_end": 28, "text": "355,828 hectares"}]
ROWS = [{"id": f"q{n:03}", "category": "number", "question": f"Question {n}?", "answer": f"{n} ha"}
        for n in range(1, 11)]


class FakeRetriever:
    chunks = CHUNKS

    def search(self, question):
        return [0]


def fake_ask(prompt):
    """Answers odd-numbered questions, refuses even-numbered ones."""
    n = int(prompt.rsplit("Question ", 1)[1].split("?")[0])
    if n % 2 == 0:
        return json.dumps({"found": False, "answer": "", "citations": []})
    return json.dumps({"found": True, "answer": f"about {n} ha", "citations": [{"chunk_id": "klk_0", "page": 28}]})


def test_split_is_fixed_and_ignores_order():
    ids = [r["id"] for r in ROWS]
    first = assign_splits(ids)
    assert first == assign_splits(list(reversed(ids)))          # same split every run, whatever the order
    assert list(first.values()).count("tune") == 4               # 40% of 10
    assert set(first.values()) == {"tune", "heldout"}


def test_only_answered_replies_go_on_the_sheet():
    records = answer_all(ROWS, FakeRetriever(), k=3, setup="dense_top3", ask=fake_ask)
    assert [r["status"] for r in records].count("not_stated") == 5
    sheet, key = make_sheet_and_key(records, assign_splits(r["id"] for r in ROWS))
    assert len(sheet) == len(key) == 5
    assert {k["question_id"] for k in key} == {"q001", "q003", "q005", "q007", "q009"}


def test_sheet_hides_everything_that_hints_at_the_verdict():
    records = answer_all(ROWS, FakeRetriever(), k=3, setup="dense_top3", ask=fake_ask)
    sheet, key = make_sheet_and_key(records, assign_splits(r["id"] for r in ROWS))
    assert list(sheet[0]) == ["cal_id", "question", "expected", "answer", "correct"]
    assert all(s["correct"] == "" for s in sheet)
    # the key links each cal_id back to its question and split
    for s, k in zip(sheet, key):
        assert (s["cal_id"], s["question"], s["answer"]) == (k["cal_id"], k["question"], k["answer"])
        assert k["split"] in ("tune", "heldout") and k["setup"] == "dense_top3"


def test_sheet_order_is_shuffled_but_repeatable():
    records = answer_all(ROWS, FakeRetriever(), k=3, setup="dense_top3", ask=fake_ask)
    splits = assign_splits(r["id"] for r in ROWS)
    sheet_a, key_a = make_sheet_and_key(records, splits)
    sheet_b, _ = make_sheet_and_key(records, splits)
    assert sheet_a == sheet_b
    assert [k["question_id"] for k in key_a] != sorted(k["question_id"] for k in key_a)


def test_answers_already_labelled_are_not_put_on_a_new_sheet():
    records = answer_all(ROWS, FakeRetriever(), k=1, setup="dense_top1", ask=fake_ask)
    seen = {("q001", "about 1 ha"), ("q003", "a different answer")}
    kept = drop_seen(records, seen)
    assert "q001" not in {r["question_id"] for r in kept}      # same question, same answer: skipped
    assert "q003" in {r["question_id"] for r in kept}          # same question, new answer: kept


def test_labelled_rows_are_loaded_from_every_sheet(tmp_path):
    for setup, labels in (("dense_top3", ["yes", "no"]), ("bm25_top1", ["No ", ""])):
        sheet = [{"cal_id": f"C00{n}", "correct": label} for n, label in enumerate(labels, 1)]  # only two columns
        key = [{"cal_id": f"C00{n}", "question_id": f"q00{n}", "question": "Q?", "expected": "1 ha", "answer": "2 ha"}
               for n in range(1, len(labels) + 1)]
        write_csv(tmp_path / f"{setup}_sheet.csv", sheet)
        write_csv(tmp_path / f"{setup}_key.csv", key)
    write_csv(tmp_path / "dense_top3_sheet_before_dedupe_backup.csv", [{"cal_id": "C009", "correct": "yes"}])
    rows, unlabelled = load_labelled(tmp_path)
    assert [(r["setup"], r["cal_id"], r["label"]) for r in rows] == [
        ("bm25_top1", "C001", "no"), ("dense_top3", "C001", "yes"), ("dense_top3", "C002", "no")]
    assert rows[0]["answer"] == "2 ha"                       # texts come from the key file
    assert unlabelled == 1
