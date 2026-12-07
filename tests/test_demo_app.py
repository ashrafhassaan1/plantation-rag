"""Tests for the demo website's own code (app/): no Streamlit, no internet, no API key, no report data."""
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from app import content, guard, index
from app.engine import Engine

ROOT = Path(__file__).resolve().parents[1]


# ---- the page only quotes numbers the README has ----

def test_every_result_on_the_page_is_in_the_readme():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for measure, dev, test in content.RESULTS:
        assert f"| {measure} | {dev} | {test} |" in readme
    assert content.JUDGE in readme
    for value, _ in content.KPIS:
        assert value in readme


def test_examples_are_dev_questions_only():
    import csv
    golden = {r["id"]: r for r in csv.DictReader(open(ROOT / "eval" / "golden_set_v2.csv", encoding="utf-8-sig"))}
    for qid, _ in content.EXAMPLE_IDS:
        assert golden[qid]["split"] == "dev"


def test_saved_examples_match_the_evaluated_answers():
    import csv
    evaluated = {r["id"]: r for r in csv.DictReader(open(ROOT / "eval" / "answers_dev.csv", encoding="utf-8-sig"))}
    for ex in content.load_examples():
        assert ex["answer"] == evaluated[ex["id"]]["answer"]
        # no passage text is stored, only chunk ids
        assert set(ex) == {"id", "label", "question", "status", "answer", "citations", "retrieved"}


# ---- question checks and quota limits ----

def test_check_question():
    assert guard.check_question("   ") is not None
    assert guard.check_question("x" * (guard.MAX_QUESTION_CHARS + 1)) is not None
    assert guard.check_question("What revenue did IOI report?") is None


def test_daily_counter_stops_at_the_limit_and_resets_next_day():
    day = [datetime.date(2026, 12, 7)]
    counter = guard.DailyCounter(limit=2, today=lambda: day[0])
    assert counter.take() and counter.take()
    assert not counter.take()
    day[0] = datetime.date(2026, 12, 8)
    assert counter.take()


def fake_ask(prompt, max_retries):
    return "reply to " + prompt


def test_cached_questions_cost_nothing():
    visitor, daily = {}, guard.DailyCounter(limit=0)
    ask = guard.guarded_ask(visitor, daily, ask=fake_ask, cached=lambda p: True)
    for _ in range(guard.PER_VISITOR + 3):
        assert ask("q") == "reply to q"
    assert visitor.get("used", 0) == 0


def test_visitor_limit():
    visitor = {}
    ask = guard.guarded_ask(visitor, guard.DailyCounter(limit=100), ask=fake_ask, cached=lambda p: False)
    for _ in range(guard.PER_VISITOR):
        ask("q")
    with pytest.raises(guard.LimitReached) as limit:
        ask("q")
    assert limit.value.kind == "visitor"
    assert guard.remaining(visitor) == 0


def test_daily_limit_is_shared_by_visitors():
    daily = guard.DailyCounter(limit=1)
    guard.guarded_ask({}, daily, ask=fake_ask, cached=lambda p: False)("q")
    with pytest.raises(guard.LimitReached) as limit:
        guard.guarded_ask({}, daily, ask=fake_ask, cached=lambda p: False)("q")
    assert limit.value.kind == "day"


def test_rate_limit_errors_are_retried_only_once():
    seen = {}

    def ask(prompt, max_retries):
        seen["max_retries"] = max_retries
        return "ok"
    guard.guarded_ask({}, guard.DailyCounter(), ask=ask, cached=lambda p: False)("q")
    assert seen["max_retries"] == 1


# ---- the index must be exactly the evaluated one ----

def write_index(folder, chunks, embeddings):
    c, e = folder / index.CHUNKS_FILE, folder / index.EMBEDDINGS_FILE
    c.write_text(json.dumps(chunks), encoding="utf-8")
    np.save(e, embeddings)
    prints = {index.CHUNKS_FILE: hashlib.sha256(c.read_bytes()).hexdigest(),
              index.EMBEDDINGS_FILE: hashlib.sha256(e.read_bytes()).hexdigest()}
    return {index.CHUNKS_FILE: c, index.EMBEDDINGS_FILE: e}, prints


CHUNKS = [{"id": "klk_0", "company": "klk_2025", "page_start": 1, "page_end": 1, "text": "a"},
          {"id": "ioi_0", "company": "ioi_2025", "page_start": 2, "page_end": 2, "text": "b"}]


def test_local_files_are_used_and_checked(tmp_path):
    paths, prints = write_index(tmp_path, CHUNKS, np.zeros((2, 3), dtype="float32"))
    chunks, emb = index.load_index(download=None, local=paths, fingerprints=prints)
    assert [c["id"] for c in chunks] == ["klk_0", "ioi_0"] and emb.shape == (2, 3)


def test_missing_local_files_are_downloaded(tmp_path):
    src = tmp_path / "hub"
    src.mkdir()
    paths, prints = write_index(src, CHUNKS, np.zeros((2, 3), dtype="float32"))
    missing = {name: tmp_path / "nowhere" / name for name in paths}
    chunks, _ = index.load_index(download=lambda name: paths[name], local=missing, fingerprints=prints)
    assert len(chunks) == 2


def test_a_changed_file_is_refused(tmp_path):
    paths, prints = write_index(tmp_path, CHUNKS, np.zeros((2, 3), dtype="float32"))
    prints[index.CHUNKS_FILE] = "0" * 64
    with pytest.raises(RuntimeError, match="fingerprint"):
        index.load_index(download=None, local=paths, fingerprints=prints)


def test_chunk_and_embedding_counts_must_agree(tmp_path):
    paths, prints = write_index(tmp_path, CHUNKS, np.zeros((3, 3), dtype="float32"))
    with pytest.raises(RuntimeError, match="2 chunks but 3"):
        index.load_index(download=None, local=paths, fingerprints=prints)


# ---- background loading ----

def test_engine_loads_chunks_then_retriever():
    eng = Engine(load_index=lambda: (CHUNKS, None), make_retriever=lambda c, e: "retriever", start=False)
    eng.load()
    assert eng.chunks_ready.is_set() and eng.ready.is_set()
    assert eng.by_id["ioi_0"]["text"] == "b" and eng.retriever == "retriever" and eng.error is None


def test_engine_keeps_the_error_instead_of_crashing():
    def broken():
        raise RuntimeError("no index")
    eng = Engine(load_index=broken, start=False)
    eng.load()
    assert eng.ready.is_set() and str(eng.error) == "no index"
