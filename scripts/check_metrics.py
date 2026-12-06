"""CI gate: recompute the headline numbers from the COMMITTED result files and fail if any is lower than
eval/expected_metrics.json, or if the README no longer shows the expected figures.

It needs no data, no model and no API key, so GitHub can run it. It guards two things:
  1. nobody commits worse results without noticing;
  2. the README cannot drift away from the result files.
It does NOT re-run retrieval or the LLM; do that locally with scripts/evaluate.py and scripts/evaluate_answers.py.
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from plantrag.answer_eval import load_labels, read_csv, summarise  # noqa: E402

EVAL = ROOT / "eval"


def retrieval(split):
    rows = read_csv(EVAL / f"results_1200_hybrid_{split}.csv")
    ranks = [int(r["rank_any"]) if r["rank_any"] not in ("", "None") else 0 for r in rows]
    n = len(ranks)
    return {"retrieval_R@10": round(sum(0 < k <= 10 for k in ranks) / n, 2),
            "retrieval_MRR": round(sum(1 / k for k in ranks if k) / n, 2)}


def answers(split):
    s = summarise(read_csv(EVAL / f"answers_{split}.csv"), load_labels(EVAL / f"answer_labels_{split}.csv"))
    if s["pending"]:
        return None, s["pending"]
    return {"answers_correct": s["correct"], "unanswerable_refused": s["correctly_refused"],
            "number_on_cited_page": s["number_on_cited_page"]}, 0


def main():
    expected = json.load(open(EVAL / "expected_metrics.json", encoding="utf-8"))
    failures = []
    for split in ("dev", "test"):
        got = retrieval(split)
        a, pending = answers(split)
        if a is None:
            failures.append(f"{split}: {pending} answers still have no label")
            continue
        got.update(a)
        for name, floor in expected[split].items():
            value = got[name]
            status = "OK  " if value >= floor else "FAIL"
            print(f"{status} {split:4} {name:22} {value}  (minimum {floor})")
            if value < floor:
                failures.append(f"{split} {name}: {value} is below {floor}")
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for text in expected["readme_must_contain"]:
        if text not in readme:
            failures.append(f"README.md no longer contains {text!r}")
    if failures:
        print("\nGATE FAILED:")
        for f in failures:
            print(" -", f)
        sys.exit(1)
    print("\ngate passed")


if __name__ == "__main__":
    main()
