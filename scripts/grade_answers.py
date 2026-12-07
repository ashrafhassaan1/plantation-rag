"""Label by hand the answers that code could not decide. Run evaluate_answers.py first.

  python scripts/grade_answers.py                 # dev
  python scripts/grade_answers.py --split test
  python scripts/grade_answers.py --split dev_weak_dense_top3   # judge-calibration answers (own labels file)
  python scripts/grade_answers.py --split dev_decomposed        # only answers my dev labels do not cover

For each one: y = correct, n = wrong, s = skip for now, q = quit. Every label is saved at once.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plantrag import config
from plantrag.answer_eval import labels_for, read_csv, report, save_labels, summarise, verdict

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="dev", help="dev, test, or a weak run such as dev_weak_dense_top3")
split = ap.parse_args().split
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
records = read_csv(config.EVAL / f"answers_{split}.csv")
if not records:
    sys.exit("No results yet. Run: python scripts/evaluate_answers.py --split " + split)
labels_path = config.EVAL / f"answer_labels_{split}.csv"
labels, own = labels_for(config.EVAL, split)
pending = [r for r in records if r["answerable"] == "yes" and verdict(r, labels) == "pending"]

for n, r in enumerate(pending, 1):
    print(f"\n[{n}/{len(pending)}] {r['id']}: {r['question']}")
    print(f"  expected: {r['expected']}\n  answer:   {r['answer']}\n  cited:    {r['citations']}")
    choice = ""
    while choice not in ("y", "n", "s", "q"):
        choice = input("  correct? [y/n/s/q] ").strip().lower()
    if choice == "q":
        break
    if choice != "s":
        labels[(r["id"], r["answer"])] = own[(r["id"], r["answer"])] = "yes" if choice == "y" else "no"
        save_labels(labels_path, own)

if split in ("dev", "test", "dev_decomposed"):
    print("\n" + report(summarise(records, labels), split))
else:  # a weak calibration run is not a system result, so no accuracy report
    given = [labels[(r["id"], r["answer"])] for r in records if (r["id"], r["answer"]) in labels]
    print(f"\nLabels in {labels_path.name}: {given.count('yes')} yes, {given.count('no')} no")
