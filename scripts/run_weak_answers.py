"""Make realistic WRONG answers for judge calibration, using a deliberately weaker search.

Superseded by scripts/make_calibration_set.py, which writes blind labelling sheets; the calibration results
in NOTES.md were made with that script. This one is kept because the calibration plan in NOTES.md refers to it.

The real system is frozen (hybrid search, top 10). This script uses the same model and the same prompt on the
dev split, but gives the model fewer and worse passages. That produces the mistakes a real system makes
(a partial figure, the wrong year, a fact from the wrong company), so the judge is tested on real errors,
not easy made-up ones. The answers are labelled by hand, blind, and used ONLY to check the judge.
They are NOT results of the system: never quote them as accuracy.

  python scripts/run_weak_answers.py --limit 3          # try a few first; nothing is saved
  python scripts/run_weak_answers.py                    # dense search, top 3 (the default)
  python scripts/run_weak_answers.py --mode bm25 --k 1  # an even weaker setting, only if more wrong answers are needed

Dev split only. Saves eval/answers_dev_weak_<mode>_top<k>.csv. Replies are cached in data/llm_cache/,
so running it again costs no quota.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plantrag import config
from plantrag.answer import TOP_K
from plantrag.answer_eval import evaluate_row, to_grade, write_csv
from plantrag.chunking import load_chunks
from plantrag.golden import load_pages
from plantrag.retrieval import Retriever
from plantrag.scoring import load_golden

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="dense", choices=["dense", "bm25", "hybrid"])
ap.add_argument("--k", type=int, default=3, help="how many passages the model gets")
ap.add_argument("--limit", type=int, help="only the first N questions (a trial; nothing is saved)")
a = ap.parse_args()
if a.mode == "hybrid" and a.k >= TOP_K:
    ap.error("that is the real system's setting; use scripts/evaluate_answers.py for it")

name = f"dev_weak_{a.mode}_top{a.k}"
rows = load_golden(split="dev", answerable_only=False)[:a.limit]   # dev ONLY: the test split is never touched
retriever = Retriever(load_chunks(config.CHUNKS, config.DEFAULT_CHUNK), a.mode, config.DEFAULT_CHUNK)
pages, _ = load_pages()
if not pages:
    sys.exit(f"No cleaned pages found in {config.CLEAN}; they are needed to check page numbers.")

records = []
for n, row in enumerate(rows, 1):
    try:
        records.append(evaluate_row(row, retriever, pages, k=a.k))
    except Exception as error:
        sys.exit(f"\nStopped at {row['id']} after {len(records)} of {len(rows)} questions:\n  {error}\n"
                 "Nothing was saved. Finished replies are cached, so running again continues from here.")
    print(f"{n:3}/{len(rows)}  {row['id']}  {records[-1]['status']}", flush=True)

answerable = [r for r in records if r["answerable"] == "yes"]
status = Counter(r["status"] for r in answerable)
grade = to_grade(records)
print(f"\nmodel {config.LLM_MODEL} | {a.mode} top {a.k} | dev | {len(records)} questions (WEAK SETTING, not a result)")
print(f"Answerable questions: {len(answerable)}")
print(f"  answered {status['answered']}, refused {status['not_stated']}, invalid {status['invalid']}")
print(f"  exact match with the expected answer (code decides): {status['answered'] - len(grade)}")
print(f"  answers to label by hand (and later by the judges): {len(grade)}")
if a.limit:
    print("\nTrial run (--limit): nothing was saved to eval/.")
else:
    out = config.EVAL / f"answers_{name}.csv"
    write_csv(out, records)
    print("saved", out)
    print(f"Next: label them blind with  python scripts/grade_answers.py --split {name}")
