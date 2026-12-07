"""Answer every dev question and report correctness, citations and refusals.

  python scripts/evaluate_answers.py --limit 5     # try a few first; nothing is saved to eval/
  python scripts/evaluate_answers.py               # all dev questions
  python scripts/evaluate_answers.py --decompose   # dev, splitting comparison questions per company
  python scripts/evaluate_answers.py --split test  # FINAL run, once, after the last change to the system

If the free quota runs out, run it again later: finished replies are cached and are not asked again.
A finished test run cannot be repeated: the script refuses if eval/answers_test.csv exists.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plantrag import config
from plantrag.answer import TOP_K
from plantrag.answer_eval import evaluate_row, labels_for, report, summarise, write_csv
from plantrag.chunking import load_chunks
from plantrag.golden import load_pages
from plantrag.retrieval import Retriever
from plantrag.scoring import load_golden

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, help="only the first N questions")
ap.add_argument("--split", default="dev", choices=["dev", "test"])
ap.add_argument("--decompose", action="store_true", help="split questions naming 2+ companies into one per company")
a = ap.parse_args()
if a.split == "test" and a.limit:
    ap.error("--limit is for dev only: do not peek at part of the test split")
if a.split == "test" and a.decompose:
    ap.error("--decompose is measured on dev only. The test split was run once with the frozen configuration.")
name = a.split + ("_decomposed" if a.decompose else "")
out = config.EVAL / f"answers_{name}.csv"
if a.split == "test" and out.exists():
    sys.exit(f"{out} already exists: the test split has been run. It is run only once.")

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
rows = load_golden(split=a.split, answerable_only=False)[:a.limit]
retriever = Retriever(load_chunks(config.CHUNKS, config.DEFAULT_CHUNK), "hybrid", config.DEFAULT_CHUNK)

pages, _ = load_pages()
if not pages:
    sys.exit(f"No cleaned pages found in {config.CLEAN}; they are needed to check page numbers.")

records = []
for n, row in enumerate(rows, 1):
    try:
        records.append(evaluate_row(row, retriever, pages, decompose=a.decompose))
    except Exception as error:
        sys.exit(f"\nStopped at {row['id']} after {len(records)} of {len(rows)} questions:\n  {error}\n"
                 "Nothing was saved to eval/. Finished replies are cached, so running again continues from here.")
    print(f"{n:3}/{len(rows)}  {row['id']}  {records[-1]['status']}", flush=True)

labels, _ = labels_for(config.EVAL, name)
print(f"\nmodel {config.LLM_MODEL} | hybrid top {TOP_K} | split {a.split}"
      f"{' | comparison questions split per company' if a.decompose else ''} | {len(records)} questions")
print(report(summarise(records, labels), name))
split_rows = [r for r in records if r["sub_questions"]]
if split_rows:
    print(f"\nQuestions split per company ({len(split_rows)}):")
    for r in split_rows:
        print(f'  {r["id"]}  status {r["status"]:10} all evidence sent: {r["evidence_retrieved_all"] or "-":3}  '
              f'{r["sub_questions"]}')
if a.limit:
    print("\nTrial run (--limit): these are not results to quote, and nothing was saved to eval/.")
else:
    write_csv(out, records)
    print("saved", out)
