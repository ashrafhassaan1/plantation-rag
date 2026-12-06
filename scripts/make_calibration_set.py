"""Make the judge calibration set: answer the dev questions in a deliberately weaker setup, for blind labelling.

  python scripts/make_calibration_set.py                     # dense-only, top 3 (the default weak setup)
  python scripts/make_calibration_set.py --mode dense --k 1  # an even weaker setup, if more wrong answers are needed

Dev questions only: there is no option for the test split.
Writes, in eval/calibration/:
  <setup>_sheet.csv   what you label: cal_id, question, expected, answer, and an empty "correct" column (yes / no)
  <setup>_key.csv     everything else (question id, tune/heldout split, status, citations). Do not open it before labelling.
It refuses to overwrite an existing sheet, so labels already written in it are never lost.
An answer already on an earlier sheet (same question, same answer text) is skipped, so nothing is labelled twice.

These answers are deliberately bad. They are NOT results to quote.
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plantrag import config
from plantrag.answer_eval import read_csv, write_csv
from plantrag.calibration import answer_all, assign_splits, drop_seen, make_sheet_and_key
from plantrag.chunking import load_chunks
from plantrag.retrieval import Retriever
from plantrag.scoring import load_golden

ap = argparse.ArgumentParser()
ap.add_argument("--mode", default="dense", choices=["dense", "bm25", "hybrid"])
ap.add_argument("--k", type=int, default=3, help="passages sent to the model")
a = ap.parse_args()

setup = f"{a.mode}_top{a.k}"
out_dir = config.EVAL / "calibration"
sheet_path, key_path = out_dir / f"{setup}_sheet.csv", out_dir / f"{setup}_key.csv"
if sheet_path.exists():
    sys.exit(f"{sheet_path} already exists. It may hold your labels, so it is not overwritten.")

rows = load_golden(split="dev", answerable_only=True)          # dev only, answerable only
splits = assign_splits(r["id"] for r in rows)                   # fixed before any answer exists
retriever = Retriever(load_chunks(config.CHUNKS, config.DEFAULT_CHUNK), a.mode, config.DEFAULT_CHUNK)

try:
    records = answer_all(rows, retriever, k=a.k, setup=setup)
except Exception as error:
    sys.exit(f"\nStopped: {error}\nNothing was saved. Finished replies are cached, so running again continues.")

# answers already on an earlier sheet (from another setup) are not labelled again
seen = {(k["question_id"], k["answer"]) for path in out_dir.glob("*_key.csv") for k in read_csv(path)}
new = drop_seen(records, seen)
sheet, key = make_sheet_and_key(new, splits)
out_dir.mkdir(parents=True, exist_ok=True)
if sheet:
    write_csv(sheet_path, sheet)
    write_csv(key_path, key)

status = Counter(r["status"] for r in records)
by_split = Counter(k["split"] for k in key)
print(f"\nmodel {config.LLM_MODEL} | {setup} | dev | {len(records)} answerable questions")
print(f"  answered {status['answered']}, refused {status['not_stated']}, invalid {status['invalid']}")
print(f"  already on an earlier sheet (skipped): {status['answered'] - sum(r['status'] == 'answered' for r in new)}")
print(f"  on the sheet: {len(sheet)} (tune {by_split['tune']}, heldout {by_split['heldout']})")
print(f"saved {sheet_path}\n      {key_path}" if sheet else "Nothing answered, so nothing was saved.")
print("\nThese answers come from a deliberately weaker setup. They are NOT results to quote.")
print("Label the sheet (yes / no in the 'correct' column) with the written rules in NOTES.md before running any judge.")
