"""Check the golden set against the cleaned text.   python scripts/validate_golden.py   (exit code 1 if any row fails)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plantrag import config
from plantrag.golden import load_pages, summary, validate
from plantrag.scoring import load_golden

rows = load_golden(split="all", answerable_only=False)
pages, whole = load_pages()
problems, repeated = validate(rows, pages, whole)
for r in rows:
    msgs = problems.get(r["id"])
    print("OK     " if not msgs else "PROBLEM", r["id"], r["split"], r["category"], "|", r["question"][:55], *(["<-"] + msgs if msgs else []))
print(f"\n{len(rows) - len(problems)}/{len(rows)} rows verified")
if repeated:
    print("easy rows (evidence sentence found on more than 4 pages):", sorted(set(repeated)))
for k, v in summary(rows).items():
    print(f"{k}: {v}")
sys.exit(1 if problems else 0)
