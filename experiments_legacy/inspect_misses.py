"""LEGACY experiment on the ORIGINAL 42 questions (kept for the record; results are in NOTES.md).
Run from the project folder:  python experiments_legacy/inspect_misses.py [chunk size]
The current evaluation is scripts/evaluate.py on the v2 golden set."""
import os
import csv, json, re
from pathlib import Path

DATA_DIR = Path(os.environ.get("PLANTATION_DATA", "data"))


def norm(s):
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


NAMES = {"klk_2025": ["klk", "kuala lumpur kepong"], "ioi_2025": ["ioi"],
         "sdguthrie_2025": ["sd guthrie", "guthrie"]}
chunks = json.load(open(DATA_DIR / "chunks" / "chunks_1200.json"))
rows = {r["id"]: r for r in csv.DictReader(open("eval/golden_set_v1_42.csv", encoding="utf-8"))}

for qid in ["q010", "q026", "q027", "q028", "q030"]:
    row = rows[qid]
    print("=" * 70)
    print(qid, "|", row["question"])
    print("evidence:", row["evidence"])
    for c in chunks:
        if c["company"] == row["company"] and norm(row["evidence"]) in norm(c["text"]):
            t = norm(c["text"])
            found = [n for n in NAMES[c["company"]] if n in t]
            print(f"\n  chunk {c['id']} | p.{c['page_start']}-{c['page_end']} | {len(c['text'])} characters")
            print(f"  company name inside the chunk text: {found if found else 'NO'}")
            print("  starts:", c["text"][:450].replace("\n", " | "))
