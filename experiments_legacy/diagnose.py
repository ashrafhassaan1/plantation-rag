"""LEGACY experiment on the ORIGINAL 42 questions (kept for the record; results are in NOTES.md).
Run from the project folder:  python experiments_legacy/diagnose.py [chunk size]
The current evaluation is scripts/evaluate.py on the v2 golden set."""
import os
import csv, json, re, sys
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(os.environ.get("PLANTATION_DATA", "data"))
PREFIX = "Represent this sentence for searching relevant passages: "
target = sys.argv[1] if len(sys.argv) > 1 else "1200"


def norm(s):
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


rows = {r["id"]: r for r in csv.DictReader(open("eval/golden_set_v1_42.csv", encoding="utf-8"))}
page_miss = {r["id"] for r in csv.DictReader(open(f"eval/results_{target}.csv", encoding="utf-8"))
             if not r["rank"]}
chunks = {c["id"]: c for c in json.load(open(DATA_DIR / "chunks" / f"chunks_{target}.json"))}
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
col = chromadb.PersistentClient(path=str(DATA_DIR / "chroma")).get_collection(f"chunks_{target}")


def contains(cid, row):
    c = chunks[cid]
    return c["company"] == row["company"] and norm(row["evidence"]) in norm(c["text"])


strict, outs = {}, {}
for rid, row in rows.items():
    emb = model.encode([PREFIX + row["question"]], normalize_embeddings=True).tolist()
    out = col.query(query_embeddings=emb, n_results=100)
    outs[rid] = out
    strict[rid] = next((i for i, cid in enumerate(out["ids"][0], 1) if contains(cid, row)), None)

n = len(rows)
print("=== STRICT score: the chunk must contain the evidence sentence ===")
for k in (1, 3, 5, 10):
    print(f"  recall@{k}: {sum(1 for v in strict.values() if v and v <= k) / n:.2f}")
print(f"  MRR: {sum(1 / v for v in strict.values() if v) / n:.2f}")

print("\n=== details for every question missed by the page-based score ===")
for rid in sorted(page_miss):
    row = rows[rid]
    holders = [cid for cid in chunks if contains(cid, row)]
    print(f"\n{rid} | {row['question']}")
    print(f"  evidence: {row['evidence']}")
    print(f"  chunks that contain the evidence: {len(holders)}",
          [f"{chunks[h]['page_start']}-{chunks[h]['page_end']}" for h in holders][:4])
    print(f"  rank of the best such chunk (of the top 100): {strict[rid]}")
    out = outs[rid]
    for cid, dist in list(zip(out["ids"][0], out["distances"][0]))[:3]:
        c = chunks[cid]
        print(f"    top: [{dist:.3f}] p.{c['page_start']}-{c['page_end']} | "
              + c["text"][:110].replace("\n", " "))
