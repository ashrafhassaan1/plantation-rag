"""LEGACY experiment on the ORIGINAL 42 questions (kept for the record; results are in NOTES.md).
Run from the project folder:  python experiments_legacy/experiments.py [chunk size]
The current evaluation is scripts/evaluate.py on the v2 golden set."""
import os
import csv, json, re, sys
from collections import defaultdict
from pathlib import Path
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(os.environ.get("PLANTATION_DATA", "data"))
PREFIX = "Represent this sentence for searching relevant passages: "
target = sys.argv[1] if len(sys.argv) > 1 else "1200"
N, KS = 100, (1, 3, 5, 10)


def norm(s):
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def tokens(s):
    return re.findall(r"[a-z0-9]+", norm(s))


rows = list(csv.DictReader(open("eval/golden_set_v1_42.csv", encoding="utf-8")))
chunk_list = json.load(open(DATA_DIR / "chunks" / f"chunks_{target}.json"))
chunks = {c["id"]: c for c in chunk_list}
ids = [c["id"] for c in chunk_list]
bm25 = BM25Okapi([tokens(c["text"]) for c in chunk_list])
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
col = chromadb.PersistentClient(path=str(DATA_DIR / "chroma")).get_collection(f"chunks_{target}")


def dense(q):
    emb = model.encode([PREFIX + q], normalize_embeddings=True).tolist()
    return col.query(query_embeddings=emb, n_results=N)["ids"][0]


def sparse(q):
    scores = bm25.get_scores(tokens(q))
    order = sorted(range(len(ids)), key=lambda i: -scores[i])[:N]
    return [ids[i] for i in order]


def rrf(*lists, k=60):
    s = defaultdict(float)
    for lst in lists:
        for r, cid in enumerate(lst, 1):
            s[cid] += 1 / (k + r)
    return [cid for cid, _ in sorted(s.items(), key=lambda x: -x[1])]


def first_hit(result, row):
    for r, cid in enumerate(result, 1):
        c = chunks[cid]
        if c["company"] == row["company"] and norm(row["evidence"]) in norm(c["text"]):
            return r
    return None


CONFIGS = {"dense": lambda q: dense(q),
           "bm25": lambda q: sparse(q),
           "hybrid": lambda q: rrf(dense(q), sparse(q))}

ranks = {name: {} for name in CONFIGS}
for row in rows:
    for name, fn in CONFIGS.items():
        ranks[name][row["id"]] = first_hit(fn(row["question"]), row)


def metrics(rs):
    n = len(rs)
    m = {f"R@{k}": sum(1 for r in rs if r and r <= k) / n for k in KS}
    m["MRR"] = sum(1 / r for r in rs if r) / n
    return m


print(f"chunk size {target} | {len(rows)} questions | strict scoring\n")
print(f'{"config":8} ' + " ".join(f"{h:>6}" for h in ["R@1", "R@3", "R@5", "R@10", "MRR"]))
for name in CONFIGS:
    m = metrics(list(ranks[name].values()))
    print(f"{name:8} " + " ".join(f"{m[h]:6.2f}" for h in ["R@1", "R@3", "R@5", "R@10", "MRR"]))

print("\n=== by category, recall@5 (dense / bm25 / hybrid) ===")
cats = defaultdict(list)
for row in rows:
    cats[row["category"]].append(row["id"])
for cat, qids in cats.items():
    vals = [sum(1 for q in qids if ranks[n][q] and ranks[n][q] <= 5) / len(qids) for n in CONFIGS]
    print(f"  {cat} ({len(qids)}): " + " / ".join(f"{v:.2f}" for v in vals))

print("\n=== questions where dense missed the top 10: rank per config ===")
for row in rows:
    if not ranks["dense"][row["id"]] or ranks["dense"][row["id"]] > 10:
        print(f'  {row["id"]} {row["question"][:55]:55} ' +
              " ".join(f"{n}={ranks[n][row['id']]}" for n in CONFIGS))

with open(f"eval/experiments_{target}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "category", "question"] + list(CONFIGS))
    for row in rows:
        w.writerow([row["id"], row["category"], row["question"]] +
                   [ranks[n][row["id"]] for n in CONFIGS])
print(f"\nsaved eval/experiments_{target}.csv")
