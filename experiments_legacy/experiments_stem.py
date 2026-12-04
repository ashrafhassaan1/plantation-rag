"""LEGACY experiment on the ORIGINAL 42 questions (kept for the record; results are in NOTES.md).
Run from the project folder:  python experiments_legacy/experiments_stem.py [chunk size]
The current evaluation is scripts/evaluate.py on the v2 golden set."""
import os
import csv, json, re, sys
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
import chromadb
from nltk.stem import PorterStemmer
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(os.environ.get("PLANTATION_DATA", "data"))
PREFIX = "Represent this sentence for searching relevant passages: "
target = sys.argv[1] if len(sys.argv) > 1 else "1200"
N, KS = 100, (1, 3, 5, 10)
STOP = set("a an the of in on at to for by with from and or is are was were be been which what "
           "who whom whose how many much does do did has have had its it their this that these "
           "those as into than roughly about".split())
stemmer = PorterStemmer()


@lru_cache(maxsize=None)
def stem(w):
    return stemmer.stem(w)


def norm(s):
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def words(s):
    return re.findall(r"[a-z0-9]+", norm(s))


TOKENIZERS = {
    "bm25": words,
    "bm25_stem": lambda s: [stem(w) for w in words(s)],
    "bm25_stem_stop": lambda s: [stem(w) for w in words(s) if w not in STOP],
}

rows = list(csv.DictReader(open("eval/golden_set_v1_42.csv", encoding="utf-8")))
chunk_list = json.load(open(DATA_DIR / "chunks" / f"chunks_{target}.json"))
chunks = {c["id"]: c for c in chunk_list}
ids = [c["id"] for c in chunk_list]
indexes = {name: BM25Okapi([tok(c["text"]) for c in chunk_list]) for name, tok in TOKENIZERS.items()}
model = SentenceTransformer("BAAI/bge-small-en-v1.5")
col = chromadb.PersistentClient(path=str(DATA_DIR / "chroma")).get_collection(f"chunks_{target}")


def dense(q):
    emb = model.encode([PREFIX + q], normalize_embeddings=True).tolist()
    return col.query(query_embeddings=emb, n_results=N)["ids"][0]


def sparse(name, q):
    scores = indexes[name].get_scores(TOKENIZERS[name](q))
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


NAMES = ["dense", "bm25", "bm25_stem", "bm25_stem_stop",
         "hybrid", "hybrid_stem", "hybrid_stem_stop"]
ranks = {n: {} for n in NAMES}
for row in rows:
    q = row["question"]
    d = dense(q)
    s = {n: sparse(n, q) for n in TOKENIZERS}
    lists = {"dense": d, "bm25": s["bm25"], "bm25_stem": s["bm25_stem"],
             "bm25_stem_stop": s["bm25_stem_stop"],
             "hybrid": rrf(d, s["bm25"]), "hybrid_stem": rrf(d, s["bm25_stem"]),
             "hybrid_stem_stop": rrf(d, s["bm25_stem_stop"])}
    for n in NAMES:
        ranks[n][row["id"]] = first_hit(lists[n], row)


def metrics(rs):
    n = len(rs)
    m = {f"R@{k}": sum(1 for r in rs if r and r <= k) / n for k in KS}
    m["MRR"] = sum(1 / r for r in rs if r) / n
    return m


H = ["R@1", "R@3", "R@5", "R@10", "MRR"]
print(f"chunk size {target} | {len(rows)} questions | strict scoring\n")
print(f'{"config":18}' + " ".join(f"{h:>6}" for h in H))
for n in NAMES:
    m = metrics(list(ranks[n].values()))
    print(f"{n:18}" + " ".join(f"{m[h]:6.2f}" for h in H))

print("\n=== recall@5 by category ===")
cats = defaultdict(list)
for row in rows:
    cats[row["category"]].append(row["id"])
print(f'{"":14}' + " ".join(f"{n[:11]:>11}" for n in NAMES))
for cat, qids in cats.items():
    vals = [sum(1 for q in qids if ranks[n][q] and ranks[n][q] <= 5) / len(qids) for n in NAMES]
    print(f"{cat[:12]:12}({len(qids):2}) " + " ".join(f"{v:11.2f}" for v in vals))

print("\n=== top-10 gained or lost versus plain hybrid ===")
def in10(n, q):
    r = ranks[n][q]
    return bool(r and r <= 10)
for n in ("hybrid_stem", "hybrid_stem_stop"):
    gained = [q for q in ranks[n] if in10(n, q) and not in10("hybrid", q)]
    lost = [q for q in ranks[n] if in10("hybrid", q) and not in10(n, q)]
    print(f"  {n}: gained {gained} | lost {lost}")

print("\n=== ranks for questions that plain hybrid missed in the top 10 ===")
for row in rows:
    if not in10("hybrid", row["id"]):
        print(f'  {row["id"]} {row["question"][:42]:42} ' +
              " ".join(f"{n}={ranks[n][row['id']]}" for n in NAMES[1:]))

with open(f"eval/experiments_stem_{target}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "category", "question"] + NAMES)
    for row in rows:
        w.writerow([row["id"], row["category"], row["question"]] + [ranks[n][row["id"]] for n in NAMES])
print(f"\nsaved eval/experiments_stem_{target}.csv")
