"""LEGACY experiment on the ORIGINAL 42 questions (kept for the record; results are in NOTES.md).
Run from the project folder:  python experiments_legacy/experiments_rerank.py [chunk size]
The current evaluation is scripts/evaluate.py on the v2 golden set."""
import os
import csv, json, re, sys, time
from collections import defaultdict
from pathlib import Path
import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

DATA_DIR = Path(os.environ.get("PLANTATION_DATA", "data"))
PREFIX = "Represent this sentence for searching relevant passages: "
target = sys.argv[1] if len(sys.argv) > 1 else "1200"
RERANKER = "cross-encoder/ms-marco-MiniLM-L-6-v2"
N, KS, POOLS = 100, (1, 3, 5, 10), (30, 50)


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
reranker = CrossEncoder(RERANKER, max_length=512)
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


NAMES = ["dense", "hybrid"] + [f"rerank_{p}" for p in POOLS]
ranks = {n: {} for n in NAMES}
times = defaultdict(list)
for row in rows:
    q = row["question"]
    d = dense(q)
    h = rrf(d, sparse(q))
    ranks["dense"][row["id"]] = first_hit(d, row)
    ranks["hybrid"][row["id"]] = first_hit(h, row)
    for p in POOLS:
        pool = h[:p]
        t0 = time.perf_counter()
        scores = reranker.predict([(q, chunks[cid]["text"]) for cid in pool], show_progress_bar=False)
        times[p].append((time.perf_counter() - t0) * 1000)
        order = [cid for cid, _ in sorted(zip(pool, scores), key=lambda x: -x[1])]
        ranks[f"rerank_{p}"][row["id"]] = first_hit(order, row)


def metrics(rs):
    n = len(rs)
    m = {f"R@{k}": sum(1 for r in rs if r and r <= k) / n for k in KS}
    m["MRR"] = sum(1 / r for r in rs if r) / n
    return m


H = ["R@1", "R@3", "R@5", "R@10", "MRR"]
print(f"chunk size {target} | {len(rows)} questions | strict scoring | reranker {RERANKER}\n")
print(f'{"config":12}' + " ".join(f"{h:>6}" for h in H))
for n in NAMES:
    m = metrics(list(ranks[n].values()))
    print(f"{n:12}" + " ".join(f"{m[h]:6.2f}" for h in H))

print("\n=== pool ceiling: evidence inside the hybrid top-K at all ===")
for p in POOLS:
    got = sum(1 for r in ranks["hybrid"].values() if r and r <= p)
    print(f"  top {p}: {got}/{len(rows)} questions = {got / len(rows):.2f}")

print("\n=== recall@5 by category ===")
cats = defaultdict(list)
for row in rows:
    cats[row["category"]].append(row["id"])
print(f'{"":16}' + " ".join(f"{n:>11}" for n in NAMES))
for cat, qids in cats.items():
    vals = [sum(1 for q in qids if ranks[n][q] and ranks[n][q] <= 5) / len(qids) for n in NAMES]
    print(f"{cat[:12]:12}({len(qids):2}) " + " ".join(f"{v:11.2f}" for v in vals))


def within(n, q, k):
    r = ranks[n][q]
    return bool(r and r <= k)


print("\n=== versus plain hybrid ===")
for n in NAMES[2:]:
    for k in (5, 10):
        gained = [q for q in ranks[n] if within(n, q, k) and not within("hybrid", q, k)]
        lost = [q for q in ranks[n] if within("hybrid", q, k) and not within(n, q, k)]
        print(f"  {n} top-{k}: gained {gained} | lost {lost}")

print("\n=== reranking time per question (CPU) ===")
for p in POOLS:
    ts = sorted(times[p])
    print(f"  pool {p}: median {ts[len(ts) // 2]:.0f} ms, max {ts[-1]:.0f} ms")

with open(f"eval/experiments_rerank_{target}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "category", "question"] + NAMES)
    for row in rows:
        w.writerow([row["id"], row["category"], row["question"]] + [ranks[n][row["id"]] for n in NAMES])
print(f"\nsaved eval/experiments_rerank_{target}.csv")
