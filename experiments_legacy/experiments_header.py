"""LEGACY experiment on the ORIGINAL 42 questions (kept for the record; results are in NOTES.md).
Run from the project folder:  python experiments_legacy/experiments_header.py [chunk size]
The current evaluation is scripts/evaluate.py on the v2 golden set."""
import os
import csv, json, re, sys
from collections import defaultdict
from pathlib import Path
import chromadb
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

DATA_DIR = Path(os.environ.get("PLANTATION_DATA", "data"))
PREFIX = "Represent this sentence for searching relevant passages: "
target = sys.argv[1] if len(sys.argv) > 1 else "1200"
N, KS = 100, (1, 3, 5, 10)
HEADER = {
    "klk_2025": "Kuala Lumpur Kepong Berhad (KLK) Annual Report 2025",
    "ioi_2025": "IOI Corporation Berhad (IOI) Annual Report 2025",
    "sdguthrie_2025": "SD Guthrie (Guthrie) Annual Report 2025",
}


def norm(s):
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def tokens(s):
    return re.findall(r"[a-z0-9]+", norm(s))


rows = list(csv.DictReader(open("eval/golden_set_v1_42.csv", encoding="utf-8")))
chunk_list = json.load(open(DATA_DIR / "chunks" / f"chunks_{target}.json"))
ids = [c["id"] for c in chunk_list]
plain_texts = [c["text"] for c in chunk_list]
head_texts = [HEADER[c["company"]] + "\n" + c["text"] for c in chunk_list]
norm_evidence_text = [norm(t) for t in plain_texts]   # evidence is always checked on the ORIGINAL text

model = SentenceTransformer("BAAI/bge-small-en-v1.5")

# plain embeddings: reuse the ones already stored in Chroma
col = chromadb.PersistentClient(path=str(DATA_DIR / "chroma")).get_collection(f"chunks_{target}")
stored = {}
for i in range(0, len(ids), 500):
    res = col.get(ids=ids[i:i + 500], include=["embeddings"])
    stored.update(zip(res["ids"], res["embeddings"]))
E_plain = np.array([stored[i] for i in ids], dtype="float32")

# headed embeddings: computed once, then cached on Drive (delete the file if you re-chunk)
cache = DATA_DIR / f"emb_chunks_{target}_header_{len(ids)}.npy"
if cache.exists():
    E_head = np.load(cache)
else:
    E_head = model.encode(head_texts, normalize_embeddings=True, batch_size=64,
                          show_progress_bar=True).astype("float32")
    np.save(cache, E_head)

bm25_plain = BM25Okapi([tokens(t) for t in plain_texts])
bm25_head = BM25Okapi([tokens(t) for t in head_texts])


def dense(E, q):
    v = model.encode([PREFIX + q], normalize_embeddings=True)[0]
    return list(np.argsort(-(E @ v))[:N])


def sparse(bm, q):
    return list(np.argsort(-bm.get_scores(tokens(q)))[:N])


def rrf(*lists, k=60):
    s = defaultdict(float)
    for lst in lists:
        for r, i in enumerate(lst, 1):
            s[i] += 1 / (k + r)
    return [i for i, _ in sorted(s.items(), key=lambda x: -x[1])]


def first_hit(order, row):
    ev = norm(row["evidence"])
    for r, i in enumerate(order, 1):
        if chunk_list[i]["company"] == row["company"] and ev in norm_evidence_text[i]:
            return r
    return None


NAMES = ["dense", "bm25", "hybrid", "dense_hdr", "bm25_hdr", "hybrid_hdr"]
ranks = {n: {} for n in NAMES}
for row in rows:
    q = row["question"]
    d, s = dense(E_plain, q), sparse(bm25_plain, q)
    dh, sh = dense(E_head, q), sparse(bm25_head, q)
    lists = {"dense": d, "bm25": s, "hybrid": rrf(d, s),
             "dense_hdr": dh, "bm25_hdr": sh, "hybrid_hdr": rrf(dh, sh)}
    for n in NAMES:
        ranks[n][row["id"]] = first_hit(lists[n], row)


def metrics(rs):
    n = len(rs)
    m = {f"R@{k}": sum(1 for r in rs if r and r <= k) / n for k in KS}
    m["MRR"] = sum(1 / r for r in rs if r) / n
    return m


H = ["R@1", "R@3", "R@5", "R@10", "MRR"]
print(f"chunk size {target} | {len(rows)} questions | strict scoring | header added to searchable text\n")
print(f'{"config":12}' + " ".join(f"{h:>6}" for h in H))
for n in NAMES:
    m = metrics(list(ranks[n].values()))
    print(f"{n:12}" + " ".join(f"{m[h]:6.2f}" for h in H))
print("(sanity check: dense and hybrid should be close to the earlier 0.26/.55/.62/.76/.43 and 0.36/.67/.71/.86/.52)")

print("\n=== recall@5 by category ===")
cats = defaultdict(list)
for row in rows:
    cats[row["category"]].append(row["id"])
print(f'{"":16}' + " ".join(f"{n:>10}" for n in NAMES))
for cat, qids in cats.items():
    vals = [sum(1 for q in qids if ranks[n][q] and ranks[n][q] <= 5) / len(qids) for n in NAMES]
    print(f"{cat[:12]:12}({len(qids):2}) " + " ".join(f"{v:10.2f}" for v in vals))


def within(n, q, k):
    r = ranks[n][q]
    return bool(r and r <= k)


print("\n=== hybrid_hdr versus plain hybrid ===")
for k in (5, 10):
    gained = [q for q in ranks["hybrid"] if within("hybrid_hdr", q, k) and not within("hybrid", q, k)]
    lost = [q for q in ranks["hybrid"] if within("hybrid", q, k) and not within("hybrid_hdr", q, k)]
    print(f"  top-{k}: gained {gained} | lost {lost}")

print("\n=== the stubborn questions: rank in hybrid / hybrid_hdr ===")
for q in ["q010", "q026", "q027", "q028", "q029", "q030"]:
    print(f"  {q}: {ranks['hybrid'][q]} / {ranks['hybrid_hdr'][q]}")

with open(f"eval/experiments_header_{target}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "category", "question"] + NAMES)
    for row in rows:
        w.writerow([row["id"], row["category"], row["question"]] + [ranks[n][row["id"]] for n in NAMES])
print(f"\nsaved eval/experiments_header_{target}.csv")
