"""LEGACY experiment on the ORIGINAL 42 questions (kept for the record; results are in NOTES.md).
Run from the project folder:  python experiments_legacy/experiments_route.py [chunk size]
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


def detect(q):
    t = norm(q)
    found = []
    if "guthrie" in t:
        found.append("sdguthrie_2025")
    if "kuala lumpur kepong" in t or re.search(r"\bklk\b", t):
        found.append("klk_2025")
    if re.search(r"\bioi\b", t):
        found.append("ioi_2025")
    return found[0] if len(found) == 1 else None   # none or several names: no filter


rows = list(csv.DictReader(open("eval/golden_set_v1_42.csv", encoding="utf-8")))
chunk_list = json.load(open(DATA_DIR / "chunks" / f"chunks_{target}.json"))
ids = [c["id"] for c in chunk_list]
comp = np.array([c["company"] for c in chunk_list])
plain_texts = [c["text"] for c in chunk_list]
head_texts = [HEADER[c["company"]] + "\n" + c["text"] for c in chunk_list]
norm_text = [norm(t) for t in plain_texts]    # evidence is always checked on the original text

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
col = chromadb.PersistentClient(path=str(DATA_DIR / "chroma")).get_collection(f"chunks_{target}")
stored = {}
for i in range(0, len(ids), 500):
    res = col.get(ids=ids[i:i + 500], include=["embeddings"])
    stored.update(zip(res["ids"], res["embeddings"]))
E_plain = np.array([stored[i] for i in ids], dtype="float32")
cache = DATA_DIR / f"emb_chunks_{target}_header_{len(ids)}.npy"
if cache.exists():
    E_head = np.load(cache)
else:
    E_head = model.encode(head_texts, normalize_embeddings=True, batch_size=64,
                          show_progress_bar=True).astype("float32")
    np.save(cache, E_head)
bm25_plain = BM25Okapi([tokens(t) for t in plain_texts])
bm25_head = BM25Okapi([tokens(t) for t in head_texts])


def topn(scores, mask=None):
    s = scores if mask is None else np.where(mask, scores, -np.inf)
    order = np.argsort(-s)[:N]
    return [int(i) for i in order if np.isfinite(s[i])]


def rrf(*lists, k=60):
    s = defaultdict(float)
    for lst in lists:
        for r, i in enumerate(lst, 1):
            s[i] += 1 / (k + r)
    return [i for i, _ in sorted(s.items(), key=lambda x: -x[1])]


def first_hit(order, row):
    ev = norm(row["evidence"])
    for r, i in enumerate(order, 1):
        if comp[i] == row["company"] and ev in norm_text[i]:
            return r
    return None


NAMES = ["hybrid", "hybrid_route", "hybrid_hdr", "hybrid_hdr_route", "dense_route", "bm25_route"]
ranks = {n: {} for n in NAMES}
wrong10 = {"hybrid": [], "hybrid_hdr": []}
wrong1 = {"hybrid": 0, "hybrid_hdr": 0}
detected = 0
for row in rows:
    q = row["question"]
    c = detect(q)
    detected += c is not None
    mask = (comp == c) if c else None
    v = model.encode([PREFIX + q], normalize_embeddings=True)[0]
    ds, dhs = E_plain @ v, E_head @ v
    ss, shs = bm25_plain.get_scores(tokens(q)), bm25_head.get_scores(tokens(q))
    lists = {
        "hybrid": rrf(topn(ds), topn(ss)),
        "hybrid_route": rrf(topn(ds, mask), topn(ss, mask)),
        "hybrid_hdr": rrf(topn(dhs), topn(shs)),
        "hybrid_hdr_route": rrf(topn(dhs, mask), topn(shs, mask)),
        "dense_route": topn(ds, mask),
        "bm25_route": topn(ss, mask),
    }
    for n in NAMES:
        ranks[n][row["id"]] = first_hit(lists[n], row)
    for n in ("hybrid", "hybrid_hdr"):
        top10 = lists[n][:10]
        wrong10[n].append(sum(comp[i] != row["company"] for i in top10) / max(len(top10), 1))
        wrong1[n] += comp[lists[n][0]] != row["company"]


def metrics(rs):
    n = len(rs)
    m = {f"R@{k}": sum(1 for r in rs if r and r <= k) / n for k in KS}
    m["MRR"] = sum(1 / r for r in rs if r) / n
    return m


H = ["R@1", "R@3", "R@5", "R@10", "MRR"]
print(f"chunk size {target} | {len(rows)} questions | strict scoring")
print(f"company detected in {detected}/{len(rows)} questions (the rest searched all companies)\n")
print(f'{"config":18}' + " ".join(f"{h:>6}" for h in H))
for n in NAMES:
    m = metrics(list(ranks[n].values()))
    print(f"{n:18}" + " ".join(f"{m[h]:6.2f}" for h in H))

print("\n=== results from the WRONG company (no filtering) ===")
for n in ("hybrid", "hybrid_hdr"):
    print(f"  {n}: {sum(wrong10[n]) / len(rows):.0%} of top-10 results; "
          f"top-1 from the wrong company on {wrong1[n]}/{len(rows)} questions")


def within(n, q, k):
    r = ranks[n][q]
    return bool(r and r <= k)


print("\n=== versus plain hybrid ===")
for n in NAMES[1:4]:
    for k in (5, 10):
        gained = [q for q in ranks[n] if within(n, q, k) and not within("hybrid", q, k)]
        lost = [q for q in ranks[n] if within("hybrid", q, k) and not within(n, q, k)]
        print(f"  {n} top-{k}: gained {gained} | lost {lost}")

print("\n=== the stubborn questions: hybrid / hybrid_route / hybrid_hdr / hybrid_hdr_route ===")
for q in ["q010", "q026", "q027", "q028", "q029", "q030"]:
    print(f"  {q}: " + " / ".join(str(ranks[n][q]) for n in NAMES[:4]))

with open(f"eval/experiments_route_{target}.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "category", "question"] + NAMES)
    for row in rows:
        w.writerow([row["id"], row["category"], row["question"]] + [ranks[n][row["id"]] for n in NAMES])
print(f"\nsaved eval/experiments_route_{target}.csv")
