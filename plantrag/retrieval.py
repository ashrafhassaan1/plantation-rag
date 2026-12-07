"""Retrieval: BM25, dense (bge-small) and hybrid (reciprocal rank fusion), plus per-company search.

Retriever.search(question) returns chunk indices, best first.
"""
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

from . import config
from .textutil import norm, tokens


def rrf(*lists, k=60):
    """Reciprocal rank fusion: a chunk's score is the sum of 1/(k+rank) over every list it appears in."""
    s = defaultdict(float)
    for lst in lists:
        for r, i in enumerate(lst, 1):
            s[i] += 1 / (k + r)
    return [i for i, _ in sorted(s.items(), key=lambda x: -x[1])]


def companies_named(question: str) -> list:
    """Which companies does the question name? 'the three companies' means all of them."""
    q = norm(question)
    if "three companies" in q:
        return list(config.ALIASES)
    return [c for c, names in config.ALIASES.items()
            if any(re.search(r"\b" + re.escape(n) + r"\b", q) for n in names)]


def interleave(lists):
    """[[a1,a2],[b1,b2]] -> [a1,b1,a2,b2]  (so the top k holds results from every list)"""
    out = []
    for rank in range(max((len(l) for l in lists), default=0)):
        out += [l[rank] for l in lists if rank < len(l)]
    return out


def load_embeddings(chunks, size=1200):
    """Chunk embeddings in chunk order. Uses the saved .npy; falls back to reading them out of Chroma."""
    npy = config.DATA / f"embeddings_{size}_{len(chunks)}.npy"
    if npy.exists():
        return np.load(npy)
    import chromadb
    col = chromadb.PersistentClient(path=str(config.CHROMA)).get_collection(f"chunks_{size}")
    ids = [c["id"] for c in chunks]
    stored = {}
    for i in range(0, len(ids), 500):
        res = col.get(ids=ids[i:i + 500], include=["embeddings"])
        stored.update(zip(res["ids"], res["embeddings"]))
    E = np.array([stored[i] for i in ids], dtype="float32")
    np.save(npy, E)
    return E


def bm25_text(chunk, labels=False):
    """The text BM25 indexes: the chunk text, with its company and section label in front if labels=True.
    Only the search index sees the label; scoring and the answer prompt use the original text."""
    if not labels:
        return chunk["text"]
    from .sections import chunk_label
    return chunk_label(chunk) + "\n" + chunk["text"]


class Retriever:
    def __init__(self, chunks, mode="hybrid", size=1200, embeddings=None, model=None, labels=False):
        assert mode in ("bm25", "dense", "hybrid")
        self.chunks, self.mode, self.labels = chunks, mode, labels
        self.company = [c["company"] for c in chunks]
        self.bm25 = self.E = self.model = None
        if mode in ("bm25", "hybrid"):
            from rank_bm25 import BM25Okapi
            self.bm25 = BM25Okapi([tokens(bm25_text(c, labels)) for c in chunks])
        if mode in ("dense", "hybrid"):
            self.E = embeddings if embeddings is not None else load_embeddings(chunks, size)
            self.model = model
            if self.model is None:
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(config.EMBED_MODEL)

    def _global(self, q, n):
        d = s = None
        if self.E is not None:
            v = self.model.encode([config.QUERY_PREFIX + q], normalize_embeddings=True)[0]
            d = [int(i) for i in np.argsort(-(self.E @ v))[:n]]
        if self.bm25 is not None:
            s = [int(i) for i in np.argsort(-self.bm25.get_scores(tokens(q)))[:n]]
        return {"dense": d, "bm25": s, "hybrid": rrf(d, s) if d and s else None}[self.mode]

    def search_company(self, q, company, n=config.POOL):
        """The best chunks of ONE company for q: rank every chunk, then keep only that company's."""
        return [i for i in self._global(q, len(self.chunks)) if self.company[i] == company][:n]

    def search(self, q, per_company=False, n=config.POOL):
        named = companies_named(q) if per_company else []
        if len(named) < 2:
            return self._global(q, n)
        pool = self._global(q, 400)          # a deeper pool so every company has results in it
        return interleave([[i for i in pool if self.company[i] == c] for c in named])
