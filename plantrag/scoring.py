"""Strict retrieval scoring.

A chunk counts as a hit for an evidence item only if it is from that item's company AND contains the
evidence sentence. (Page-only scoring was too generous: a chunk can be on the right page and still not
contain the fact.) Questions with several evidence items are scored two ways:
  ANY = the first evidence item found      ALL = every item found (the rank of the last one found)
"""
import csv
import re
from collections import defaultdict

from . import config
from .textutil import norm

EVIDENCE = re.compile(r"^(?P<c>\w+) p\.(?P<p>\d+): (?P<t>.+)$")
ABSENT = re.compile(r"^ABSENT\[(?P<c>\w+)\]: (?P<t>.+)$")
H = ["R@1", "R@3", "R@5", "R@10", "MRR"]


def load_golden(path=None, split="dev", answerable_only=True):
    rows = list(csv.DictReader(open(path or config.GOLDEN, encoding="utf-8")))
    if answerable_only:
        rows = [r for r in rows if r["answerable"] == "yes"]
    if split != "all":
        rows = [r for r in rows if r["split"] == split]
    return rows


def evidence_items(row):
    items = []
    for item in row["evidence"].split(" || "):
        m = EVIDENCE.match(item)
        if not m:
            raise ValueError(f"cannot parse evidence {item!r} in {row['id']}")
        items.append((m["c"], int(m["p"]), m["t"]))
    return items


def best_rank(order, chunks, norm_texts, company, phrase):
    for r, i in enumerate(order, 1):
        if chunks[i]["company"] == company and phrase in norm_texts[i]:
            return r
    return None


def score_rows(rows, retriever, per_company=False):
    chunks = retriever.chunks
    norm_texts = [norm(c["text"]) for c in chunks]
    results = []
    for row in rows:
        order = retriever.search(row["question"], per_company=per_company)
        per_item = [best_rank(order, chunks, norm_texts, c, norm(t)) for c, _, t in evidence_items(row)]
        found = [r for r in per_item if r]
        results.append({
            "id": row["id"], "split": row["split"], "category": row["category"], "n_evidence": len(per_item),
            "rank_any": min(found) if found else None,
            "rank_all": max(per_item) if all(per_item) else None,
            "question": row["question"],
        })
    return results


def summarise(rs, key="rank_any"):
    n = max(len(rs), 1)
    out = {f"R@{k}": sum(1 for r in rs if r[key] and r[key] <= k) / n for k in config.KS}
    out["MRR"] = sum(1 / r[key] for r in rs if r[key]) / n
    return out


def by_category(results, key="rank_any"):
    groups = defaultdict(list)
    for r in results:
        groups[r["category"]].append(r)
    return {cat: (len(rs), summarise(rs, key)) for cat, rs in sorted(groups.items())}
