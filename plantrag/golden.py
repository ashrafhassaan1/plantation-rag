"""Check the golden set against the cleaned report text (so a wrong golden row cannot silently hurt the numbers)."""
import json
from collections import Counter

from . import config
from .scoring import ABSENT, EVIDENCE, load_golden
from .textutil import norm


def load_pages(clean_dir=None):
    pages, whole = {}, {}
    for f in (clean_dir or config.CLEAN).glob("*.json"):
        recs = json.load(open(f, encoding="utf-8"))
        whole[f.stem] = [norm(r["text"]) for r in recs]
        for r in recs:
            if r["printed_page"]:
                pages[(f.stem, r["printed_page"])] = norm(r["text"])
    return pages, whole


def validate(rows, pages, whole):
    """Returns (problems, repeated). problems = {row id: [messages]}; repeated = rows whose evidence is on >4 pages."""
    problems, repeated, seen = {}, [], set()
    for row in rows:
        msgs = []
        if row["id"] in seen:
            msgs.append("duplicate id")
        seen.add(row["id"])
        if row["split"] not in ("dev", "test"):
            msgs.append(f"bad split {row['split']!r}")
        if row["answerable"] not in ("yes", "no"):
            msgs.append(f"bad answerable {row['answerable']!r}")
        if row["answerable"] == "yes":
            for item in row["evidence"].split(" || "):
                m = EVIDENCE.match(item)
                if not m:
                    msgs.append(f"cannot parse evidence: {item[:50]}")
                    continue
                c, p, t = m["c"], int(m["p"]), norm(m["t"])
                if t not in pages.get((c, p), ""):
                    msgs.append(f"not on {c} p.{p}: {m['t'][:60]}")
                elif sum(1 for (cc, _), txt in pages.items() if cc == c and t in txt) > 4:
                    repeated.append(row["id"])
        else:
            m = ABSENT.match(row["evidence"])
            if not m:
                msgs.append("unanswerable row needs ABSENT[company]: term")
            elif any(m["t"].lower() in p for p in whole.get(m["c"], [])):
                msgs.append(f"term {m['t']!r} DOES appear in {m['c']}, so the question may be answerable")
        if msgs:
            problems[row["id"]] = msgs
    return problems, repeated


def summary(rows):
    return {"split": dict(Counter(r["split"] for r in rows)), "category": dict(Counter(r["category"] for r in rows)),
            "reviewed": dict(Counter(r["reviewed"] for r in rows))}
