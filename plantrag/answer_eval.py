"""Measure answers on the golden set: correctness, citations and refusals.

Correctness is decided cautiously:
  - code says "correct" only when the answer equals the expected one after harmless spelling differences;
  - every other answer waits for a human label (yes / no). Code never marks an answer wrong by its wording.
Refused and invalid replies to answerable questions count as not correct.
"""
import csv
import re
from pathlib import Path

from .answer import answer_question
from .scoring import evidence_items
from .textutil import norm


def simplify(text):
    """'355,828 hectares.' and '355828 ha' become the same string."""
    s = norm(text).rstrip(".")
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)          # thousands commas
    s = re.sub(r"\bhectares?\b", "ha", s)
    return re.sub(r"\s*\bper ?cent\b", "%", s)


def has_evidence(chunks, row):
    """(any, all): do these chunks contain the golden evidence sentences, from the right company?"""
    found = [any(c["company"] == company and norm(sentence) in norm(c["text"]) for c in chunks)
             for company, _, sentence in evidence_items(row)]
    return any(found), all(found)


def numbers(text):
    return [n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*\.?\d*", text)]


def number_on_cited_page(answer, citations, pages):
    """'yes' if any number in the answer is printed on any cited page, 'no' if not, '' if it has no number.

    A loose automatic check: it can say yes by coincidence, and it says nothing about answers without numbers.
    `pages` is {(company, printed page): page text}.
    """
    wanted = numbers(answer)
    if not wanted:
        return ""
    text = " ".join(pages.get((c["company"], c["page"]), "") for c in citations).replace(",", "")
    return yes_no(any(n in text for n in wanted))


def evaluate_row(row, retriever, pages=None, **kwargs):
    result = answer_question(row["question"], retriever, **kwargs)
    by_id = {c["id"]: c for c in retriever.chunks}
    record = {
        "id": row["id"], "category": row["category"], "answerable": row["answerable"],
        "question": row["question"], "expected": row["answer"],
        "status": result["status"], "answer": result["answer"],
        "citations": "; ".join(f'{c["company"]} p.{c["page"]}' for c in result["citations"]),
        "evidence_retrieved": "", "evidence_retrieved_all": "", "evidence_cited_any": "", "evidence_cited_all": "",
        "problems": "; ".join(result["problems"]),
        "number_on_cited_page": "",
        "sub_questions": "",
    }
    if result.get("sub_questions"):
        sub = result["sub_questions"]
        record["sub_questions"] = f'[{sub["how"]}] ' + " | ".join(q for _, q in sub["plan"])
    if pages is not None and result["status"] == "answered":
        record["number_on_cited_page"] = number_on_cited_page(result["answer"], result["citations"], pages)
    if row["answerable"] == "yes":
        cited = [by_id[c["chunk_id"]] for c in result["citations"]]
        any_sent, all_sent = has_evidence([by_id[i] for i in result["retrieved"]], row)
        record["evidence_retrieved"], record["evidence_retrieved_all"] = yes_no(any_sent), yes_no(all_sent)
        if result["status"] == "answered":
            any_, all_ = has_evidence(cited, row)
            record["evidence_cited_any"], record["evidence_cited_all"] = yes_no(any_), yes_no(all_)
    return record


def yes_no(flag):
    return "yes" if flag else "no"


def verdict(record, labels):
    """For an answerable question: 'correct', 'wrong' or 'pending' (waiting for a human)."""
    if record["status"] != "answered":
        return "wrong"
    if simplify(record["answer"]) == simplify(record["expected"]):
        return "correct"
    label = labels.get((record["id"], record["answer"]))
    return {"yes": "correct", "no": "wrong", None: "pending"}[label]


def to_grade(records):
    """The answers a person (or a judge) must grade: answerable question, an answer was given, and it is not
    an exact match. Refusals and invalid replies are decided by their status, so they are never graded."""
    return [r for r in records if r["answerable"] == "yes" and r["status"] == "answered"
            and simplify(r["answer"]) != simplify(r["expected"])]


def summarise(records, labels):
    yes = [r for r in records if r["answerable"] == "yes"]
    no = [r for r in records if r["answerable"] == "no"]
    verdicts = [verdict(r, labels) for r in yes]
    answered = [r for r in yes if r["status"] == "answered"]
    claimed = [r for r in records if r["status"] in ("answered", "invalid")]
    return {
        "answerable": len(yes),
        "correct": verdicts.count("correct"),
        "wrong": verdicts.count("wrong"),
        "pending": verdicts.count("pending"),
        "wrongly_refused": sum(r["status"] == "not_stated" for r in yes),
        "evidence_retrieved": sum(r["evidence_retrieved"] == "yes" for r in yes),
        "answered": len(answered),
        "evidence_cited_any": sum(r["evidence_cited_any"] == "yes" for r in answered),
        "evidence_cited_all": sum(r["evidence_cited_all"] == "yes" for r in answered),
        "replies_with_an_answer": len(claimed),
        "passed_citation_check": sum(r["status"] == "answered" for r in claimed),
        "unanswerable": len(no),
        "correctly_refused": sum(r["status"] == "not_stated" for r in no),
        "unanswerable_answered": sum(r["status"] == "answered" for r in no),
        "invalid": sum(r["status"] == "invalid" for r in records),
        "with_number": sum(r.get("number_on_cited_page", "") != "" for r in records),
        "number_on_cited_page": sum(r.get("number_on_cited_page") == "yes" for r in records),
    }


def report(s, split="dev"):
    lines = [
        f'Answerable questions: {s["answerable"]}',
        f'  correct                          {s["correct"]}',
        f'  wrong (including refused/invalid){s["wrong"]:>3}',
        f'  waiting for your label           {s["pending"]}',
        f'  wrongly refused                  {s["wrongly_refused"]}',
        f'  evidence was in the 10 passages  {s["evidence_retrieved"]}',
        f'Answers shown for them: {s["answered"]}',
        f'  cited at least one evidence sentence  {s["evidence_cited_any"]}',
        f'  cited every evidence sentence         {s["evidence_cited_all"]}',
        f'Replies that gave an answer and passed the format and citation check: '
        f'{s["passed_citation_check"]} of {s["replies_with_an_answer"]}',
        f'Unanswerable questions: {s["unanswerable"]}',
        f'  correctly refused                {s["correctly_refused"]}',
        f'  answered anyway                  {s["unanswerable_answered"]}',
        f'Invalid replies (all questions): {s["invalid"]}',
        f'Answers with a number found on a cited page: {s["number_on_cited_page"]} of {s["with_number"]}',
    ]
    if s["pending"]:
        lines.append("\nThe correct count is NOT final yet. Run: python scripts/grade_answers.py --split " + split)
    return "\n".join(lines)


def read_csv(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def write_csv(path, records):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:  # utf-8-sig so Excel shows names correctly
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)


def load_labels(path):
    """{(question id, answer text): 'yes' or 'no'}. A label only applies to the exact answer you judged."""
    return {(r["id"], r["answer"]): r["correct"] for r in read_csv(path)}


def labels_for(eval_dir, split):
    """(labels to judge by, labels of this split only). A decomposed dev run also uses my dev labels: a label belongs
    to one exact answer text, so an answer that did not change keeps its label and only new answers need one."""
    own = load_labels(Path(eval_dir) / f"answer_labels_{split}.csv")
    labels = load_labels(Path(eval_dir) / "answer_labels_dev.csv") if split == "dev_decomposed" else {}
    labels.update(own)
    return labels, own


def save_labels(path, labels):
    write_csv(path, [{"id": i, "answer": a, "correct": v} for (i, a), v in sorted(labels.items())])
