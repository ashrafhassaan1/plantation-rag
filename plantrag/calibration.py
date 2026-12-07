"""Build a calibration set for an answer judge: answers from a deliberately weaker setup, for a human to label blind.

Why: the main system gets most dev answers right, so its labels hold too few "no" answers to measure a judge.
Weaker retrieval (for example dense-only, top 3) shows the model worse passages, so it makes realistic mistakes.

Three rules keep the set fair:
  - dev questions only. The test split is never touched.
  - the tune / held-out split is made from the question ids alone, BEFORE any answer exists, with a fixed seed.
    (In the end the judge prompt was fixed once and never tuned, so kappa is measured on every labelled row and
    the split is only recorded in the key file. See NOTES.md, "Judge calibration".)
  - the grading sheet shows only the question, the expected answer and the answer, in shuffled order.
    Everything that could hint at the verdict (setup, status, evidence found) stays in the separate key file.

Refusals and invalid replies do not go on the sheet: refusals are decided by status, so the judge never grades them.
"""
import random
from pathlib import Path

from .answer import answer_question

SEED = 2026
TUNE_FRACTION = 0.4


def assign_splits(question_ids, tune_fraction=TUNE_FRACTION, seed=SEED):
    """{question id: 'tune' or 'heldout'}. Depends only on the ids and the seed, never on answers or labels.

    Splitting by question (not by answer) means that if a second weak setup is added later,
    two answers to the same question still land on the same side.
    """
    ids = sorted(set(question_ids))
    random.Random(seed).shuffle(ids)
    n_tune = round(len(ids) * tune_fraction)
    return {q: ("tune" if n < n_tune else "heldout") for n, q in enumerate(ids)}


def answer_all(rows, retriever, *, k, setup, ask=None):
    """Answer every row in the weak setup. Returns one key record per question (refusals included, for counting)."""
    kwargs = {"k": k} if ask is None else {"k": k, "ask": ask}
    records = []
    for row in rows:
        result = answer_question(row["question"], retriever, **kwargs)
        records.append({
            "question_id": row["id"], "setup": setup, "category": row["category"],
            "question": row["question"], "expected": row["answer"],
            "status": result["status"], "answer": result["answer"],
            "citations": "; ".join(f'{c["company"]} p.{c["page"]}' for c in result["citations"]),
        })
    return records


def drop_seen(records, seen):
    """Leave out answers already on an earlier sheet: same question and exactly the same answer text.

    Different weak setups often give the same answer. Labelling it twice wastes time and would count it twice
    in the agreement score. `seen` is a set of (question id, answer) pairs from the earlier key files.
    """
    return [r for r in records if (r["question_id"], r["answer"]) not in seen]


def make_sheet_and_key(records, splits, seed=SEED):
    """(sheet rows, key rows). Only answered records get a cal_id; the order is shuffled so it hints at nothing."""
    answered = [r for r in records if r["status"] == "answered"]
    random.Random(seed).shuffle(answered)
    sheet, key = [], []
    for n, r in enumerate(answered, 1):
        cal_id = f"C{n:03}"
        sheet.append({"cal_id": cal_id, "question": r["question"], "expected": r["expected"],
                      "answer": r["answer"], "correct": ""})
        key.append({"cal_id": cal_id, "split": splits[r["question_id"]], **r})
    return sheet, key


def load_labelled(folder):
    """Every labelled answer from all <setup>_sheet.csv files in `folder`, joined with its key file.

    Returns (rows, unlabelled count). Each row: setup, cal_id, question, expected, answer, label ('yes' or 'no').
    Only cal_id and correct are read from the sheet (it may have been saved with just those two columns);
    the question, expected answer and answer come from the key file.
    Backup copies (names containing 'backup') are ignored.
    """
    from .answer_eval import read_csv

    rows, unlabelled = [], 0
    for sheet_path in sorted(Path(folder).glob("*_sheet.csv")):
        if "backup" in sheet_path.name:
            continue
        setup = sheet_path.name[: -len("_sheet.csv")]
        key = {k["cal_id"]: k for k in read_csv(sheet_path.with_name(f"{setup}_key.csv"))}
        for s in read_csv(sheet_path):
            label = s["correct"].strip().lower()
            if label not in ("yes", "no"):
                unlabelled += 1
                continue
            k = key[s["cal_id"]]
            rows.append({"setup": setup, "cal_id": s["cal_id"], "question_id": k["question_id"],
                         "question": k["question"], "expected": k["expected"], "answer": k["answer"],
                         "label": label})
    return rows, unlabelled
