"""Build a calibration set for an answer judge: answers from a deliberately weaker setup, for a human to label blind.

Why: the main system gets most dev answers right, so its labels hold too few "no" answers to measure a judge.
Weaker retrieval (for example dense-only, top 3) shows the model worse passages, so it makes realistic mistakes.

Three rules keep the set fair:
  - dev questions only. The test split is never touched.
  - the tune / held-out split is made from the question ids alone, BEFORE any answer exists, with a fixed seed.
    The judge prompt may be tuned on "tune" rows; agreement (kappa) is measured once on "heldout" rows.
  - the grading sheet shows only the question, the expected answer and the answer, in shuffled order.
    Everything that could hint at the verdict (setup, status, evidence found) stays in the separate key file.

Refusals and invalid replies do not go on the sheet: refusals are decided by status, so the judge never grades them.
"""
import random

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
