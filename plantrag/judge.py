"""An LLM judge for answers, and Cohen's kappa to measure how well it agrees with my labels.

The judge reads the question, the expected answer and the system's answer, applies the same written grading rules
I use (NOTES.md), and replies "yes" (correct) or "no" (wrong). It only grades answers that were given:
refusals are decided by their status, never by a judge.

The prompt below is fixed. It was written from the grading rules before any judge saw my labels, and it is not
changed to fit them. That is why agreement can be measured on every labelled row.

Two judges use the same prompt:
  main    gpt-oss-120b on Groq (free tier): a different model family from the Gemini model that writes the answers
  gemini  Gemini (the answer model's family), for comparison
Groq retired its Llama models in August 2026, so the main judge is gpt-oss. To try another Groq model, set
PLANTATION_JUDGE_MODEL in .env (list what your key can use: python scripts/list_groq_models.py).
"""
import json
import os

from dotenv import load_dotenv

from . import config
from .llm import ask_llm, gemini_call, groq_call

load_dotenv(config.ROOT / ".env", encoding="utf-8-sig")  # so PLANTATION_JUDGE_MODEL can be set in .env
JUDGES = {
    "main": {"model": os.environ.get("PLANTATION_JUDGE_MODEL", "openai/gpt-oss-120b"), "call": groq_call},
    "gemini": {"model": config.LLM_MODEL, "call": gemini_call},
}

RULES = """- yes: the answer states the same fact as the expected answer (same value or name, same unit, same company).
  A full sentence is fine. Rounding is fine if it gives the expected figure.
- no: a different value, name or unit; part of the expected answer is missing; or the answer adds a statement
  that contradicts the expected answer.
- For a comparison question, the choice and any figures given must both be right."""


def build_judge_prompt(question, expected, answer):
    return f"""You grade answers to questions about the FY2025 annual reports of three Malaysian plantation companies
(KLK, IOI and SD Guthrie). Compare the ANSWER with the EXPECTED answer, which is correct.

Grading rules:
{RULES}

Judge only against the expected answer. Do not use anything you already know about these companies.

Reply with JSON only, in exactly this shape:
{{"verdict": "yes", "reason": "one short sentence"}}
where verdict is "yes" (correct) or "no" (wrong).

QUESTION: {question}
EXPECTED: {expected}
ANSWER: {answer}"""


def parse_verdict(reply):
    """(verdict, reason). verdict is 'yes', 'no', or None when the reply is not in the requested shape."""
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        return None, ""
    try:
        data = json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        return None, ""
    if not isinstance(data, dict):
        return None, ""
    verdict = str(data.get("verdict", "")).strip().lower()
    reason = str(data.get("reason", "")).strip()
    return (verdict if verdict in ("yes", "no") else None), reason


def judge_answer(question, expected, answer, judge="main", ask=ask_llm):
    """Ask one judge about one answer. Temperature 0 and the disk cache make a re-run give the same verdicts."""
    settings = JUDGES[judge]
    reply = ask(build_judge_prompt(question, expected, answer), model=settings["model"], call=settings["call"])
    verdict, reason = parse_verdict(reply)
    return {"verdict": verdict, "reason": reason}


def confusion(human, judge):
    """Counts of (my label, judge's verdict) pairs, e.g. {('no', 'yes'): 3} = 3 answers I called wrong, the judge passed."""
    counts = {(h, j): 0 for h in ("yes", "no") for j in ("yes", "no")}
    for h, j in zip(human, judge):
        counts[(h, j)] += 1
    return counts


def cohen_kappa(human, judge):
    """Agreement between two graders, corrected for the agreement they would reach by chance.

    observed  p_o = share of answers where both give the same label
    chance    p_e = P(both say yes by chance) + P(both say no by chance)
                  = (my yes share x judge's yes share) + (my no share x judge's no share)
    kappa       = (p_o - p_e) / (1 - p_e)      1 = perfect, 0 = no better than chance

    Returns None when kappa is undefined (both graders gave a single label to everything, so p_e = 1).
    """
    if len(human) != len(judge) or not human:
        raise ValueError("need two label lists of the same, non-zero length")
    n = len(human)
    p_o = sum(h == j for h, j in zip(human, judge)) / n
    p_e = sum((human.count(label) / n) * (judge.count(label) / n) for label in ("yes", "no"))
    if p_e == 1:
        return None
    return (p_o - p_e) / (1 - p_e)
