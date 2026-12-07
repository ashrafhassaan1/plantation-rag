"""Split a comparison question into one single-company question per company.

Why: a question like "Which reported higher revenue, KLK or IOI?" is worded as a comparison, but the reports
state each fact on its own ("Revenue RM11.33 billion"). Searching with the comparison wording ranks those fact
sentences badly, even inside each company's own chunks (see NOTES.md, "Per-company search").
So the question is rewritten as "What revenue did KLK report for its latest financial year?" and
"What revenue did IOI report ...?", each one is searched only in that company's chunks, and the answer is
written from all the passages together.

Code decides WHEN to split (the question names two or more companies). The model only writes the sub-questions.
If its reply cannot be used, each company is searched with the original question instead (the old per-company search).
"""
import json

from .answer import parse_reply
from .retrieval import companies_named

NAMES = {"klk_2025": "KLK", "ioi_2025": "IOI", "sdguthrie_2025": "SD Guthrie"}


def build_plan_prompt(question, companies):
    listed = "\n".join(f"- {c}: {NAMES[c]}" for c in companies)
    example = json.dumps({"sub_questions": [{"company": c, "question": "..."} for c in companies]})
    return f"""You prepare searches over the FY2025 annual reports of Malaysian plantation companies.

The question below is about several companies. Rewrite it as exactly one question per company listed:
{listed}

Rules:
- Each question asks for the fact about ONE company only, and names that company.
- Ask for the fact itself (a figure, a name, a list). Do not compare and do not use words such as
  "higher", "more", "which" or "both".
- Keep the units, years and terms of the original question.
- Do not answer the question.

Reply with JSON only, in exactly this shape:
{example}

QUESTION: {question}"""


def parse_plan(reply, companies):
    """[(company, sub-question)] in the order of `companies`, or None if the reply is unusable.
    Usable means: readable JSON, and exactly one non-empty question for each company named, no others."""
    data = parse_reply(reply)
    items = data.get("sub_questions") if data else None
    if not isinstance(items, list):
        return None
    found = {}
    for item in items:
        if not isinstance(item, dict):
            return None
        company, text = item.get("company"), item.get("question")
        if company not in companies or company in found or not isinstance(text, str) or not text.strip():
            return None
        found[company] = text.strip()
    if set(found) != set(companies):
        return None
    return [(c, found[c]) for c in companies]


def plan_question(question, ask):
    """(plan, how): how is 'none' (one company or none named: do not split), 'model' or 'fallback'."""
    companies = companies_named(question)
    if len(companies) < 2:
        return None, "none"
    plan = parse_plan(ask(build_plan_prompt(question, companies)), companies)
    if plan is None:
        return [(c, question) for c in companies], "fallback"
    return plan, "model"


def passages_for_plan(plan, retriever, k):
    """Search each sub-question in its own company's chunks and take an equal share of the k passages from each.
    Two companies get 5 each (10 in all, as now); three get 4 each (12), so no company is squeezed out."""
    share = -(-k // len(plan))            # k / companies, rounded up
    picked = []
    for company, sub_question in plan:
        for i in retriever.search_company(sub_question, company)[:share]:
            if i not in picked:
                picked.append(i)
    return picked
