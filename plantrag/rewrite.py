"""Rewrite a question into the wording an annual report uses, then search with both versions.

Why: questions are written in everyday words, but many facts sit on list and table pages that use formal
labels instead. "Which firm audits IOI?" asks for an "auditor", while the page says "AUDITORS BDO PLT";
"Who chairs the committee?" meets "(Chairman)" on the page. BM25 only matches identical words, and those pages
have almost no sentences for the embedding model to work with (see NOTES.md, section 14).

The model writes one search query in report wording. The question itself is never replaced: the original and the
rewritten query are each searched with the normal hybrid search, and the two rankings are fused with RRF. If the
model's reply cannot be used, the original ranking is returned unchanged.

The prompt is generic on purpose: it names no section headings or terms taken from the golden set.
"""
from . import config
from .retrieval import rrf

MAX_QUERY_CHARS = 300


def build_rewrite_prompt(question):
    return f"""You prepare searches over the FY2025 annual reports of Malaysian plantation companies.

Annual reports often state facts in lists and tables rather than sentences: a heading or label followed by a
name or a figure. Rewrite the question below as ONE search query made of the words such a page would use:
formal titles, section headings, table row labels, and both singular and plural forms of key nouns.

Rules:
- Keep the company name, years, units and any numbers from the question.
- Do not answer the question and do not guess names or figures.
- Reply with the search query only, on one line, with no explanation.

QUESTION: {question}"""


def parse_rewrite(reply):
    """The search query from the model's reply, or None if it cannot be used."""
    if not reply:
        return None
    lines = [line.strip().strip('"').strip("`").strip() for line in reply.strip().splitlines()]
    lines = [line for line in lines if line]
    if not lines:
        return None
    query = lines[0]
    if query.lower().startswith("query:"):
        query = query[len("query:"):].strip()
    if not query or len(query) > MAX_QUERY_CHARS:
        return None
    return query


def rewrite_question(question, ask):
    """(query, how): how is 'model' or 'fallback' (reply unusable: the original question is used alone)."""
    query = parse_rewrite(ask(build_rewrite_prompt(question)))
    if query is None:
        return question, "fallback"
    return query, "model"


class RewriteRetriever:
    """Wraps a normal Retriever. search() fuses the ranking for the question with the ranking for its rewrite.
    It has the same .chunks and .search() as Retriever, so the strict scoring code works on it unchanged."""

    def __init__(self, retriever, ask):
        self.base, self.ask = retriever, ask
        self.chunks = retriever.chunks
        self.log = {}                      # question -> (rewritten query, 'model' or 'fallback')

    def search(self, q, per_company=False, n=config.POOL):
        query, how = rewrite_question(q, self.ask)
        self.log[q] = (query, how)
        original = self.base.search(q, per_company=per_company, n=n)
        if how == "fallback":
            return original
        return rrf(original, self.base.search(query, per_company=per_company, n=n))[:n]
