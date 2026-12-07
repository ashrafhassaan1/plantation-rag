"""Answer a question from retrieved passages, with checked citations, or refuse.

question -> retrieve top-k chunks -> prompt -> model replies in JSON -> check the citations in code

The result's "status" is one of:
  answered    the model answered and every citation points to a passage and page we sent
  not_stated  the model said the passages do not contain the answer
  invalid     the reply was unreadable or its citations failed the check, so the answer is not shown
"""
import json

from .llm import ask_llm

TOP_K = 10
REFUSAL = "Not stated in the reports"


def pages_label(chunk):
    first, last = chunk["page_start"], chunk["page_end"]
    return f"page {first}" if first == last else f"pages {first}-{last}"


def marked_text(chunk):
    """The passage text with a [page N] line wherever a new printed page starts."""
    if chunk["page_start"] == chunk["page_end"]:
        return f'[page {chunk["page_start"]}]\n{chunk["text"]}'
    lines, pages = chunk["text"].split("\n"), chunk.get("line_pages", [])
    if len(lines) != len(pages):
        raise ValueError(f'{chunk["id"]} has no page for each line. Rebuild: python scripts/03_chunk.py 1200')
    out, current = [], None
    for line, page in zip(lines, pages):
        if page != current:
            out.append(f"[page {page}]")
            current = page
        out.append(line)
    return "\n".join(out)


def build_prompt(question, passages):
    blocks = "\n\n".join(
        f'<passage id="{c["id"]}" company="{c["company"]}" {pages_label(c)}>\n{marked_text(c)}\n</passage>'
        for c in passages)
    return f"""You answer questions about the FY2025 annual reports of three Malaysian plantation companies:
KLK (klk_2025), IOI (ioi_2025) and SD Guthrie (sdguthrie_2025).

Rules:
- Use ONLY the passages below. Do not use anything you already know.
- Do not take a fact about one company and give it for another.
- Keep the answer short, and keep the units exactly as the report gives them.
- If the passages do not contain the answer, set "found" to false. Do not guess.
- Inside a passage, a [page N] line marks where printed page N starts. Other numbers in the text are not markers.
- For every fact you use, cite the passage id and the N of the nearest [page N] line above that fact.

Reply with JSON only, in exactly this shape:
{{"found": true, "answer": "...", "citations": [{{"chunk_id": "...", "page": 0}}]}}

PASSAGES
{blocks}

QUESTION: {question}"""


def parse_reply(reply):
    """The JSON object inside the reply, or None. Models often wrap it in ``` marks, so cut to the braces."""
    start, end = reply.find("{"), reply.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        data = json.loads(reply[start:end + 1])
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def check_citations(citations, passages):
    """Return (good citations, list of problems). A citation is good only if we really sent that passage and page."""
    sent = {c["id"]: c for c in passages}
    good, problems = [], []
    if not isinstance(citations, list) or not citations:
        return good, ["no citations given"]
    for cite in citations:
        if not isinstance(cite, dict):
            problems.append(f"unreadable citation: {cite!r}")
            continue
        chunk_id, page = cite.get("chunk_id"), cite.get("page")
        chunk = sent.get(chunk_id) if isinstance(chunk_id, str) else None
        if chunk is None:
            problems.append(f"passage {chunk_id!r} was not sent")
        elif not isinstance(page, int) or not chunk["page_start"] <= page <= chunk["page_end"]:
            problems.append(f"page {page!r} is not in passage {chunk_id}")
        else:
            good.append({"chunk_id": chunk_id, "company": chunk["company"], "page": page})
    return good, problems


def _result(status, answer=REFUSAL, citations=(), problems=(), passages=()):
    return {"status": status, "answer": answer, "citations": list(citations), "problems": list(problems),
            "retrieved": [c["id"] for c in passages]}


def find_passages(question, retriever, k, ask, decompose):
    """(passages, sub-questions). With decompose=True, a question naming two or more companies is split into one
    question per company (see decompose.py); every other question is searched exactly as before."""
    if decompose:
        from .decompose import passages_for_plan, plan_question  # imported here: decompose.py uses parse_reply above
        plan, how = plan_question(question, ask)
        if plan is not None:
            picked = passages_for_plan(plan, retriever, k)
            return [retriever.chunks[i] for i in picked], {"how": how, "plan": plan}
    return [retriever.chunks[i] for i in retriever.search(question)[:k]], None


def answer_question(question, retriever, *, k=TOP_K, ask=ask_llm, decompose=False):
    passages, sub = find_passages(question, retriever, k, ask, decompose)
    result = _answer(question, passages, ask)
    result["sub_questions"] = sub
    return result


def _answer(question, passages, ask):
    """The original question and the passages go to the model with the same prompt either way."""
    data = parse_reply(ask(build_prompt(question, passages)))

    if data is None or not isinstance(data.get("found"), bool):
        return _result("invalid", problems=["reply was not in the requested JSON shape"], passages=passages)
    if not data["found"]:
        return _result("not_stated", passages=passages)

    text = data.get("answer")
    if not isinstance(text, str) or not text.strip():
        return _result("invalid", problems=["found is true but there is no answer"], passages=passages)
    good, problems = check_citations(data.get("citations"), passages)
    if problems:  # one bad citation is enough: we cannot tell which part of the answer relied on it
        return _result("invalid", problems=problems, passages=passages)
    return _result("answered", text.strip(), good, passages=passages)
