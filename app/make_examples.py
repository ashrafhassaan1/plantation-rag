"""Save the answers to the demo's example questions in app/examples.json.

  python -m app.make_examples

Runs the frozen configuration (hybrid, top 10, no decomposition) on a few dev questions. Their Gemini replies are
already in data/llm_cache from my dev evaluation, so normally no API call is made. Each saved answer must be the same
as the one in eval/answers_dev.csv, so the examples show exactly what was evaluated.

The file stores the question, answer, citations and the ids of the retrieved chunks, but no report text: the demo
looks the passage text up in the index at run time.
"""
import csv
import json
import sys

from plantrag import config
from plantrag.answer import answer_question
from plantrag.chunking import load_chunks
from plantrag.retrieval import Retriever

from .content import EXAMPLE_IDS, EXAMPLES_FILE


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    golden = {r["id"]: r for r in csv.DictReader(open(config.GOLDEN, encoding="utf-8-sig"))}
    evaluated = {r["id"]: r for r in csv.DictReader(open(config.EVAL / "answers_dev.csv", encoding="utf-8-sig"))}
    retriever = Retriever(load_chunks(config.CHUNKS, config.DEFAULT_CHUNK), "hybrid", config.DEFAULT_CHUNK)

    examples = []
    for qid, label in EXAMPLE_IDS:
        row = golden[qid]
        if row["split"] != "dev":
            sys.exit(f"{qid} is not a dev question. The demo never shows test questions.")
        result = answer_question(row["question"], retriever)
        if result["answer"] != evaluated[qid]["answer"]:
            sys.exit(f"{qid}: the answer differs from eval/answers_dev.csv. Not saving.")
        examples.append({"id": qid, "label": label, "question": row["question"], "status": result["status"],
                         "answer": result["answer"], "citations": result["citations"],
                         "retrieved": result["retrieved"]})
        print(f'{qid}  {result["status"]:10}  {result["answer"][:70]}')

    EXAMPLES_FILE.write_text(json.dumps(examples, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"saved {len(examples)} examples to {EXAMPLES_FILE}")


if __name__ == "__main__":
    main()
