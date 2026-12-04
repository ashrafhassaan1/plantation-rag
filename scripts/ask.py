"""Ask one question about the reports.

  python scripts/ask.py "How large is the total plantation landbank of KLK?"
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plantrag import config
from plantrag.answer import answer_question
from plantrag.chunking import load_chunks
from plantrag.retrieval import Retriever

if len(sys.argv) != 2:
    sys.exit('usage: python scripts/ask.py "your question in quotes"')

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # report text has characters Windows may not print
chunks = load_chunks(config.CHUNKS, config.DEFAULT_CHUNK)
result = answer_question(sys.argv[1], Retriever(chunks, "hybrid", config.DEFAULT_CHUNK))

print(f'\nstatus: {result["status"]}\nanswer: {result["answer"]}')
for c in result["citations"]:
    print(f'  source: {c["company"]} p.{c["page"]}  ({c["chunk_id"]})')
for p in result["problems"]:
    print(f"  problem: {p}")
