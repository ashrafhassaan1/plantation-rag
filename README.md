# plantation-rag

![CI](https://github.com/ashrafhassaan1/plantation-rag/actions/workflows/ci.yml/badge.svg)

Question answering over three Malaysian plantation annual reports (KLK, IOI, SD Guthrie, FY2025), where every
choice is **measured** on a golden set checked against the PDFs instead of guessed. Answers carry page citations, and the
system is told to say "not stated in the reports" when the reports don't contain the answer.

Free tools only: local `bge-small` embeddings, BM25, Gemini free tier (Chroma is optional; retrieval uses saved `.npy` embeddings).

## What we are doing, in plain words

1. **Make the reports searchable** (parse PDFs, clean them, cut them into chunks with their printed page numbers).
2. **Build retrieval** that finds the right chunk (keyword search + embeddings, fused together).
3. **Measure it honestly** on 131 questions whose evidence sentence and page were checked against the PDF.
   A hit only counts if the chunk is from the right company *and* contains the evidence sentence.
4. **Only then** add the LLM that writes the answer, so we can tell whether a wrong answer is a retrieval problem or a
   generation problem.

The order matters: an answer can never be better than the passages it was given.

## Pipeline

```
PDF ──01_parse──▶ pages ──02_clean──▶ cleaned pages with PRINTED page numbers
                                              │ 03_chunk (1200 chars, 150 overlap)
                                              ▼
                         chunks ──04_build_index──▶ embeddings (.npy; Chroma optional)
                                              │
        question ──▶ BM25 ─┐                  │
                           ├─ RRF fusion ─▶ top-k chunks ──▶ LLM answer + citations, or refusal
        question ──▶ dense ┘
```

## Where we are

- [x] Parsing, spread splitting, printed-page verification (page numbers verified on all but 3 kept pages: 2 IOI, 1 KLK)
- [x] Chunking, embeddings, BM25, dense, hybrid retrieval
- [x] Golden set v2: 131 questions (96 dev / 35 test), checked against the PDFs, with a validator (131/131 pass)
- [x] Strict retrieval evaluation with a dev/test split
- [x] Dev baseline: dense vs BM25 vs hybrid (below)
- [x] Cached Gemini call with retry (`plantrag/llm.py`), tested with a fake model
- [x] Answer with page citations and refusal (`plantrag/answer.py`)
- [x] Answer evaluation on dev, page markers in the prompt (page check 46/66 to 60/65)
- [x] Final run on the held-out test split (retrieval once, answering once, frozen configuration)
- [ ] Comparison questions (future work; the main measured weakness)
- [ ] Fix known retrieval weak spots (corporate-information pages, infographic pages)
- [ ] LLM judge calibrated against hand labels (Cohen's kappa)
- [x] CI gate (GitHub Actions: tests, plus a gate that fails if the committed results drop or the README drifts from them). It checks the saved result files; it does not re-run retrieval or the LLM, because the report data is not in the repo.
- [ ] Neo4j knowledge-graph layer and a multi-hop question set
- [x] Results written up in this README
- [ ] Demo web page; resume bullets from measured numbers only

## Results so far (dev split, 90 answerable questions, chunk size 1200, strict scoring)

| Retriever | R@1 | R@3 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|
| Dense (bge-small) | 0.26 | 0.48 | 0.57 | 0.69 | 0.40 |
| BM25 | 0.37 | 0.60 | 0.68 | 0.79 | 0.51 |
| **Hybrid (RRF)** | **0.37** | **0.61** | **0.70** | **0.83** | **0.52** |

One question is worth about 1.1 points here, so differences under about 3 points are noise.
The test split (35 questions) was run once, at the end, on the frozen configuration (results below).

Known weak spots (same questions miss in every retriever): auditor / committee chair / COO / board chair questions,
the SD Guthrie "Group at a Glance" numbers, and multi-company comparison questions. Details in `NOTES.md`.

### Answers (dev split, `gemini-3.5-flash-lite`, hybrid top 10, one run)

| Measure | Result |
|---|---|
| Correct answers (answerable questions) | 84 / 90 |
| Answers with a number found on a cited page | 60 / 65 |
| Unanswerable questions refused | 6 / 6 |
| Answerable questions refused | 3 / 90 |

Grading: 58 answers matched the expected text automatically. The other 29 were labelled by hand by Ashraf.
Claude also reviewed those labels and flagged several; Ashraf changed q053 and q101, and q053, q104 and q114 were later
changed from yes to no after a second review, so the dev labels are **not independent of the AI**. Without those
changes dev would read 87/90 instead of 84/90.
The page check is a loose automatic text match, not a full citation audit. Before page markers were added to the
prompt the figures were 86/90 correct and 46/66 on the page check; the difference of two correct answers is noise.

## Final results on the held-out test split (35 questions, run once)

| Measure | Dev | Test |
|---|---|---|
| Retrieval R@10 / MRR (hybrid) | 0.83 / 0.52 | 0.81 / 0.51 |
| Correct answers (answerable) | 84 / 90 (93%) | 26 / 31 (84%) |
| Unanswerable questions refused | 6 / 6 | 4 / 4 |
| Answerable questions refused | 3 / 90 | 4 / 31 |
| Number found on a cited page | 60 / 65 | 18 / 19 |

- One test question is about 3 points, and the test set is small. Answer accuracy was lower on test than on dev.
- **Grading (not independent of the AI):** 12 test answers matched the expected text automatically. The other 15 were
  graded first by Claude (14 correct, 1 wrong). Ashraf then graded them himself, **after seeing that result**. His labels
  agreed on 14; on q120 (a partial answer) he first said correct, then agreed it is wrong, because the grading rule written
  before grading says an answer with part missing is wrong. Final: 26/31. With Ashraf's first labels it would be 27/31.
- **Stricter retrieval view:** R@10 counts a hit if ANY evidence item is found. Requiring ALL items, R@10 is 0.74 on
  test and 0.81 on dev.
- With 31 questions the 95% range for 26/31 is roughly 67% to 93%.
- All 5 wrong test answers were questions where search did not put all the evidence in the 10 passages
  (q058, q107, q116, q117, q120; for q116 and q117 the second company's evidence ranked 11th and 12th). Four were refused; q120 gave only part of the answer.
- Comparison questions that need facts from several places remain the main weakness.

## How to run

**Setup (a normal PC):** `python -m venv .venv`, activate it, `pip install -r requirements.txt`. Put the three PDFs in
`data/raw/`. Copy `.env.example` to `.env` and add a free Gemini key (never commit `.env`).

Then, from the project folder:

```
python scripts/01_parse.py            # needs the three PDFs in data/raw/   (skip if data/parsed_clean/ exists)
python scripts/02_clean.py
python scripts/03_chunk.py 1200
python scripts/04_build_index.py 1200
python scripts/validate_golden.py     # expect 131/131 rows verified
python scripts/evaluate.py --config hybrid --split dev
python scripts/evaluate.py --config hybrid --split dev --per-company
# python scripts/evaluate.py --config hybrid --split test      # ONCE, at the very end, on the frozen configuration
python -m pytest -q tests
```

Asking and evaluating answers needs a free Gemini key in `.env` (copy `.env.example`):

```
python scripts/ask.py "How large is the total plantation landbank of KLK?"
python scripts/evaluate_answers.py            # dev split
python scripts/grade_answers.py               # label the answers code could not decide
```

Never use `--split test` while still changing things.

## Folder map

```
plantrag/            the code (config, chunking, retrieval, scoring, golden-set checks, LLM call, answering)
scripts/             the steps above, plus validate_golden.py and evaluate.py
eval/                golden_set_v2.csv (the 131 questions), results_*.csv, golden_set_v1_42.csv (the first 42)
tests/               pytest (56 tests; the report-text check skips if data/ is missing)
scripts/check_metrics.py + eval/expected_metrics.json  the CI gate
experiments_legacy/  the earlier one-off experiments on the first 42 questions (kept for the record)
NOTES.md             decisions, findings and mistakes, in order
data/                NOT in git (derived from the annual reports): raw PDFs, parsed text, chunks, embeddings
```

## How this project was built (honest account)

- **Claude (Anthropic's AI assistant) did a large share of the work:** it drafted most of the new golden-set questions
  and evidence rows, wrote most of the code, and suggested design decisions. In a later session it also reviewed dev
  labels and graded the first 15 unmatched test answers.
- **Ashraf ran everything, checked the question and evidence sentences against the PDFs** (see the `reviewed` column),
  made the final calls, hand-labelled answers, and is responsible for what is published here.
- Because of this, the golden set and the answer grading are **not independent of the AI**. An independent human
  grader on the 15 unmatched test answers would remove the main limit.

## Honest limits

- 49% of the questions ask for a number; there are no true 2-3 hop questions yet (needed for the graph phase).
- Unanswerable rows are checked by single-term search; confirm any doubtful one with Ctrl+F in the PDF.
- Checked against the PDFs by Ashraf: the original 42, the whole test split, all comparison and unanswerable rows. The
  remaining 42 dev rows were spot-checked only (`reviewed = no` in the CSV). New rows were drafted with AI help.
- Four unanswerable test questions and six on dev is a very small set.
- "Citation check passed" means the cited passage and page were among those sent to the model, not that they support the answer.
