# plantation-rag

![CI](https://github.com/ashrafhassaan1/plantation-rag/actions/workflows/ci.yml/badge.svg)

Question answering over three Malaysian plantation annual reports (KLK, IOI, SD Guthrie, FY2025), where every
choice is **measured** on a golden set checked against the PDFs instead of guessed. Answers carry page citations, and the
system is told to say "not stated in the reports" when the reports don't contain the answer.

Free tools only: local `bge-small` embeddings, BM25, Gemini free tier (Chroma is optional; retrieval uses saved `.npy` embeddings).

## How it works, in plain words

1. **Make the reports searchable** (parse PDFs, clean them, cut them into chunks with their printed page numbers).
2. **Build retrieval** that finds the right chunk (keyword search + embeddings, fused together).
3. **Measure it honestly** on 131 questions whose evidence sentence and page were checked against the PDF.
   A hit only counts if the chunk is from the right company *and* contains the evidence sentence.
4. **Only then** add the LLM that writes the answer, so I can tell whether a wrong answer is a retrieval problem or a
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

## Progress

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
- [x] LLM judge calibrated against my blind labels (Cohen's kappa, below)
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

Grading: 58 answers matched the expected text automatically. I labelled the other 29 by hand. An AI assistant also
reviewed my labels and flagged several: I changed q053 and q101, and after a second review I changed q053, q104 and q114
from yes to no. So the dev labels are **not independent of AI review**. Without those changes dev would read 87/90
instead of 84/90.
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
- **Grading (not independent of AI):** 12 test answers matched the expected text automatically. An AI assistant graded
  the other 15 first (14 correct, 1 wrong). I then graded them myself, **after seeing that result**. My labels agreed on
  14; on q120 (a partial answer) I first said correct, then agreed it is wrong, because the grading rule written before
  grading says an answer with part missing is wrong. Final: 26/31. With my first labels it would be 27/31.
- **Stricter retrieval view:** R@10 counts a hit if ANY evidence item is found. Requiring ALL items, R@10 is 0.74 on
  test and 0.81 on dev.
- With 31 questions the 95% range for 26/31 is roughly 67% to 93%.
- All 5 wrong test answers were questions where search did not put all the evidence in the 10 passages
  (q058, q107, q116, q117, q120; for q116 and q117 the second company's evidence ranked 11th and 12th). Four were refused; q120 gave only part of the answer.
- Comparison questions that need facts from several places remain the main weakness.

## LLM judge, calibrated against my labels

To find out whether an LLM can grade answers the way I do, I made 123 dev answers with deliberately weak search
(so some are wrong), labelled them blind (106 correct, 17 wrong), then asked two judges with one fixed prompt that was
never tuned. Agreement is Cohen's kappa (agreement beyond chance; 1 = perfect).

| Judge | All 123 answers | 80 answers that are not an exact match |
|---|---|---|
| gpt-oss-120b on Groq (different family from the answerer) | 123/123, kappa 1.00 | 80/80, kappa 1.00 |
| gemini-3.5-flash-lite (same family as the answerer) | 122/123, kappa 0.97 | 79/80, kappa 0.96 |

Limits: these are short factual answers checked against a known expected answer, so the task is narrow. 17 wrong
answers is a small number, and I am the only grader. Details in `NOTES.md`.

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
python scripts/run_judges.py                  # judge calibration (needs GROQ_API_KEY in .env)
```

Never use `--split test` while still changing things.

## Folder map

```
plantrag/            the code (config, chunking, retrieval, scoring, golden-set checks, LLM call, answering)
scripts/             the steps above, plus validate_golden.py and evaluate.py
eval/                golden_set_v2.csv (the 131 questions), results_*.csv, golden_set_v1_42.csv (the first 42)
tests/               pytest (73 tests; the report-text check skips if data/ is missing)
scripts/check_metrics.py + eval/expected_metrics.json  the CI gate
experiments_legacy/  the earlier one-off experiments on the first 42 questions (kept for the record)
NOTES.md             decisions, findings and mistakes, in order
data/                NOT in git (derived from the annual reports): raw PDFs, parsed text, chunks, embeddings
```

## How I built it, and what that means for the evaluation

- I set the direction, ran every step, checked the questions and evidence sentences against the PDFs (see the
  `reviewed` column), labelled answers by hand and made the final calls.
- I used an AI assistant as a tool: it drafted most of the new golden-set questions and evidence rows, reviewed my dev
  labels, and graded the first pass of the 15 unmatched test answers (kept in `eval/answer_labels_test_ai_first_pass.csv`).
- So the golden set and the answer grading are **not independent of AI**. An independent human grader on the 15
  unmatched test answers would remove the main limit.

## Honest limits

- 49% of the questions ask for a number; there are no true 2-3 hop questions yet (needed for the graph phase).
- Unanswerable rows are checked by single-term search; confirm any doubtful one with Ctrl+F in the PDF.
- I checked these against the PDFs: the original 42, the whole test split, all comparison and unanswerable rows. The
  remaining 42 dev rows were spot-checked only (`reviewed = no` in the CSV).
- Four unanswerable test questions and six on dev is a very small set.
- "Citation check passed" means the cited passage and page were among those sent to the model, not that they support the answer.
