# plantation-rag

![CI](https://github.com/ashrafhassaan1/plantation-rag/actions/workflows/ci.yml/badge.svg)

A retrieval-augmented question-answering system over the FY2025 annual reports of three Malaysian plantation
companies: KLK, IOI and SD Guthrie. It answers questions with page citations that are checked in code, and it
refuses ("Not stated in the reports") when the retrieved passages do not contain the answer.

I built it to practise RAG engineering the way it should be done in production: every design choice is measured on
a golden question set with a dev/test split, the held-out test split was run once on a frozen configuration, and the
LLM judge I use for grading was calibrated against my own blind labels before I trusted it.

Free tools only: local `bge-small` embeddings, BM25, Gemini free tier for answers, Groq free tier for the judge.

**Live demo: [plantation-rag.streamlit.app](https://plantation-rag.streamlit.app/)**. Ask a question and see the
answer, the cited company and page, and the passages it was based on. The free host puts the app to sleep after 12
hours without visitors; if you see a wake-up button, click it and allow about a minute.

## Headline results

| Measure | Dev | Test (held out, run once) |
|---|---|---|
| Retrieval R@10 / MRR (hybrid) | 0.83 / 0.52 | 0.81 / 0.51 |
| Correct answers (answerable questions) | 84 / 90 (93%) | 26 / 31 (84%) |
| Unanswerable questions refused | 6 / 6 | 4 / 4 |
| Answerable questions wrongly refused | 3 / 90 | 4 / 31 |
| Answers with a number found on a cited page | 60 / 65 | 18 / 19 |

LLM judge vs my blind labels on 123 answers: `gpt-oss-120b` kappa 1.00, Gemini kappa 0.97.
How these were measured, and their limits, are explained below. Every number here comes from a committed result file,
and CI fails if the README and those files disagree.

## The problem

Annual reports are long PDFs (126 to 274 pages) full of two-page spreads, tables, infographics and repeated
navigation text. A useful answer has to name the right company, quote the figure with its unit, and point to the
printed page a reader can open. The hard parts are:

- **Getting the page right.** PDF page numbers differ from printed page numbers, and two of the three reports print
  two pages on every PDF page.
- **Finding small facts in long documents.** Auditor names, board roles and headline figures sit on dense
  corporate-information pages that generic search ranks badly.
- **Comparison questions** ("Which reported higher revenue, KLK or IOI?"), where the evidence is on different
  pages of different reports and the question wording matches none of them.
- **Knowing when not to answer.** A confident wrong answer is worse than a refusal.
- **Measuring all of this honestly**, so that a change is kept because it helped, not because it looked good.

## Architecture

```
PDF ──01_parse──▶ pages ──02_clean──▶ cleaned pages with PRINTED page numbers
                                              │ 03_chunk (1200 chars, 150 overlap, page of every line kept)
                                              ▼
                         chunks ──04_build_index──▶ bge-small embeddings (.npy; Chroma optional)
                                              │
        question ──▶ BM25 ─┐                  │
                           ├─ RRF fusion ─▶ top 10 chunks ──▶ Gemini (JSON) ──▶ citation check in code
        question ──▶ dense ┘                                                     │
                                                                                 ▼
                                                        answer + page citations, or "Not stated in the reports"

optional (--decompose): question naming 2+ companies ──▶ one sub-question per company
                        ──▶ search each company's chunks separately ──▶ same answer step
```

The code is a small Python package (`plantrag/`) with numbered pipeline scripts (`scripts/`) and a pytest suite.

## How it works

### 1. Ingestion and page numbers (`scripts/01_parse.py`, `scripts/02_clean.py`)
- PyMuPDF extracts the text of every PDF page. IOI and SD Guthrie pages that are two-page spreads are split into a
  left and a right printed page, so every chunk belongs to real printed pages.
- Printed page numbers are found by voting: each page reports the number seen at its edge minus its running index,
  and the most common offset wins. Pages whose own number cannot be confirmed are flagged. After cleaning, the page
  number is confirmed on all but 3 kept pages (2 IOI, 1 KLK).
- Pages are kept or dropped by printed-page ranges from each report's contents page (front matter and notes to the
  accounts are dropped), and IOI's repeated navigation menu is removed by matching its exact line sequence.

### 2. Chunking (`plantrag/chunking.py`)
- 1200-character chunks with 150 characters of overlap, never crossing a gap in kept pages: 1700 chunks in total.
- Each chunk stores the printed page of every line (`line_pages`). The answer prompt uses this to mark where each
  page starts inside a passage, which is what made page citations accurate (see results).
- 1200 was chosen over 600 and 2000 by measurement (NOTES.md).

### 3. Retrieval (`plantrag/retrieval.py`)
- **BM25** (`rank_bm25`) over normalised tokens, and **dense** search with `BAAI/bge-small-en-v1.5` using its query instruction
  prefix. Embeddings are computed once and saved as `.npy`.
- **Hybrid**: reciprocal rank fusion (k = 60) of the two ranked lists. The top 10 chunks go to the model.
- I tested and rejected a cross-encoder reranker, a context header on every chunk, company routing and stemming:
  each moved one to three questions, which is within noise, and the reranker cost 7.4 s per query on CPU.

### 4. Answer generation and citations (`plantrag/answer.py`, `plantrag/llm.py`)
- The prompt gives the passages with their company and page markers and asks for JSON:
  `{"found": ..., "answer": ..., "citations": [{"chunk_id": ..., "page": ...}]}`. Rules: use only the passages,
  never move a fact from one company to another, keep units as printed, set `found` to false rather than guess.
- **Citations are checked in code**: an answer is shown only if every citation names a passage that was actually
  sent and a page inside that passage. Otherwise the status is `invalid` and the answer is withheld.
- Model: `gemini-3.5-flash-lite`, temperature 0. Every reply is cached on disk (keyed on model, prompt and
  temperature), so evaluations are repeatable and the free quota is not spent twice. Rate-limit (429) and overload
  (503) errors are retried with exponential backoff. The model call can be swapped for a fake in tests.

### 5. Comparison questions (`plantrag/decompose.py`, optional)
- Code decides when to split: the question names two or more companies. The model then writes one plain
  sub-question per company, each sub-question is searched only in that company's chunks, and each company gets an
  equal share of the 10 passages. The original question is answered from the combined passages with the same
  prompt. If the model's plan is unusable, each company is searched with the original question.
- This is an option (`--decompose`), not part of the frozen configuration. Results below.

### 6. Retrieval experiments kept off main (query rewriting, section labels)
- Query rewriting: the model rewrites the question as one search query in report wording (formal titles, headings, table labels).
  The original and the rewritten query are both searched and the rankings fused with RRF; an unusable reply keeps the
  original ranking.
- Section labels: the BM25 text of each chunk gets the company's full name and its report section, taken from the
  report's contents page. Embeddings and evidence checks use the original text.
- Neither is part of the frozen configuration or of main. The code and result files are on the
  [`chunk-labels` branch](https://github.com/ashrafhassaan1/plantation-rag/tree/chunk-labels); results below.

## Evaluation methodology

### Golden set (`eval/golden_set_v2.csv`)
- 131 questions: 96 dev and 35 test. Categories: number 64, narrative 23, name/role 12, comparison 10,
  unanswerable 10, relationship 6, other 6.
- Each answerable row has its evidence as `company p.N: sentence`. Each unanswerable row names a key term that must
  not appear anywhere in that company's report.
- **Automatic check of every row:** `scripts/validate_golden.py` confirms that each evidence sentence appears on the
  stated printed page of the cleaned text, and that each unanswerable term is absent. 131/131 rows pass.
- **Manual check against the PDFs (not every row):** I checked 89 rows against the PDFs: the first 42 questions,
  the whole test split, and every comparison and unanswerable row. The other 42 dev rows were spot-checked only.
  The `reviewed` column records which is which (89 `yes`, 42 `no`).
- The first 42 questions were used for retrieval experiments, so they are all in dev. Only the 89 new questions
  (q043 to q131) were split into dev and test (60/40 by category, seed 42). The new questions were drafted with an
  AI assistant from the cleaned report text and then validated as described above.

### Retrieval scoring (`plantrag/scoring.py`)
- Strict: a retrieved chunk counts only if it is from the right company **and** contains the evidence sentence.
  Page-only matching was too generous.
- Recall@1/3/5/10 and MRR on answerable questions. On dev one question is about 1.1 points, on test about 3 points,
  so I ignore smaller differences.

### Answer grading (`plantrag/answer_eval.py`, `scripts/grade_answers.py`)
- Code marks an answer correct only if it equals the expected answer after harmless normalisation (commas,
  "hectares" vs "ha", "per cent" vs "%"). Code never marks an answer wrong by its wording.
- Every other given answer gets a human label against grading rules written before grading: same fact, unit and
  company is correct; a different value, a missing part or a contradicting addition is wrong; for comparisons both
  the choice and the figures must be right.
- Refusals and invalid replies to answerable questions count as wrong. Refusals to unanswerable questions count as
  correct.
- "Number found on a cited page" is a loose automatic check that a number in the answer is printed on a cited page.
  It is not a full citation audit.
- **Where AI was involved in grading** (this affects how independent the numbers are):
  - Dev: 58 answers matched automatically and I labelled the other 29. An AI assistant then reviewed my labels and
    flagged some. Across two review rounds I changed q053 and q101, then q053, q104 and q114. Without those changes dev would
    read 87/90 instead of 84/90.
  - Test: 12 answers matched automatically. An AI assistant graded the other 15 first (14 correct, 1 wrong), and I
    graded them after seeing that result. My labels agreed with the first pass on 14. On q120 (a partial answer) I first said correct, then
    applied the written rule that an answer with a part missing is wrong. With my first labels test would read 27/31.
    The first-pass labels are kept in `eval/answer_labels_test_ai_first_pass.csv`.

### Held-out test discipline
- I froze the configuration before touching the test split: chunks 1200/150, hybrid top 10, no per-company search,
  `gemini-3.5-flash-lite` at temperature 0, the current answer prompt with page markers, the same grading rules.
- The test split was run once through retrieval and once through answering (one cache entry per question). Nothing
  was changed after that run, and later work (decomposition, judge calibration) uses dev only.

### LLM-as-a-judge, calibrated against my labels (`plantrag/judge.py`, `scripts/run_judges.py`)
- To find out whether an LLM can grade answers the way I do, I generated 123 dev answers with deliberately weak
  retrieval settings (dense top 3, dense top 1, BM25 top 1, hybrid top 1), so that some answers are wrong.
- I labelled them **blind**, before any judge ran, on sheets that show only the question, the expected answer and
  the answer in shuffled order: 106 correct, 17 wrong.
- Both judges use one prompt written once from the grading rules and never tuned. Agreement is Cohen's kappa.
- The main judge, `gpt-oss-120b` on Groq, is from a different model family than the Gemini answerer, because a model
  may favour answers written by its own family. Gemini is a second judge for comparison.

## Results

### Retrieval (dev, 90 answerable questions, chunk size 1200, strict scoring)

| Retriever | R@1 | R@3 | R@5 | R@10 | MRR |
|---|---|---|---|---|---|
| Dense (bge-small) | 0.26 | 0.48 | 0.57 | 0.69 | 0.40 |
| BM25 | 0.37 | 0.60 | 0.68 | 0.79 | 0.51 |
| **Hybrid (RRF)** | **0.37** | **0.61** | **0.70** | **0.83** | **0.52** |

Hybrid clearly beats dense. Over BM25 it gains only 4 points at R@10 (about 4 questions) with equal MRR: the reports
are full of exact terms (BDO PLT, landbank), so keyword search alone is close on this corpus.
On test, hybrid scored R@1 0.35, R@3 0.58, R@5 0.65, R@10 0.81, MRR 0.51.

### Answers

| Measure | Dev | Test |
|---|---|---|
| Retrieval R@10 / MRR (hybrid) | 0.83 / 0.52 | 0.81 / 0.51 |
| Correct answers (answerable) | 84 / 90 (93%) | 26 / 31 (84%) |
| Unanswerable questions refused | 6 / 6 | 4 / 4 |
| Answerable questions refused | 3 / 90 | 4 / 31 |
| Number found on a cited page | 60 / 65 | 18 / 19 |

- With 31 test questions the 95% range for 26/31 is roughly 67% to 93%. Accuracy was lower on test than on dev.
- All 5 wrong test answers (q058, q107, q116, q117, q120) were questions where retrieval did not put all the evidence
  in the 10 passages. Four were refused, which is the intended behaviour. For q116 and q117 the second company's
  evidence ranked 11th and 12th.
- R@10 counts a hit if any evidence item is found. Requiring all items, R@10 is 0.74 on test and 0.81 on dev.
- **Page markers fixed citations.** My first dev run cited the right passage but often the wrong page inside a
  multi-page chunk: a number from the answer was on a cited page for only 46 of 66 answers. After chunks stored the
  page of every line and the prompt marked where each page starts, it rose to 60 of 65, with retrieval unchanged. Correct answers
  went from 86/90 to 84/90, a two-question difference within noise.

### Comparison questions with decomposition (dev only, after the test run)

| Dev | Comparisons correct (6) | All answerable correct (90) |
|---|---|---|
| Frozen configuration | 3 / 6 | 84 / 90 |
| With decomposition (`--decompose`) | 4 / 6 | 85 / 90 |

One comparison was fixed (q114), but q113 went from a refusal to a wrong answer, and q121 is still refused. With 6
questions one question is about 17 points, so I do not claim a measured gain. Both remaining failures come from search
missing one company's fact (a table broken into single words, and wording the report never uses). I did not tune
the planner prompt or the passage split on these 6 questions, and the test split was not re-run.

### LLM judge vs my blind labels

| Judge | All 123 answers | 80 answers that are not an exact match |
|---|---|---|
| gpt-oss-120b on Groq (different family from the answerer) | 123/123, kappa 1.00 | 80/80, kappa 1.00 |
| gemini-3.5-flash-lite (same family as the answerer) | 122/123, kappa 0.97 | 79/80, kappa 0.96 |

The 80 non-exact answers are the meaningful figure, since exact matches are easy for any judge. This is a narrow
task (short factual answers against a known expected answer), 17 wrong answers is a small sample, and I am the only
human grader.

### Query rewriting and section labels (dev retrieval only, after the test run)

| Dev retrieval (90) | R@1 | R@10 | MRR | Not in top 10 |
|---|---|---|---|---|
| Hybrid (frozen) | 0.37 | 0.83 | 0.52 | 15 |
| Hybrid + rewrite | 0.34 | 0.88 | 0.53 | 11 |
| Hybrid + section labels (BM25 only) | 0.36 | 0.83 | 0.51 | 15 |
| Hybrid + labels + rewrite | 0.30 | 0.88 | 0.49 | 11 |

With the rewrite, five questions entered the top 10 and one left, a net gain of about 4 points, just above my noise
line, while R@1 dropped. The corporate-information pages that motivated it mostly still fail (1 of 6 fixed). I picked this fix after
studying dev misses and cannot check it on the closed test split, so I kept it on an experiment branch and do not claim a
measured improvement. Section labels on chunks (company name and report section, from each report's contents page,
added to the BM25 text only) gave no net change and fixed none of the corporate-information questions; combined with
the rewrite they only lowered R@1. I stopped tuning retrieval there. Details in NOTES.md section 14.

## Key engineering decisions

| Decision | Why | Evidence |
|---|---|---|
| Measure retrieval before adding the LLM | An answer cannot be better than its passages, and it separates retrieval failures from generation failures | All 5 wrong test answers trace back to retrieval |
| Strict scoring (company + evidence sentence) | Page-only matching was too generous | NOTES.md, section 4 |
| Hybrid BM25 + dense with RRF | Exact financial terms favour BM25, paraphrases favour dense | Dev R@10 0.83 vs 0.79 (BM25) and 0.69 (dense) |
| No reranker | Gain within noise, 7.4 s per query on CPU | 42-question experiments |
| Top 10 passages | R@10 0.83 vs R@5 0.70 on dev retrieval | Dev retrieval table |
| Page of every line + page markers in the prompt | Multi-page chunks made the model guess the page | 46/66 to 60/65 on dev |
| Citation check in code | A model can cite a passage it was never given | `check_citations` in `plantrag/answer.py` |
| Refuse rather than guess | Wrong answers are costlier than refusals | 6/6 and 4/4 unanswerable refused |
| Freeze, then run test once | Keeps the test numbers an honest estimate | Test results above |
| Judge from a different model family, prompt never tuned | Avoids self-preference and fitting the judge to my labels | Kappa table |

## Testing and reproducibility

- **Unit tests** (`tests/`, 82 tests with pytest): text normalisation, chunking and line pages, retrieval and fusion,
  strict scoring, golden-set validation, the LLM wrapper (cache and retries, with a fake model), the answer prompt
  and citation check, answer grading, calibration sheets, the judge and Cohen's kappa, and decomposition. No test
  needs an API key. The one test that reads report text skips if `data/` is missing.
- **CI** (GitHub Actions on every push): runs the tests, then `scripts/check_metrics.py`, which recomputes the
  headline numbers from the committed result files and labels and fails if any drops below
  `eval/expected_metrics.json` or if this README no longer shows them. It does not re-run retrieval or the LLM,
  because the report data is not in the repository.
- **Repeatable LLM runs**: temperature 0 plus the on-disk reply cache.

## How to run

**Setup:** `python -m venv .venv`, activate it, `pip install -r requirements.txt`. Put the three annual-report PDFs
in `data/raw/`. Copy `.env.example` to `.env` and add a free Gemini key (never commit `.env`).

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

Answering and answer evaluation need the Gemini key:

```
python scripts/ask.py "How large is the total plantation landbank of KLK?"
python scripts/evaluate_answers.py             # dev split
python scripts/evaluate_answers.py --decompose # dev, comparison questions split per company
python scripts/grade_answers.py                # label the answers code could not decide
python scripts/run_judges.py                   # judge calibration (needs GROQ_API_KEY in .env)
python scripts/check_metrics.py                # the CI gate, locally
```

Never use `--split test` while still changing things.

**Demo website (`app/`):** a Streamlit page over the same frozen configuration (hybrid, top 10, no decomposition).

```
pip install -r app/requirements.txt
python -m app.make_examples          # saves the example answers to app/examples.json (uses the LLM cache)
streamlit run app/streamlit_app.py   # opens the demo at http://localhost:8501
```

The live demo runs on Streamlit Community Cloud (branch `main`, entry point `app/streamlit_app.py`, packages from
`app/requirements.txt`). It cannot read `data/`, so it downloads `chunks_1200.json` and `embeddings_1200_1700.npy`
from a private Hugging Face dataset (secrets `HF_DATASET`, `HF_TOKEN`, `GEMINI_API_KEY`, set in the app's settings)
and refuses to start unless both files match the SHA-256 fingerprints of the evaluated ones. The report text is never committed to this repository.
Live questions are limited (5 per visitor, a daily cap, 300 characters) to protect the free Gemini quota; the
example questions show saved answers and cost nothing.

## Limitations

- The test split is small (31 answerable, 4 unanswerable), so test figures have wide uncertainty.
- Corporate-information pages (auditor, committee chair, board roles) and SD Guthrie's "Group at a Glance" page are
  still weak spots for retrieval; query rewriting and section labels did not fix them. Tables are extracted as
  plain text, so a table broken into single words can hide a figure from search.
- Comparison questions remain the main weakness; decomposition helps on some and causes a new failure on one.
- 49% of the questions ask for a number, and there are no true multi-hop (2 to 3 step) questions yet.
- Unanswerable rows are checked by a single-term search, which is a weak test of absence.
- The citation check proves the cited passage and page were sent to the model, not that they support the answer.
  The page check is a loose text match.
- The golden set and the grading are not fully independent of AI assistance (see Evaluation methodology). An
  independent human grader on the 15 unmatched test answers would remove the main limit.

## How I built it

I designed the system and the evaluation, ran every experiment, inspected the failures, chose and froze the
configuration, labelled answers by hand and made the final calls on every result reported here. I used an AI
coding assistant during development, as I would use documentation or search: to help draft and review code and
tests, to draft the new golden-set questions, and in the grading steps described above. Where that involvement
affects how a number should be read, it is stated next to that number.

## Status

- [x] Ingestion, printed-page recovery, chunking, BM25, dense and hybrid retrieval
- [x] Golden set v2 (131 questions) with an automatic validator, dev/test split
- [x] Answer generation with checked citations and refusal; page-marker fix
- [x] One-time run on the held-out test split
- [x] CI: tests plus a metric gate
- [x] LLM judge calibrated against blind human labels
- [x] Comparison-question decomposition (dev only, optional)
- [x] Query rewriting and section labels for retrieval (dev only, optional; corporate-information pages still weak)
- [x] MIT licence for the code
- [x] Live demo website (Streamlit Community Cloud), using the frozen configuration
- [ ] Next: interview preparation
- [ ] Later: possibly a knowledge-graph layer with a multi-hop question set

## Licence

The code in this repository is released under the [MIT License](LICENSE). The licence covers my code and
documentation only. The FY2025 annual reports of KLK, IOI and SD Guthrie belong to those companies and are not
included in this repository. The evaluation files in `eval/` (golden set and answer files) quote short excerpts
from those reports, with company and page references, for evaluation purposes; those excerpts remain the
companies' material.

## Folder map

```
plantrag/            the package: config, chunking, retrieval, scoring, golden-set checks, LLM call, answering,
                     answer evaluation, decomposition, calibration sheets, judge
scripts/             pipeline steps 01-04, evaluation, grading, judging, and the CI gate (check_metrics.py)
eval/                golden_set_v2.csv (131 questions), result and label files, expected_metrics.json (CI minimums),
                     golden_set_v1_42.csv (the first 42 questions)
tests/               pytest suite
app/                 the demo website (Streamlit): page, index loading, quota limits, saved examples
experiments_legacy/  the earlier one-off experiments on the first 42 questions, kept for the record
NOTES.md             development log: decisions, findings and mistakes, in order
LICENSE              MIT licence (code only)
data/                not in git (derived from the annual reports): PDFs, parsed text, chunks, embeddings, LLM cache
```
