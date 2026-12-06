# NOTES: decisions, findings and mistakes (newest at the bottom)

**Start here when you come back:** read README.md "Progress", activate the venv, run `pytest`, then continue
with the item marked NEXT. The numbers below are the ones to quote; do not quote anything not listed here.

## Phase 1-2: corpus and parsing
- Three FY2025 annual reports: KLK (274 PDF pages), IOI (147), SD Guthrie (126). Many pages are two-page spreads.
- Spreads are split into two printed pages. The printed page number of every page is found by voting: each page
  reports the number at its edge minus its running index, and the most common offset wins. Pages whose number is not
  seen at the edge are flagged `number_verified = false`.
- Pages are kept or dropped by printed-page ranges taken from each report's contents page (front matter and
  notes to the accounts are dropped). IOI's repeated navigation menu is removed.
- Mistake fixed: I once tested the wrong IOI page (balance sheet is p.158, not p.159); the numbering was right.

## Phase 3: chunking and retrieval
- Chunks: 1200 characters, 150 overlap, never across a gap in kept pages. 1700 chunks total (IOI 575, KLK 580, SD Guthrie 545).
- Embeddings: bge-small-en-v1.5 with the query prefix "Represent this sentence for searching relevant passages: ".
- Hybrid = reciprocal rank fusion (k = 60) of BM25 and dense.
- Strict scoring: right company AND contains the evidence sentence. Page-only scoring was too generous.

## Experiments on the first 42 questions (all dev now; tuning on them is why they are not in the test split)
| Experiment | Result |
|---|---|
| Dense / hybrid at 1200 | R@10 0.76 / 0.86 (hybrid R@1 0.36, R@5 0.71, MRR 0.52) |
| Chunk size 600 / 2000 (hybrid) | R@10 0.76 / 0.71, worse than 1200 |
| Stemming | no useful gain |
| Cross-encoder reranker | R@5 0.76, R@10 0.83; 7.4 s median per query on CPU: too slow for the gain |
| Context header on each chunk | R@5 0.79 (+8 points), R@10 0.86; helped SD Guthrie questions q028-q030 |
| Company routing as a filter | no gain (41/42 companies detected, still no improvement) |
| Pool ceiling | top-30 = 0.88, top-50 = 0.93 |
Wrong predictions I made, corrected: that the header would fix q026/q027 (it fixed SD Guthrie q028-q030 instead), and
that routing would help (it did not). The measurement caught both; this is the point of the harness.

## Phase 4: golden set v2 (131 questions)
- 96 dev / 35 test. The original 42 are all dev. The 89 new questions were split 60/40 by category (seed 42).
- Categories: number 64, narrative 23, name_role 12, comparison 10, unanswerable 10, relationship 6, other 6.
- Evidence format: `company p.N: sentence`, several joined by ` || `. Unanswerable: `ABSENT[company]: term`.
- Mistake fixed: I called the KLK Indonesia-hectares question bad and said the report never states it. It does
  (168,563 ha, KLK p.29). q043 restores it.
- Rewordings applied: q030 "In how many countries does SD Guthrie operate?"; q131 "...for the year ending 31 December 2026?".
- Review: original 42 + whole test split + all comparison and unanswerable rows checked against the PDFs; the other 42 dev rows spot-checked.
- Report quirk: SD Guthrie p.2 says "3,755 million metric tonnes" where "thousand" is meant. Do not use that as an answer.
- Noise rule: one question is worth about 1.1 points on dev, about 2.9 on test. Ignore smaller differences.

## Dev baseline on golden set v2 (90 answerable questions)
Dense R@1 0.26 / R@10 0.69 / MRR 0.40. BM25 0.37 / 0.79 / 0.51. Hybrid 0.37 / 0.83 / 0.52.
- Hybrid beats dense clearly. Hybrid over BM25 is only +4 points at R@10 (about 4 questions) and MRR is equal: say that
  BM25 alone is close on this corpus, because the reports are full of exact terms (BDO PLT, landbank).
- Hybrid misses 15 in the top 10: five name_role (q010, q026, q027, q064, q105), the SD Guthrie summary-page numbers
  (q028, q029, q030, q090), q048, q053, q073 and comparisons q114, q118, q119.
- name_role is weakest (R@1 0.00, R@10 0.50 for hybrid).

## Refactor (project cleanup)
The scripts were merged into one package (`plantrag/`) with tests. The BM25 dev numbers were reproduced exactly
(0.37 / 0.60 / 0.68 / 0.79 / 0.51), which confirms that parsing, chunking and scoring did not change.
## Per-company search for comparison questions (first result, BM25 only)
Idea: when a question names two or more companies, search each company's chunks separately and interleave.
Result with BM25: the evidence is still not found (ALL-evidence recall@10 stays 0.00). Cause: the evidence is poorly
ranked even inside its own company, because the question wording ("higher", "larger", "which operates more") does
not match the fact sentences (examples: q113 KLK revenue ranks 179 within KLK's results, q118 SD Guthrie landbank 193).
Conclusion so far: merging per company is not enough. The likely fix is to turn a comparison question into one
single-company question per company ("What revenue did KLK report?") and combine the answers. That is a job for the
LLM planner in the answer-generation phase.
## Hybrid on PC and per-company result (dev, 90 questions)

Hybrid dev on my PC reproduced the baseline: R@1 0.37, R@3 0.61, R@5 0.70, R@10 0.83, MRR 0.52.

Hybrid with per-company search: R@1 0.36, R@3 0.61, R@5 0.70, R@10 0.84, MRR 0.51. The differences are about one question, so they are noise.

Comparison questions (6 answerable on dev): at least one fact in the top 10 went from 3/6 to 4/6, but all facts in the top 10 stayed at 1/6. Per-company search does not solve comparisons.

## Phase 5, step 1: the LLM call (`plantrag/llm.py`)
- Model: `gemini-3.5-flash-lite` (change with the `PLANTATION_LLM` environment variable), temperature 0.
- Replies are cached in `data/llm_cache/`, keyed on model + prompt + temperature. Delete the folder to ask again.
- Retries on 429 (too many requests) and 503 (overloaded), waiting 2, 4, 8, 16, 32 seconds.
- 29 tests pass, using a fake model. The real Gemini call worked on my PC ("Say hello in five words." gave a five-word reply, saved in the cache).

## Phase 5, step 2: answering (`plantrag/answer.py`)
- Hybrid search, top 10 passages (chosen from dev retrieval: R@10 0.83 vs R@5 0.70). Not tuned on answers yet.
- The model replies in JSON. Status is `answered`, `not_stated` or `invalid` (unreadable reply or a bad citation).
- The citation check only confirms the passage and page were sent. It does not show the answer is correct.
- A chunk can span several pages, so the check cannot tell which page inside the range holds the fact.
- 43 tests pass. Try it with `python scripts/ask.py "..."`.
- Tried on 2 questions with real Gemini: KLK landbank gave 355,828 hectares, p.28 (matches golden q002); an Apple share
  price question was refused. Two examples are a smoke test, not a measurement.

## Phase 5, step 3: answer evaluation (`plantrag/answer_eval.py`)
- Dev only: 90 answerable and 6 unanswerable questions.
- Code marks an answer correct only if it equals the expected answer after spelling clean-up; the rest are labelled by
  hand with `python scripts/grade_answers.py` (saved in `eval/answer_labels_dev.csv`).
- Dry run with a fake model: evidence in the 10 passages for 75/90, consistent with retrieval R@10 0.83.
- 52 tests pass.
- Limit of "cited the evidence sentence": it can undercount good citations. In a 5-question trial, q004 cited KLK p.40,
  which also states 13.9 years, while the golden evidence is on p.37. The trial is not a result to quote.

## First full answer run on dev (gemini-3.5-flash-lite, hybrid top 10), grading not finished
- Before grading: 42 of 90 matched automatically, 45 waiting for a label, 3 refused (q026, q113, q121).
- All 6 unanswerable questions refused. 87 of 87 replies with an answer passed the format and citation check.
- Evidence was in the 10 passages for 75/90; 56 of 87 answers cited a golden evidence sentence (can undercount).

Grading rules, written before grading:
- yes: same fact as expected (value or name, unit, company). A full sentence is fine; so is rounding that gives the
  expected figure.
- no: different value, name or unit; part of the answer missing; or an added statement that contradicts it.
- comparison: the choice and any figures given must be right.
- If the expected answer itself looks wrong, skip and check the PDF.

## Finding after grading: cited page numbers are often wrong
- Of 66 answers containing a number, 46 had a number from the answer on a cited page; 20 did not, but had it on another
  page of the same passage (automatic text match, so a loose check).
- Likely cause: a passage can span several pages and the prompt gives only the range, not where each page starts.
- The citation check passed 87/87 because it only checks that the page is inside the range. Do not quote 87/87 as
  citation accuracy. Not fixed yet.

## Answer results on dev, grading finished
- Correct 86/90 answerable (42 matched automatically, 45 labelled by hand by me; an AI assistant reviewed the labels and flagged some, see "Grading history").
- Unanswerable questions refused: 6/6 (a small set).
- Wrong: q026, q053, q113, q121. In all four, search did not put all the needed evidence in the 10 passages.
  q026, q113 and q121 were refused; q053 gave only part of the figure (RM60.0 million instead of RM187.5 million).
- "Evidence in the 10 passages 75/90" counts ANY evidence item, so it overstates what search delivered for
  multi-evidence questions.
- Labels corrected after review: q053 to no, q101 to yes.

## Page-number fix
- Each chunk now records the printed page of every line (`line_pages`); the prompt shows `[page N]` markers.
- Rebuilt chunks are identical apart from that field, and hybrid dev retrieval is unchanged (R@10 0.83, MRR 0.52).
- New measure "number found on a cited page" (loose automatic check). Before the fix: 46 of 66.
- Results from before the fix: `eval/answers_dev_before_page_fix.csv` (labels in `answer_labels_dev_before_page_fix.csv`).
- A data folder built earlier (for example on Colab) needs `python scripts/03_chunk.py 1200` again.

## Results after the page-number fix (dev)
- Number found on a cited page: 46/66 before, 60/65 after (loose automatic check).
- Correct 84/90 (86/90 before: two questions, within noise). Unanswerable refused 6/6. Refused answerable 3.
- Wrong: q026, q113, q121 (refused); q053 (partial figure); q104 (gave capex and investments, not total CAPEX; it was
  right before the prompt change); q114 (right company, wrong KLK mill figures).
- q053, q104, q114: first labelled yes by me, changed to no on a second review.
- Page check still fails for q034, q043, q048, q072, q083.

## Frozen configuration for the final test (do not change after the test is run)
- Chunks 1200/150; hybrid (BM25 + bge-small, RRF); top 10; no per-company search.
- `gemini-3.5-flash-lite`, temperature 0; the prompt in `plantrag/answer.py` including page markers.
- Same grading rules as dev. The test split has 35 questions and is run once.

## Final test results (run once, frozen configuration)
- Retrieval (31 answerable): R@1 0.35, R@3 0.58, R@5 0.65, R@10 0.81, MRR 0.51.
- Answers: correct 26/31; unanswerable refused 4/4; answerable refused 4/31; number on a cited page 18/19.
- Grading: 12 matched automatically; 15 graded first by an AI assistant (14 yes, 1 no) and then by me after seeing that result (see "Grading history").
  Labels are in `eval/answer_labels_test.csv`. q120 was first labelled yes, then changed to no on review (part of the
  answer was missing).
- Wrong: q058, q107, q116, q117 (refused), q120 (partial). In all five, search missed some of the evidence.
- Nothing may be tuned on these questions now.

## Grading history (full account, added after review)
- Dev: round 1 (86/90): I labelled 45 by hand; an AI review flagged q053, q101, q090 and I changed q053 and q101. Round 2
  (after the page-number fix): the AI review flagged q053, q104, q114 and I changed them from yes to no. Final dev split: 58 matched by code, 29 by hand.
  Without these changes dev would read 87/90.
- Test: an AI assistant graded the 15 unmatched answers first (14 yes, 1 no). I then graded them, having seen that result. My labels
  agreed on 14; on q120 I first said yes, then agreed on no (the grading rule says an answer missing part is wrong). Final 26/31;
  my first labels would have given 27/31. The AI first-pass labels are kept in `eval/answer_labels_test_ai_first_pass.csv`.
- The test split was run once through retrieval and once through answering (35 cache entries, one each).
  No prompt, top-k, chunking or model change was made after the first test run.
- Golden set: the new rows (q043-q131) were drafted by an AI assistant and I checked them against the PDFs.
- README claim corrected: page numbers are verified on all but 3 kept pages (2 IOI, 1 KLK), not on every page.

## CI gate
- GitHub Actions (`.github/workflows/ci.yml`) on every push: `pytest`, then `scripts/check_metrics.py`.
- The gate recomputes the headline numbers from the COMMITTED result CSVs and labels and fails if any is below
  `eval/expected_metrics.json`, or if the README no longer shows the expected figures. It does not re-run retrieval or
  the LLM (the report data is not in the repo), so it guards against silent drops and README drift, nothing more.
- The minimum numbers equal the current results. Raise them only when the system genuinely improves, and say why here.
- First run (commit 5422e3d) passed.

## Judge calibration plan (written before any judging)
Goal: find out whether an LLM can grade answers the way I do, measured by Cohen's kappa (agreement beyond chance).
- What gets graded: answerable questions where an answer was given and it is not an exact match (`to_grade` in
  `plantrag/answer_eval.py`). Refusals and invalid replies are decided by their status, not by a judge.
- Judges: the main judge is from a different model family than the answering model (a free Llama model on Groq or
  OpenRouter), because a model may favour answers written by its own family. Gemini is a second judge for comparison.
  Kappa is reported for each judge separately.
- Labels to compare against: mine. On the main dev run, 29 answers needed grading and only 3 were labelled "no" (q053, q104,
  q114), which is far too few. Extra, realistic wrong answers come from a deliberately weaker setting on dev
  (`scripts/run_weak_answers.py`, dense top 3 by default). I label those blind, before any judge output exists, in their
  own file. These answers are calibration material only, never system results.
- I will report how many "no" labels the calibration set has. With fewer than about 15, kappa is unreliable and I will say so.
- The judge prompt is written once from the grading rules above. If it is changed after seeing judge output, I will say
  so and report both versions.
- Test split: not used to tune anything. The test answers are not re-run.

## Judge calibration results (dev only, prompt fixed before judging)
What changed from the plan above, and why:
- Calibration set: I used `scripts/make_calibration_set.py` instead of `run_weak_answers.py`. It shows me only the
  question, the expected answer and the answer, in shuffled order, so nothing hints at the verdict while I label.
- The first weak setting (dense top 3) gave 70 answers but only 7 I labelled "no", so I added three weaker settings:
  dense top 1, BM25 top 1 and hybrid top 1. An answer already labelled (same question, same text) is not repeated.
- I planned to tune the prompt on part of the set and measure on the rest. With so few "no" labels I decided instead to
  fix the prompt once from the grading rules and never change it, and to measure on every labelled answer.
- Main judge: `openai/gpt-oss-120b` on Groq, not Llama. Groq retired its Llama models in August 2026. gpt-oss is still
  a different model family from the Gemini answerer, which is the point.

Calibration set: 123 answers, labelled blind by me before any judge ran: 106 yes, 17 no
(dense top 3: 7/70 no; dense top 1: 3/22; BM25 top 1: 4/24; hybrid top 1: 3/7).

| Judge | All 123 answers | 80 answers that are not an exact match |
|---|---|---|
| gpt-oss-120b (main, Groq) | 123/123 agree, kappa 1.00 | 80/80, kappa 1.00 |
| gemini-3.5-flash-lite (same family as the answerer) | 122/123, kappa 0.97 | 79/80, kappa 0.96 |

- Gemini's one disagreement (dense_top1 C028): I said wrong, it said correct, the lenient direction.
- The 80 non-exact answers are the honest figure: the 43 exact matches are easy for any judge.
- Limits: short factual answers checked against a known expected answer, which is a narrow task. It says nothing about
  judging long answers or judging without a reference. 17 "no" labels is still small: zero disagreements in 80 means
  the true disagreement rate is probably below about 4%, not zero. I am the only grader.
- Run: `python scripts/run_judges.py` (needs `GROQ_API_KEY` in `.env`). The labelled sheets and verdicts stay in
  `eval/calibration/`, which is not committed, like the other answer data.
- These weak-setting answers are calibration material only. They are not results of the system.

## Open items
- NEXT: comparison-question decomposition (dev only), then interview practice.
- Possible: let the main judge grade the dev answers that code cannot decide, instead of grading them by hand.
- Not planned unless there is lots of time: Neo4j graph layer, retrieval weak spots, demo page.
