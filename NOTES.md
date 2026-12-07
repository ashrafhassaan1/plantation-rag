# Development log

This is the engineering record behind the README: what I investigated, what I tried, what failed, and why the
system looks the way it does. Sections follow the order the work was done. The numbers here are the measured ones;
anything not recorded here should not be quoted.

**Picking the work up again:** read README.md "Status", activate the venv, run `python -m pytest -q tests`, then continue with
"Next steps" at the bottom.

## 1. Problem and objectives

Answer factual questions about the FY2025 annual reports of KLK (274 PDF pages), IOI (147) and SD Guthrie (126),
with a citation to the printed page a reader can open, and refuse when the reports do not contain the answer.

Objectives I set at the start:
- Measure retrieval on its own before adding an LLM, so a wrong answer can be traced to search or to generation.
- Use a golden set with evidence sentences, a dev/test split, and a held-out test run done once.
- Use free tools only (local embeddings, BM25, free-tier LLM APIs).

## 2. Parsing and cleaning

**Two-page spreads.** IOI (1587 x 624) and SD Guthrie (1191 x 842) print two pages side by side on every PDF page;
KLK uses single pages. Each spread is split into a left and a right half so that every chunk belongs to real
printed pages.

**Printed page numbers.** Citations must use the page a reader sees, and the PDF page number is not it. The offset
differs per report (for the spread reports, printed page = 2 x PDF page - 4 on the left half and - 3 on the right;
KLK is PDF page - 2). The number sits at the top in IOI, at the bottom in SD Guthrie, and moves between narrative and
financial pages in IOI, and table digits near the edges look like page numbers. A fixed position rule would not work,
so the offset is found by voting: each page reports the number at its edge minus its running index, the most common
offset wins, and pages whose number is not seen at the edge are flagged `number_verified = false`. Divider pages with
no number (for example KLK p.50) take the number from their neighbours and stay flagged. In the first parsing pass
the number was confirmed on 92% (IOI), 96% (KLK) and 96% (SD Guthrie) of pages; on the cleaned, kept pages it is
confirmed on all but 3 (2 IOI, 1 KLK).

**Which pages to keep.** Pages are kept or dropped by printed-page ranges taken from each report's contents page
(front matter and notes to the accounts are dropped).

**Repeated navigation text.** IOI repeats a 19-line menu block on its financial pages. It is removed by matching the
exact line sequence, because a single word like "Group" is also a real table header. On narrative pages the menu
appears in a different format that the cleaner does not catch.

**Extraction limits I accepted for the baseline.** Tables lose their structure (every cell on its own line, Group and
Company columns mixed, for example the IOI balance sheet on p.158); chart pages become a jumble of axis numbers;
infographic pages come out with repeated lines in scrambled order. I kept plain text deliberately so that a
table-aware version could be measured against it later.

**Short pages.** Some real pages are only 300 to 600 characters (IOI p.18, the Chairman's page), so there is no
length cutoff; the chunker merges them with their neighbours.

**Debugging note.** A page-number check once failed because I looked for "equity and liabilities" on IOI p.159. The
numbering was fine: the balance sheet is on p.158, and I had taken 159 from a messy text dump. Lesson: verify
against the page itself, not only against extracted text.

## 3. Chunking

- 1200 characters, 150 overlap, never across a gap in kept pages. 1700 chunks in total (IOI 575, KLK 580,
  SD Guthrie 545). The size was chosen by measurement (section 4).
- bge-small-en-v1.5 reads about 512 tokens, and number-heavy text uses many tokens per character, so a long table
  chunk may be truncated silently. This was one reason to test chunk sizes.
- Later, each chunk also stores the printed page of every line (`line_pages`), to fix page citations (section 8).

## 4. Retrieval: architecture and experiments

**Architecture.**
- BM25 over normalised word tokens.
- Dense: bge-small-en-v1.5 with the query prefix "Represent this sentence for searching relevant passages: ".
- Hybrid: reciprocal rank fusion (k = 60) of the BM25 and dense rankings.

**Scoring.** My first baseline counted a hit if the chunk was on the right page. That was too generous: a chunk can be
on the right page and not contain the fact. All later numbers use strict scoring: right company AND contains the
evidence sentence.

### Exploratory experiments on the first 42 questions
With 42 questions one question is about 2.4 points, so I treated small differences as noise from the start. These
questions were used for tuning, which is why they are all in dev later.

| Experiment | Result |
|---|---|
| Dense / hybrid at 1200 | R@10 0.76 / 0.86 (hybrid R@1 0.36, R@5 0.71, MRR 0.52) |
| Chunk size 600 / 2000 (hybrid) | R@10 0.76 / 0.71, worse than 1200 |
| Stemming | no useful gain |
| Cross-encoder reranker | R@5 0.76, R@10 0.83; 7.4 s median per query on CPU: too slow for the gain |
| Context header on each chunk | R@5 0.79 (+8 points), R@10 0.86; helped SD Guthrie questions q028-q030 |
| Company routing as a filter | no gain (41/42 companies detected, still no improvement) |
| Pool ceiling | top-30 = 0.88, top-50 = 0.93 |

What each experiment showed:
- **Baseline.** Dense only with page scoring: R@1 0.33, R@10 0.79, MRR 0.51; name-and-role questions weakest.
  With strict scoring dense was R@1 0.26, R@5 0.62, R@10 0.76, MRR 0.43.
- **Hybrid** found about 4 more questions in the top 10 than dense. BM25 rescued list-style pages such as SD Guthrie's
  "Group at a Glance", but fusion sometimes lost that (q030 fell from BM25 rank 1 to hybrid rank 44), because RRF
  favours chunks that appear in both lists.
- **Chunk size.** 1200 was best on every metric except R@1 (tied with 600). Smaller chunks did not fix the stubborn
  questions, which ruled out my hypothesis that short facts were diluted in large chunks; other questions started
  failing instead. Dense R@10 dropped from 0.76 at 1200 to 0.60 at 2000 (possibly the 512-token limit; not verified).
- **Stemming and stopwords.** Stemming alone made BM25 worse (R@10 0.76 to 0.69); with stopword removal BM25 improved
  (0.76 to 0.81), but hybrid R@10 dropped from 0.86 to 0.83 and no new question was found. Inconclusive; kept plain
  BM25. My guess that auditor questions failed on "AUDITORS" vs "auditor" was only partly right.
- **Reranker** (cross-encoder/ms-marco-MiniLM-L-6-v2 on the hybrid top 30): +6 / -4 questions at top 5 and +1 / -2 at
  top 10, within noise, at 7.4 s per query (13 s for a pool of 50) on a free CPU. Rejected.
- **Pool ceiling.** Hybrid's top 50 holds the evidence for 39 of 42. The three outside it (KLK auditor q010, IOI
  auditor q027, IOI audit committee chair q026) are all on corporate-information pages, so no reranker can help them.
- **Chunk inspection.** For q026 and q027 the chunk lacks the company name. My first check for this was a substring
  test, so "ioi" matched inside "ioigroup.com" and overstated the match. For q010, q028 and q030 the fact is a small
  part of a chunk about something else.
- **Context header** ("IOI Corporation Berhad (IOI) Annual Report 2025" prepended to each chunk's searchable text;
  evidence still checked on the original text). +3 at R@5, -3 at R@3, tied at R@10, and it hurt dense search.
  Not adopted.
- **Predictions that measurement proved wrong.** I expected the header to fix q026/q027; it fixed SD Guthrie
  q028-q030 instead (ranks 40, 16, 44 to 4, 2, 1). I then hypothesised that the header acts as a soft company filter
  and tested routing by detected company: routing did not reproduce the gain, so that hypothesis was wrong too.

**Decision to stop tuning.** Every change moved one to three questions, within noise, and I had compared well over a
dozen configurations on the same 42 questions, which amounts to tuning on the test set. I kept plain hybrid at 1200
with no reranker and moved to a larger golden set with a held-out split. (Embedding the 1200-character chunks with
headers took 19 minutes on Colab's CPU; a GPU runtime is worth using for re-embedding.)

## 5. Evaluation set and methodology

### Golden set v2 (131 questions)
- 96 dev / 35 test. The first 42 are all dev. The 89 new questions (q043-q131) were split 60/40 by category
  (seed 42), giving a test split of 31 answerable and 4 unanswerable questions.
- Categories: number 64, narrative 23, name_role 12, comparison 10, unanswerable 10, relationship 6, other 6.
- Evidence format: `company p.N: sentence`, several joined by ` || `. Unanswerable: `ABSENT[company]: term`.
- **How rows were produced and verified.** The new rows were drafted with an AI assistant from the cleaned report
  text. Verification has two levels, which should not be confused:
  - Automatic: `scripts/validate_golden.py` checks that every evidence sentence appears on its stated printed page of
    the cleaned text, and that every unanswerable term is absent from that company's report. 131/131 pass.
  - Manual, against the PDFs: 89 rows (the first 42, the whole test split, and all comparison and unanswerable rows).
    The other 42 dev rows were spot-checked only. The `reviewed` column records this (89 `yes`, 42 `no`).
- The absence check for unanswerable rows is a single-term search, which is weak; doubtful ones need a manual PDF search.
- Corrections made while building it: a KLK Indonesia-hectares question I had earlier rewritten as a percentage
  question (57%, p.28) because I believed the report never gives the hectares. It does (168,563 ha, KLK p.29); q043
  restores it. Rewordings: q030 "In how many countries does SD Guthrie operate?"; q131 "...for the year ending
  31 December 2026?".
- Report quirk: SD Guthrie p.2 says "3,755 million metric tonnes" where "thousand" is meant. Not usable as an answer.

### Noise rule
One question is worth about 1.1 points on dev and about 2.9 on test. I ignore smaller differences.

### Dev baseline on golden set v2 (90 answerable)
Dense R@1 0.26 / R@10 0.69 / MRR 0.40. BM25 0.37 / 0.79 / 0.51. Hybrid 0.37 / 0.83 / 0.52.
- Hybrid beats dense clearly. Over BM25 it gains only 4 points at R@10 (about 4 questions) with equal MRR: the
  reports are full of exact terms (BDO PLT, landbank), so BM25 alone is close on this corpus.
- Hybrid misses 15 in the top 10: five name_role (q010, q026, q027, q064, q105), the SD Guthrie summary-page numbers
  (q028, q029, q030, q090), q048, q053, q073 and comparisons q114, q118, q119.
- name_role is weakest (R@1 0.00, R@10 0.50 for hybrid).

### Refactor check
The experiment scripts were consolidated into one package (`plantrag/`) with numbered pipeline scripts and a pytest
suite. To confirm the refactor changed no behaviour, I reproduced the BM25 dev numbers exactly (0.37 / 0.60 / 0.68 /
0.79 / 0.51), and hybrid dev on my PC reproduced the baseline (R@1 0.37, R@3 0.61, R@5 0.70, R@10 0.83, MRR 0.52).

## 6. Comparison questions: per-company search (failed approach)

Idea: when a question names two or more companies, search each company's chunks separately with the ORIGINAL
question and interleave the results. No LLM is involved; this is a retrieval-only change, measured with retrieval
metrics (`eval/results_1200_hybrid_percompany_dev.csv`). It is a different experiment from the LLM-based
decomposition in section 13, and its numbers should not be mixed with that section's answer accuracy.
- BM25 only, comparison questions (first trial; this run's result file was not kept): all-evidence recall@10 stayed 0.00. The comparison wording ("higher", "larger", "which operates more")
  does not match the fact sentences, so the evidence ranks badly even inside its own company (q113 KLK revenue ranks
  179 within KLK's results; q118 SD Guthrie landbank 193).
- Hybrid with per-company search (dev, 90): R@1 0.36, R@3 0.61, R@5 0.70, R@10 0.84, MRR 0.51, about one question
  from plain hybrid, so noise. On the 6 answerable dev comparisons (retrieval, not answers), at least one fact in the top 10
  went from 3/6 to 4/6, but all facts in the top 10 stayed at 1/6.
- Conclusion: the problem is the query wording, not the merge. The fix to try is rewriting a comparison into one
  single-company question per company (section 13). Per-company search was not adopted.

## 7. LLM integration and answer generation

**Model call (`plantrag/llm.py`).**
- `gemini-3.5-flash-lite` (overridable with `PLANTATION_LLM`), temperature 0.
- Replies cached in `data/llm_cache/`, keyed on model + prompt + temperature, so evaluation runs are repeatable and
  the free quota is not spent twice. Deleting the folder forces fresh calls.
- Retries on 429 and 503, waiting 2, 4, 8, 16, 32 seconds.
- The API call is injectable, so tests use a fake model and need no key. Real-call smoke test on my PC: "Say hello in
  five words." returned a five-word reply.

**Answering (`plantrag/answer.py`).**
- Hybrid search, top 10 passages, chosen from dev retrieval (R@10 0.83 vs R@5 0.70), not tuned on answers.
- The model must reply in JSON with `found`, `answer` and `citations`; it is told to use only the passages, not to
  move facts between companies, to keep units, and to set `found` to false rather than guess.
- Status is `answered`, `not_stated` (refusal) or `invalid` (unreadable reply, or a citation to a passage or page
  that was not sent; the answer is then withheld).
- Limit of the citation check: it proves the cited passage and page were sent, not that they support the answer, and
  with multi-page chunks it cannot tell which page inside the range holds the fact.
- Smoke test on 2 questions with real Gemini: KLK landbank gave 355,828 hectares, p.28 (matches golden q002); an Apple
  share-price question was refused. Not a measurement.

**Test count over this phase:** 29 tests after the LLM wrapper, 43 after answering, 52 after answer evaluation.

## 8. Answer evaluation and the page-citation bug

### Method (`plantrag/answer_eval.py`)
- Code marks an answer correct only if it equals the expected answer after spelling normalisation; every other given
  answer is labelled by hand with `scripts/grade_answers.py` (`eval/answer_labels_dev.csv`). Refusals and invalid
  replies to answerable questions count as wrong.
- Grading rules, written before grading:
  - yes: same fact as expected (value or name, unit, company). A full sentence is fine; so is rounding that gives the
    expected figure.
  - no: different value, name or unit; part of the answer missing; or an added statement that contradicts it.
  - comparison: the choice and any figures given must be right.
  - If the expected answer itself looks wrong, skip and check the PDF.
- Dry run with a fake model: evidence in the 10 passages for 75/90, consistent with retrieval R@10 0.83.
- "Cited the evidence sentence" can undercount good citations: in a 5-question trial q004 cited KLK p.40, which also
  states 13.9 years, while the golden evidence is on p.37. The trial is not a result to quote.

### First full dev run (gemini-3.5-flash-lite, hybrid top 10)
- Before grading: 42 of 90 matched automatically, 45 needed a label, 3 refused (q026, q113, q121). All 6 unanswerable
  questions refused. 87 of 87 answers passed the format and citation check.
- Evidence in the 10 passages for 75/90 (ANY evidence item, so it overstates multi-evidence questions); 56 of 87
  answers cited a golden evidence sentence (can undercount).
- After grading: correct 86/90. Wrong: q026, q053, q113, q121, all because search did not put all the needed evidence
  in the 10 passages. q026, q113 and q121 were refused; q053 gave part of the figure (RM60.0 million instead of
  RM187.5 million). Labels corrected after review: q053 to no, q101 to yes (see section 10).

### Bug: cited page numbers were often wrong
- Symptom: of 66 answers containing a number, only 46 had a number from the answer on a cited page. The other 20 had
  it on another page of the same passage (automatic text match, so a loose check).
- Why the existing check missed it: the citation check passed 87/87 because it only verifies that the cited page is
  inside the passage's page range. So 87/87 is not citation accuracy.
- Cause: a passage can span several pages and the prompt gave only the range, so the model had to guess the page.
- Fix: each chunk stores the printed page of every line (`line_pages`) and the prompt marks each page start with
  `[page N]`. The rebuilt chunks are identical apart from that field and hybrid dev retrieval is unchanged (R@10 0.83,
  MRR 0.52), so any change in answers comes from the prompt alone. A data folder built before this needs
  `python scripts/03_chunk.py 1200` again.
- Result: number found on a cited page 46/66 before, 60/65 after. Correct answers 84/90 (86/90 before: two questions,
  within noise). Unanswerable refused 6/6; answerable refused 3.
- Why fewer answers needed a hand label after the fix (29 instead of 45): the re-run with the new prompt gave
  different answer text for 31 of the 96 dev questions, often shorter (for example "57%" instead of a full sentence).
  17 answers became exact matches and 1 stopped matching, so exact matches went from 42 to 58 and hand labels from
  45 to 29 (87 answered in both runs). Labels are keyed on question id plus answer text, which is why
  `eval/answer_labels_dev.csv` holds 56 labels covering answer texts from both runs. Checked against
  `eval/answers_dev.csv` and `eval/answers_dev_before_page_fix.csv`.
- Wrong after the fix: q026, q113, q121 (refused); q053 (partial figure); q104 (gave capex and investments, not total
  CAPEX; it was right before the prompt change); q114 (right company, wrong KLK mill figures). q053, q104 and q114
  were first labelled yes, changed to no on a second review. The page check still fails for q034, q043, q048, q072, q083.
- Pre-fix results are kept: `eval/answers_dev_before_page_fix.csv`, `eval/answer_labels_dev_before_page_fix.csv`.
  The pre-fix CSV has no `number_on_cited_page` column values; recomputing that check from its citations and the
  cleaned pages gives 46/66, matching the figure above (and 60/65 dev, 18/19 test for the committed runs).

## 9. Held-out test run

**Frozen configuration** (fixed before the test split was touched, not changed after): chunks 1200/150; hybrid
(BM25 + bge-small, RRF); top 10; no per-company search; `gemini-3.5-flash-lite`, temperature 0; the answer prompt in
`plantrag/answer.py` with page markers; the same grading rules as dev. The test split (35 questions) is run once.

**Results:**
- Retrieval (31 answerable): R@1 0.35, R@3 0.58, R@5 0.65, R@10 0.81, MRR 0.51.
- Answers: correct 26/31; unanswerable refused 4/4; answerable refused 4/31; number on a cited page 18/19.
- Wrong: q058, q107, q116, q117 (refused), q120 (partial). In all five, search missed some of the evidence.
- Grading: 12 matched automatically; the other 15 were graded as described in section 10. Labels:
  `eval/answer_labels_test.csv`.
- The test split was run once through retrieval and once through answering (35 cache entries, one each). No prompt,
  top-k, chunking or model change was made after that run, and nothing may be tuned on these questions.

## 10. Grading history and evaluation independence

AI assistance was part of the grading process, and that limits how independent the answer numbers are. The full record:
- **Dev labels.** Round 1 (86/90): I labelled 45 answers by hand; an AI review of my labels flagged q053, q101 and
  q090, and I changed q053 and q101. Round 2 (after the page fix): the AI review flagged q053, q104 and q114, and I
  changed them from yes to no. Final dev split: 58 matched by code, 29 labelled by hand (fewer than round 1's 45 because the re-run answers
  matched the expected text more often; see section 8). Without these changes dev
  would read 87/90 instead of 84/90.
- **Test labels.** An AI assistant graded the 15 unmatched test answers first (14 yes, 1 no). I graded them after
  seeing that result. My labels agreed on 14; on q120 I first said yes, then agreed on no, because the rule says an
  answer missing a part is wrong. Final 26/31; my first labels would have given 27/31. The first-pass labels are kept
  in `eval/answer_labels_test_ai_first_pass.csv`.
- **Golden set.** The new rows were drafted with an AI assistant; 42 dev rows were only spot-checked (section 5).
- An independent human grader on the 15 unmatched test answers would remove the main limit.
- Documentation correction made during this review: page numbers are verified on all but 3 kept pages (2 IOI, 1 KLK),
  not on every page as the README once said.

## 11. CI gate

- GitHub Actions (`.github/workflows/ci.yml`) on every push: `python -m pytest -q tests`, then `scripts/check_metrics.py`.
- The gate recomputes the headline numbers from the committed result CSVs and labels and fails if any is below
  `eval/expected_metrics.json`, or if the README no longer shows the expected figures. It does not re-run retrieval or
  the LLM (the report data is not in the repo), so it guards against silent drops and README drift, nothing more.
- The minimums equal the current results. Raise them only when the system genuinely improves, and record why here.
- First run (commit 5422e3d) passed.

## 12. LLM judge calibration (dev only)

**Goal:** find out whether an LLM can grade answers the way I do, measured by Cohen's kappa (agreement beyond chance).

**Plan, written before any judging:**
- Only answers that were given and are not an exact match get judged (`to_grade` in `plantrag/answer_eval.py`).
  Refusals and invalid replies are decided by status.
- The main judge comes from a different model family than the Gemini answerer, because a model may favour answers
  from its own family. Gemini is a second judge for comparison. Kappa is reported per judge.
- The main dev run had only 3 "no" labels among 29 graded answers (q053, q104, q114), far too few. Realistic wrong
  answers come instead from deliberately weak retrieval on dev, labelled blind by me before any judge output exists.
  These answers are calibration material, never system results.
- Report the number of "no" labels; with fewer than about 15, kappa is unreliable.
- The judge prompt is written once from the grading rules. If it were changed after seeing judge output, both
  versions would be reported. The test split is not used.

**What changed during execution, and why:**
- Calibration sheets come from `scripts/make_calibration_set.py` rather than `scripts/run_weak_answers.py`: it shows
  only the question, the expected answer and the answer, in shuffled order, so nothing hints at the verdict.
- Dense top 3 gave 70 answers but only 7 "no", so I added dense top 1, BM25 top 1 and hybrid top 1. An answer already
  labelled (same question, same text) is not repeated.
- I had planned to tune the prompt on a 40% "tune" part and measure on the rest. With so few "no" labels I fixed the
  prompt once from the grading rules, never changed it, and measured on every labelled answer.
- Main judge: `openai/gpt-oss-120b` on Groq instead of Llama, because Groq retired its Llama models in August 2026.
  It is still a different family from the answerer.

**Results.** 123 answers labelled blind before any judge ran: 106 yes, 17 no (dense top 3: 7/70 no; dense top 1:
3/22; BM25 top 1: 4/24; hybrid top 1: 3/7).

| Judge | All 123 answers | 80 answers that are not an exact match |
|---|---|---|
| gpt-oss-120b (main, Groq) | 123/123 agree, kappa 1.00 | 80/80, kappa 1.00 |
| gemini-3.5-flash-lite (same family as the answerer) | 122/123, kappa 0.97 | 79/80, kappa 0.96 |

- Gemini's one disagreement (dense_top1 C028): I said wrong, it said correct, the lenient direction.
- The 80 non-exact answers are the meaningful figure; the 43 exact matches are easy for any judge.
- Limits: short factual answers against a known expected answer is a narrow task; this says nothing about long
  answers or reference-free judging. 17 "no" labels is small: zero disagreements in 80 means the true disagreement
  rate is probably below about 4%, not zero. I am the only human grader.
- Run with `python scripts/run_judges.py` (needs `GROQ_API_KEY`). Sheets and verdicts stay in `eval/calibration/`,
  which is not committed.

## 13. Comparison-question decomposition (dev-only experiment, after the test run)

**Design.** This is a separate experiment from the per-company search in section 6, and it is measured on answers,
not retrieval. Because section 6 showed the comparison wording was the problem, a question naming two or more
companies is rewritten by the model as one plain
question per company ("What is the revenue for KLK for its latest financial year?"). Each sub-question is searched
only in that company's chunks, each company gets an equal share of the passages (5 + 5 for two companies, 4 + 4 + 4
for three), and the ORIGINAL question goes to the unchanged answer prompt with those passages.
- Code decides when to split (two or more companies named); the model only writes the sub-questions. If its reply is
  unusable, each company is searched with the original question. The fallback was not needed on any dev question.
- Only the 6 dev comparison questions name two or more companies, so the other 90 dev answers are identical.
- Code: `plantrag/decompose.py`; run with `python scripts/evaluate_answers.py --decompose` (writes
  `eval/answers_dev_decomposed.csv`; new labels in `eval/answer_labels_dev_decomposed.csv`). The script refuses
  `--decompose` on the test split.

**Results** (dev, my labels, given before any discussion of the answers):

| | Comparison questions correct (6) | All dev answerable correct (90) |
|---|---|---|
| Before (frozen configuration) | 3 / 6 (q115, q118, q119) | 84 / 90 |
| With decomposition | 4 / 6 (q114, q115, q118, q119) | 85 / 90 |

- Fixed: q114 (now "SD Guthrie 63 vs KLK 34"; before, wrong KLK mill figures).
- Worse in kind: q113 was refused before and is now answered WRONGLY. KLK's group revenue (RM25.02 billion) is in a
  key-indicators table broken into single words (chunk `klk_2025_00002`); the KLK sub-question retrieved segment
  revenue passages, and the model summed segment figures and said IOI was higher. A confident wrong answer is worse
  than a refusal, so this counts against the method.
- Still refused: q121. The KLK passage naming Indonesia (p.28, "spread across Malaysia ..., Indonesia ... and
  Liberia") did not reach KLK's 4 passages; the sub-question asks for "non-Malaysian countries", which the text never says.
- 6 questions means one question is about 17 points, and +1 overall is within noise. My reading: it fixes some
  comparisons and introduces a new failure; it is not a measured improvement.
- I did not tune the passage share or the planner prompt on these 6 questions.
- **Status:** an option (`--decompose`), not part of the frozen configuration. The test split was NOT re-run; the
  test results in section 9 are those of the frozen configuration. CI minimums are unchanged.

## 14. Query rewriting into report wording (dev-only retrieval experiment, after the test run)

**Why.** I looked at the 15 dev questions whose evidence was not in the hybrid top 10. They fell into three groups:
- Corporate-information pages (q010, q026, q027, q064, q105, and comparison q119): lists of names under formal
  labels. The questions use everyday words the page does not ("chairs" vs "(Chairman)", "firm"/"auditor" vs
  "AUDITORS"), BM25 has no stemming, and two IOI p.88 chunks never say "IOI".
- Tables and infographics (q028, q029, q030, q073, and q113 from section 13): one cell per line, so there are almost
  no sentence words to match.
- A fact inside a chunk about something else (q048, q053, q090), ranked 14 to 38.

The common cause is a word mismatch between the question and the page, so I tried rewriting the question rather
than changing the chunks (a company-only chunk header had already tied in section 4).

**Design.** The model rewrites each question as one search query in the wording a report page
would use (formal titles, headings, table labels, singular and plural forms). The original question is still
searched; the two hybrid rankings are fused with RRF. If the reply is unusable, the original ranking is kept. The
prompt is generic: it names no headings or terms from the golden set, and I wrote it once and did not change it after
seeing results. The code (`plantrag/rewrite.py`, a `--rewrite` option for `scripts/evaluate.py`) and the result
file with every rewritten query are on the [`chunk-labels` branch](https://github.com/ashrafhassaan1/plantation-rag/tree/chunk-labels), not on main. The model rewrote 89 of 90 questions;
q054 fell back to the original.

**Results** (dev, 90 answerable, strict scoring):

| Dev retrieval | R@1 | R@3 | R@5 | R@10 | MRR | Not in top 10 |
|---|---|---|---|---|---|---|
| Hybrid (frozen) | 0.37 | 0.61 | 0.70 | 0.83 | 0.52 | 15 |
| Hybrid + rewrite | 0.34 | 0.63 | 0.72 | 0.88 | 0.53 | 11 |

- Entered the top 10: q029 (16 to 9), q053 (20 to 7), q064 (12 to 7), q090 (14 to 4), comparison q114 (16 to 7).
- Left the top 10: q061 (8 to 13). Comparison q119 got worse (69 to outside the top 100).
- Rank 1: 4 gained (q016, q065, q070, q106), 6 lost (q001, q007, q021, q034, q115, q121), hence the lower R@1.
- The pages I aimed at mostly still fail: of the 6 corporate-information questions only q064 entered the top 10.
  q010 (89 to 17) and q027 (65 to 28) moved up but stayed out; q026 and q105 are still outside the top 100.

**My reading.** Net +4 questions at R@10 (about 4 points) is just above my noise line of about 3 points, R@1 went down,
and the rewritten queries are long keyword lists with guessed synonyms, which helps recall but dilutes the top
ranks. The gains came mostly from number questions, not the corporate-information pages that motivated the
change. I chose this fix after looking at the dev misses, and the test split is closed, so there is no held-out
check. It also costs one extra model call per question. I do not claim it as a measured improvement.
- **Status:** kept on the experiment branch, not merged into main or the frozen configuration. Answer accuracy with it
  was not measured.
  The test split was NOT re-run. CI minimums are unchanged.
- What it suggests: the corporate-information failures are on the chunk side (list pages with no company name or
  section label in the text), so a query-side fix cannot reach them.

### Follow-up: section labels on chunks (dev only)

**Design.** Each chunk's BM25 text gets the company's full name and the report section(s)
its pages belong to, for example "IOI Corporation Berhad (IOI). Section: Corporate Information". The section map
(112 entries) was transcribed from each report's contents page; for 110 entries the title words appear on the start
page (the other two: a page that is not kept and a table-only page). This differs from the company-only header in
section 4: it adds section titles, and only BM25 sees it, so embeddings are unchanged and nothing was re-embedded.
Evidence is still checked on the original chunk text. The code (`plantrag/sections.py`, a `--labels` option) and
result files are on the [`chunk-labels` branch](https://github.com/ashrafhassaan1/plantation-rag/tree/chunk-labels).

**My prediction before running:** labels alone would change little, because questions rarely use section names;
labels plus the rewrite were more likely to lift the corporate-information questions.

| Dev retrieval (90) | R@1 | R@3 | R@5 | R@10 | MRR | Not in top 10 |
|---|---|---|---|---|---|---|
| Hybrid (frozen) | 0.37 | 0.61 | 0.70 | 0.83 | 0.52 | 15 |
| Hybrid + labels | 0.36 | 0.60 | 0.71 | 0.83 | 0.51 | 15 |
| Hybrid + rewrite | 0.34 | 0.63 | 0.72 | 0.88 | 0.53 | 11 |
| Hybrid + labels + rewrite | 0.30 | 0.62 | 0.72 | 0.88 | 0.49 | 11 |

- Labels alone: 3 questions entered the top 10 (q029, q090, q114) and 3 left (q011, q013, q113). No net change.
  The SD Guthrie "Group at a Glance" questions moved up (q028 40 to 26, q029 16 to 7, q030 44 to 17), as the header
  did in section 4, but none of the corporate-information questions was fixed (q010 89 to 91, q027 65 to 46).
- Labels plus rewrite against rewrite alone: q061 entered, q113 left, and rank 1 got worse (R@1 0.34 to 0.30).
- q026 and q105 are outside the top 100 in all four configurations.
- The first prediction held; the second was wrong. My guess (not verified) is that the labels also help competing
  chunks: the Audit and Risk Management Committee Report pages now carry that title too, and they use the same words
  as q026 far more often than the one-line entry on the corporate-information page.

**Decision.** Labels are not adopted and not combined with the rewrite. The code and result files stay on the
`chunk-labels` branch so these numbers can be reproduced, and main stays lean. The test split was NOT re-run; CI minimums are unchanged. I am stopping retrieval tuning here: four
approaches on these pages (company header, routing, rewrite, section labels) moved one to four questions each, and
continuing would mean fitting the dev set. The remaining misses are recorded as a known limitation.

## 15. Lessons so far

- Measuring retrieval separately paid off: every wrong test answer traces back to evidence missing from the top 10.
- On a small set, most "improvements" are noise. Writing down predictions before measuring caught several wrong ones.
- A check that passes 100% (87/87 citations) can hide a real bug; the page-citation problem only showed up with a
  second, stricter measure.
- A refusal is a better failure than a confident wrong answer, and a change that converts one into the other (q113)
  should count against it.
- A fix should be checked on the questions that motivated it, not only on the total: query rewriting raised dev
  R@10, but mostly through other questions (section 14).

## 16. Current limitations and next steps

Known weak spots: corporate-information pages (auditor, committee chair, board roles), SD Guthrie's "Group at a
Glance" figures, tables extracted as single words, and comparison questions. Neither query rewriting nor section
labels (section 14) fixed the corporate-information pages.

- Done: MIT licence added (covers the code only; the annual reports are the companies' material).
- Done: live demo website (section 17).
- NEXT: resume bullets and interview practice.
- Possible, if revisited: extract the corporate-information pages into a small role -> name table and look facts up
  there, rather than search for them. This would need new questions to evaluate it fairly.
- Possible: let the main judge grade the dev answers that code cannot decide, instead of grading them by hand.
- Not planned unless there is lots of time: Neo4j graph layer, other retrieval weak spots.

## 17. Demo website (Streamlit Community Cloud)

Live at https://plantation-rag.streamlit.app/. The code is in `app/`; nothing in `plantrag/` or `eval/` changed.

- **Same configuration as the evaluation.** The page calls `answer_question` with the hybrid retriever, top 10 and
  no decomposition, so what a visitor sees is the system the README numbers describe. Comparison questions across
  all three companies are therefore still weak there (a question about all three founding years is refused).
- **Where the index comes from.** The chunk file is close to the full text of the three reports, so I did not
  commit it. I considered three options: download the PDFs from the company websites and rebuild the index at
  startup (no copy kept, but about a minute slower and it breaks if a link moves), commit the chunk file (fast, but
  republishes the reports, against my licence note), or keep the two index files in a private Hugging Face dataset.
  I chose the private dataset. The app checks the SHA-256 fingerprint of both files and refuses to start if either
  differs from the evaluated one.
- **Hosting.** I planned a Hugging Face Space, but on my account Docker Spaces are now paid and the free CPU tier is
  not offered, so the page runs on Streamlit Community Cloud instead. The trade-off is that the app sleeps after
  12 hours without visitors and the next visitor waits about a minute.
- **Fast first view.** The page and six example questions (dev questions only, never test) appear at once: their
  answers are saved in `app/examples.json` and must equal the answers in `eval/answers_dev.csv`. bge-small loads in
  a background thread, so only a typed question waits for it.
- **Protecting the free Gemini quota.** Questions are limited to 300 characters; a cached reply costs nothing;
  each visitor gets 5 new questions and the whole app 100 a day (`DEMO_DAILY_LIMIT`); a 429 from Gemini is retried
  once and then shown as a friendly message.
- **Tests.** `tests/test_demo_app.py` covers the limits, the fingerprint check and the background loader, and checks
  that every number shown on the page appears in this README.
