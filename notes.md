# Project notes: what I found and what went wrong

## Parsing and cleaning

### Two reports are two-page spreads
IOI (1587 x 624) and SD Guthrie (1191 x 842) have two printed pages side by side on every PDF page. KLK is normal single pages. I split each spread into a left and a right half so every chunk belongs to exactly one printed page.

### Printed page numbers differ from PDF page numbers
For the two spread reports, printed page = 2 x PDF page - 4 (left half) or - 3 (right half). KLK is PDF page - 2. I find the offset by letting every page vote on it, then check each page against it. Number confirmed on 92% (IOI), 96% (KLK) and 96% (SD Guthrie) of pages. Citations use printed page numbers, so they match what a person sees in the report.

### Page numbers sit in different places in each report
IOI prints them at the top, SD Guthrie at the bottom, and IOI moves them between narrative and financial pages. A fixed position would not work. Other digits near the edges (table values) look like page numbers, so the vote-and-verify approach was needed.

### Divider pages have no number
Pages such as KLK printed p.50 (start of the Sustainability section) carry a mini contents list and no page number. I give them the number from their neighbours and flag them as unverified.

### Repeated navigation menu text (IOI)
IOI prints a menu block (Group Overview, Key Messages, Strategic Value Creation...) on its financial pages. I removed it by matching the exact 19-line sequence, because a single word like "Group" is also a real table header. On narrative pages the menu appears in a different format, for example "Annual Report 2025 Governance Financial Report Additional Information 97 IOI CORPORATION BERHAD", and my cleaner does not catch that yet.

### Decorative and infographic pages
Slogan pages (IOI PDF page 10) contain no facts. Infographic pages (IOI PDF page 20) come out with lines repeated three times and the labels in scrambled order.

### Tables lose their structure
Every cell of a table lands on its own line, so "Share capital" is no longer connected to its numbers, and Group and Company columns are mixed together (IOI balance sheet, printed p.158). Chart pages are worse: KLK p.33-34 (planted area chart) became a jumble of axis numbers. I am keeping plain text as the baseline on purpose, so a table-aware version can later be measured against it.

### Very short pages
Some real content pages are only 300 to 600 characters (IOI p.18 is the Chairman's page). A length cutoff would delete useful pages, so I keep them and let the chunker merge them with their neighbours.

### My own mistake: wrong test page
I checked page numbers by looking for "equity and liabilities" on IOI p.159, and it failed. The page was fine. I had picked 159 from a messy text dump, and the balance sheet is actually on p.158. Lesson: verify against the page itself, not just against extracted text.

### Embedding model limit
bge-small-en-v1.5 reads at most about 512 tokens. Number-heavy table text uses many tokens per character, so a 1200-character chunk of a table may be cut off silently. Another reason to test chunk sizes.

## First search results (plain vector search, chunk size 1200, k=5)

### "Who is the Chairman of IOI Corporation?"
The right chunk (p.18-19, Tan Sri Peter Chin Fah Kui, Non-Independent Non-Executive Chairman) came 3rd. Ranked above it were director and management profiles that repeat the company name often. Right chunk, wrong rank.



### Chunk size comparison (hybrid search, strict scoring, 42 questions)
Hybrid at 600 characters: R@1 0.36, R@5 0.67, R@10 0.76, MRR 0.50. At 1200: 0.36, 0.71, 0.86, 0.52. At 2000: 0.29, 0.64, 0.71, 0.46. 1200 was best on every metric except R@1, where it tied with 600. 1200 is about 4 questions ahead of 600 at R@10 and about 6 ahead of 2000. Exploratory: all three sizes were scored on the same 42 questions.

### Smaller chunks did not fix the stubborn questions
The hypothesis that short facts get diluted inside large chunks was not supported. At 600 characters the SD Guthrie "Group at a Glance" questions (q028 to q030) and the IOI auditor and committee questions (q026, q027) were still missed or ranked low, and a different set of questions began failing instead (q033, q035 for dense, q011, q015).

### Dense search got worse with bigger chunks
Dense recall@10 was 0.76 at 1200 and 0.60 at 2000. Possible cause, not verified: the embedding model reads only about 512 tokens, so number-heavy 2000-character chunks may be cut off. BM25 was nearly unaffected by chunk size (recall@10 between 0.76 and 0.79).

### "What climate change risks does SD Guthrie identify?"
The useful chunk (p.49-50, uncertain weather conditions and global warming) came 4th, behind general sustainability text.


### "How many hectares of oil palm does KLK have planted in Indonesia?" (bad question, not bad retrieval)
The top result (p.28-29) was the right page. But the report gives only a percentage there: 57% of oil palm planted area is in Indonesia (out of 301,090 ha planted). It never states an Indonesia-only hectare figure in the text. Multiplying the percentages would give about 168,000 ha, but that is my own arithmetic on rounded numbers, so it cannot be a gold answer. Lesson: a question the document cannot answer directly makes a correct system look wrong. I rewrote it as "What share of KLK's oil palm planted area is in Indonesia?" (57%, p.28).


## Baseline retrieval results

### Dense-only baseline (chunk size 1200, bge-small, no company filter, 42 questions)
Right page ranked 1st on 33% of questions (recall@1 0.33), in the top 3 on 69%, top 5 on 74%, top 10 on 79%. MRR 0.51. Nine questions never reached the top 10. By category, name-and-role questions were weakest (recall@5 0.50). Every later change is compared to this table.

### Where it failed
Three misses are SD Guthrie's "Group at a Glance" page (landbank, mills, countries). Three are lists of names and addresses (KLK auditor, IOI committee chair, IOI auditor). Three are single facts on narrative pages (KLK older palms, IOI employees, IOI net zero target). Cause not yet confirmed.

### Small test set
With 42 questions, one question is worth about 2.4 points of recall. Differences of a few points between configurations are not evidence. I need either bigger gaps or more questions.


### Hybrid search results (chunk size 1200, strict scoring, 42 questions)
Hybrid (BM25 + dense, reciprocal rank fusion) scored recall@1 0.36, @5 0.71, @10 0.86 and MRR 0.52, against dense-only 0.26, 0.62, 0.76 and 0.43. That is about 4 more questions found in the top 10. BM25 alone matched dense. With 42 questions this is encouraging, not proven.

### BM25 rescued list-style pages, but hybrid did not always keep the gain
For SD Guthrie's "Group at a Glance" questions (landbank, mills, countries), BM25 ranked the right chunk much higher than dense. In hybrid, q030 fell from BM25 rank 1 to rank 44, because the fusion favours chunks that appear in both lists.

### Auditor questions fail in both methods
KLK and IOI auditor questions (q010, q027) were missed by BM25 (not in the top 100) and by dense. Possible cause: the page says AUDITORS and the question says auditor, and my BM25 does no stemming. To test.

### Stemming and stopwords for BM25 (chunk size 1200, strict scoring, 42 questions)
Stemming alone made BM25 worse at recall@10 (0.76 to 0.69, 3 questions fewer). Stemming plus stopword removal improved BM25 (0.76 to 0.81, 2 questions more). In hybrid, both variants raised recall@1 from 0.36 to 0.43 and MRR from 0.52 to 0.56/0.57, but recall@10 dropped from 0.86 to 0.83 and neither found a question that plain hybrid missed. Result: inconclusive. I kept plain hybrid as the working configuration.

### Auditor questions: the plural-versus-singular guess was only partly right
With stemming, KLK's auditor question (q010) moved from rank 89 to 23 in hybrid, still outside the top 10. IOI's auditor question (q027) stayed near rank 60 and the audit committee chair question (q026) stayed missing. Remaining suspicion: the answer sits inside a long chunk of addresses and titles, so the chunk is diluted. To test with chunk sizes.

### Stemming hurt the SD Guthrie "Group at a Glance" questions
BM25 ranked q029 (palm oil mills) 4th and q030 (countries) 1st without stemming, but 37th and 13th with it. Cause not investigated.

### Exploratory results are not final
I compared 7 retrieval configurations on the same 42 questions. Choosing the best one on those questions is tuning on the test set, so every number so far is exploratory. The winner gets confirmed on held-out questions after the golden set is expanded and split.



### Chunk size comparison (hybrid search, strict scoring, 42 questions)
Hybrid at 600 characters: R@1 0.36, R@5 0.67, R@10 0.76, MRR 0.50. At 1200: 0.36, 0.71, 0.86, 0.52. At 2000: 0.29, 0.64, 0.71, 0.46. 1200 was best on every metric except R@1, where it tied with 600. 1200 is about 4 questions ahead of 600 at R@10 and about 6 ahead of 2000. Exploratory: all three sizes were scored on the same 42 questions.

### Smaller chunks did not fix the stubborn questions
The hypothesis that short facts get diluted inside large chunks was not supported. At 600 characters the SD Guthrie "Group at a Glance" questions (q028 to q030) and the IOI auditor and committee questions (q026, q027) were still missed or ranked low, and a different set of questions began failing instead (q033, q035 for dense, q011, q015).

### Dense search got worse with bigger chunks
Dense recall@10 was 0.76 at 1200 and 0.60 at 2000. Possible cause, not verified: the embedding model reads only about 512 tokens, so number-heavy 2000-character chunks may be cut off. BM25 was nearly unaffected by chunk size (recall@10 between 0.76 and 0.79).


### Reranking (cross-encoder/ms-marco-MiniLM-L-6-v2, hybrid top 30 and top 50, chunk size 1200)
Reranking the hybrid top 30 gave recall@1 0.38, @5 0.76, @10 0.83 and MRR 0.54, against plain hybrid 0.36, 0.71, 0.86 and 0.52. At top-5 it gained 6 questions and lost 4. At top-10 it gained 1 and lost 2. A pool of 50 gave the same scores. This is within noise on 42 questions. Number questions got slightly worse (recall@5 0.78 to 0.74). I kept plain hybrid.

### Reranking is slow on CPU
Median 7.4 seconds per question for a pool of 30 and 13 seconds for a pool of 50 on Colab's free CPU. The accuracy gain does not justify that latency. Hybrid retrieval time on its own has not been measured yet.

### Pool ceiling: three questions no reranker can fix
Hybrid's top 30 contains the evidence for 37 of 42 questions (0.88) and its top 50 for 39 of 42 (0.93). The three questions outside the top 50 are the KLK auditor (q010), the IOI auditor (q027) and the IOI audit committee chair (q026), all on corporate information pages. A reranker can only reorder candidates, so these need a fix in first-stage search or in the chunks.



### Looking at the chunks behind five stubborn questions
IOI audit committee chair (q026): the chunk is a list of board names with no company name. IOI auditor (q027): the chunk begins mid-page, and the company name appears only inside website addresses, because the "Corporate Information" heading is in the previous chunk. My first check was a substring test, so "ioi" matched inside "ioigroup.com" and overstated the match. KLK auditor (q010): the company name is present, but the auditor line sits at the end of a chunk dominated by a list of directors. SD Guthrie landbank and countries (q028, q030): the company name is present, but one chunk spans pages 2 and 3 and mixes a values statement, the key figures and an awards page.

### Missing company name explains at most two of the five
It fits q026 and q027. The other three look like topic mixing: the fact is a small part of a chunk about something else. Not proven.

### Next tests
A context header ("IOI Corporation Berhad (IOI) Annual Report 2025") prepended to every chunk's searchable text, then page-aware chunking so no chunk crosses a page boundary.




### Context header on every chunk (hybrid, chunk size 1200, strict scoring, 42 questions)
Prepending a short header ("IOI Corporation Berhad (IOI) Annual Report 2025") to each chunk's searchable text gave hybrid recall@1 0.38, @3 0.60, @5 0.79, @10 0.86, MRR 0.54, against plain hybrid 0.36, 0.67, 0.71, 0.86, 0.52. That is +1 question at R@1, -3 at R@3, +3 at R@5, tied at R@10. Evidence for finding a question is still checked on the original chunk text, not the header. Result: inconclusive, so I did not adopt it.

### The header hurt dense search
Dense-only recall@3 fell from 0.55 to 0.43 and recall@10 from 0.76 to 0.71 with the header. Cause not verified.

### My prediction about the header was wrong
I expected the header to fix the two chunks that lacked the company name (IOI committee chair q026, IOI auditor q027) and not the SD Guthrie "Group at a Glance" questions. It was the reverse. q028, q029 and q030 jumped from ranks 40, 16 and 44 to 4, 2 and 1, although their chunk already contained the company name. q027 got worse (rank 65 to 144), q026 moved from not found to 76, q010 from 89 to 19.

### New hypothesis: the header acts as a soft company filter
Repeating the company name in every chunk of that company may simply make questions that name the company match that company's chunks more strongly. A hard company filter might do the same more cleanly. All 42 golden questions name their company, so any company-aware method looks better on this set than in real use. Next test: routing by detected company, reported separately.

### Indexing time
Embedding all 3,974 chunks... [correction: 967 for size 2000, 3,974 for size 600]. Embedding the 1200-character chunks with headers took 19 minutes on Colab's CPU. Next time I switch Colab to a free GPU before re-embedding.


### Context header on every chunk (hybrid, chunk size 1200, strict scoring, 42 questions)
Prepending a short header ("IOI Corporation Berhad (IOI) Annual Report 2025") to each chunk's searchable text gave hybrid recall@1 0.38, @3 0.60, @5 0.79, @10 0.86, MRR 0.54, against plain hybrid 0.36, 0.67, 0.71, 0.86, 0.52. That is +1 question at R@1, -3 at R@3, +3 at R@5, tied at R@10. Evidence for finding a question is still checked on the original chunk text, not the header. Result: inconclusive, so I did not adopt it.

### The header hurt dense search
Dense-only recall@3 fell from 0.55 to 0.43 and recall@10 from 0.76 to 0.71 with the header. Cause not verified.

### My prediction about the header was wrong
I expected the header to fix the two chunks that lacked the company name (IOI committee chair q026, IOI auditor q027) and not the SD Guthrie "Group at a Glance" questions. It was the reverse. q028, q029 and q030 jumped from ranks 40, 16 and 44 to 4, 2 and 1, although their chunk already contained the company name. q027 got worse (rank 65 to 144), q026 moved from not found to 76, q010 from 89 to 19.

### New hypothesis: the header acts as a soft company filter
Repeating the company name in every chunk of that company may simply make questions that name the company match that company's chunks more strongly. A hard company filter might do the same more cleanly. All 42 golden questions name their company, so any company-aware method looks better on this set than in real use. Next test: routing by detected company, reported separately.

### Indexing time
Embedding all 3,974 chunks... [correction: 967 for size 2000, 3,974 for size 600]. Embedding the 1200-character chunks with headers took 19 minutes on Colab's CPU. Next time I switch Colab to a free GPU before re-embedding.


### Company routing (detect the company in the question, search only its chunks; hybrid, 1200, strict scoring, 42 questions)
Company detected in 41 of 42 questions (one question names no company, probably q004). Routing alone: recall@1 0.33, @3 0.69, @5 0.74, @10 0.86, MRR 0.52, against plain hybrid 0.36, 0.67, 0.71, 0.86, 0.52. Nothing gained or lost at top-10. Plain hybrid's top-1 was never from the wrong company, though 14% of its top-10 results were (4% with the header). Header plus routing: recall@10 0.83 (lost q022), no question gained over header alone.

### My soft-filter hypothesis for the header was wrong
Routing did not reproduce the header's gain on q028, q029 and q030 (ranks 37, 15 and 50 with routing, 4, 2 and 1 with the header), and the header still helped with routing on. So the header is not just a company filter. Mechanism unknown.

### Stopping retrieval tuning on the 42-question set
Chunk size, stemming, stopwords, reranking, header and routing each moved one to three questions, which is within noise at this size, and I have compared well over a dozen configurations on the same questions. Working configuration: plain hybrid, 1200 characters, no reranker. The header is a candidate to retest on held-out questions. The three questions nothing fixes (KLK auditor q010, IOI auditor q027, IOI committee chair q026) are on corporate-information pages of labelled fields, so they probably need structure-aware handling, not different search settings.



## Golden set v2 (Phase 4)

### Growth from 42 to 131 questions
I added 79 answerable questions (narrative facts, numbers, names, joint-venture stakes), 10 cross-company comparison questions and 10 unanswerable questions. An AI assistant drafted the new rows from the cleaned report text. A script checks every evidence sentence against its page, and I review each new row against the PDF. The column "reviewed" records which rows I have checked.

### Dev/test split
The original 42 questions are all in dev, because I used them to compare configurations. Only the new questions were split into dev and test (60/40, by category). The test split has 35 rows (31 answerable). I tune on dev only and run the test split once, on the final configuration. With 31 questions, one question is about 3 points.

### Unanswerable questions
Ten questions ask for facts that the reports do not contain (for example, IOI hectares in Liberia). I check that one key term never appears in that company's report. This is a weak check, so I confirm each by searching the PDF myself.

### Known gaps
Half the questions ask for a number. There are no multi-hop questions of 2 to 3 relationship steps yet, which the graph phase will need.
