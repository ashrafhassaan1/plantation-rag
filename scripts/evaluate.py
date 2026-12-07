"""Strict retrieval evaluation.

  python scripts/evaluate.py --config hybrid --split dev
  python scripts/evaluate.py --config hybrid --split dev --per-company
  python scripts/evaluate.py --config bm25 --split dev          # no embedding model needed
  python scripts/evaluate.py --config hybrid --split dev --rewrite   # dev-only experiment, uses Gemini (cached)
  python scripts/evaluate.py --config hybrid --split dev --labels    # dev-only: company + section label in BM25 text
Use --split test only ONCE, for the final frozen configuration.
"""
import argparse, csv, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plantrag import config
from plantrag.chunking import load_chunks
from plantrag.retrieval import Retriever
from plantrag.scoring import H, by_category, load_golden, score_rows, summarise

ap = argparse.ArgumentParser()
ap.add_argument("--size", type=int, default=config.DEFAULT_CHUNK)
ap.add_argument("--config", default="hybrid", choices=["dense", "bm25", "hybrid"])
ap.add_argument("--split", default="dev", choices=["dev", "test", "all"])
ap.add_argument("--per-company", action="store_true", help="search each named company separately for multi-company questions")
ap.add_argument("--rewrite", action="store_true", help="also search with the question rewritten into report wording (dev only)")
ap.add_argument("--labels", action="store_true", help="add company name and report section to the text BM25 indexes (dev only)")
a = ap.parse_args()
if (a.rewrite or a.labels) and a.split != "dev":
    sys.exit("--rewrite and --labels are dev-only experiments. The test split was run once with the frozen system and stays closed.")

chunks = load_chunks(config.CHUNKS, a.size)
rows = load_golden(split=a.split)
retriever = Retriever(chunks, a.config, a.size, labels=a.labels)
if a.rewrite:
    from plantrag.llm import ask_llm
    from plantrag.rewrite import RewriteRetriever
    retriever = RewriteRetriever(retriever, ask_llm)
results = score_rows(rows, retriever, per_company=a.per_company)
if a.rewrite:
    for r in results:
        r["rewritten_query"], r["rewrite_how"] = retriever.log[r["question"]]
    print(f"rewrites by the model: {sum(r['rewrite_how'] == 'model' for r in results)} of {len(results)} (others fell back)")

tag = a.config + (" + per-company" if a.per_company else "") + (" + labels" if a.labels else "") + (" + rewrite" if a.rewrite else "")
print(f"config {tag} | chunk size {a.size} | split {a.split} | {len(results)} answerable questions | strict scoring")
if a.split != "dev":
    print("NOTE: the test split is for the final, frozen configuration only. Do not tune on it.")
print(f'\n{"":24}' + " ".join(f"{h:>6}" for h in H))
s = summarise(results)
print(f'{"ANY evidence found":24}' + " ".join(f"{s[h]:6.2f}" for h in H))
multi = [r for r in results if r["n_evidence"] > 1]
for label, key in (("ANY", "rank_any"), ("ALL", "rank_all")):
    if multi:
        s = summarise(multi, key)
        print(f'{"multi-evidence: " + label + f" ({len(multi)})":24}' + " ".join(f"{s[h]:6.2f}" for h in H))
print("\nby category (ANY evidence):")
for cat, (n, s) in by_category(results).items():
    print(f"  {cat:12} ({n:2}) " + " ".join(f"{h} {s[h]:.2f}" for h in ("R@1", "R@5", "R@10", "MRR")))
misses = [r for r in results if not r["rank_any"] or r["rank_any"] > 10]
print(f"\nnot in the top 10 ({len(misses)}):")
for r in misses:
    print(f"  {r['id']} [{r['category']}] rank {r['rank_any']} | {r['question'][:70]}")
print(f"\none question = {100 / max(len(results), 1):.1f} points on this split")
out = config.EVAL / f"results_{a.size}_{a.config}{'_percompany' if a.per_company else ''}{'_labels' if a.labels else ''}{'_rewrite' if a.rewrite else ''}_{a.split}.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    w.writeheader(); w.writerows(results)
print("saved", out)
