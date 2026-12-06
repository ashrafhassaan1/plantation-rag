"""Grade every labelled calibration answer with the LLM judges and measure agreement with my labels (Cohen's kappa).

  python scripts/run_judges.py --limit 5          # try a few first; nothing is saved
  python scripts/run_judges.py                    # both judges on every labelled answer
  python scripts/run_judges.py --judge main       # one judge only

Reads the labelled sheets in eval/calibration/. The judge prompt is fixed (plantrag/judge.py) and is not changed
to fit these results. Replies are cached in data/llm_cache/, so running it again costs no quota.
Saves eval/calibration/judge_<name>_verdicts.csv with each verdict and the judge's reason, for reading disagreements.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plantrag import config
from plantrag.answer_eval import write_csv
from plantrag.calibration import load_labelled
from plantrag.judge import JUDGES, cohen_kappa, confusion, judge_answer

ap = argparse.ArgumentParser()
ap.add_argument("--judge", default="both", choices=["both", *JUDGES])
ap.add_argument("--limit", type=int, help="only the first N answers (a trial; nothing is saved)")
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

folder = config.EVAL / "calibration"
rows, unlabelled = load_labelled(folder)
if not rows:
    sys.exit(f"No labelled answers found in {folder}.")
if unlabelled:
    print(f"Note: {unlabelled} answers on the sheets have no yes/no label and are left out.")
rows = rows[:a.limit]
names = list(JUDGES) if a.judge == "both" else [a.judge]

for name in names:
    print(f"\n=== judge: {name} ({JUDGES[name]['model']}) on {len(rows)} labelled answers ===")
    out = []
    for n, r in enumerate(rows, 1):
        try:
            result = judge_answer(r["question"], r["expected"], r["answer"], judge=name)
        except Exception as error:
            sys.exit(f"\nStopped at {r['setup']} {r['cal_id']} after {n - 1} answers:\n  {error}\n"
                     "Finished replies are cached, so running again continues from here.")
        out.append({**r, "judge": name, "verdict": result["verdict"] or "unreadable", "reason": result["reason"]})
        print(f"{n:4}/{len(rows)}  {r['setup']} {r['cal_id']}  me {r['label']:3}  judge {out[-1]['verdict']}", flush=True)

    readable = [o for o in out if o["verdict"] in ("yes", "no")]
    human, judge = [o["label"] for o in readable], [o["verdict"] for o in readable]
    kappa = cohen_kappa(human, judge) if readable else None
    c = confusion(human, judge)
    print(f"\nResult for {name}:")
    print(f"  answers graded          {len(out)}  (unreadable replies, left out: {len(out) - len(readable)})")
    print(f"  my 'no' labels          {human.count('no')}   (kappa is unreliable with fewer than about 15)")
    print(f"  agreement               {sum(h == j for h, j in zip(human, judge))} of {len(readable)}")
    print("  Cohen's kappa           " + ("undefined (only one label present)" if kappa is None else f"{kappa:.2f}"))
    print("                          judge yes   judge no")
    print(f"  I said yes              {c[('yes', 'yes')]:9}   {c[('yes', 'no')]:8}")
    print(f"  I said no               {c[('no', 'yes')]:9}   {c[('no', 'no')]:8}")
    if a.limit:
        print("Trial run (--limit): not a result, nothing saved.")
    else:
        path = folder / f"judge_{name}_verdicts.csv"
        write_csv(path, out)
        print("saved", path)
