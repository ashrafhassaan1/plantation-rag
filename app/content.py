"""Text and numbers shown on the demo page.

The evaluation numbers are copied from the README's Headline results table. tests/test_demo_app.py checks that each
one still appears in the README, so the page can never quote a number the README does not.
"""
import json
from pathlib import Path

APP = Path(__file__).resolve().parent
EXAMPLES_FILE = APP / "examples.json"

REPO_URL = "https://github.com/ashrafhassaan1/plantation-rag"
NOTES_URL = REPO_URL + "/blob/main/NOTES.md"
README_URL = REPO_URL + "#readme"

COMPANIES = {"klk_2025": "KLK", "ioi_2025": "IOI", "sdguthrie_2025": "SD Guthrie"}

# (measure, dev, test) exactly as in the README
RESULTS = [
    ("Retrieval R@10 / MRR (hybrid)", "0.83 / 0.52", "0.81 / 0.51"),
    ("Correct answers (answerable questions)", "84 / 90 (93%)", "26 / 31 (84%)"),
    ("Unanswerable questions refused", "6 / 6", "4 / 4"),
    ("Answerable questions wrongly refused", "3 / 90", "4 / 31"),
    ("Answers with a number found on a cited page", "60 / 65", "18 / 19"),
]
# the four headline tiles under the title: (value, label); each value appears in the README
KPIS = [("26 / 31", "answerable test questions answered correctly"),
        ("4 / 4", "unanswerable test questions refused"),
        ("0.81", "test retrieval recall at 10 (hybrid)"),
        ("1700", "chunks from 3 annual reports")]
JUDGE = "LLM judge vs my blind labels on 123 answers: `gpt-oss-120b` kappa 1.00, Gemini kappa 0.97."

# the dev-split questions shown as one-click examples (never test questions): (golden-set id, button label)
EXAMPLE_IDS = [
    ("q002", "KLK's landbank"),
    ("q017", "IOI's estates and mills"),
    ("q096", "SD Guthrie's GenomeSelect yields"),
    ("q115", "Compare dividends: KLK vs SD Guthrie"),
    ("q012", "KLK chairman and COO"),
    ("q127", "A question the reports can't answer"),
]


def company(code):
    return COMPANIES.get(code, code)


def load_examples(path=EXAMPLES_FILE):
    """The saved example answers made by app/make_examples.py, in button order."""
    if not Path(path).exists():
        return []
    return json.loads(Path(path).read_text(encoding="utf-8"))
