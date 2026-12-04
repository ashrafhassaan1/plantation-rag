"""Step 1. PDF -> one JSON per report (text of every PDF page). Put the PDFs in data/raw/ first."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fitz  # PyMuPDF
from plantrag import config

config.PARSED.mkdir(parents=True, exist_ok=True)
for pdf in sorted(config.RAW.glob("*.pdf")):
    doc = fitz.open(pdf)
    pages = [{"company": pdf.stem, "page": n, "text": p.get_text("text")} for n, p in enumerate(doc, 1)]
    (config.PARSED / f"{pdf.stem}.json").write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{pdf.name}: {len(pages)} pages, {sum(len(p['text'].strip()) < 50 for p in pages)} nearly empty")
