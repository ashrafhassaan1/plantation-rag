"""Step 3. Cleaned pages -> chunks (data/chunks/chunks_<size>.json).   python scripts/03_chunk.py [size]"""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from plantrag import config
from plantrag.chunking import chunk_company

size = int(sys.argv[1]) if len(sys.argv) > 1 else config.DEFAULT_CHUNK
config.CHUNKS.mkdir(parents=True, exist_ok=True)
allc = []
for f in sorted(config.CLEAN.glob("*.json")):
    cs = chunk_company(json.load(open(f, encoding="utf-8")), target=size)
    print(f"{f.stem}: {len(cs)} chunks, average {sum(len(c['text']) for c in cs) // max(len(cs), 1)} characters")
    allc += cs
out = config.CHUNKS / f"chunks_{size}.json"
out.write_text(json.dumps(allc, ensure_ascii=False, indent=1), encoding="utf-8")
print("saved", out, "| total chunks:", len(allc))
