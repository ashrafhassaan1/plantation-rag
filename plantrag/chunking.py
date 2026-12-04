"""Turn cleaned page records into overlapping text chunks that remember their printed page numbers."""
import json
from pathlib import Path


def chunk_company(records, target=1200, overlap=150):
    company = records[0]["company"]
    chunks, buf, fresh, prev_page = [], [], 0, None

    def size():
        return sum(len(line) + 1 for _, line in buf)

    def flush():
        text = "\n".join(line for _, line in buf).strip()
        if fresh and len(text) >= 50:
            pages = [p for p, _ in buf]
            chunks.append({"company": company, "page_start": min(pages), "page_end": max(pages), "text": text,
                           "line_pages": pages})  # the printed page of each line of `text`, in order

    for r in records:
        if not r["keep"]:
            continue
        # a gap in kept pages (a skipped section) ends the current chunk
        if prev_page is not None and r["printed_page"] - prev_page > 1:
            flush()
            buf, fresh = [], 0
        prev_page = r["printed_page"]
        for line in r["text"].split("\n"):
            line = line.strip()
            if not line:
                continue
            buf.append((r["printed_page"], line))
            fresh += 1
            if size() >= target:
                flush()
                tail, s = [], 0
                for item in reversed(buf):       # keep the last ~overlap characters as the next chunk's start
                    tail.insert(0, item)
                    s += len(item[1]) + 1
                    if s >= overlap:
                        break
                buf, fresh = tail, 0
    flush()
    for n, c in enumerate(chunks):
        c["id"] = f"{company}_{n:05d}"
    return chunks


def chunk_all(clean_dir: Path, target=1200):
    out = []
    for f in sorted(Path(clean_dir).glob("*.json")):
        out += chunk_company(json.load(open(f, encoding="utf-8")), target=target)
    return out


def load_chunks(chunks_dir: Path, size=1200):
    return json.load(open(Path(chunks_dir) / f"chunks_{size}.json", encoding="utf-8"))
