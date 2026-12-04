from plantrag.chunking import chunk_company


def rec(page, text, keep=True):
    return {"company": "x_2025", "printed_page": page, "text": text, "keep": keep}


def test_chunks_carry_page_range_and_unique_ids():
    lines = "\n".join(f"line number {i} with some padding text to make it longer" for i in range(60))
    cs = chunk_company([rec(1, lines), rec(2, lines)], target=500, overlap=100)
    assert len(cs) > 3
    assert len({c["id"] for c in cs}) == len(cs)
    assert all(c["page_start"] <= c["page_end"] for c in cs)
    assert cs[0]["id"] == "x_2025_00000"


def test_skipped_pages_are_not_chunked_and_a_gap_ends_a_chunk():
    cs = chunk_company([rec(1, "a" * 80), rec(2, "SKIPPED " * 20, keep=False), rec(3, "b" * 80)], target=5000)
    assert len(cs) == 2                                  # the gap between page 1 and 3 splits them
    assert all("SKIPPED" not in c["text"] for c in cs)


def test_every_line_remembers_its_page():
    pages = [rec(p, "\n".join(f"page{p} line {i} with some padding text" for i in range(20))) for p in (1, 2, 3)]
    for c in chunk_company(pages, target=500, overlap=100):
        lines = c["text"].split("\n")
        assert len(lines) == len(c["line_pages"])
        assert all(line.startswith(f"page{p} ") for line, p in zip(lines, c["line_pages"]))


def test_tiny_fragments_are_dropped():
    assert chunk_company([rec(1, "short")], target=1200) == []
