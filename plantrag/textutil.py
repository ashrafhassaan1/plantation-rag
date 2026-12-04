import re


def norm(s: str) -> str:
    """Lower-case, straighten curly quotes, collapse whitespace. Used for BOTH evidence matching and search."""
    s = s.replace("’", "'").replace("“", '"').replace("”", '"')
    return re.sub(r"\s+", " ", s).strip().lower()


def tokens(s: str) -> list:
    """Word tokens for BM25."""
    return re.findall(r"[a-z0-9]+", norm(s))
