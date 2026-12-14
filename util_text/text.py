import os

from util_text.pdf import load_pdf


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_md(path: str) -> str:
    raw = load_text(path)
    return raw


def load_any(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return load_pdf(path)
    if ext in (".md", ".markdown"):
        return load_md(path)
    return load_text(path)