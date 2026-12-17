"""PDF -> cleaned pages -> sections -> overlapping chunks with page numbers.

Heuristics, not magic: running headers/footers are removed by frequency, hyphenated
line breaks are re-joined, section headings are detected by shape and by a list of
canonical scholarly section names, and everything after a References/Bibliography
heading is flagged so it can be excluded from retrieval.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

CANONICAL = [
    "abstract", "introduction", "background", "related work", "literature review", "theory",
    "theoretical background", "method", "methods", "methodology", "materials and methods",
    "research design", "research method", "approach", "experimental setup", "experiments",
    "case study", "implementation", "results", "findings", "results and discussion", "evaluation",
    "discussion", "limitations", "implications", "conclusion", "conclusions", "conclusions and future work",
    "future work", "acknowledgements", "acknowledgments", "references", "bibliography", "appendix",
]
REF_HEADINGS = {"references", "bibliography", "literature cited", "works cited"}
HEADING_RE = re.compile(r"^(?:(\d{1,2}(?:\.\d{1,2}){0,2})\.?\s+)?([A-Z][A-Za-z0-9 ,:&/\-]{2,70})$")
PAGE_NUM_RE = re.compile(r"^\s*(?:page\s*)?\d{1,4}\s*(?:of\s*\d+)?\s*$", re.I)
YEAR_RE = re.compile(r"\b(19[5-9]\d|20[0-4]\d)\b")


@dataclass
class ParsedPaper:
    sha1: str
    filename: str
    path: str
    title: str
    authors: str
    year: str
    abstract: str
    pages: list[str]
    chunks: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------------------- text

def _dehyphenate(text: str) -> str:
    # "tool-\ning" -> "tooling" but keep "state-of-\nthe-art" -> "state-of-the-art"
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return text


def _clean_lines(lines: list[str], boilerplate: set[str]) -> list[str]:
    out = []
    for ln in lines:
        s = ln.strip()
        if not s:
            out.append("")
            continue
        if s in boilerplate or PAGE_NUM_RE.match(s):
            continue
        out.append(s)
    return out


def _boilerplate(pages_lines: list[list[str]]) -> set[str]:
    """Lines that recur on many pages (running headers/footers, journal banners)."""
    if len(pages_lines) < 2:
        return set()
    c = Counter()
    for lines in pages_lines:
        seen = {ln.strip() for ln in lines if 3 < len(ln.strip()) < 120}
        c.update(seen)
    # a line repeated on >=40% of pages (and on every page of a 2-3 page paper) is a header/footer
    thresh = max(3, int(0.4 * len(pages_lines))) if len(pages_lines) >= 4 else len(pages_lines)
    return {ln for ln, n in c.items() if n >= thresh}


def _page_text(doc: pymupdf.Document) -> list[list[str]]:
    pages_lines: list[list[str]] = []
    for page in doc:
        txt = page.get_text("text")
        txt = _dehyphenate(txt)
        pages_lines.append(txt.split("\n"))
    return pages_lines


def _first_page_title(doc: pymupdf.Document) -> str:
    """Largest-font text block on page 1, as a fallback title."""
    try:
        page = doc[0]
        d = page.get_text("dict")
    except Exception:  # noqa: BLE001
        return ""
    best_size, best_text = 0.0, ""
    for block in d.get("blocks", []):
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                t = span.get("text", "").strip()
                size = float(span.get("size", 0))
                if len(t) < 4 or not re.search(r"[A-Za-z]", t):
                    continue
                if size > best_size + 0.5:
                    best_size, best_text = size, t
                elif abs(size - best_size) <= 0.5 and best_text:
                    best_text = f"{best_text} {t}"
    best_text = re.sub(r"\s+", " ", best_text).strip()
    return best_text[:250]


def _extract_abstract(text: str) -> str:
    m = re.search(r"abstract[\s:.\-—]*\n?(.{200,3000}?)(?:\n\s*(?:keywords?|index terms|1\.?\s+introduction|introduction)\b)",
                  text, flags=re.I | re.S)
    if m:
        return re.sub(r"\s+", " ", m.group(1)).strip()
    m = re.search(r"abstract[\s:.\-—]*\n?(.{200,1500})", text, flags=re.I | re.S)
    return re.sub(r"\s+", " ", m.group(1)).strip() if m else ""


def _is_heading(line: str, prev_blank: bool) -> str | None:
    s = line.strip()
    if not s or len(s) > 80:
        return None
    low = s.lower().rstrip(".:")
    low_nonum = re.sub(r"^\d{1,2}(?:\.\d{1,2}){0,2}\.?\s+", "", low)
    if low_nonum in CANONICAL:
        return low_nonum
    m = HEADING_RE.match(s)
    if m and m.group(1):
        # numbered heading like "3.2 Change propagation analysis"
        words = m.group(2).split()
        if 1 <= len(words) <= 10 and not s.endswith((".", ",", ";")):
            return m.group(2).strip().lower()
    return None


# -------------------------------------------------------------------------- chunks

def _chunk_words(words: list[str], size: int, overlap: int) -> list[list[str]]:
    if len(words) <= size:
        return [words] if words else []
    out, start = [], 0
    step = max(1, size - overlap)
    while start < len(words):
        out.append(words[start:start + size])
        if start + size >= len(words):
            break
        start += step
    return out


def build_chunks(pages: list[list[str]], chunk_words: int = 220, overlap_words: int = 40) -> list[dict]:
    chunks: list[dict] = []
    section = "front matter"
    in_refs = False
    idx = 0
    for pno, lines in enumerate(pages, start=1):
        buf: list[str] = []
        prev_blank = True

        def flush():
            nonlocal buf, idx
            text = " ".join(buf).strip()
            buf = []
            if len(text.split()) < 15:
                return
            for piece in _chunk_words(text.split(), chunk_words, overlap_words):
                chunks.append({"idx": idx, "page": pno, "section": section, "is_reference": in_refs,
                               "text": " ".join(piece), "n_words": len(piece)})
                idx += 1

        for ln in lines:
            h = _is_heading(ln, prev_blank)
            if h:
                flush()
                section = h
                if h in REF_HEADINGS:
                    in_refs = True
                elif h in ("appendix",) or h.startswith("appendix"):
                    in_refs = False
                prev_blank = False
                continue
            if not ln.strip():
                prev_blank = True
                continue
            prev_blank = False
            buf.append(ln.strip())
        flush()
    return chunks


# ---------------------------------------------------------------------------- main

def parse_pdf(path: str | Path, chunk_words: int = 220, overlap_words: int = 40) -> ParsedPaper:
    path = Path(path)
    raw = path.read_bytes()
    sha1 = hashlib.sha1(raw).hexdigest()  # noqa: S324 - content fingerprint, not security
    doc = pymupdf.open(stream=raw, filetype="pdf")
    pages_lines = _page_text(doc)
    boiler = _boilerplate(pages_lines)
    pages_clean = [_clean_lines(lines, boiler) for lines in pages_lines]
    pages_text = ["\n".join(l for l in lines) for lines in pages_clean]

    meta = doc.metadata or {}
    title = (meta.get("title") or "").strip()
    if not title or title.lower() in ("untitled", path.stem.lower()) or len(title) < 6 or title.lower().endswith(".pdf") \
            or re.match(r"^(microsoft word|doi:|untitled|manuscript)", title, re.I):
        title = _first_page_title(doc)
    authors = (meta.get("author") or "").strip()
    first = pages_text[0] if pages_text else ""
    year = ""
    m = YEAR_RE.search(first[:3000])
    if m:
        year = m.group(1)
    abstract = _extract_abstract("\n".join(pages_text[:2]))
    chunks = build_chunks(pages_clean, chunk_words, overlap_words)
    return ParsedPaper(sha1=sha1, filename=path.name, path=str(path.resolve()), title=title, authors=authors,
                       year=year, abstract=abstract, pages=pages_text, chunks=chunks)
