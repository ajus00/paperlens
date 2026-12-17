"""SQLite-backed store for papers, chunks, vectors and cached analyses.

Vectors are kept as float32 BLOBs tagged with the embedder identity; the whole
matrix is loaded into numpy on demand and cached per process. Brute-force cosine
search is plenty fast for a personal corpus (100k chunks x 768 dims ~ 300 MB,
a query is a single matrix-vector product).
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS papers (
    id INTEGER PRIMARY KEY,
    sha1 TEXT UNIQUE,
    title TEXT, authors TEXT, year TEXT, abstract TEXT,
    filename TEXT, path TEXT, n_pages INTEGER, n_chunks INTEGER,
    added_at REAL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    idx INTEGER, page INTEGER, section TEXT, is_reference INTEGER DEFAULT 0,
    text TEXT, n_words INTEGER
);
CREATE INDEX IF NOT EXISTS chunks_paper ON chunks(paper_id);
CREATE TABLE IF NOT EXISTS vectors (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    embedder TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS analyses (
    paper_id INTEGER NOT NULL REFERENCES papers(id) ON DELETE CASCADE,
    kind TEXT NOT NULL,
    model TEXT,
    content TEXT,
    created_at REAL,
    PRIMARY KEY (paper_id, kind)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""


@dataclass
class Paper:
    id: int
    title: str
    authors: str
    year: str
    abstract: str
    filename: str
    path: str
    n_pages: int
    n_chunks: int

    @property
    def label(self) -> str:
        t = self.title or self.filename
        y = f" ({self.year})" if self.year else ""
        return f"{t}{y}"

    @property
    def short(self) -> str:
        t = (self.title or self.filename)
        return t if len(t) <= 70 else t[:67] + "..."


@dataclass
class Chunk:
    id: int
    paper_id: int
    idx: int
    page: int
    section: str
    is_reference: bool
    text: str
    n_words: int


class Store:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.data_dir / "paperlens.db"
        # check_same_thread=False: Streamlit runs every rerun in a fresh thread while the Engine
        # (and this connection) is cached once per process. Python's sqlite3 serialises calls;
        # the lock keeps multi-statement writes atomic.
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self.conn.executescript(SCHEMA)
        self._vec_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # ---- papers -----------------------------------------------------------------
    def paper_by_sha(self, sha1: str) -> Paper | None:
        r = self.conn.execute("SELECT * FROM papers WHERE sha1=?", (sha1,)).fetchone()
        return self._paper(r) if r else None

    def add_paper(self, sha1: str, title: str, authors: str, year: str, abstract: str,
                  filename: str, path: str, n_pages: int) -> int:
        with self.lock:
            cur = self.conn.execute(
                "INSERT INTO papers (sha1,title,authors,year,abstract,filename,path,n_pages,n_chunks,added_at) "
                "VALUES (?,?,?,?,?,?,?,?,0,?)",
                (sha1, title, authors, year, abstract, filename, path, n_pages, time.time()),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def update_paper_meta(self, paper_id: int, **fields) -> None:
        allowed = {"title", "authors", "year", "abstract"}
        sets = {k: v for k, v in fields.items() if k in allowed}
        if not sets:
            return
        q = ", ".join(f"{k}=?" for k in sets)
        self.conn.execute(f"UPDATE papers SET {q} WHERE id=?", (*sets.values(), paper_id))
        self.conn.commit()

    def list_papers(self) -> list[Paper]:
        rows = self.conn.execute("SELECT * FROM papers ORDER BY added_at DESC").fetchall()
        return [self._paper(r) for r in rows]

    def get_paper(self, paper_id: int) -> Paper:
        r = self.conn.execute("SELECT * FROM papers WHERE id=?", (paper_id,)).fetchone()
        if not r:
            raise KeyError(f"no paper with id {paper_id}")
        return self._paper(r)

    def delete_paper(self, paper_id: int) -> None:
        self.conn.execute("DELETE FROM papers WHERE id=?", (paper_id,))
        self.conn.commit()
        self._vec_cache.clear()

    @staticmethod
    def _paper(r: sqlite3.Row) -> Paper:
        return Paper(id=r["id"], title=r["title"] or "", authors=r["authors"] or "", year=r["year"] or "",
                     abstract=r["abstract"] or "", filename=r["filename"] or "", path=r["path"] or "",
                     n_pages=r["n_pages"] or 0, n_chunks=r["n_chunks"] or 0)

    # ---- chunks -----------------------------------------------------------------
    def add_chunks(self, paper_id: int, chunks: list[dict]) -> list[int]:
        ids: list[int] = []
        with self.lock:
            for c in chunks:
                cur = self.conn.execute(
                    "INSERT INTO chunks (paper_id,idx,page,section,is_reference,text,n_words) VALUES (?,?,?,?,?,?,?)",
                    (paper_id, c["idx"], c["page"], c.get("section", ""), int(c.get("is_reference", False)),
                     c["text"], c.get("n_words", len(c["text"].split()))),
                )
                ids.append(int(cur.lastrowid))
            self.conn.execute("UPDATE papers SET n_chunks=? WHERE id=?", (len(chunks), paper_id))
            self.conn.commit()
        return ids

    def get_chunks(self, ids: list[int]) -> list[Chunk]:
        if not ids:
            return []
        q = ",".join("?" * len(ids))
        rows = self.conn.execute(f"SELECT * FROM chunks WHERE id IN ({q})", ids).fetchall()
        by_id = {r["id"]: self._chunk(r) for r in rows}
        return [by_id[i] for i in ids if i in by_id]

    def paper_chunks(self, paper_id: int, include_references: bool = False) -> list[Chunk]:
        rows = self.conn.execute(
            "SELECT * FROM chunks WHERE paper_id=? " + ("" if include_references else "AND is_reference=0 ") +
            "ORDER BY idx", (paper_id,)).fetchall()
        return [self._chunk(r) for r in rows]

    def all_chunks(self, include_references: bool = False) -> list[Chunk]:
        rows = self.conn.execute(
            "SELECT * FROM chunks " + ("" if include_references else "WHERE is_reference=0 ") + "ORDER BY id").fetchall()
        return [self._chunk(r) for r in rows]

    def chunk_count(self) -> int:
        return int(self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def fingerprint(self) -> str:
        r = self.conn.execute("SELECT COUNT(*), COALESCE(MAX(id),0) FROM chunks").fetchone()
        return f"{r[0]}:{r[1]}"

    @staticmethod
    def _chunk(r: sqlite3.Row) -> Chunk:
        return Chunk(id=r["id"], paper_id=r["paper_id"], idx=r["idx"], page=r["page"], section=r["section"] or "",
                     is_reference=bool(r["is_reference"]), text=r["text"], n_words=r["n_words"] or 0)

    # ---- vectors ----------------------------------------------------------------
    def set_vectors(self, chunk_ids: list[int], vecs: np.ndarray, embedder: str) -> None:
        vecs = np.asarray(vecs, dtype=np.float32)
        with self.lock:
            self.conn.executemany(
                "INSERT OR REPLACE INTO vectors (chunk_id, embedder, dim, vec) VALUES (?,?,?,?)",
                [(cid, embedder, int(vecs.shape[1]), vecs[i].tobytes()) for i, cid in enumerate(chunk_ids)],
            )
            self.conn.commit()
            self._vec_cache.pop(embedder, None)

    def chunks_missing_vectors(self, embedder: str, include_references: bool = False) -> list[Chunk]:
        rows = self.conn.execute(
            "SELECT c.* FROM chunks c LEFT JOIN vectors v ON v.chunk_id=c.id AND v.embedder=? "
            "WHERE v.chunk_id IS NULL " + ("" if include_references else "AND c.is_reference=0 "),
            (embedder,)).fetchall()
        return [self._chunk(r) for r in rows]

    def get_vectors(self, embedder: str) -> tuple[np.ndarray, np.ndarray]:
        """Returns (chunk_ids[int64], matrix[float32]) for the given embedder."""
        if embedder in self._vec_cache:
            return self._vec_cache[embedder]
        rows = self.conn.execute("SELECT chunk_id, dim, vec FROM vectors WHERE embedder=? ORDER BY chunk_id",
                                 (embedder,)).fetchall()
        if not rows:
            res = (np.zeros((0,), dtype=np.int64), np.zeros((0, 0), dtype=np.float32))
        else:
            dim = rows[0]["dim"]
            ids = np.array([r["chunk_id"] for r in rows], dtype=np.int64)
            mat = np.frombuffer(b"".join(r["vec"] for r in rows), dtype=np.float32).reshape(len(rows), dim)
            res = (ids, mat)
        self._vec_cache[embedder] = res
        return res

    def chunk_paper_map(self) -> dict[int, int]:
        rows = self.conn.execute("SELECT id, paper_id FROM chunks").fetchall()
        return {r["id"]: r["paper_id"] for r in rows}

    def reference_chunk_ids(self) -> set[int]:
        return {r["id"] for r in self.conn.execute("SELECT id FROM chunks WHERE is_reference=1")}

    # ---- analyses ---------------------------------------------------------------
    def get_analysis(self, paper_id: int, kind: str):
        r = self.conn.execute("SELECT content, model, created_at FROM analyses WHERE paper_id=? AND kind=?",
                              (paper_id, kind)).fetchone()
        if not r:
            return None
        try:
            return json.loads(r["content"])
        except json.JSONDecodeError:
            return {"raw": r["content"]}

    def set_analysis(self, paper_id: int, kind: str, content, model: str) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO analyses (paper_id, kind, model, content, created_at) VALUES (?,?,?,?,?)",
            (paper_id, kind, model, json.dumps(content, ensure_ascii=False), time.time()))
        self.conn.commit()

    def clear_analyses(self, paper_id: int | None = None) -> None:
        if paper_id is None:
            self.conn.execute("DELETE FROM analyses")
        else:
            self.conn.execute("DELETE FROM analyses WHERE paper_id=?", (paper_id,))
        self.conn.commit()

    # ---- meta -------------------------------------------------------------------
    def get_meta(self, key: str, default=None):
        r = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?,?)", (key, value))
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()
