"""The Engine wires config, store, embedder, BM25 and LLM together and owns
ingestion, indexing and retrieval. Analysis tasks live in analyze.py and take an Engine.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np

from .bm25 import BM25
from .config import Settings
from .embeddings import Embedder, NoneEmbedder, get_embedder
from .ingest import parse_pdf
from .llm import LLM, get_llm
from .store import Chunk, Paper, Store


@dataclass
class Hit:
    chunk: Chunk
    paper: Paper
    score: float
    dense_rank: int | None = None
    bm25_rank: int | None = None


class Engine:
    def __init__(self, settings: Settings | None = None, llm: LLM | None = None, embedder: Embedder | None = None,
                 store: Store | None = None):
        self.settings = settings or Settings.load()
        self.store = store or Store(self.settings.data_dir)
        self._llm = llm
        self._embedder = embedder
        self._bm25: BM25 | None = None
        self._bm25_fp: str | None = None

    # ---- lazy components --------------------------------------------------------
    @property
    def llm(self) -> LLM:
        if self._llm is None:
            self._llm = get_llm(self.settings)
        return self._llm

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = get_embedder(self.settings)
        return self._embedder

    @property
    def dense_enabled(self) -> bool:
        return not isinstance(self.embedder, NoneEmbedder)

    def status(self) -> dict:
        llm_ok, llm_msg = self.llm.available()
        try:
            emb_ok, emb_msg = self.embedder.available()
        except Exception as e:  # noqa: BLE001
            emb_ok, emb_msg = False, str(e)
        papers = self.store.list_papers()
        missing = len(self.store.chunks_missing_vectors(self.embedder.identity)) if self.dense_enabled else 0
        return {
            "llm": {"ok": llm_ok, "msg": llm_msg, "backend": self.llm.name},
            "embed": {"ok": emb_ok, "msg": emb_msg, "identity": self.embedder.identity},
            "papers": len(papers),
            "chunks": self.store.chunk_count(),
            "chunks_missing_vectors": missing,
            "data_dir": str(self.settings.data_dir),
        }

    # ---- ingestion ------------------------------------------------------------
    def add_pdf(self, path: str | Path, embed: bool = True, log: Callable[[str], None] = print) -> Paper:
        parsed = parse_pdf(path, chunk_words=int(self.settings.get("chunking.chunk_words", 220)),
                           overlap_words=int(self.settings.get("chunking.overlap_words", 40)))
        existing = self.store.paper_by_sha(parsed.sha1)
        if existing:
            log(f"already indexed: {existing.label} (id {existing.id})")
            return existing
        pid = self.store.add_paper(parsed.sha1, parsed.title, parsed.authors, parsed.year, parsed.abstract,
                                   parsed.filename, parsed.path, len(parsed.pages))
        ids = self.store.add_chunks(pid, parsed.chunks)
        log(f"added [{pid}] {parsed.title or parsed.filename}: {len(parsed.pages)} pages, {len(ids)} chunks")
        self._invalidate_bm25()
        if embed and self.dense_enabled:
            self.embed_missing(log=log)
        return self.store.get_paper(pid)

    def add_many(self, paths: Iterable[str | Path], log: Callable[[str], None] = print) -> list[Paper]:
        out = []
        for p in paths:
            try:
                out.append(self.add_pdf(p, embed=False, log=log))
            except Exception as e:  # noqa: BLE001
                log(f"FAILED {p}: {e}")
        if self.dense_enabled:
            self.embed_missing(log=log)
        return out

    def embed_missing(self, log: Callable[[str], None] = print, batch: int = 64) -> int:
        if not self.dense_enabled:
            return 0
        ident = self.embedder.identity
        todo = self.store.chunks_missing_vectors(ident)
        if not todo:
            return 0
        log(f"embedding {len(todo)} chunks with {ident} ...")
        done = 0
        for i in range(0, len(todo), batch):
            part = todo[i:i + batch]
            vecs = self.embedder.embed([c.text for c in part], kind="passage")
            self.store.set_vectors([c.id for c in part], vecs, ident)
            done += len(part)
            if done % (batch * 4) == 0 or done == len(todo):
                log(f"  {done}/{len(todo)}")
        return done

    def reindex(self, log: Callable[[str], None] = print) -> int:
        """Re-embed everything with the current embedder (call after changing embed.*)."""
        self._invalidate_bm25()
        return self.embed_missing(log=log)

    # ---- BM25 -----------------------------------------------------------------
    def _invalidate_bm25(self) -> None:
        self._bm25 = None
        self._bm25_fp = None

    @property
    def bm25(self) -> BM25:
        fp = self.store.fingerprint()
        if self._bm25 is not None and self._bm25_fp == fp:
            return self._bm25
        cache = self.settings.data_dir / "bm25.pkl"
        obj = BM25.load(cache, fp)
        if obj is None:
            chunks = self.store.all_chunks(include_references=True)
            obj = BM25().build([c.id for c in chunks], [c.text for c in chunks])
            try:
                obj.save(cache, fp)
            except OSError:
                pass
        self._bm25, self._bm25_fp = obj, fp
        return obj

    # ---- retrieval ------------------------------------------------------------
    def retrieve(self, query: str, k: int | None = None, paper_ids: list[int] | None = None,
                 hybrid: bool | None = None, exclude_references: bool | None = None) -> list[Hit]:
        k = k or int(self.settings.get("retrieval.k", 8))
        hybrid = bool(self.settings.get("retrieval.hybrid", True)) if hybrid is None else hybrid
        exclude_references = (bool(self.settings.get("retrieval.exclude_references", True))
                              if exclude_references is None else exclude_references)
        rrf_k = int(self.settings.get("retrieval.rrf_k", 60))

        c2p = self.store.chunk_paper_map()
        allowed = set(c2p)
        if paper_ids:
            allowed = {cid for cid, pid in c2p.items() if pid in set(paper_ids)}
        if exclude_references:
            allowed -= self.store.reference_chunk_ids()
        if not allowed:
            return []

        pool = max(k * 5, 30)
        dense_rank: dict[int, int] = {}
        bm25_rank: dict[int, int] = {}

        if self.dense_enabled:
            ids, mat = self.store.get_vectors(self.embedder.identity)
            if len(ids):
                mask = np.isin(ids, np.fromiter(allowed, dtype=np.int64))
                if mask.any():
                    q = self.embedder.embed([query], kind="query")[0]
                    sims = mat[mask] @ q
                    sub_ids = ids[mask]
                    order = np.argsort(-sims)[:pool]
                    dense_rank = {int(sub_ids[j]): r for r, j in enumerate(order)}

        if hybrid or not dense_rank:
            for r, (cid, _s) in enumerate(self.bm25.top(query, k=pool, candidate_ids=sorted(allowed))):
                bm25_rank[cid] = r

        fused: dict[int, float] = {}
        for cid, r in dense_rank.items():
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + r)
        for cid, r in bm25_rank.items():
            fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + r)
        top = sorted(fused.items(), key=lambda x: -x[1])[:k]
        chunks = {c.id: c for c in self.store.get_chunks([cid for cid, _ in top])}
        papers: dict[int, Paper] = {}
        hits: list[Hit] = []
        for cid, score in top:
            ch = chunks.get(cid)
            if not ch:
                continue
            if ch.paper_id not in papers:
                papers[ch.paper_id] = self.store.get_paper(ch.paper_id)
            hits.append(Hit(chunk=ch, paper=papers[ch.paper_id], score=score,
                            dense_rank=dense_rank.get(cid), bm25_rank=bm25_rank.get(cid)))
        return hits

    # ---- whole-paper text for analysis ---------------------------------------
    def paper_digest(self, paper_id: int, max_chars: int | None = None) -> str:
        """Paper text for whole-document prompts, with [p.N] markers.
        If the paper fits in the budget, it's the full text (minus references).
        Otherwise sections are filled in priority order so the budget goes to the
        parts that carry the argument (abstract, intro, method, results, conclusion)."""
        max_chars = max_chars or int(self.settings.get("analysis.digest_chars", 40000))
        chunks = self.store.paper_chunks(paper_id, include_references=False)
        # de-overlap: chunks overlap by design; use every chunk but strip the overlap words
        overlap = int(self.settings.get("chunking.overlap_words", 40))
        pieces: list[tuple[int, str, str]] = []  # (idx, section, text)
        prev_page = None
        for c in chunks:
            words = c.text.split()
            if prev_page == c.page and c.idx > 0 and len(words) > overlap:
                words = words[overlap:]
            prev_page = c.page
            pieces.append((c.idx, c.section, " ".join(words)))
        full = _render(pieces, chunks)
        if len(full) <= max_chars:
            return full

        priority = ["abstract", "front matter", "introduction", "conclusion", "conclusions",
                    "conclusions and future work", "discussion", "results", "findings", "results and discussion",
                    "method", "methods", "methodology", "materials and methods", "research design", "approach"]
        rank = {s: i for i, s in enumerate(priority)}
        order = sorted(range(len(pieces)), key=lambda i: (rank.get(pieces[i][1], len(priority) + (0 if _is_methodish(pieces[i][1]) else 1)), pieces[i][0]))
        budget, chosen = max_chars, set()
        for i in order:
            cost = len(pieces[i][2]) + 12
            if cost <= budget:
                chosen.add(i)
                budget -= cost
        kept = [pieces[i] for i in sorted(chosen)]
        kept_chunks = [chunks[i] for i in sorted(chosen)]
        return _render(kept, kept_chunks) + "\n\n[... text truncated to fit the model's context ...]"


def _is_methodish(section: str) -> bool:
    return any(w in section for w in ("method", "approach", "design", "setup", "implementation", "case"))


def _render(pieces: list[tuple[int, str, str]], chunks: list[Chunk]) -> str:
    out: list[str] = []
    last_sec, last_page = None, None
    for (idx, sec, text), ch in zip(pieces, chunks):
        if sec != last_sec:
            out.append(f"\n## {sec.title()}\n")
            last_sec = sec
        if ch.page != last_page:
            out.append(f"[p.{ch.page}] ")
            last_page = ch.page
        out.append(text + " ")
    return "".join(out).strip()
