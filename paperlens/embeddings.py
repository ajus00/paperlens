"""Embedding backends. Each exposes:

    embed(texts, kind="passage"|"query") -> np.ndarray  (n, dim), L2-normalised
    identity -> str   # stored with the vectors so a model switch triggers a reindex

Backends
  ollama : embeddings served by the local Ollama server (nomic-embed-text by default)
  st     : sentence-transformers; `model` may be a hub name or a local folder, which is
           how a fine-tuned model from finetune/train.py is plugged in
  none   : BM25-only retrieval, no vectors
"""
from __future__ import annotations

import numpy as np
import requests

from .config import Settings


def _normalise(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float32)
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return m / n


class Embedder:
    identity: str = "none"
    dim: int = 0

    def embed(self, texts: list[str], kind: str = "passage") -> np.ndarray:
        raise NotImplementedError

    def available(self) -> tuple[bool, str]:
        return True, "ok"


class NoneEmbedder(Embedder):
    identity = "none"

    def embed(self, texts, kind="passage"):
        raise RuntimeError("embed backend is 'bm25': no dense embeddings available")

    def available(self):
        return True, "bm25 only (no dense embeddings)"


class OllamaEmbedder(Embedder):
    def __init__(self, host: str, model: str, batch_size: int = 32, timeout: int = 300):
        self.host = host.rstrip("/")
        self.model = model
        self.batch_size = batch_size
        self.timeout = timeout
        self.identity = f"ollama:{model}"
        self._dim: int | None = None
        # nomic models are trained with task prefixes; using them measurably helps retrieval
        self._prefixes = ("search_document: ", "search_query: ") if model.startswith("nomic") else ("", "")

    @property
    def dim(self) -> int:  # type: ignore[override]
        if self._dim is None:
            self._dim = int(self.embed(["dimension probe"]).shape[1])
        return self._dim

    def embed(self, texts, kind="passage"):
        prefix = self._prefixes[1] if kind == "query" else self._prefixes[0]
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [prefix + t for t in texts[i:i + self.batch_size]]
            r = requests.post(f"{self.host}/api/embed", json={"model": self.model, "input": batch},
                              timeout=self.timeout)
            r.raise_for_status()
            out.extend(r.json()["embeddings"])
        return _normalise(np.array(out, dtype=np.float32))

    def available(self):
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=3)
            r.raise_for_status()
            names = {m["name"].split(":")[0] for m in r.json().get("models", [])}
            if self.model.split(":")[0] in names:
                return True, f"ollama embeddings '{self.model}' present"
            return False, f"ollama up but embedding model '{self.model}' not pulled (ollama pull {self.model})"
        except Exception as e:  # noqa: BLE001
            return False, f"ollama not reachable at {self.host}: {e}"


class STEmbedder(Embedder):
    def __init__(self, model: str, batch_size: int = 32):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as e:
            raise ImportError("pip install sentence-transformers") from e
        self.model_name = model
        self.model = SentenceTransformer(model)
        self.batch_size = batch_size
        self.identity = f"st:{model}"
        self.dim = int(self.model.get_sentence_embedding_dimension())
        name = model.lower()
        # bge v1.x models expect an instruction on the query side only
        self._query_prefix = (
            "Represent this sentence for searching relevant passages: " if "bge" in name and "m3" not in name else ""
        )
        if "nomic" in name:
            self._prefixes = ("search_document: ", "search_query: ")
        elif "e5" in name:
            self._prefixes = ("passage: ", "query: ")
        else:
            self._prefixes = ("", self._query_prefix)

    def embed(self, texts, kind="passage"):
        prefix = self._prefixes[1] if kind == "query" else self._prefixes[0]
        vecs = self.model.encode([prefix + t for t in texts], batch_size=self.batch_size,
                                 normalize_embeddings=True, show_progress_bar=False,
                                 convert_to_numpy=True)
        return _normalise(vecs)

    def available(self):
        return True, f"sentence-transformers '{self.model_name}' (dim {self.dim})"


def get_embedder(settings: Settings) -> Embedder:
    backend = str(settings.get("embed.backend", "ollama")).lower()
    if backend == "ollama":
        return OllamaEmbedder(host=settings.get("embed.host"), model=settings.get("embed.model"),
                              batch_size=int(settings.get("embed.batch_size", 32)))
    if backend == "st":
        return STEmbedder(model=settings.get("embed.st_model"), batch_size=int(settings.get("embed.batch_size", 32)))
    if backend in ("bm25", "none"):
        return NoneEmbedder()
    raise ValueError(f"unknown embed backend: {backend}")
