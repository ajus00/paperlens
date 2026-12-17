"""Tiny dependency-free BM25 over chunk texts.

Used (a) as the lexical half of hybrid retrieval, (b) as the only retriever when
`embed.backend: bm25`, and (c) as the baseline in finetune/eval.py.
"""
from __future__ import annotations

import math
import pickle
import re
from collections import Counter
from pathlib import Path

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
STOP = set("""a an the of and or to in on for with by from at as is are was were be been being this that these those
it its into than then there their they them we our you your he she his her not no but if so such which who whom whose
what when where why how can could may might shall should will would do does did done have has had having also""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP and len(t) > 1]


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.ids: list[int] = []
        self.doc_tf: list[Counter] = []
        self.doc_len: list[int] = []
        self.df: Counter = Counter()
        self.avgdl: float = 0.0
        self.n: int = 0
        self._id_to_pos: dict[int, int] = {}

    def build(self, ids: list[int], texts: list[str]) -> "BM25":
        self.ids = list(ids)
        self.doc_tf = []
        self.doc_len = []
        self.df = Counter()
        for t in texts:
            toks = tokenize(t)
            tf = Counter(toks)
            self.doc_tf.append(tf)
            self.doc_len.append(len(toks))
            self.df.update(tf.keys())
        self.n = len(self.ids)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0
        self._id_to_pos = {cid: i for i, cid in enumerate(self.ids)}
        return self

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        return math.log(1 + (self.n - df + 0.5) / (df + 0.5))

    def scores(self, query: str, candidate_ids: list[int] | None = None) -> dict[int, float]:
        q = tokenize(query)
        if not q or not self.n:
            return {}
        positions = range(self.n) if candidate_ids is None else [self._id_to_pos[c] for c in candidate_ids if c in self._id_to_pos]
        idfs = {t: self.idf(t) for t in set(q)}
        out: dict[int, float] = {}
        for pos in positions:
            tf = self.doc_tf[pos]
            dl = self.doc_len[pos]
            s = 0.0
            for t in q:
                f = tf.get(t)
                if not f:
                    continue
                s += idfs[t] * (f * (self.k1 + 1)) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            if s > 0:
                out[self.ids[pos]] = s
        return out

    def top(self, query: str, k: int = 10, candidate_ids: list[int] | None = None) -> list[tuple[int, float]]:
        sc = self.scores(query, candidate_ids)
        return sorted(sc.items(), key=lambda x: -x[1])[:k]

    # --- persistence -------------------------------------------------------------
    def save(self, path: Path, fingerprint: str) -> None:
        with open(path, "wb") as f:
            pickle.dump({"fp": fingerprint, "obj": self.__dict__}, f)

    @classmethod
    def load(cls, path: Path, fingerprint: str) -> "BM25 | None":
        if not path.exists():
            return None
        try:
            with open(path, "rb") as f:
                blob = pickle.load(f)  # noqa: S301 - our own file
        except Exception:  # noqa: BLE001
            return None
        if blob.get("fp") != fingerprint:
            return None
        obj = cls()
        obj.__dict__.update(blob["obj"])
        return obj
