"""Step 3: measure whether fine-tuning actually helped, before you trust it.

Retrieval evaluation on the held-out dev pairs (unseen papers): for each query, rank
ALL non-reference chunks in the corpus and check where the true chunk lands.
Reports Recall@1/5/10 and MRR@10 for every retriever you list.

    python -m finetune.eval --pairs data/pairs \
        --st BAAI/bge-small-en-v1.5 --st models/bge-small-tooling --ollama nomic-embed-text --bm25

Typical outcome on a few hundred domain papers: BM25 is a surprisingly strong baseline,
a good general embedding model beats it, and a fine-tuned model adds a few points of
Recall@5 — or nothing, if the synthetic queries were too easy. That is the point of
measuring: do not ship the fine-tuned model into the config on faith.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from paperlens.bm25 import BM25
from paperlens.config import Settings
from paperlens.engine import Engine


def metrics(ranks: list[int | None]) -> dict:
    r = np.array([x if x is not None else 10**9 for x in ranks], dtype=np.int64)
    out = {f"recall@{k}": float((r <= k).mean()) for k in (1, 5, 10)}
    out["mrr@10"] = float(np.mean([1.0 / x if x <= 10 else 0.0 for x in r]))
    out["n"] = int(len(r))
    return out


def rank_of(scores: np.ndarray, ids: np.ndarray, target: int) -> int | None:
    order = np.argsort(-scores)
    pos = np.where(ids[order] == target)[0]
    return int(pos[0]) + 1 if len(pos) else None


def eval_dense(embed_fn, chunks, dev, batch=64) -> dict:
    ids = np.array([c.id for c in chunks], dtype=np.int64)
    mats = []
    for i in range(0, len(chunks), batch):
        mats.append(embed_fn([c.text for c in chunks[i:i + batch]], "passage"))
    mat = np.vstack(mats)
    ranks = []
    for i in range(0, len(dev), batch):
        qs = embed_fn([d["query"] for d in dev[i:i + batch]], "query")
        sims = qs @ mat.T
        for j, d in enumerate(dev[i:i + batch]):
            ranks.append(rank_of(sims[j], ids, d["chunk_id"]))
    return metrics(ranks)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="data/pairs")
    ap.add_argument("--st", action="append", default=[], help="sentence-transformers model name or path (repeatable)")
    ap.add_argument("--ollama", action="append", default=[], help="ollama embedding model (repeatable)")
    ap.add_argument("--bm25", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="cap dev queries (0 = all)")
    args = ap.parse_args(argv)

    eng = Engine(Settings.load())
    dev_path = Path(args.pairs) / "dev.jsonl"
    with open(dev_path, encoding="utf-8") as f:
        dev = [json.loads(line) for line in f if line.strip()]
    if args.limit:
        dev = dev[:args.limit]
    chunks = eng.store.all_chunks(include_references=False)
    valid = {c.id for c in chunks}
    dev = [d for d in dev if d["chunk_id"] in valid]
    print(f"{len(dev)} dev queries over {len(chunks)} candidate chunks\n")

    results: dict[str, dict] = {}
    if args.bm25:
        bm = BM25().build([c.id for c in chunks], [c.text for c in chunks])
        ranks = []
        for d in dev:
            top = bm.top(d["query"], k=10)
            pos = [i for i, (cid, _) in enumerate(top) if cid == d["chunk_id"]]
            ranks.append(pos[0] + 1 if pos else None)
        results["bm25"] = metrics(ranks)
    for name in args.ollama:
        from paperlens.embeddings import OllamaEmbedder
        emb = OllamaEmbedder(host=eng.settings.get("embed.host"), model=name)
        results[f"ollama:{name}"] = eval_dense(lambda t, k, e=emb: e.embed(t, k), chunks, dev)
    for name in args.st:
        from paperlens.embeddings import STEmbedder
        emb = STEmbedder(name)
        results[f"st:{name}"] = eval_dense(lambda t, k, e=emb: e.embed(t, k), chunks, dev)

    if not results:
        print("nothing to evaluate: pass --bm25, --st <model>, and/or --ollama <model>")
        return 1
    print(f"{'retriever':45s} {'R@1':>7s} {'R@5':>7s} {'R@10':>7s} {'MRR@10':>8s}")
    for name, m in results.items():
        print(f"{name:45s} {m['recall@1']:7.3f} {m['recall@5']:7.3f} {m['recall@10']:7.3f} {m['mrr@10']:8.3f}")
    Path("data").mkdir(exist_ok=True)
    Path("data/eval_results.json").write_text(json.dumps(results, indent=2))
    print("\nsaved data/eval_results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
