"""Step 1 of domain adaptation: build (query, passage) training pairs from YOUR corpus.

For a sample of chunks, the local LLM writes three realistic queries each. Positives are
the chunks themselves; in-batch negatives come for free during training (MNRL loss).
Train/dev split is BY PAPER so evaluation measures generalisation to unseen papers.

    python -m finetune.make_pairs --per-paper 25 --out data/pairs

Produces data/pairs/train.jsonl and data/pairs/dev.jsonl with lines:
    {"query": "...", "chunk_id": 123, "paper_id": 4, "passage": "..."}
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from paperlens import prompts as P
from paperlens.config import Settings
from paperlens.engine import Engine


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/pairs")
    ap.add_argument("--per-paper", type=int, default=25, help="chunks sampled per paper")
    ap.add_argument("--dev-frac", type=float, default=0.2, help="fraction of PAPERS held out for eval")
    ap.add_argument("--min-words", type=int, default=60)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)

    rng = random.Random(args.seed)
    eng = Engine(Settings.load())
    papers = eng.store.list_papers()
    if len(papers) < 2:
        print("need at least 2 papers (one will be held out for evaluation)")
        return 1
    ids = [p.id for p in papers]
    rng.shuffle(ids)
    n_dev = max(1, int(round(len(ids) * args.dev_frac)))
    dev_ids, train_ids = set(ids[:n_dev]), set(ids[n_dev:])
    print(f"{len(train_ids)} train papers, {len(dev_ids)} dev papers")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = {"train": open(out / "train.jsonl", "w", encoding="utf-8"),
             "dev": open(out / "dev.jsonl", "w", encoding="utf-8")}
    counts = {"train": 0, "dev": 0}
    try:
        for p in papers:
            split = "dev" if p.id in dev_ids else "train"
            chunks = [c for c in eng.store.paper_chunks(p.id) if c.n_words >= args.min_words]
            rng.shuffle(chunks)
            for c in chunks[:args.per_paper]:
                try:
                    data = eng.llm.generate_json(P.PAIRS_SYSTEM, P.PAIRS_USER.format(passage=c.text))
                    queries = [q for q in (data.get("queries", []) if isinstance(data, dict) else []) if isinstance(q, str) and len(q) > 8]
                except Exception as e:  # noqa: BLE001
                    print(f"  skip chunk {c.id}: {e}")
                    continue
                for q in queries[:3]:
                    files[split].write(json.dumps({"query": q.strip(), "chunk_id": c.id, "paper_id": p.id,
                                                   "passage": c.text}, ensure_ascii=False) + "\n")
                    counts[split] += 1
            print(f"[{p.id}] {p.short}: {split}, {min(len(chunks), args.per_paper)} chunks -> running total {counts}")
    finally:
        for f in files.values():
            f.close()
    print(f"wrote {counts['train']} train pairs, {counts['dev']} dev pairs to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
