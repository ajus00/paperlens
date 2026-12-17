"""Step 2: fine-tune a sentence-transformers embedding model on your pairs.

    pip install "sentence-transformers>=3.0" torch
    python -m finetune.train --base BAAI/bge-small-en-v1.5 --pairs data/pairs --out models/bge-small-tooling

Loss: MultipleNegativesRankingLoss (contrastive, in-batch negatives) — the standard
recipe for adapting a retriever to a domain with only positive pairs. Then point the
config at the result and reindex:

    embed:
      backend: st
      st_model: models/bge-small-tooling
    $ paperlens reindex

Note: a fine-tuned model can only be served through the `st` backend, not through Ollama.
Runs on CPU for a small model (bge-small: ~33M params); a GPU just makes it faster.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def load_pairs(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="BAAI/bge-small-en-v1.5")
    ap.add_argument("--pairs", default="data/pairs")
    ap.add_argument("--out", default="models/finetuned")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-seq-length", type=int, default=384)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args(argv)

    try:
        from sentence_transformers import InputExample, SentenceTransformer, losses  # type: ignore
        from torch.utils.data import DataLoader  # type: ignore
    except ImportError:
        print('pip install "sentence-transformers>=3.0" torch')
        return 1

    random.seed(args.seed)
    train = load_pairs(Path(args.pairs) / "train.jsonl")
    if len(train) < 50:
        print(f"only {len(train)} training pairs; run make_pairs with more papers / --per-paper first")
        return 1
    # one example per query; de-duplicate passages inside a batch as much as a shuffle allows
    examples = [InputExample(texts=[p["query"], p["passage"]]) for p in train]
    random.shuffle(examples)

    model = SentenceTransformer(args.base)
    model.max_seq_length = args.max_seq_length
    loader = DataLoader(examples, shuffle=True, batch_size=args.batch_size, drop_last=True)
    loss = losses.MultipleNegativesRankingLoss(model)
    steps = len(loader) * args.epochs
    warmup = max(10, int(0.1 * steps))
    print(f"training {args.base} on {len(examples)} pairs: {args.epochs} epochs, {steps} steps, warmup {warmup}")
    model.fit(train_objectives=[(loader, loss)], epochs=args.epochs, warmup_steps=warmup,
              optimizer_params={"lr": args.lr}, show_progress_bar=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save(str(out))
    (out / "FINETUNE_INFO.json").write_text(json.dumps({
        "base": args.base, "pairs": len(examples), "epochs": args.epochs, "batch_size": args.batch_size,
        "lr": args.lr, "max_seq_length": args.max_seq_length}, indent=2))
    print(f"saved to {out}/  — now set embed.backend: st, embed.st_model: {out} and run `paperlens reindex`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
