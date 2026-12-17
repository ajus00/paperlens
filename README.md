# PaperLens

[![MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE) [![site](https://img.shields.io/badge/site-ajumenon.com%2Fpaperlens-0a5bd3)](https://ajumenon.com/paperlens/)

Offline-first research-paper analysis. Index a folder of PDFs once, then:

| Mode | What you get |
|---|---|
| **Ask** | Retrieval-augmented Q&A over one paper or the whole corpus, every claim cited `[n]` back to paper + page + section |
| **Breakdown** | Structured JSON/Markdown: research questions, gap, contribution, method, data, findings, stated limitations, future work |
| **Review** | A hostile-but-fair peer review: claims vs. evidence strength, methodological gaps, overclaims, missing related work, inconsistencies, questions for the authors, verdict |
| **Quiz** | The app writes recall / understanding / critique questions, grades your answers, shows what you missed |
| **Compare** | Side-by-side table + where papers agree, conflict, uniquely contribute, and the gap none of them fills |
| **Related** | Nearest papers in your corpus to a given one |

![Critical review of a paper in PaperLens](docs/screenshots/review.jpg)

Everything runs on your machine. The only network traffic is to your own Ollama server on `localhost`
(or to Claude / an OpenAI-compatible endpoint **if you choose** that backend).

## Why there is no "train the NLP model" step

What you called *training on relevant documents* is **indexing**: the papers are chunked, embedded and stored;
at question time the relevant chunks are retrieved and handed to a pretrained LLM. No gradient descent, no GPU,
seconds per paper. A model you trained yourself on a few hundred PDFs would read papers *worse* than a
pretrained one — the pretraining is the whole reason it works.

Fine-tuning does exist here, but as a **measured, optional** module in `finetune/`: it adapts the *embedding*
model (the retriever) to your domain's vocabulary, and `finetune/eval.py` tells you whether that actually
improved Recall@k before you switch it on. That is also the publishable part, if you want one.

## Architecture

```
PDF ──pymupdf──▶ pages ──clean/dehyphenate/strip headers──▶ sections ──▶ chunks (220 words, 40 overlap, page + section tagged)
                                                                            │
                                                              ┌─────────────┴─────────────┐
                                                              ▼                           ▼
                                                   dense vectors (Ollama / ST)     BM25 (pure Python)
                                                              └───── reciprocal rank fusion ─────┘
                                                                            │
      question ──▶ retrieve top-k (filters: paper ids, no references) ──▶ LLM (Ollama / Claude / OpenAI-compat) ──▶ answer + [n] cites
      paper   ──▶ digest (full text with [p.N] markers, or priority-filled if too long) ──▶ LLM ──▶ breakdown / review / quiz (cached in SQLite)
```

Storage is a single SQLite file (`~/.paperlens/paperlens.db`): papers, chunks, vectors (tagged with the
embedder identity, so switching models triggers a clean reindex), cached analyses.

## Desktop app (no Python needed)

Grab the build for your OS from the [latest release](https://github.com/ajus00/paperlens/releases/latest)
(`PaperLens-windows.zip`, `PaperLens-macos-arm64.zip`, `PaperLens-linux.zip`), unzip, double-click.
It still needs [Ollama](https://ollama.com/download) installed — the app checks, pulls the two models on
first run with a progress bar, then opens the UI in your browser. The binaries are unsigned: Windows
SmartScreen → *More info → Run anyway*; macOS → right-click → *Open*.

The binaries are produced by `.github/workflows/build.yml` on GitHub's Windows/macOS/Linux runners with
PyInstaller (`build_tools/build_app.py`) and smoke-tested there against a fake Ollama before release.
They are the Streamlit app + CLI engine; the fine-tuning scripts stay source-only (they need PyTorch).

## Install from source (while you still have internet)

```bash
git clone <this folder>  &&  cd paperlens
pip install -e .                       # core
bash scripts/setup_offline.sh          # pulls qwen3:8b + nomic-embed-text into Ollama, writes ~/.paperlens/config.yaml
# optional, for the fine-tuning path:
bash scripts/setup_offline.sh --with-st
```

Needs [Ollama](https://ollama.com/download) running. Default models: `qwen3:8b` (LLM, ~5 GB) and
`nomic-embed-text` (embeddings, ~270 MB). On a machine with 16 GB+ VRAM, set `llm.model: gemma3:27b` or
`qwen3:32b` in the config — the critical-review quality scales strongly with model size. Anything under
~7B parameters produces reviews that are mostly restatement; don't trust them.

After setup, pull the network cable: nothing else is fetched.

## Use

```bash
paperlens add ~/papers/                       # folder or individual PDFs; duplicates are skipped by content hash
paperlens list
paperlens ask "how is retrieval precision evaluated across these papers?"
paperlens ask "what feature set do they use?" --papers 3,7
paperlens breakdown 3
paperlens review 3
paperlens quiz 3 -n 5                         # interactive; grades each answer
paperlens compare 3 7 12 --focus "knowledge reuse in the design phase"
paperlens related 3
paperlens status                              # backend health, counts, un-embedded chunks
paperlens reindex                             # after changing embed.* in the config
```

UI (same engine, runs in your browser on localhost):

```bash
streamlit run app.py
```

## Configuration

`~/.paperlens/config.yaml` or `./paperlens.yaml` (see `paperlens.example.yaml`); any key can also be set as an
environment variable, e.g. `PAPERLENS_LLM__BACKEND=anthropic`.

```yaml
llm:
  backend: ollama        # ollama | openai | anthropic | echo
  model: qwen3:8b
  num_ctx: 16384         # raise if you have the memory; whole papers then fit without truncation
embed:
  backend: ollama        # ollama | st | bm25
  model: nomic-embed-text
retrieval:
  k: 8
  hybrid: true           # dense + BM25 fused; set false for dense-only
```

Switching to Claude when online: `pip install -e ".[anthropic]"`, `export ANTHROPIC_API_KEY=...`,
`llm.backend: anthropic`. Reviews get noticeably sharper; nothing else changes.

`embed.backend: bm25` needs no model at all — lexical retrieval only. It is a stronger baseline than people
expect on technical text with distinctive vocabulary (part names, method names), which is exactly why it is
kept in the hybrid.

## Domain adaptation (the optional "train on my papers" step)

```bash
# 1. synthetic (query, passage) pairs from your corpus, split by paper for honest evaluation
python -m finetune.make_pairs --per-paper 25 --out data/pairs

# 2. contrastive fine-tune of a small embedding model (CPU is fine for bge-small)
python -m finetune.train --base BAAI/bge-small-en-v1.5 --pairs data/pairs --out models/bge-small-tooling

# 3. does it actually retrieve better on papers it never saw?
python -m finetune.eval --pairs data/pairs --bm25 --ollama nomic-embed-text \
       --st BAAI/bge-small-en-v1.5 --st models/bge-small-tooling
```

Only if step 3 shows a real gain: set `embed.backend: st`, `embed.st_model: models/bge-small-tooling`, run
`paperlens reindex`. A fine-tuned model can only be served through the `st` backend, not through Ollama.

Expect: BM25 is hard to beat on narrow jargon; a general embedding model wins on paraphrased questions; the
fine-tuned model adds a few points of Recall@5 *if* the synthetic queries were realistic. The LLM that writes
the pairs matters — a small model writes queries that copy the passage's words, which inflates the score
without improving real retrieval. Spot-check `data/pairs/train.jsonl`.

## What is and isn't verified

Tested end to end in a sandbox with **no network**: PDF parsing, section detection, reference stripping,
chunking, SQLite store, BM25, hybrid fusion, dense retrieval and the Ollama LLM/embedding code paths (against
`tests/fake_ollama.py`, a stand-in server), caching, all CLI commands, every Streamlit page, and the
fine-tuning scripts' plumbing. `pytest tests/` runs in under a second.

Not run here: a real Ollama model, the Claude backend, the sentence-transformers download, an actual
fine-tuning run. They are written against the current APIs but the first real run is on you — `paperlens status`
is the first thing to check.

Known limits:
- Section detection is heuristic. Two-column PDFs with odd reading order, scanned PDFs (no text layer) and
  heavily formula-laden pages degrade the chunks; the retrieval still works, the breakdown gets vaguer.
  For scanned PDFs run OCR first (e.g. `ocrmypdf`).
- Page citations come from the PDF's physical page index, not the journal's printed page numbers.
- Whole-paper tasks truncate papers longer than `analysis.digest_chars` by section priority
  (abstract, intro, conclusion, discussion, results, methods first). Raise `num_ctx` + `digest_chars` if your
  machine allows; a 16k context fits most 8–12 page papers whole.
- The review is only as critical as the model. Small local models tend to be polite. The prompt pushes
  against that; model size pushes harder.

## Screenshots

| Ask the corpus | Structured breakdown | Quiz |
|---|---|---|
| ![](docs/screenshots/ask.jpg) | ![](docs/screenshots/breakdown.jpg) | ![](docs/screenshots/quiz.jpg) |

| Compare papers | Library |
|---|---|
| ![](docs/screenshots/compare.jpg) | ![](docs/screenshots/library.jpg) |

The screenshots show the two synthetic sample papers from `tests/` with canned model output, so the UI can be shown without a GPU; your own papers and model will of course read differently.

## Citation

```
Menon, A. S. (2026). PaperLens (version 0.1.0). https://github.com/ajus00/paperlens
```

## Layout

```
paperlens/
  config.py      defaults, YAML + env overrides
  ingest.py      PDF → cleaned pages → sections → chunks
  store.py       SQLite: papers, chunks, vectors, cached analyses
  bm25.py        dependency-free BM25
  embeddings.py  ollama | sentence-transformers | none
  llm.py         ollama | openai-compatible | anthropic | echo, JSON parsing, <think> stripping
  engine.py      ingestion, indexing, hybrid retrieval, paper digest
  prompts.py     every prompt, in one place
  analyze.py     ask / breakdown / review / quiz / grade / compare / related
  cli.py
app.py           Streamlit UI
launcher.py      desktop entry point: checks Ollama, pulls models, starts the UI
build_tools/     PyInstaller build, packaging, smoke test, icons
finetune/        make_pairs.py · train.py · eval.py
scripts/setup_offline.sh
tests/           pytest suite, synthetic PDFs, fake Ollama server
```
