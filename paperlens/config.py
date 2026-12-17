"""Configuration for PaperLens.

Resolution order (later wins):
  1. built-in defaults below
  2. ~/.paperlens/config.yaml
  3. ./paperlens.yaml in the current directory
  4. environment variables PAPERLENS_<SECTION>__<KEY>  (e.g. PAPERLENS_LLM__BACKEND=anthropic)

Everything defaults to *offline*: Ollama for both the LLM and the embeddings.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    # Where the database, indexes and fine-tuned models live.
    "data_dir": "~/.paperlens",
    "llm": {
        # ollama | anthropic | openai | echo
        "backend": "ollama",
        "model": "qwen3:8b",                 # ollama model tag
        "host": "http://localhost:11434",    # ollama host
        "num_ctx": 16384,                    # context window requested from ollama
        "temperature": 0.2,
        "max_tokens": 2048,
        "think": False,                      # disable "thinking" on qwen3-style models
        # anthropic backend (online)
        "anthropic_model": "claude-sonnet-5-5",
        # openai-compatible backend (LM Studio, vLLM, llama.cpp server, OpenAI)
        "openai_base_url": "http://localhost:1234/v1",
        "openai_model": "local-model",
        "openai_api_key": "not-needed",
    },
    "embed": {
        # ollama | st | bm25
        #   ollama : nomic-embed-text etc. through the Ollama server (offline after one pull)
        #   st     : sentence-transformers model name or local path (this is where a
        #            fine-tuned model from finetune/train.py plugs in)
        #   bm25   : no embeddings at all, lexical retrieval only (zero downloads)
        "backend": "ollama",
        "model": "nomic-embed-text",
        "host": "http://localhost:11434",
        "st_model": "BAAI/bge-small-en-v1.5",
        "batch_size": 32,
    },
    "retrieval": {
        "k": 8,
        "hybrid": True,              # dense + BM25 fused with reciprocal rank fusion
        "exclude_references": True,  # never retrieve from the bibliography
        "rrf_k": 60,
    },
    "chunking": {
        "chunk_words": 220,
        "overlap_words": 40,
    },
    "analysis": {
        # Characters of paper text handed to the LLM for whole-paper tasks
        # (breakdown / review / quiz). ~4 chars per token; keep well under num_ctx.
        "digest_chars": 40000,
        "quiz_questions": 5,
    },
}


def _deep_update(base: dict, new: dict) -> dict:
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
    return base


def _env_overrides(cfg: dict) -> dict:
    prefix = "PAPERLENS_"
    for key, val in os.environ.items():
        if not key.startswith(prefix):
            continue
        path = key[len(prefix):].lower().split("__")
        node = cfg
        for part in path[:-1]:
            node = node.setdefault(part, {})
        leaf = path[-1]
        old = node.get(leaf)
        if isinstance(old, bool):
            node[leaf] = val.lower() in ("1", "true", "yes", "on")
        elif isinstance(old, int):
            node[leaf] = int(val)
        elif isinstance(old, float):
            node[leaf] = float(val)
        else:
            node[leaf] = val
    return cfg


class Settings:
    def __init__(self, data: dict[str, Any]):
        self._d = data

    @classmethod
    def load(cls, path: str | os.PathLike | None = None) -> "Settings":
        cfg = copy.deepcopy(DEFAULTS)
        candidates = [Path("~/.paperlens/config.yaml").expanduser(), Path("paperlens.yaml")]
        if path:
            candidates = [Path(path)]
        for p in candidates:
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    _deep_update(cfg, yaml.safe_load(f) or {})
        _env_overrides(cfg)
        return cls(cfg)

    def get(self, dotted: str, default: Any = None) -> Any:
        node: Any = self._d
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def set(self, dotted: str, value: Any) -> None:
        parts = dotted.split(".")
        node = self._d
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = value

    @property
    def data_dir(self) -> Path:
        p = Path(str(self.get("data_dir", "~/.paperlens"))).expanduser()
        p.mkdir(parents=True, exist_ok=True)
        return p

    def as_dict(self) -> dict:
        return copy.deepcopy(self._d)

    def dump_yaml(self) -> str:
        return yaml.safe_dump(self._d, sort_keys=False)
