#!/usr/bin/env bash
# One-time setup while you still have internet. After this, PaperLens runs fully offline.
#   bash scripts/setup_offline.sh            # core: Ollama LLM + Ollama embeddings
#   bash scripts/setup_offline.sh --with-st  # also sentence-transformers (needed for fine-tuning)
set -euo pipefail
LLM_MODEL="${LLM_MODEL:-qwen3:8b}"
EMBED_MODEL="${EMBED_MODEL:-nomic-embed-text}"
ST_MODEL="${ST_MODEL:-BAAI/bge-small-en-v1.5}"

echo "== python deps"
pip install -e .

if ! command -v ollama >/dev/null 2>&1; then
  echo "!! ollama not found. Install it from https://ollama.com/download then re-run this script."
  exit 1
fi
echo "== pulling Ollama models (this is the only big download)"
ollama pull "$LLM_MODEL"
ollama pull "$EMBED_MODEL"

if [[ "${1:-}" == "--with-st" ]]; then
  echo "== sentence-transformers + base model cache (for the fine-tuning path)"
  pip install -e ".[finetune]"
  python - <<PY
from sentence_transformers import SentenceTransformer
m = SentenceTransformer("$ST_MODEL")
print("cached", "$ST_MODEL", "dim", m.get_sentence_embedding_dimension())
PY
  echo "   tip: export HF_HUB_OFFLINE=1 to make sure nothing ever phones home later"
fi

mkdir -p ~/.paperlens
if [[ ! -f ~/.paperlens/config.yaml ]]; then
cat > ~/.paperlens/config.yaml <<YAML
llm:
  backend: ollama
  model: $LLM_MODEL
embed:
  backend: ollama
  model: $EMBED_MODEL
YAML
echo "== wrote ~/.paperlens/config.yaml"
fi
echo "== done. Try:  paperlens add path/to/papers/   then   streamlit run app.py"
