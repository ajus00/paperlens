"""A tiny stand-in for the Ollama HTTP API so the ollama code paths can be tested offline.
Embeddings are deterministic hashed bag-of-words vectors (dim 64); chat echoes JSON stubs.
    python tests/fake_ollama.py 11435
"""
from __future__ import annotations

import hashlib
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np

DIM = 64


def embed(text: str) -> list[float]:
    v = np.zeros(DIM, dtype=np.float32)
    for tok in text.lower().split():
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)  # noqa: S324
        v[h % DIM] += 1.0
        v[(h >> 8) % DIM] += 0.5
    n = np.linalg.norm(v) or 1.0
    return (v / n).tolist()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):  # silence
        pass

    def _send(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            return self._send({"models": [{"name": "qwen3:8b"}, {"name": "nomic-embed-text:latest"}]})
        return self._send({"error": "not found"}, 404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        if self.path == "/api/embed":
            inputs = req["input"] if isinstance(req["input"], list) else [req["input"]]
            return self._send({"model": req["model"], "embeddings": [embed(t) for t in inputs]})
        if self.path == "/api/chat":
            user = req["messages"][-1]["content"]
            if req.get("format") == "json":
                content = json.dumps({"fake": True, "chars": len(user), "questions": [
                    {"id": 1, "type": "recall", "question": "fake?", "reference_answer": "fake", "page": "p.1", "key_points": []}]})
            else:
                content = "<think>reasoning...</think>fake answer citing [1]"
            return self._send({"model": req["model"], "message": {"role": "assistant", "content": content}, "done": True})
        return self._send({"error": "not found"}, 404)


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 11435
    HTTPServer(("127.0.0.1", port), H).serve_forever()
