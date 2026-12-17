"""LLM backends. All of them expose the same two calls:

    generate(system, user, json_mode=False) -> str
    chat(system, messages, json_mode=False) -> str      # messages: [{"role","content"}]

Backends
  ollama    - local, offline (default)
  openai    - any OpenAI-compatible server: LM Studio, vLLM, llama.cpp, or OpenAI itself
  anthropic - Claude API (online)
  echo      - deterministic stub for tests and dry runs
"""
from __future__ import annotations

import json
import re
from typing import Callable

import requests

from .config import Settings

THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def strip_think(text: str) -> str:
    return THINK_RE.sub("", text or "").strip()


def parse_json(text: str):
    """Extract the first JSON object/array from an LLM reply. Tolerates code fences
    and leading prose. Raises ValueError if nothing parses."""
    text = strip_think(text)
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.MULTILINE)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # find outermost braces/brackets
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        raise ValueError("no JSON found in LLM output")
    start = min(starts)
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    end = text.rfind(closer)
    if end <= start:
        raise ValueError("unbalanced JSON in LLM output")
    candidate = text[start:end + 1]
    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        # remove trailing commas, a common small-model slip
        candidate = re.sub(r",\s*([}\]])", r"\1", candidate)
        return json.loads(candidate)


class LLM:
    name = "base"

    def chat(self, system: str, messages: list[dict], json_mode: bool = False) -> str:
        raise NotImplementedError

    def generate(self, system: str, user: str, json_mode: bool = False) -> str:
        return self.chat(system, [{"role": "user", "content": user}], json_mode=json_mode)

    def generate_json(self, system: str, user: str, retries: int = 1):
        """Ask for JSON and parse it; on failure, ask once more with a stricter nudge."""
        last_err: Exception | None = None
        prompt = user
        for _ in range(retries + 1):
            raw = self.generate(system, prompt, json_mode=True)
            try:
                return parse_json(raw)
            except (ValueError, json.JSONDecodeError) as e:  # noqa: PERF203
                last_err = e
                prompt = user + "\n\nReturn ONLY a single valid JSON value. No prose, no code fences."
        raise ValueError(f"LLM did not return valid JSON: {last_err}")

    def available(self) -> tuple[bool, str]:
        return True, "ok"


class OllamaLLM(LLM):
    name = "ollama"

    def __init__(self, host: str, model: str, num_ctx: int = 16384, temperature: float = 0.2,
                 max_tokens: int = 2048, think: bool = False, timeout: int = 600):
        self.host = host.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.think = think
        self.timeout = timeout

    def chat(self, system, messages, json_mode=False):
        payload = {
            "model": self.model,
            "stream": False,
            "messages": [{"role": "system", "content": system}] + messages,
            "options": {
                "temperature": self.temperature,
                "num_ctx": self.num_ctx,
                "num_predict": self.max_tokens,
            },
            "think": self.think,
        }
        if json_mode:
            payload["format"] = "json"
        r = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        r.raise_for_status()
        return strip_think(r.json()["message"]["content"])

    def available(self):
        try:
            r = requests.get(f"{self.host}/api/tags", timeout=3)
            r.raise_for_status()
            names = {m["name"] for m in r.json().get("models", [])}
            base = {n.split(":")[0] for n in names}
            if self.model in names or self.model.split(":")[0] in base:
                return True, f"ollama up, model '{self.model}' present"
            return False, f"ollama up but model '{self.model}' not pulled (run: ollama pull {self.model})"
        except Exception as e:  # noqa: BLE001
            return False, f"ollama not reachable at {self.host}: {e}"


class OpenAICompatLLM(LLM):
    name = "openai"

    def __init__(self, base_url: str, model: str, api_key: str = "not-needed",
                 temperature: float = 0.2, max_tokens: int = 2048, timeout: int = 600):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def chat(self, system, messages, json_mode=False):
        payload = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}] + messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        r = requests.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers={"Authorization": f"Bearer {self.api_key}"},
            timeout=self.timeout,
        )
        if r.status_code == 400 and json_mode:
            # some local servers reject response_format; retry without it
            payload.pop("response_format", None)
            r = requests.post(f"{self.base_url}/chat/completions", json=payload,
                              headers={"Authorization": f"Bearer {self.api_key}"}, timeout=self.timeout)
        r.raise_for_status()
        return strip_think(r.json()["choices"][0]["message"]["content"])

    def available(self):
        try:
            r = requests.get(f"{self.base_url}/models", headers={"Authorization": f"Bearer {self.api_key}"}, timeout=3)
            r.raise_for_status()
            return True, f"openai-compatible server up at {self.base_url}"
        except Exception as e:  # noqa: BLE001
            return False, f"openai-compatible server not reachable: {e}"


class AnthropicLLM(LLM):
    name = "anthropic"

    def __init__(self, model: str, temperature: float = 0.2, max_tokens: int = 2048):
        try:
            import anthropic  # type: ignore
        except ImportError as e:
            raise ImportError("pip install anthropic   (and set ANTHROPIC_API_KEY)") from e
        self._client = anthropic.Anthropic()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def chat(self, system, messages, json_mode=False):
        sys_prompt = system
        if json_mode:
            sys_prompt += "\n\nRespond with a single valid JSON value and nothing else."
        resp = self._client.messages.create(
            model=self.model,
            system=sys_prompt,
            messages=messages,
            max_tokens=self.max_tokens,
            temperature=self.temperature,
        )
        return "".join(getattr(b, "text", "") for b in resp.content)

    def available(self):
        import os
        if not os.environ.get("ANTHROPIC_API_KEY"):
            return False, "ANTHROPIC_API_KEY not set"
        return True, f"anthropic model {self.model}"


class EchoLLM(LLM):
    """Deterministic stub. `responder(system, messages, json_mode) -> str` can be supplied
    by tests to script answers; otherwise returns a short summary of what it was asked."""
    name = "echo"

    def __init__(self, responder: Callable[[str, list[dict], bool], str] | None = None):
        self.responder = responder
        self.calls: list[dict] = []

    def chat(self, system, messages, json_mode=False):
        self.calls.append({"system": system, "messages": messages, "json_mode": json_mode})
        if self.responder:
            return self.responder(system, messages, json_mode)
        last = messages[-1]["content"]
        if json_mode:
            return json.dumps({"_echo": True, "prompt_chars": len(last)})
        return f"[echo] system={len(system)} chars, prompt={len(last)} chars"


def get_llm(settings: Settings) -> LLM:
    backend = str(settings.get("llm.backend", "ollama")).lower()
    if backend == "ollama":
        return OllamaLLM(
            host=settings.get("llm.host"),
            model=settings.get("llm.model"),
            num_ctx=int(settings.get("llm.num_ctx", 16384)),
            temperature=float(settings.get("llm.temperature", 0.2)),
            max_tokens=int(settings.get("llm.max_tokens", 2048)),
            think=bool(settings.get("llm.think", False)),
        )
    if backend == "openai":
        return OpenAICompatLLM(
            base_url=settings.get("llm.openai_base_url"),
            model=settings.get("llm.openai_model"),
            api_key=settings.get("llm.openai_api_key", "not-needed"),
            temperature=float(settings.get("llm.temperature", 0.2)),
            max_tokens=int(settings.get("llm.max_tokens", 2048)),
        )
    if backend == "anthropic":
        return AnthropicLLM(
            model=settings.get("llm.anthropic_model"),
            temperature=float(settings.get("llm.temperature", 0.2)),
            max_tokens=int(settings.get("llm.max_tokens", 2048)),
        )
    if backend == "echo":
        return EchoLLM()
    raise ValueError(f"unknown llm backend: {backend}")
