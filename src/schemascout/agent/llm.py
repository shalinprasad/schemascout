"""Ollama LLM client: temperature 0, fixed seed, every call cached on disk."""

from __future__ import annotations

from pathlib import Path

from schemascout.utils.caching import DiskCache
from schemascout.utils.config import LLMCfg


class LLMClient:
    """`complete(prompt)` returns the model's text; identical calls hit the cache.

    The cache key covers model, prompt and every generation option, so changing any
    of them never returns a stale answer.
    """

    def __init__(self, cfg: LLMCfg, cache_dir: str | Path, seed: int, client: object | None = None):
        self.cfg = cfg
        self.seed = seed
        self.cache = DiskCache(cache_dir, "llm")
        self._client = client  # injectable for tests
        self.calls = 0  # real (non-cached) calls
        self.hits = 0

    @property
    def client(self):  # noqa: ANN201 - ollama.Client, imported lazily
        if self._client is None:
            import ollama

            self._client = ollama.Client(timeout=self.cfg.timeout_s)
        return self._client

    def options(self) -> dict:
        return {
            "temperature": self.cfg.temperature,
            "seed": self.seed,
            "num_ctx": self.cfg.num_ctx,
            "num_predict": self.cfg.max_tokens,
        }

    def complete(self, prompt: str) -> str:
        key = DiskCache.key(self.cfg.model, prompt, self.options())
        cached = self.cache.get(key)
        if cached is not None:
            self.hits += 1
            return cached["text"]
        resp = self.client.generate(
            model=self.cfg.model, prompt=prompt, options=self.options(), keep_alive="30m"
        )
        text = resp["response"] if isinstance(resp, dict) else resp.response
        self.calls += 1
        self.cache.set(key, {"text": text, "model": self.cfg.model})
        return text
