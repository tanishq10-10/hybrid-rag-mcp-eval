"""Local Ollama LLM provider for Qwen 4B with RTX 2050 VRAM bounds and SHA-256 disk cache."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

DEFAULT_OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
DEFAULT_QWEN_MODEL = "qwen3:4b"
DEFAULT_LLM_CACHE_PATH = ROOT_DIR / "artifacts" / "llm_cache.jsonl"

DEFAULT_OLLAMA_OPTIONS: dict[str, Any] = {
    "num_ctx": 2048,
    "num_predict": 220,
    "temperature": 0.0,
    "seed": 42,
}

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class LLMResponse:
    """Structured response returned by OllamaProvider."""

    content: str
    model: str
    cached: bool
    latency_ms: float
    cache_key: str


def strip_thinking_tags(text: str) -> str:
    """Remove any <think>...</think> blocks emitted by reasoning models."""
    cleaned = _THINK_BLOCK_RE.sub("", text or "")
    # Handle truncated unclosed <think> block if num_predict terminated mid-thought
    if "<think>" in cleaned.lower() and "</think>" not in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        prefix = cleaned[:idx].strip()
        if prefix:
            return prefix
    return cleaned.strip()


def _is_loopback_url(url: str) -> bool:
    """Return True when url targets localhost/127.0.0.1 loopback."""
    lowered = url.lower()
    return "://localhost" in lowered or "://127.0.0.1" in lowered or "://[::1]" in lowered


def detect_qwen_4b_model(
    base_url: str = DEFAULT_OLLAMA_BASE_URL,
    default_model: str = DEFAULT_QWEN_MODEL,
    timeout: float = 5.0,
    session: requests.Session | None = None,
) -> str:
    """Auto-detect a local Qwen 4B tag via Ollama /api/tags, defaulting to qwen3:4b."""
    if session is not None:
        client = session
    else:
        client = requests.Session()
        if _is_loopback_url(base_url):
            client.trust_env = False
    tags_url = f"{base_url.rstrip('/')}/api/tags"
    try:
        response = client.get(tags_url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except Exception:
        return default_model

    model_names = [
        str(entry.get("name", "")).strip()
        for entry in payload.get("models", [])
        if entry.get("name")
    ]
    if not model_names:
        return default_model

    # Exact preference first, then any Qwen 4B variant tag
    for exact in (default_model, f"{default_model}-latest"):
        for name in model_names:
            if name.lower() == exact.lower():
                return name

    for name in model_names:
        lowered = name.lower()
        if "qwen" in lowered and "4b" in lowered:
            return name

    return default_model


class OllamaProvider:
    """Ollama client tuned for 4 GB RTX 2050 VRAM with SHA-256 JSONL response caching."""

    def __init__(
        self,
        model: str | None = None,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        cache_path: Path | str = DEFAULT_LLM_CACHE_PATH,
        options: dict[str, Any] | None = None,
        think: bool = False,
        response_format: str | dict[str, Any] | None = None,
        timeout: float = 90.0,
        auto_detect: bool = True,
        session: requests.Session | None = None,
    ) -> None:
        base_url = base_url.rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3]
        self.base_url = base_url
        self.cache_path = Path(cache_path)
        self.options: dict[str, Any] = {**DEFAULT_OLLAMA_OPTIONS, **(options or {})}
        self.think = bool(think)
        self.response_format = response_format
        self.timeout = float(timeout)
        if session is not None:
            self._session = session
        else:
            self._session = requests.Session()
            if _is_loopback_url(self.base_url):
                self._session.trust_env = False
        self._think_supported = True

        if model is not None:
            self.model = model
        elif auto_detect:
            self.model = detect_qwen_4b_model(
                base_url=self.base_url,
                default_model=DEFAULT_QWEN_MODEL,
                timeout=min(5.0, self.timeout),
                session=self._session,
            )
        else:
            self.model = DEFAULT_QWEN_MODEL

        self._cache: dict[str, dict[str, Any]] = {}
        self._load_cache()

    def _load_cache(self) -> None:
        """Load existing SHA-256 cached LLM responses from disk."""
        if not self.cache_path.exists():
            return
        with self.cache_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    record = json.loads(stripped)
                    key = record.get("cache_key")
                    if isinstance(key, str) and "content" in record:
                        self._cache[key] = record
                except json.JSONDecodeError:
                    continue

    def _append_cache(self, record: dict[str, Any]) -> None:
        """Persist a single cache entry to artifacts/llm_cache.jsonl."""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._cache[record["cache_key"]] = record

    def compute_cache_key(
        self,
        messages: list[dict[str, str]],
        response_format: str | dict[str, Any] | None = None,
    ) -> str:
        """Compute deterministic SHA-256 key over model, messages, options, think, and format."""
        effective_format = (
            response_format if response_format is not None else self.response_format
        )
        canonical = json.dumps(
            {
                "model": self.model,
                "messages": messages,
                "options": self.options,
                "think": self.think,
                "format": effective_format,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _post_chat(
        self,
        messages: list[dict[str, str]],
        include_think: bool,
        response_format: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Send a single non-streaming /api/chat request to Ollama with cold-load retry."""
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": self.options,
        }
        if include_think:
            payload["think"] = self.think
        effective_format = (
            response_format if response_format is not None else self.response_format
        )
        if effective_format is not None:
            payload["format"] = effective_format

        for attempt in range(2):
            attempt_payload = dict(payload)
            if attempt == 1:
                attempt_payload["options"] = {
                    **self.options,
                    "temperature": max(float(self.options.get("temperature", 0.0)), 0.2),
                    "repeat_penalty": max(float(self.options.get("repeat_penalty", 1.0)), 1.15),
                }
            response = self._session.post(
                f"{self.base_url}/api/chat",
                json=attempt_payload,
                timeout=self.timeout,
            )
            if response.status_code >= 400:
                body_text = response.text or ""
                if include_think and "think" in body_text.lower():
                    raise _UnsupportedThinkError(body_text)
                if response.status_code >= 500 and attempt == 0:
                    time.sleep(0.5)
                    continue
                response.raise_for_status()
            return response.json()

        raise RuntimeError("Ollama /api/chat failed after retry.")

    def chat(
        self,
        messages: list[dict[str, str]],
        use_cache: bool = True,
        response_format: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Execute a chat completion with SHA-256 caching and automatic think fallback."""
        effective_format = (
            response_format if response_format is not None else self.response_format
        )
        cache_key = self.compute_cache_key(messages, response_format=effective_format)
        if use_cache and cache_key in self._cache:
            cached_entry = self._cache[cache_key]
            return LLMResponse(
                content=str(cached_entry["content"]),
                model=str(cached_entry.get("model", self.model)),
                cached=True,
                latency_ms=0.0,
                cache_key=cache_key,
            )

        t0 = time.perf_counter()
        try:
            data = self._post_chat(
                messages,
                include_think=self._think_supported,
                response_format=effective_format,
            )
        except _UnsupportedThinkError:
            self._think_supported = False
            data = self._post_chat(
                messages,
                include_think=False,
                response_format=effective_format,
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        message = data.get("message") or {}
        raw_content = str(message.get("content", "") or data.get("response", ""))
        content = strip_thinking_tags(raw_content)

        if use_cache:
            self._append_cache(
                {
                    "cache_key": cache_key,
                    "model": self.model,
                    "options": self.options,
                    "think": self.think,
                    "format": effective_format,
                    "content": content,
                    "latency_ms": round(elapsed_ms, 3),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            )

        return LLMResponse(
            content=content,
            model=self.model,
            cached=False,
            latency_ms=elapsed_ms,
            cache_key=cache_key,
        )

    def generate(
        self,
        prompt: str,
        system: str | None = None,
        use_cache: bool = True,
        response_format: str | dict[str, Any] | None = None,
    ) -> LLMResponse:
        """Convenience wrapper building chat messages from optional system + user prompt."""
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        return self.chat(
            messages=messages,
            use_cache=use_cache,
            response_format=response_format,
        )


class _UnsupportedThinkError(RuntimeError):
    """Internal marker raised when Ollama rejects the 'think' parameter."""
