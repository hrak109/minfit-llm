"""Unified LLM client supporting Ollama, vLLM, and any OpenAI-compatible endpoint."""
from __future__ import annotations

import contextlib
import os
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from minfit_llm.config import EndpointConfig

_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)
_THOUGHT_RE = re.compile(r"<\|thought\|>[\s\S]*?<\|/thought\|>", re.IGNORECASE)
_CHANNEL_THOUGHT_RE = re.compile(r"<\|channel>thought[\s\S]*?<channel\|>", re.IGNORECASE)


def strip_thoughts(text: str) -> str:
    """Remove reasoning/thinking tags from model replies."""
    cleaned = _CHANNEL_THOUGHT_RE.sub("", text or "")
    cleaned = _THINK_RE.sub("", cleaned)
    cleaned = _THOUGHT_RE.sub("", cleaned)
    return cleaned.strip()


@dataclass
class ChatResult:
    text: str
    latency_ms: float
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_per_sec: float | None = None


class LLMClient:
    """Thread-safe HTTP client for Ollama, vLLM, and OpenAI-compatible APIs."""

    def __init__(self, config: EndpointConfig):
        self.config = config
        self._client = httpx.Client(
            timeout=config.timeout_sec,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16),
        )
        self._no_think_models: set[str] = set()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> LLMClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _is_native_ollama(self) -> bool:
        return self.config.provider == "ollama"

    def _ollama_root(self) -> str:
        base = self.config.base_url.rstrip("/")
        root = base[:-3] if base.endswith("/v1") else base
        env_host = os.environ.get("OLLAMA_HOST", "").strip()
        if env_host and ("127.0.0.1" in root or "localhost" in root):
            return env_host if env_host.startswith("http") else f"http://{env_host}"
        return root

    def unload_model(self, model: str | None = None) -> None:
        """Ask local Ollama to immediately evict a model from GPU VRAM (keep_alive=0)."""
        if not self._is_native_ollama():
            return
        target = model or self.config.model
        if not target or target == "auto":
            return
        with contextlib.suppress(Exception):
            self._client.post(
                f"{self._ollama_root()}/api/generate",
                json={"model": target, "keep_alive": 0},
                timeout=15.0,
            )

    def unload_all_models(self) -> list[str]:
        """Query local Ollama /api/ps and evict every currently loaded model from RAM & VRAM."""
        if not self._is_native_ollama():
            return []
        evicted: list[str] = []
        try:
            resp = self._client.get(f"{self._ollama_root()}/api/ps", timeout=10.0)
            if resp.status_code == 200:
                for entry in resp.json().get("models") or []:
                    name = str(entry.get("name") or entry.get("model") or "").strip()
                    if name:
                        self.unload_model(name)
                        evicted.append(name)
        except Exception:
            pass
        return evicted

    def delete_model(self, model: str) -> bool:
        """Delete a temporary local Ollama model tag to reclaim scratch disk space."""
        if not self._is_native_ollama() or not model:
            return False
        try:
            resp = self._client.request(
                "DELETE",
                f"{self._ollama_root()}/api/delete",
                json={"name": model},
                timeout=15.0,
            )
            return resp.status_code == 200
        except Exception:
            return False

    def chat(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        disable_thinking: bool = True,
        retries: int = 2,
        seed: int | None = None,
    ) -> ChatResult:
        target_model = model or self.config.model
        temp = self.config.temperature if temperature is None else temperature
        max_tok = self.config.max_tokens if max_tokens is None else max_tokens
        eff_seed = self.config.seed if seed is None else seed

        last_exc: Exception | None = None
        for attempt in range(max(1, retries + 1)):
            t0 = time.perf_counter()
            try:
                if self._is_native_ollama():
                    opts: dict[str, Any] = {
                        "temperature": temp,
                        "num_predict": max_tok,
                        "num_ctx": self.config.num_ctx,
                    }
                    if eff_seed is not None:
                        opts["seed"] = int(eff_seed)
                    payload: dict[str, Any] = {
                        "model": target_model,
                        "messages": messages,
                        "stream": False,
                        "options": opts,
                    }
                    if disable_thinking and target_model not in self._no_think_models:
                        payload["think"] = False
                    resp = self._client.post(f"{self._ollama_root()}/api/chat", json=payload)
                    if resp.status_code == 400 and "think" in payload and "think" in resp.text.lower():
                        self._no_think_models.add(target_model)
                        payload.pop("think", None)
                        resp = self._client.post(f"{self._ollama_root()}/api/chat", json=payload)
                    resp.raise_for_status()
                    data = resp.json()
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    raw_text = (data.get("message") or {}).get("content", "")
                    eval_cnt = int(data.get("eval_count") or 0)
                    eval_dur_ns = int(data.get("eval_duration") or 0)
                    tps = (
                        round(eval_cnt / (eval_dur_ns / 1e9), 2)
                        if (eval_cnt > 0 and eval_dur_ns > 0)
                        else None
                    )
                    return ChatResult(
                        text=strip_thoughts(raw_text),
                        latency_ms=round(elapsed_ms, 2),
                        prompt_tokens=int(data.get("prompt_eval_count") or 0),
                        completion_tokens=eval_cnt,
                        tokens_per_sec=tps,
                    )

                base = self.config.base_url.rstrip("/")
                url = f"{base}/chat/completions" if base.endswith("/v1") else f"{base}/v1/chat/completions"
                headers = {"Content-Type": "application/json"}
                if self.config.api_key and self.config.api_key != "EMPTY":
                    headers["Authorization"] = f"Bearer {self.config.api_key}"
                payload = {
                    "model": target_model,
                    "messages": messages,
                    "temperature": temp,
                    "max_tokens": max_tok,
                }
                if eff_seed is not None:
                    payload["seed"] = int(eff_seed)
                resp = self._client.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                raw_text = ((data.get("choices") or [{}])[0].get("message") or {}).get("content", "")
                usage = data.get("usage") or {}
                comp_toks = int(usage.get("completion_tokens") or 0)
                tps = (
                    round(comp_toks / (elapsed_ms / 1000.0), 2)
                    if (comp_toks > 0 and elapsed_ms > 0)
                    else None
                )
                return ChatResult(
                    text=strip_thoughts(raw_text),
                    latency_ms=round(elapsed_ms, 2),
                    prompt_tokens=int(usage.get("prompt_tokens") or 0),
                    completion_tokens=comp_toks,
                    tokens_per_sec=tps,
                )
            except (httpx.TimeoutException, httpx.ConnectError, httpx.HTTPStatusError) as exc:
                last_exc = exc
                if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500:
                    raise
                if attempt < retries:
                    time.sleep(min(2.0 * (attempt + 1), 6.0))
                    continue
                raise
        assert last_exc is not None
        raise last_exc
