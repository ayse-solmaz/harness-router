"""LLM istemci katmanı. Harness'lar yalnızca `LLMClient.chat` arayüzünü bilir,
böylece Ollama / vLLM / API arasında geçiş tek bir sınıf değişikliğidir."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol

import requests


@dataclass
class Completion:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float


class DegenerateOutput(Exception):
    """Model aynı token'ı tekrarlayıp durdu (Ollama: 'token repeat limit reached')."""


class LLMClient(Protocol):
    def chat(
        self,
        model: str,
        messages: list[dict],
        *,
        temperature: float = 0.0,
        max_tokens: int = 512,
        stop: list[str] | None = None,
        json_schema: dict | None = None,
        seed: int | None = None,
    ) -> Completion: ...


class OllamaClient:
    """Ollama'nın yerel /api/chat uç noktası. `json_schema` verilirse Ollama
    çıktıyı grammar ile o şemaya zorlar (structured outputs)."""

    def __init__(self, base_url: str = "http://localhost:11434", timeout: float = 300):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def chat(self, model, messages, *, temperature=0.0, max_tokens=512,
             stop=None, json_schema=None, seed=None) -> Completion:
        options = {"temperature": temperature, "num_predict": max_tokens}
        if stop:
            options["stop"] = stop
        if seed is not None:
            options["seed"] = seed
        payload = {"model": model, "messages": messages, "stream": False, "options": options}
        if json_schema is not None:
            payload["format"] = json_schema
        t0 = time.perf_counter()
        r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=self.timeout)
        if not r.ok:   # Ollama hata sebebini gövdede döner; mesaja ekle
            if "repeat limit" in r.text:
                # model döngüye girdi: altyapı hatası değil, modelin başarısızlığı
                raise DegenerateOutput(r.text[:300])
            raise requests.HTTPError(f"{r.status_code} {r.reason}: {r.text[:300]}", response=r)
        data = r.json()
        return Completion(
            text=data["message"]["content"],
            prompt_tokens=data.get("prompt_eval_count", 0),
            completion_tokens=data.get("eval_count", 0),
            latency_s=time.perf_counter() - t0,
        )


class OpenAICompatClient:
    """vLLM, llama.cpp server, LM Studio veya herhangi bir OpenAI-uyumlu API için."""

    def __init__(self, base_url: str = "http://localhost:8000/v1", api_key: str = "EMPTY",
                 timeout: float = 300):
        self.base_url = base_url.rstrip("/")
        self.headers = {"Authorization": f"Bearer {api_key}"}
        self.timeout = timeout

    def chat(self, model, messages, *, temperature=0.0, max_tokens=512,
             stop=None, json_schema=None, seed=None) -> Completion:
        payload = {"model": model, "messages": messages, "temperature": temperature,
                   "max_tokens": max_tokens}
        if stop:
            payload["stop"] = stop
        if seed is not None:
            payload["seed"] = seed
        if json_schema is not None:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "output", "schema": json_schema, "strict": True},
            }
        t0 = time.perf_counter()
        r = requests.post(f"{self.base_url}/chat/completions", json=payload,
                          headers=self.headers, timeout=self.timeout)
        r.raise_for_status()
        data = r.json()
        usage = data.get("usage", {})
        return Completion(
            text=data["choices"][0]["message"]["content"] or "",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            latency_s=time.perf_counter() - t0,
        )


def make_client(backend: str, base_url: str | None = None) -> LLMClient:
    if backend == "ollama":
        return OllamaClient(base_url or "http://localhost:11434")
    if backend == "openai":
        return OpenAICompatClient(base_url or "http://localhost:8000/v1")
    if backend == "mock":
        from .mock import MockClient
        return MockClient()
    raise ValueError(f"bilinmeyen backend: {backend}")
