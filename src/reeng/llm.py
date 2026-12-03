"""Інтерфейс до мовних моделей.

``ChatModel`` — мінімальний протокол. ``OpenAICompatModel`` працює з будь-яким сервером,
що підтримує ``/chat/completions`` (хмарні провайдери, Ollama, vLLM). Для відтворюваності
експериментів фіксуються назва моделі, температура 0 та seed, а витрати токенів накопичуються.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Protocol


class ChatModel(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class LLMError(RuntimeError):
    pass


class ScriptedModel:
    """Детермінована «модель» для тестів і демонстрації: відповідь задає функція або список."""

    def __init__(self, name: str, script: Callable[[str, str], str] | list[str]):
        self.name = name
        self._script = script
        self._i = 0
        self.calls: list[tuple[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if callable(self._script):
            return self._script(system, user)
        out = self._script[min(self._i, len(self._script) - 1)]
        self._i += 1
        return out


@dataclass
class OpenAICompatModel:
    name: str
    base_url: str = "http://localhost:11434/v1"
    api_key: str | None = None
    temperature: float = 0.0
    seed: int | None = 0
    timeout: float = 180.0
    max_tokens: int | None = None
    usage: Usage = field(default_factory=Usage)

    def complete(self, system: str, user: str) -> str:
        body: dict = {
            "model": self.name,
            "temperature": self.temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if self.seed is not None:
            body["seed"] = self.seed
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(
            self.base_url.rstrip("/") + "/chat/completions",
            data=json.dumps(body).encode("utf-8"), headers=headers, method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as e:
            raise LLMError(f"запит до {self.base_url} не вдався: {e}") from e
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"неочікувана відповідь моделі: {str(data)[:200]}") from e
        u = data.get("usage") or {}
        self.usage.calls += 1
        self.usage.prompt_tokens += int(u.get("prompt_tokens", 0))
        self.usage.completion_tokens += int(u.get("completion_tokens", 0))
        return text or ""
