"""Small standard-library client for the loopback llama.cpp OpenAI endpoint."""
from __future__ import annotations

import json
from urllib.error import URLError
from urllib.request import Request, urlopen


class LocalModel:
    def __init__(self, port: int = 8094, timeout: int = 600):
        self.endpoint = f"http://127.0.0.1:{port}"
        self.timeout = timeout
        data = self._request("GET", "/v1/models")
        models = data.get("data", [])
        if len(models) != 1 or "qwen4" not in models[0].get("id", "").lower():
            raise RuntimeError("Ожидалась одна локальная модель Qwen4 на указанном порту.")
        self.model = models[0]["id"]
        self.props = self._request("GET", "/props")
        self.build = self.props.get("build_info")
        if not self.build:
            raise RuntimeError("Локальный сервер не сообщил build_info.")

    def _request(self, method: str, route: str, payload: dict | None = None):
        body = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
        request = Request(
            self.endpoint + route,
            data=body,
            method=method,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except (URLError, TimeoutError) as error:
            raise RuntimeError(f"Не удалось обратиться к локальной модели {self.endpoint}: {error}") from error

    def chat(self, messages: list[dict], *, seed: int, temperature: float = 0.7,
             max_tokens: int = 384, grammar: str | None = None) -> dict:
        payload = {
            "model": self.model,
            "messages": messages,
            "seed": seed,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if grammar:
            payload["grammar"] = grammar
        result = self._request("POST", "/v1/chat/completions", payload)
        if result.get("system_fingerprint") != self.build:
            raise RuntimeError("Изменился build llama.cpp в ходе запуска.")
        choice = result["choices"][0]
        return {
            "text": choice["message"]["content"],
            "finish_reason": choice.get("finish_reason"),
        }
