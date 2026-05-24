"""Async OpenAI-compatible vLLM client."""

from __future__ import annotations

import time
from typing import Any, Mapping, Sequence

from openai import AsyncOpenAI


class VLLM_API:
    """Thin async wrapper around a vLLM OpenAI-compatible endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str = "EMPTY",
        model: str | None = None,
        *,
        max_tokens: int = 128,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int | None = 20,
        presence_penalty: float = 0.0,
        timeout: float = 60.0,
        max_retries: int = 2,
        enable_thinking: bool = False,
    ) -> None:
        self.base_url = base_url
        self.api_key = api_key
        self._model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self.timeout = timeout
        self.max_retries = max_retries
        self.enable_thinking = enable_thinking
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=max_retries,
        )

    async def get_model_name(self) -> str:
        """Return the configured model or discover the first served model."""
        if self._model:
            return self._model

        models = await self.client.models.list()
        if not models.data:
            raise RuntimeError("No models returned by the vLLM server.")
        self._model = models.data[0].id
        return self._model

    async def chat(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        request_id: str | None = None,
        **overrides: Any,
    ) -> dict[str, Any]:
        """Send one chat-completion request and return a serializable result."""
        model = await self.get_model_name()
        request_kwargs = self._build_request_kwargs(overrides)
        start_time = time.perf_counter()

        try:
            response = await self.client.chat.completions.create(
                model=model,
                messages=[dict(message) for message in messages],
                **request_kwargs,
            )
            latency_s = time.perf_counter() - start_time
            choice = response.choices[0]
            message = choice.message
            return {
                "request_id": request_id,
                "model": model,
                "content": message.content or "",
                "finish_reason": choice.finish_reason,
                "usage": _dump_model(response.usage),
                "latency_s": latency_s,
                "error": None,
            }
        except Exception as exc:  # noqa: BLE001 - experiment rows should record failures.
            latency_s = time.perf_counter() - start_time
            return {
                "request_id": request_id,
                "model": model,
                "content": "",
                "finish_reason": None,
                "usage": None,
                "latency_s": latency_s,
                "error": {
                    "type": type(exc).__name__,
                    "message": str(exc),
                },
            }

    def _build_request_kwargs(self, overrides: Mapping[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "max_tokens": overrides.get("max_tokens", self.max_tokens),
            "temperature": overrides.get("temperature", self.temperature),
            "top_p": overrides.get("top_p", self.top_p),
            "presence_penalty": overrides.get(
                "presence_penalty",
                self.presence_penalty,
            ),
        }

        enable_thinking = overrides.get("enable_thinking", self.enable_thinking)
        extra_body: dict[str, Any] = {
            "chat_template_kwargs": {"enable_thinking": enable_thinking}
        }
        top_k = overrides.get("top_k", self.top_k)
        if top_k is not None:
            extra_body["top_k"] = top_k

        user_extra_body = overrides.get("extra_body")
        if user_extra_body:
            extra_body = _deep_merge(extra_body, dict(user_extra_body))

        kwargs["extra_body"] = extra_body
        return kwargs


def _dump_model(value: Any) -> Any:
    if value is None:
        return None
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged
