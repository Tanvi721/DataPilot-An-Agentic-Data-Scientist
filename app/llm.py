"""Thin LLM wrapper around any OpenAI-compatible endpoint (OpenRouter, OpenAI, Gemini...)."""
from __future__ import annotations

from typing import Callable

from app.config import get_settings


class LLMConfigError(RuntimeError):
    """Raised when no usable LLM configuration is available."""


LLMCall = Callable[[str], str]


def _content_to_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # some providers return content blocks
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content)


def make_llm_call(temperature: float = 0.0, system: str | None = None) -> LLMCall:
    """Return a function `call(prompt) -> str`. The client is created lazily so the
    app can start (and ingest documents) before an API key is configured."""
    state: dict = {"client": None}

    def call(prompt: str) -> str:
        settings = get_settings()
        if not settings.llm_api_key:
            raise LLMConfigError(
                "No LLM API key configured. Copy .env.example to .env and set LLM_API_KEY."
            )
        if state["client"] is None:
            from langchain_openai import ChatOpenAI

            state["client"] = ChatOpenAI(
                model=settings.llm_model,
                api_key=settings.llm_api_key,
                base_url=settings.llm_base_url,
                temperature=temperature,
                timeout=90,
                max_retries=2,
            )
        messages = []
        if system:
            messages.append(("system", system))
        messages.append(("human", prompt))
        response = state["client"].invoke(messages)
        return _content_to_text(response.content).strip()

    return call
