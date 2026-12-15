"""Structured-output LLM interface for query routing."""

import json
import os
from abc import ABC, abstractmethod
from typing import Any


class LLMClient(ABC):
    @abstractmethod
    def complete_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Complete a prompt with JSON matching the supplied schema."""


class OpenAICompatibleClient(LLMClient):
    """Client for OpenAI-compatible APIs; configuration is provided only by env."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None):
        resolved_base_url = (
            base_url or os.getenv("LLM_BASE_URL") or None
        )
        key = api_key or os.getenv("LLM_API_KEY")
        if (
            not key
            and resolved_base_url
            and "generativelanguage.googleapis.com" in resolved_base_url
        ):
            key = os.getenv("GEMINI_API_KEY")
        if not key:
            raise RuntimeError(
                "LLM_API_KEY is not configured. Copy .env.example to .env and set "
                "credentials for your chosen OpenAI-compatible provider."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("The openai package is required for the configured LLM client") from exc

        self.model = model
        self.client = OpenAI(
            api_key=key,
            base_url=resolved_base_url,
            max_retries=5,
        )

    def complete_json(self, prompt: str, schema: dict[str, Any]) -> dict[str, Any]:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        if not content:
            raise ValueError("LLM returned an empty JSON response")
        result = json.loads(content)
        if not isinstance(result, dict):
            raise ValueError("LLM JSON response must be an object")
        return result

    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1800,
    ) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        content = response.choices[0].message.content
        if not content or not content.strip():
            raise ValueError("LLM returned an empty answer")
        return content.strip()
