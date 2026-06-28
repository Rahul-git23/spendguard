from __future__ import annotations

from typing import Any

from .base import Provider, Usage


class OpenAIProvider(Provider):
    name = "openai"

    def extract_usage(self, response: Any) -> Usage:
        usage = response.usage
        return Usage(input_tokens=usage.prompt_tokens, output_tokens=usage.completion_tokens)
