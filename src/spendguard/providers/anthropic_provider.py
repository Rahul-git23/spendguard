from __future__ import annotations

from typing import Any

from .base import Provider, Usage


class AnthropicProvider(Provider):
    name = "anthropic"

    def extract_usage(self, response: Any) -> Usage:
        usage = response.usage
        return Usage(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
