"""Provider abstraction -- the seam a new LLM provider plugs into.

Adding a provider beyond OpenAI/Anthropic (Gemini, Perplexity, etc. -- out of
scope today per product-thesis.md's non-goals, but the reason this seam
exists) means implementing extract_usage() below plus a pricing config file.
SpendTracker, CostEstimator, and CostCalculator never reference a provider's
SDK or response shape directly -- they only see Usage and dollar amounts.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Usage:
    """Real token counts for one completed call, provider-shape already stripped off."""

    input_tokens: int
    output_tokens: int


class Provider(ABC):
    """Translates one provider SDK's response object into a Usage."""

    name: str

    @abstractmethod
    def extract_usage(self, response: Any) -> Usage:
        """Pull real token counts out of a completed API response."""
