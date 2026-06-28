"""CostEstimator -- pre-call cost estimate from a prompt and max output size.

Zero required dependency: input tokens are approximated at ~4 characters per
token unless tiktoken is installed (pip install spendguard[tiktoken]), in
which case OpenAI prompts get exact cl100k_base counts. The estimate only has
to be close enough to gate correctly -- CostCalculator always recomputes the
real cost from the provider's own usage numbers after the call resolves.
"""
from __future__ import annotations

from .pricing import PricingTable

CHARS_PER_TOKEN_APPROX = 4

try:
    import tiktoken

    _ENCODING = tiktoken.get_encoding("cl100k_base")
except ImportError:
    _ENCODING = None


def _count_input_tokens(prompt_text: str, provider: str) -> int:
    if _ENCODING is not None and provider == "openai":
        return max(1, len(_ENCODING.encode(prompt_text)))
    return max(1, len(prompt_text) // CHARS_PER_TOKEN_APPROX)


class CostEstimator:
    def __init__(self, pricing: PricingTable) -> None:
        self._pricing = pricing

    def estimate_usd(
        self,
        provider: str,
        model: str,
        prompt_text: str,
        max_output_tokens: int,
    ) -> float:
        price = self._pricing.get_price(provider, model)
        input_tokens = _count_input_tokens(prompt_text, provider)
        return (
            input_tokens / 1_000_000 * price.input_per_million
            + max_output_tokens / 1_000_000 * price.output_per_million
        )
