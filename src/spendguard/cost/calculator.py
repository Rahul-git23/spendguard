"""CostCalculator -- turns real, post-call token usage into an actual dollar cost.

Always the source of truth recorded into SpendTracker.commit() -- never the
pre-call estimate, once the provider's real usage numbers are known.
"""
from __future__ import annotations

from ..providers.base import Usage
from .pricing import PricingTable


class CostCalculator:
    def __init__(self, pricing: PricingTable) -> None:
        self._pricing = pricing

    def actual_cost_usd(self, provider: str, model: str, usage: Usage) -> float:
        price = self._pricing.get_price(provider, model)
        return (
            usage.input_tokens / 1_000_000 * price.input_per_million
            + usage.output_tokens / 1_000_000 * price.output_per_million
        )
