"""spendguard -- blocks an over-budget LLM API call before it happens.

Build status: Stage 4 (core platform build), matching README.md's quickstart.
SpendGuard.wrap_openai() / wrap_anthropic() / track() are implemented and
gate client.chat.completions.create() / client.messages.create() respectively
-- every other client attribute (embeddings, models, ...) and streaming calls
(stream=True) are explicitly out of scope for this MVP wrapper, not silently
mishandled. Pricing data in config/ is placeholder, not verified current
rates -- see cost/pricing.py.
"""
from .exceptions import BudgetError, BudgetExceededError, PricingDataError
from .tracker import SpendTracker
from .cost import CostCalculator, CostEstimator, ModelPrice, PricingTable
from .providers import AnthropicProvider, OpenAIProvider, Provider, Usage
from .session import SpendGuard
from .wrappers import AnthropicClientWrapper, OpenAIClientWrapper

__version__ = "0.1.0"

__all__ = [
    "SpendGuard",
    "SpendTracker",
    "BudgetError",
    "BudgetExceededError",
    "PricingDataError",
    "CostCalculator",
    "CostEstimator",
    "ModelPrice",
    "PricingTable",
    "Provider",
    "Usage",
    "OpenAIProvider",
    "AnthropicProvider",
    "OpenAIClientWrapper",
    "AnthropicClientWrapper",
]
