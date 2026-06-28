import unittest
from unittest.mock import patch

import spendguard.cost.estimator as estimator_mod
from spendguard.cost.estimator import CHARS_PER_TOKEN_APPROX, CostEstimator
from spendguard.cost.pricing import PricingTable


class TestCostEstimator(unittest.TestCase):
    def setUp(self):
        self.pricing = PricingTable()
        self.estimator = CostEstimator(self.pricing)

    def test_estimate_uses_char_approximation_without_tiktoken(self):
        # Force the char-approximation path regardless of whether tiktoken is installed
        # in the current environment. This test specifically validates that fallback, so
        # it patches _ENCODING to None — the same state as a no-tiktoken install.
        prompt = "x" * 400  # 400 chars -> 100 tokens at the 4-chars-per-token approximation
        price = self.pricing.get_price("openai", "gpt-4o-mini")
        max_output_tokens = 50

        expected_input_tokens = len(prompt) // CHARS_PER_TOKEN_APPROX
        expected = (
            expected_input_tokens / 1_000_000 * price.input_per_million
            + max_output_tokens / 1_000_000 * price.output_per_million
        )

        with patch.object(estimator_mod, "_ENCODING", None):
            estimate = self.estimator.estimate_usd("openai", "gpt-4o-mini", prompt, max_output_tokens)
        self.assertAlmostEqual(estimate, expected)

    def test_empty_prompt_still_counts_at_least_one_token(self):
        # Must be > 0 regardless of whether tiktoken is installed (both paths now use max(1, …)).
        estimate = self.estimator.estimate_usd("openai", "gpt-4o-mini", "", max_output_tokens=0)
        self.assertGreater(estimate, 0.0)

    def test_longer_prompt_costs_more(self):
        short = self.estimator.estimate_usd("openai", "gpt-4o-mini", "x" * 40, max_output_tokens=10)
        long = self.estimator.estimate_usd("openai", "gpt-4o-mini", "x" * 4000, max_output_tokens=10)
        self.assertGreater(long, short)


if __name__ == "__main__":
    unittest.main()
