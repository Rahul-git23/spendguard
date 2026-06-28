import unittest

from spendguard.cost.calculator import CostCalculator
from spendguard.cost.pricing import PricingTable
from spendguard.providers.base import Usage


class TestCostCalculator(unittest.TestCase):
    def test_actual_cost_matches_pricing_table(self):
        pricing = PricingTable()
        calculator = CostCalculator(pricing)
        price = pricing.get_price("openai", "gpt-4o-mini")

        usage = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
        cost = calculator.actual_cost_usd("openai", "gpt-4o-mini", usage)

        self.assertAlmostEqual(cost, price.input_per_million + price.output_per_million)

    def test_zero_usage_is_zero_cost(self):
        pricing = PricingTable()
        calculator = CostCalculator(pricing)
        usage = Usage(input_tokens=0, output_tokens=0)
        self.assertEqual(calculator.actual_cost_usd("openai", "gpt-4o-mini", usage), 0.0)


if __name__ == "__main__":
    unittest.main()
