import json
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

from spendguard.exceptions import PricingDataError
from spendguard.cost.pricing import PricingTable


class TestPricingTable(unittest.TestCase):
    def test_loads_known_openai_model(self):
        table = PricingTable()
        price = table.get_price("openai", "gpt-4o-mini")
        self.assertGreater(price.input_per_million, 0)
        self.assertGreater(price.output_per_million, 0)

    def test_loads_known_anthropic_model(self):
        table = PricingTable()
        price = table.get_price("anthropic", "claude-sonnet-4-6")
        self.assertGreater(price.input_per_million, 0)

    def test_unknown_model_raises(self):
        table = PricingTable()
        with self.assertRaises(PricingDataError):
            table.get_price("openai", "not-a-real-model")

    def test_unknown_provider_raises(self):
        table = PricingTable()
        with self.assertRaises(PricingDataError):
            table.get_price("not-a-real-provider", "whatever")

    def test_underscore_keys_are_ignored_as_models(self):
        table = PricingTable()
        with self.assertRaises(PricingDataError):
            table.get_price("openai", "_note")

    def test_stale_pricing_emits_warning(self):
        with TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            (config_dir / "pricing_openai.json").write_text(
                json.dumps({
                    "_version_date": "2020-01-01",
                    "gpt-4o": {"input_per_million": 2.50, "output_per_million": 10.00},
                }),
                encoding="utf-8",
            )
            table = PricingTable(config_dir=config_dir)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                table.get_price("openai", "gpt-4o")
            self.assertTrue(any("days old" in str(w.message) for w in caught))

    def test_fresh_pricing_no_warning(self):
        with TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            from datetime import date
            (config_dir / "pricing_openai.json").write_text(
                json.dumps({
                    "_version_date": date.today().isoformat(),
                    "gpt-4o": {"input_per_million": 2.50, "output_per_million": 10.00},
                }),
                encoding="utf-8",
            )
            table = PricingTable(config_dir=config_dir)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                table.get_price("openai", "gpt-4o")
            self.assertFalse(any("days old" in str(w.message) for w in caught))

    def test_custom_config_dir_overrides_defaults(self):
        with TemporaryDirectory() as tmp:
            config_dir = Path(tmp)
            (config_dir / "pricing_openai.json").write_text(
                json.dumps({"custom-model": {"input_per_million": 1.0, "output_per_million": 2.0}}),
                encoding="utf-8",
            )
            table = PricingTable(config_dir=config_dir)
            price = table.get_price("openai", "custom-model")
            self.assertEqual(price.input_per_million, 1.0)
            self.assertEqual(price.output_per_million, 2.0)


if __name__ == "__main__":
    unittest.main()
