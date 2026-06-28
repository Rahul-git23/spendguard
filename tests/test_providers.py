import unittest
from types import SimpleNamespace

from spendguard.providers.anthropic_provider import AnthropicProvider
from spendguard.providers.openai_provider import OpenAIProvider


class TestOpenAIProvider(unittest.TestCase):
    def test_extract_usage_from_response_shape(self):
        response = SimpleNamespace(usage=SimpleNamespace(prompt_tokens=120, completion_tokens=80))
        usage = OpenAIProvider().extract_usage(response)
        self.assertEqual(usage.input_tokens, 120)
        self.assertEqual(usage.output_tokens, 80)


class TestAnthropicProvider(unittest.TestCase):
    def test_extract_usage_from_response_shape(self):
        response = SimpleNamespace(usage=SimpleNamespace(input_tokens=200, output_tokens=150))
        usage = AnthropicProvider().extract_usage(response)
        self.assertEqual(usage.input_tokens, 200)
        self.assertEqual(usage.output_tokens, 150)


if __name__ == "__main__":
    unittest.main()
