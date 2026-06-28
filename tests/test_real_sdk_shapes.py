"""Verifies OpenAIProvider/AnthropicProvider against the REAL installed SDK's
response types -- not the hand-rolled SimpleNamespace fakes in fakes.py.

This is the cheapest way to close most of the "never run against a real
provider SDK" gap from stage5-release-gates.md without making a real network
call (no API key, no cost, no internet needed): construct genuine
openai.types / anthropic.types objects, the same classes the real SDK
returns, and confirm extract_usage() reads the fields it actually has. What
this does NOT cover: an actual live network round trip (that needs real
API keys and incurs real, if tiny, provider cost -- a deliberate decision,
not an oversight).
"""
import unittest

from spendguard.providers.anthropic_provider import AnthropicProvider
from spendguard.providers.openai_provider import OpenAIProvider


class TestOpenAIProviderAgainstRealSDKTypes(unittest.TestCase):
    def test_extract_usage_from_a_real_chat_completion_object(self):
        from openai.types.chat import ChatCompletion
        from openai.types.chat.chat_completion import Choice
        from openai.types.chat.chat_completion_message import ChatCompletionMessage
        from openai.types.completion_usage import CompletionUsage

        response = ChatCompletion(
            id="chatcmpl-test",
            choices=[
                Choice(
                    finish_reason="stop",
                    index=0,
                    message=ChatCompletionMessage(role="assistant", content="hi"),
                )
            ],
            created=0,
            model="gpt-4o-mini",
            object="chat.completion",
            usage=CompletionUsage(prompt_tokens=120, completion_tokens=80, total_tokens=200),
        )

        usage = OpenAIProvider().extract_usage(response)
        self.assertEqual(usage.input_tokens, 120)
        self.assertEqual(usage.output_tokens, 80)


class TestAnthropicProviderAgainstRealSDKTypes(unittest.TestCase):
    def test_extract_usage_from_a_real_message_object(self):
        from anthropic.types import Message, TextBlock, Usage

        response = Message(
            id="msg-test",
            content=[TextBlock(type="text", text="hi")],
            model="claude-sonnet-4-6",
            role="assistant",
            type="message",
            usage=Usage(input_tokens=200, output_tokens=150),
        )

        usage = AnthropicProvider().extract_usage(response)
        self.assertEqual(usage.input_tokens, 200)
        self.assertEqual(usage.output_tokens, 150)


if __name__ == "__main__":
    unittest.main()
