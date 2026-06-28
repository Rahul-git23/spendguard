import unittest

from spendguard.exceptions import BudgetExceededError
from spendguard.session import SpendGuard

from .fakes import FakeAnthropicClient, FakeOpenAIClient


class TestSpendGuardOpenAI(unittest.TestCase):
    def test_successful_call_commits_actual_cost(self):
        guard = SpendGuard(workspace="test", ceiling_usd=1000.0, log_events=False)  # threshold = 250.0
        fake_client = FakeOpenAIClient(usage=(1_000_000, 1_000_000))  # cheap relative to threshold
        client = guard.wrap_openai(fake_client)

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=100,
        )

        self.assertEqual(response.usage.prompt_tokens, 1_000_000)
        self.assertEqual(fake_client.completions.calls[0]["model"], "gpt-4o-mini")
        summary = guard.get_summary()
        self.assertGreater(summary["spent"], 0.0)
        self.assertEqual(summary["reserved"], 0.0)  # committed, nothing left in flight

    def test_blocked_call_raises_and_never_reaches_the_real_client(self):
        # ceiling=0.001 → threshold=$0.00025. Even with exact tiktoken counts a
        # 6M-char prompt costs far more than that, making this test immune to
        # both tiktoken being installed or not and to future price changes.
        guard = SpendGuard(workspace="test", ceiling_usd=0.001, log_events=False)
        fake_client = FakeOpenAIClient()
        client = guard.wrap_openai(fake_client)

        with self.assertRaises(BudgetExceededError):
            client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "x" * 6_000_000}],
                max_tokens=100_000,
            )

        self.assertEqual(fake_client.completions.calls, [])  # blocked before the real call

    def test_override_lets_a_blocked_call_through(self):
        guard = SpendGuard(workspace="test", ceiling_usd=1.0, log_events=False)  # threshold = 0.25
        fake_client = FakeOpenAIClient()
        client = guard.wrap_openai(fake_client)

        with guard.track(model="gpt-4o-mini", override=True):
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "x" * 6_000_000}],
                max_tokens=100_000,
            )

        self.assertEqual(len(fake_client.completions.calls), 1)
        self.assertIsNotNone(response)

    def test_override_does_not_leak_outside_the_with_block(self):
        # ceiling=0.001 → threshold=$0.00025 — tiny so the 6M-char prompt is
        # always over-budget regardless of tiktoken presence or price changes.
        guard = SpendGuard(workspace="test", ceiling_usd=0.001, log_events=False)
        fake_client = FakeOpenAIClient()
        client = guard.wrap_openai(fake_client)

        with guard.track(override=True):
            client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "x" * 6_000_000}],
                max_tokens=100_000,
            )

        with self.assertRaises(BudgetExceededError):
            client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "x" * 6_000_000}],
                max_tokens=100_000,
            )

    def test_failed_real_call_rolls_back_the_reservation(self):
        guard = SpendGuard(workspace="test", ceiling_usd=1000.0, log_events=False)
        fake_client = FakeOpenAIClient(raise_error=RuntimeError("upstream broke"))
        client = guard.wrap_openai(fake_client)

        with self.assertRaises(RuntimeError):
            client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=100,
            )

        summary = guard.get_summary()
        self.assertEqual(summary["spent"], 0.0)
        self.assertEqual(summary["reserved"], 0.0)

    def test_streaming_is_rejected(self):
        guard = SpendGuard(workspace="test", ceiling_usd=1000.0, log_events=False)
        client = guard.wrap_openai(FakeOpenAIClient())

        with self.assertRaises(NotImplementedError):
            client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "hello"}],
                stream=True,
            )

    def test_unwrapped_attributes_delegate_to_the_real_client(self):
        guard = SpendGuard(workspace="test", ceiling_usd=1000.0, log_events=False)
        client = guard.wrap_openai(FakeOpenAIClient())
        self.assertEqual(client.models, "untouched-attribute")


class TestSpendGuardAnthropic(unittest.TestCase):
    def test_successful_call_commits_actual_cost(self):
        guard = SpendGuard(workspace="test", ceiling_usd=1000.0, log_events=False)
        fake_client = FakeAnthropicClient(usage=(1_000_000, 1_000_000))
        client = guard.wrap_anthropic(fake_client)

        response = client.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            messages=[{"role": "user", "content": "hello"}],
        )

        self.assertEqual(response.usage.input_tokens, 1_000_000)
        summary = guard.get_summary()
        self.assertGreater(summary["spent"], 0.0)

    def test_blocked_call_raises_and_never_reaches_the_real_client(self):
        guard = SpendGuard(workspace="test", ceiling_usd=1.0, log_events=False)
        fake_client = FakeAnthropicClient()
        client = guard.wrap_anthropic(fake_client)

        with self.assertRaises(BudgetExceededError):
            client.messages.create(
                model="claude-sonnet-4-6",
                max_tokens=100_000,
                messages=[{"role": "user", "content": "x" * 1_000_000}],
            )

        self.assertEqual(fake_client.messages.calls, [])


if __name__ == "__main__":
    unittest.main()
