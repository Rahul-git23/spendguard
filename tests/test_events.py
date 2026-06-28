import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from spendguard.events import EventLog
from spendguard.session import SpendGuard

from .fakes import FakeOpenAIClient


class TestEventLog(unittest.TestCase):
    def test_record_appends_one_json_line(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            log = EventLog(path)
            log.record(
                workspace="demo",
                provider="openai",
                model="gpt-4o-mini",
                decision="allowed",
                estimated_cost_usd=0.01,
                actual_cost_usd=0.009,
                reservation_id="abc",
            )
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            entry = json.loads(lines[0])
            self.assertEqual(entry["workspace"], "demo")
            self.assertEqual(entry["decision"], "allowed")
            self.assertEqual(entry["actual_cost_usd"], 0.009)

    def test_creates_parent_directory(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "events.jsonl"
            log = EventLog(path)
            log.record(
                workspace="demo",
                provider="openai",
                model="gpt-4o-mini",
                decision="allowed",
                estimated_cost_usd=0.01,
            )
            self.assertTrue(path.exists())

    def test_records_latency_when_given(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            log = EventLog(path)
            log.record(
                workspace="demo",
                provider="openai",
                model="gpt-4o-mini",
                decision="allowed",
                estimated_cost_usd=0.01,
                latency_ms=123.4,
            )
            entry = json.loads(path.read_text(encoding="utf-8").strip())
            self.assertEqual(entry["latency_ms"], 123.4)

    def test_rotates_when_max_bytes_exceeded(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            # One line here is ~219 bytes; cap a few lines above that so rotation
            # actually has room to keep the file under the cap (a single line
            # bigger than max_bytes is still written whole, same caveat as
            # logging.handlers.RotatingFileHandler -- this cap isn't that case).
            log = EventLog(path, max_bytes=500)

            for _ in range(20):
                log.record(
                    workspace="demo",
                    provider="openai",
                    model="gpt-4o-mini",
                    decision="allowed",
                    estimated_cost_usd=0.01,
                )

            rotated = path.with_name(path.name + ".1")
            self.assertTrue(rotated.exists())  # rotation actually happened
            # bounded: current file plus the one rotated file, never an unbounded history
            self.assertLessEqual(path.stat().st_size, 500)

    def test_unbounded_when_max_bytes_is_none(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            log = EventLog(path, max_bytes=None)

            for _ in range(20):
                log.record(
                    workspace="demo",
                    provider="openai",
                    model="gpt-4o-mini",
                    decision="allowed",
                    estimated_cost_usd=0.01,
                )

            rotated = path.with_name(path.name + ".1")
            self.assertFalse(rotated.exists())
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 20)


class TestSpendGuardEventLogPath(unittest.TestCase):
    def test_event_log_path_reflects_custom_path(self):
        with TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "events.jsonl"
            guard = SpendGuard(workspace="demo", ceiling_usd=1000.0, event_log_path=log_path)
            self.assertEqual(guard.event_log_path, log_path)

    def test_event_log_path_is_none_when_logging_disabled(self):
        guard = SpendGuard(workspace="demo", ceiling_usd=1000.0, log_events=False)
        self.assertIsNone(guard.event_log_path)


class TestSpendGuardEventLogging(unittest.TestCase):
    def test_allowed_call_is_logged(self):
        with TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "events.jsonl"
            guard = SpendGuard(workspace="demo", ceiling_usd=1000.0, event_log_path=log_path)
            client = guard.wrap_openai(FakeOpenAIClient(usage=(100, 50)))

            client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=100,
            )

            entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["decision"], "allowed")
            self.assertEqual(entries[0]["workspace"], "demo")
            self.assertIsNotNone(entries[0]["actual_cost_usd"])
            self.assertIsNotNone(entries[0]["latency_ms"])
            self.assertGreaterEqual(entries[0]["latency_ms"], 0.0)

    def test_blocked_call_is_logged_with_no_actual_cost(self):
        with TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "events.jsonl"
            # ceiling=0.001 → threshold=$0.00025 — tiny so the 6M-char prompt
            # always exceeds the budget regardless of tiktoken or price changes.
            guard = SpendGuard(workspace="demo", ceiling_usd=0.001, event_log_path=log_path)
            client = guard.wrap_openai(FakeOpenAIClient())

            from spendguard.exceptions import BudgetExceededError

            with self.assertRaises(BudgetExceededError):
                client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": "x" * 6_000_000}],
                    max_tokens=100_000,
                )

            entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["decision"], "blocked")
            self.assertIsNone(entries[0]["actual_cost_usd"])

    def test_override_call_is_logged_as_allowed_with_override(self):
        with TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "events.jsonl"
            guard = SpendGuard(workspace="demo", ceiling_usd=1.0, event_log_path=log_path)
            client = guard.wrap_openai(FakeOpenAIClient())

            with guard.track(override=True):
                client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=[{"role": "user", "content": "x" * 6_000_000}],
                    max_tokens=100_000,
                )

            entries = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(entries[0]["decision"], "allowed_with_override")

    def test_log_events_false_writes_nothing(self):
        with TemporaryDirectory() as tmp:
            log_path = Path(tmp) / "events.jsonl"
            guard = SpendGuard(
                workspace="demo", ceiling_usd=1000.0, event_log_path=log_path, log_events=False
            )
            client = guard.wrap_openai(FakeOpenAIClient())

            client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "hello"}],
                max_tokens=100,
            )

            self.assertFalse(log_path.exists())


if __name__ == "__main__":
    unittest.main()
