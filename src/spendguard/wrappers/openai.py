"""OpenAIClientWrapper -- drop-in wrap of an openai.OpenAI() client.

Gates client.chat.completions.create() only; every other attribute on the
client (embeddings, models, files, ...) delegates straight through, ungated.
That's a deliberate MVP scope boundary, not an oversight -- see README.md's
"What this does NOT do (yet)". Streaming (stream=True) is rejected outright
rather than silently mis-tracked, since usage can't be reliably read off a
streamed response in this version.
"""
from __future__ import annotations

import time
from typing import Any, List, Optional

from ..context import OverrideContext
from ..cost.calculator import CostCalculator
from ..cost.estimator import CostEstimator
from ..events import EventLog
from ..providers.openai_provider import OpenAIProvider
from ..tracker import SpendTracker
from ..exceptions import BudgetExceededError
from ._messages import flatten_messages

DEFAULT_MAX_OUTPUT_TOKENS_ESTIMATE = 1024


class _GatedChatCompletions:
    def __init__(
        self,
        real_completions: Any,
        tracker: SpendTracker,
        estimator: CostEstimator,
        calculator: CostCalculator,
        override_context: OverrideContext,
        workspace: str,
        event_log: Optional[EventLog],
    ) -> None:
        self._real = real_completions
        self._tracker = tracker
        self._estimator = estimator
        self._calculator = calculator
        self._override_context = override_context
        self._workspace = workspace
        self._event_log = event_log
        self._provider = OpenAIProvider()

    def _log(
        self, model: str, decision: str, estimated_cost: float, actual_cost=None, reservation_id=None, latency_ms=None
    ) -> None:
        if self._event_log is not None:
            self._event_log.record(
                workspace=self._workspace,
                provider="openai",
                model=model,
                decision=decision,
                estimated_cost_usd=estimated_cost,
                actual_cost_usd=actual_cost,
                reservation_id=reservation_id,
                latency_ms=latency_ms,
            )

    def create(
        self, *, model: str, messages: List[dict], max_tokens: Optional[int] = None, **kwargs: Any
    ) -> Any:
        if kwargs.get("stream"):
            raise NotImplementedError(
                "spendguard does not support stream=True yet -- usage can't be "
                "reliably extracted from a streamed response in this version."
            )

        prompt_text = flatten_messages(messages)
        estimate_output_tokens = (
            max_tokens if max_tokens is not None else DEFAULT_MAX_OUTPUT_TOKENS_ESTIMATE
        )
        estimated_cost = self._estimator.estimate_usd("openai", model, prompt_text, estimate_output_tokens)

        override = self._override_context.current()
        try:
            reservation_id = self._tracker.check_and_reserve(estimated_cost, override=override)
        except BudgetExceededError:
            self._log(model, "blocked", estimated_cost)
            raise

        call_kwargs = dict(kwargs)
        if max_tokens is not None:
            call_kwargs["max_tokens"] = max_tokens

        started_at = time.monotonic()
        try:
            response = self._real.create(model=model, messages=messages, **call_kwargs)
        except Exception:
            latency_ms = (time.monotonic() - started_at) * 1000
            self._tracker.rollback(reservation_id)
            self._log(model, "rolled_back", estimated_cost, reservation_id=reservation_id, latency_ms=latency_ms)
            raise
        latency_ms = (time.monotonic() - started_at) * 1000

        usage = self._provider.extract_usage(response)
        actual_cost = self._calculator.actual_cost_usd("openai", model, usage)
        self._tracker.commit(reservation_id, actual_cost)
        self._log(
            model,
            "allowed_with_override" if override else "allowed",
            estimated_cost,
            actual_cost,
            reservation_id,
            latency_ms,
        )
        return response


class _GatedChat:
    def __init__(
        self,
        real_chat: Any,
        tracker: SpendTracker,
        estimator: CostEstimator,
        calculator: CostCalculator,
        override_context: OverrideContext,
        workspace: str,
        event_log: Optional[EventLog],
    ) -> None:
        self.completions = _GatedChatCompletions(
            real_chat.completions, tracker, estimator, calculator, override_context, workspace, event_log
        )


class OpenAIClientWrapper:
    """Wraps a sync openai.OpenAI() client. Async clients are not wrapped yet."""

    def __init__(
        self,
        client: Any,
        tracker: SpendTracker,
        estimator: CostEstimator,
        calculator: CostCalculator,
        override_context: OverrideContext,
        workspace: str = "default",
        event_log: Optional[EventLog] = None,
    ) -> None:
        self._client = client
        self.chat = _GatedChat(
            client.chat, tracker, estimator, calculator, override_context, workspace, event_log
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)
