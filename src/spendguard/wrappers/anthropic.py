"""AnthropicClientWrapper -- drop-in wrap of an anthropic.Anthropic() client.

Gates client.messages.create() only; everything else delegates straight
through, ungated -- same MVP scope boundary as OpenAIClientWrapper. Streaming
is rejected outright for the same reason: usage can't be reliably read off a
streamed response in this version.
"""
from __future__ import annotations

import time
from typing import Any, List, Optional

from ..context import OverrideContext
from ..cost.calculator import CostCalculator
from ..cost.estimator import CostEstimator
from ..events import EventLog
from ..exceptions import BudgetExceededError
from ..providers.anthropic_provider import AnthropicProvider
from ..tracker import SpendTracker
from ._messages import flatten_messages


class _GatedMessages:
    def __init__(
        self,
        real_messages: Any,
        tracker: SpendTracker,
        estimator: CostEstimator,
        calculator: CostCalculator,
        override_context: OverrideContext,
        workspace: str,
        event_log: Optional[EventLog],
    ) -> None:
        self._real = real_messages
        self._tracker = tracker
        self._estimator = estimator
        self._calculator = calculator
        self._override_context = override_context
        self._workspace = workspace
        self._event_log = event_log
        self._provider = AnthropicProvider()

    def _log(
        self, model: str, decision: str, estimated_cost: float, actual_cost=None, reservation_id=None, latency_ms=None
    ) -> None:
        if self._event_log is not None:
            self._event_log.record(
                workspace=self._workspace,
                provider="anthropic",
                model=model,
                decision=decision,
                estimated_cost_usd=estimated_cost,
                actual_cost_usd=actual_cost,
                reservation_id=reservation_id,
                latency_ms=latency_ms,
            )

    def create(self, *, model: str, max_tokens: int, messages: List[dict], **kwargs: Any) -> Any:
        if kwargs.get("stream"):
            raise NotImplementedError(
                "spendguard does not support stream=True yet -- usage can't be "
                "reliably extracted from a streamed response in this version."
            )

        prompt_text = flatten_messages(messages)
        estimated_cost = self._estimator.estimate_usd("anthropic", model, prompt_text, max_tokens)

        override = self._override_context.current()
        try:
            reservation_id = self._tracker.check_and_reserve(estimated_cost, override=override)
        except BudgetExceededError:
            self._log(model, "blocked", estimated_cost)
            raise

        started_at = time.monotonic()
        try:
            response = self._real.create(model=model, max_tokens=max_tokens, messages=messages, **kwargs)
        except Exception:
            latency_ms = (time.monotonic() - started_at) * 1000
            self._tracker.rollback(reservation_id)
            self._log(model, "rolled_back", estimated_cost, reservation_id=reservation_id, latency_ms=latency_ms)
            raise
        latency_ms = (time.monotonic() - started_at) * 1000

        usage = self._provider.extract_usage(response)
        actual_cost = self._calculator.actual_cost_usd("anthropic", model, usage)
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


class AnthropicClientWrapper:
    """Wraps a sync anthropic.Anthropic() client. Async clients are not wrapped yet."""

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
        self.messages = _GatedMessages(
            client.messages, tracker, estimator, calculator, override_context, workspace, event_log
        )

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)
