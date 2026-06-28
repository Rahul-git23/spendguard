"""SpendGuard -- the public entry point described in README.md's quickstart.

wrap_openai() / wrap_anthropic() are the primary integration pattern: wrap
the client once at construction, then call it exactly like the real client.
track() is the escape hatch for README.md's "Overriding a block on purpose".
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from .context import OverrideContext, TrackContext
from .cost.calculator import CostCalculator
from .cost.estimator import CostEstimator
from .cost.pricing import PricingTable
from .events import DEFAULT_EVENT_LOG_PATH, DEFAULT_MAX_BYTES, EventLog
from .tracker import DEFAULT_THRESHOLD_PCT, SpendTracker
from .wrappers.anthropic import AnthropicClientWrapper
from .wrappers.openai import OpenAIClientWrapper


class SpendGuard:
    def __init__(
        self,
        workspace: str,
        ceiling_usd: float,
        threshold_pct: float = DEFAULT_THRESHOLD_PCT,
        pricing_config_dir: Optional[Path] = None,
        event_log_path: Optional[Path] = None,
        event_log_max_bytes: Optional[int] = DEFAULT_MAX_BYTES,
        log_events: bool = True,
    ) -> None:
        self.workspace = workspace
        self._tracker = SpendTracker(ceiling_usd, threshold_pct)
        pricing = PricingTable(config_dir=pricing_config_dir)
        self._estimator = CostEstimator(pricing)
        self._calculator = CostCalculator(pricing)
        self._override_context = OverrideContext()
        self._event_log = (
            EventLog(
                event_log_path if event_log_path is not None else DEFAULT_EVENT_LOG_PATH,
                max_bytes=event_log_max_bytes,
            )
            if log_events
            else None
        )

    def wrap_openai(self, client: Any) -> OpenAIClientWrapper:
        return OpenAIClientWrapper(
            client,
            self._tracker,
            self._estimator,
            self._calculator,
            self._override_context,
            self.workspace,
            self._event_log,
        )

    def wrap_anthropic(self, client: Any) -> AnthropicClientWrapper:
        return AnthropicClientWrapper(
            client,
            self._tracker,
            self._estimator,
            self._calculator,
            self._override_context,
            self.workspace,
            self._event_log,
        )

    def track(self, model: Optional[str] = None, override: bool = False) -> TrackContext:
        """Escape hatch for one call -- see README.md's "Overriding a block on purpose".

        `model` is accepted for forward-compatible per-call labeling (planned
        for the V1.1 event log) but has no effect yet; `override` is the only
        thing this currently does.
        """
        return TrackContext(self._override_context, override)

    def get_summary(self) -> dict:
        return self._tracker.get_summary()

    @property
    def event_log_path(self) -> Optional[Path]:
        """Where local spend events are being written, or None if logging is disabled."""
        return self._event_log.path if self._event_log is not None else None
