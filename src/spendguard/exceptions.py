"""Exceptions raised by spendguard's budget enforcement."""
from __future__ import annotations


class BudgetError(Exception):
    """Base class for all spendguard budget errors."""


class BudgetExceededError(BudgetError):
    """Raised when a call's estimated cost would cross the ceiling's threshold.

    Carries the numbers that caused the block so a caller (or its except clause)
    can report something more useful than the message string alone.
    """

    def __init__(
        self,
        message: str,
        *,
        estimated_cost: float,
        remaining: float,
        threshold_usd: float,
    ) -> None:
        super().__init__(message)
        self.estimated_cost = estimated_cost
        self.remaining = remaining
        self.threshold_usd = threshold_usd


class PricingDataError(BudgetError):
    """Raised when a model's pricing can't be resolved (unknown model, bad config)."""
