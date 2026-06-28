"""SpendTracker — thread-safe ceiling enforcement with atomic reservation.

Per README.md's "How the ceiling actually works" and prd.md's matching workflow,
spendguard mirrors runtime/cost_ledger.py's hard rule: a call is blocked once
cumulative spend plus its estimate would cross 25% of the founder-set ceiling.

cost_ledger.py checks that rule against spend already recorded, which is safe for
a single sequential caller but not for concurrent ones -- two calls firing at the
same instant can each see room under the threshold and both proceed, together
overshooting it. That gap is exactly the failure mode this product's own pitch
describes (a fan-out or retry loop spending faster than a check-then-record
ledger can track) and is why the PRD now requires this tracker to make the
check-and-reserve step atomic: estimated cost is reserved against the threshold
under a single lock *before* a call is allowed to proceed, then released and
converted to real spend (commit) or discarded (rollback) once the call resolves.
At every point in time, spent + reserved <= threshold.
"""
from __future__ import annotations

import threading
import uuid
from typing import Dict

from .exceptions import BudgetExceededError

DEFAULT_THRESHOLD_PCT = 0.25


class SpendTracker:
    """Tracks spend and in-flight reservations against a ceiling's 25% threshold."""

    def __init__(self, ceiling_usd: float, threshold_pct: float = DEFAULT_THRESHOLD_PCT) -> None:
        if ceiling_usd < 0:
            raise ValueError("ceiling_usd cannot be negative")
        if not 0 < threshold_pct <= 1:
            raise ValueError("threshold_pct must be between 0 and 1")

        self._ceiling = float(ceiling_usd)
        self._threshold_pct = threshold_pct
        self._threshold = self._ceiling * threshold_pct
        self._spent = 0.0
        self._reserved = 0.0
        self._reservations: Dict[str, float] = {}
        self._lock = threading.Lock()

    def check_and_reserve(self, estimated_cost: float, override: bool = False) -> str:
        """Atomically check the threshold and reserve funds for a call.

        Raises BudgetExceededError if the estimate would cross the threshold,
        unless override=True -- an explicit override still reserves (and will
        still show up as spend once committed), it just skips the block.

        Returns a reservation ID to pass to commit() or rollback().
        """
        with self._lock:
            remaining = self._threshold - self._spent - self._reserved
            if estimated_cost > remaining and not override:
                raise BudgetExceededError(
                    f"Estimated cost ${estimated_cost:.6f} would exceed the remaining "
                    f"${remaining:.6f} under the ${self._threshold:.2f} threshold "
                    f"({self._threshold_pct:.0%} of ${self._ceiling:.2f} ceiling)",
                    estimated_cost=estimated_cost,
                    remaining=remaining,
                    threshold_usd=self._threshold,
                )

            reservation_id = str(uuid.uuid4())
            self._reserved += estimated_cost
            self._reservations[reservation_id] = estimated_cost
            return reservation_id

    def commit(self, reservation_id: str, actual_cost: float) -> None:
        """Release a reservation and record the real cost once a call succeeds."""
        with self._lock:
            if reservation_id not in self._reservations:
                raise KeyError(f"no such reservation: {reservation_id}")
            reserved_amount = self._reservations.pop(reservation_id)
            self._reserved -= reserved_amount
            self._spent += actual_cost

    def rollback(self, reservation_id: str) -> None:
        """Release a reservation with no spend recorded, e.g. after a failed call.

        Idempotent -- rolling back a reservation that's already gone is a no-op,
        not an error, since a caller's cleanup path may run more than once.
        """
        with self._lock:
            reserved_amount = self._reservations.pop(reservation_id, None)
            if reserved_amount is not None:
                self._reserved -= reserved_amount

    def get_ceiling_usd(self) -> float:
        return self._ceiling

    def get_threshold_usd(self) -> float:
        return self._threshold

    def get_spent(self) -> float:
        with self._lock:
            return self._spent

    def get_reserved(self) -> float:
        with self._lock:
            return self._reserved

    def get_remaining(self) -> float:
        """Room left under the threshold, accounting for in-flight reservations."""
        with self._lock:
            return self._threshold - self._spent - self._reserved

    def get_summary(self) -> dict:
        with self._lock:
            spent, reserved = self._spent, self._reserved
        utilization = (spent + reserved) / self._threshold * 100 if self._threshold > 0 else 0.0
        return {
            "ceiling_usd": self._ceiling,
            "threshold_pct": self._threshold_pct,
            "threshold_usd": self._threshold,
            "spent": spent,
            "reserved": reserved,
            "remaining": self._threshold - spent - reserved,
            "utilization_percent": utilization,
        }

    def reset(self) -> None:
        """Reset spent and reservations to zero. Does not cancel in-flight calls --
        only call this when certain nothing is pending."""
        with self._lock:
            self._spent = 0.0
            self._reserved = 0.0
            self._reservations.clear()
