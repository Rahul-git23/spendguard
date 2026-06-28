"""Local spend-event log -- zero-backend audit trail.

release-gates.md's Observability readiness gate requires "a way to tell,
after the fact, what happened during a failed run." For an SDK with no
backend and no account, that has to be a local file: one JSON line per
gated call, recording what was estimated, what was decided, what it took,
and what was actually spent. This is also the file a future V1 Ingestion API
would read from (prd.md's Dependency Map) -- spendguard doesn't need that
API to exist yet, it just needs to not lose the data that API will
eventually want.

Rotation: release-gates.md's cost-model gate requires "logging volume...
has an explicit limit or sampling rule" -- an unbounded append-only file
would otherwise grow forever for a high-call-volume user (the exact
runaway-agent scenario this product exists to catch). max_bytes bounds disk
usage to roughly 2x its value: one rotated file is kept (events.jsonl.1),
the previous rotation is discarded, never an unbounded history.
"""
from __future__ import annotations

import json
import threading
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DEFAULT_EVENT_LOG_PATH = Path(".spendguard") / "events.jsonl"
DEFAULT_MAX_BYTES = 10 * 1024 * 1024  # 10 MB


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class SpendEvent:
    at: str
    workspace: str
    provider: str
    model: str
    decision: str  # "allowed" | "allowed_with_override" | "blocked" | "rolled_back"
    estimated_cost_usd: float
    actual_cost_usd: Optional[float] = None
    reservation_id: Optional[str] = None
    latency_ms: Optional[float] = None


class EventLog:
    """Thread-safe append-only JSONL writer, with size-based rotation.

    Output only -- spendguard never reads this back to make a decision in the
    MVP. The lock here is separate from SpendTracker's: it protects the file
    write, not the budget arithmetic.
    """

    def __init__(self, path: Path, max_bytes: Optional[int] = DEFAULT_MAX_BYTES) -> None:
        self._path = path
        self._max_bytes = max_bytes
        self._lock = threading.Lock()

    @property
    def path(self) -> Path:
        return self._path

    def _rotate_if_needed(self, incoming_bytes: int) -> None:
        if self._max_bytes is None:
            return
        try:
            current_size = self._path.stat().st_size
        except FileNotFoundError:
            return
        if current_size + incoming_bytes <= self._max_bytes:
            return
        rotated = self._path.with_name(self._path.name + ".1")
        if rotated.exists():
            rotated.unlink()
        self._path.rename(rotated)

    def append(self, event: SpendEvent) -> None:
        with self._lock:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            line = json.dumps(asdict(event)) + "\n"
            self._rotate_if_needed(len(line.encode("utf-8")))
            with self._path.open("a", encoding="utf-8") as f:
                f.write(line)

    def record(
        self,
        *,
        workspace: str,
        provider: str,
        model: str,
        decision: str,
        estimated_cost_usd: float,
        actual_cost_usd: Optional[float] = None,
        reservation_id: Optional[str] = None,
        latency_ms: Optional[float] = None,
    ) -> None:
        self.append(
            SpendEvent(
                at=_now_iso(),
                workspace=workspace,
                provider=provider,
                model=model,
                decision=decision,
                estimated_cost_usd=estimated_cost_usd,
                actual_cost_usd=actual_cost_usd,
                reservation_id=reservation_id,
                latency_ms=latency_ms,
            )
        )
