"""Thread-local override state shared between SpendGuard.track() and the
provider wrappers it gates.

`with guard.track(override=True):` has to affect only calls made on the
current thread inside that block, not every thread sharing the same
SpendGuard -- otherwise one thread's override would silently apply to
another's concurrent call.
"""
from __future__ import annotations

import threading


class OverrideContext:
    def __init__(self) -> None:
        self._local = threading.local()

    def push(self, override: bool) -> None:
        stack = getattr(self._local, "stack", None)
        if stack is None:
            stack = []
            self._local.stack = stack
        stack.append(override)

    def pop(self) -> None:
        self._local.stack.pop()

    def current(self) -> bool:
        stack = getattr(self._local, "stack", None)
        return bool(stack) and stack[-1]


class TrackContext:
    """Returned by SpendGuard.track() -- see README.md's "Overriding a block on purpose"."""

    def __init__(self, override_context: OverrideContext, override: bool) -> None:
        self._override_context = override_context
        self._override = override

    def __enter__(self) -> "TrackContext":
        self._override_context.push(self._override)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._override_context.pop()
        return False
