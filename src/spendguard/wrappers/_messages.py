"""Shared helper: flatten a chat-style messages list into plain text for the
pre-call token estimate. OpenAI's and Anthropic's message dicts use the same
{"role": ..., "content": "..."} shape for simple text content.
"""
from __future__ import annotations

from typing import Iterable


def flatten_messages(messages: Iterable[dict]) -> str:
    parts = []
    for message in messages:
        content = message.get("content", "")
        parts.append(content if isinstance(content, str) else str(content))
    return "\n".join(parts)
