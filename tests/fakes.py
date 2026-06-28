"""Minimal stand-ins for openai.OpenAI() / anthropic.Anthropic() clients --
just enough surface shape for the wrappers to call, with no network calls
and no real SDK installation required to exercise the gating logic itself.
"""
from __future__ import annotations

from types import SimpleNamespace
from typing import List, Optional, Tuple


class FakeOpenAICompletions:
    def __init__(self, usage: Tuple[int, int] = (100, 50), raise_error: Optional[Exception] = None):
        self.calls: List[dict] = []
        self._usage = usage
        self._raise_error = raise_error

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._raise_error is not None:
            raise self._raise_error
        prompt_tokens, completion_tokens = self._usage
        return SimpleNamespace(
            usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens)
        )


class FakeOpenAIClient:
    def __init__(self, usage: Tuple[int, int] = (100, 50), raise_error: Optional[Exception] = None):
        self.completions = FakeOpenAICompletions(usage=usage, raise_error=raise_error)
        self.chat = SimpleNamespace(completions=self.completions)
        self.models = "untouched-attribute"  # asserts wrapper delegation, not a real client surface


class FakeAnthropicMessages:
    def __init__(self, usage: Tuple[int, int] = (100, 50), raise_error: Optional[Exception] = None):
        self.calls: List[dict] = []
        self._usage = usage
        self._raise_error = raise_error

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self._raise_error is not None:
            raise self._raise_error
        input_tokens, output_tokens = self._usage
        return SimpleNamespace(
            usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens)
        )


class FakeAnthropicClient:
    def __init__(self, usage: Tuple[int, int] = (100, 50), raise_error: Optional[Exception] = None):
        self.messages = FakeAnthropicMessages(usage=usage, raise_error=raise_error)
        self.models = "untouched-attribute"
