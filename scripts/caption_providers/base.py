"""Provider-neutral stream shared by chat, editing and translation."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Any


class LLMError(ValueError):
    """Structured error for LLM proxy calls."""

    def __init__(self, code: str, message: str, status: int = 500, retryable: bool = True) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.retryable = retryable


@dataclass
class Event:
    text: str = ""
    reasoning: str = ""
    usage: dict | None = None
    finish: str | None = None
    context_limit: int | None = None
    context_used: int | None = None
    reasoning_started: bool = False


class Provider(ABC):
    # Opaque continuation, kept server-side only for an unchanged chat prefix.
    supports_resume = False
    session_id: str | None = None

    def discard(self):
        """Release any idle resources retained by an in-memory continuation."""
        self.session_id = None

    @abstractmethod
    async def list_models(self) -> dict[str, Any]:
        ...

    @abstractmethod
    def stream(self, request: dict, timeout: int) -> AsyncIterator[Event]:
        ...

    async def generate(self, request: dict, timeout: int) -> str:
        chunks = [event.text async for event in self.stream(request, timeout)]
        result = "".join(chunks).strip()
        if not result:
            raise LLMError("EMPTY_RESPONSE", "The model returned no text.", 502)
        return result
