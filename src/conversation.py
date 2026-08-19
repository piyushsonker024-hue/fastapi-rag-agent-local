"""Optional, bounded conversation memory.

Session memory is purely additive context (e.g. for resolving "it"/"that" in a
follow-up question) - it must never override documentation evidence, which remains
the source of truth for every answer. Sessions are in-memory only (no persistence,
no unlimited growth), which matches the "no Redis/Docker required" local-first goal.
"""

import threading
import time
from collections import deque
from dataclasses import dataclass, field

from src.config import get_settings


@dataclass
class Message:
    role: str
    content: str
    timestamp: float = field(default_factory=time.monotonic)


class ConversationStore:
    def __init__(self, max_messages: int | None = None):
        settings = get_settings()
        self._max_messages = max_messages or settings.max_conversation_messages
        self._sessions: dict[str, deque[Message]] = {}
        self._lock = threading.Lock()

    def append(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            history = self._sessions.setdefault(session_id, deque(maxlen=self._max_messages))
            history.append(Message(role=role, content=content))

    def get_history(self, session_id: str) -> list[Message]:
        with self._lock:
            return list(self._sessions.get(session_id, ()))

    def clear(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def format_for_prompt(self, session_id: str) -> str:
        """A short transcript suitable for inclusion as extra (non-authoritative)
        context in a prompt. Returns "" when there's no history."""
        history = self.get_history(session_id)
        if not history:
            return ""
        lines = [f"{message.role}: {message.content}" for message in history]
        return "\n".join(lines)


_default_store: ConversationStore | None = None
_default_store_lock = threading.Lock()


def get_conversation_store() -> ConversationStore:
    global _default_store
    with _default_store_lock:
        if _default_store is None:
            _default_store = ConversationStore()
        return _default_store
