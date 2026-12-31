"""Which classifier models any visitor used recently.

Streamlit keeps one cached copy of each model for the whole server, shared by every visitor.
A model may only be released when no visitor has used it for a while; deciding from one
visitor's own session would unload it for everyone else who is still using it.
"""

from __future__ import annotations

import threading

# How long a model stays loaded after the last visitor used it. Short enough that a 1 GB
# Streamlit Cloud instance does not keep both models loaded for long, long enough that
# visitors switching back and forth do not reload a model on every switch.
IDLE_SECONDS = 300.0


class ModelUsage:
    """Last time each model kind was used, across all sessions of the server."""

    def __init__(self) -> None:
        self._last_used: dict[str, float] = {}
        self._lock = threading.Lock()

    def mark(self, kind: str, now: float) -> None:
        """Record that a visitor used `kind` at `now` (time.monotonic(), not wall time)."""
        with self._lock:
            self._last_used[kind] = now

    def idle(self, active: str, now: float, idle_seconds: float | None = None) -> list[str]:
        """Kinds other than `active` that nobody used for `idle_seconds`; they are forgotten here."""
        if idle_seconds is None:
            idle_seconds = IDLE_SECONDS
        with self._lock:
            stale = [
                kind
                for kind, last in self._last_used.items()
                if kind != active and now - last >= idle_seconds
            ]
            for kind in stale:
                del self._last_used[kind]
            return stale
