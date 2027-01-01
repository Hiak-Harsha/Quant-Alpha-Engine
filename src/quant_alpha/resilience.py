"""Lightweight retry-with-backoff and circuit-breaker primitives for external market feeds."""

from __future__ import annotations

import logging
import random
import threading
import time
from typing import Any, Callable, Dict, Optional, TypeVar

logger = logging.getLogger(__name__)
T = TypeVar("T")


class CircuitBreaker:
    """Thread-safe circuit breaker preventing repeated hangs against failing/rate-limited sources."""

    def __init__(self, name: str, failure_threshold: int = 4, cooldown_sec: float = 180.0) -> None:
        self.name = name
        self.failure_threshold = max(1, int(failure_threshold))
        self.cooldown_sec = max(5.0, float(cooldown_sec))
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_at: Optional[float] = None
        self._last_error: Optional[str] = None
        self._total_success = 0
        self._total_failures = 0

    def is_open(self) -> bool:
        with self._lock:
            if self._opened_at is None:
                return False
            if (time.time() - self._opened_at) >= self.cooldown_sec:
                # Half-open: allow next probe attempt
                return False
            return True

    def record_success(self) -> None:
        with self._lock:
            self._failures = 0
            self._opened_at = None
            self._last_error = None
            self._total_success += 1

    def record_failure(self, exc: BaseException | str) -> None:
        with self._lock:
            self._failures += 1
            self._total_failures += 1
            self._last_error = str(exc)[:240]
            if self._failures >= self.failure_threshold:
                self._opened_at = time.time()
                logger.warning(
                    "Circuit breaker '%s' OPEN for %.0fs after %d failures: %s",
                    self.name,
                    self.cooldown_sec,
                    self._failures,
                    self._last_error,
                )

    def status(self) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            open_now = self._opened_at is not None and (now - self._opened_at) < self.cooldown_sec
            retry_in = round(max(0.0, self.cooldown_sec - (now - self._opened_at)), 1) if open_now and self._opened_at else 0.0
            return {
                "name": self.name,
                "state": "OPEN" if open_now else ("HALF_OPEN" if self._opened_at is not None else "CLOSED"),
                "consecutive_failures": self._failures,
                "total_success": self._total_success,
                "total_failures": self._total_failures,
                "retry_in_sec": retry_in,
                "last_error": self._last_error,
            }


_CIRCUITS: Dict[str, CircuitBreaker] = {}
_REG_LOCK = threading.Lock()


def get_circuit(name: str, failure_threshold: int = 4, cooldown_sec: float = 180.0) -> CircuitBreaker:
    with _REG_LOCK:
        if name not in _CIRCUITS:
            _CIRCUITS[name] = CircuitBreaker(name, failure_threshold=failure_threshold, cooldown_sec=cooldown_sec)
        return _CIRCUITS[name]


def list_circuit_statuses() -> list[Dict[str, Any]]:
    with _REG_LOCK:
        return [cb.status() for cb in _CIRCUITS.values()]


def call_with_resilience(
    source_name: str,
    fn: Callable[[], T],
    fallback: Optional[Callable[[], T]] = None,
    max_attempts: int = 3,
    base_delay_sec: float = 0.4,
    failure_threshold: int = 4,
    cooldown_sec: float = 180.0,
) -> T:
    """Execute an external call with exponential backoff, jitter & circuit breaker fallback."""
    cb = get_circuit(source_name, failure_threshold=failure_threshold, cooldown_sec=cooldown_sec)
    if cb.is_open():
        if fallback is not None:
            return fallback()
        raise RuntimeError(f"Circuit breaker '{source_name}' is OPEN.")

    last_exc: Optional[BaseException] = None
    for attempt in range(1, max(1, max_attempts) + 1):
        try:
            result = fn()
            cb.record_success()
            return result
        except Exception as exc:
            last_exc = exc
            if attempt < max_attempts:
                delay = base_delay_sec * (2 ** (attempt - 1)) + random.uniform(0.0, base_delay_sec * 0.5)
                time.sleep(delay)

    cb.record_failure(last_exc or "unknown error")
    if fallback is not None:
        return fallback()
    assert last_exc is not None
    raise last_exc
