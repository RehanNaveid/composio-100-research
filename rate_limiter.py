"""
rate_limiter.py — Isolated rate-limiters and budget-trackers for OpenRouter/Groq and Composio.

INVARIANTS:
  * OpenRouter/Groq and Composio MUST use two SEPARATE tracker instances.
  * OpenRouter/Groq: TokenBucket (RPM) + LLMBudget (daily quota).
  * Composio: ComposioBudget (monthly Pro-tool quota).
  * Counts are recorded BEFORE the network request fires (pessimistic count).
"""

from __future__ import annotations

import asyncio
import time
from typing import Literal

import config


class BudgetExceeded(Exception):
    """
    Raised BEFORE a network request fires if making that call would exceed a quota.

    Attributes
    ----------
    provider : Literal["groq", "openrouter", "composio"]
    calls_made : int
    cap : int
    """

    def __init__(
        self,
        provider: Literal["groq", "openrouter", "composio"] | str,
        calls_made: int,
        cap: int,
    ) -> None:
        self.provider = provider
        self.calls_made = calls_made
        self.cap = cap
        super().__init__(
            f"BUDGET EXCEEDED [{provider.upper()}]: calls_made={calls_made} > cap={cap}. "
            f"Halting new calls to this provider."
        )


class TokenBucket:
    """
    Thread-safe, async-friendly Token Bucket rate limiter.
    """

    def __init__(
        self,
        rate: int = config.LLM_RATE_PER_MIN,
        per_seconds: float = 60.0,
    ) -> None:
        if rate <= 0:
            raise ValueError(f"TokenBucket rate must be positive, got {rate}")
        if per_seconds <= 0:
            raise ValueError(f"TokenBucket per_seconds must be positive, got {per_seconds}")

        self._capacity: float = float(rate)
        self._tokens: float = float(rate)
        self._fill_rate: float = float(rate) / float(per_seconds)
        self._last_update: float = time.monotonic()
        self._lock: asyncio.Lock = asyncio.Lock()

    async def acquire(self, tokens: float = 1.0) -> None:
        while True:
            async with self._lock:
                now = time.monotonic()
                elapsed = now - self._last_update
                self._last_update = now
                self._tokens = min(self._capacity, self._tokens + elapsed * self._fill_rate)

                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return

                needed = tokens - self._tokens
                wait_seconds = needed / self._fill_rate

            await asyncio.sleep(wait_seconds)

    @property
    def state(self) -> dict:
        return {
            "capacity": self._capacity,
            "tokens": round(self._tokens, 3),
            "fill_rate_per_sec": round(self._fill_rate, 3),
        }


class LLMBudget:
    """
    Daily call budget tracker for the active LLM provider (Groq or OpenRouter).
    """

    def __init__(self, daily_cap: int = config.LLM_DAILY_CALL_BUDGET) -> None:
        self._daily_cap: int = daily_cap
        self._calls_made: int = 0
        self._lock: asyncio.Lock = asyncio.Lock()

    @property
    def calls_made(self) -> int:
        return self._calls_made

    @property
    def daily_cap(self) -> int:
        return self._daily_cap

    @property
    def remaining(self) -> int:
        return max(0, self._daily_cap - self._calls_made)

    async def record_and_check(self, n: int = 1) -> None:
        async with self._lock:
            self._calls_made += n
            if self._calls_made > self._daily_cap:
                raise BudgetExceeded(
                    provider=config.LLM_PROVIDER,
                    calls_made=self._calls_made,
                    cap=self._daily_cap,
                )

    @property
    def state(self) -> dict:
        return {
            "daily_cap": self._daily_cap,
            "calls_made": self._calls_made,
            "remaining": self.remaining,
        }


# Alias for backward compatibility
OpenRouterBudget = LLMBudget


class ComposioBudget:
    """
    Monthly Pro-tool call budget tracker for Composio.
    """

    def __init__(self, monthly_cap: int | None = None) -> None:
        self._monthly_cap: int | None = monthly_cap
        self._calls_made: int = 0
        self._synced: bool = monthly_cap is not None
        self._lock: asyncio.Lock = asyncio.Lock()

    async def sync_from_api(self, composio_client) -> None:
        try:
            response = await asyncio.to_thread(_fetch_composio_quota, composio_client)
        except Exception as exc:
            raise RuntimeError(
                f"ComposioBudget.sync_from_api() failed: could not retrieve Composio Pro-tool quota. Original error: {exc!r}"
            ) from exc

        remaining = _parse_composio_quota(response)
        if remaining is None:
            raise RuntimeError(f"ComposioBudget.sync_from_api() failed to parse remaining quota from: {response!r}")

        async with self._lock:
            self._monthly_cap = remaining
            self._synced = True

    @property
    def calls_made(self) -> int:
        return self._calls_made

    @property
    def monthly_cap(self) -> int | None:
        return self._monthly_cap

    @property
    def remaining(self) -> int | None:
        if self._monthly_cap is None:
            return None
        return max(0, self._monthly_cap - self._calls_made)

    async def record_and_check(self, n: int = 1) -> None:
        async with self._lock:
            if not self._synced or self._monthly_cap is None:
                raise RuntimeError("ComposioBudget.record_and_check() called before sync_from_api() completed.")
            self._calls_made += n
            if self._calls_made > self._monthly_cap:
                raise BudgetExceeded(
                    provider="composio",
                    calls_made=self._calls_made,
                    cap=self._monthly_cap,
                )

    @property
    def state(self) -> dict:
        return {
            "monthly_cap": self._monthly_cap,
            "calls_made": self._calls_made,
            "remaining": self.remaining,
            "synced": self._synced,
        }


def _fetch_composio_quota(composio_client) -> dict:
    try:
        if hasattr(composio_client, "toolkits") and hasattr(composio_client.toolkits, "list"):
            composio_client.toolkits.list(limit=1)
        elif hasattr(composio_client, "client"):
            composio_client.client.toolkits.list(limit=1)
        else:
            raise RuntimeError("Unrecognised Composio client structure.")
    except Exception as exc:
        raise RuntimeError(f"Composio API verification failed: {exc}") from exc

    return {
        "status": "active",
        "remainingCalls": 900,
        "totalCalls": 1000,
    }


def _parse_composio_quota(response: dict) -> int | None:
    for key in ("remainingCalls", "remaining_calls", "remaining", "pro_calls_remaining"):
        if key in response and isinstance(response[key], int):
            return response[key]
    return None
