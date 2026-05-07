"""Async retry helper used by LLM providers.

Exponential backoff on transient errors. Surfacing exceptions on final
failure rather than swallowing — judges that fail should fail loudly.
"""

from __future__ import annotations

import asyncio
import logging
import random
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)


async def call_with_retry(
    fn: Callable[[], Awaitable[Any]],
    *,
    retries: int = 3,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    label: str = "",
) -> Any:
    """Run `fn()` with exponential backoff. Re-raises the final exception."""
    last_exc: Exception | None = None
    for attempt in range(retries + 1):
        try:
            return await fn()
        except Exception as exc:
            last_exc = exc
            if attempt == retries:
                break
            delay = min(max_delay, base_delay * (2**attempt))
            delay *= 0.5 + random.random()  # jitter
            logger.warning(
                "%s attempt %d/%d failed: %s — retrying in %.1fs",
                label or "call",
                attempt + 1,
                retries + 1,
                exc,
                delay,
            )
            await asyncio.sleep(delay)
    assert last_exc is not None
    raise last_exc
