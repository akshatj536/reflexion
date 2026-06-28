"""
Retry helper for Gemini API calls.
Handles 429 RESOURCE_EXHAUSTED (rate limit) and 503 UNAVAILABLE with exponential backoff.
"""

import time
from google.genai import errors

_RETRYABLE_CODES = {429, 503}


def with_retry(fn, *args, max_attempts: int = 5, base_delay: float = 15.0, **kwargs):
    """
    Call fn(*args, **kwargs), retrying on 429/503 errors with exponential backoff.

    Delay schedule: base_delay * 2^attempt  (15s, 30s, 60s, ...)
    Raises the last error if all attempts are exhausted.
    """
    for attempt in range(max_attempts):
        try:
            return fn(*args, **kwargs)
        except errors.APIError as e:
            if e.code in _RETRYABLE_CODES and attempt < max_attempts - 1:
                delay = base_delay * (2 ** attempt)
                print(f"  [API {e.code}] Waiting {delay:.0f}s before retry ({attempt + 1}/{max_attempts - 1})...")
                time.sleep(delay)
            else:
                raise
