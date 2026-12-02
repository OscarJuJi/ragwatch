"""Synthetic traffic: requests that probe the service rather than use it.

`ragwatch smoke` sends its asks with an X-Request-ID of `smoke-<uuid hex>`, which becomes their
request id. Their request rows are marked synthetic, and the judge never samples them.
"""

from __future__ import annotations

REQUEST_ID_PREFIX = "smoke-"


def is_synthetic(request_id: str) -> bool:
    return request_id.startswith(REQUEST_ID_PREFIX)
