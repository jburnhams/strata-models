"""What is left of the Vercel Token Pass, asked of Vercel itself (GET https://ai-gateway.vercel.sh/v1/credits, key AI_GATEWAY_API_KEY). It is the one
vendor that shows a key its allowance, so no budget or rollover date is set here: coding agents and other tools on the same team spend the
same pass, which this service's ledger could not count.

The pass is a monthly allowance in US dollars with a 5-hour window of a fifth of it (docs: vercel.com/docs/ai-gateway/token-pass). A reading is
kept TTL_S, and read again once the window it described has ended. None (no key, no pass, Vercel unreachable) means unknown, not empty:
calls are pinned to the pass (runtimes/vercel.py), so Vercel itself refuses what the pass cannot cover."""

import datetime
import json
import threading
import time
import urllib.request

from stratamodels import keys

URL = "https://ai-gateway.vercel.sh/v1/credits"
TTL_S = 60.0
TIMEOUT_S = 5.0

_lock = threading.Lock()
_memo: list = []  # [(read at, status or None)]


def forget():
    """Read again next time: a call has just spent from the pass, or a test wants a fresh reading."""
    with _lock:
        _memo.clear()


def _epoch(text):
    return datetime.datetime.fromisoformat(text).timestamp() if text else None


def parse(reply):
    """The pass in a /v1/credits reply: {granted, remaining, resets_at, window_limit, window_used, window_resets_at} (USD, epoch seconds),
    or None for a team with no pass."""
    p = (reply or {}).get("token_pass")
    if not p:
        return None
    w = p.get("window") or {}
    return dict(
        granted=float(p["granted"]),
        remaining=float(p["remaining"]),
        resets_at=_epoch(p.get("resets_at")),
        window_limit=None if w.get("limit") is None else float(w["limit"]),
        window_used=float(w.get("used") or 0),
        window_resets_at=_epoch(w.get("resets_at")),
    )


def fetch():
    req = urllib.request.Request(
        URL, headers={"Authorization": f"Bearer {keys.get('vercel')}", "User-Agent": "strata-models"}
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.load(r)


def status(now=None):
    """The pass as it stands (see `parse`, plus `checked_at`), or None when it cannot be known."""
    now = time.time() if now is None else now
    with _lock:
        if _memo:
            at, st = _memo[0]
            ended = st and st["window_resets_at"] and st["window_resets_at"] <= now
            if now - at < TTL_S and not ended:
                return st
    try:
        st = parse(fetch())
    except (keys.MissingKey, OSError, ValueError, KeyError, TypeError):
        st = None
    if st:
        st["checked_at"] = now
    with _lock:
        _memo[:] = [(now, st)]
    return st
