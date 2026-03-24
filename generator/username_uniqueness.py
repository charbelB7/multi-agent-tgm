"""
Normalize and enforce globally unique usernames/handles for profile JSON.

Used by Reddit + Twitter generators (post-batch) and by scripts/dedupe_usernames.py.
"""
from __future__ import annotations

import random
import re
from typing import Literal

Platform = Literal["reddit", "twitter"]

# Reddit: typical 3–20 chars, letters, digits, underscore.
REDDIT_MAX_LEN = 20
# Twitter/X handle max length is 15.
TWITTER_MAX_LEN = 15


def max_len_for_platform(platform: Platform) -> int:
    if platform == "twitter":
        return TWITTER_MAX_LEN
    return REDDIT_MAX_LEN


def normalize_username(raw: str, *, platform: Platform) -> str:
    """
    Strip @ and junk; keep [A-Za-z0-9_]; collapse underscores; enforce length bounds.
    Ensures minimum length 3 when possible.
    """
    if raw is None:
        s = ""
    else:
        s = str(raw).strip()
    if s.startswith("@"):
        s = s[1:].strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-zA-Z0-9_]", "", s)
    s = re.sub(r"_+", "_", s).strip("_")

    max_len = max_len_for_platform(platform)
    if len(s) > max_len:
        s = s[:max_len].rstrip("_")

    if len(s) < 3:
        pad = str(random.randint(100, 999))
        s = (s + pad)[:max_len]
        s = re.sub(r"[^a-zA-Z0-9_]", "", s)
        if len(s) < 3:
            s = ("usr" + pad)[:max_len]

    if not s:
        s = "usr"
    return s[:max_len]


def ensure_unique_usernames(
    users: list[dict],
    *,
    platform: Platform,
    field: str = "username",
) -> int:
    """
    Mutate each user dict so ``field`` is unique (case-insensitive), preserving order.

    Returns the number of records whose username string changed (after normalize,
    collisions get numeric suffixes _2, _3, ...).

    This is safe to run after parallel generation (single-threaded pass).
    """
    if not users:
        return 0

    max_len = max_len_for_platform(platform)
    seen: set[str] = set()
    changed = 0

    for u in users:
        if not isinstance(u, dict):
            continue
        old_val = u.get(field, "")
        old_str = old_val if isinstance(old_val, str) else str(old_val)

        base = normalize_username(old_str, platform=platform)
        candidate = base
        n = 2
        while candidate.lower() in seen:
            if n < 50_000:
                suffix = f"_{n}"
                room = max_len - len(suffix)
                stem = (base[:room].rstrip("_") or "u") if room >= 1 else "u"
                candidate = (stem + suffix)[:max_len]
                n += 1
            else:
                for _ in range(10_000):
                    candidate = normalize_username(
                        f"u{random.randint(10**6, 10**9 - 1)}",
                        platform=platform,
                    )
                    if candidate.lower() not in seen:
                        break
                else:
                    raise RuntimeError(
                        "Could not allocate a unique username after many attempts"
                    )

        seen.add(candidate.lower())
        if candidate != old_str:
            changed += 1
        u[field] = candidate

    return changed
