"""Quick quality scan for generated user JSON (Reddit / Twitter generators)."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def is_fallback_reddit(u: dict) -> bool:
    bio = u.get("bio")
    p = u.get("persona")
    return (
        bio == "Reddit user interested in various topics"
        and isinstance(p, str)
        and p.startswith("A ")
        and "year-old" in p
    )


def is_fallback_twitter(u: dict) -> bool:
    """Matches generator/twitter/gen.py fallback profile."""
    bio = u.get("bio")
    p = u.get("persona")
    return (
        bio == "Twitter user"
        and isinstance(p, str)
        and p.startswith("A ")
        and "year-old" in p
        and " from " in p
    )


def looks_json_blob(s: str) -> bool:
    t = s.strip()
    if (t.startswith("{") and t.endswith("}")) or (t.startswith("[") and t.endswith("]")):
        return True
    if '{"' in t or '"}' in t or '":' in t:
        return True
    return False


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path, help="Path to user_data JSON array")
    parser.add_argument(
        "--platform",
        choices=("reddit", "twitter"),
        default="reddit",
        help="Which generator produced this file (affects fallback_signature)",
    )
    args = parser.parse_args()

    is_fallback = is_fallback_twitter if args.platform == "twitter" else is_fallback_reddit

    with args.path.open(encoding="utf-8") as f:
        users = json.load(f)

    n = len(users)
    if n == 0:
        print("No users in file.")
        return

    empty_real = sum(1 for u in users if not str(u.get("realname", "")).strip())
    empty_user = sum(1 for u in users if not str(u.get("username", "")).strip())
    empty_bio = sum(1 for u in users if not str(u.get("bio", "")).strip())
    empty_persona = sum(1 for u in users if not str(u.get("persona", "")).strip())

    short_bio = sum(
        1
        for u in users
        if isinstance(u.get("bio"), str) and len(u["bio"].strip()) < 40
    )
    short_persona = sum(
        1
        for u in users
        if isinstance(u.get("persona"), str) and len(u["persona"].strip()) < 60
    )

    json_persona = sum(
        1 for u in users if isinstance(u.get("persona"), str) and looks_json_blob(u["persona"])
    )
    json_bio = sum(1 for u in users if isinstance(u.get("bio"), str) and looks_json_blob(u["bio"]))

    bad_username_space = sum(
        1
        for u in users
        if isinstance(u.get("username"), str) and (" " in u["username"] or "\t" in u["username"])
    )
    bad_username_at = sum(
        1 for u in users if isinstance(u.get("username"), str) and "@" in u["username"]
    )
    username_short = sum(
        1 for u in users if isinstance(u.get("username"), str) and len(u["username"].strip()) < 3
    )

    handles = [
        str(u.get("username", "")).strip().lower()
        for u in users
        if str(u.get("username", "")).strip()
    ]
    dup_handles = len(handles) - len(set(handles))

    fb = sum(1 for u in users if is_fallback(u))

    # Twitter/X: handle max 15 chars; bio max 160 (generator prompt)
    handle_over_15 = 0
    bio_over_160 = 0
    if args.platform == "twitter":
        handle_over_15 = sum(
            1
            for u in users
            if isinstance(u.get("username"), str) and len(u["username"].strip()) > 15
        )
        bio_over_160 = sum(
            1
            for u in users
            if isinstance(u.get("bio"), str) and len(u["bio"]) > 160
        )

    # Rough "str}" / literal placeholder leftovers
    bio_str_junk = sum(
        1
        for u in users
        if isinstance(u.get("bio"), str) and re.search(r"\bstr\}\b|^\s*str\s*$", u["bio"], re.I)
    )

    pct = lambda x: 100.0 * x / n

    print(f"=== {args.path} quality scan (platform={args.platform}) ===")
    print(f"total_users: {n}")
    print(f"fallback_signature: {fb} ({pct(fb):.1f} pct)")
    print(f"empty_realname: {empty_real}")
    print(f"empty_username: {empty_user}")
    print(f"empty_bio: {empty_bio}")
    print(f"empty_persona: {empty_persona}")
    print(f"short_bio_lt40_chars: {short_bio} ({pct(short_bio):.1f} pct)")
    print(f"short_persona_lt60_chars: {short_persona} ({pct(short_persona):.1f} pct)")
    print(f"json_like_persona: {json_persona} ({pct(json_persona):.1f} pct)")
    print(f"json_like_bio: {json_bio} ({pct(json_bio):.1f} pct)")
    print(f"username_has_space_or_tab: {bad_username_space}")
    print(f"username_has_at: {bad_username_at}")
    print(f"username_lt3_chars: {username_short}")
    print(f"duplicate_usernames: {dup_handles}")
    print(f"bio_suspicious_str_junk: {bio_str_junk}")
    if args.platform == "twitter":
        print(f"username_gt15_chars: {handle_over_15} ({pct(handle_over_15):.1f} pct)")
        print(f"bio_gt160_chars: {bio_over_160} ({pct(bio_over_160):.1f} pct)")


if __name__ == "__main__":
    main()
