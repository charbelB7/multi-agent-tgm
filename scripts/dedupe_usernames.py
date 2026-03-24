#!/usr/bin/env python3
"""
Post-process a user profile JSON array: normalize usernames and enforce global uniqueness.

Works for Reddit- or Twitter-style datasets that use a top-level ``username`` field.

Examples:
  python scripts/dedupe_usernames.py data/reddit/user_data_500_3b.json --platform reddit
  python scripts/dedupe_usernames.py data/twitter/user_data_200.json --platform twitter -o out.json
  python scripts/dedupe_usernames.py data/reddit/user_data_500_3b.json --platform reddit --in-place

By default, writes <name>_deduped.json next to the input file unless -o or --in-place is set.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Project root (parent of /scripts)
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from generator.username_uniqueness import ensure_unique_usernames  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json_path", type=Path, help="Path to JSON file (array of user objects)")
    parser.add_argument(
        "--platform",
        choices=("reddit", "twitter"),
        required=True,
        help="Handle rules: twitter max 15 chars; reddit max 20",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Write result here (default: print path only when --in-place)",
    )
    parser.add_argument(
        "--in-place",
        action="store_true",
        help="Overwrite the input file",
    )
    parser.add_argument(
        "--field",
        default="username",
        help="JSON field name for the handle (default: username)",
    )
    args = parser.parse_args()

    if args.in_place and args.output:
        parser.error("Use either --in-place or -o/--output, not both")

    path = args.json_path
    if not path.is_file():
        raise SystemExit(f"File not found: {path}")

    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise SystemExit("Expected a JSON array of user objects")

    changed = ensure_unique_usernames(
        data,
        platform=args.platform,
        field=args.field,
    )

    if args.in_place:
        out_path = path
    elif args.output is not None:
        out_path = args.output
    else:
        out_path = path.with_name(path.stem + "_deduped" + path.suffix)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Wrote {out_path}")

    print(f"User records: {len(data)}")
    print(f"Usernames changed: {changed}")


if __name__ == "__main__":
    main()
