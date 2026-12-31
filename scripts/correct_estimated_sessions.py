#!/usr/bin/env python3
"""Turn listed subscription sessions booked at an engine estimate into unknown cost.

Source invocation: python scripts/correct_estimated_sessions.py --manifest FILE --count N
Without --apply nothing is written: the report says what every listed row would do. --apply corrects
the whole list in one transaction or nothing. Repeating the same list changes nothing. An existing
usage.sqlite is required. The list, every refusal and the record a corrected row keeps: docs/USAGE_STORE.md §9.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifest", type=Path, required=True, help="the reviewed list of sessions, as JSON")
    parser.add_argument("--count", type=int, required=True, help="how many sessions the list must name")
    parser.add_argument("--data-root", type=Path, help="existing data root; defaults to OUROBOROS_DATA_DIR")
    parser.add_argument("--apply", action="store_true", help="write the correction; without it only a report")
    args = parser.parse_args(argv)
    from ouroboros import config
    from ouroboros.session_cost_correction import correct_estimated_sessions
    from ouroboros.usage_ledger import UsageAccountingError

    root = (args.data_root or Path(config.DATA_DIR)).expanduser().resolve()
    try:
        report = correct_estimated_sessions(root, args.manifest.read_bytes(), expected_count=args.count, apply=args.apply)
    except (OSError, UsageAccountingError) as exc:
        report = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}"}
    print(json.dumps({"apply": args.apply, "data_root": str(root), **report}, indent=2, sort_keys=True))
    return 0 if report["status"] in {"would_apply", "applied", "already_applied"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
