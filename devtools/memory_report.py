"""Is memory consolidation getting better or worse over a period? A read-only answer from the logs.

``python devtools/memory_report.py --data ROOT [--since YYYY-MM-DD] [--until YYYY-MM-DD] [--json]``

``context_fit_report.py`` measures one start; this reads a period of the receipts every installation
keeps (the events and tools logs under ``ROOT/archive`` and ``ROOT/logs``). Dates are UTC and both
days are included. It writes nothing under ROOT, opens no retained payload or request, and prints only
counts, sizes, kinds and days: no message text, and no room or task identity.

- starts: ``context_memory_view`` receipts of integrating roles (all but child, nanny and presence).
  The need is the one the Max gate weighed (``telling_need``, else ``need``); headroom is the window
  minus it, negative when short.
- long-term acts: successful ``chronicle_write`` calls, sizes taken from their receipt text. "Told
  minus own" compares the words a record stands for with its own words; it is not tokens that left
  a request. An act whose receipt gives either size partly or not at all is left out of the sizes.
- folds: the mind's ``compact_context`` only (``context_view`` checkpoints with status ``applied``; the
  host's ``context_reclaim`` is not counted), joined by task and time to the call before and the model
  rounds around it.

"Asked again for a source" counts only calls of the built-in reading tools (``READ_TOOLS``) that name
a path, file path, URL, query, pattern, topic or retained source. It is one of them asking again when
the work had already called the same tool with the same such values; line ranges and other options
are ignored. Extension and MCP tools, shell commands, writes, waits and reads that name only an id (a
task result, a memory node or room) are not counted. The 20 calls after a fold are compared with the
20 before it, neither reaching past the neighbouring fold of that work, each against what was asked
earlier; calls older than the files read for the period are unseen.

Only long works fold, so never compare works that fold with works that do not: compare periods, or
the calls after a fold with the calls before it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import median

WINDOW_CALLS = 20
NOT_INTEGRATING = ("child", "nanny", "presence")
SELECTORS = ("keep_last_n", "fold_last_n", "keep_unit_ids", "restore_unit_ids")
READ_TOOLS = frozenset({"read_file", "list_files", "search_code", "query_code", "vcs_read", "github_read", "read_archive",
                        "knowledge_read", "memory_read", "browse_page", "web_search", "query_data", "view_image",
                        "extract_pdf_text", "extract_video_frames"})
SIZED_KINDS = ("page", "part", "telling", "account")  # a decision or selection reprints another record's sizes
OWN_WORDS = re.compile(r"the \w+'s own words: ([\d,]+) tokens")
TOLD_WORDS = re.compile(r"(?:its [\d,]+ (?:row|member|source)(?:'s|s') own words|the words it stands over): ([\d,]+) tokens")
EVENT_MARKS = ('"context_memory_view"', '"context_view"', '"llm_round"')


def _rows(path: Path, marks: tuple, broken: Counter):
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not any(mark in line for mark in marks):
                continue
            try:
                row = json.loads(line)
            except ValueError:
                broken["lines"] += 1
                continue
            if isinstance(row, dict):
                yield row


def _source_key(tool: str, args: dict) -> str:
    """A digest of a reading tool and the source it names; "" for any other call."""
    if tool not in READ_TOOLS:
        return ""
    named = {k: args[k] for k in ("path", "file_path", "url", "query", "pattern", "topic") if args.get(k)}
    ref = args.get("source_ref")
    if isinstance(ref, dict) and ref.get("path"):
        named["source_ref"] = ref["path"]
    if not named:
        return ""
    return hashlib.blake2b(json.dumps([tool, named], sort_keys=True).encode(), digest_size=12).hexdigest()


def _number(value) -> int | None:
    """A selector's number: the count itself, or how many units it names."""
    if isinstance(value, list):
        return len(value)
    return value if type(value) is int else None


def _act(row: dict, args: dict) -> dict:
    preview = str(row.get("result_preview") or "")
    try:
        body = json.loads(preview)
    except ValueError:
        body = None
    body = body if isinstance(body, dict) else {}
    text = str(body.get("effect") or preview)
    kind = str(args.get("kind") or body.get("kind") or "unknown")
    own, told = OWN_WORDS.search(text), TOLD_WORDS.findall(text)
    sized = kind in SIZED_KINDS and own and told and "size not read" not in text
    return {"kind": kind, "record": str(body.get("node_id") or ""), "repeated": bool(body.get("repeated")),
            "ok": not row.get("is_error") and body.get("ok") is not False and '"ok": false' not in preview,
            "rows": body.get("rows") if isinstance(body.get("rows"), int) else None,
            "own": int(own[1].replace(",", "")) if sized else None,
            "told": sum(int(v.replace(",", "")) for v in told) if sized else None}


def scan(path: Path) -> dict:
    """One file reduced to the few fields the report joins; no text of it is kept."""
    out: dict = {"views": [], "folds": [], "rounds": [], "calls": [], "broken": Counter()}
    if path.name.startswith("tools"):
        for row in _rows(path, ('"tool_call"',), out["broken"]):
            if row.get("type") != "tool_call":
                continue
            args = row.get("args") if isinstance(row.get("args"), dict) else {}
            tool, task = str(row.get("tool") or ""), str(row.get("task_id") or "")
            call = {"ts": str(row.get("ts") or ""), "task": task, "tool": tool, "key": _source_key(tool, args),
                    "work": str(row.get("root_task_id") or task)}
            if tool == "compact_context":
                call["selector"] = [(k, _number(args[k])) for k in SELECTORS if args.get(k) not in (None, [], "")]
            if tool == "chronicle_write":
                call["act"] = _act(row, args)
            out["calls"].append(call)
        return out
    for row in _rows(path, EVENT_MARKS, out["broken"]):
        kind, ts, task = row.get("type"), str(row.get("ts") or ""), str(row.get("task_id") or "")
        if kind == "context_memory_view":
            floor, room = row.get("floor") or {}, row.get("max_room") or {}
            out["views"].append({
                "ts": ts, "task": task, "role": str(row.get("role") or "unknown"), "room": str(row.get("room_id")),
                "lowered": bool(floor.get("mode_switch")), "need": room.get("telling_need", room.get("need")),
                "window": room.get("window"), "kinds": (floor.get("holding") or {}).get("tokens") or {}})
        elif kind == "task_checkpoint" and row.get("checkpoint_kind") == "context_view":
            window = (row.get("fit_after") or {}).get("window") or {}
            out["folds"].append({"ts": ts, "task": task, "status": str(row.get("status")), "round": row.get("round"),
                                 "freed": row.get("reclaimed_tokens"), "usable": window.get("usable")})
        elif kind == "llm_round":
            out["rounds"].append({"ts": ts, "task": task, "input": row.get("prompt_tokens"),
                                  "cached": row.get("cached_tokens")})
    return out


def log_files(root: Path, since: str, until: str) -> list:
    """The live logs and each archive that can hold rows of the period, with two days of margin.

    Archives are taken in name order. The stamp is read only to skip files that cannot hold the period
    (it is the rotation time, so a file holds rows since the previous one); rows are dated by their ``ts``."""
    low = (date.fromisoformat(since) - timedelta(days=2)).strftime("%Y%m%d") if since else ""
    high = (date.fromisoformat(until) + timedelta(days=2)).strftime("%Y%m%d") if until else "99999999"
    paths = []
    for stem in ("events", "tools"):
        previous = ""
        for path in sorted((root / "archive").glob(f"{stem}_*.jsonl")):
            stamp = path.stem[len(stem) + 1:][:8]
            if stamp >= low and previous <= high:
                paths.append(path)
            previous = stamp
        live = root / "logs" / f"{stem}.jsonl"
        if live.is_file():
            paths.append(live)
    return paths


def _median(values) -> float | None:
    values = [v for v in values if isinstance(v, (int, float))]
    return round(median(values), 3) if values else None


def _starts(views: list) -> dict:
    def block(rows: list) -> dict:
        priced = [(v["need"], v["window"]) for v in rows
                  if isinstance(v["need"], int) and isinstance(v["window"], int)]
        return {"starts": len(rows), "lowered": sum(v["lowered"] for v in rows), "with_gate_need": len(priced),
                "short": sum(need > window for need, window in priced),
                "median_need": _median(n for n, _ in priced), "median_window": _median(w for _, w in priced),
                "median_headroom": _median(w - n for n, w in priced)}

    days, rooms = defaultdict(list), Counter(v["room"] for v in views)
    for view in views:
        days[view["ts"][:10] or "undated"].append(view)
    top = rooms.most_common(1)[0][0] if rooms else None
    held = [v["kinds"] for v in views if v["kinds"]]
    kinds = sorted({k for kinds in held for k in kinds})
    return {**block(views), "rooms": len(rooms),
            "by_role": {role: block([v for v in views if v["role"] == role]) for role in sorted({v["role"] for v in views})},
            "by_day": {day: block(rows) for day, rows in sorted(days.items())},
            "top_room": block([v for v in views if v["room"] == top]),
            "other_rooms": block([v for v in views if v["room"] != top]),
            "with_holding": len(held),
            "holding": sorted(({"kind": k, "starts": sum(k in h for h in held),
                                "median_tokens": _median(h[k] for h in held if k in h)} for k in kinds),
                              key=lambda item: -(item["median_tokens"] or 0))}


def _acts(calls: list, roles: dict) -> dict:
    groups, seen, works, repeated, failed, unknown = defaultdict(list), set(), set(), 0, 0, 0
    for call in calls:
        act = call.get("act")
        if not act:
            continue
        if not act["ok"]:
            failed += 1
            continue
        if act["repeated"] or (act["record"] and act["record"] in seen):
            repeated += 1
            continue
        seen.add(act["record"])
        role = roles.get(call["task"], "unknown")
        role = "child" if role == "nanny" else role
        unknown += role == "unknown"
        works.add(call["work"])
        groups[act["kind"], role].append(act)

    def block(acts: list) -> dict:
        sized = [a for a in acts if a["own"] is not None]
        return {"acts": len(acts), "rows_taken": sum(a["rows"] or 0 for a in acts), "sized": len(sized),
                "told_tokens": sum(a["told"] for a in sized), "own_tokens": sum(a["own"] for a in sized),
                "told_minus_own": sum(a["told"] - a["own"] for a in sized),
                "median_compression": _median(a["told"] / a["own"] for a in sized if a["own"]),
                "compressions": sum(bool(a["own"]) for a in sized)}

    every = [a for acts in groups.values() for a in acts]
    return {**block(every), "writing_works": len(works),
            "acts_per_work": round(len(every) / len(works), 2) if works else None,
            "by_kind_and_role": [{"kind": k, "role": r, **block(a)} for (k, r), a in sorted(groups.items())],
            "unmatched": {"writer_role": unknown, "failed_calls": failed, "repeated_receipts": repeated}}


def _folds(folds: list, calls: list, rounds: list) -> dict:
    by_call, by_round, by_fold = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in calls:
        by_call[row["task"]].append(row)
    for row in rounds:
        by_round[row["task"]].append(row)
    applied = [f for f in folds if f["status"] == "applied"]
    for fold in applied:
        by_fold[fold["task"]].append(fold)
    selectors, numbers, missing = Counter(), defaultdict(list), Counter()
    shares, freed, uncached, again = [], [], [], {"after": Counter(), "before": Counter()}
    for task, own in by_fold.items():
        history, used = by_call[task], set()
        work = [c for c in history if c["tool"] != "compact_context"]
        splits = [sum(c["ts"] <= fold["ts"] for c in work) for fold in own]
        for index, fold in enumerate(own):
            ts, split = fold["ts"], splits[index]
            prior = [r for r in by_round[task] if r["ts"] < ts]
            nxt = next((r for r in by_round[task] if r["ts"] > ts), None)
            if prior and prior[-1]["input"] and fold["usable"]:
                shares.append(prior[-1]["input"] / fold["usable"])
            else:
                missing["input_share"] += 1
            if nxt and nxt["input"] is not None and nxt["cached"] is not None:
                uncached.append(nxt["input"] - nxt["cached"])
            else:
                missing["next_request"] += 1
            freed.append(fold["freed"])
            asked = [c for c in history if c["tool"] == "compact_context" and c["ts"] <= ts]
            if asked and asked[-1]["ts"] not in used:
                used.add(asked[-1]["ts"])
                for name, number in asked[-1]["selector"] or [("none", None)]:
                    selectors[name] += 1
                    numbers[name].append(number)
            else:
                missing["compact_context_call"] += 1
            missing["tool_calls"] += not work
            previous = splits[index - 1] if index else 0
            following = splits[index + 1] if index + 1 < len(own) else len(work)
            for side, start, stop in (("after", split, min(split + WINDOW_CALLS, following)),
                                      ("before", max(previous, split - WINDOW_CALLS), split)):
                earlier = {c["key"] for c in work[:start]}
                named = [c["key"] for c in work[start:stop] if c["key"]]
                again[side].update(calls=stop - start, named=len(named), again=sum(key in earlier for key in named))
    asked_again = {}
    for side, counts in again.items():
        asked_again[side] = {k: counts[k] for k in ("again", "named", "calls")}
        asked_again[side]["rate"] = round(counts["again"] / counts["named"], 4) if counts["named"] else None
    return {"folds": len(applied), "works": len(by_fold),
            "other_statuses": dict(Counter(f["status"] for f in folds if f["status"] != "applied")),
            "selectors": {k: {"folds": n, "median_number": _median(numbers[k]),
                              "numbers": sum(v is not None for v in numbers[k])} for k, n in selectors.most_common()},
            "median_input_share_of_usable": _median(shares), "shares_measured": len(shares),
            "median_tokens_freed": _median(freed), "freed_measured": sum(isinstance(v, (int, float)) for v in freed),
            "median_next_uncached_input": _median(uncached), "next_requests_measured": len(uncached),
            "asked_again": asked_again,
            "unmatched": {k: missing[k] for k in ("input_share", "next_request", "compact_context_call", "tool_calls")}}


def report(root: Path, since: str = "", until: str = "") -> dict:
    paths = log_files(root, since, until)
    data: dict = {"views": [], "folds": [], "rounds": [], "calls": []}
    broken: Counter = Counter()
    for part in map(scan, paths):
        broken.update(part.pop("broken"))
        for name, rows in part.items():
            data[name] += rows
    for rows in data.values():
        rows.sort(key=lambda r: r["ts"])

    def inside(rows: list) -> list:
        return [r for r in rows if (not since or r["ts"][:10] >= since) and (not until or r["ts"][:10] <= until)]

    roles = {v["task"]: v["role"] for v in data["views"]}
    views = inside(data["views"])
    starts = _starts([v for v in views if v["role"] not in NOT_INTEGRATING])
    starts["other_role_starts"] = dict(Counter(v["role"] for v in views if v["role"] in NOT_INTEGRATING))
    folds, calls = inside(data["folds"]), data["calls"]
    folded = _folds(folds, calls, data["rounds"])
    folded["compact_context_calls"] = sum(c["tool"] == "compact_context" for c in inside(calls))  # in the period
    return {"period": {"since": since or None, "until": until or None},
            "files": len(paths), "broken_lines": broken["lines"],
            "starts": starts, "long_term_acts": _acts(inside(calls), roles), "folds": folded}


def _show(value) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{k} {_show(v)}" for k, v in value.items()) or "none"
    if value is None:
        return "-"
    return f"{value:,.0f}" if isinstance(value, (int, float)) and abs(value) >= 100 else str(value)


def render(node: dict, indent: str = "") -> str:
    """The result as indented lines: a block of plain numbers on one line, anything nested under its name."""
    lines = []
    for name, value in node.items():
        rows = value if isinstance(value, list) else None
        if rows is not None:  # a list of blocks: one line each, led by its first fields
            lines += [f"{indent}{name}:", *(f"{indent}  {_show(row)}" for row in rows)]
        elif isinstance(value, dict) and any(isinstance(v, (dict, list)) for v in value.values()):
            title = name.upper().replace("_", " ") if not indent else name
            lines += [f"{indent}{title}:", render(value, indent + "  ")]
        else:
            lines.append(f"{indent}{name}: {_show(value)}")
    return "\n".join(lines)


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="data root with archive/ and logs/ (read only)")
    parser.add_argument("--since", default="", help="first UTC day, YYYY-MM-DD")
    parser.add_argument("--until", default="", help="last UTC day, YYYY-MM-DD, included")
    parser.add_argument("--json", action="store_true", help="print the whole result as JSON")
    args = parser.parse_args(argv)
    try:
        for day in filter(None, (args.since, args.until)):
            date.fromisoformat(day)
    except ValueError:
        parser.error("--since and --until take a day as YYYY-MM-DD")
    if args.since and args.until and args.since > args.until:
        parser.error("--since is after --until")
    if not log_files(args.data, args.since, args.until):
        parser.error("no events or tools logs for this period under --data")
    result = report(args.data, args.since, args.until)
    print(json.dumps(result, indent=2) if args.json else render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
