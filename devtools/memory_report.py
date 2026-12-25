"""Did a change to memory help? One read-only answer over a period, from what every installation already keeps.

``python devtools/memory_report.py --data ROOT [--since YYYY-MM-DD] [--until YYYY-MM-DD] [--room ID] [--json]``

``context_fit_report.py`` measures one start and ``usage_by_activity.py`` adds up tokens by activity; this reads a
period of the events and tools logs (``ROOT/archive``, ``ROOT/logs``) and the chronicle
(``ROOT/memory/chronicle/records.jsonl``). Dates are UTC and both days are included. It writes nothing under ROOT and
opens no retained request. The chronicle's text is read only to be measured: the output holds counts, sizes, kinds,
models and days, never words, and names no room, work or account.

- days: the figures to compare, one line a day. ``room_memory`` is one room's, so that a busy day elsewhere does not
  move it: the room ``--room`` names, else the one with most receipts. Compare two periods with the same ``--room``.
- starts: ``context_memory_view`` receipts of integrating roles (all but a child and a nanny). One work writes one
  at its start and one at each later rebuild. ``memory`` is what the Max gate weighed of the memory alone, in host
  tokens: its telling form where the whole did not fit, else the whole. ``need`` adds the rest of the request at the
  route's own density, so it moves with the model. Where Max was not chosen, or a running work was rebuilt, no gate
  was measured: these are ``-``, and ``memory_sent``, the memory as it went out, is the only size.
- cache: the works' own model calls (``llm_usage`` rows of the loop) by model. A first request is the work's first
  call in the files read.
- long_term: the chronicle's records by kind and writer. ``told_tokens`` are the words a telling stands over when it
  is written; a telling over tellings counts their words, so the sum measures the retelling, not distinct speech. A
  helper's offer takes nothing until it is accepted: offers stand apart and count as told on the day of acceptance.
  Pages and parts record rows, not tokens.
- folds: accepted ``compact_context`` calls that ask for a new view. They are requests: whether one was applied and
  what it freed stands in a ``context_view`` checkpoint, which a work with a drive of its own keeps there, so
  ``outcome_not_in_these_logs`` says how many are unknown.

"Asked again" counts the calls of the built-in reading tools (``READ_TOOLS``) that name a source (``SOURCES``) this
work had already named to the same tool; ``same_call`` are those whose every argument is the same, the rest read
another part. Extension and MCP tools, shell commands and writes are not counted. The 20 calls after a fold stand
beside the 20 before it, neither reaching past the neighbouring fold. Only long works fold, so compare periods, or
after with before, never works that fold with works that do not.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from bisect import bisect_right
from collections import Counter, defaultdict, namedtuple
from datetime import date, timedelta
from pathlib import Path
from statistics import median

WINDOW_CALLS = 20
DELEGATED = ("child", "nanny")
SELECTORS = ("keep_last_n", "fold_last_n", "keep_unit_ids", "replace_note_ids", "restore_unit_refs", "view_address")
READ_TOOLS = frozenset({"read_file", "list_files", "search_code", "query_code", "vcs_read", "github_read", "read_archive",
                        "knowledge_read", "memory_read", "chat_history", "browse_page", "web_search", "query_data",
                        "view_image", "extract_pdf_text", "extract_video_frames"})
SOURCES = ("path", "file_path", "url", "query", "pattern", "topic", "words", "search", "node_id", "room_id", "source_ref")
ACCOUNT = re.compile(r"@[^:]*(?=::)")  # a route names the person's own account: not a fact of this report
EVENT_MARKS = (b'"context_memory_view"', b'"context_view"', b'"llm_usage"')

Round = namedtuple("Round", "ts task model input cached")
Call = namedtuple("Call", "ts task source exact")
Fold = namedtuple("Fold", "ts task selectors")
Outcome = namedtuple("Outcome", "ts task status freed")


def _rows(path: Path, marks: tuple, broken: Counter):
    with path.open("rb") as handle:  # most lines are skipped undecoded: a period can be gigabytes
        for line in handle:
            if not any(mark in line for mark in marks):
                continue
            try:
                row = json.loads(line.decode("utf-8", "replace"))
            except ValueError:
                broken["lines"] += 1
                continue
            if isinstance(row, dict):
                yield row


def _digest(tool: str, named: dict) -> bytes:
    return hashlib.blake2b(json.dumps([tool, named], sort_keys=True).encode(), digest_size=12).digest()


def _number(value) -> int | None:
    """A selector's number: the count itself, or how many units it names."""
    return len(value) if isinstance(value, list) else value if type(value) is int else None


def _view(row: dict, ts: str, task: str) -> dict:
    floor, gate, sent = row.get("floor") or {}, row.get("max_room") or {}, row.get("blocks") or {}
    switch, whole = floor.get("mode_switch") or {}, (gate.get("story"), gate.get("room"))
    return {"ts": ts, "task": task, "role": str(row.get("role") or "unknown"), "room": str(row.get("room_id")),
            "mode": f"{switch.get('from')} to {switch.get('to')}" if switch else str(floor.get("mode") or "unknown"),
            "memory": gate.get("telling", None if None in whole else sum(whole)),
            "sent": (sent.get("story_tokens") or 0) + (sent.get("room_tokens") or 0) if sent else None,
            "need": gate.get("telling_need", gate.get("need")), "window": gate.get("window")}


def scan(path: Path) -> dict:
    """One log file reduced to the few fields the report joins; no text of it is kept."""
    out: dict = {"views": [], "rounds": [], "outcomes": [], "calls": [], "folds": [], "other": [], "broken": Counter()}
    if path.name.startswith("tools"):
        for row in _rows(path, (b'"tool_call"',), out["broken"]):
            if row.get("type") != "tool_call":
                continue
            args = row.get("args") if isinstance(row.get("args"), dict) else {}
            tool, ts, task = str(row.get("tool") or ""), str(row.get("ts") or ""), str(row.get("task_id") or "")
            if tool == "compact_context":
                what = "refused" if row.get("is_error") else "inspected" if args.get("inspect") else ""
                if what:
                    out["other"].append((ts, what))
                else:
                    out["folds"].append(Fold(ts, task, [(k, _number(args[k])) for k in SELECTORS if args.get(k) is not None]))
                continue
            if tool == "chronicle_write" and row.get("is_error"):
                out["other"].append((ts, "refused_writes"))
            named = {k: args[k] for k in SOURCES if args.get(k)} if tool in READ_TOOLS else {}
            out["calls"].append(Call(ts, task, _digest(tool, named) if named else None, _digest(tool, args) if named else None))
        return out
    for row in _rows(path, EVENT_MARKS, out["broken"]):
        kind, ts, task = row.get("type"), str(row.get("ts") or ""), str(row.get("task_id") or "")
        if kind == "context_memory_view":
            out["views"].append(_view(row, ts, task))
        elif kind == "llm_usage" and row.get("source") == "loop":
            model = ACCOUNT.sub("", str(row.get("model") or "unknown"))
            out["rounds"].append(Round(ts, task, model, row.get("prompt_tokens"), row.get("cached_tokens")))
        elif kind == "task_checkpoint" and row.get("checkpoint_kind") == "context_view":
            out["outcomes"].append(Outcome(ts, task, str(row.get("status")), row.get("reclaimed_tokens")))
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


def _share(part: int, whole: int) -> float | None:
    return round(part / whole, 4) if whole else None


def _starts(views: list, room: str | None) -> dict:
    def block(rows: list) -> dict:
        gate = [v for v in rows if isinstance(v["need"], int) and isinstance(v["window"], int)]
        return {"receipts": len(rows), "works": len({v["task"] for v in rows}),
                "modes": dict(Counter(v["mode"] for v in rows).most_common()),
                "median_memory": _median(v["memory"] for v in rows), "median_memory_sent": _median(v["sent"] for v in rows),
                "gate_measured": len(gate), "short": sum(v["need"] > v["window"] for v in gate),
                "median_need": _median(v["need"] for v in gate), "median_window": _median(v["window"] for v in gate)}

    return {"all": {**block(views), "rooms": len({v["room"] for v in views})},
            **{role: block([v for v in views if v["role"] == role]) for role in sorted({v["role"] for v in views})},
            "the_room": block([v for v in views if v["room"] == room]), "other_rooms": block([v for v in views if v["room"] != room])}


class _Cache:
    """Input tokens and the part the provider served from its cache, over all calls and over first requests."""

    def __init__(self):
        self.calls = self.input = self.cached = self.first = self.first_input = self.first_cached = 0

    def add(self, row: Round, first: bool) -> None:
        hit = min(row.cached, row.input)
        self.calls, self.input, self.cached = self.calls + 1, self.input + row.input, self.cached + hit
        if first:
            self.first, self.first_input, self.first_cached = self.first + 1, self.first_input + row.input, self.first_cached + hit

    def facts(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input, "cached_share": _share(self.cached, self.input),
                "first_requests": self.first, "first_cached_share": _share(self.first_cached, self.first_input)}


def _cache(rounds: list, inside) -> tuple[dict, dict]:
    total, models, days, seen, unsized = _Cache(), defaultdict(_Cache), defaultdict(_Cache), set(), 0
    for row in rounds:
        first = row.task not in seen
        seen.add(row.task)
        if not inside(row.ts):
            continue
        if not isinstance(row.input, int) or not isinstance(row.cached, int):
            unsized += 1
            continue
        for part in (total, models[row.model], days[row.ts[:10]]):
            part.add(row, first)
    ranked = sorted(models.items(), key=lambda item: -item[1].input)
    return ({"all": total.facts(), "calls_without_token_counts": unsized,
             "by_model": [{"model": name, **part.facts()} for name, part in ranked]},
            {day: part.facts() for day, part in days.items()})


def _long_term(root: Path, inside, broken: Counter) -> tuple[dict, dict]:
    """The period's records from the chronicle itself: the tool log keeps 2,000 characters of a receipt, and the widest
    tellings lose their sizes there."""
    path = root / "memory" / "chronicle" / "records.jsonl"
    if not path.is_file():
        return {"chronicle": "not found under --data"}, {}
    groups, told, offers, accepted, decided = defaultdict(list), Counter(), {}, set(), Counter()
    for line in _rows(path, (b'"records"',), broken):
        for record in line.get("records") or ():
            kind, ts, meta = str(record.get("kind")), str(record.get("ts") or ""), record.get("metadata") or {}
            facts, offer = meta.get("coverage_facts") or {}, bool(meta.get("candidate"))
            words, target = facts.get("over_tokens") or 0, record.get("target_id")
            if kind == "decision" and not record.get("accepted"):
                decided["withdrawn"] += inside(ts)
            elif kind == "decision" and target in offers and target not in accepted:  # an offer precedes its decision
                accepted.add(target)
                decided["offers"] += inside(ts)
                told[ts[:10]] += offers[target] if inside(ts) else 0
            if offer:
                offers[record.get("id")] = words
            if not inside(ts):
                continue
            if kind == "telling" and not offer:
                told[ts[:10]] += words
            author = record.get("author") or {}
            role = str((author.get("focus") or {}).get("role") or author.get("kind") or "unknown")
            rows = facts.get("rows", sum((facts.get("by_author") or {}).values()))
            text = str(record.get("text") or "")
            own = (len(json.dumps(text, ensure_ascii=False)) + 3) // 4 if text else 0  # the host's own estimate
            groups[f"{kind} offered" if offer else kind, role].append((rows, words, own, bool(facts.get("unsized"))))
    table = []
    for (kind, role), acts in sorted(groups.items()):
        table.append({"kind": kind, "role": role, "acts": len(acts), "rows": sum(a[0] for a in acts),
                      "own_tokens": sum(a[2] for a in acts)})
        if kind.startswith("telling"):
            table[-1].update(told_tokens=sum(a[1] for a in acts), partly_unsized=sum(a[3] for a in acts),
                             median_compression=_median(a[1] / a[2] for a in acts if a[1]))
    return {"told_tokens": sum(told.values()), "offers_accepted": decided["offers"],
            "rejected_or_withdrawn": decided["withdrawn"], "by_kind_and_role": table}, {day: n for day, n in told.items() if n}


def _by_task(rows: list) -> dict:
    out = defaultdict(list)
    for row in rows:
        out[row.task].append(row)
    return out


def _folds(data: dict, inside) -> tuple[dict, dict]:
    calls, rounds, outcomes = (_by_task(data[name]) for name in ("calls", "rounds", "outcomes"))
    selectors, numbers, statuses, missing, days = Counter(), defaultdict(list), Counter(), 0, Counter()
    freed, uncached, works, again = [], defaultdict(list), set(), {"after": Counter(), "before": Counter()}
    for task, own in _by_task(data["folds"]).items():
        work, answered = calls[task], rounds[task]
        call_times, round_times = [c.ts for c in work], [r.ts for r in answered]
        first: dict = {}  # where this work first named a source, and first made exactly this call
        for index, call in enumerate(work):
            first.setdefault(("source", call.source), index)
            first.setdefault(("exact", call.exact), index)
        splits = [0, *(bisect_right(call_times, fold.ts) for fold in own), len(work)]
        for index, fold in enumerate(own):
            if not inside(fold.ts):
                continue
            works.add(task)
            days[fold.ts[:10]] += 1
            for name, number in fold.selectors or [("none", None)]:
                selectors[name] += 1
                numbers[name].append(number)
            following = own[index + 1].ts if index + 1 < len(own) else "9999"
            outcome = next((o for o in outcomes[task] if fold.ts < o.ts <= following), None)
            statuses[outcome.status if outcome else "outcome_not_in_these_logs"] += 1
            if outcome and outcome.status == "applied":
                freed.append(outcome.freed)
            answer = next(iter(answered[bisect_right(round_times, fold.ts):][:1]), None)
            if answer and isinstance(answer.input, int) and isinstance(answer.cached, int):
                uncached[answer.model].append(answer.input - min(answer.cached, answer.input))
            else:
                missing += 1
            previous, split, end = splits[index:index + 3]
            for side, start, stop in (("after", split, min(split + WINDOW_CALLS, end)),
                                      ("before", max(previous, split - WINDOW_CALLS), split)):
                named = [c for c in work[start:stop] if c.source]
                again[side].update(calls=stop - start, named=len(named),
                                   same_source=sum(first["source", c.source] < start for c in named),
                                   same_call=sum(first["exact", c.exact] < start for c in named))
    others = Counter(what for ts, what in data["other"] if inside(ts))
    every = [value for values in uncached.values() for value in values]
    return {"requests": sum(days.values()), "works": len(works), "inspected": others["inspected"], "refused": others["refused"],
            "selectors": [{"selector": k, "requests": n, "median_number": _median(numbers[k])} for k, n in selectors.most_common()],
            "outcomes": dict(statuses.most_common()), "median_tokens_freed": _median(freed),
            "median_next_uncached_input": _median(every), "next_call_missing": missing,
            "next_uncached_by_model": [{"model": name, "requests": len(values), "median": _median(values)}
                                       for name, values in sorted(uncached.items(), key=lambda item: -len(item[1]))],
            "asked_again": {side: {**{k: n[k] for k in ("calls", "named", "same_source", "same_call")},
                                   "source_share": _share(n["same_source"], n["named"]),
                                   "call_share": _share(n["same_call"], n["named"])} for side, n in again.items()}}, dict(days)


def report(root: Path, since: str = "", until: str = "", room: str = "") -> dict:
    data, broken = defaultdict(list), Counter()
    paths = log_files(root, since, until)
    for part in map(scan, paths):
        broken.update(part.pop("broken"))
        for name, rows in part.items():
            data[name] += rows
    for name in ("rounds", "outcomes", "calls", "folds"):
        data[name].sort(key=lambda row: row.ts)

    def inside(ts: str) -> bool:
        return (not since or ts[:10] >= since) and (not until or ts[:10] <= until)

    views = [v for v in data["views"] if inside(v["ts"])]
    whole = [v for v in views if v["role"] not in DELEGATED]
    held = room or next(iter(Counter(v["room"] for v in whole).most_common(1)), (None,))[0]
    cache, cache_days = _cache(data["rounds"], inside)
    long_term, told = _long_term(root, inside, broken)
    folds, fold_days = _folds(data, inside)
    starts = defaultdict(list)
    for view in whole:
        starts[view["ts"][:10]].append(view)
    days = {}
    for day in sorted({*starts, *cache_days, *told, *fold_days}):
        rows, day_cache = starts.get(day, []), cache_days.get(day, {})
        own = [v for v in rows if v["room"] == held]
        days[day] = {"receipts": len(rows), "in_max": sum(v["mode"] == "max" for v in rows), "room_receipts": len(own),
                     "room_memory": _median(v["memory"] for v in own), "room_memory_sent": _median(v["sent"] for v in own),
                     "cached_share": day_cache.get("cached_share"), "first_cached_share": day_cache.get("first_cached_share"),
                     "told_tokens": told.get(day, 0), "fold_requests": fold_days.get(day, 0)}
    return {"period": {"since": since or None, "until": until or None, "room": "named" if room else "busiest"},
            "files": len(paths), "broken_lines": broken["lines"], "days": days,
            "starts": {**_starts(whole, held), "delegated_receipts": dict(Counter(v["role"] for v in views if v["role"] in DELEGATED))},
            "cache": cache,
            "long_term": {**long_term, "refused_writes": sum(what == "refused_writes" and inside(ts) for ts, what in data["other"])},
            "folds": folds}


def _show(value) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{k} ({_show(v)})" if isinstance(v, dict) else f"{k} {_show(v)}" for k, v in value.items()) or "none"
    if value is None:
        return "-"
    return f"{value:,.0f}" if isinstance(value, (int, float)) and abs(value) >= 100 else str(value)


def render(result: dict) -> str:
    """The result as lines: a section's title, then one line for each fact, block and list row."""
    lines = []
    for name, value in result.items():
        if name not in ("days", "starts", "cache", "long_term", "folds"):
            lines.append(f"{name}: {_show(value)}")
            continue
        lines.append(f"{name.upper().replace('_', ' ')}:")
        for key, part in value.items():
            lines += [f"  {key}:", *(f"    {_show(row)}" for row in part)] if isinstance(part, list) else [f"  {key}: {_show(part)}"]
    return "\n".join(lines)


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", required=True, type=Path, help="data root with archive/, logs/ and memory/ (read only)")
    parser.add_argument("--since", default="", help="first UTC day, YYYY-MM-DD")
    parser.add_argument("--until", default="", help="last UTC day, YYYY-MM-DD, included")
    parser.add_argument("--room", default="", help="the room whose memory is followed by day (its chat id; 1 is Main)")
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
    result = report(args.data, args.since, args.until, args.room)
    print(json.dumps(result, indent=2) if args.json else render(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
