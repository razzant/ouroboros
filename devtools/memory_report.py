"""Did a change to memory help? One read-only answer over a period, from what every installation already keeps.

``python devtools/memory_report.py --data ROOT [--since YYYY-MM-DD] [--until YYYY-MM-DD] [--room ID] [--json]``

``context_fit_report.py`` measures one start and ``usage_by_activity.py`` adds up tokens by activity; this reads a
period of the events and tools logs (``ROOT/archive``, ``ROOT/logs``) and the chronicle
(``ROOT/memory/chronicle/records.jsonl``). Dates are UTC and both days are included. It writes nothing under ROOT and
opens no retained request. The chronicle's text is read only to be measured: the output holds counts, sizes, kinds,
models, days and times, never words, and names no room, work or account.

- days: the figures to compare, one line a day. ``room_…`` is one room's memory, so that a busy day elsewhere does not
  move it: the room ``--room`` names, else the one with most receipts. Compare two periods with the same ``--room``.
  ``room_talk_since`` is since when the room's conversation stands whole where no telling covers it, the middle of the
  day's starts (the earlier of two): the earlier, the more stands. ``all`` is no row shortened, ``none`` is even the
  newest one shortened, ``-`` is starts that did not say it yet. The message a wake answers is left aside.
- starts: ``context_memory_view`` receipts of integrating roles (all but a child and a nanny). One work writes one at
  its start and one at each later rebuild. The Max gate weighs the memory in host tokens: ``memory_whole`` in its
  ordinary form, ``memory_told`` in its shortest telling, weighed only where the ordinary form did not fit. ``need``
  is the request with the last form weighed, at the route's own density, so it moves with the model. Where Max was not
  chosen no gate was measured, and some rebuilds carry none: these are ``-``, and ``memory_sent``, the memory as drawn
  for the send, is the only size. ``max, window unknown`` is a route that named no window and no limit: nothing was
  weighed or cut before its first send, so it has no size here and is not among ``held_max``, the starts Max was
  measured to fit.
- holding: what stands in the room's view by kind, in host tokens, without the views of an unknown window. Untold
  words of other conversations keep the price of their whole text there even where only their address stands.
- cache: the works' own model calls (``llm_usage`` rows of the loop) by model. A first request is the work's first
  call in the files read. The daily share moves with the choice of models: compare ``by_model``. A row with more
  cached than input tokens is counted as unreadable, not as a full hit.
- long_term: the chronicle's records by kind and writer. ``told_tokens`` are the words a record took the place of when
  it was written: a telling keeps them itself, a page's or a part's stand only in its receipt in the tool log, and one
  whose receipt was cut or is gone counts as ``unsized``, on its day too. A telling over tellings counts their words,
  so the sum measures the retelling, not distinct speech. A helper's offered telling takes nothing until it is
  accepted: offers stand apart and count as told on the day of acceptance.
- folds: accepted ``compact_context`` calls that say what folds. They are requests: whether one was applied and what
  it freed stands in a ``context_view`` checkpoint, which a work with a drive of its own keeps there, so
  ``not_in_these_logs`` says how many are unknown. One known not to have applied is left out of what follows a fold.

"Asked again" counts the calls of the built-in reading tools (``READ_TOOLS``) that name a source (``SOURCES``) which
one of the ``LOOK_BACK`` calls before them named to the same tool; ``same_call`` are those whose every argument is the
same, the rest read another part. Extension and MCP tools, shell commands and writes are not counted. The 20 calls
after a fold stand beside the 20 before it, neither reaching past the neighbouring fold, and a call too early in its
work to have ``LOOK_BACK`` calls before it is left out on both sides. Only long works fold, so compare periods, or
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
from statistics import median, median_low

WINDOW_CALLS = 20
LOOK_BACK = 40  # the same reach on both sides of a fold, or the later side finds more by itself
DELEGATED = ("child", "nanny")
FOLDING = ("keep_last_n", "fold_last_n", "keep_unit_ids", "replace_note_ids")  # without one a call folds nothing
SELECTORS = (*FOLDING, "restore_unit_refs", "view_address")
READ_TOOLS = frozenset({"read_file", "list_files", "search_code", "query_code", "vcs_read", "github_read", "read_archive",
                        "knowledge_read", "memory_read", "chat_history", "browse_page", "web_search", "query_data",
                        "view_image", "extract_pdf_text", "extract_video_frames"})
SOURCES = ("path", "file_path", "url", "query", "pattern", "topic", "words", "search", "node_id", "room_id", "conversation_id",
           "thread_id", "source_ref")
TOLD_WORDS = re.compile(r"its [\d,]+ \w+(?:'s|s') own words: ([\d,]+) tokens(?!, \d+ size not read)")  # a page's or a part's receipt
NODE = re.compile(r'"node_id": ?"([^"]+)"')
ACCOUNT = re.compile(r"@[^:]*(?=::)")  # a route names the person's own account: not a fact of this report
UNKNOWN_WINDOW = "max, window unknown"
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
    need, window = gate.get("telling_need", gate.get("need")), gate.get("window")
    weighed, mode = isinstance(need, int) and isinstance(window, int), str(floor.get("mode") or "unknown")
    if switch:
        mode = f"{switch.get('from')} to {switch.get('to')}"
    elif mode == "max" and not gate and floor.get("window_tokens", 0) is None and not floor.get("preparation_limit_tokens"):
        mode = UNKNOWN_WINDOW
    return {"ts": ts, "task": task, "role": str(row.get("role") or "unknown"), "room": str(row.get("room_id")), "mode": mode,
            "held": mode == "max" and weighed, "whole": None if None in whole else sum(whole), "told": gate.get("telling"),
            "sent": (sent.get("story_tokens") or 0) + (sent.get("room_tokens") or 0) if sent and mode != UNKNOWN_WINDOW else None,
            "need": need if weighed else None, "window": window if weighed else None,
            # None: this start did not say it. The rest sort from most to least that stands: "" (all), a time, "none".
            "since": None if "talk_since" not in floor else "" if floor["talk_since"] is None else str(floor["talk_since"] or "none"),
            "holding": (floor.get("holding") or {}).get("tokens") or {}}


def scan(path: Path) -> dict:
    """One log file reduced to the few fields the report joins; no text of it is kept."""
    out: dict = {"views": [], "rounds": [], "outcomes": [], "calls": [], "folds": [], "other": [], "told": [], "broken": Counter()}
    if path.name.startswith("tools"):
        for row in _rows(path, (b'"tool_call"',), out["broken"]):
            if row.get("type") != "tool_call":
                continue
            args = row.get("args") if isinstance(row.get("args"), dict) else {}
            tool, ts, task = str(row.get("tool") or ""), str(row.get("ts") or ""), str(row.get("task_id") or "")
            if tool == "compact_context":
                what = ("refused" if row.get("is_error") else "inspected" if args.get("inspect") else
                        "" if any(args.get(k) is not None for k in FOLDING) else "folded_nothing")
                if what:
                    out["other"].append((ts, what))
                else:
                    out["folds"].append(Fold(ts, task, [(k, _number(args[k])) for k in SELECTORS if args.get(k) is not None]))
                continue
            if tool == "chronicle_write":
                receipt = str(row.get("result_preview") or "")
                if row.get("is_error"):
                    out["other"].append((ts, "refused_writes"))
                elif told := TOLD_WORDS.search(receipt):
                    typed, shown = (row.get("tool_result_meta") or {}).get("chronicle_record_id"), NODE.search(receipt)
                    out["told"].append((typed or shown and shown[1], int(told[1].replace(",", ""))))
            named = {k: args[k] for k in SOURCES if args.get(k) not in (None, "", [], {})} if tool in READ_TOOLS else {}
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
        gate = [v for v in rows if v["need"] is not None]
        return {"receipts": len(rows), "works": len({v["task"] for v in rows}),
                "modes": dict(Counter(v["mode"] for v in rows).most_common()),
                "gate_measured": len(gate), "held_max": sum(v["held"] for v in rows),
                "median_memory_whole": _median(v["whole"] for v in rows), "median_memory_told": _median(v["told"] for v in rows),
                "median_memory_sent": _median(v["sent"] for v in rows),
                "median_need": _median(v["need"] for v in gate), "median_window": _median(v["window"] for v in gate)}

    return {"all": {**block(views), "rooms": len({v["room"] for v in views})},
            **{role: block([v for v in views if v["role"] == role]) for role in sorted({v["role"] for v in views})},
            "the_room": block([v for v in views if v["room"] == room])}


def _holding(views: list) -> list:
    kinds = Counter(kind for view in views for kind in view["holding"])
    rows = [{"kind": kind, "receipts": n, "median_tokens": _median(v["holding"].get(kind) for v in views)} for kind, n in kinds.items()]
    return sorted(rows, key=lambda row: -row["median_tokens"])


class _Cache:
    """Input tokens and the part the provider served from its cache, over all calls and over first requests."""

    def __init__(self):
        self.calls = self.input = self.cached = self.first = self.first_input = self.first_cached = 0

    def add(self, row: Round, first: bool) -> None:
        self.calls, self.input, self.cached = self.calls + 1, self.input + row.input, self.cached + row.cached
        if first:
            self.first, self.first_input = self.first + 1, self.first_input + row.input
            self.first_cached += row.cached

    def facts(self) -> dict:
        return {"calls": self.calls, "input_tokens": self.input, "cached_share": _share(self.cached, self.input),
                "first_requests": self.first, "first_cached_share": _share(self.first_cached, self.first_input)}


def _counted(row: Round) -> bool:
    return isinstance(row.input, int) and isinstance(row.cached, int) and 0 <= row.cached <= row.input


def _cache(rounds: list, inside) -> tuple[dict, dict]:
    total, models, days, seen, unsized = _Cache(), defaultdict(_Cache), defaultdict(_Cache), set(), 0
    for row in rounds:
        first = row.task not in seen
        seen.add(row.task)
        if not inside(row.ts):
            continue
        if not _counted(row):
            unsized += 1
            continue
        for part in (total, models[row.model], days[row.ts[:10]]):
            part.add(row, first)
    ranked = sorted(models.items(), key=lambda item: -item[1].input)
    return ({"all": total.facts(), "calls_without_readable_counts": unsized,
             "by_model": [{"model": name, **part.facts()} for name, part in ranked]},
            {day: part.facts() for day, part in days.items()})


def _long_term(root: Path, inside, receipts: dict, broken: Counter) -> tuple[dict, dict | None]:
    """The period's records from the chronicle itself: the tool log keeps 2,000 characters of a receipt, and the widest
    tellings lose their sizes there. ``receipts`` holds what pages and parts told, by record."""
    path = root / "memory" / "chronicle" / "records.jsonl"
    if not path.is_file():
        return {"chronicle": "not found under --data"}, None
    groups, told, unsized, offers, accepted, decided = defaultdict(list), Counter(), Counter(), {}, set(), Counter()
    for line in _rows(path, (b'"records"',), broken):
        for record in line.get("records") or ():
            kind, ts, meta = str(record.get("kind")), str(record.get("ts") or ""), record.get("metadata") or {}
            facts, covers = meta.get("coverage_facts") or {}, record.get("covers") or {}
            offer, target = kind == "telling" and bool(meta.get("candidate")), record.get("target_id")
            words = facts.get("over_tokens") if kind == "telling" else receipts.get(record.get("id"))
            if kind == "decision" and not record.get("accepted"):
                decided["withdrawn"] += inside(ts)
            elif kind == "decision" and target in offers and target not in accepted:  # an offer precedes its decision
                accepted.add(target)
                decided["offers"] += inside(ts)
                if inside(ts):  # a day outside the period gets no line, not even an empty one
                    told[ts[:10]] += offers[target]
            if offer:
                offers[record.get("id")] = words or 0
            if not inside(ts):
                continue
            if kind in ("telling", "page", "part") and not offer:
                told[ts[:10]] += words or 0
                unsized[ts[:10]] += words is None or bool(facts.get("unsized"))
            author, text = record.get("author") or {}, str(record.get("text") or "")
            role = str((author.get("focus") or {}).get("role") or author.get("kind") or "unknown")
            taken = (facts.get("rows") or sum((facts.get("by_author") or {}).values())
                     or sum(not str(ref).startswith("note:") for ref in covers.get("rows") or ()))
            records = len(covers.get("member_ids") or (record.get("over") or {}).get("tellings") or ())
            own = (len(json.dumps(text, ensure_ascii=False)) + 3) // 4 if text else 0  # the host's own estimate
            groups[f"{kind} offered" if offer else kind, role].append((taken, records, words, own, bool(facts.get("unsized"))))
    table = []
    for (kind, role), acts in sorted(groups.items()):
        table.append({"kind": kind, "role": role, "acts": len(acts), "own_tokens": sum(a[3] for a in acts)})
        if kind.split()[0] in ("telling", "page", "part"):
            table[-1].update(rows=sum(a[0] for a in acts), records=sum(a[1] for a in acts), told_tokens=sum(a[2] or 0 for a in acts),
                             unsized=sum(a[2] is None or a[4] for a in acts),
                             median_compression=_median(a[2] / a[3] for a in acts if a[2] and a[3]))
    return {"told_tokens": sum(told.values()), "offers_accepted": decided["offers"],
            "rejected_or_withdrawn": decided["withdrawn"], "by_kind_and_role": table}, {
                day: (told[day], unsized[day]) for day in {*told, *unsized}}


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
        last: dict = {}  # where this work last named a source, and last made exactly this call
        repeats = []  # for each call, whether one of the LOOK_BACK calls before it named the source, or was the same
        for index, call in enumerate(work):
            keys = ("source", call.source), ("exact", call.exact)
            repeats.append([key in last and index - last[key] <= LOOK_BACK for key in keys])
            last.update(dict.fromkeys(keys, index))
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
            answer = next(iter(answered[bisect_right(round_times, fold.ts):][:1]), None)
            bound = min(following, answer.ts) if answer else following  # a fold is applied before the call that sees it
            outcome = next((o for o in outcomes[task] if fold.ts < o.ts <= bound), None)
            statuses[outcome.status if outcome else "not_in_these_logs"] += 1
            if outcome and outcome.status != "applied":
                continue
            freed.append(outcome.freed if outcome else None)
            if answer and answer.ts <= following and _counted(answer):
                uncached[answer.model].append(answer.input - answer.cached)
            else:
                missing += 1
            previous, split, end = splits[index:index + 3]
            for side, start, stop in (("after", split, min(split + WINDOW_CALLS, end)),
                                      ("before", max(previous, split - WINDOW_CALLS), split)):
                start = max(start, LOOK_BACK)
                named = [index for index in range(start, stop) if work[index].source]
                again[side].update(calls=max(0, stop - start), named=len(named), same_source=sum(repeats[index][0] for index in named),
                                   same_call=sum(repeats[index][1] for index in named))
    others = Counter(what for ts, what in data["other"] if inside(ts))
    return {"requests": sum(days.values()), "works": len(works), "inspected": others["inspected"], "refused": others["refused"],
            "folded_nothing": others["folded_nothing"],
            "selectors": [{"selector": k, "requests": n, "median_number": _median(numbers[k])} for k, n in selectors.most_common()],
            "outcomes": dict(statuses.most_common()), "median_tokens_freed": _median(freed),
            "next_call_missing": missing,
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
    long_term, told = _long_term(root, inside, dict(data["told"]), broken)
    folds, fold_days = _folds(data, inside)
    starts = defaultdict(list)
    for view in whole:
        starts[view["ts"][:10]].append(view)
    days = {}
    for day in sorted({*starts, *cache_days, *(told or ()), *fold_days}):
        rows, day_cache = starts.get(day, []), cache_days.get(day, {})
        own = [v for v in rows if v["room"] == held]
        whole_since = [v["since"] for v in own if v["since"] is not None]
        words, unsized = (None, None) if told is None else told.get(day, (0, 0))
        days[day] = {"receipts": len(rows), "held_max": sum(v["held"] for v in rows), "room_receipts": len(own),
                     "room_memory_whole": _median(v["whole"] for v in own), "room_memory_told": _median(v["told"] for v in own),
                     "room_memory_sent": _median(v["sent"] for v in own),
                     "room_talk_since": (median_low(whole_since) or "all") if whole_since else None,
                     "cached_share": day_cache.get("cached_share"), "first_cached_share": day_cache.get("first_cached_share"),
                     "told_tokens": words, "told_unsized": unsized, "fold_requests": fold_days.get(day, 0)}
    return {"period": {"since": since or None, "until": until or None, "room": "named" if room else "busiest"},
            "files": len(paths), "broken_lines": broken["lines"], "days": days,
            "starts": {**_starts(whole, held), "delegated_receipts": dict(Counter(v["role"] for v in views if v["role"] in DELEGATED)),
                       "holding": _holding([v for v in whole if v["room"] == held and v["mode"] != UNKNOWN_WINDOW])},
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
