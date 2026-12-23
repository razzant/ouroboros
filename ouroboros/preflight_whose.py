"""Whose red is it: this change's, or was it red before?

A red test alone says nothing about the change. A machine unlike the project's runners, a loaded one and a starting
commit that is already red all redden tests the change never touched. So a red test is asked twice more: alone on the
change, then on each commit the change started from. Four answers follow.

- ``broken``: red with the change, and on every starting commit it passes, fails some other way or does not exist.
- ``before``: red the same way on a starting commit. It says something about the computer or that commit.
- ``flaky``: passed when asked again, alone.
- ``unsettled``: one of those questions got no answer. Never called broken, never counted as passed.

Only ``broken`` and ``unsettled`` stop a change (``stops``). Two failures are the same when every failure seen with the
change was seen without it: the same phase, exception type and source statements (``preflight_inventory.SOURCE``
``_cause``), no line numbers and no values. A text that held still in both attempts and reads otherwise on the starting
commit decides nothing and is shown: one more name in an already red list looks like that.

The commit gate (``preflight_runner``) and the local runner (``scripts/run_tests.py --whose``) own trees, processes and
verdicts; this module compares what their sessions recorded and runs nothing.
"""
from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath
import re
from typing import Callable, Iterable, NamedTuple, Optional

LOST = "crash"  # the phase of a test whose worker died; pytest-xdist reports it as "???"
SHOWN_TEXT = 400  # characters of one failure's text in a message; the run's evidence keeps it whole


class Session(NamedTuple):
    """What one session recorded of its tests, by id. A module that did not collect is an item of its own."""

    expected: frozenset = frozenset()  # collected to run
    finished: frozenset = frozenset()
    skipped: frozenset = frozenset()
    failures: dict = {}  # id or module -> [[phase, cause, text], ...]
    collected: bool = False  # a collection was recorded, so an id it lacks does not exist in that tree
    exitcode: Optional[int] = None
    missing: frozenset = frozenset()  # modules asked for that this tree does not hold

    def unrun(self) -> list:
        """Tests this session was to run and has no answer for: a dead worker leaves its queue behind."""
        return sorted(self.expected - self.finished - self.failures.keys())

    def answer(self, node: str) -> tuple:
        """``(red | passed | skipped | absent | none, failures)`` of one test or module."""
        module = node.split("::", 1)[0]
        if module in self.missing:
            return "absent", []
        if found := self.failures.get(node) or self.failures.get(module):
            return "red", found
        if node in self.skipped:
            return "skipped", []
        if node in self.finished or node == module and self.collected:
            return "passed", []
        return ("absent" if self.collected and node not in self.expected else "none"), []


def read_session(path) -> Session:
    """A session from its inventory journal (``inventory-<label>.jsonl``); damage or absence is an empty one."""
    from ouroboros.preflight_inventory import collections

    try:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]
        collected = collections(rows)
        failures: dict = {}
        for row in rows:
            if row["event"] in ("report", "collector") and row["outcome"] == "failed":
                phase = "collect" if row["event"] == "collector" else LOST if row["when"] == "???" else row["when"]
                found, seen = failures.setdefault(row["nodeid"], []), [phase, row["cause"], row["text"]]
                if seen not in found:  # every xdist worker reports a module that does not collect
                    found.append(seen)
        reports = [row for row in rows if row["event"] == "report"]
        return Session(
            expected=frozenset(node for ids in collected for node in ids),
            finished=frozenset(row["nodeid"] for row in reports if row["when"] == "teardown"),
            skipped=frozenset(row["nodeid"] for row in reports if row["outcome"] == "skipped"),
            failures=failures, collected=bool(collected),
            exitcode=rows[-1].get("exitcode") if rows and rows[-1]["event"] == "finish" else None)
    except (OSError, ValueError, KeyError, TypeError):
        return Session()


def red_session(returncode, journal) -> Optional[Session]:
    """What a red lane leaves to ask about: only a lane that ended on "tests failed" (1, pytest's and Node's) and left
    a record that names a red or an unrun test. Any other end says the tests did not run, not that one is red."""
    session = read_session(journal) if returncode == 1 and journal else Session()
    return session if session.failures or session.unrun() else None


def ask(run: Callable[[list], Session], owed: Iterable[str], *, absent: bool = True) -> tuple:
    """``({id: answer}, ids that never got one, {id: failures of anything else that failed})``, in rounds while a dead
    worker leaves some without an answer and each round gives at least one. ``absent=False``: a test this tree is
    known to hold is not answered by a session that lacks it."""
    answers: dict = {}
    others: dict = {}
    left = sorted(set(owed))
    while left:
        session = run(left)
        given = {node: answer for node in left if (answer := session.answer(node))[0] != "none" and (
            absent or answer[0] != "absent")}
        others.update(session.failures)
        answers.update(given)
        left = [node for node in left if node not in given] if given else left
        if not given:
            break
    return answers, left, others


def attempts(first: Iterable[Session], run_unrun, run_alone) -> tuple:
    """``(tries, unanswered)`` with the change: each red's first failure and its repeat alone, and the first run of what
    a dead worker left (``run_unrun(index, ids)``, as that session ran it), which is no repeat. A module that imports
    the second time brings its tests' first failures, and those are asked again in turn."""
    tries: dict = {}
    unanswered: list = []

    def note(answered: tuple) -> None:
        answers, left, others = answered
        for node, answer in answers.items():
            tries.setdefault(node, []).append(answer)
        for node, failures in others.items():
            tries.setdefault(node, [("red", failures)])
        unanswered.extend(left)

    for index, session in enumerate(first):
        for node, failures in session.failures.items():
            tries[node] = [("red", failures)]
        note(ask(lambda ids, index=index: run_unrun(index, ids), session.unrun(), absent=False))
    asked: set = set()
    while owed := {node for node, seen in tries.items() if len(seen) == 1 and seen[0][0] == "red"} - asked:
        asked |= owed
        note(ask(run_alone, owed, absent=False))
    return tries, unanswered


def same_failure(here: list, there: list) -> bool:
    known = {(phase, tuple(cause)) for phase, cause, _text in there}
    return all((phase, tuple(cause)) in known for phase, cause, _text in here)


def _texts(failures: list) -> list:
    return [text for _phase, _cause, text in failures]


def judge(tries: dict, unanswered: Iterable[str], starts: list) -> dict:
    """The settlement's record. ``starts``: ``[(commit, {id: answer}), ...]``, each starting commit's answers."""
    record: dict = {"starts": [commit for commit, _answers in starts], "broken": [], "before": [], "flaky": [],
                    "unsettled": [{"id": node, "why": "it never ran with the change"} for node in sorted(set(unanswered) - tries.keys())]}
    for node, seen in sorted(tries.items()):
        reds = [failures for kind, failures in seen if kind == "red"]
        if not reds:
            continue
        row = {"id": node, "failures": reds[-1]}
        if seen[-1][0] == "passed":
            record["flaky"].append(row)
            continue
        if len(seen) == 1 or seen[-1][0] != "red":
            record["unsettled"].append({**row, "why": "asked again, it was skipped" if len(seen) > 1 else "asked again, it did not run"})
            continue
        here = [failure for failures in reds for failure in failures]
        there = [(commit, *answers.get(node, ("none", []))) for commit, answers in starts]
        if known := next(((commit, failures) for commit, kind, failures in there
                          if kind == "red" and same_failure(here, failures)), None):
            differs = _texts(reds[0]) == _texts(reds[-1]) != _texts(known[1])
            record["before"].append({**row, "start": known[0], **({"text_before": _texts(known[1])} if differs else {})})
        elif not there or any(kind == "none" for _commit, kind, _failures in there):
            record["unsettled"].append({**row, "why": "it did not run without the change"})
        else:
            record["broken"].append({**row, "without": {commit: "fails another way" if kind == "red" else {
                "absent": "no such test", "skipped": "skipped"}.get(kind, "passes") for commit, kind, _failures in there},
                **({"failures_without": others} if (others := next((f for _c, kind, f in there if kind == "red"), None)) else {})})
    return record


def persistent(tries: dict) -> list:
    """What the starting commits are asked: red in both attempts with the change."""
    return sorted(node for node, seen in tries.items() if len(seen) > 1 and all(kind == "red" for kind, _failures in seen))


def stops(record: dict) -> bool:
    return bool(record["broken"] or record["unsettled"])


def excused(record: Optional[dict]) -> dict:
    """What every later reader is owed of an accepted run that was not all green (``{}`` when it was): the red tests by
    why none is this change's, the commits they were asked on, and those whose text the change altered."""
    kept = {key: [row["id"] for row in record[key]] for key in ("before", "flaky") if record[key]} if record else {}
    otherwise = [{"id": row["id"], "now": _said(_texts(row["failures"])), "without": _said(row["text_before"])}
                 for row in (record or {}).get("before", ()) if row.get("text_before")]
    return {"starts": record["starts"], **kept, **({"reads_otherwise": otherwise} if otherwise else {})} if kept else {}


def still_holds(kept: Optional[dict], starts: Iterable[str]) -> bool:
    """Whether an accepted run answers for a change that starts from ``starts``: a test it found red without the change
    was red on the commits it asked, which says nothing of another one."""
    return not (kept or {}).get("before") or set(kept["starts"]) <= set(starts)


def label(value) -> str:
    """A test's name or a failure's text for a reader: credentials redacted, no private absolute path, one line."""
    from ouroboros.redaction import redact_projection

    text = str(redact_projection(str(value)).value)
    module, sep, rest = text.partition("::")
    if Path(module).is_absolute() or PureWindowsPath(module).is_absolute():
        module = PureWindowsPath(module).name
    return " ".join(re.sub(r"(?<![\w:/])(?:[A-Za-z]:[\\/]|/(?!/)|\\\\)[^\s\]<>]+", "<path>", module + sep + rest).split())


def _failed(row: dict) -> str:
    phase, cause, _text = row["failures"][0]
    return f"({phase}, {cause[0]})"


def _said(texts: list) -> str:
    text = label(texts[0]) if texts else ""
    return text if len(text) <= SHOWN_TEXT else text[:SHOWN_TEXT] + "…"


def _entries(record: dict) -> list:
    """``(heading, [entry, ...])`` in the order a reader needs them: what stops the change first."""
    found = []
    if rows := record["broken"]:
        found.append((f"BROKEN BY THIS CHANGE ({len(rows)})", [
            f"{label(row['id'])} {_failed(row)}; without the change: {', '.join(dict.fromkeys(row['without'].values()))}\n    "
            + _said(_texts(row["failures"]))
            + (f"\n    without the change it says: {_said(_texts(row['failures_without']))}" if row.get("failures_without") else "")
            for row in rows]))
    if rows := record["unsettled"]:
        why = "".join(f"; {commit[:12]} could not be checked out ({_said([problem])})" for commit, problem in record.get("unasked", {}).items())
        found.append((f"NOT ESTABLISHED WHOSE ({len(rows)}): ask again by repeating the call{why}", [
            f"{label(row['id'])} {_failed(row) + ' ' if row.get('failures') else ''}: {row['why']}" for row in rows]))
    if rows := record["before"]:
        found.append((f"RED WITHOUT THIS CHANGE TOO ({len(rows)}), so it does not count against it", [
            f"{label(row['id'])} {_failed(row)}"
            + (f"\n    reads otherwise now: {_said(_texts(row['failures']))}\n    without the change: {_said(row['text_before'])}"
               if row.get("text_before") else "") for row in rows]))
    if rows := record["flaky"]:
        found.append((f"PASSED WHEN ASKED AGAIN ({len(rows)}), so it does not count", [
            f"{label(row['id'])} {_failed(row)}" for row in rows]))
    return found


def render(record: dict, room: int) -> str:
    """The lists within ``room`` characters; what does not fit is counted under its heading, never dropped silently."""
    lines = []
    for heading, entries in _entries(record):
        lines.append(heading)
        room -= len(heading) + 1
        for shown, entry in enumerate(entries):
            if len(entry) + 60 > room:
                lines.append(f"  … and {len(entries) - shown} more, all in this run's result.json")
                room -= 60
                break
            lines.append("  " + entry)
            room -= len(entry) + 3
    return "\n".join(lines)


def summary(kept: Optional[dict]) -> str:
    """The red tests that did not stop an accepted run (``excused``), as one clause; ``""`` when there were none."""
    said = (("before", "red without this change too"), ("flaky", "red once, passed when asked again"))
    return "; ".join(f"{len(ids)} {why}: {', '.join(map(label, ids[:3]))}" + (f" and {len(ids) - 3} more" if len(ids) > 3 else "")
                     for key, why in said if (ids := (kept or {}).get(key)))


# --- web tests -------------------------------------------------------------------------------------------------------

# A reporter of `node --test` that writes what ``read_session`` reads. A failure is its error type and the source lines
# of this tree in its stack; a parent that only counts failed subtests is no failure of its own; a file that does not
# load is one item named by the file, with what it printed as its text.
NODE_REPORTER = r"""import { readFileSync, realpathSync } from 'node:fs';
import { relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = realpathSync('..');
const inTree = (file) => { const path = relative(root, file).split(sep).join('/'); return path.startsWith('..') ? '' : path; };
const real = (file) => { try { return realpathSync(file); } catch { return file; } };
const row = (event, fields) => JSON.stringify({ event, ...fields }) + '\n';

function chain(stack) {
  const found = [];
  for (const line of String(stack ?? '').split('\n')) {
    const at = line.match(/^\s*at (?:(.*?) \()?((?:file:\/\/|\/|[A-Za-z]:\\).*?):(\d+):\d+\)?$/);
    if (!at) continue;
    const file = real(at[2].startsWith('file:') ? fileURLToPath(at[2]) : at[2]), path = inTree(file);
    if (!path) continue;
    let source = '';
    try { source = readFileSync(file, 'utf8').split('\n')[Number(at[3]) - 1].trim(); } catch {}
    found.push(`${path}::${at[1] ?? ''}: ${source}`);
  }
  return found;
}

export default async function* gate(source) {
  const ids = [], said = new Map();
  for await (const { type, data } of source) {
    if (type === 'test:stderr') { said.set(data.file, (said.get(data.file) ?? '') + data.message); continue; }
    if (type !== 'test:pass' && type !== 'test:fail') continue;
    const file = inTree(real(data.file ?? '')), whole = data.nesting === 0 && inTree(real(data.name)) === file && file;
    const id = whole ? file : `${file}::${data.name}`;
    if (data.details?.type === 'suite' && type === 'test:pass') continue;
    const error = data.details?.error, cause = error?.cause ?? error;
    if (type === 'test:fail' && error?.failureType === 'subtestsFailed') continue;
    if (!whole) ids.push(id);
    const excused = data.skip !== undefined || data.todo !== undefined;  // a failing todo does not fail the run
    if (type === 'test:pass' || excused) {
      yield row('report', { nodeid: id, when: 'teardown', outcome: excused ? 'skipped' : 'passed' });
      continue;
    }
    const text = whole ? said.get(data.file) ?? '' : String(cause?.message ?? cause);
    const why = error?.failureType === 'testTimeoutFailure' ? ['Timeout']
      : whole ? ['file did not load', ...(text.match(/^\s*(?:[A-Z]\w*Error\b.*)$/m)?.[0].replaceAll(root, '').trim().split('\n') ?? [])]
      : [cause?.name ?? typeof cause, ...chain(cause?.stack)];
    yield row(whole ? 'collector' : 'report', { nodeid: id, when: 'call', outcome: 'failed', cause: why, text });
  }
  yield row('collection', { ids });
  yield row('finish', { exitcode: null });
}
"""


def web_files(ids: Iterable[str]) -> list:
    """The web-relative test files that hold these ids, as ``node --test`` is given them from ``web/``."""
    return sorted({node.split("::", 1)[0].removeprefix("web/") for node in ids})
