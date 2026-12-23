"""Whose red is it: this change's, or was it red before?

A red test alone says nothing about the change. A machine unlike the project's runners, a loaded one and a starting
commit that is already red all redden tests the change never touched. So a red test is asked twice more: alone on the
change, then on each commit the change started from. Four answers follow.

- ``broken``: red with the change, and on every starting commit it passes, fails some other way or does not exist.
- ``before``: red the same way on a starting commit. It says something about the computer or that commit.
- ``flaky``: a failure seen once and not again when the test was asked alone. A break that shows only beside other
  tests reads so too, as in CI's own retry: the author and the seats are told what it said.
- ``unsettled``: one of those questions got no answer. Never called broken, never counted as passed.

Only ``broken`` and ``unsettled`` stop a change (``stops``). A failure is the same when each one the test alone shows
with the change was seen without it: the same phase, exception type and source statements (``preflight_inventory.SOURCE``
``_cause``), no line numbers and no values. Where the change edited a statement on the way, the functions it went
through and its words tell it; one whose cause could not be read is the same as none. A text that held still in both attempts and
reads otherwise on the starting commit decides nothing and is shown: one more name in an already red list looks like
that. A session that did not come to its own end answers only with its reds (``whole``).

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
    missing: frozenset = frozenset()  # modules asked for that this tree does not hold
    whole: bool = False  # it ended by itself, and the reds it names are why it ended as it did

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
        if not self.whole:
            return "none", []
        if node in self.skipped:
            return "skipped", []
        if node in self.finished or node == module and self.collected:
            return "passed", []
        return ("absent" if self.collected and node not in self.expected else "none"), []


def read_session(path, returncode) -> Session:
    """A session from its inventory journal (``inventory-<label>.jsonl``) and the exit status its process returned (1:
    tests failed, pytest's and Node's); damage or absence is an empty one."""
    from ouroboros.preflight_inventory import collections

    try:
        rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line]
        collected, end = collections(rows), rows[-1] if rows and rows[-1]["event"] == "finish" else {}
        failures: dict = {}
        for row in rows:
            if row["event"] in ("report", "collector") and row["outcome"] == "failed":
                phase = "collect" if row["event"] == "collector" else LOST if row["when"] == "???" else row["when"]
                phase += f" of {row['case']}" if row.get("case") else ""  # a subtest is a failure by itself
                found, seen = failures.setdefault(row["nodeid"], []), [phase, row["cause"], row["text"]]
                if seen not in found:  # every xdist worker reports a module that does not collect
                    found.append(seen)
        reports = [row for row in rows if row["event"] == "report"]
        return Session(
            expected=frozenset(node for ids in collected for node in ids),
            finished=frozenset(row["nodeid"] for row in reports if row["when"] == "teardown"),
            skipped=frozenset(row["nodeid"] for row in reports if row["outcome"] == "skipped"),
            failures=failures, collected=bool(collected),
            whole=returncode in (0, 1, 5) and "exitcode" in end and end["exitcode"] in (None, returncode)
            and "session_red" not in end and (returncode == 1) is bool(failures) and all(ids == collected[0] for ids in collected))
    except (OSError, ValueError, KeyError, TypeError):
        return Session()


def red_session(returncode, journal) -> Optional[Session]:
    """What a red lane leaves to ask about: only a lane that ended on "tests failed" and whose record names them. Any
    other end says the tests did not run, or that the session itself is red, and no test can answer for either."""
    session = read_session(journal, returncode) if returncode == 1 and journal else Session()
    return session if session.whole else None


def ask(run: Callable[[list], Session], owed: Iterable[str], *, here: bool) -> tuple:
    """``({id: answer}, ids that never got one, {id: failures of anything else that failed})``, in rounds while a dead
    worker leaves some without an answer and each round gives at least one. ``here``: the tree with the change. It is
    known to hold these tests, so a session that lacks one does not answer for it, and what a module that now imports
    brought and its session did not reach is owed as well."""
    answers: dict = {}
    others: dict = {}
    left = sorted(set(owed))
    while left:
        session = run(left)
        given = {node: answer for node in left if (answer := session.answer(node))[0] != "none" and not (
            here and answer[0] == "absent")}
        others.update(session.failures)
        answers.update(given)
        left = sorted({*left, *(session.unrun() if here else ())} - answers.keys())
        if not given:
            break
    return answers, left, others


def attempts(first: Session, run_unrun, run_alone) -> tuple:
    """``(tries, unanswered)`` of one red lane with the change: each red's first failure and its repeat alone, and the
    first run of what a dead worker left (``run_unrun(ids)``), which is no repeat. A module that imports the second time
    brings its tests' first failures, and those are asked again in turn."""
    tries: dict = {node: [("red", failures)] for node, failures in first.failures.items()}
    unanswered: list = []

    def note(answered: tuple) -> None:
        answers, left, others = answered
        for node, answer in answers.items():
            tries.setdefault(node, []).append(answer)
        for node, failures in others.items():
            tries.setdefault(node, [("red", failures)])
        unanswered.extend(left)

    note(ask(run_unrun, first.unrun(), here=True))
    asked: set = set()
    while owed := {node for node, seen in tries.items() if len(seen) == 1 and seen[0][0] == "red"} - asked:
        asked |= owed
        note(ask(run_alone, owed, here=True))
    return tries, unanswered


def _readable(failures: list) -> bool:
    return all(cause for _phase, cause, _text in failures)


def same_failure(here: list, there: list) -> bool:
    def told(phase, cause, text) -> set:
        return {(phase, *cause), (phase, *(step.partition(": ")[0] for step in cause), text)} if cause else set()

    known = set().union(*(told(*failure) for failure in there))
    return all(told(*failure) & known for failure in here)


def _texts(failures: list) -> list:
    return [text for _phase, _cause, text in failures]


def _steady(failures: list) -> list:
    return [re.sub("0x[0-9a-fA-F]+", "0x", text) for text in _texts(failures)]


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
        here = reds[-1]
        there = [(commit, *answers.get(node, ("none", []))) for commit, answers in starts]
        if known := next(((commit, failures) for commit, kind, failures in there
                          if kind == "red" and same_failure(here, failures)), None):
            differs = _steady(reds[0]) == _steady(reds[-1]) != _steady(known[1])
            record["before"].append({**row, "start": known[0], **({"text_before": _texts(known[1])} if differs else {})})
            if not same_failure(reds[0], here + known[1]):
                record["flaky"].append({"id": node, "failures": reds[0]})
        elif not there or any(kind == "none" for _commit, kind, _failures in there):
            record["unsettled"].append({**row, "why": "it did not run without the change"})
        elif any(kind == "red" and not (_readable(here) and _readable(failures)) for _commit, kind, failures in there):
            record["unsettled"].append({**row, "why": "red without the change too, and why it failed could not be read"})
        else:
            record["broken"].append({**row, "without": {commit: _WITHOUT[kind] for commit, kind, _failures in there},
                **({"failures_without": others} if (others := next((f for _c, kind, f in there if kind == "red"), None)) else {})})
    return record


_WITHOUT = {"red": "fails another way", "absent": "no such test (new, or renamed)", "skipped": "skipped", "passed": "passes"}


def together(records: list) -> dict:
    """The settlement of a run's lanes, each judged by itself: a module that imports in no pass is one row of it."""
    found: dict = dict(records[0])
    for key in ("broken", "before", "flaky", "unsettled"):
        rows: dict = {}
        for row in (row for record in records for row in record[key]):
            rows.setdefault(row["id"], row)
        found[key] = list(rows.values())
    return found


def persistent(tries: dict) -> list:
    """What the starting commits are asked: red in both attempts with the change."""
    return sorted(node for node, seen in tries.items() if len(seen) > 1 and all(kind == "red" for kind, _failures in seen))


def stops(record: dict) -> bool:
    return bool(record["broken"] or record["unsettled"])


def _once(row: dict) -> str:
    """What a test said the one time it was red."""
    (phase, _cause, _text), said = row["failures"][0], _said(_texts(row["failures"]))
    return "its worker died" if phase == LOST else said if len(said) <= 160 else said[:160] + "…"


def _moved(row: dict) -> tuple:
    """The first text the change altered, with the change and without it."""
    now, before = _texts(row["failures"]), row["text_before"]
    return _said([text for text in now if text not in before] or now), _said([text for text in before if text not in now] or before)


def excused(record: Optional[dict]) -> dict:
    """What every later reader is owed of an accepted run that was not all green (``{}`` when it was): the red tests by
    why none is this change's, the commits they were red on, and those whose text the change altered."""
    kept = {key: [row["id"] + (f" ({_once(row)})" if key == "flaky" else " (out of time on both; nothing more is known)"
                               if row["failures"][0][1] == ["Timeout"] else "") for row in record[key]]
            for key in ("before", "flaky") if record[key]} if record else {}
    before = (record or {}).get("before", ())
    otherwise = [dict(zip(("id", "now", "without"), (row["id"], *_moved(row)))) for row in before if row.get("text_before")]
    return {"starts": list(dict.fromkeys(row["start"] for row in before)), **kept,
            **({"reads_otherwise": otherwise} if otherwise else {})} if kept else {}


def still_holds(kept: Optional[dict], starts: Iterable[str]) -> bool:
    """Whether an accepted run answers for a change that starts from ``starts``: a test it found red without the change
    was red on the commits it names, which says nothing of another one."""
    return not (kept or {}).get("before") or bool(kept["starts"]) and set(kept["starts"]) <= set(starts)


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
    return f"({phase}, {label(', '.join(cause[:2]) if phase == LOST else cause[0]) if cause else 'cause unread'})"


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
        why = "".join(f"; {commit[:12]} could not be asked ({_said([problem])})" for commit, problem in record.get("unasked", {}).items())
        found.append((f"NOT ESTABLISHED WHOSE ({len(rows)}): ask again by repeating the call{why}", [
            f"{label(row['id'])} {_failed(row) + ' ' if row.get('failures') else ''}: {row['why']}" for row in rows]))
    if rows := record["before"]:
        found.append((f"RED WITHOUT THIS CHANGE TOO ({len(rows)}), so it does not count against it", [
            f"{label(row['id'])} {_failed(row)}"
            + ("\n    reads otherwise now: {}\n    without the change: {}".format(*_moved(row)) if row.get("text_before") else "")
            for row in rows]))
    if rows := record["flaky"]:
        found.append((f"SEEN ONCE ({len(rows)}) and not again when asked alone, so it does not count", [
            f"{label(row['id'])} {_failed(row)}: {_once(row)}" for row in rows]))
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
    said = (("before", "red without this change too"), ("flaky", "seen once and not again when asked alone"))
    return "; ".join(f"{len(ids)} {why}: {', '.join(map(label, ids[:3]))}" + (f" and {len(ids) - 3} more" if len(ids) > 3 else "")
                     for key, why in said if (ids := (kept or {}).get(key)))


# --- web tests -------------------------------------------------------------------------------------------------------

# A reporter of `node --test` that writes what ``read_session`` reads. A failure is its error type and the source lines
# of this tree in its stack; a parent that only counts failed subtests is no failure of its own; a file that ended
# before its tests could is one item named by the file, with what it printed as its text.
NODE_REPORTER = r"""import { readFileSync, realpathSync } from 'node:fs';
import { isAbsolute, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = realpathSync('..');
const real = (file) => { try { return realpathSync(file); } catch { return file; } };
const row = (event, fields) => JSON.stringify({ event, ...fields }) + '\n';
const inTree = (file) => {  // an installed package is no part of the tree; another Windows drive stays absolute
  const path = file && relative(root, file).split(sep).join('/');
  return !path || path.startsWith('..') || isAbsolute(path) || path.includes('node_modules/') ? '' : path;
};

function statement(place, line, name) {  // `place`: a path or a file URL, as Node prints it
  const file = real(place.startsWith('file:') ? fileURLToPath(place) : place), path = inTree(file);
  if (!path) return [];
  let source = '';
  try { source = readFileSync(file, 'utf8').split('\n')[Number(line) - 1].trim(); } catch {}
  return [`${path}::${name ?? ''}: ${source}`];
}

const FRAME = /^\s*at (?:(.*?) \()?((?:file:\/\/|\/|[A-Za-z]:\\).*?):(\d+):\d+\)?$/;
const chain = (stack) => String(stack ?? '').split('\n').map((line) => line.match(FRAME)).filter(Boolean)
  .flatMap(([, name, place, line]) => statement(place, line, name)).reverse();  // what raised it last, as Python has it

const told = (error) => [error?.name ?? typeof error, ...chain(error?.stack), ...(error?.cause ? told(error.cause) : [])];

// What ended a file: Node names the place, quotes its line, then prints the error and its stack. An error whose stack
// holds no line of the tree (a module that is not there, a syntax error) is told by its words.
function uncaught(printed) {
  const lines = printed.split('\n').map((line) => line.trimEnd());
  const at = lines.findLastIndex((line) => /^(?:file:\/\/|node:|\/|[A-Za-z]:\\).*:\d+$/.test(line));
  if (at < 0) return [];
  const [, place, line] = lines[at].match(/^(.*):(\d+)$/), rest = lines.slice(at + 1), frames = chain(rest.join('\n'));
  const [, type, words] = rest.map((text) => text.match(/^(?:Uncaught )?(\w*Error)\b(.*)$/)).find(Boolean) ?? ['', 'thrown', rest.join(' ')];
  return [type, ...(frames.length ? frames : [words.replaceAll(root, '')]), ...(place.startsWith('node:') ? [] : statement(place, line))];
}

export default async function* gate(source) {
  const ids = [], said = new Map(), open = new Map();
  for await (const { type, data } of source) {
    const place = real(data?.file ?? '');  // relative to web/ where a file's output is reported, absolute elsewhere
    if (type === 'test:stderr') { said.set(place, (said.get(place) ?? '') + data.message); continue; }
    if (type === 'test:start') { open.set(place, [...(open.get(place) ?? []).slice(0, data.nesting), data.name]); continue; }
    if (type !== 'test:pass' && type !== 'test:fail') continue;
    const file = inTree(place), whole = data.nesting === 0 && inTree(real(data.name)) === file && file;
    const id = whole ? file : `${file}::${[...(open.get(place) ?? []).slice(0, data.nesting), data.name].join(' > ')}`;
    if (data.details?.type === 'suite' && type === 'test:pass') continue;
    const error = data.details?.error, cause = error?.cause ?? error;
    if (type === 'test:fail' && error?.failureType === 'subtestsFailed') continue;
    if (!whole) ids.push(id);
    const excused = data.skip !== undefined || data.todo !== undefined;  // a failing todo does not fail the run
    if (type === 'test:pass' || excused) {
      yield row('report', { nodeid: id, when: 'teardown', outcome: excused ? 'skipped' : 'passed' });
      continue;
    }
    const text = whole ? said.get(place) ?? '' : String(cause?.message ?? cause);
    const why = error?.failureType === 'testTimeoutFailure' ? ['Timeout'] : !whole ? told(cause)
      : text.trim() ? uncaught(text) : [`ended with ${error?.signal ?? error?.exitCode} and said nothing`];
    yield row(whole ? 'collector' : 'report', { nodeid: id, when: 'call', outcome: 'failed', cause: why, text });
  }
  yield row('collection', { ids });
  yield row('finish', { exitcode: null });
}
"""


def web_files(ids: Iterable[str]) -> list:
    """The web-relative test files that hold these ids, as ``node --test`` is given them from ``web/``."""
    return sorted({node.split("::", 1)[0].removeprefix("web/") for node in ids})
