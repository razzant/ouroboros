"""Whose red is it: this change's, or was it red before?

A red test alone says nothing about the change. A machine unlike the project's runners, a loaded one and a starting
commit that is already red all redden tests the change never touched. So a red test is asked twice more: alone on the
change, then on each commit the change started from. Four answers follow.

- ``broken``: red with the change, and on every starting commit it passes, fails some other way or does not exist.
- ``before``: red the same way on a starting commit. It says something about the computer or that commit.
- ``flaky``: a failure seen once and not again when the test was asked alone. A break that shows only beside other
  tests reads so too, as in CI's own retry: the author and the seats are told what it said.
- ``unsettled``: one of those questions got no answer, or a worker died under the test and nothing says why, which the
  test alone cannot answer for. Never called broken, never counted as passed.

Only ``broken`` and ``unsettled`` stop a change (``stops``). A test fails the same way when each failure it shows alone
with the change was seen without it: the same case and phase, exception types and source statements
(``preflight_inventory.SOURCE`` ``_cause``), no line numbers and no values. A statement the change edited is the same
one while the words are; one whose cause could not be read is the same as none. A text that held still in both attempts
and reads otherwise on the starting commit decides nothing and is shown: one more name in an already red list looks like
that. A session that did not come to its own end answers only with its reds (``whole``).

The commit gate (``preflight_runner``) and the local runner (``scripts/run_tests.py --whose``) own trees, processes and
verdicts; this module compares what their sessions recorded and runs nothing.
"""
from __future__ import annotations

from itertools import zip_longest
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
    failures: dict = {}  # id or module -> [(phase, cause, text, the function each step of the cause stands in), ...]
    collected: bool = False  # a collection was recorded, so an id it lacks does not exist in that tree
    missing: frozenset = frozenset()  # modules asked for that this tree does not hold
    whole: bool = False  # it ended by itself, and the reds it names are why it ended as it did
    itself: bool = False  # a check of the whole session made it red, which no test can answer for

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
                found, seen = failures.setdefault(row["nodeid"], []), (phase, row["cause"], row["text"], row.get("within", []))
                if seen not in found:  # every xdist worker reports a module that does not collect
                    found.append(seen)
        ended = [row["nodeid"] for row in rows if row["event"] == "report" and row["when"] == "teardown"]
        return Session(
            expected=frozenset(node for ids in collected for node in ids), finished=frozenset(ended),
            skipped=frozenset(row["nodeid"] for row in rows if row["event"] in ("report", "collector") and row["outcome"] == "skipped"),
            failures=failures, collected=bool(collected), itself="session_red" in end,
            whole=returncode in (0, 1, 5) and "exitcode" in end and end["exitcode"] in (None, returncode)
            and "session_red" not in end and (returncode == 1) is bool(failures) and len(ended) == len(set(ended))
            and bool(collected) and all(ids == collected[0] for ids in collected))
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


def _killed(failures: list) -> bool:
    return any(phase == LOST and len(cause) == 1 for phase, cause, *_words in failures)  # no time limit ended it


def _readable(failures: list) -> bool:
    return all(cause for _phase, cause, *_words in failures)


def _edited(step: str, step0: str, body: str, body0: str) -> bool:
    """Whether the change rewrote a statement: neither version stands elsewhere in the other's function. One that still
    does is another step of it. Without the functions (web tests) nothing is told to be rewritten."""
    (place, _, now), (place0, _, was) = step.partition(": "), step0.partition(": ")
    return bool(body and body0) and place == place0 and was not in body.replace(now, "") and now not in body0.replace(was, "")


def _alike(here, there) -> bool:
    (phase, cause, text, *within), (phase0, cause0, text0, *within0) = here, there
    if not cause or (phase, cause) == (phase0, cause0):
        return bool(cause)
    steps = zip_longest(cause, cause0, *(within or [[]]), *(within0 or [[]]), fillvalue="")
    return (phase, len(cause), text) == (phase0, len(cause0), text0) and all(
        step == step0 or _edited(step, step0, *bodies) for step, step0, *bodies in steps)


def same_failure(here: list, there: list) -> bool:
    return all(any(_alike(failure, known) for known in there) for failure in here)


def _texts(failures: list) -> list:
    return [failure[2] for failure in failures]


def _shown(failures: list, known: Iterable = ()) -> list:
    """Failures as a record keeps them, first those that ``known`` ones do not tell."""
    return [list(failure[:3]) for failure in sorted(failures, key=lambda failure: same_failure([failure], list(known)))]


def judge(tries: dict, unanswered: Iterable[str], starts: list) -> dict:
    """The settlement's record. ``starts``: ``[(commit, {id: answer}), ...]``, each starting commit's answers."""
    record: dict = {"starts": [commit for commit, _answers in starts], "broken": [], "before": [], "flaky": [],
                    "unsettled": [{"id": node, "why": "it never ran with the change"} for node in sorted(set(unanswered) - tries.keys())]}
    for node, seen in sorted(tries.items()):
        reds = [failures for kind, failures in seen if kind == "red"]
        if not reds:
            continue
        row = {"id": node, "failures": _shown(reds[-1])}
        if _killed(reds[0]) and len(seen) > 1 and not (seen[-1][0] == "red" and _killed(reds[-1])):
            record["unsettled"].append({"id": node, "failures": _shown(reds[0]),
                                        "why": "its worker died and nothing says why; alone it did not"})
            continue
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
            differs = _texts(reds[0]) == _texts(here) != _texts(known[1])
            record["before"].append({**row, "start": known[0], **({"text_before": _texts(known[1])} if differs else {})})
            if not same_failure(reds[0], here + known[1]):
                record["flaky"].append({"id": node, "failures": _shown(reds[0], here + known[1])})
        elif not there or any(kind == "none" for _commit, kind, _failures in there):
            record["unsettled"].append({**row, "why": "it did not run without the change"})
        elif any(kind == "red" and not (_readable(here) and _readable(failures)) for _commit, kind, failures in there):
            record["unsettled"].append({**row, "why": "red without the change too, and why it failed could not be read"})
        else:
            others = next((failures for _commit, kind, failures in there if kind == "red"), [])
            new = _shown(here, others)
            of_it = [failure for failure in _shown(others) if failure[0] == new[0][0]]  # what this very case said there
            record["broken"].append({"id": node, "failures": new, "without": {commit: _WITHOUT[kind] for commit, kind, _failures in there},
                                     **({"failures_without": of_it} if of_it else {})})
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
    phase, cause, _text = row["failures"][0]
    return ", ".join(cause) if phase == LOST else _said(_texts(row["failures"]))


def _unknown(row: dict) -> str:
    """A failure that was red before and tells nothing of its reason, so nobody knows whether it is the same one."""
    phase, cause, _text = row["failures"][0]
    return " (its worker died on both; nothing more is known)" if phase == LOST else (
        " (out of time on both; nothing more is known)" if cause == ["Timeout"] else "")


def _moved(row: dict) -> tuple:
    """The first text the change altered, with the change and without it."""
    now, before = _texts(row["failures"]), row["text_before"]
    return _said([text for text in now if text not in before] or now), _said([text for text in before if text not in now] or before)


def excused(record: Optional[dict]) -> dict:
    """What every later reader is owed of an accepted run that was not all green (``{}`` when it was): the red tests by
    why none is this change's, the commits they were red on, and those whose text the change altered."""
    kept = {key: [row["id"] + (f" ({_once(row)})" if key == "flaky" else _unknown(row)) for row in record[key]]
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


def _at(failure: list, other: Optional[list] = None) -> str:
    """The step to look at, for two failures can say the same words: the first one the ``other`` lacks, else the last."""
    steps = [step for step in failure[1] if "::" in step]
    step = next((step for step in steps if other and step not in other[1]), steps[-1] if steps else "")
    return f" [{_said([step])}]" if step else ""


def _said(texts: list) -> str:
    text = label(texts[0]) if texts else ""
    return text if len(text) <= SHOWN_TEXT else text[:SHOWN_TEXT] + "…"


def _entries(record: dict) -> list:
    """``(heading, [entry, ...])`` in the order a reader needs them: what stops the change first."""
    found = []
    if rows := record["broken"]:
        found.append((f"BROKEN BY THIS CHANGE ({len(rows)})", [
            f"{label(row['id'])} {_failed(row)}; without the change: {', '.join(dict.fromkeys(row['without'].values()))}\n    "
            + _said(_texts(row["failures"])) + _at(row["failures"][0], (row.get("failures_without") or [None])[0])
            + (f"\n    without the change: {_said(_texts(row['failures_without']))}"
               + _at(row["failures_without"][0], row["failures"][0]) if row.get("failures_without") else "")
            for row in rows]))
    if rows := record["unsettled"]:
        why = "; ".join(f"{commit[:12]} could not be asked ({_said([problem])})" for commit, problem in record.get("unasked", {}).items())
        found.append((f"NOT ESTABLISHED WHOSE ({len(rows)}): {why or 'ask again by repeating the call'}", [
            f"{label(row['id'])} {_failed(row) + ' ' if row.get('failures') else ''}: {row['why']}" for row in rows]))
    if rows := record["before"]:
        found.append((f"RED WITHOUT THIS CHANGE TOO ({len(rows)}), so it does not count against it", [
            f"{label(row['id'])} {_failed(row)}{_unknown(row)}"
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
    """The red tests that did not stop an accepted run (``excused``), as one clause; ``""`` when there were none. Of a
    test the change made fail in other words, only its reader can tell whether it added a failure of its own."""
    kept = kept or {}
    groups = ((kept.get("before"), "red without this change too"), (kept.get("flaky"), "seen once and not again when asked alone"),
              ([row["id"] for row in kept.get("reads_otherwise") or ()],
               "of the first in other words now, so judge whether this change added a failure of its own"))
    return "; ".join(f"{len(ids)} {why}: {', '.join(map(label, ids[:3]))}" + (f" and {len(ids) - 3} more" if len(ids) > 3 else "")
                     for ids, why in groups if ids)


# --- web tests -------------------------------------------------------------------------------------------------------

# A reporter of `node --test` that writes what ``read_session`` reads. A failure is its error type and the source lines
# of this tree in its stack; a parent that only counts failed subtests is no failure of its own; a file that ended
# before its tests could is one item named by the file, with what it printed as its text.
NODE_REPORTER = r"""import { readFileSync, realpathSync } from 'node:fs';
import { tmpdir } from 'node:os';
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
// What differs between two runs of one tree: this checkout's folder and temporary ones.
const literal = (text) => text.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
const FOLDERS = new RegExp([`${literal(root)}(?:[/\\\\]|(?![\\w.-]))`, ...[tmpdir(), real(tmpdir())].map((place) => `${literal(place)}[^\\s'"]*[/\\\\]`)].join('|'), 'g');
const clean = (text) => String(text ?? '').replace(FOLDERS, '');
const chain = (stack) => String(stack ?? '').split('\n').map((line) => line.match(FRAME)).filter(Boolean)
  .flatMap(([, name, place, line]) => statement(place, line, name)).reverse();  // what raised it last, as Python has it

// An error whose stack holds no line of the tree (a module that is not there, a syntax error) is told by its words, unless
// it only lies under another one; a group is told by each of its errors.
const told = (error, own = true) => {
  const frames = chain(error?.stack), members = Array.isArray(error?.errors) ? error.errors : [];
  return [error?.name ?? typeof error, ...(frames.length || !own ? frames : [clean(error?.message ?? error)]),
    ...members.flatMap((member) => told(member, own)), ...(error?.cause ? told(error.cause, false) : [])];
};

// What ended a file: Node names the place, quotes its line, then prints the error and its stack.
function uncaught(printed) {
  const lines = printed.split('\n').map((line) => line.trimEnd());
  const at = lines.findLastIndex((line) => /^(?:file:\/\/|node:|\/|[A-Za-z]:\\).*:\d+$/.test(line));
  if (at < 0) return [];
  const [, place, line] = lines[at].match(/^(.*):(\d+)$/), rest = lines.slice(at + 1), frames = chain(rest.join('\n'));
  const [, type, words] = rest.map((text) => text.match(/^(?:Uncaught )?(\w*Error)\b(.*)$/)).find(Boolean) ?? ['', 'thrown', rest.join(' ')];
  return [type, ...(frames.length ? frames : [clean(words)]), ...(place.startsWith('node:') ? [] : statement(place, line))];
}

export default async function* gate(source) {
  const ids = [], said = new Map(), noted = new Map(), open = new Map(), titles = new Map();
  for await (const { type, data } of source) {
    const place = real(data?.file ?? '');  // relative to web/ where a file's output is reported, absolute elsewhere
    if (type === 'test:stderr') { said.set(place, (said.get(place) ?? '') + data.message); continue; }
    if (type === 'test:diagnostic') {  // a promise nobody took is told here, with the line it was made at, among a test's own notes
      if (/unhandledRejection|uncaughtException/.test(data.message)) {
        noted.set(place, [...(noted.get(place) ?? []), clean(data.message).replace(/:\d+:\d+/g, '')]);
      }
      continue;
    }
    if (type === 'test:start') { open.set(place, [...(open.get(place) ?? []).slice(0, data.nesting), data.name]); continue; }
    if (type !== 'test:pass' && type !== 'test:fail') continue;
    if (data.details?.type === 'suite' && type === 'test:pass') continue;
    const error = data.details?.error, cause = error?.cause ?? error;
    if (type === 'test:fail' && error?.failureType === 'subtestsFailed') continue;
    const file = inTree(place), whole = data.nesting === 0 && inTree(real(data.name)) === file && file;
    let id = whole ? file : `${file}::${[...(open.get(place) ?? []).slice(0, data.nesting), data.name].join(' > ')}`;
    if (!whole) {  // a file may hold two tests of one title (a loop over a table): the second is `title (2)`
      titles.set(id, (titles.get(id) ?? 0) + 1);
      if (titles.get(id) > 1) id += ` (${titles.get(id)})`;
      ids.push(id);
    }
    const excused = data.skip !== undefined || data.todo !== undefined;  // a failing todo does not fail the run
    if (type === 'test:pass' || excused) {
      yield row('report', { nodeid: id, when: 'teardown', outcome: excused ? 'skipped' : 'passed' });
      continue;
    }
    const printed = said.get(place) ?? '', thrown = uncaught(printed);
    const text = clean(whole ? printed.trim() || noted.get(place)?.join('\n') : cause?.message ?? cause);
    const why = error?.failureType === 'testTimeoutFailure' ? ['Timeout'] : !whole ? told(cause) : thrown.length ? thrown
      : noted.has(place) ? ['noticed', ...noted.get(place)] : text ? [] : [`ended with ${error?.signal ?? error?.exitCode} and said nothing`];
    yield row(whole ? 'collector' : 'report', { nodeid: id, when: 'call', outcome: 'failed', cause: why, text });
  }
  yield row('collection', { ids });
  yield row('finish', { exitcode: null });
}
"""


def web_files(ids: Iterable[str]) -> list:
    """The web-relative test files that hold these ids, as ``node --test`` is given them from ``web/``."""
    return sorted({node.split("::", 1)[0].removeprefix("web/") for node in ids})
