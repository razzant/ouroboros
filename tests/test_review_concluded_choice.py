"""The ordinary reviewer answer, two parts in one letter, under its author's ONE group choice (#4471).

The retrieving seats answer contract B (``{change, change_clean, coupling}``), the packet seat contract A, and the
gate's own parser reads every letter into real ledger records; receipts and author words are real, and the choice goes
through the real compact tool, materializer, selected-view store and cold capture. Nothing calls a provider.
"""
from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

from ouroboros import review_history_view as view
from ouroboros import review_ledger as ledger
from ouroboros import review_resident_rows as resident
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.review_history import review_dispute_history
from ouroboros.task_results import write_task_result
from ouroboros.tools.compact_context import _compact_context, record_context_view
from ouroboros.tools.registry import ToolContext
from ouroboros.triad_review import parse_seat_answer
from tests.test_review_dispute_history import _change_records
from tests.test_review_finding_notes import _choices, _cold, _decisions
from tests.test_review_history_view import record_view
from tests.test_review_index_row import ref as source_ref
from tests.test_review_ledger import BOTH, CHANGE, _facts
from tests.test_review_local_accounts import apply_local

TASK, KEY = "task-concluded-choice", view.REVIEW_HISTORY_MESSAGE_KEY
CODE = " ".join(["CODE ouroboros/reader.py:41 read_rows drops the last row of a file without a trailing newline: the loop "
                 "stops at the final split marker instead of yielding the remainder, so an export that ends without a "
                 "newline loses its last record silently. Yield the tail when it is not empty and pin it."] * 3)
CLONE = " ".join(["CLONE ouroboros/reader.py:60 repeats the split of read_rows by hand, so the two drift apart."] * 4)
NAMES = " ".join(["NAMES ouroboros/reader.py:12 names the buffer `tmp`, which hides that it holds the unread tail."] * 4)
FLOW = " ".join(["FLOW ouroboros/import_report.py:88 caches the row count before the tail is yielded."] * 4)
ORDER = " ".join(["ORDER ouroboros/import_report.py:91 relies on rows in file order, which no test pins."] * 3)
CASES = " ".join(["CASES tests/test_import_report.py has no file without a trailing newline; add one."] * 3)
PACKET = " ".join(["PACKET tests/test_reader.py:12 repeats the CRLF case under a second name."] * 4)
LIVE = "LIVE the skill payload ships no widget check: the manifest names widgets/panel.js and no test opens it."
TESTED = "TESTED tests/test_reader.py covers the empty file and the CRLF case; nothing else in the diff needs one."
UNIQUE = ("UNIQUE N/A: no prompt or chapter names read_rows; the only other reader is the import report "
          "(ouroboros/import_report.py:88), which passes its rows through read_rows and so inherits the fix.")
CHOSEN = {"remark": "The reader change is settled.", "reason": "PR 7 merged it with the fix and its case."}
QUESTIONS = ("intent_alignment", "forgotten_touchpoints", "cross_surface_consistency", "regression_surface",
             "architecture_fit", "implicit_contracts")


def _entry(item, verdict, reason, severity="advisory"):
    return {"item": item, "verdict": verdict, "severity": severity, "reason": reason}


def _coupling(**answers):
    """The six required questions; a question not named is a PASS with its own one-line reason."""
    return [entry for item in QUESTIONS for entry in answers.get(item) or [_entry(item, "PASS", f"PASS {item} was read")]]


def _two_part(change, coupling):
    return json.dumps({"change": change, "change_clean": False, "coupling": coupling}, indent=2)


# One critical code finding, a PASS row, and six compatibility answers: a FAIL and a PASS with a unique explanation.
FIRST = _two_part([_entry("code_quality", "FAIL", CODE, "critical"), _entry("tests_affected", "PASS", TESTED)], _coupling(
    cross_surface_consistency=[_entry("cross_surface_consistency", "PASS", UNIQUE)],
    regression_surface=[_entry("regression_surface", "FAIL", CASES)]))
# Three findings under one checklist item, two of them equal, and an advisory coupling finding before a critical one on
# the same question, which the gate records critical first.
SECOND = _two_part([_entry("code_quality", "FAIL", CLONE), _entry("code_quality", "FAIL", NAMES),
                    _entry("code_quality", "FAIL", CLONE)], _coupling(
    implicit_contracts=[_entry("implicit_contracts", "FAIL", ORDER), _entry("implicit_contracts", "FAIL", FLOW, "critical")]))
THIRD = json.dumps([_entry("tests_affected", "FAIL", PACKET)], indent=2)  # the packet seat: contract A


def _seat(slot, letter, parts):
    """A seat's row as the gate writes it: its letter read by the gate's own parser."""
    record = parse_seat_answer({"model": "model-" + slot, "text": letter, "slot_id": slot}, parts)
    assert record.status == "responded"
    return record.to_dict()


@pytest.fixture
def world(tmp_path):
    """One work with a reviewed code change (two two-part seats and a packet seat) and a skill review still open."""
    _record, merged, word = _change_records(tmp_path, TASK)

    def record(name, seats, surface="change"):
        rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(
            _facts(seats, task_id=TASK), drive_root=tmp_path))["record_id"]
        ledger.revise_record(tmp_path, rid, lambda now: {**now, "surface": surface, "state": "settled",
            "subject": {**now["subject"], "root": str(tmp_path / name)},
            "brief": {**now["brief"], "dispute_input": {"previous_records": [], "gaps": []}}})
        return rid

    write_task_result(tmp_path, TASK, "running")
    (tmp_path / "repo").mkdir()
    core = record("core", [_seat("s1", FIRST, BOTH), _seat("s2", THIRD, CHANGE), _seat("s3", SECOND, BOTH)])
    skill = record("skill", [_seat("s1", json.dumps([_entry("widget", "FAIL", LIVE, "critical")]), CHANGE)], surface="skill")
    return SimpleNamespace(drive=tmp_path, core=core, skill=skill, record=record, merged=merged, word=word,
                           ctx=ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path, task_id=TASK))


def _letters(world, messages, rid):
    """Each seat's letter row of a record as the whole input last shows it, by its exact retained source."""
    newest = {row[KEY]["binding"]["source_ref"]["path"]: row for row in messages if KEY in row}
    sources = {seat["seat_id"]: ledger.seat_text_source(seat)["ref"]["path"] for seat in
               ledger.load_record(world.drive, rid)["rows"]}
    return {seat: newest[path] for seat, path in sources.items()}


def _body(row):
    return json.loads(row["content"].rsplit("\n", 1)[1])["body"]


def _answers(messages, rid):
    """The record's settled answers as shown: ``(seat, part) -> row``."""
    return {(row["seat_id"], row["part"]): row for row in record_view(messages, rid)["decision_rows"]
            if row.get("decision_kind") == "review_part" and row["status"]["response_status"] == "responded"}


def _restored(said, seat, answers):
    """The letter from what the input shows: ``{"finding": n}`` is finding ``n`` of that seat's row for that part, in the
    fields the seat wrote."""
    def entry(part, shown):
        if set(shown) != {"finding"}:
            return shown
        found = answers[(seat, part)]["reason"]["findings"][shown["finding"]]
        return {key: found[key] for key in ("item", "verdict", "severity", "reason")}
    blocks = said if isinstance(said, dict) else {"change": said}
    whole = {part: [entry(part, shown) for shown in value] if isinstance(value, list) else value for part, value in blocks.items()}
    return whole if isinstance(said, dict) else whole["change"]


def _visible(messages):
    """The characters of a whole request the model reads: every row's text and every call with its arguments."""
    def text(content):
        return content if isinstance(content, str) else "".join(block.get("text", "") for block in content or [])
    return sum(len(text(row.get("content"))) + sum(len(json.dumps(call)) for call in row.get("tool_calls") or [])
               for row in messages)


def _updates(world, messages):
    return view.review_context_updates(world.ctx, families={"commit": ""}, messages=messages)


def _refs(world):
    return [entry["decision_ref"] for entry in view.review_note_options(world.ctx)["entries"] if entry.get("concluded")]


def _choose(world):
    """The change merged, then ONE ordinary call whose one group names its settled answers: no note per finding."""
    world.merged(world.core, 7)
    before, refs = _cold(world.ctx), _refs(world)
    after, receipt, _ = apply_local(world.ctx, before, "The skill review is next.", review_notes=[{"bound_decisions": refs, **CHOSEN}])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt
    return before, after, refs


def test_one_group_choice_makes_the_whole_next_request_smaller_and_keeps_every_reason(world):
    """The merge alone leaves every letter whole. After one group call the whole next request, the call with its result,
    receipt and note included, is smaller, and so is a cold start. Only what the rows hold left the letters: each names
    its findings by position and keeps its PASS rows, the unique explanation, ``change_clean`` and every place, so the
    exact answer comes back from the shown rows, equal findings, one item's several findings and the gate's reordering
    included. The recorded FAIL, every finding's words, the open skill review, the ledger and a brief stay as they
    were; the next ordinary update sends nothing and a cold start says the same."""
    from ouroboros.review_history_brief import render_review_history

    records = {rid: deepcopy(ledger.load_record(world.drive, rid)) for rid in (world.core, world.skill)}
    before, after, refs = _choose(world)
    assert len(refs) == 5  # two parts of s1 and of s3, one of s2; nothing of the skill review
    wrote = {"s1": FIRST, "s2": THIRD, "s3": SECOND}
    assert {seat: _body(row) for seat, row in _letters(world, before, world.core).items()} == wrote
    answers, letters = _answers(after, world.core), _letters(world, after, world.core)
    for seat, letter in wrote.items():
        assert letters[seat][KEY]["said_once"] is True
        assert _restored(_body(letters[seat]), seat, answers) == json.loads(letter)
        address = read_actor_source_bytes(world.drive, TASK, letters[seat][KEY]["binding"]["source_ref"])
        assert address.decode("utf-8") == letter
    first, second = _body(letters["s1"]), _body(letters["s3"])
    assert first["change"] == [{"finding": 0}, _entry("tests_affected", "PASS", TESTED)] and first["change_clean"] is False
    assert [entry.get("finding", entry.get("item")) for entry in first["coupling"]] == [
        0 if item == "regression_surface" else item for item in QUESTIONS]
    assert second["change"] == [{"finding": 0}, {"finding": 1}, {"finding": 2}]
    assert second["coupling"][-2:] == [{"finding": 1}, {"finding": 0}]  # recorded critical first
    assert _body(letters["s2"]) == [{"finding": 0}]
    shown = "".join(row["content"] for row in letters.values())
    assert not any(words[:30] in shown for words in (CODE, CLONE, NAMES, FLOW, ORDER, CASES, PACKET))
    assert all(words in shown for words in (TESTED, UNIQUE, "PASS intent_alignment was read"))
    assert _decisions(after, world.core) == _decisions(before, world.core)
    assert all(words in json.dumps(record_view(after, world.core)) for words in (CODE, CLONE, NAMES, FLOW, ORDER, CASES, PACKET))
    assert {key: row["status"]["recorded_verdict"] for key, row in answers.items()} == {
        ("s1", "change"): "FAIL", ("s1", "coupling"): "PASS", ("s2", "change"): "PASS", ("s3", "change"): "PASS",
        ("s3", "coupling"): "FAIL"}
    (choice,) = _choices(after)
    assert choice["answers"] == {world.core: {"s1": ["change", "coupling"], "s2": ["change"], "s3": ["change", "coupling"]}}
    assert choice["authorship"] == "actor" and {key: choice[key] for key in CHOSEN} == CHOSEN
    assert record_view(after, world.skill) == record_view(before, world.skill)
    assert _letters(world, after, world.skill)["s1"] == _letters(world, before, world.skill)["s1"]
    assert {rid: ledger.load_record(world.drive, rid) for rid in records} == records
    cold = _cold(world.ctx)
    print(json.dumps({"before": _visible(before), "next request": _visible(after), "cold": _visible(cold)}))
    assert _visible(after) < _visible(before) and _visible(cold) < _visible(after)
    assert _updates(world, after) == []
    assert _letters(world, cold, world.core) == letters and _choices(cold) == [choice]
    assert _decisions(cold, world.core) == _decisions(after, world.core)
    history = review_dispute_history(drive_root=world.drive, repo_root=None, task_id=TASK, discover=True)
    brief = render_review_history(history, drive_root=world.drive, repo_root=world.drive / "core", task_id=TASK)
    assert CODE in brief and UNIQUE in brief and CHOSEN["reason"] not in brief and "actor_ended_choice" not in brief


def test_taking_the_choice_back_returns_the_exact_answers_now_and_after_a_restart(world):
    """Empty words on the same answers: every letter's row is byte-for-byte what it was, the account is gone, the next
    ordinary update sends nothing, and neither a cold start nor a later ordinary fold revives the choice."""
    before, after, refs = _choose(world)
    back, receipt, _ = apply_local(world.ctx, after, "I take it back.", review_notes=[{"bound_decisions": refs, "remark": "", "reason": " "}])
    assert receipt["status"] == "applied" and [note["remark"] for note in receipt["review_notes"]["withdrawn"]] == [CHOSEN["remark"]]
    later, receipt, _ = apply_local(world.ctx, back, "An unrelated later note.")
    assert receipt["status"] == "applied" and _updates(world, back) == [] == _updates(world, later)
    for rows in (back, later, _cold(world.ctx)):
        assert _letters(world, rows, world.core) == _letters(world, before, world.core) and not _choices(rows)
        assert len([row for row in rows if KEY in row]) == len([row for row in before if KEY in row])
        assert _decisions(rows, world.core) == _decisions(before, world.core)
    _rows, receipt, _ = apply_local(world.ctx, later, "Nothing is left.", review_notes=[{"bound_decisions": refs, "remark": "", "reason": ""}])
    assert [gap["reason"] for gap in receipt["request_exceptions"]] == ["no_account_to_withdraw"]


def test_a_change_in_work_again_returns_the_exact_answers_and_a_later_merge_does_not_revive_the_choice(world):
    """The author's word of work: the next ordinary update sends each letter whole, a cold start shows it so, and the
    next fold leaves one row of each. Merged again (another fact), the earlier choice stays unapplied and named so."""
    before, after, _refs_now = _choose(world)
    def unapplied(rows):
        accounts = view._resident_view([row for row in rows if view._review_index_identity(row) == ("commit", "accounts")][-1])
        return [(gap["reason"].split(":")[0], gap["selection"]) for gap in accounts["unapplied_review_groups"]]
    world.word(world.core, "in_work", "2026-11-27T09:00:00Z")  # later than the merge
    shown = [*after, *_updates(world, after)]
    for rows in (shown, _cold(world.ctx)):
        assert _letters(world, rows, world.core) == _letters(world, before, world.core) and not _choices(rows)
        assert _decisions(rows, world.core) == _decisions(before, world.core)
        assert unapplied(rows) == [("ended_choice_not_applied", CHOSEN)]
    assert _updates(world, shown) == []
    world.merged(world.core, 8, at="2026-11-28T09:00:00Z")  # the same answers, ended by another fact
    shown = [*shown, *_updates(world, shown)]
    for rows in (shown, _cold(world.ctx)):
        assert _letters(world, rows, world.core) == _letters(world, before, world.core) and not _choices(rows)
        assert unapplied(rows) == [("ended_choice_not_applied", CHOSEN)]
    again, receipt, _ = apply_local(world.ctx, shown, "Merged again.", review_notes=[{"bound_decisions": _refs(world), **CHOSEN}])
    assert receipt["inherited_selections_unapplied"] == 1 and not receipt["request_exceptions"], receipt
    letters = _letters(world, again, world.core)
    assert all(row[KEY].get("said_once") for row in letters.values()) and len(_choices(again)) == 1
    assert len([row for row in again if KEY in row]) == len([row for row in before if KEY in row])  # one row of each letter


def test_an_answer_left_out_a_note_on_the_whole_decision_and_a_saving_of_nothing_keep_their_words(world):
    """One record, four letters: the part its author left out stays in the letter as the seat wrote it; a part whose row
    shows the author's own note for the whole decision keeps its entry there, no row holding its words; an entry
    written otherwise than recorded stays; a letter that would not be shorter stays whole."""
    written = json.dumps([{**_entry("docs", "FAIL", CLONE), "file": "docs/x.md"}, _entry("docs", "FAIL", NAMES, "Advisory"),
                          _entry("docs", "FAIL", CODE)], indent=2)
    other = world.record("other", [
        _seat("s1", FIRST.replace("CODE ", "PART "), BOTH), _seat("s2", FIRST.replace("CODE ", "NOTE "), BOTH),
        _seat("s3", written, CHANGE), _seat("s4", json.dumps([_entry("style", "FAIL", "TINY")]), CHANGE)])
    world.merged(other, 9)
    before = _cold(world.ctx)
    refs = {key: row["decision_ref"] for key, row in _answers(before, other).items()}
    after, receipt, _ = apply_local(world.ctx, before, "The other copy is merged.", review_notes=[
        {"bound_decisions": [ref for key, ref in refs.items() if key != ("s1", "coupling")], **CHOSEN},
        {"bound_decision": refs[("s2", "change")], "remark": "Taken.", "reason": "Fixed before the merge."}])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt
    letters, whole = _letters(world, after, other), json.loads(FIRST)
    assert _body(letters["s1"])["change"][0] == {"finding": 0} and _body(letters["s1"])["coupling"] == whole["coupling"]
    noted = _body(letters["s2"])
    assert noted["change"][0]["reason"].startswith("NOTE ") and {"finding": 0} in noted["coupling"]
    assert _answers(after, other)[("s2", "change")]["reason"] == "Fixed before the merge."
    assert _body(letters["s3"]) == [*json.loads(written)[:2], {"finding": 2}]
    assert letters["s4"] == _letters(world, before, other)["s4"]
    assert _letters(world, after, world.core) == _letters(world, before, world.core)  # not merged: as before


def test_a_fold_keeps_a_whole_letter_while_a_cut_shows_its_record_as_a_list(world):
    """A physical cut's list holds no finding's words, so a choice made then (its refs inspected first) leaves that
    record's letters whole in the transcript; a cold start, whose record part is whole, says them once."""
    world.merged(world.core, 7)
    before = _cold(world.ctx)
    at = next(i for i, row in enumerate(before) if view._review_index_identity(row) == ("commit", "record:" + world.core))
    listed = resident.decision_list_row(before[at], source=source_ref("cut", {"rows": 1}), position=at, concluded={"by": "merge_receipt"})
    cut = [*before[:at], listed, *before[at + 1:]]
    world.ctx.messages, world.ctx.active_context_mode = cut, "max"
    record_context_view(world.ctx, cut, [])
    revision = json.loads(_compact_context(world.ctx, inspect=True))["view_revision"]
    after, receipt, _ = apply_local(world.ctx, cut, "After the cut.", expected_view_revision=revision,
                                    review_notes=[{"bound_decisions": _refs(world), **CHOSEN}])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"] and len(_choices(after)) == 1, receipt
    assert _letters(world, after, world.core) == _letters(world, before, world.core)
    assert all(row[KEY].get("said_once") for row in _letters(world, _cold(world.ctx), world.core).values())
