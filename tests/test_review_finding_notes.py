"""An author's account of a concluded change, in ordinary work (#4471): its answers chosen at once, a finding's own
words, the letters that say each such finding once and come back whole; chosen, kept, taken back.

The change family runs on real ledger records, receipts and author words; a note goes through the real compact tool,
materializer, selected-view store and cold capture. The critics' answers are synthetic and nothing calls a provider.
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
from ouroboros.task_results import load_task_result, write_task_result
from ouroboros.tools.compact_context import _compact_context, record_context_view
from ouroboros.tools.registry import ToolContext
from tests.test_review_dispute_history import _change_records
from tests.test_review_history_view import record_view
from tests.test_review_index_row import ENDED, TASK as PURE_TASK, _record_part, concluded_history, ref as source_ref
from tests.test_review_ledger import BOTH, CHANGE, _answer, _facts, _raw
from tests.test_review_local_accounts import apply_local
from tests import _legacy_plan_shared as legacy
from tests.test_review_view_integration import _capture, harness as _harness
from tests._source_store_helpers import delete_source

harness = _harness

TASK = "task-finding-notes"
ONE = "CRITIC ONE the reader drops the last row of a file with no trailing newline. " * 30
TWO = "CRITIC TWO the second parametrization repeats the first one. " * 30
THREE = "CRITIC THREE the chapter still names the retired reader. " * 30
LIVE = "LIVE CRITIC the skill payload ships no widget check. " * 30
FIXED = {"remark": "Taken: the last row is kept.", "reason": "Fixed before the merge; its own case drives the reader."}
DECLINED = {"remark": "Not taken.", "reason": "The two cases differ in their separator, so both stay."}


def _finding(item, severity, words, **extra):
    return {"item": item, "verdict": "FAIL", "severity": severity, "reason": words, "model": "m1", "slot_id": "s1", **extra}


@pytest.fixture
def world(tmp_path):
    """One work with a reviewed code change (three findings of different outcomes) and a skill review still open."""
    _record, merged, word = _change_records(tmp_path, TASK)

    def record(name, findings, *, surface="change", letter=None, previous=(), parts=BOTH):
        raw = [_raw("s1", "m1", parts=parts, raw_text=letter or json.dumps({"review": name, "change": findings}),
                    answers={"change": _answer("change", "FAIL", findings),
                             **({"coupling": _answer("coupling")} if "coupling" in parts else {})}),
               _raw("s2", "m2", raw_text=f"Second seat on {name}")]
        rid = ledger.write_record(tmp_path, ledger.build_commit_gate_record(
            _facts(raw, task_id=TASK), drive_root=tmp_path))["record_id"]
        ledger.revise_record(tmp_path, rid, lambda now: {**now, "surface": surface, "state": "settled",
            "subject": {**now["subject"], "root": str(tmp_path / name)},
            "brief": {**now["brief"], "dispute_input": {"previous_records": list(previous), "gaps": []}}})
        return rid

    write_task_result(tmp_path, TASK, "running")
    (tmp_path / "repo").mkdir()
    findings = [_finding("code_quality", "critical", ONE, obligation_id="obl-1"),
                _finding("tests_affected", "advisory", TWO), _finding("architecture_doc", "advisory", THREE)]
    # A packet seat's letter in the established contract A (findings only), exactly what the gate recorded of it.
    letter = json.dumps([{key: f[key] for key in resident._WIRE_FINDING if key in f} for f in findings], indent=2)
    core = record("core", findings, letter=letter, parts=CHANGE)
    return SimpleNamespace(drive=tmp_path, core=core, findings=findings, letter=letter, skill=record("skill", [_finding("widget", "critical", LIVE)], surface="skill"),
                           record=record, merged=merged, word=word,
                           ctx=ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path, task_id=TASK))


def _failed(messages, rid):
    """The FAIL answer of ``rid`` as the resident row shows it."""
    return next(row for row in record_view(messages, rid)["decision_rows"] if row.get("seat_id") == "s1"
                and row.get("part") == "change")


def _decisions(messages, rid):
    """The record's decisions as shown, without custody: an author's word on the change bumps the record revision."""
    return [{key: value for key, value in row.items() if key not in ("source", "revision")}
            for row in record_view(messages, rid)["decision_rows"]]


def _updates(world, messages):
    return view.review_context_updates(world.ctx, families={"commit": ""}, messages=messages)


def _folded(world):
    """The change merged, and one operation accounting for two of its three findings, each with its own outcome."""
    world.merged(world.core, 7)
    messages = _capture(world.ctx)
    ref = _failed(messages, world.core)["decision_ref"]
    after, receipt, _ = apply_local(world.ctx, messages, "The core change is delivered; the skill is next.", review_notes=[
        {"bound_decision": ref + "#0", **FIXED}, {"bound_decision": ref + "#1", **DECLINED}])
    assert receipt["status"] == "applied" and len(receipt["review_notes"]["applied"]) == 2, receipt
    assert not receipt["request_exceptions"]
    return messages, after, ref, receipt


def test_each_finding_keeps_its_facts_its_own_account_and_its_source_and_the_open_review_stays_whole(world):
    """The chosen findings show the author's own conclusion and reason beside their item, verdict, severity and
    obligation; the third finding, the recorded FAIL, the standing, the ledger, the open skill review and a reviewer's
    brief are as they were. The next ordinary turn sends nothing again and a cold start reads the same choice."""
    from ouroboros.review_history_brief import render_review_history

    records = {rid: deepcopy(ledger.load_record(world.drive, rid)) for rid in (world.core, world.skill)}
    before, after, ref, _receipt = _folded(world)
    shown, whole = _failed(after, world.core), _failed(before, world.core)
    first, second, third = shown["reason"]["findings"]
    facts = lambda finding: {key: value for key, value in finding.items() if key != "reason"}  # noqa: E731
    assert first == {**facts(whole["reason"]["findings"][0]), "authored_view": {"authorship": "actor", **FIXED}}
    assert second == {**facts(whole["reason"]["findings"][1]), "authored_view": {"authorship": "actor", **DECLINED}}
    assert first["obligation_id"] == "obl-1" and (first["verdict"], first["severity"]) == ("FAIL", "critical")
    assert third == whole["reason"]["findings"][2] and third["reason"] == THREE  # no account: the critic's own words
    assert shown["remark"] == shown["reason"]["findings"] and shown["decision_ref"] == ref
    assert shown["status"] == whole["status"] and shown["status"]["recorded_verdict"] == "FAIL"
    assert shown["history_role"] == whole["history_role"] == "current"
    assert shown["authored_view"]["findings"] == [0, 1] and shown["authored_view"]["authorship"] == "actor"
    address = record_view(after, world.core)["addresses"][shown["source"]]
    assert address["read"]["tool"] == "read_file"
    letter = read_actor_source_bytes(world.drive, TASK, address["source_ref"]).decode("utf-8")
    assert ONE in letter and TWO in letter
    assert record_view(after, world.skill) == record_view(before, world.skill) and LIVE in str(record_view(after, world.skill))
    others = lambda messages: [row for row in _decisions(messages, world.core) if row.get("decision_ref") != ref]  # noqa: E731
    assert others(after) == others(before)
    assert {rid: ledger.load_record(world.drive, rid) for rid in records} == records
    assert _updates(world, after) == []
    assert _decisions(_cold(world.ctx), world.core) == _decisions(after, world.core)
    history = review_dispute_history(drive_root=world.drive, repo_root=None, task_id=TASK, discover=True)
    brief = render_review_history(history, drive_root=world.drive, repo_root=world.drive / "core", task_id=TASK)
    assert ONE.strip() in brief and FIXED["reason"] not in brief and DECLINED["reason"] not in brief


def test_the_last_withdrawal_returns_the_exact_words_in_the_next_request_and_after_a_restart(world):
    """One finding first, then the whole decision: after the last account is taken back nothing of the choice is left
    in the rows, the decisions are byte-for-byte what they were, an ordinary later fold and a cold start keep them
    whole, and the published selection names what was withdrawn instead of keeping the earlier one selected."""
    before, after, ref, receipt = _folded(world)
    chosen = receipt["selected_review_history_view"]
    partly, receipt, _ = apply_local(world.ctx, after, "I take one account back.", review_notes=[
        {"bound_decision": ref + "#1", "remark": "", "reason": ""}])
    assert receipt["status"] == "applied" and [n["remark"] for n in receipt["review_notes"]["withdrawn"]] == [DECLINED["remark"]]
    findings = _failed(partly, world.core)["reason"]["findings"]
    assert findings[1] == _failed(before, world.core)["reason"]["findings"][1] and "authored_view" in findings[0]
    whole, receipt, _ = apply_local(world.ctx, partly, "I take the rest back too.", review_notes=[
        {"bound_decision": ref, "remark": " ", "reason": ""}])  # the decision names its findings' accounts
    assert receipt["status"] == "applied" and not receipt["review_notes"]["applied"], receipt
    assert [n["remark"] for n in receipt["review_notes"]["withdrawn"]] == [FIXED["remark"]]
    assert _decisions(whole, world.core) == _decisions(before, world.core)
    assert FIXED["reason"] not in json.dumps(record_view(whole, world.core)) and ONE in str(record_view(whole, world.core))
    assert _updates(world, whole) == []
    pointer = load_task_result(world.drive, TASK, strict=True)[view.SELECTED_VIEW_FIELD]
    saved = view.load_review_history_view(pointer, lambda source: read_actor_source_bytes(world.drive, TASK, source))
    assert pointer != chosen and saved["review_notes"] == [] and len(saved["withdrawn"]) == 1
    cold = _cold(ToolContext(repo_dir=world.ctx.repo_dir, drive_root=world.drive, task_id=TASK))
    assert _decisions(cold, world.core) == _decisions(before, world.core)
    assert "REVIEW_HISTORY_VIEW_SOURCE_UNAVAILABLE" not in str(cold)
    later, receipt, _ = apply_local(world.ctx, whole, "An unrelated later note.")
    assert receipt["status"] == "applied" and _decisions(later, world.core) == _decisions(before, world.core)
    again, receipt, _ = apply_local(world.ctx, later, "Nothing is left to take back.", review_notes=[
        {"bound_decision": ref, "remark": "", "reason": ""}])
    assert [gap["reason"] for gap in receipt["request_exceptions"]] == ["no_account_to_withdraw"]
    assert _decisions(again, world.core) == _decisions(before, world.core)


@pytest.mark.parametrize("reader", ["binding", "release state"])
def test_finding_withdrawal_keeps_both_accounts_when_file_admission_cannot_read(world, monkeypatch, reader):
    from ouroboros import payload_release_state, store
    from ouroboros.tools import core_file_tools

    before, first, ref, _receipt = _folded(world)
    earlier = load_task_result(world.drive, TASK, strict=True)[view.SELECTED_VIEW_FIELD]
    path = record_view(before, world.core)["addresses"][_failed(before, world.core)["source"]]["source_ref"]["path"]
    binding, release = core_file_tools.build_resolved_resource_binding, payload_release_state.read_release_state
    attempted = []

    def busy():
        attempted.append(reader)
        raise store.StoreBusy("synthetic read contention", reason="contention")

    def refuse_binding(ctx, **kwargs):
        if kwargs.get("path") == path:
            busy()
        return binding(ctx, **kwargs)

    def refuse_release(root, task):
        if task == TASK:
            busy()
        return release(root, task)

    withdrawn = {"bound_decision": ref + "#1", "remark": "", "reason": ""}
    with monkeypatch.context() as patch:
        if reader == "binding":
            patch.setattr(core_file_tools, "build_resolved_resource_binding", refuse_binding)
        else:
            patch.setattr(payload_release_state, "read_release_state", refuse_release)
        refused, receipt, _ = apply_local(world.ctx, first, "Only take back the second account.", review_notes=[withdrawn])
        assert attempted and receipt["status"] == "selection_failed" and receipt["retry_later"], receipt
        assert _decisions(refused, world.core) == _decisions(first, world.core)
        assert load_task_result(world.drive, TASK, strict=True)[view.SELECTED_VIEW_FIELD] == earlier

    applied, receipt, _ = apply_local(world.ctx, refused, "Try the same withdrawal now.", review_notes=[withdrawn])
    assert receipt["status"] == "applied" and [note["remark"] for note in receipt["review_notes"]["withdrawn"]] == [DECLINED["remark"]]
    findings = _failed(applied, world.core)["reason"]["findings"]
    assert findings[0]["authored_view"]["remark"] == FIXED["remark"] and findings[1]["reason"] == TWO


def test_a_change_in_work_again_shows_whole_at_the_next_update_and_takes_no_account(world):
    """The author's word of work returns the critic's words to the same transcript and to a cold start, and no account
    of a finding is taken while it stands."""
    before, after, ref, _receipt = _folded(world)
    world.word(world.core, "in_work", "2026-11-27T09:00:00Z")  # later than the merge
    rows = _updates(world, after)
    assert [identity for row in rows if (identity := view._review_index_identity(row))] == [
        ("commit", "record:" + world.core), ("commit", "accounts")]
    assert ONE in rows[0]["content"] and FIXED["reason"] not in rows[0]["content"]
    assert len(_letters(rows, _head(ONE))) == 1  # the letter the accounts took out comes back with them
    assert _decisions([*after, *rows], world.core) == _decisions(before, world.core)
    assert _decisions(_capture(world.ctx), world.core) == _decisions(before, world.core)
    again, receipt, _ = apply_local(world.ctx, [*after, *rows], "The change is in work again.", review_notes=[
        {"bound_decision": ref + "#2", **FIXED}])
    assert receipt["request_exceptions"][0]["reason"].startswith("finding_not_foldable")
    assert _decisions(again, world.core) == _decisions(before, world.core)


def test_only_the_named_copys_ended_change_lists_its_findings_and_a_new_review_is_its_own(world):
    """Two working copies answered in the same words and a dropped variant: the merged copy and the one its author gave
    up list their findings, the copy in work and the skill review list none. A later review of the folded copy's
    subject that says the same words is another record and stays whole."""
    words = [_finding("code_quality", "critical", ONE)]
    copy, dropped = world.record("copy", words), world.record("dropped", words)
    world.word(dropped, "abandoned", "2026-11-26T09:00:00Z")
    _before, after, _ref, _receipt = _folded(world)

    def listed():
        return {entry["source"]["ref"]["path"]: entry["findings"] for entry in view.review_note_options(world.ctx)["entries"]
                if entry.get("findings")}

    sources = {rid: next(seat for seat in ledger.load_record(world.drive, rid)["rows"] if seat["seat_id"] == "s1")
               for rid in (world.core, dropped, copy, world.skill)}
    paths = {rid: ledger.seat_text_source(seat)["ref"]["path"] for rid, seat in sources.items()}
    assert set(listed()) == {paths[world.core], paths[dropped]}
    assert [row["representation"] for row in listed()[paths[world.core]]] == ["actor_review_note", "actor_review_note", "full"]
    assert ONE in str(record_view(after, copy)) and ONE in str(record_view(after, dropped))
    later = world.record("core", words)
    cold = _capture(world.ctx)
    assert ONE in str(record_view(cold, later)) and FIXED["reason"] not in json.dumps(record_view(cold, later))
    assert set(listed()) == {paths[world.core], paths[dropped]}
    record_context_view(world.ctx, cold, [])
    inspected = json.loads(_compact_context(world.ctx, inspect=True))["review_decisions"]["entries"]
    assert all("finding_ref" in row for entry in inspected for row in entry.get("findings") or [])


def test_words_whose_source_is_gone_or_unreachable_for_this_actor_stay_whole(world, monkeypatch):
    """An account needs the critic's words one read away: an actor whose read_file the dispatcher would not admit is
    offered nothing and refused, and once the retained answer is gone a cold start shows it whole."""
    from ouroboros.tools import arg_feedback

    before, after, ref, _receipt = _folded(world)
    with monkeypatch.context() as bare:
        bare.setattr(arg_feedback, "repair_call_available", lambda ctx, tool: False)
        assert not any(entry.get("findings") for entry in view.review_note_options(world.ctx)["entries"])
        _rows, receipt, _ = apply_local(world.ctx, after, "No reader here.", review_notes=[{"bound_decision": ref + "#2", **FIXED}])
        assert receipt["request_exceptions"][0]["reason"].startswith("finding_not_foldable")
    source = record_view(before, world.core)["addresses"][_failed(before, world.core)["source"]]["source_ref"]
    delete_source(world.drive, TASK, source["path"])
    cold = _cold(world.ctx)
    assert ONE in str(record_view(cold, world.core)) and FIXED["reason"] not in json.dumps(record_view(cold, world.core))


def _pure():
    """``concluded_history``'s rec-1 FAIL answer (two findings, its change ended) and a note on its first finding."""
    history, mandatory = concluded_history(noted=False)
    entry = next(e for e in view.decision_entries(history) if e["row"]["review_record_id"] == "rec-1"
                 and e["row"].get("seat_id") == "seat0")
    return history, mandatory, entry, {"bound_decision": view.finding_binding(entry["bound_decision"], 0), **FIXED,
                                       "ended": {"rec-1": resident.ended_fact(history["concluded"], "rec-1")}}


def OPEN(source, ref):  # noqa: N802 -- a pure projection's reach: this actor reads every answer again
    return True


def test_no_account_survives_a_changed_answer_an_older_snapshot_or_another_record():
    """Pure: a reading that names nothing concluded (an older snapshot, a brief), an answer that changed, an open answer
    and another record's equal words keep every word; the exact answer of the ended change alone takes the account,
    under the very fact its choice was stamped with and only where this actor reads it again (``reach``)."""
    history, _mandatory, entry, note = _pure()
    shown, applied, _ = view.project_decision_notes(history, [note], reach=OPEN)
    assert len(applied) == 1 and shown["decision_rows"][entry["index"]]["reason"]["findings"][1] == (
        entry["row"]["reason"]["findings"][1])
    assert [row for i, row in enumerate(shown["decision_rows"]) if i != entry["index"]] == [
        row for i, row in enumerate(history["decision_rows"]) if i != entry["index"]]
    assert shown["rounds"] == history["rounds"] and shown["concluded"] == history["concluded"]
    snapshot = {key: value for key, value in history.items() if key != "concluded"}
    assert view.project_decision_notes(snapshot, [note], reach=OPEN)[0] == snapshot
    changed = deepcopy(history)
    changed["decision_rows"][entry["index"]]["reason"]["findings"][1]["reason"] = "A late settlement said more."
    assert view.project_decision_notes(changed, [note], reach=OPEN)[0] == changed
    pending = deepcopy(history)
    pending["decision_rows"][entry["index"]]["history_role"] = "open"
    assert view.project_decision_notes(pending, [note], reach=OPEN)[0] == pending
    live = next(e for e in view.decision_entries(history) if e["row"]["review_record_id"] == "rec-2")
    other = {**note, "bound_decision": view.finding_binding(live["bound_decision"], 0)}
    assert view.project_decision_notes(history, [other], reach=OPEN)[0] == history
    outside = {**note, "bound_decision": view.finding_binding(entry["bound_decision"], 2)}
    assert view.project_decision_notes(history, [outside], reach=OPEN)[0] == history
    assert view.project_decision_notes(history, [note])[0] == history  # no reach: the answers show whole
    stale = {**note, "ended": {"rec-1": {**resident.ended_fact(history["concluded"], "rec-1"), "pr": 8}}}
    assert view.project_decision_notes(history, [stale], reach=OPEN)[0] == history
    assert view.project_decision_notes(history, [{k: v for k, v in note.items() if k != "ended"}], reach=OPEN)[0] == history


def test_the_shown_row_names_its_exact_decision_and_a_physical_cut_keeps_the_account_whole():
    """The row written with the account expands back, names the same decision and the same finding addresses as the
    whole row did, and the emergency list keeps the accounted decision whole, as any note of the mind's."""
    history, mandatory, entry, note = _pure()
    noted, _, _ = view.project_decision_notes(mandatory, [note], source_history=history, reach=OPEN)
    part = _record_part(view._change_rows(noted, PURE_TASK), "rec-1")
    current = view._resident_view(part)
    ref = "decision:" + view._sha(entry["bound_decision"])
    assert view._index_bindings(current)[ref] == entry["bound_decision"]
    resolved = view.resolve_observed_review_notes([{**note, "bound_decision": ref + "#1"}, {**note, "bound_decision": ref + "#x"}],
                                                  {"messages": [part]})
    assert resolved[0]["bound_decision"] == view.finding_binding(entry["bound_decision"], 1)
    assert view.finding_decision(resolved[0]["bound_decision"]) == (entry["bound_decision"], 1)
    assert resolved[1]["bound_decision"] == ref + "#x"  # nothing is guessed from a malformed position
    shown = next(row for row in current["decision_rows"] if row.get("decision_ref") == ref)
    listed = resident.decision_list_row(part, source=source_ref("cut", {"rows": 1}), position=1, concluded=ENDED)
    assert shown in view._resident_view(listed)["decision_rows"] and FIXED["reason"] in listed["content"]
    assert "CRITIC WORDS TWO" in listed["content"] and "CRITIC WORDS ONE" not in part["content"]


def test_a_decision_holds_one_kind_of_account_and_the_earlier_one_is_named_to_withdraw_it(monkeypatch):
    """The author's later choice replaces an account of the other kind on the same decision. A withdrawal names the
    decision, its findings or a whole group, reaches a stale inherited account too, and takes nothing it does not
    wholly name; one empty word alone withdraws nothing."""
    history, _mandatory, entry, note = _pure()
    live = next(e for e in view.decision_entries(history) if e["row"]["review_record_id"] == "rec-2")
    decision, second = entry["bound_decision"], {**note, "bound_decision": view.finding_binding(entry["bound_decision"], 1)}
    monkeypatch.setattr(view, "review_note_options", lambda ctx: {"preserved_fields": [], "entries": [
        {"bound_decision": decision, "groupable": True, "concluded": True, "ended": note["ended"],
         "findings": [{"number": 0}, {"number": 1}]}, {"bound_decision": live["bound_decision"], "groupable": True}]})

    def stand(inherited, requested):
        return view._available_review_notes(SimpleNamespace(), [*inherited, *requested], requested_from=len(inherited))

    whole = {"bound_decision": decision, "remark": "Whole.", "reason": "One account."}
    group = {"bound_decisions": [decision, live["bound_decision"]], "remark": "Group.", "reason": "Both."}
    assert stand([whole], [note, second])[0] == [note, second] and stand([note, second], [whole])[0] == [whole]
    blank = {"remark": "", "reason": ""}
    chosen, gaps, options = stand([note, second], [{"bound_decision": decision, **blank}])
    assert (chosen, gaps, options["withdrawn"]) == ([], [], [note, second])
    chosen, gaps, options = stand([group], [{"bound_decision": decision, **blank}])
    assert chosen == [group] and options["withdrawn"] == [] and gaps[0]["reason"] == "no_account_to_withdraw"
    assert stand([group], [{"bound_decisions": group["bound_decisions"], **blank}])[2]["withdrawn"] == [group]
    gone = {**note, "bound_decision": {**note["bound_decision"], "content_sha256": "0" * 64}}
    chosen, gaps, options = stand([gone, second], [{"bound_decision": gone["bound_decision"], **blank}])
    assert (chosen, gaps, options["withdrawn"]) == ([second], [], [gone])
    chosen, gaps, _ = stand([note], [{"bound_decision": decision, "remark": "", "reason": "kept"}])
    assert chosen == [note] and gaps[0]["reason"] == "short_remark_and_reason_missing"


SECOND_SEAT = "Second seat on core"
CHOSEN = {"remark": "The core review is settled.", "reason": "Merged as PR 7; each finding was answered there."}


def _head(words):
    return words.split(". ")[0]  # one copy of a critic's repeated sentence


def _letters(messages, words):
    """The review letters (selectable bodies) of the whole input that carry ``words``."""
    return [row for row in messages if view.REVIEW_HISTORY_MESSAGE_KEY in row and words in row["content"]]


def _sent(messages):
    return json.dumps(messages, ensure_ascii=False)


def _cold(ctx):
    """A cold start as ``context.build_runtime_section`` makes it: the task's own tool context (``agent`` passes it)
    is the actor whose reader a choice needs. ``_capture`` is the same start with no tool context."""
    from ouroboros.context import _task_authority_projection

    runtime = _task_authority_projection(SimpleNamespace(drive_root=ctx.drive_root, budget_drive_root=ctx.drive_root,
                                                         repo_dir=ctx.repo_dir), {"id": ctx.task_id})
    prefix, tail = view.capture_review_history_messages(runtime, task_id=ctx.task_id, drive_root=ctx.drive_root, actor=ctx)
    return [{"role": "system", "content": json.dumps(prefix)}, {"role": "user", "content": "Finish the authorized deck."}, *tail]


def _choices(messages):
    """The author's choices of ended answers as the newest task accounts row shows them."""
    accounts = [row for row in messages if view._review_index_identity(row) == ("commit", "accounts")][-1]
    return [row for row in view._resident_view(accounts)["decision_rows"] if row.get("decision_kind") == "actor_ended_choice"]


def _once(messages):
    """The letters the input says once, as shown: the bodies of their newest rows."""
    newest = {view._sha(row[view.REVIEW_HISTORY_MESSAGE_KEY]["binding"]): row for row in messages
              if view.REVIEW_HISTORY_MESSAGE_KEY in row}
    return [json.loads(row["content"].rsplit("\n", 1)[1])["body"] for row in newest.values()
            if row[view.REVIEW_HISTORY_MESSAGE_KEY].get("said_once")]


def _ended(world, *finding_notes):
    """The change merged and ONE group-only call choosing all its settled answers (no note per finding); a test may
    add finding notes ``(n, words)`` to the same call."""
    world.merged(world.core, 7)
    before = _capture(world.ctx)
    ended = [e["decision_ref"] for e in view.review_note_options(world.ctx)["entries"] if e.get("concluded")]
    ref = _failed(before, world.core)["decision_ref"]
    after, receipt, _ = apply_local(world.ctx, before, "The core change is merged; the skill review is next.", review_notes=[
        {"bound_decisions": ended, **CHOSEN}, *({"bound_decision": f"{ref}#{n}", **words} for n, words in finding_notes)])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt
    return before, after, ended, ref


def test_one_group_only_choice_says_the_chosen_letter_once_and_taking_it_back_returns_it(world):
    """The whole next request. Before the choice the core packet seat's letter rides beside the row that repeats it.
    ONE group-only call (no note per finding) choosing the merged change's two settled answers: that letter names its
    three findings, every finding keeps the critic's own words in its unchanged row, the account stands once in the
    task accounts; the s2 letter, prose no record holds, and the open skill review with its letter stay. The next
    ordinary update and a cold start with the task's tool context send the same; with no tool context the original
    stays; a brief is unchanged; withdrawing the choice returns the letter, also cold, and a later ordinary fold does
    not revive it."""
    from ouroboros.review_history_brief import render_review_history

    records = {rid: deepcopy(ledger.load_record(world.drive, rid)) for rid in (world.core, world.skill)}
    before, after, ended, ref = _ended(world)
    assert len(ended) == 2  # the s1 and s2 change answers: the skill review names no ended answer
    history = review_dispute_history(drive_root=world.drive, repo_root=None, task_id=TASK, discover=True)
    seat = next(seat for wave in history["rounds"] if wave.get("review_record_id") == world.core
                for seat in wave["reviewers"] if seat["seat_id"] == "s1")
    typed = next(row for row in history["decision_rows"] if row.get("review_record_id") == world.core
                 and row.get("seat_id") == "s1" and row.get("part") == "change")
    # The rounds' mirror carries no finding words (``review_decision_aliases``); the typed decision row does: the letter
    # is said once against the row, never the mirror.
    assert all("reason" not in finding for finding in seat["answers"]["change"]["findings"])
    assert [finding["reason"] for finding in typed["reason"]["findings"]] == [ONE, TWO, THREE]
    said = [{"finding": 0}, {"finding": 1}, {"finding": 2}]
    assert resident.said_once(world.letter, seat["parts"], {"change": typed["reason"]["findings"]}) == (said, 3)
    assert resident.said_once(world.letter, seat["parts"], {"change": seat["answers"]["change"]["findings"]})[1] == 0
    for words in (_head(ONE), _head(TWO), _head(THREE), SECOND_SEAT, _head(LIVE)):
        assert len(_letters(before, words)) == 1, words
    assert not _letters(after, _head(ONE)) and _sent(before).count(_head(ONE)) > _sent(after).count(_head(ONE)) > 0
    assert _once(after) == [said]
    assert _decisions(after, world.core) == _decisions(before, world.core)  # each finding's words stay, no note needed
    assert all(_head(words) in json.dumps(record_view(after, world.core)) for words in (ONE, TWO, THREE))
    assert len(_letters(after, SECOND_SEAT)) == 1 and len(_letters(after, _head(LIVE))) == 1
    assert record_view(after, world.skill) == record_view(before, world.skill)
    (choice,) = _choices(after)
    assert choice["answers"] == {world.core: {"s1": ["change"], "s2": ["change"]}} and choice["authorship"] == "actor"
    assert {key: choice[key] for key in CHOSEN} == CHOSEN
    shown = _failed(after, world.core)
    assert shown["status"]["recorded_verdict"] == "FAIL" and shown["history_role"] == "current" and shown["decision_ref"] == ref
    address = record_view(after, world.core)["addresses"][shown["source"]]
    assert read_actor_source_bytes(world.drive, TASK, address["source_ref"]).decode("utf-8") == world.letter
    assert {rid: ledger.load_record(world.drive, rid) for rid in records} == records
    assert _updates(world, after) == []
    cold = _cold(world.ctx)
    assert _once(cold) == [said] and _head(ONE) in json.dumps(record_view(cold, world.core))
    assert len(_letters(cold, SECOND_SEAT)) == 1 and len(_letters(cold, _head(LIVE))) == 1
    bare = _capture(world.ctx)  # no tool context to admit the read: the original stays
    assert len(_letters(bare, _head(ONE))) == 1 and not _choices(bare) and not _once(bare)
    history = review_dispute_history(drive_root=world.drive, repo_root=None, task_id=TASK, discover=True)
    brief = render_review_history(history, drive_root=world.drive, repo_root=world.drive / "core", task_id=TASK)
    assert _head(ONE) in brief and CHOSEN["reason"] not in brief
    back, receipt, _ = apply_local(world.ctx, after, "I take the core account back.", review_notes=[
        {"bound_decisions": ended, "remark": "", "reason": ""}])
    assert receipt["status"] == "applied" and len(receipt["review_notes"]["withdrawn"]) == 1, receipt
    for rows in (back, _cold(world.ctx)):
        assert [row["content"] for row in _letters(rows, _head(ONE))] == [row["content"] for row in _letters(before, _head(ONE))]
        assert len(_letters(rows, SECOND_SEAT)) == 1 and not _choices(rows) and not _once(rows)
        assert _decisions(rows, world.core) == _decisions(before, world.core)
    assert _updates(world, back) == []
    later, receipt, _ = apply_local(world.ctx, back, "An unrelated later note.")
    assert receipt["status"] == "applied" and len(_letters(later, _head(ONE))) == 1
    assert len(_letters(_cold(world.ctx), _head(ONE))) == 1


def test_finding_notes_in_the_same_call_replace_only_their_own_findings_words(world):
    """Optional: notes on two findings in the same call stand for those words; the third keeps the critic's."""
    _before, after, _ended_refs, _ref = _ended(world, (0, FIXED), (1, DECLINED))
    first, second, third = _failed(after, world.core)["reason"]["findings"]
    assert first["authored_view"] == {"authorship": "actor", **FIXED} and second["authored_view"]["reason"] == DECLINED["reason"]
    assert (first["item"], first["verdict"], first["severity"], first["obligation_id"]) == ("code_quality", "FAIL", "critical", "obl-1")
    assert third["reason"] == THREE and _head(ONE) not in _sent(after) and _head(THREE) in _sent(after)


def test_a_change_ended_again_by_another_fact_does_not_revive_the_earlier_choice(world):
    """in_work, then a new merge of the same answers: the stamped choice no longer applies at the next update or cold;
    the next choosing fold drops it as inherited and a finding chosen now is stamped with the new fact."""
    _before, after, _ended_refs, ref = _ended(world)
    world.word(world.core, "in_work", "2026-11-27T09:00:00Z")  # later than the merge
    rows = _updates(world, after)
    assert len(_letters(rows, _head(ONE))) == 1 and ONE in str(record_view([*after, *rows], world.core))
    world.merged(world.core, 8, at="2026-11-28T09:00:00Z")  # the same answers, ended by another fact
    for shown in ([*after, *rows, *_updates(world, [*after, *rows])], _cold(world.ctx)):
        assert len(_letters(shown, _head(ONE))) == 1 and not _choices(shown) and not _once(shown)
        accounts = [row for row in shown if view._review_index_identity(row) == ("commit", "accounts")][-1]
        assert any(gap["reason"].startswith("ended_choice_not_applied")
                   for gap in view._resident_view(accounts).get("unapplied_review_groups") or [])
    again, receipt, _ = apply_local(world.ctx, [*after, *rows], "Finding three is answered now.", review_notes=[
        {"bound_decision": ref + "#2", **FIXED}])
    assert receipt["inherited_selections_unapplied"] == 1 and not receipt["request_exceptions"], receipt
    findings = _failed(again, world.core)["reason"]["findings"]
    assert findings[0]["reason"] == ONE and findings[2]["authored_view"]["reason"] == FIXED["reason"]
    assert not _letters(again, _head(ONE))  # a choice made now, under the new fact, takes the repeat again


def test_the_same_letter_in_another_unchosen_record_keeps_it(world):
    """Equal words in another, unchosen record (the history carries them once, ``same_content_as``) keep the letter."""
    world.record("twin", world.findings, letter=world.letter)
    _before, after, _ended_refs, _ref = _ended(world)
    assert len(_letters(after, _head(ONE))) == 1 and not _once(after)
    assert len(_choices(after)) == 1  # the account stands; the letter another record also carries stays whole


def test_an_address_whose_arguments_are_refused_shows_the_original_until_its_bytes_return(world, monkeypatch):
    """The reader's name admitted proves nothing: when the reader's own check refuses this address
    (``core_file_tools.read_admission``) the next ordinary update and a cold start show the original, letter included;
    with the retained answer gone too; with its very bytes back, the choice applies again at the next cold start."""
    from ouroboros.tools import arg_feedback, core_file_tools

    _before, after, _ended_refs, _ref = _ended(world)
    assert arg_feedback.repair_call_available(world.ctx, "read_file")
    with monkeypatch.context() as refused:
        refused.setattr(core_file_tools, "read_admission", lambda ctx, root, path, **kw: (root, None, "⚠️ ACCESS_BLOCKED"))
        assert not any(entry.get("concluded") for entry in view.review_note_options(world.ctx)["entries"])
        rows = _updates(world, after)
        assert len(_letters(rows, _head(ONE))) == 1 and not _choices([*after, *rows])
        cold = _cold(world.ctx)
        assert len(_letters(cold, _head(ONE))) == 1 and not _choices(cold)
    from ouroboros import task_source_store as tss
    source = record_view(after, world.core)["addresses"][_failed(after, world.core)["source"]]["source_ref"]
    kept = tss.get_source_bytes(world.drive, TASK, source["path"])
    assert isinstance(kept, bytes)
    delete_source(world.drive, TASK, source["path"])
    cold = _cold(world.ctx)
    assert not _letters(cold, _head(ONE)) and ONE in str(record_view(cold, world.core))  # the words from the record
    assert not _choices(cold)
    tss.put_source(world.drive, TASK, source["path"], kept, category="context_checkpoints", source_id="restored")
    cold = _cold(world.ctx)
    assert len(_once(cold)) == 1 and len(_choices(cold)) == 1


@pytest.mark.parametrize('stage', ['binding', 'release'])
def test_reach_admission_preserves_the_original_hard_read_refusal(world, monkeypatch, stage):
    from ouroboros import payload_release_state
    from ouroboros.review_history import complete_reads
    from ouroboros.store_connections import StoreBusy
    from ouroboros.tools import core_file_tools

    source = ledger.seat_text_source(ledger.load_record(world.drive, world.core)['rows'][0])
    ref = source['ref']
    reach = resident.own_reach(world.ctx, TASK)
    assert reach(source, ref)
    hard = StoreBusy('synthetic uninspectable store during address admission', reason='uninspectable')

    def refuse(*args, **kwargs):
        raise OSError('translated admission read failure') from hard

    module, reader = ((core_file_tools, '_direct_resource_binding') if stage == 'binding'
                      else (payload_release_state, 'require_file_available'))
    monkeypatch.setattr(module, reader, refuse)
    with pytest.raises(StoreBusy) as refused, complete_reads():
        reach(source, ref)
        pytest.fail('a storage refusal returned as an ordinary unreachable address')
    assert refused.value is hard
    assert not reach(source, ref)  # an ordinary view continues to show the original


def test_a_new_round_over_the_same_copy_leaves_the_chosen_answers_historical_in_their_own_rows(world):
    """A later review of the same checkout (``succeeds``) makes every chosen answer historical: the ordinary view, a
    cold start and a new brief never read the earlier choice as a group of history, so no row is hidden behind one."""
    from ouroboros.review_history_brief import render_review_history

    _before, after, _ended_refs, _ref = _ended(world)
    world.record("core", [_finding("code_quality", "critical", "NEW ROUND words. ")], previous=[world.core])
    shown = [*after, *_updates(world, after)]
    for reading in (shown, _cold(world.ctx)):
        rows = [row for row in record_view(reading, world.core)["decision_rows"] if row.get("decision_kind") == "review_part"
                and row["status"]["response_status"] == "responded"]
        assert {row["history_role"] for row in rows} == {"historical"} and len(rows) == 2
        assert _failed(reading, world.core)["reason"]["findings"][2]["reason"] == THREE
        assert len(_choices(reading)) == 1 and "actor_history_group" not in _sent(reading)
    history = review_dispute_history(drive_root=world.drive, repo_root=None, task_id=TASK, discover=True)
    brief = render_review_history(history, drive_root=world.drive, repo_root=world.drive / "core", task_id=TASK)
    assert _head(ONE) in brief and _head(THREE) in brief and CHOSEN["reason"] not in brief
    assert "actor_history_group" not in brief and "actor_ended_choice" not in brief


def test_a_letter_names_exactly_the_findings_its_recorded_answer_holds_as_the_seat_wrote_them():
    """Contract A and both blocks of contract B name a finding by its position in the recorded answer (the gate records
    a coupling block's critical findings first), each finding once; a PASS row, an unchosen block, a reworded entry, an
    extra or missing field, an entry more often than recorded, ``change_clean`` and other keys stay in place and order;
    prose around the JSON or a repeated key keeps the letter."""
    def finding(item, words, severity="advisory", **extra):
        return {"item": item, "verdict": "FAIL", "severity": severity, "reason": words, **extra}
    a, b, c = finding("code", "A", "critical"), finding("code", "B", obligation_id="obl-b"), finding("docs", "C")
    recorded = [{**one, "model": "m", "slot_id": "s1"} for one in (a, b, a)]
    passed = {"item": "tests", "verdict": "PASS", "severity": "advisory", "reason": "covered"}
    once = resident.said_once
    assert once(json.dumps([a, b, a], indent=2), ["change"], {"change": recorded}) == (
        [{"finding": 0}, {"finding": 1}, {"finding": 2}], 3)
    assert once(json.dumps([b, passed, a]), ["change"], {"change": recorded}) == ([{"finding": 1}, passed, {"finding": 0}], 2)
    assert once(json.dumps([a, a, a]), ["change"], {"change": recorded}) == ([{"finding": 0}, {"finding": 2}, a], 2)
    both = {"change": [a, passed], "change_clean": False, "coupling": [c, finding("flow", "D", "critical"), passed], "extra": 1}
    coupling = [{**one, "model": "m"} for one in (finding("flow", "D", "critical"), c)]  # critical first, as recorded
    asked = ["change", "coupling"]
    assert once("```json\n" + json.dumps(both) + "\n```", asked, {"change": recorded, "coupling": coupling}) == (
        {"change": [{"finding": 0}, passed], "change_clean": False, "coupling": [{"finding": 1}, {"finding": 0}, passed],
         "extra": 1}, 3)
    assert once(json.dumps(both), asked, {"change": recorded}) == ({**both, "change": [{"finding": 0}, passed]}, 1)
    assert once(json.dumps([a]), asked, {"change": recorded, "coupling": coupling}) == ([{"finding": 0}], 1)
    assert once(json.dumps([c]), ["coupling"], {"coupling": coupling}) == ([{"finding": 1}], 1)
    for other in ({**a, "file": "x.py"}, {**a, "reason": "A "}, {**a, "severity": "Critical"}, {k: a[k] for k in ("item", "verdict")},
                  passed, "A", ["A"]):
        assert once(json.dumps([other]), ["change"], {"change": recorded}) == ([other], 0), other
    for letter in ("Here it is: " + json.dumps([a]), '[{"item": "code", "item": "code"}]', "", None, json.dumps("A")):
        assert once(letter, ["change"], {"change": recorded})[1] == 0, letter
    assert once(json.dumps([a]), ["change"], {}) == ([a], 0)


def test_a_finding_note_and_a_group_of_history_never_stand_together(monkeypatch):
    """A group of historical decisions replaces their rows, so a finding's account there would be said applied and not
    show: asked for beside the group it is a gap, and a group chosen later drops it. A stamped group never becomes such
    a group: its rows stay theirs, and a reading that names nothing ended shows none, the choice a named gap."""
    history, _mandatory, entry, note = _pure()
    live = next(e for e in view.decision_entries(history) if e["row"]["review_record_id"] == "rec-2")
    monkeypatch.setattr(view, "review_note_options", lambda ctx: {"preserved_fields": [], "entries": [
        {"bound_decision": entry["bound_decision"], "groupable": True, "concluded": True, "ended": note["ended"],
         "findings": [{"number": 0}, {"number": 1}]}, {"bound_decision": live["bound_decision"], "groupable": True}]})
    group = {"bound_decisions": [entry["bound_decision"], live["bound_decision"]], "remark": "Group.", "reason": "Both."}
    chosen, gaps, _ = view._available_review_notes(SimpleNamespace(), [group, note], requested_from=1)
    assert chosen == [group] and [(g["reason"], g["request_index"]) for g in gaps] == [("decision_held_by_author_group", 0)]
    chosen, gaps, _ = view._available_review_notes(SimpleNamespace(), [note, group], requested_from=1)
    assert chosen == [group] and [(g["reason"], "request_index" in g) for g in gaps] == [("decision_held_by_author_group", False)]
    old = deepcopy(history)
    for held in (entry, live):
        old["decision_rows"][held["index"]]["history_role"] = "historical"
    stamped = {"bound_decisions": [entry["bound_decision"]], "remark": "Ended.", "reason": "Merged.", "ended": note["ended"]}
    shown, groups, gaps = view.project_decision_groups(old, [stamped], source_history=old, selected_source=source_ref("view", {}),
                                                       reach=OPEN)
    assert gaps == [] and shown["decision_rows"] == [*old["decision_rows"], *groups]
    assert [group["answers"] for group in groups] == [{"rec-1": {"seat0": ["change"]}}]
    work = {key: value for key, value in old.items() if key != "concluded"}
    shown, groups, gaps = view.project_decision_groups(work, [stamped], source_history=work, selected_source=source_ref("view", {}),
                                                       reach=OPEN)
    assert (shown, groups) == (work, []) and [gap["selection"] for gap in gaps] == [{"remark": "Ended.", "reason": "Merged."}]


def test_a_choice_asked_after_a_later_round_is_still_a_choice_of_ended_answers(world, monkeypatch):
    """Merged, then reviewed again on the same copy, then chosen: the answers are history by then, yet the choice asked
    now is made under the merge (its stamp), so their rows stay, the letter is said once and no group of history hides
    them; a group saved before without a stamp stays the group it was."""
    from ouroboros.review_history_brief import render_review_history

    world.merged(world.core, 7)
    world.record("core", [_finding("code_quality", "critical", "NEW ROUND words. ")], previous=[world.core])
    before = _capture(world.ctx)
    entries = [e for e in view.review_note_options(world.ctx)["entries"] if e.get("concluded")]
    assert len(entries) == 2 and all(e["groupable"] for e in entries)  # history now, and still ended by the merge
    after, receipt, _ = apply_local(world.ctx, before, "The core change is merged.", review_notes=[
        {"bound_decisions": [e["decision_ref"] for e in entries], **CHOSEN}])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt
    assert [set(note) for note in receipt["review_notes"]["applied"]] == [{"bound_decisions", "remark", "reason", "ended"}]
    for reading in (after, _cold(world.ctx)):
        assert len(_choices(reading)) == 1 and "actor_history_group" not in _sent(reading)
        assert [finding["reason"] for finding in _failed(reading, world.core)["reason"]["findings"]] == [ONE, TWO, THREE]
        assert _once(reading) == [[{"finding": 0}, {"finding": 1}, {"finding": 2}]]
    history = review_dispute_history(drive_root=world.drive, repo_root=None, task_id=TASK, discover=True)
    brief = render_review_history(history, drive_root=world.drive, repo_root=world.drive / "core", task_id=TASK)
    assert _head(ONE) in brief and "actor_history_group" not in brief and "actor_ended_choice" not in brief
    _history, _mandatory, entry, note = _pure()
    monkeypatch.setattr(view, "review_note_options", lambda ctx: {"preserved_fields": [], "entries": [
        {"bound_decision": entry["bound_decision"], "groupable": True, "concluded": True, "ended": note["ended"]}]})
    group = {"bound_decisions": [entry["bound_decision"]], **CHOSEN}
    assert view._available_review_notes(SimpleNamespace(), [group], requested_from=1)[0] == [group]
    assert view._available_review_notes(SimpleNamespace(), [group], requested_from=0)[0] == [{**group, "ended": note["ended"]}]
    # Inspected, then ended by another fact before the call: refused in the receipt, never moved onto the new fact.
    observed = {"review_decisions": {"entries": [{"bound_decision": entry["bound_decision"], "ended": note["ended"]}]}}
    (asked,) = view.resolve_observed_review_notes([{"bound_decisions": ["decision:" + view._sha(entry["bound_decision"])],
                                                    **CHOSEN}], observed)
    assert asked == {**group, "ended": note["ended"]}
    other = next(e["bound_decision"] for e in view.decision_entries(_history) if e["bound_decision"] not in (
        None, entry["bound_decision"]))
    both = {"review_decisions": {"entries": [*observed["review_decisions"]["entries"],
                                             {"bound_decision": other, "ended": {"rec-2": ENDED}}]}}
    exact = view.resolve_observed_review_notes([  # the exact objects (as after a cut's list), alone or beside a ref
        {"bound_decisions": [entry["bound_decision"]], **CHOSEN}, {"bound_decision": note["bound_decision"], **FIXED},
        {"bound_decisions": ["decision:" + view._sha(entry["bound_decision"]), other], **CHOSEN},
        {"bound_decisions": [entry["bound_decision"], {**other, "field": "decision:unseen"}], **CHOSEN}], both)
    assert [n.get("ended") for n in exact] == [note["ended"], note["ended"], {**note["ended"], "rec-2": ENDED}, None]
    monkeypatch.setattr(view, "review_note_options", lambda ctx: {"preserved_fields": [], "entries": [
        {"bound_decision": entry["bound_decision"], "groupable": True, "concluded": True,
         "ended": {"rec-1": {**note["ended"]["rec-1"], "pr": 8}}}]})
    chosen, gaps, _ = view._available_review_notes(SimpleNamespace(), [asked], requested_from=0)
    assert chosen == [] and [(gap["reason"].split(":")[0], gap["request_index"]) for gap in gaps] == [
        ("ended_choice_not_applied", 0)]


def test_a_reviewer_reads_only_the_texts_written_with_what_applies(world):
    """Two folds, each an account of another record's finding: while both stand a brief shows both texts in order.
    The same words asked again in a later fold are that fold's account and show its text; once the second record is
    in work again its account no longer applies and its text leaves with it."""
    words = [_finding("code_quality", "critical", ONE)]
    dropped = world.record("dropped", words)
    world.word(dropped, "abandoned", "2026-11-26T09:00:00Z")
    world.merged(world.core, 7)
    first_text, second_text = "FIRST FOLD core finding taken.", "SECOND FOLD a phrase only the dropped account wrote."
    third_text = "THIRD FOLD the core account asked again in the same words."
    messages = _capture(world.ctx)
    core = {"bound_decision": _failed(messages, world.core)["decision_ref"] + "#0", **FIXED}
    first, receipt, _ = apply_local(world.ctx, messages, first_text, review_notes=[core])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt
    second, receipt, _ = apply_local(world.ctx, first, second_text, review_notes=[
        {"bound_decision": _failed(first, dropped)["decision_ref"] + "#0", **DECLINED}])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt

    def texts(capsules):
        history = review_dispute_history(drive_root=world.drive, repo_root=None, task_id=TASK, discover=True)
        selected = view.selected_review_history(history, drive_root=world.drive, task_id=TASK, actor=world.ctx)
        assert len(view.selected_actor_capsules(selected["actor_account"])) == capsules  # Main keeps every capsule
        return selected["history"]["authored_view"]["texts"]
    both = texts(2)
    assert len(both) == 2 and first_text in both[0] and second_text in both[1]
    _third, receipt, _ = apply_local(world.ctx, second, third_text, review_notes=[core])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt
    again = texts(3)
    assert len(again) == 2 and second_text in again[0] and third_text in again[1]
    world.word(dropped, "in_work", "2026-11-27T09:00:00Z")
    (only,) = texts(3)
    assert third_text in only and first_text not in only and second_text not in only


def test_a_transfer_shows_the_text_written_with_it_and_no_unrelated_capsule(harness):
    """Plan history with attachments: an ordinary fold about other work, then a fold whose note declares one
    attachment transferred. A reviewer reads that fold's text only, and the tie stays out of what the history shows."""
    from ouroboros.review_history_brief import reviewer_history

    legacy.plant_recorded(harness.drive, "two_attachments", workspace=harness.workspace)
    ctx = harness.make_ctx()
    unrelated, moved = "UNRELATED a note about the slides.", "MOVED the first attachment's decisions live in the spec."
    first, receipt, _ = apply_local(ctx, _capture(ctx), unrelated)
    assert receipt["status"] == "applied", receipt
    options = view.attachment_transfer_options(ctx)
    transfer = {"source": options["sources"][0], "operative_spec_sha256": options["operative_spec_sha256"],
                "decision_ids": options["decision_ids"]}
    _second, receipt, _ = apply_local(ctx, first, moved, review_transfers=[transfer])
    assert receipt["status"] == "applied" and len(receipt["review_transfers"]["applied"]) == 1, receipt
    history, operative = view.current_plan_history(ctx)
    selected = view.selected_review_history(history, drive_root=ctx.drive_root, task_id=ctx.task_id,
                                            operative_subject=operative)
    packet = reviewer_history(history, drive_root=ctx.drive_root, task_id=ctx.task_id, operative_subject=operative)
    account = packet["authored_view"]
    (text,) = account["texts"]
    doc = json.loads(read_actor_source_bytes(ctx.drive_root, ctx.task_id, account["source_ref"]))
    assert doc["texts"] == [text] and doc["transfers"] == [transfer] and unrelated not in json.dumps(doc)
    shown = json.dumps(packet, ensure_ascii=False, default=str)
    assert moved in text and unrelated not in shown and "account_capsule" not in shown
    assert len(view.selected_actor_capsules(selected["actor_account"])) == 2


def _delegated_brief(world, history):
    from ouroboros.review_history_brief import render_review_history
    from ouroboros.tools.review_brief_coupling import BriefInputs, _history_reader

    project = world.ctx.repo_dir
    reader = _history_reader(project, BriefInputs(delegated=True, drive_root=world.drive, task_id=TASK,
                                                   source_root=str(world.drive)))
    text = render_review_history(history, drive_root=world.drive, repo_root=world.drive / "core", task_id=TASK, reader=reader)
    copies = {item["sha256"]: (project / item["session_relative_path"]).read_bytes() for item in reader.stored}
    return text, copies


def test_delegated_brief_opens_the_covered_letter_and_inherited_group_members(world):
    from tests.test_review_local_accounts import review_units

    world.record("core", [_finding("code_quality", "critical", "A later round.")], previous=[world.core])
    unrelated, related, later = "Private slide design.", "The earlier argument and its disposition.", "Private slide order."
    first, receipt, _ = apply_local(world.ctx, _capture(world.ctx), unrelated)
    assert receipt["status"] == "applied"
    member = next(e["bound_decision"] for e in view.review_note_options(world.ctx)["entries"]
                  if e["decision_ref"] == _failed(first, world.core)["decision_ref"] and e["groupable"])
    unit = next(u for u in review_units(first) if _head(ONE) in first[u.start]["content"])
    note = {"bound_decisions": [member], **FIXED}
    grouped, receipt, _ = apply_local(world.ctx, first, related, remove=[unit.unit_id], review_notes=[note])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt
    earlier = receipt["selected_review_history_view"]["source_ref"]
    _last, receipt, _ = apply_local(world.ctx, grouped, later)
    assert receipt["status"] == "applied", receipt
    current = receipt["selected_review_history_view"]["source_ref"]
    original = json.loads(read_actor_source_bytes(world.drive, TASK, current))
    assert original["review_notes"][0]["account_source"]["source_ref"]["sha256"] == earlier["sha256"]
    history = review_dispute_history(drive_root=world.drive, repo_root=None, task_id=TASK, discover=True)
    brief, copies = _delegated_brief(world, history)
    blocks = [record for block in brief.split("```json\n")[1:]
              if isinstance(record := json.loads(block.partition("\n```")[0]), dict)]
    wave = next(block for block in blocks if block.get("review_record_id") == world.core)
    letter = next(s for s in wave["reviewers"] if s["seat_id"] == "s1")["response"]["text"]
    account = json.loads((world.ctx.repo_dir / letter["selected_view"]["read"]["path"]).read_bytes())
    assert related in account["texts"][0] and view._binding(letter["original"]) in account["covered"]
    assert (world.ctx.repo_dir / letter["original"]["source_ref"]["read"]["path"]).read_text() == world.letter
    group = next(r for block in blocks for r in block.get("decision_rows", []) if r.get("decision_kind") == "actor_history_group")
    assert group["source"]["field"] == "review_notes[0]"
    source = json.loads((world.ctx.repo_dir / group["source"]["read"]["path"]).read_bytes())
    assert source["review_notes"][0] == note
    assert all(private not in brief and all(private.encode() not in raw for raw in copies.values())
               for private in (unrelated, later, current["sha256"], earlier["sha256"]))


def test_a_brief_shows_only_the_text_written_with_an_applied_account_and_none_for_an_unknown_tie(world):
    """A reviewer's brief (no actor's reader): a capsule written around unrelated work, an ordinary note on one decision
    with its own capsule, and a later ordinary fold. The brief shows the note's words and the text written with it,
    never the unrelated texts; the carried note keeps its own capsule, never the later fold's. A selection saved before
    accounts named their capsule shows no text and still applies the note. Main keeps every capsule; the saved bytes
    stay as they were."""
    from ouroboros.artifacts import store_actor_source_bytes

    unrelated, related, later = ("UNRELATED a fold about the deck layout.", "RELATED the reader fix answers this decision.",
                                 "LATER an ordinary fold about the slides.")
    first, receipt, _ = apply_local(world.ctx, _capture(world.ctx), unrelated)
    assert receipt["status"] == "applied", receipt
    second, receipt, _ = apply_local(world.ctx, first, related, review_notes=[
        {"bound_decision": _failed(first, world.core)["decision_ref"], **FIXED}])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt
    assert "account_capsule" not in json.dumps(receipt["review_notes"])  # the tie is the record's, not the author's words
    _third, receipt, _ = apply_local(world.ctx, second, later)
    assert receipt["status"] == "applied", receipt
    history = review_dispute_history(drive_root=world.drive, repo_root=None, task_id=TASK, discover=True)
    brief, copies = _delegated_brief(world, history)
    shown = json.loads(brief.split("### Author's selected account of earlier review sources\n\n", 1)[1].split("\n", 1)[0])
    assert len(shown["texts"]) == 1 and related in shown["texts"][0]
    assert unrelated not in brief and later not in brief and FIXED["reason"] in brief
    excerpt = json.loads((world.ctx.repo_dir / shown["read"]["path"]).read_bytes())
    assert excerpt["texts"] == shown["texts"] and excerpt["review_notes"][0]["reason"] == FIXED["reason"]
    assert all(unrelated.encode() not in raw and later.encode() not in raw for raw in copies.values())
    pointer = load_task_result(world.drive, TASK, strict=True)[view.SELECTED_VIEW_FIELD]
    raw = read_actor_source_bytes(world.drive, TASK, pointer["source_ref"])
    record = json.loads(raw)
    capsules = view.selected_actor_capsules(record)
    assert len(capsules) == 3 and [note["account_capsule"] for note in record["review_notes"]] == [
        view._actor_capsule(c)["unit_id"] for c in capsules if related in c["content"][0]["text"]]
    legacy = {**record, "review_notes": [{k: v for k, v in n.items() if k != "account_capsule"} for n in record["review_notes"]]}
    ref = store_actor_source_bytes(world.drive, TASK, category="context_checkpoints", source_id="review-history-view",
                                   data=json.dumps(legacy).encode("utf-8"), extension="json")
    write_task_result(world.drive, TASK, "running", **{view.SELECTED_VIEW_FIELD: {**pointer, "source_ref": ref}})
    old = view.selected_review_history(history, drive_root=world.drive, task_id=TASK)
    assert old["selection_status"] == "applied" and "authored_view" not in old["history"]
    assert FIXED["remark"] in json.dumps(old["history"]["decision_rows"]) and len(
        view.selected_actor_capsules(old["actor_account"])) == 3
    brief, copies = _delegated_brief(world, history)
    assert FIXED["remark"] in brief and all(word not in brief for word in (unrelated, related, later))
    assert all(word.encode() not in raw for raw in copies.values() for word in (unrelated, related, later))
    assert read_actor_source_bytes(world.drive, TASK, pointer["source_ref"]) == raw


def test_a_brief_returns_the_original_review_if_its_account_source_cannot_be_saved(world, monkeypatch):
    from ouroboros import artifacts
    from ouroboros.review_history_brief import reviewer_history

    before = _capture(world.ctx)
    _, receipt, _ = apply_local(world.ctx, before, "Account of the reader fix.", review_notes=[
        {"bound_decision": _failed(before, world.core)["decision_ref"], **FIXED}])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt
    history = review_dispute_history(drive_root=world.drive, repo_root=None, task_id=TASK, discover=True)

    def unavailable(*args, source_id, **kwargs):
        assert source_id == "review-account"
        raise OSError("The excerpt could not be written")

    monkeypatch.setattr(artifacts, "store_actor_source_bytes", unavailable)
    packet = reviewer_history(history, drive_root=world.drive, task_id=TASK)
    assert packet == {**history, "status": "source_unavailable",
                      "gaps": [*history["gaps"], {"code": "REVIEW_ACCOUNT_SOURCE_UNAVAILABLE"}]}


def test_first_physical_cut_keeps_referenced_findings_and_lists_another_ended_change(world):
    from ouroboros.context_fit import estimate_context_prompt_tokens as price
    from ouroboros.context_renewal import physical_window_cut
    from tests.test_context_physical_cut import _priced_cut

    _ended(world)
    other = world.record("manual", [_finding("manual", "critical", "Check the index. " * 1500)], parts=CHANGE)
    world.merged(other, 8)
    rows = _cold(world.ctx)
    earlier = {"role": "assistant", "content": "Drafting the chapter. " * 100}
    rows.insert(2, earlier)
    numbers, = _once(rows)
    assert numbers == [{"finding": n} for n in range(3)]
    other_pos = next(i for i, row in enumerate(rows) if view._review_index_identity(row) == ("commit", "record:" + other))

    usable = price(_priced_cut(rows, [2], [other_pos]))
    kept, receipt = physical_window_cut(rows, drive_root=world.drive, task_id=TASK, measure=price, usable=usable)
    assert receipt and receipt["listed_positions"] == [other_pos] and price(kept) <= usable
    assert earlier not in kept and _once(kept) == [numbers]
    answer = _failed(kept, world.core)
    assert answer["status"]["recorded_verdict"] == "FAIL"
    assert [answer["reason"]["findings"][n["finding"]]["reason"] for n in numbers] == [ONE, TWO, THREE]


def test_physical_cut_lists_the_decision_when_its_short_letter_leaves_first(world):
    from ouroboros.context_fit import estimate_context_prompt_tokens as price
    from ouroboros.context_renewal import physical_window_cut
    from tests.test_context_physical_cut import _priced_cut

    _ended(world)
    rows = [*_cold(world.ctx), {"role": "assistant", "content": "I have read the review."}]
    assert _once(rows) == [[{"finding": n} for n in range(3)]]
    letters = [i for i, row in enumerate(rows) if resident.intact_letter(row)]
    core = next(i for i, row in enumerate(rows) if view._review_index_identity(row) == ("commit", "record:" + world.core))
    usable = price(_priced_cut(rows, letters, [core]))
    kept, receipt = physical_window_cut(rows, drive_root=world.drive, task_id=TASK, measure=price, usable=usable)
    assert receipt and receipt["listed_positions"] == [core] and not _once(kept)
    assert _failed(kept, world.core)["status"]["recorded_verdict"] == "FAIL"


def test_a_letter_said_once_is_whole_again_beside_a_cut_list_and_joined_rows_keep_their_words(world):
    """Two joined rows (the letter's meta over more words: one a string its meta's hash no longer names, one content
    blocks) stay byte for byte through a choice, a physical cut that lists the record, an ordinary fold and taking the
    choice back. The letter's own copy is said once while the record's rows hold the words; once the cut lists the
    record (no finding's words), the newest copy is the whole letter again, even beside an older whole copy before the
    fold's note, which stays as it was; taking the choice back leaves one whole copy."""
    key = view.REVIEW_HISTORY_MESSAGE_KEY
    world.merged(world.core, 7)
    captured = _capture(world.ctx)
    (letter,) = _letters(captured, _head(ONE))
    joined = {**deepcopy(letter), "content": letter["content"] + "\nOWNER: keep the CRLF case."}  # the letter's hash
    blocks = {**deepcopy(letter), "content": [{"type": "text", "text": letter["content"] + "\nOWNER: and the BOM case."}]}
    at = captured.index(letter)
    messages = [*captured[:at], joined, blocks, *captured[at + 1:], deepcopy(letter)]
    ended = [e["decision_ref"] for e in view.review_note_options(world.ctx)["entries"] if e.get("concluded")]

    def copies(rows):  # the letter's own rows, oldest first; both joined rows stand once, as they were
        assert [row for row in rows if row.get("content") in (joined["content"], blocks["content"])] == [joined, blocks]
        return [row for row in rows if resident.intact_letter(row) and row[key]["binding"] == letter[key]["binding"]]
    after, receipt, _ = apply_local(world.ctx, messages, "Merged.", review_notes=[{"bound_decisions": ended, **CHOSEN}])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt
    (said,) = copies(after)
    assert said[key].get("said_once") and _updates(world, after) == []
    at = max(i for i, row in enumerate(after) if view._review_index_identity(row) == ("commit", "record:" + world.core))
    cut = [*after]
    cut[at] = resident.decision_list_row(after[at], source=source_ref("cut", {"rows": len(after)}), position=at,
                                        concluded=ENDED)
    assert cut[at] is not None and ONE not in cut[at]["content"]
    cut.insert(next(i for i, row in enumerate(cut) if row is said), deepcopy(letter))  # an older whole copy stays
    assert [row["content"] for row in _updates(world, cut)] == [letter["content"]]  # the next update: whole again
    folded, receipt, _ = apply_local(world.ctx, cut, "An ordinary fold.")
    assert receipt["status"] == "applied", receipt
    shown = copies(folded)
    assert shown[:-1] == copies(cut) and shown[-1]["content"] == letter["content"]  # before the note: as it was
    assert any(resident._listed_envelope(row.get(view.REVIEW_CONTEXT_INDEX_KEY)) for row in folded)
    assert _updates(world, folded) == []
    # A list's rows rebuild no binding: its decisions are named exactly, as an inspection gives them.
    exact = [e["bound_decision"] for e in view.review_note_options(world.ctx)["entries"] if e.get("concluded")]
    back, receipt, _ = apply_local(world.ctx, folded, "Back.", review_notes=[{"bound_decisions": exact, "remark": "", "reason": ""}])
    assert receipt["status"] == "applied" and receipt["review_notes"]["withdrawn"], receipt
    assert [row["content"] for row in copies(back)] == [letter["content"]] and _updates(world, back) == []


def test_each_recorded_equal_finding_is_named_once_and_an_unrecorded_repeat_keeps_its_words(world):
    """One note on one finding: the letter names every finding its row holds, two recorded equal ones each by its own
    position; a third equal entry no recorded finding is left for, and a literal reference, keep their words."""
    a, b = _finding("code_quality", "critical", ONE), _finding("tests_affected", "advisory", TWO)
    wire = lambda finding: {key: finding[key] for key in resident._WIRE_FINDING if key in finding}  # noqa: E731
    rid = world.record("equal", [a, a, b], letter=json.dumps([wire(a), wire(a), wire(a), wire(b)]), parts=CHANGE)
    world.merged(rid, 9)
    messages = _capture(world.ctx)
    after, receipt, _ = apply_local(world.ctx, messages, "The equal-findings change is merged.", review_notes=[
        {"bound_decision": _failed(messages, rid)["decision_ref"] + "#0", **FIXED}])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt
    assert _once(after) == [[{"finding": 0}, {"finding": 1}, wire(a), {"finding": 2}]]
    recorded = _failed(after, rid)["reason"]["findings"]
    assert [finding.get("reason") for finding in recorded] == [None, ONE, TWO]  # #0 carries the note, #1 its own words
    literal = json.dumps([wire(a), {"finding": 0}])
    assert resident.said_once(literal, ["change"], {"change": [a]}) == (json.loads(literal), 0)


def test_a_letter_an_authors_rebuttal_reads_or_with_a_number_json_would_change_stays_whole(world):
    """The author's rebuttal that is the same text as a seat's letter reads its words at that letter: the choice
    stands, the letter stays whole. A letter with a number JSON would not give back exactly keeps every word; an
    ordinary number does not stop it."""
    seat = next(row for row in ledger.load_record(world.drive, world.core)["rows"] if row["seat_id"] == "s1")
    ledger.revise_record(world.drive, world.core, lambda now: {**now, "brief": {**now["brief"], "dispute_input": {
        **now["brief"]["dispute_input"], "rebuttal": ledger.seat_text_source(seat)}}})
    history = review_dispute_history(drive_root=world.drive, repo_root=None, task_id=TASK, discover=True)
    assert "same_content_as" in next(w for w in history["rounds"] if w.get("review_record_id") == world.core)["author_rebuttal"]
    _before, after, _refs, _ref = _ended(world)
    assert len(_choices(after)) == 1 and not _once(after) and len(_letters(after, _head(ONE))) == 1
    finding = {"item": "code", "verdict": "FAIL", "severity": "advisory", "reason": "A"}
    for number, held in (("0.25", 1), ("1.5e3", 1), ("0.30000000000000000001", 0), ("1e400", 0)):
        letter = "[" + json.dumps(finding) + ', {"item": "score", "verdict": "PASS", "value": ' + number + "}]"
        assert resident.said_once(letter, ["change"], {"change": [finding]})[1] == held, number


@pytest.mark.parametrize("fenced", [False, True], ids=["bare", "fenced"])
def test_unrepresentable_exponent_keeps_the_whole_letter_in_the_request(world, fenced):
    finding = _finding("code_quality", "critical", ONE)
    wire = {key: finding[key] for key in resident._WIRE_FINDING if key in finding}
    letter = "[" + json.dumps(wire) + ', {"value": 1e999999999999999999999}]'
    if fenced:
        letter = "```json\n" + letter + "\n```"
    rid = world.record("numbers", [finding], letter=letter, parts=CHANGE)
    world.merged(rid, 9)
    captured = _capture(world.ctx)
    after, receipt, _ = apply_local(world.ctx, captured, "This issue was answered.", review_notes=[
        {"bound_decision": _failed(captured, rid)["decision_ref"] + "#0", **FIXED}])
    assert receipt["status"] == "applied" and not receipt["request_exceptions"], receipt
    assert _failed(after, rid)["reason"]["findings"][0]["authored_view"]["reason"] == FIXED["reason"]
    assert not _once(after)
    assert any(json.loads(row["content"].rsplit("\n", 1)[1])["body"] == letter for row in after if resident.intact_letter(row))
