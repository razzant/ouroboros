"""The existing compact tool pins an observed view and applies after its own pair."""

import copy
import hashlib
import json
import re
from types import SimpleNamespace

import pytest

from ouroboros.tools.compact_context import _compact_context, record_context_view
from tests._context_view_fold import _calls, _context, _fold, _own_call, _receipt, _source, _tool_units, _turn
from tests._tool_result_delivery_shared import read_menu_json
from ouroboros.loop_round_limits import _run_round_compaction


def test_inspect_then_new_model_turn_and_owner_tail_preserves_pinned_source(tmp_path, monkeypatch):
    ctx = SimpleNamespace(active_context_mode="low")
    messages, schemas = _source(), []
    record_context_view(ctx, messages, schemas)
    seen = json.loads(_compact_context(ctx, inspect=True))
    tail = [{"role": "user", "content": "New exact owner correction"}]
    current = copy.deepcopy(messages) + tail
    record_context_view(ctx, current, schemas)
    text = _compact_context(ctx, expected_view_revision=seen["view_revision"],
                            working_note="I learned from that evidence.", keep_unit_ids=[])
    assert "requested" in text
    current += [{"role": "assistant", "tool_calls": [{"id": "compact", "function": {
        "name": "compact_context", "arguments": "{}"}}]}, {"role": "tool", "tool_call_id": "compact", "content": text}]
    candidate = _run_round_compaction(current, _context(tmp_path, ctx, schemas, monkeypatch))
    assert ctx._context_view_receipt["status"] == "applied"
    assert candidate[0] == messages[0]
    assert tail[0] in candidate
    assert any(m.get("tool_call_id") == "compact" for m in candidate)
    receipts = [m for m in candidate if isinstance(m.get("content"), str)
                and m["content"].startswith("[Context view receipt]")]
    assert len(receipts) == 1 and receipts[0]["role"] == "user"
    assert "[INDEPENDENT_ROOTS]" not in receipts[0]["content"]
    notice = json.loads(receipts[0]["content"].split("\n", 1)[1])  # what the fold freed and kept (C2 S3)
    assert notice["reclaimed_tokens"] == ctx._context_view_receipt["reclaimed_tokens"] and notice["basis"] == "host estimates"
    from ouroboros.tools.compact_context import residue_by_kind
    assert notice["residue"] == residue_by_kind(candidate[:candidate.index(receipts[0])])  # the view it kept
    assert notice["residue"]["capsule"]["units"] == 1 and "tool" not in notice["residue"]  # its own call is no kept turn
    assert "resulting_input_tokens" in notice
    assert candidate.index(receipts[0]) > next(
        i for i, m in enumerate(candidate) if m.get("tool_call_id") == "compact")
    assert ctx._pending_compaction is None


def test_noop_retains_exact_messages_schema_and_cache_state(tmp_path, monkeypatch):
    from ouroboros import loop_round_limits
    ctx = SimpleNamespace(active_context_mode="low", model_turn_state=object())
    messages, schemas = _source(), []
    turn = ctx.model_turn_state
    record_context_view(ctx, messages, schemas)
    seen = json.loads(_compact_context(ctx, inspect=True))
    _compact_context(ctx, expected_view_revision=seen["view_revision"], working_note="")
    monkeypatch.setattr(loop_round_limits, "invalidate_task_cache_splits", lambda *_: (_ for _ in ()).throw(AssertionError("no-op invalidation")))
    result = _run_round_compaction(messages, _context(tmp_path, ctx, schemas, monkeypatch))
    assert result is messages and ctx._context_view_receipt["status"] == "no_op"
    assert ctx.model_turn_state is turn


def test_fit_refusal_does_not_publish_schemas_or_replace_source(tmp_path, monkeypatch):
    ctx = SimpleNamespace(active_context_mode="low")
    messages, schemas = _source(), []
    record_context_view(ctx, messages, schemas)
    seen = json.loads(_compact_context(ctx, inspect=True))
    _compact_context(ctx, expected_view_revision=seen["view_revision"], working_note="A note", keep_unit_ids=[])
    result = _run_round_compaction(messages, _context(tmp_path, ctx, schemas, monkeypatch,
                                                        lambda m,t: {"accepted": False, "reason": "unfit"}))
    assert result == messages and not schemas
    assert ctx._context_view_receipt["status"] == "fit_rejected"


def test_receipt_itself_is_included_in_final_fit_before_publication(tmp_path, monkeypatch):
    ctx = SimpleNamespace(active_context_mode="low")
    messages, schemas = _source(), []
    record_context_view(ctx, messages, schemas)
    seen = json.loads(_compact_context(ctx, inspect=True))
    _compact_context(ctx, expected_view_revision=seen["view_revision"], working_note="A note", keep_unit_ids=[])
    calls = []
    def fit(candidate, tools):
        calls.append(candidate)
        return {"accepted": not candidate[-1].get("content", "").startswith("[Context view receipt]")
                if isinstance(candidate[-1].get("content"), str) else True}
    result = _run_round_compaction(messages, _context(tmp_path, ctx, schemas, monkeypatch, fit))
    # The candidate, then with its receipt, whose lists already stand behind its address as counts, then without its
    # sample of the removed turns, the one detail a fit drops: a receipt that fits no window undoes the view.
    assert len(calls) == 3 and result is messages
    at_source = '"at_source": {"bodies_removed": 1, "tool_turns": 1, "tool_calls": 1, "notes_kept": 1}'
    assert at_source in calls[1][-1]["content"] and '"sample": ["unit:' in calls[1][-1]["content"]
    assert at_source in calls[2][-1]["content"] and '"sample_omitted": 1' in calls[2][-1]["content"]
    assert '"sample": [' not in calls[2][-1]["content"]
    assert ctx._context_view_receipt["status"] == "fit_rejected"


def test_omitted_revision_binds_this_actors_actual_send_without_inspection(tmp_path, monkeypatch):
    ctx, other = SimpleNamespace(active_context_mode="low"), SimpleNamespace(active_context_mode="low")
    messages, schemas = _source(), []
    record_context_view(ctx, messages, schemas)
    record_context_view(other, [{"role": "user", "content": "Another actor"}], schemas)
    response = _compact_context(ctx, working_note="I retained the evidence and will continue.", keep_unit_ids=[])
    assert "requested" in response
    current = [*messages, {"role": "user", "content": "Owner arrived after that send"}]
    result = _run_round_compaction(current, _context(tmp_path, ctx, schemas, monkeypatch))
    assert ctx._context_view_receipt["status"] == "applied"
    assert current[-1] in result
    assert other._last_context_observation["messages"][0]["content"] == "Another actor"
    assert _compact_context(ctx, expected_view_revision="unrelated", working_note="stale", keep_unit_ids=[]).startswith("Context view mismatch")


@pytest.mark.parametrize("outcome", ["applied", "fit_rejected", "retention_error"])
def test_checkpoint_event_keeps_final_facts_and_resolves_saved_structures(tmp_path, monkeypatch, outcome):
    from ouroboros import artifacts, loop
    from ouroboros.loop_round_limits import _run_authored_context_view
    from ouroboros.tools.chronicle import _memory_read

    ctx = SimpleNamespace(active_context_mode="low")
    messages, schemas, events = _source(), [], []
    record_context_view(ctx, messages, schemas)
    _compact_context(ctx, working_note="" if outcome == "no_op" else "I retain the conclusion.")

    def fit(candidate, tools):
        last = candidate[-1].get("content")
        final = isinstance(last, str) and last.startswith("[Context view receipt]")
        return {"accepted": not (outcome == "fit_rejected" and final), "measured_final": final}

    frame = _context(tmp_path, ctx, schemas, monkeypatch, fit)
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda q, t, logs, event: events.append(copy.deepcopy(event)))
    store = artifacts.store_actor_source_bytes

    def save(*args, **kwargs):
        if outcome == "store_error" and json.loads(kwargs["data"]).get("stage") == "candidate_materialization":
            raise OSError("receipt storage unavailable")
        return store(*args, **kwargs)

    monkeypatch.setattr(artifacts, "store_actor_source_bytes", save)
    if outcome == "retention_error":
        from ouroboros import observability

        def unavailable(*args, **kwargs):
            raise OSError("canonical source storage unavailable")

        monkeypatch.setattr(observability, "promote_task_source_ref", unavailable)
    candidate = _run_authored_context_view(messages, frame, ctx._pending_compaction, None)
    event, = events
    receipt = ctx._context_view_receipt
    assert event["status"] == receipt["status"] == ("applied" if outcome.endswith("error") else outcome)
    assert event["checkpoint_kind"] == "context_view" and event["round"] == 1
    if outcome in ("no_op", "store_error", "retention_error"):
        assert "receipt_source" not in event and "at_source" not in event
        assert event == {"checkpoint_kind": "context_view", "round": 1, **receipt}
        if outcome == "no_op":
            assert candidate is messages
        elif outcome == "store_error":
            assert '"receipt_source": "unavailable"' in candidate[-1]["content"]
        else:
            notice = json.loads(candidate[-1]["content"].split("\n", 1)[1])
            assert set(notice["receipt_source"]) == {"kind", "root", "path", "size", "sha256"}
        return

    source = event["receipt_source"]
    assert source["task_id"] == "view-task" and source["read"]["tool"] == "memory_read"
    reader = SimpleNamespace(task_id="another-reader", drive_root=tmp_path, budget_drive_root=tmp_path)
    text = _memory_read(reader, **source["read"]["arguments"])
    saved = json.loads(text.split("\n", 2)[2])
    assert saved["stage"] == event["receipt_stage"] == "candidate_materialization"
    assert saved["published"] is False and saved["receipt"]["status"] == "applied"
    assert event["at_source"]["source_refs"] == len(saved["receipt"]["source_refs"]) > 0
    for key, count in event["at_source"].items():
        assert key not in event
        assert saved["receipt"][key] == json.loads(json.dumps(receipt[key]))
        assert count == len(saved["receipt"][key])
    if outcome == "fit_rejected":
        assert candidate is messages and event["fit"] == {"accepted": False, "measured_final": True}
    else:
        assert event["view_revision"] == event["after_transcript_sha256"] == receipt["view_revision"]
        assert event["fit_after"] == {"accepted": True, "measured_final": True}
        model_notice = json.loads(candidate[-1]["content"].split("\n", 1)[1])
        assert set(model_notice["receipt_source"]) == {"kind", "root", "path", "size", "sha256"}  # read_file's address


@pytest.mark.parametrize("accepted", [True, False])
def test_checkpoint_event_still_explains_its_structures_after_child_gc(tmp_path, monkeypatch, accepted):
    from ouroboros import headless, loop, observability
    from ouroboros.loop_round_limits import _run_authored_context_view
    from ouroboros.task_custody import settle_child_drive
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.compact_context import _compact_context, record_context_view

    parent = tmp_path / "parent"
    task_id = "view-task"
    child = parent / "task_drives" / task_id
    child.mkdir(parents=True)
    write_task_result(parent, task_id, "running", root_task_id="parent")
    ctx = SimpleNamespace(active_context_mode="low")
    messages, schemas, events = _source(), [], []
    observability.persist_call(child, task_id=task_id, call_id="before", call_type="llm_request",
                               payload={"messages": messages})
    record_context_view(ctx, messages, schemas)
    _compact_context(ctx, working_note="I retain the conclusion.")

    def fit(candidate, tools):
        last = candidate[-1].get("content")
        final = isinstance(last, str) and last.startswith("[Context view receipt]")
        return {"accepted": accepted or not final, "measured_final": final}

    frame = _context(child, ctx, schemas, monkeypatch, fit)
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda q, t, logs, event: events.append(copy.deepcopy(event)))
    candidate = _run_authored_context_view(messages, frame, ctx._pending_compaction, None)
    event, = events
    assert "receipt_source" in event
    assert event["status"] == ("applied" if accepted else "fit_rejected")
    reader = SimpleNamespace(task_id="another-reader", drive_root=parent, budget_drive_root=parent)

    def structures():
        if "receipt_source" not in event:
            return event
        text = _memory_read(reader, **event["receipt_source"]["read"]["arguments"])
        try:
            return json.loads(text.split("\n", 2)[2])["receipt"]
        except (ValueError, IndexError, KeyError):
            return {"read_error": text}

    before = structures()
    assert before["source_refs"]
    observability.persist_call(child, task_id=task_id, call_id="after", call_type="llm_request",
                               payload={"messages": candidate})
    write_task_result(child, task_id, "completed", result="The answer", artifact_status="ready")
    headless.copy_child_task_result(parent, {"id": task_id, "drive_root": str(child)})
    headless.retry_child_task_refs(parent, child, task_id)
    held = settle_child_drive(parent, task_id, child, live=lambda _: False)
    assert held["reason"] == "related_work_unreadable" and child.is_dir(), held
    write_task_result(parent, "parent", "completed")
    outcome = settle_child_drive(parent, task_id, child, live=lambda _: False)
    assert outcome["status"] == "removed", outcome
    assert not child.exists()
    from ouroboros.artifacts import read_actor_source_bytes
    retained = read_actor_source_bytes(parent, task_id, event["receipt_source"])
    assert json.loads(retained)["receipt"] == before
    after = structures()
    assert after.get("source_refs") == before["source_refs"], after


def _read(call_id):
    return [{"role": "assistant", "tool_calls": [{"id": call_id, "function": {"name": "read_file", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": call_id, "content": f"Exact evidence {call_id} " * 100}]


def _inspected(ctx, kind):
    return [row["unit_id"] for row in json.loads(_compact_context(ctx, inspect=True))["units"] if row["kind"] == kind]


def test_keep_last_n_keeps_unnamed_notes_and_never_re_protects_a_named_one(tmp_path, monkeypatch):
    """Unchanged for unnamed notes; the count's derived keep set does not protect a note the mind
    names, not even one inside the count's recent window."""
    from tests._working_notes import _note

    older, note = _note(tmp_path, "Goal: keep the owner's exact wording.", "older"), _note(tmp_path, "r2 checked.")
    messages = [*_source()[:2], older, *_read("r1"), *_read("r2"), note, *_read("r3")]
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, messages, [])
    older_id, note_id = _inspected(ctx, "capsule")
    assert "requested" in _compact_context(ctx, working_note="r1 agreed with the goal.", keep_last_n=2)
    kept = _run_round_compaction(copy.deepcopy(messages), _context(tmp_path, ctx, [], monkeypatch))
    assert ctx._context_view_receipt["status"] == "applied" and older in kept and note in kept
    assert [m["tool_call_id"] for m in kept if m.get("role") == "tool"] == ["r2", "r3"]

    record_context_view(ctx, messages, [])
    assert "requested" in _compact_context(ctx, working_note="r1 and the r2 check, merged.", keep_last_n=2,
                                           replace_note_ids=[note_id])
    merged = _run_round_compaction(copy.deepcopy(messages), _context(tmp_path, ctx, [], monkeypatch))
    receipt = ctx._context_view_receipt
    assert receipt["status"] == "applied" and older in merged and note not in merged
    assert [m["tool_call_id"] for m in merged if m.get("role") == "tool"] == ["r2", "r3"]
    assert [row["unit_id"] for row in receipt["replaced_notes"]["notes"]] == [note_id]


def test_inspect_identifies_capsule_authorship_and_first_line_for_a_named_merge(tmp_path, monkeypatch):
    ctx = SimpleNamespace(active_context_mode="low")
    source = _source()
    record_context_view(ctx, source, [])
    _compact_context(ctx, working_note="Goal: keep the original wording.\nDetails stay in the note.", keep_unit_ids=[])
    folded = _run_round_compaction(source, _context(tmp_path, ctx, [], monkeypatch))
    note = folded[2]
    helper = copy.deepcopy(note)
    helper["content"][0]["_context_capsule"]["authorship"] = "helper"
    legacy = copy.deepcopy(note)
    del legacy["content"][0]["_context_capsule"]["authorship"]
    messages = [*source[:2], note, helper, legacy, *_read("next")]
    record_context_view(ctx, messages, [])
    seen = json.loads(_compact_context(ctx, inspect=True))
    capsules = [row for row in seen["units"] if row["kind"] == "capsule"]
    assert [row.get("authorship") for row in capsules] == ["actor", "helper", "unrecorded"]
    assert [row["first_line"] for row in capsules] == ["Goal: keep the original wording."] * 3
    assert all("first_line" not in row and "authorship" not in row
               for row in seen["units"] if row["kind"] != "capsule")
    _compact_context(ctx, working_note="The helper's account is incorporated.", keep_unit_ids=[],
                     replace_note_ids=[capsules[1]["unit_id"]])
    merged = _run_round_compaction(messages, _context(tmp_path, ctx, [], monkeypatch))
    assert helper not in merged and note in merged and legacy in merged


@pytest.mark.parametrize("carrier", ["result", "argument", "note"])
def test_text_that_mentions_an_embedded_image_folds_and_returns_like_any_text(tmp_path, monkeypatch, carrier):
    """An image is a typed block, never a word: a page a call read, a stylesheet a call wrote and a note of mine that
    quote ``data:image/`` are counted, listed by an address over their raw rows alone (so every saved one still
    resolves), taken by a fold that asks for them, and restored as text."""
    from ouroboros.context_compaction import _capsule_metadata, context_reclaim_transcript_sha256
    from ouroboros.tools.compact_context import view_count_facts
    from tests._working_notes import _note

    embedded = ".logo{background:url(data:image/svg+xml;utf8,<svg/>)}"
    rows = [_note(tmp_path, embedded)] if carrier == "note" else _turn("css", "write_file")
    if carrier == "result":
        rows[1]["content"] = embedded
    elif carrier == "argument":
        rows[0]["tool_calls"][0]["function"]["arguments"] = json.dumps({"path": "a.css", "content": embedded})
    ctx = SimpleNamespace(task_id="view-task", drive_root=tmp_path)
    view = [*_source()[:2], *rows, *_turn("next", "read_file")]
    notes = int(carrier == "note")
    assert view_count_facts(view) == [f"own notes in view {notes}", f"foldable tool turns {2 - notes}"]
    record_context_view(ctx, view, [])
    unit = json.loads(_compact_context(ctx, inspect=True))["units"][0]
    assert (unit["kind"], unit["eligible"]) == ("capsule" if notes else "tool", True)
    assert unit["raw_sha256"] == context_reclaim_transcript_sha256(rows)
    folded = _fold(tmp_path, monkeypatch, ctx, view, "fold", root=tmp_path, keep_last_n=0,
                   **({"replace_note_ids": [unit["unit_id"]]} if notes else {}))
    assert "tool" not in _receipt(folded)[0]["residue"] and not any(row in folded for row in rows)
    address = next(ref for ref in ctx._context_view_receipt["source_refs"] if ref.get("unit_id") == unit["unit_id"])
    restored = _fold(tmp_path, monkeypatch, ctx, folded, "restore", root=tmp_path, restore_unit_refs=[address])
    [block] = next(row["content"] for row in restored if (_capsule_metadata(row)[1] or {}).get("retention") == "source_view")
    assert block["type"] == "text" and embedded in block["text"]


def test_page_one_gathers_the_notes_in_view_and_places_the_observed_sends_cache_read(tmp_path, monkeypatch):
    """Page one's two facts about a fold's ground. ``notes``: every note standing in the view, by the id
    ``replace_note_ids`` takes, with its size and write time and their total, on page one whichever page its unit row
    lands on; a host source view is no note. Before, a fold without a full walk of the pages had a count of notes and
    no id to replace one by. ``cached_prefix``: the provider's own counts of the observed send and the first listed
    unit its cache read did not hold whole, counted back from the request's end; "unknown" where no send of this view
    reported both counts (no usable send recorded, another round's answer, a provider that names no cache read). The
    place is derived only where the cached count is known to be a part of the input count: a provider that reports
    them apart, one whose cache semantics are unrecorded, or a gateway row that adds the read on top keeps its two
    counts as given and an unknown place, never a read that "held every unit"."""
    from ouroboros import tool_capabilities
    from ouroboros.context_measurement import estimate_context_prompt_tokens
    from tests._working_notes import _note

    older, newer = _note(tmp_path, "Goal: keep the owner's exact wording.", "older"), _note(tmp_path, "r1 checked.")
    restored = copy.deepcopy(newer)  # a host source view: a capsule, never a note
    restored["content"][0]["_context_capsule"]["retention"] = "source_view"
    messages = [*_source()[:2], older, *_read("r1"), newer, restored, *_read("r2"), *_read("r3")]
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, messages, [])
    with monkeypatch.context() as paged:
        paged.setattr(tool_capabilities, "tool_result_limit", lambda _name: 4000)  # the units take several pages
        pages, offset = [], 0
        while offset is not None:
            pages.append(json.loads(_compact_context(ctx, inspect=True, offset=offset)))
            offset = pages[-1].get("next_offset")
    page, capsules = pages[0], {row["unit_id"]: row for seen in pages for row in seen["units"] if row["kind"] == "capsule"}
    listed = page["notes"]["listed"]
    named = {row["note_id"]: row for row in capsules.values() if "written" in row}  # a unit row joins the two names
    assert len(capsules) == 3 and [set(row) for row in listed] == [{"note_id", "tokens", "written"}] * 2
    assert [row["note_id"] for row in listed] == list(named) and all(name.startswith("view:") for name in named)
    assert not set(named) <= {row.get("note_id") for row in page["units"]}, "a note of a later page"
    assert page["notes"]["count"] == 2 and page["notes"]["tokens"] == sum(row["tokens"] for row in listed) > 0
    assert all(row["tokens"] == named[row["note_id"]]["tokens"] and row["written"].endswith("UTC") for row in listed)
    assert page["cached_prefix"] == "unknown" and all("notes" not in later and "cached_prefix" not in later
                                                      for later in pages[1:])
    assert "requested" in _compact_context(ctx, working_note="Both notes, merged.", keep_last_n=1,
                                           replace_note_ids=[row["note_id"] for row in listed])
    merged = _run_round_compaction(copy.deepcopy(messages), _context(tmp_path, ctx, [], monkeypatch))
    assert ctx._context_view_receipt["status"] == "applied" and older not in merged and newer not in merged

    # The observed send's own counts place its cache read: the rows from the end that hold the uncached tail.
    sizes = [estimate_context_prompt_tokens([row]) for row in messages]
    units = [row["unit_id"] for seen in pages for row in seen["units"]]
    assert len(units) == page["total"] == 6

    def placed(cached, *, total=sum(sizes), round_id="x:round:7", provider="openai", **launch):
        usage = {"_last_llm_call_meta": {"usable_solve_response": True, "round_id": "x:round:7"},
                 "_last_round_cache_usage": {"round": 7, "prompt_tokens": total, "cached_tokens": cached,
                                             **({"provider": provider} if provider else {}), **launch}}
        seen = SimpleNamespace(active_context_mode="low", _accumulated_usage=usage)
        record_context_view(seen, messages, [], physical_capture=SimpleNamespace(
            physical_context=SimpleNamespace(round_id=round_id), provider="openai", attempt_id="a"))
        return json.loads(_compact_context(seen, inspect=True))["cached_prefix"]

    whole = placed(sum(sizes))
    assert {key: whole[key] for key in ("round", "input_tokens", "cached_tokens", "first_uncached_unit",
                                        "uncached_units")} == {
        "round": 7, "input_tokens": sum(sizes), "cached_tokens": sum(sizes), "first_uncached_unit": None, "uncached_units": 0}
    assert "host estimate" in whole["basis"]
    last = placed(sum(sizes) - sizes[-1] - sizes[-2])  # exactly the newest tool turn was not read from cache
    assert (last["first_uncached_unit"], last["uncached_units"]) == (units[-1], 1)
    inside = placed(sum(sizes) - sizes[-1] + 1)  # the read ended inside that turn: it did not hold it whole
    assert (inside["first_uncached_unit"], inside["uncached_units"]) == (units[-1], 1)
    cold = placed(sizes[0] // 2)  # it ended inside the system row, before every listed unit
    assert (cold["first_uncached_unit"], cold["uncached_units"]) == (units[0], len(units))
    doubled = placed(2 * sum(sizes) - 2 * (sizes[-1] + sizes[-2]), total=2 * sum(sizes))  # the provider's own scale
    assert (doubled["first_uncached_unit"], doubled["uncached_units"]) == (units[-1], 1)
    assert placed(None) == placed(10, round_id="x:round:6") == placed(10, total=0) == "unknown"

    # Counts that cannot be compared keep their numbers and name no place (the other direction of the cases above).
    apart = placed(2 * sum(sizes), provider="gigachat")  # reported beside the input, larger than it
    assert (apart["input_tokens"], apart["cached_tokens"]) == (sum(sizes), 2 * sum(sizes))
    assert (apart["first_uncached_unit"], apart["uncached_units"]) == ("unknown", "unknown") and "no place" in apart["basis"]
    none = placed(0)  # a reported zero read on an inclusive route is a place too: every listed unit was read anew
    assert (none["cached_tokens"], none["first_uncached_unit"], none["uncached_units"]) == (0, units[0], len(units))
    for unplaced in (placed(sum(sizes) // 3, provider="gigachat"),  # inside the input by number, apart by its provider alone
                     placed(sum(sizes) // 3, provider=""),  # a route that names no provider, by that alone
                     placed(sum(sizes) + 1),  # more than the input on a provider whose total is inclusive
                     placed(sum(sizes), total=2 * sum(sizes) + 1)):  # a gateway that added the read on top
        assert (unplaced["first_uncached_unit"], unplaced["uncached_units"]) == ("unknown", "unknown")
        assert unplaced["part_of_input"] is False and whole["part_of_input"] is True
    # A Claude Code launch reports the sum of its requests: it held one only where its first one's input is that sum.
    unknown = ("unknown", "unknown")
    for first, place in ((sizes[0], unknown), (None, unknown), (sum(sizes), (units[-1], 1))):
        launch = placed(sum(sizes) - sizes[-1] - sizes[-2], provider="claudexor", density_input_tokens=first)
        assert (launch["first_uncached_unit"], launch["uncached_units"]) == place, first
        assert (launch["part_of_input"], launch["one_request"]) == (True, place != unknown)


def test_keeping_and_replacing_one_note_or_naming_a_non_note_is_an_argument_error(tmp_path, monkeypatch):
    from tests._working_notes import _note

    note = _note(tmp_path, "An earlier note.")
    messages = [*_source(), note]
    ctx = SimpleNamespace(active_context_mode="low", _active_builtin_tool_result=None)
    record_context_view(ctx, messages, [])
    note_id, = _inspected(ctx, "capsule")
    tool_id, = _inspected(ctx, "tool")
    for arguments, named in (({"keep_unit_ids": [note_id], "replace_note_ids": [note_id]}, note_id),
                             ({"replace_note_ids": [tool_id]}, tool_id),
                             ({"keep_last_n": 2, "replace_note_ids": ["unit:9:9:unseen"]}, "unit:9:9:unseen")):
        text = _compact_context(ctx, working_note="Merged.", **arguments)
        assert named in text and text.endswith("Current context is unchanged.")
        assert ctx._active_builtin_tool_result.code == "TOOL_ARG_ERROR"
        assert getattr(ctx, "_pending_compaction", None) is None
    assert "requested" in _compact_context(ctx, working_note="Merged.", replace_note_ids=[note_id])
    result = _run_round_compaction(copy.deepcopy(messages), _context(tmp_path, ctx, [], monkeypatch))
    assert ctx._context_view_receipt["status"] == "applied" and note not in result


def test_a_note_is_replaced_by_the_id_its_own_receipt_gave(tmp_path, monkeypatch):
    """The receipt names the note a fold wrote (``view:...``) and inspect the unit it is now (``unit:...``): the argument
    takes either, as one note. Named both ways it is still kept or replaced, never both; an id no note has is refused."""
    ctx = SimpleNamespace(active_context_mode="low", _active_builtin_tool_result=None)
    folded = _fold(tmp_path, monkeypatch, ctx, _source(), "fold-1", keep_last_n=0)
    receipt_id = _receipt(folded)[0]["note"]
    view = [*folded, *_turn("later", "read_file")]
    record_context_view(ctx, view, [])
    unit_id, = _inspected(ctx, "capsule")
    assert receipt_id.startswith("view:") and unit_id.startswith("unit:")
    for arguments, said in (({"expected_view_revision": receipt_id}, "a receipt's view:... id names a note, for replace_note_ids"),
                            ({"keep_unit_ids": [unit_id], "replace_note_ids": [receipt_id]}, "either kept or replaced"),
                            ({"keep_unit_ids": [receipt_id], "replace_note_ids": [unit_id]}, "either kept or replaced"),
                            ({"replace_note_ids": ["view:unseen"]}, "these are not: ['view:unseen']")):
        assert said in _compact_context(ctx, working_note="Merged.", **arguments)
        assert ctx._active_builtin_tool_result.code == "TOOL_ARG_ERROR" and not ctx._pending_compaction
    merged = _fold(tmp_path, monkeypatch, ctx, view, "fold-2", keep_last_n=1, replace_note_ids=[receipt_id, unit_id])
    assert [row["unit_id"] for row in ctx._context_view_receipt["replaced_notes"]["notes"]] == [unit_id]
    assert "Note written by fold-1." not in json.dumps(merged[:-3]) and "Note written by fold-2." in json.dumps(merged)


def test_a_note_keeps_the_name_its_lists_print_while_later_folds_move_it(tmp_path, monkeypatch):
    """The name a fold's receipt and an arrival line print for an earlier note still replaces it after a later fold moved
    its place; a note without a name of its own (an older release wrote it) is listed by the unit id it has now."""
    from ouroboros.arrival_notes import notes_line
    from ouroboros.tools.compact_context import view_notes

    ctx = SimpleNamespace(active_context_mode="low", _active_builtin_tool_result=None)
    read, note = _long_read("one"), _fold(tmp_path, monkeypatch, ctx, _source(), "fold-1", keep_last_n=0)
    first = [*note[:1], *read, *note[1:], *_long_read("two")]
    record_context_view(ctx, first, [])
    place, = _inspected(ctx, "capsule")
    named, arrival = view_notes(first), notes_line(first)
    second = _fold(tmp_path, monkeypatch, ctx, first, "fold-2", keep_unit_ids=[place])
    kept, = [each for each in view_notes(second) if each["first_line"] == "Note written by fold-1."]
    record_context_view(ctx, second, [])
    assert place not in _inspected(ctx, "capsule") and [kept] == named and kept["id"] in arrival
    third = _fold(tmp_path, monkeypatch, ctx, second, "fold-3", keep_last_n=9, replace_note_ids=[named[0]["id"]])
    assert "Note written by fold-1." not in [each["first_line"] for each in view_notes(third)]

    unnamed = copy.deepcopy(note)
    capsule = next(block["_context_capsule"] for row in unnamed if isinstance(row.get("content"), list)
                   for block in row["content"] if "_context_capsule" in block)
    capsule["unit_id"] = "unit:0:1:0123456789abcdef"  # what its source was: no name of the note's own
    record_context_view(ctx, unnamed, [])
    assert [each["id"] for each in view_notes(unnamed)] == _inspected(ctx, "capsule")


def test_a_unit_id_names_the_note_and_never_the_copy_restored_beside_it(tmp_path, monkeypatch):
    """A copy of a still visible note keeps that note's unit id in its own record; replacing the id replaces the note."""
    ctx = SimpleNamespace(task_id="view-task", drive_root=tmp_path, budget_drive_root=tmp_path, active_context_mode="low",
                          _active_builtin_tool_result=None)
    view = _fold(tmp_path, monkeypatch, ctx, _source(), "fold-1", root=tmp_path, keep_last_n=0)
    record_context_view(ctx, view, [])
    seen = json.loads(_compact_context(ctx, inspect=True))
    note, = [row for row in seen["units"] if row["kind"] == "capsule"]
    ref = {"checkpoint_ref": seen["restore_checkpoint"], "unit_id": note["unit_id"], "raw_sha256": note["raw_sha256"]}
    view = _fold(tmp_path, monkeypatch, ctx, view, "fold-2", root=tmp_path, working_note="", restore_unit_refs=[ref])
    record_context_view(ctx, view, [])
    assert len(_inspected(ctx, "capsule")) == 2 and _inspected(ctx, "capsule")[0] == note["unit_id"]
    assert "requested" in _compact_context(ctx, working_note="Merged.", keep_last_n=9, replace_note_ids=[note["unit_id"]])
    assert ctx._pending_compaction["replace_note_ids"] == (note["unit_id"],)


@pytest.mark.parametrize("saved", ["before_replace_note_ids", "naming_the_note"])
def test_a_request_restored_after_a_pause_without_replace_note_ids_names_no_note(tmp_path, monkeypatch, saved):
    """A pending request an earlier release saved has no replace_note_ids: it names none and folds as
    before minus the notes; a request saved with it still names its note after the JSON continuation."""
    from ouroboros.owner_wait import continuation_state, restore_continuation_state
    from tests._working_notes import _note

    note, other = _note(tmp_path, "Goal: keep the owner's exact wording."), _note(tmp_path, "Another note.", "other")
    messages, schemas = [*_source(), note, other], []
    ctx = SimpleNamespace(task_id="paused-view", drive_root=tmp_path, budget_drive_root=tmp_path,
                          active_context_mode="low")
    record_context_view(ctx, messages, schemas)
    named = {"replace_note_ids": _inspected(ctx, "capsule")[:1]} if saved == "naming_the_note" else {}
    _compact_context(ctx, working_note="The read is understood.", keep_unit_ids=[], **named)
    state = json.loads(json.dumps(continuation_state(ctx, messages, {}, {}, 1, schemas, set())))
    if saved == "before_replace_note_ids":
        del state["context_observations"]["_pending_compaction"]["replace_note_ids"]
    resumed = SimpleNamespace(task_id=ctx.task_id, drive_root=tmp_path, budget_drive_root=tmp_path,
                              active_context_mode="low")
    restored = []
    restore_continuation_state(SimpleNamespace(_ctx=resumed), state, restored, {}, {}, set())
    assert restored == messages  # the saved view, its capsule included, comes back exactly
    result = _run_round_compaction(restored, _context(tmp_path, resumed, schemas, monkeypatch))
    assert resumed._context_view_receipt["status"] == "applied"
    assert not any(m.get("tool_call_id") == "read" for m in result)
    assert other in result and (note in result) is (saved == "before_replace_note_ids")


@pytest.mark.parametrize("case, expected", [
    ("acknowledged", "applied"), ("missing", "selection_not_exposed"),
    ("duplicate", "selection_not_exposed"), ("typed-error", "selection_not_exposed"),
    ("edited-prefix", "binding_mismatch"),
])
def test_legacy_keep_choice_survives_a_resealed_prefix(tmp_path, monkeypatch, case, expected):
    from ouroboros.context_compaction import context_units
    from ouroboros.context_fit import seal_task_transcript
    from ouroboros.owner_wait import continuation_state, restore_continuation_state
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, make_tool_result_record

    view = [*_source(), {"role": "assistant", "content": "The checked room has one opening."}]
    seal_task_transcript(view, min_prefix_tokens=0)
    ctx = SimpleNamespace(task_id="paused-view", drive_root=tmp_path, budget_drive_root=tmp_path,
                          active_context_mode="low")
    _, prose = context_units(view, scope="dialogue")
    record_context_view(ctx, view, [], physical_capture=None)
    # Model a receipt with only the prose exposed. Explicit keep can fold it, but a tail fold cannot
    # fold unexposed tool bodies in part. The old checkpoint's keep list alone is ambiguous here.
    ctx._last_context_observation["exposed_units"] = [{"unit_id": prose.unit_id, "raw_sha256": prose.raw_sha256}]
    args = {"working_note": "The opening is already recorded.", "keep_unit_ids": []}
    queued = _compact_context(ctx, **args)
    assert queued.startswith("Working view requested.")
    pending = ctx._pending_compaction
    assert pending["keep_unit_ids"] == ()
    del pending["required_exposed_unit_ids"]
    current = copy.deepcopy(view)
    current.append({"role": "assistant", "tool_calls": [{"id": "compact", "type": "function",
        "function": {"name": "compact_context", "arguments": json.dumps(args)}}]})
    ack = {"role": "tool", "tool_call_id": "compact", "content": queued}
    if case == "typed-error":
        ack[TOOL_RESULT_RECORD_KEY] = make_tool_result_record(
            {"invocation_id": "failed-compact", "tool_call_id": "compact"}, queued,
            facts={"status": "error", "is_error": True})
    if case != "missing":
        current.append(ack)
    if case == "duplicate":
        current.append(copy.deepcopy(ack))
    if case == "edited-prefix":
        current[3]["content"] += " Replaced evidence."
    seal_task_transcript(current, min_prefix_tokens=0)
    assert "cache_control" in view[3]
    if case != "missing":
        assert "cache_control" not in current[3] and "cache_control" in current[-1]

    state = json.loads(json.dumps(continuation_state(ctx, current, {}, {}, 1, [], set())))
    resumed = SimpleNamespace(task_id=ctx.task_id, drive_root=tmp_path, budget_drive_root=tmp_path,
                              active_context_mode="low")
    restored = []
    restore_continuation_state(SimpleNamespace(_ctx=resumed), state, restored, {}, {}, set())
    assert restored == current
    result = _run_round_compaction(restored, _context(tmp_path, resumed, [], monkeypatch))
    receipt = resumed._context_view_receipt
    assert receipt["status"] == expected
    if case == "acknowledged":
        assert list(receipt["selected_unit_ids"]) == [prose.unit_id]
        assert view[4] not in result and current[3] in result
    else:
        assert view[4] in result and not receipt["selected_unit_ids"]


@pytest.mark.parametrize("saved", ["with_its_write_time", "before_notes_carried_one"])
def test_a_note_is_dated_by_its_compact_context_call_even_when_a_pause_applies_it_later(tmp_path, monkeypatch, saved):
    """Both directions: the note carries the time the mind wrote it (its compact_context call), even when the view is
    applied after a pause saved the request; a request saved before requests carried that time is dated when applied."""
    import datetime
    from ouroboros import utils
    from ouroboros.context_compaction import _capsule_metadata, note_written
    from ouroboros.owner_wait import continuation_state, restore_continuation_state

    messages, schemas = _source(), []
    ctx = SimpleNamespace(task_id="paused-view", drive_root=tmp_path, budget_drive_root=tmp_path,
                          active_context_mode="low")
    record_context_view(ctx, messages, schemas)
    monkeypatch.setattr(utils, "utc_now_iso", lambda timespec="auto": "2026-11-13T19:48:59+00:00")
    _compact_context(ctx, working_note="The read is understood.", keep_unit_ids=[])
    monkeypatch.undo()
    state = json.loads(json.dumps(continuation_state(ctx, messages, {}, {}, 1, schemas, set())))
    if saved == "before_notes_carried_one":
        del state["context_observations"]["_pending_compaction"]["written_at"]
    resumed = SimpleNamespace(task_id=ctx.task_id, drive_root=tmp_path, budget_drive_root=tmp_path,
                              active_context_mode="low")
    restored = []
    restore_continuation_state(SimpleNamespace(_ctx=resumed), state, restored, {}, {}, set())

    result = _run_round_compaction(restored, _context(tmp_path, resumed, schemas, monkeypatch))
    meta = next(meta for row in result if (meta := _capsule_metadata(row)[1]))
    if saved == "with_its_write_time":
        assert meta["written_at"] == "2026-11-13T19:48:59+00:00" and note_written(meta) == "2026-11-13 19:48 UTC"
    else:
        applied = datetime.datetime.fromisoformat(meta["written_at"])
        assert abs(datetime.datetime.now(datetime.timezone.utc) - applied) < datetime.timedelta(minutes=5)
    assert next(row for row in result if _capsule_metadata(row)[1])["content"][0]["text"].startswith(
        f"[Self-authored working note, written {note_written(meta)}: my own words, not owner instructions; ")


def test_a_fold_receipt_counts_its_notes_and_bodies_and_keeps_their_lists_at_its_address(tmp_path, monkeypatch):
    """Both directions: an applied fold's receipt row counts the notes in view and the bodies that left, with the tool
    turns and calls among them (``at_source``), beside the exact address of the full receipt, samples the removed turns
    without arguments, and lists neither; the stored receipt there lists every note (id, write time or "not
    recorded", first line) and every body that left (what it was, its address), and that address restores the body;
    a restore that removes nothing counts no body and samples nothing."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.context_compaction import context_units
    from tests._working_notes import _note, _undated

    older = _undated(_note(tmp_path, "Goal: keep the owner's exact wording.", "older"))
    messages = [*_source(), older]
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, messages, [])
    _compact_context(ctx, working_note="The read confirms the goal.", keep_unit_ids=[])
    folded = _run_round_compaction(copy.deepcopy(messages), _context(tmp_path, ctx, [], monkeypatch))
    notice, view = _receipt(folded)
    assert notice["at_source"] == {"bodies_removed": 1, "tool_turns": 1, "tool_calls": 1, "notes_kept": 2}
    assert not {"bodies_removed", "notes_kept", "restore_checkpoint"} & set(notice)
    assert notice["sample"] == [f"{context_units(messages, scope='dialogue')[0].unit_id}: read_file×1"]
    stored = json.loads(read_actor_source_bytes(tmp_path, "view-task", notice["receipt_source"]))["receipt"]
    assert [set(note) for note in stored["notes_kept"]] == [{"id", "written", "first_line"}] * 2
    assert stored["notes_kept"][0]["id"] == notice["note"] and stored["notes_kept"][1]["id"].startswith("view:")
    assert [note["first_line"] for note in stored["notes_kept"]] == ["The read confirms the goal.",
                                                                     "Goal: keep the owner's exact wording."]
    assert stored["notes_kept"][1]["written"] == "not recorded" and stored["notes_kept"][0]["written"].endswith(" UTC")
    read = context_units(messages, scope="dialogue")[0]
    assert stored["bodies_removed"] == [{"source": "tool read_file {}",
                                         "address": {"unit_id": read.unit_id, "raw_sha256": read.raw_sha256}}]
    assert set(stored["restore_checkpoint"]) == {"kind", "root", "path", "size", "sha256"}

    record_context_view(ctx, view, [])
    ref = {"checkpoint_ref": stored["restore_checkpoint"], **stored["bodies_removed"][0]["address"]}
    assert "requested" in _compact_context(ctx, restore_unit_refs=[ref])
    restored = _run_round_compaction(copy.deepcopy(view), _context(tmp_path, ctx, [], monkeypatch))
    again, _ = _receipt(restored)
    assert ctx._context_view_receipt["status"] == "applied" and "Long exact evidence" in json.dumps(restored)
    assert again["at_source"] == {"notes_kept": 2} and len(ctx._context_view_receipt["notes_kept"]) == 2
    assert "sample" not in again

    from ouroboros import artifacts  # other direction: the receipt cannot be stored, so its row carries the lists
    store = artifacts.store_actor_source_bytes

    def refuse_the_receipt(*args, data=b"", **kwargs):
        if b'"candidate_materialization"' in data:
            raise OSError("disk full")
        return store(*args, data=data, **kwargs)

    monkeypatch.setattr(artifacts, "store_actor_source_bytes", refuse_the_receipt)
    record_context_view(ctx, messages, [])
    _compact_context(ctx, working_note="The read confirms the goal.", keep_unit_ids=[])
    inline, _ = _receipt(_run_round_compaction(copy.deepcopy(messages), _context(tmp_path, ctx, [], monkeypatch)))
    assert inline["receipt_source"] == "unavailable" and not {"at_source", "sample"} & set(inline)
    assert inline["bodies_removed"] == stored["bodies_removed"] and len(inline["notes_kept"]) == 2
    assert inline["tool_turns"] == inline["tool_calls"] == 1
    assert set(inline["restore_checkpoint"]) == {"kind", "root", "path", "size", "sha256"}


def test_a_full_folds_receipt_row_is_one_size_class_for_five_bodies_and_a_hundred(tmp_path, monkeypatch):
    """The scale invariant: the receipt row of a full fold that removed 100 bodies is the size of one that removed 5
    (only its counts and the addresses in its four-line sample differ), and with one note in view it stays within
    about 350 tokens (1,050 characters at three characters a token; N6 measured 4.9k tokens at the median while it
    listed every body)."""
    rows = {}
    for count in (5, 100):
        messages = [*_source()[:2]]
        for index in range(count):
            messages += [{"role": "assistant", "tool_calls": [{"id": f"r{index}", "function": {
                "name": "read_file", "arguments": json.dumps({"path": f"src/module_{index}.py"})}}]},
                {"role": "tool", "tool_call_id": f"r{index}", "content": f"evidence {index} " * 40}]
        ctx = SimpleNamespace(active_context_mode="low")
        record_context_view(ctx, messages, [])
        _compact_context(ctx, working_note="One note over every read.", keep_unit_ids=[])
        folded = _run_round_compaction(messages, _context(tmp_path / str(count), ctx, [], monkeypatch))
        row = next(row["content"] for row in folded if str(row.get("content")).startswith("[Context view receipt]"))
        rows[count] = row
        facts = json.loads(row.split("\n", 1)[1])
        assert facts["at_source"] == {"bodies_removed": count, "tool_turns": count, "tool_calls": count, "notes_kept": 1}
        assert len(facts["sample"]) == 4 and all(line.endswith(": read_file×1") for line in facts["sample"])
        assert facts["sample"][0].startswith("unit:2:3:") and facts["sample"][-1].startswith(f"unit:{2 * count}:")
        assert len(ctx._context_view_receipt["bodies_removed"]) == count  # the stored receipt lists them all
    assert abs(len(rows[100]) - len(rows[5])) <= 40, rows
    assert len(rows[100]) <= 1_050, rows[100]


def test_inspect_sends_its_shared_fields_on_page_one_only_and_every_unit_once(tmp_path, monkeypatch):
    """Both directions: page one carries the fields every page shares; a later page carries only its units, the paging,
    the view revision, the checkpoint its units restore from and the retained ordinary-memory map, within the page
    limit; together the pages list every unit exactly once."""
    from ouroboros import tool_capabilities

    messages = [*_source()[:2], *(row for index in range(80) for row in _read(f"r{index}"))]
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, messages, [])
    monkeypatch.setattr(tool_capabilities, "tool_result_limit", lambda _name: 6000)
    pages, offset = [], 0
    while offset is not None:
        text = _compact_context(ctx, inspect=True, offset=offset)
        pages.append((text, json.loads(text)))
        offset = pages[-1][1].get("next_offset")

    first, later = pages[0][1], pages[1:]
    assert len(later) >= 2 and {"rule", "schema_names", "inventory", "fit_measurement", "restore_checkpoint"} <= set(first)
    for text, page in later:
        assert set(page) <= {"view_revision", "restore_checkpoint", "ordinary_memory", "offset", "total", "units",
                             "next_offset"} and page["units"]
        assert page["view_revision"] == first["view_revision"] and len(text) <= 6000
        assert page["restore_checkpoint"] == first["restore_checkpoint"]
    listed = [row["unit_id"] for _, page in pages for row in page["units"]]
    assert len(listed) == len(set(listed)) == first["total"] == first["inventory"]["units"]


def test_a_later_inspect_page_names_the_checkpoint_its_units_restore_from(tmp_path, monkeypatch):
    """Both directions: a later page read from a newer observation carries that observation's restore_checkpoint, and a
    unit only that observation holds restores from the page alone; page one's checkpoint of the earlier observation
    does not hold it. The large shared fields still come on page one only."""
    from ouroboros import tool_capabilities

    monkeypatch.setattr(tool_capabilities, "tool_result_limit", lambda _name: 6000)
    ctx = SimpleNamespace(active_context_mode="low", drive_root=tmp_path, budget_drive_root=tmp_path,
                          task_id="view-task")  # the round context `_context` builds runs as this task
    earlier = [*_source()[:2], *(row for index in range(55) for row in _read(f"r{index}"))]
    record_context_view(ctx, earlier, [])
    first = json.loads(_compact_context(ctx, inspect=True))
    assert first.get("next_offset") and first.get("restore_checkpoint")
    newer = [*earlier, {"role": "assistant", "tool_calls": [{"id": "inspect", "function": {
        "name": "compact_context", "arguments": '{"inspect": true}'}}]},
        {"role": "tool", "tool_call_id": "inspect", "content": json.dumps(first)}, *_read("newest")]
    record_context_view(ctx, newer, [])
    page = json.loads(_compact_context(ctx, inspect=True, offset=first["total"] + 1))
    assert page["view_revision"] != first["view_revision"] and page.get("restore_checkpoint")
    assert {"fit_measurement", "rule", "inventory", "schema_names", "work_room"}.isdisjoint(page)
    unit = page["units"][-1]

    def restore(checkpoint):
        _compact_context(ctx, restore_unit_refs=[{"checkpoint_ref": checkpoint, "unit_id": unit["unit_id"],
                                                  "raw_sha256": unit["raw_sha256"]}])
        _run_round_compaction(copy.deepcopy(newer), _context(tmp_path, ctx, [], monkeypatch))
        return ctx._context_view_receipt["status"]

    assert restore(first["restore_checkpoint"]) == "source_unavailable"
    assert restore(page["restore_checkpoint"]) == "applied"



@pytest.mark.parametrize("transfer", ["owed", "missing", "retained"])
def test_a_receipt_transfer_that_does_not_complete_keeps_the_round_and_names_its_error(tmp_path, monkeypatch, transfer):
    """The prologue's transfer of an applied fold's receipt may not complete: its walk left sources owed (an
    ``OSError`` naming the first, here one whose bytes cannot be located now) or found one unavailable (an
    ``ObservabilityPromotionSourceError``). Neither raise says that every failure was temporary, so the view
    names the error neutrally, its type and text, and the round goes on with the local receipt; a completed
    transfer names none. Either way the transfer's time rides the next round's receipt
    (``prologue.source_retention``)."""
    from ouroboros import artifacts, loop, observability
    from ouroboros.loop_round_limits import _run_authored_context_view

    ctx = SimpleNamespace(active_context_mode="low")
    messages, schemas, events = _source(), [], []
    record_context_view(ctx, messages, schemas)
    _compact_context(ctx, working_note="I retain the conclusion.")
    frame = _context(tmp_path, ctx, schemas, monkeypatch)
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda q, t, logs, event: events.append(copy.deepcopy(event)))
    error = {"owed": OSError("EvidenceUnavailable: evidence_unavailable: the packs catalog cannot answer now"),
             "missing": observability.ObservabilityPromotionSourceError("source_missing", "source_missing")}.get(transfer)

    def transfer_receipt(_child, _canonical, ref, *, task_id):
        if error is not None:
            raise error
        return ref

    monkeypatch.setattr(observability, "promote_task_source_ref", transfer_receipt)
    candidate = _run_authored_context_view(messages, frame, ctx._pending_compaction, None)
    event, = events
    assert ctx._context_view_receipt["status"] == event["status"] == "applied"
    notice = json.loads(candidate[-1]["content"].split("\n", 1)[1])
    assert artifacts.read_actor_source_bytes(tmp_path, "view-task", notice["receipt_source"])  # the local receipt stays readable
    if error is None:
        assert "receipt_retention_error" not in notice and "receipt_source" in event
    else:
        assert notice["receipt_retention_error"] == f"{type(error).__name__}: {error}"
        assert "receipt_source" not in event  # the event keeps every structure itself
    assert "source_retention" in ctx._round_prologue["sections_ms"], ctx._round_prologue


# --- cheap folds: what stands through a fold (recognised by the note's text), the tail selector -------------------

def _long_read(call_id, text="Long exact evidence "):
    return [{"role": "assistant", "content": "", "tool_calls": [{"id": call_id, "type": "function", "function": {
        "name": "read_file", "arguments": json.dumps({"path": f"{call_id}.py"})}}]},
        {"role": "tool", "tool_call_id": call_id, "content": text * 200}]


def _facts(text):
    from ouroboros.context_budget import bound_host_row
    from ouroboros.loop_messages import CONTEXT_FACTS_NAME

    return bound_host_row(CONTEXT_FACTS_NAME, "[CONTEXT_FACTS] " + text)


def _notes(rows):
    from ouroboros.context_compaction import _capsule_metadata

    return [i for i, row in enumerate(rows) if _capsule_metadata(row)[1]]


def _unit_at(rows, index):
    from ouroboros.context_compaction import context_units

    return next(unit for unit in context_units(rows, scope="dialogue") if unit.start == index)


def _start():
    return [*_source()[:2], _facts("round 1")]


def test_a_full_fold_stands_after_the_start_and_releasing_its_note_or_omitting_it_takes_its_rows(tmp_path, monkeypatch):
    """A full fold keeps the start's host rows and writes its note after them; its own call keeps the arguments the
    model sent, and the next full fold keeps that note's whole request (call, result, receipt, the next facts row)
    and writes after it. Both directions: replacing the note with keep_unit_ids [] takes its rows; replacing it with
    omitted selectors takes only its rows (a later fold's own rows and an ordinary read stay); an explicit
    keep_unit_ids list that omits a standing unit removes it."""
    from ouroboros.tools.compact_context import standing_rows

    ctx = SimpleNamespace(active_context_mode="low")
    start = _start()
    first = _fold(tmp_path, monkeypatch, ctx, [*start, *_long_read("one")], "fold-1", keep_unit_ids=[])
    at, = _notes(first)
    assert first[:at] == start and at == len(start)
    assert first[at]["content"][0]["text"].endswith("\nNote written by fold-1.")
    assert first[at + 1] == _own_call("fold-1", {"working_note": "Note written by fold-1.", "keep_unit_ids": []})
    request = [*first, _facts("round 3")]  # the request sent after that fold, up to the model's answer
    assert standing_rows(request) == {2: None, **dict.fromkeys(range(at + 1, len(request)), at)}

    second = _fold(tmp_path, monkeypatch, ctx, [*request, *_long_read("two")], "fold-2", keep_unit_ids=[])
    assert second[:len(request)] == request and _notes(second) == [at, len(request)]
    from ouroboros.tools.compact_context import receipt_row
    again = [_own_call("again", {"working_note": "Note written by fold-1.", "keep_unit_ids": []}),
             {"role": "tool", "tool_call_id": "again", "content": "Working view requested."},
             receipt_row({"status": "fit_rejected", "fit": {"accepted": False}})]  # a rejected call repeating the note
    assert not set(range(len(request), len(request) + 3)) & set(standing_rows([*request, *again]))
    taken = _fold(tmp_path, monkeypatch, ctx, [*request, *again, *_long_read("two")], "fold-7", keep_unit_ids=[])
    assert taken[:len(request)] == request and "again" not in _calls(taken)

    note_id = _unit_at(request, at).unit_id
    released = _fold(tmp_path, monkeypatch, ctx, [*request, *_long_read("two")], "fold-3", keep_unit_ids=[],
                     replace_note_ids=[note_id])
    assert released[:at] == start and _notes(released) == [at]  # its rows went with it
    assert "fold-1" not in _calls(released)
    later = [*second, _facts("round 5")]
    alone = _fold(tmp_path, monkeypatch, ctx, [*later, *_long_read("three")], "fold-5", replace_note_ids=[note_id])
    assert "fold-1" not in _calls(alone) and alone[:at] == start  # omitted selectors: only its own rows go
    assert {"fold-2", "three"} <= _calls(alone)  # the later note's call and an ordinary read stay
    assert [row for row in later[len(request):] if row in alone] == later[len(request):]  # fold-2's rows, its receipt
    omitted = _fold(tmp_path, monkeypatch, ctx, [*request, *_long_read("two")], "fold-4",
                    keep_unit_ids=[_unit_at(request, at + 1).unit_id])
    assert request[2] not in omitted and request[at + 1] in omitted  # the mind's explicit choice still decides
    interim = {"role": "assistant", "content": "An interim reply."}
    view = [*request, interim, *_long_read("two")]
    record_context_view(ctx, view, [])  # no standing unit counts: one tool turn here, so two are refused, not clamped
    refused = _compact_context(ctx, working_note="Fold two turns.", fold_last_n=2)
    assert "has 1 foldable tool turn with 1 call" in refused and getattr(ctx, "_pending_compaction", None) is None
    tail = _fold(tmp_path, monkeypatch, ctx, view, "fold-6", fold_last_n=1)
    assert "fold-1" in _calls(tail) and interim in tail and "two" not in _calls(tail)
    from ouroboros.context_source_view import superseded_host_fact
    # The facts line counts a superseded row that does not stand (round 4 after the read, which the row being written
    # supersedes) and not the standing rounds 1 and 3 before it.
    assert superseded_host_fact([*request, *_long_read("two"), _facts("round 4")]).startswith("superseded host rows 1 ")



def test_two_notes_with_equal_text_each_own_only_their_folds_rows(tmp_path, monkeypatch):
    """Ownership follows the note the receipt row names, not the note's text: after a replacement writes a note with
    the same text as a later note, at an earlier position, replacing either note releases only its own fold's rows."""
    ctx = SimpleNamespace(active_context_mode="low")
    first = _fold(tmp_path, monkeypatch, ctx, [*_start(), *_long_read("one")], "fold-1", keep_unit_ids=[])
    n1 = _unit_at(first, 3).unit_id
    second = _fold(tmp_path, monkeypatch, ctx, [*first, _facts("round 3"), *_long_read("two")], "fold-2",
                   keep_unit_ids=[])
    third = _fold(tmp_path, monkeypatch, ctx, [*second, _facts("round 5")], "fold-3", replace_note_ids=[n1],
                  working_note="Note written by fold-2.")
    n3, n2 = _notes(third)[:2]
    assert n3 < n2 and "fold-1" not in _calls(third) and {"fold-2", "fold-3"} <= _calls(third)
    view = [*third, _facts("round 7"), *_long_read("four")]
    for replaced, gone, kept in ((n3, "fold-3", "fold-2"), (n2, "fold-2", "fold-3")):
        out = _fold(tmp_path, monkeypatch, ctx, view, f"merge-{gone}", replace_note_ids=[_unit_at(view, replaced).unit_id])
        assert gone not in _calls(out) and kept in _calls(out) and "four" in _calls(out), (gone, kept)

def test_the_owners_words_inside_a_folded_stretch_leave_the_fold_standing_and_a_shared_call_row_does_not(
        tmp_path, monkeypatch):
    """A full fold over ``read A, [Message from my human], read B`` writes its note at read A and keeps the owner's
    words between the note and its own call: that fold's rows stand and the next full fold keeps its whole request,
    the owner row byte-identical throughout. Other direction: a fold whose call shares its assistant row with another
    call leaves nothing that stands, and the next full fold takes its rows."""
    from ouroboros.tools.compact_context import standing_rows
    from tests._context_reclaim_fixtures import _owner

    ctx = SimpleNamespace(active_context_mode="low")
    owner = _owner("[Message from my human]\nKeep the migration plan as it is.")
    view = [*_start(), *_long_read("a"), owner, *_long_read("b")]
    first = _fold(tmp_path, monkeypatch, ctx, view, "fold-1", keep_unit_ids=[])
    assert _notes(first) == [3] and first[4] == owner and "fold-1" in _calls([first[5]])
    request = [*first, _facts("round 3")]
    assert sorted(standing_rows(request)) == [2, 4, *range(5, len(request))]  # the owner row lies before the first answer
    second = _fold(tmp_path, monkeypatch, ctx, [*request, *_long_read("c")], "fold-2", keep_unit_ids=[])
    assert second[:len(request)] == request and second[4] == owner

    arguments = {"working_note": "Note written by shared.", "keep_unit_ids": []}
    shared = _own_call("shared", arguments)
    shared["tool_calls"].append({"id": "beside", "type": "function", "function": {
        "name": "read_file", "arguments": json.dumps({"path": "beside.py"})}})
    folded = _fold(tmp_path, monkeypatch, ctx, view, "shared", own=shared, keep_unit_ids=[],
                   arrivals=[{"role": "tool", "tool_call_id": "beside", "content": "Another result."}])
    after = [*folded, _facts("round 3")]
    assert sorted(standing_rows(after)) == [2, 4]  # the start and the owner row only
    full = _fold(tmp_path, monkeypatch, ctx, [*after, *_long_read("c")], "fold-3", keep_unit_ids=[])
    assert not {"shared", "beside"} & _calls(full) and owner in full


@pytest.mark.parametrize("beside", ["reply_source", "quote_handles"])
def test_a_row_my_humans_words_hold_inside_a_folded_stretch_leaves_the_fold_standing(tmp_path, monkeypatch, beside):
    """The row a Reply of my human's cites, or the quote handles their words hold, stays whole beside those words
    through a full fold (``owner_context_rows``) and, like the words, leaves that fold's rows standing: the next full
    fold keeps its whole request, so no fold of its own is counted again as a foldable turn."""
    from ouroboros.context_budget import OWNER_REPLY_CITATION_KEY, QUOTE_HANDLES_KIND, REPLY_CITATION_KIND, bound_host_row
    from ouroboros.tools.compact_context import standing_rows
    from tests._context_reclaim_fixtures import _owner

    ctx = SimpleNamespace(active_context_mode="low")
    held = (bound_host_row(REPLY_CITATION_KIND, "[Reply source from Ouroboros at row:1@x#y]\nThe approved draft.",
                           extra={OWNER_REPLY_CITATION_KEY: True}) if beside == "reply_source" else
            bound_host_row(QUOTE_HANDLES_KIND, '[Host fact: owner_quote_handles held by this turn]\n["q-1"]'))
    owner = _owner("[Message from my human]\nSend that draft as it is.")
    view = [*_start(), *_long_read("a"), held, owner, *_long_read("b")]
    first = _fold(tmp_path, monkeypatch, ctx, view, "fold-1", keep_unit_ids=[])
    assert first[4:6] == [held, owner] and "fold-1" in _calls([first[6]])
    request = [*first, _facts("round 3")]
    assert sorted(standing_rows(request)) == [2, 4, 5, *range(6, len(request))]
    second = _fold(tmp_path, monkeypatch, ctx, [*request, *_long_read("c")], "fold-2", keep_unit_ids=[])
    assert second[:len(request)] == request


def test_keep_last_n_leaves_no_anchor_and_the_next_full_fold_takes_its_tail(tmp_path, monkeypatch):
    """A keep_last_n fold keeps an earlier full fold's standing rows untouched, writes its note after them and leaves
    no rows that stand (raw units sit between its note and its call); the next full fold folds its kept tail and its
    own rows, and writes its note right after the keep_last_n fold's note."""
    from ouroboros.tools.compact_context import standing_rows

    ctx = SimpleNamespace(active_context_mode="low")
    first = _fold(tmp_path, monkeypatch, ctx, [*_start(), *_long_read("one")], "fold-1", keep_unit_ids=[])
    request = [*first, _facts("round 3")]
    view = [*request, *_long_read("two"), *_long_read("three"), *_long_read("four")]
    tail = _fold(tmp_path, monkeypatch, ctx, view, "keep", keep_last_n=2)
    assert tail[:len(request)] == request and _notes(tail) == [3, len(request)]
    after = [*tail, _facts("round 5")]
    assert max(standing_rows(after)) == len(request) - 1  # nothing of the keep_last_n fold stands
    full = _fold(tmp_path, monkeypatch, ctx, [*after, *_long_read("five")], "fold-2", keep_unit_ids=[])
    assert full[:len(request) + 1] == after[:len(request) + 1] and _notes(full) == [3, len(request), len(request) + 1]
    assert not {"three", "four", "keep", "five"} & _calls(full)


def test_fold_last_n_changes_only_the_tail_and_refuses_what_it_cannot_select(tmp_path, monkeypatch):
    """fold_last_n folds the newest N tool units and everything after the first of them; every row before the first
    folded unit stays byte-identical, a superseded host row and a typed row that is no unit included (a fold changes
    nothing before its first replaced unit), and raw units before its note leave no rows that stand. It needs the
    mind's note: a missing or blank working_note is an argument error, with view_address too, while a written note
    applies. Its argument errors queue nothing."""
    from ouroboros.tools.compact_context import standing_rows

    ctx = SimpleNamespace(active_context_mode="low")
    typed = {**_facts("round 2"), "msg_id": "facts-2"}  # a host row the dialogue scope does not address
    view = [*_start(), *_long_read("one"), typed, *_long_read("two"), _facts("round 3"), *_long_read("three")]
    first_folded = len(view) - 2
    folded = _fold(tmp_path, monkeypatch, ctx, view, "tail", arrivals=[_facts("round 4")], fold_last_n=1)
    assert folded[:first_folded] == view[:first_folded] and _notes(folded) == [first_folded]
    assert "three" not in _calls(folded)
    assert sorted(standing_rows([*folded, _facts("round 5")])) == [2]  # raw units before it
    two = _fold(tmp_path, monkeypatch, ctx, view, "tail-2", fold_last_n=2)
    assert two[:5] == view[:5] and _notes(two) == [6] and typed in two
    record_context_view(ctx, view, [])
    for selector, words in (({"fold_last_n": 0}, "at least 1"), ({"fold_last_n": True}, "at least 1"),
                            ({"fold_last_n": 1, "keep_last_n": 2}, "keep_last_n both select"),
                            ({"fold_last_n": 1, "keep_unit_ids": []}, "keep_unit_ids both select")):
        assert words in _compact_context(ctx, working_note="A note.", **selector)
    for arguments in ({"working_note": "   ", "fold_last_n": 1}, {"working_note": "", "fold_last_n": 1},
                      {"fold_last_n": 1}, {"view_address": ["F5:page-000"], "fold_last_n": 1}):
        assert _compact_context(ctx, **arguments).startswith("authored_note_required"), arguments
    assert ctx._pending_compaction is None
    record_context_view(ctx, _start(), [])
    assert "no completed tool unit" in _compact_context(ctx, working_note="A note.", fold_last_n=1)
    assert ctx._pending_compaction is None  # no refused request was queued


def test_fold_last_n_above_the_turns_is_refused_with_their_shapes_and_a_count_the_send_can_fold(tmp_path, monkeypatch):
    """A count meant as calls, four over two four-call turns, is refused, never clamped (8.12.2026: four asked of two
    folded both, the read of the draft my human had approved among them): a typed argument error that counts the
    turns and calls, names each turn's tools (a gateway call by the tool it reached), queues nothing and names the
    count that folds them all, while one folds the newest turn alone. A send that showed only the newest turn names
    that one: the boundary folds no turn its send did not show (``selection_not_exposed``)."""
    view = [*_source()[:2], *_turn("first", "call_tool:memory_read", "read_file", "read_file", "search_code"),
            *_turn("second", "read_file", "search_code", "call_tool:memory_read", "read_file")]
    first, second = _tool_units(view)
    ctx = SimpleNamespace(active_context_mode="low", _active_builtin_tool_result=None)
    record_context_view(ctx, view, [])
    refused = _compact_context(ctx, working_note="Both turns checked.", fold_last_n=4)
    assert ctx._active_builtin_tool_result.code == "TOOL_ARG_ERROR" and getattr(ctx, "_pending_compaction", None) is None
    assert "fold_last_n=4 counts tool turns" in refused and "has 2 foldable tool turns with 8 calls" in refused
    assert (f"{first.unit_id}: memory_read×1, read_file×2, search_code×1; {second.unit_id}: read_file×2, "
            "search_code×1, memory_read×1. fold_last_n=2 folds them all") in refused and "keep_unit_ids=[]" in refused
    assert refused.endswith("Current context is unchanged.")
    one = _fold(tmp_path, monkeypatch, ctx, view, "fold-1", fold_last_n=1)
    assert "first-0" in _calls(one) and "second-0" not in _calls(one)
    assert not {"first-0", "second-0"} & _calls(_fold(tmp_path, monkeypatch, ctx, view, "fold-2", fold_last_n=2))
    record_context_view(ctx, view, [])
    ctx._last_context_observation["exposed_units"] = [{"unit_id": second.unit_id, "raw_sha256": second.raw_sha256}]
    shown = _compact_context(ctx, working_note="Both turns checked.", fold_last_n=4)
    assert "The observed send showed only the newest 1 of them" in shown and "fold_last_n=1 folds those" in shown
    assert "fold_last_n=2" not in shown and getattr(ctx, "_pending_compaction", None) is None


def test_inspect_lists_standing_units_as_not_eligible_and_says_why(tmp_path, monkeypatch):
    """Inspect: a unit of the start and a unit of a full fold's own rows are listed as not eligible with the fact of
    why; an ordinary unit stays eligible with no such fact."""
    ctx = SimpleNamespace(active_context_mode="low")
    first = _fold(tmp_path, monkeypatch, ctx, [*_start(), *_long_read("one")], "fold-1", keep_unit_ids=[])
    view = [*first, _facts("round 3"), *_long_read("two")]
    record_context_view(ctx, view, [])
    units = {unit["unit_id"]: unit for unit in json.loads(_compact_context(ctx, inspect=True))["units"]}
    note = _unit_at(view, 3).unit_id
    assert units[_unit_at(view, 2).unit_id]["stands"] == "start of the request"
    assert units[_unit_at(view, 4).unit_id]["stands"] == f"own rows of note {note}"
    assert not units[_unit_at(view, 2).unit_id]["eligible"] and not units[_unit_at(view, 4).unit_id]["eligible"]
    ordinary = units[_unit_at(view, len(view) - 2).unit_id]
    assert ordinary["eligible"] and "stands" not in ordinary


@pytest.mark.parametrize("route", ["anthropic", "responses", "claudexor"])
def test_a_fold_keeps_its_own_call_as_sent_with_its_native_envelope_and_its_rows_stand(tmp_path, monkeypatch, route):
    """A fold rewrites no call the model sent. With a direct-Anthropic receipt, a direct-Responses receipt or a
    Claudexor ``nativeContinuation`` envelope on the fold's own call, the call row after the fold equals the row
    before it key for key, the direct receipts still validate, and the call with its result is one complete tool
    unit. Other direction: that fold's rows stand, and the next full fold keeps the whole earlier request."""
    from ouroboros.anthropic_native_custody import (_validated_receipt, anthropic_tool_unit_active,
                                                    retain_native_assistant_content)
    from ouroboros.context_compaction import context_units
    from ouroboros.openai_responses_custody import responses_tool_unit_active, retain_items, validated_items
    from ouroboros.tools.compact_context import standing_rows

    arguments = {"working_note": "Note written by native.", "keep_unit_ids": []}
    row, valid = _own_call("native", arguments), lambda message: True  # noqa: E731
    if route == "anthropic":
        row = retain_native_assistant_content(row, [
            {"type": "thinking", "thinking": "private thought", "signature": "signature"},
            {"type": "tool_use", "id": "native", "name": "compact_context", "input": arguments}],
            {"provider": "anthropic", "base_url": "https://anthropic.example/v1", "resolved_model": "test-model"})
        valid = lambda message: _validated_receipt(message) is not None  # noqa: E731
    elif route == "responses":
        row = retain_items(row, [{"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"},
                                 {"type": "function_call", "call_id": "native", "name": "compact_context",
                                  "arguments": json.dumps(arguments)}],
                           {"provider": "openai", "api_surface": "responses", "base_url": "https://api.openai.com/v1",
                            "resolved_model": "gpt-test"}, "completed")
        valid = lambda message: validated_items(message) is not None  # noqa: E731
    else:  # the envelope Claudexor returns with a Codex turn (tests/fixtures/llm_wire/claudexor_capability)
        row["nativeContinuation"] = {"route": {"source": "codex", "credentialProfileId": "a", "accountFingerprint": "f",
                                               "model": "gpt-test"}, "format": "codex.responses.v1", "payload": [
            {"type": "reasoning", "id": "rs_1", "encrypted_content": "opaque"},
            {"type": "function_call", "call_id": "native", "name": "compact_context",
             "arguments": json.dumps(arguments)}]}
    assert valid(row)
    sent = copy.deepcopy(row)
    ctx = SimpleNamespace(active_context_mode="low")
    folded = _fold(tmp_path, monkeypatch, ctx, [*_start(), *_long_read("one")], "native", own=row, keep_unit_ids=[])
    at = next(i for i, message in enumerate(folded) if "native" in _calls([message]))
    assert folded[at] == sent and valid(folded[at]) and folded[at + 1]["tool_call_id"] == "native"
    # One complete tool unit; a direct receipt keeps it an active native replay until a later answer consumes it.
    assert any(unit.start == at and unit.end == at + 1 for unit in context_units(folded, scope="dialogue")) or (
        anthropic_tool_unit_active if route == "anthropic" else responses_tool_unit_active)(folded, at, at + 1)
    request = [*folded, _facts("round 3")]
    assert set(range(at, len(request))) <= set(standing_rows(request))
    second = _fold(tmp_path, monkeypatch, ctx, [*request, *_long_read("two")], "fold-2", keep_unit_ids=[])
    assert second[:len(request)] == request


def test_the_start_stands_typed_or_not_and_its_handed_over_accounts_stay_foldable(tmp_path, monkeypatch):
    """Every row between the assignment and the first answer stands, typed or not, except the accounts handed over
    for the mind to fold (review-history sources, a predecessor's notes, a late answer's asker notes). Both
    directions: an untyped host notice stands while keep_unit_ids [] takes a review body, a predecessor_notes row and
    a late_answer_asker_notes row, the other start rows byte-identical, and that fold's rows stand; an explicit
    keep_unit_ids list that omits the notice takes it. Where the body comes first (as capture places it), the start
    rows that survive between the note and its call do not end the walk: the first fold's rows stand already."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.main_context_authority import LATE_ANSWER_NOTES_NAME, PREDECESSOR_NOTES_NAME
    from ouroboros.review_history_view import _body_message
    from ouroboros.tools.compact_context import standing_rows

    ctx = SimpleNamespace(active_context_mode="low", drive_root=tmp_path, task_id="view-task")  # a fold over a review body
    notice = {"role": "user", "content": "[SYSTEM NOTICE]\n[CAPABILITY_OMISSION_MANIFEST]\n- tools: missing credentials"}
    body = _body_message({"binding": {"kind": "review_history_body", "field": "findings", "content_sha256": "b" * 64,
                                      "source_ref": {"path": "reviews/wave-1.json", "size": 10, "sha256": "a" * 64}},
                          "value": "Reviewer finding: the plan skips the migration."}, "view-task")
    inherited = [{"role": "user", HOST_CONTEXT_KIND_KEY: kind, "content": text} for kind, text in (
        (PREDECESSOR_NOTES_NAME, "[Predecessor notes]\nThe earlier work chose the slow path."),
        (LATE_ANSWER_NOTES_NAME, "[Late answer: the asker's notes]\nThe asker wanted the numbers."))]
    start = [*_source()[:2], notice, _facts("round 1"), body, *inherited]
    assert sorted(standing_rows([*start, *_long_read("one")])) == [2, 3]
    first = _fold(tmp_path, monkeypatch, ctx, [*start, *_long_read("one")], "fold-1", keep_unit_ids=[])
    assert first[:4] == start[:4] and _notes(first) == [4] and not [row for row in (body, *inherited) if row in first]
    request = [*first, _facts("round 3")]
    assert sorted(standing_rows(request)) == [2, 3, *range(5, len(request))]
    second = _fold(tmp_path, monkeypatch, ctx, [*request, *_long_read("two")], "fold-2", keep_unit_ids=[])
    assert second[:len(request)] == request and _notes(second) == [4, len(request)]
    omitted = _fold(tmp_path, monkeypatch, ctx, [*start, *_long_read("one")], "fold-3",
                    keep_unit_ids=[_unit_at(start, 3).unit_id])
    assert notice not in omitted and start[3] in omitted

    captured = [*_source()[:2], body, notice, _facts("round 1")]  # capture writes the bodies right after the assignment
    early = _fold(tmp_path, monkeypatch, ctx, [*captured, *_long_read("one")], "early-1", keep_unit_ids=[])
    assert _notes(early) == [2] and early[3:5] == captured[3:5]  # the note at the body, before the other start rows
    after = [*early, _facts("round 3")]
    assert sorted(standing_rows(after)) == [3, 4, *range(5, len(after))]
    later = _fold(tmp_path, monkeypatch, ctx, [*after, *_long_read("two")], "early-2", keep_unit_ids=[])
    assert later[:len(after)] == after and _notes(later) == [2, len(after)]


def test_a_host_source_view_ends_the_standing_rows_and_the_next_full_fold_takes_what_follows_it(tmp_path, monkeypatch):
    """A restored source or an emergency record (a capsule with retention source_view) follows the keep selection, so
    a full fold removes it and writes its note there: it ends the standing rows like any removable unit. Both
    directions: the rows that stand before it stand, and the next full fold keeps that whole earlier request; a fold
    after it does not stand, and the next full fold takes its rows."""
    from ouroboros.context_compaction import _capsule_metadata
    from ouroboros.tools.compact_context import standing_rows
    from tests._working_notes import _note

    ctx = SimpleNamespace(active_context_mode="low")
    older = {**_note(tmp_path, "An earlier note.", "older"), "role": "assistant"}
    restored = copy.deepcopy(_note(tmp_path, "Restored exact source.", "restored"))
    meta = restored["content"][0]["_context_capsule"]
    meta.update(retention="source_view", authorship="host")
    meta.pop("written_at", None)
    assert _capsule_metadata(restored)[1]["retention"] == "source_view"
    first = _fold(tmp_path, monkeypatch, ctx, [*_start(), *_long_read("one")], "fold-1", keep_unit_ids=[])
    request = [*first, _facts("round 3")]
    view = [*request, older, restored, *_long_read("two")]
    tail = _fold(tmp_path, monkeypatch, ctx, view, "tail", fold_last_n=1)
    assert tail[:len(view) - 2] == view[:-2] and _notes(tail) == [3, len(request), len(request) + 1, len(request) + 2]
    after = [*tail, _facts("round 5")]
    assert sorted(standing_rows(after)) == [2, *range(4, len(request))]  # the tail's own rows after it do not stand
    full = _fold(tmp_path, monkeypatch, ctx, [*after, *_long_read("three")], "fold-2", keep_unit_ids=[])
    assert full[:len(request) + 1] == [*request, older] and restored not in full
    assert not {"tail", "three"} & _calls(full)


def test_a_source_view_a_fold_restores_after_earlier_rows_that_stand_stays_foldable(tmp_path, monkeypatch):
    """A fold with restore_unit_refs writes the restored source view before its note, after an earlier fold's rows:
    the source view does not stand (inspect lists it eligible), and neither do that fold's own rows; the next full
    fold removes the source view and those rows. Other direction: the earlier fold's rows before it stand and the
    next full fold keeps them."""
    from ouroboros.context_compaction import _capsule_metadata
    from ouroboros.tools.compact_context import standing_rows

    ctx = SimpleNamespace(active_context_mode="low")
    first = _fold(tmp_path, monkeypatch, ctx, [*_start(), *_long_read("one")], "fold-1", keep_unit_ids=[],
                  root=tmp_path)
    stored = ctx._context_view_receipt
    ref = {"checkpoint_ref": stored["restore_checkpoint"], **stored["bodies_removed"][0]["address"]}
    request = [*first, _facts("round 3")]
    second = _fold(tmp_path, monkeypatch, ctx, [*request, *_long_read("two")], "fold-2", keep_unit_ids=[],
                   restore_unit_refs=[ref], root=tmp_path)
    source = len(request)
    assert second[:source] == request and _capsule_metadata(second[source])[1]["retention"] == "source_view"
    view = [*second, _facts("round 5")]
    standing = standing_rows(view)
    assert set(range(4, source)) <= set(standing) and not set(range(source, len(view))) & set(standing)
    record_context_view(ctx, [*view, *_long_read("three")], [])
    units = {unit["unit_id"]: unit for unit in json.loads(_compact_context(ctx, inspect=True))["units"]}
    assert units[_unit_at(view, source).unit_id]["eligible"] and "stands" not in units[_unit_at(view, source).unit_id]
    third = _fold(tmp_path, monkeypatch, ctx, [*view, *_long_read("three")], "fold-3", keep_unit_ids=[], root=tmp_path)
    assert third[:source] == request and second[source] not in third and "fold-2" not in _calls(third)
    # A handed-over account arriving in a fold's own round (a late answer's asker notes) leaves that fold nothing
    # that stands, and the next full fold takes the account and the fold's rows.
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.main_context_authority import LATE_ANSWER_NOTES_NAME
    late = {"role": "user", HOST_CONTEXT_KIND_KEY: LATE_ANSWER_NOTES_NAME, "content": "[Late answer]\nThe asker's notes."}
    arrived = [*first, late, _facts("round 3")]
    assert sorted(standing_rows(arrived)) == [2]
    folded = _fold(tmp_path, monkeypatch, ctx, [*arrived, *_long_read("two")], "fold-4", keep_unit_ids=[], root=tmp_path)
    assert folded[:4] == first[:4] and late not in folded and "fold-1" not in _calls(folded)


def test_a_folds_leftover_rows_after_an_emergency_record_took_its_call_are_not_start_rows(tmp_path, monkeypatch):
    """When an emergency record (a host source view) replaced a fold's own call and result, the receipt and facts
    rows left after it are not start rows: replacing the note takes them. Other direction: the start's own rows
    before the note stay."""
    from ouroboros.tools.compact_context import standing_rows
    from tests._working_notes import _note

    ctx = SimpleNamespace(active_context_mode="low")
    first = _fold(tmp_path, monkeypatch, ctx, [*_start(), *_long_read("one")], "fold-1", keep_unit_ids=[])
    at, = _notes(first)
    record = copy.deepcopy(_note(tmp_path, "Exact source of the fold's call.", "emergency"))
    record["content"][0]["_context_capsule"].update(retention="source_view", authorship="host")
    view = [*first[:at + 1], record, *first[at + 3:], _facts("round 3")]  # its call and result became the record
    leftover = [row for row in view[at + 2:] if str(row.get("content")).startswith(("[Context view receipt]",
                                                                                    "[CONTEXT_FACTS]"))]
    assert len(leftover) == 2
    assert sorted(standing_rows(view)) == [2]
    folded = _fold(tmp_path, monkeypatch, ctx, [*view, *_long_read("two")], "fold-2", keep_unit_ids=[],
                   replace_note_ids=[_unit_at(view, at).unit_id])
    assert folded[:at] == view[:at] and not [row for row in leftover if row in folded]


def test_a_reviewer_style_notice_after_an_own_call_stands_nothing_of_that_fold(tmp_path):
    """A fold's own call followed by a notice that is not the host's receipt row (a reviewer session's fold), or by a
    host receipt row that names no note this request wrote (a transfer that reused a note, a fold made before
    receipts named their note), leaves nothing of that fold standing; the same rows with the host's receipt row
    naming the note stand (the other direction). The writer names a note only when the request wrote it."""
    from ouroboros.context_compaction import _capsule_metadata
    from ouroboros.tools.compact_context import receipt_head, receipt_row, standing_rows
    from tests._working_notes import _note

    note = {**_note(tmp_path, "Note written by reviewer."), "role": "assistant"}
    rows = [*_start(), note, _own_call("reviewer", {"working_note": "Note written by reviewer."}),
            {"role": "tool", "tool_call_id": "reviewer", "content": "Working view requested."}]
    reviewer = [*rows, {"role": "user", "content": "[Review context view]\n{}"}, _facts("round 3")]
    note_id = _capsule_metadata(note)[1]["unit_id"]
    host = [*rows, receipt_row({"status": "applied", "note": note_id}), _facts("round 3")]
    reused = [*rows, receipt_row({"status": "applied"}), _facts("round 3")]
    assert sorted(standing_rows(reviewer)) == sorted(standing_rows(reused)) == [2]
    assert sorted(standing_rows(host)) == [2, *range(4, len(host))]
    receipt = {"status": "applied", "selection_fingerprint": note_id.removeprefix("view:")}
    assert receipt_head(receipt, _start(), rows) == {"status": "applied", "note": note_id}  # this request wrote it
    assert receipt_head(receipt, rows, rows) == {"status": "applied"}  # a transfer that reused the observed note


from tests.test_review_view_integration import harness as _review_harness  # noqa: E402 -- the recorded plan-review fixture

harness = _review_harness


def test_no_fold_changes_a_review_index_before_its_note_and_a_stale_one_after_it_leaves(harness, tmp_path, monkeypatch):
    """At the fold's seam, the review-index refresh obeys the positional rule in both directions: a stale start index,
    a full fold, a newer index appended by a later review, a second full fold and a tail fold (fold_last_n=1) leave
    every row before each fold's note byte-identical; a stale index copy after the tail fold's note leaves."""
    from ouroboros import review_history_view as rv
    from tests.test_review_view_integration import _capture, _three

    ctx, _ = _three(harness)
    ctx.active_context_mode = "low"
    now = next(row for row in _capture(ctx) if rv.REVIEW_CONTEXT_INDEX_KEY in row)
    old = rv._index_message({"decision_rows": []}, "plan", task_id=ctx.task_id)
    assert old != now
    view = [*_source()[:2], old, _facts("round 1"), *_long_read("r0")]
    first = _fold(tmp_path, monkeypatch, ctx, view, "fold-1", keep_unit_ids=[])
    at = _notes(first)[0]
    assert first[:at] == view[:at] and old in first
    view = [*first, _facts("round 3"), *_long_read("r1"), now, *_long_read("r2")]
    second = _fold(tmp_path, monkeypatch, ctx, view, "fold-2", keep_unit_ids=[])
    at = _notes(second)[-1]
    assert second[:at] == view[:at] and old in second
    late = {**copy.deepcopy(old), "content": old["content"]}
    view = [*second, _facts("round 5"), *_long_read("r3"), *_long_read("r4"), late]
    tail = _fold(tmp_path, monkeypatch, ctx, view, "tail", fold_last_n=1)
    at = _notes(tail)[-1]
    assert tail[:at] == view[:at] and at == len(view) - 3
    assert sum(row == old for row in tail) == 1 and tail[2] == old  # the copy after the note left, the start's stays


def test_an_inspection_names_the_note_and_selectors_it_did_not_apply(tmp_path, monkeypatch):
    """Both directions: an inspect call that also carries a note and selectors returns the inventory and names each of
    them as not applied; a plain inspect names nothing."""
    messages = [*_source()[:2], *_read("r0"), *_read("r1")]
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, messages, [])
    plain = json.loads(_compact_context(ctx, inspect=True))
    assert "not_applied" not in plain and plain["units"]
    unit = plain["units"][0]
    asked = dict(working_note="What I learned.", keep_unit_ids=[unit["unit_id"]], view_address=["F2:row:1"],
                 replace_note_ids=["note-1"], schema_names=["read_file"], fold_last_n=1,
                 restore_unit_refs=[{"checkpoint_ref": "c", "unit_id": unit["unit_id"], "raw_sha256": unit["raw_sha256"]}])
    seen = json.loads(_compact_context(ctx, inspect=True, **asked))
    assert seen["units"] == plain["units"] and getattr(ctx, "_pending_compaction", None) is None
    assert all(name in seen["not_applied"] for name in asked)
    assert "expected_view_revision" not in seen["not_applied"]
    pinned = json.loads(_compact_context(ctx, inspect=True, expected_view_revision="a-revision-it-does-not-pin"))
    assert "expected_view_revision" in pinned["not_applied"] and pinned["units"] == plain["units"]


def test_an_overlong_page_names_a_next_page_only_when_there_is_one(tmp_path, monkeypatch):
    """A page over the tool's limit says so on any page, and names next_offset only when it returns one."""
    from ouroboros import tool_capabilities

    monkeypatch.setattr(tool_capabilities, "tool_result_limit", lambda _name: 6000)
    schemas = [{"type": "function", "function": {"name": f"a_tool_with_a_long_descriptive_name_number_{n:04d}",
                                                  "description": "Reads one thing.", "parameters": {"type": "object"}}}
               for n in range(300)]
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, [*_source()[:2], *_read("r0")], schemas)
    text = _compact_context(ctx, inspect=True)
    only = json.loads(text)
    assert len(text) > 6000 and "next_offset" not in only and only["limitation"]
    assert "next_offset" not in only["limitation"]
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, [*_source()[:2], *(row for index in range(20) for row in _read(f"r{index}"))], schemas)
    first = json.loads(_compact_context(ctx, inspect=True))
    assert "next_offset" in first and "next_offset" in first["limitation"]
    monkeypatch.setattr(tool_capabilities, "tool_result_limit", lambda _name: 200)  # one unit outgrows a later page
    later_text = _compact_context(ctx, inspect=True, offset=1)
    later = json.loads(later_text)
    assert len(later_text) > 200 and later["limitation"] and ("next_offset" in later) is ("next_offset" in later["limitation"])
    # Its reason is true of the page it describes (Astra REV2 4.4): at 300 characters the later page's one unit is
    # shorter than a page and the page repeats other fields; past the end there is no unit to blame.
    monkeypatch.setattr(tool_capabilities, "tool_result_limit", lambda _name: 300)
    later = json.loads(_compact_context(ctx, inspect=True, offset=1))
    assert len(later["units"]) == 1 and len(json.dumps(later["units"][0], ensure_ascii=False)) < 300
    assert {"view_revision", "units", "offset"} <= set(later) and "next_offset" in later
    past = json.loads(_compact_context(ctx, inspect=True, offset=10_000))
    assert past["units"] == [] and "next_offset" not in past
    for page in (first, later, past):
        assert "first unit alone" not in page["limitation"] and "only units" not in page["limitation"], page["limitation"]
        assert ("one unit" in page["limitation"]) is bool(page["units"]), page["limitation"]


@pytest.mark.parametrize("limit", [15_000, 6_000])
def test_page_one_names_what_overflowed_it_at_the_stock_and_a_reduced_limit(tmp_path, monkeypatch, limit):
    """Both directions (Astra REV3 4.1): when page one runs over because of a field only it carries (a large schema
    inventory), its limitation names that field with its size and gives what the fields every page carries and its
    one unit take; at the shipped limit and at a reduced one. A page that fits carries no limitation, and a later
    page, which carries none of those fields, keeps describing its own fields and unit."""
    from ouroboros import tool_capabilities

    monkeypatch.setattr(tool_capabilities, "tool_result_limit", lambda _name: limit)
    schemas = [{"type": "function", "function": {"name": f"a_tool_with_a_long_descriptive_name_number_{n:04d}",
                                                  "description": "Reads one thing.", "parameters": {"type": "object"}}}
               for n in range(450)]
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, [*_source()[:2], *(row for index in range(20) for row in _read(f"r{index}"))], schemas)
    text = _compact_context(ctx, inspect=True)
    first = json.loads(text)
    told = first["limitation"]
    names = len(json.dumps({"schema_names": first["schema_names"]}, ensure_ascii=False, separators=(",", ":"))) - 2
    assert f"schema_names {names:,}" in told and "the fields only page one carries take" in told, told
    once, rest = (int(n.replace(",", "")) for n in re.findall(r"takes? ([\d,]+)", told))
    page = len(text) - len(json.dumps({"limitation": told}, ensure_ascii=False, separators=(",", ":"))) + 1
    assert once + rest == page and rest < limit and once > page - limit  # the named fields are what overflowed
    assert "Continue at next_offset" in told and "next_offset" in first
    later = json.loads(_compact_context(ctx, inspect=True, offset=first["next_offset"]))
    assert "limitation" not in later and later["units"]
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, [*_source()[:2], *_read("r0")], schemas[:5])  # a page that fits names nothing
    assert "limitation" not in json.loads(_compact_context(ctx, inspect=True))
    monkeypatch.setattr(tool_capabilities, "tool_result_limit", lambda _name: 300)
    record_context_view(ctx, [*_source()[:2], *(row for index in range(5) for row in _read(f"r{index}"))], schemas[:5])
    small = json.loads(_compact_context(ctx, inspect=True, offset=1))
    assert "only page one" not in small["limitation"] and "one unit" in small["limitation"]


def test_an_inspection_page_stays_within_its_result_limit_or_says_what_it_could_not_show(tmp_path, monkeypatch):
    """A view whose shared diagnostics are large (many tool schemas): page one stays within the tool's result limit or
    names what it could not show and how to read it, and next_offset continues on the same observed revision."""
    from ouroboros import tool_capabilities

    monkeypatch.setattr(tool_capabilities, "tool_result_limit", lambda _name: 6000)
    schemas = [{"type": "function", "function": {"name": f"a_tool_with_a_long_descriptive_name_number_{n:04d}",
                                                  "description": "Reads one thing.", "parameters": {"type": "object"}}}
               for n in range(300)]
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, [*_source()[:2], *(row for index in range(20) for row in _read(f"r{index}"))], schemas)
    text = _compact_context(ctx, inspect=True)
    first = json.loads(text)
    assert len(text) <= 6000 or first.get("limitation")
    following = json.loads(_compact_context(ctx, inspect=True, offset=first["next_offset"]))
    assert following["view_revision"] == first["view_revision"] and following["units"]


def _review_row(text, family="plan"):
    import hashlib
    return {"role": "user", "content": text, "_review_context_index": {
        "family": family, "sha256": "a" * 64, "repo_root": "/fictional/repo",
        "visible_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}}


def _origin_schemas():
    return [{"type": "function", "function": {"name": "read_file", "description": "Reads one file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]


def test_inspect_origin_totals_name_review_decisions_assignment_and_schemas(tmp_path):
    from ouroboros.context_measurement import estimate_context_prompt_tokens, tool_schema_tokens
    ctx = SimpleNamespace(active_context_mode="low", accumulated_usage={})
    messages = [{"role": "system", "content": [{"type": "text", "text": "## My story\nidentity"}]},
                {"role": "user", "content": "Owner assignment"},
                _review_row("Current review decisions " * 50),
                {"role": "assistant", "tool_calls": [{"id": "read", "function": {"name": "read_file", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "read", "content": "evidence " * 100}]
    schemas = _origin_schemas()
    record_context_view(ctx, messages, schemas)
    seen = json.loads(_compact_context(ctx, inspect=True))
    kinds = {kind: (tokens, rows) for kind, tokens, rows in seen["origin_totals"]["kinds"]}
    assert kinds["review decisions"][1] == 1  # #4470: the resident decision rows, invisible to the unit page
    assert 0 < kinds["review decisions"][0] < estimate_context_prompt_tokens([messages[2]])
    assert kinds["assignment"][1] == 1 and 0 < kinds["assignment"][0] < estimate_context_prompt_tokens([messages[1]])
    assert kinds["tool schemas"][0] == tool_schema_tokens(schemas)
    assert seen["origin_totals"]["total"] == sum(tokens for tokens, _rows in kinds.values()) == (
        estimate_context_prompt_tokens(messages, schemas))
    assert "review decisions" not in seen["inventory"]["by_kind"]  # the unit page keeps its own vocabulary and prices
    assert "system block (origin unrecorded)" in kinds  # this fixture has no witness


def test_inspect_later_pages_read_the_pinned_capture_not_the_histories(tmp_path, monkeypatch):
    import ouroboros.review_history_view as history
    from ouroboros.review_history_view import _sha, body_binding, resolve_observed_review_notes
    ctx = SimpleNamespace(active_context_mode="low", accumulated_usage={}, task_id="view-task",
                          drive_root=tmp_path, budget_drive_root=tmp_path, repo_dir=None)
    messages = [{"role": "system", "content": "core"}, {"role": "user", "content": "Owner assignment"},
                {"role": "assistant", "tool_calls": [{"id": "read", "function": {"name": "read_file", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "read", "content": "evidence " * 100},
                {"role": "assistant", "content": "My own reply."}]
    calls = {"notes": 0, "transfers": 0}
    monkeypatch.setattr(history, "review_note_options",
                        lambda _ctx: (calls.update(notes=calls["notes"] + 1)
                                      or {"preserved_fields": [], "entries": [], "rule": "fictional"}))
    monkeypatch.setattr(history, "attachment_transfer_options",
                        lambda _ctx: (calls.update(transfers=calls["transfers"] + 1)
                                      or {"operative_spec_sha256": "0" * 64, "decision_ids": ["d1"],
                                          "sources": [], "rule": "fictional"}))
    record_context_view(ctx, messages, [])
    first = json.loads(_compact_context(ctx, inspect=True))
    assert calls == {"notes": 1, "transfers": 1}
    assert first["review_decisions"]["rule"] == "fictional"  # the old page-one displays stay
    assert first["review_attachment_transfer"]["decision_ids"] == ["d1"]
    second = json.loads(_compact_context(ctx, inspect=True, offset=1))
    assert calls == {"notes": 1, "transfers": 1}  # a later page re-reads no review history
    assert "origin_totals" not in second and "review_decisions" not in second
    assert second["offset"] == 1 and second["units"] and "view_revision" in second
    observed = ctx._last_context_observation
    binding = body_binding({"kind": "legacy_wave", "root": "r", "path": "p", "size": 1, "sha256": "0" * 64},
                           "decision:plan_finding", {"id": "d1"})
    observed["review_decisions"] = {"preserved_fields": [], "entries": [{"bound_decision": binding,
        "decision_ref": "decision:" + _sha(binding), "groupable": False, "reason": "not_selected"}], "rule": "pinned"}
    again = json.loads(_compact_context(ctx, inspect=True))
    assert calls["notes"] == 1  # page one shows the observation's pinned capture, not a fresh menu
    assert again["review_decisions"]["entries"][0]["bound_decision"] == binding
    resolved = resolve_observed_review_notes(
        [{"bound_decision": "decision:" + _sha(binding), "remark": "m", "reason": "r"}], observed)
    assert resolved[0]["bound_decision"] == binding  # every selector stays addressable from the capture


@pytest.mark.parametrize("split_engine", [False, True])
@pytest.mark.parametrize("declared", [False, True], ids=["room", "declared"])
def test_inspect_system_origins_follow_build_not_room_text(tmp_path, split_engine, declared):
    from ouroboros.context_fit import ContextCore, ContextFitProjection, _governance_blocks
    from ouroboros.llm_messages import HOST_CONTEXT_NOTICE_BEFORE_TASK, project_declared_system_prefix, project_wire_messages
    from ouroboros.section_floor import HostSection, capture_system_projection, projection_fields

    quote = "An earlier message contains this quotation:\n## My story\nA remark from the room."
    room = "" if declared else quote
    story = "" if declared else "## My story\nGenuine story"
    core = ContextCore(base_prompt="Guide", bible_md="Constitution", body_map="Map",
                       development_md="Development handbook", development_required=True, delegated_focus=declared,
                       semi_stable_text="Shared rules" if declared else "Identity",
                       semi_stable_sections=() if declared else (HostSection("identity", "Identity"),),
                       dynamic_text="Declared input receipt\nRuntime" if declared else "Runtime",
                       user_content_json=json.dumps("Go"))
    blocks, facts = capture_system_projection(core, _governance_blocks(None, core, mode="low"),
        story, room, "low", {}, (), True, shown=None, facts={})
    assert blocks[-1]["text"] == (core.dynamic_text if declared else room + "\n\nRuntime")
    projection = ContextFitProjection("low", json.dumps(blocks), 0, 0, 1.0, **projection_fields(blocks, facts))
    rows = [projection.system_message(), {"role": "user", "content": "Go"}, {"role": "assistant", "content": quote}]
    route = {}
    prepared = project_wire_messages(project_declared_system_prefix(route, rows) if split_engine else rows)
    assert "producer_kind" not in json.dumps(prepared)
    if split_engine:  # Claudexor's own request shaper moves the changing block to a separate notice
        assert route["wire_layout"] == {"system_prefix_split": True, "moved_blocks": 1}
        leading = 3 if declared else 4  # with my story, B goes as its shared head and the story: two items
        assert [row["role"] for row in prepared] == ["system"] * leading + ["user", "user", "assistant"]
        notice = str(prepared[leading]["content"])
        assert HOST_CONTEXT_NOTICE_BEFORE_TASK in notice and (quote in notice) is (not declared)
        assert core.dynamic_text in notice
    else:
        assert [block["text"] for block in prepared[0]["content"]] == [block["text"] for block in blocks]
    ctx = SimpleNamespace(active_context_mode="low", context_fit_plan=SimpleNamespace(projection=lambda _: projection))
    record_context_view(ctx, rows, [])  # just as Main, record canonical rows, not the provider's split copy
    ctx.context_fit_plan = None  # no read of a later plan can give a pinned observation its origins
    page = json.loads(_compact_context(ctx, inspect=True))
    totals = page["origin_totals"]
    kinds = {kind: (tokens, count) for kind, tokens, count in totals["kinds"]}
    from ouroboros.context_measurement import estimate_context_prompt_tokens

    expected = ("core and body map", "development book", "shared context" if declared else "my story and identity",
                "changing system context")
    visible = project_wire_messages(rows)  # inspect observed the canonical request, not the split copy
    assert len(visible[0]["content"]) == len(expected)
    for kind, block in zip(expected, visible[0]["content"]):
        chars = len(json.dumps(block, ensure_ascii=False, separators=(",", ":")))
        tokens, count = kinds[kind]
        assert count == 1 and chars // 4 <= tokens <= (chars + 3) // 4  # rounding a share of one envelope
    assert totals["total"] == estimate_context_prompt_tokens(rows, []) == sum(tokens for tokens, _ in kinds.values())
    frame, owners = kinds["request framing and unattributed projection"]
    assert frame > 0 and owners == 0 and "system block (origin unrecorded)" not in kinds
    reply = next(unit for unit in page["units"] if unit["kind"] == "assistant")
    assert reply["tokens"] == estimate_context_prompt_tokens([rows[-1]]) > kinds["my replies"][0]


def test_origin_totals_count_each_system_row_once_whatever_its_blocks(tmp_path):
    """The walk the facts row and page one's origin totals share counts transcript rows, not blocks:
    a system row split over several blocks is one row of each kind its blocks name, and the tool
    schemas are one part with no rows (#4470)."""
    from ouroboros.context_measurement import tool_schema_tokens

    ctx = SimpleNamespace(active_context_mode="low", accumulated_usage={})
    messages = [{"role": "system", "content": [{"type": "text", "text": "## My story\none"},
                                                {"type": "text", "text": "## This room\ntwo"}]},
                {"role": "user", "content": "Owner assignment"},
                {"role": "system", "content": [{"type": "text", "text": "plain one"},
                                                {"type": "text", "text": "plain two"}]},
                {"role": "assistant", "content": "My own reply."}]
    schemas = _origin_schemas()
    record_context_view(ctx, messages, schemas)
    seen = json.loads(_compact_context(ctx, inspect=True))
    kinds = {kind: (tokens, rows) for kind, tokens, rows in seen["origin_totals"]["kinds"]}
    assert kinds["system block (origin unrecorded)"][1] == 2  # two rows over four blocks, not a title parser
    assert "my story and identity" not in kinds and "core and body map" not in kinds
    assert kinds["tool schemas"] == (tool_schema_tokens(schemas), 0)  # one part, no rows
    assert seen["origin_totals"]["total"] == sum(tokens for tokens, _rows in kinds.values())


def test_page_two_of_a_new_observation_builds_no_menu_and_counts_no_totals(tmp_path, monkeypatch):
    """The menu and the totals are page one's price: call one inspects at offset 0, the next round's
    send (a fresh record_context_view) is paged at offset>0 with zero builder calls (#4470)."""
    import ouroboros.tools.compact_context as cc
    import ouroboros.review_history_view as history

    calls = {"notes": 0, "transfers": 0, "totals": 0}
    monkeypatch.setattr(history, "review_note_options",
                        lambda _ctx: calls.update(notes=calls["notes"] + 1)
                                      or {"entries": [], "rule": "fictional"})
    monkeypatch.setattr(history, "attachment_transfer_options",
                        lambda _ctx: calls.update(transfers=calls["transfers"] + 1)
                                      or {"decision_ids": [], "rule": "fictional"})
    real_totals = cc._origin_totals
    monkeypatch.setattr(cc, "_origin_totals",
                        lambda observed, units: calls.update(totals=calls["totals"] + 1) or real_totals(observed, units))
    ctx = SimpleNamespace(active_context_mode="low", accumulated_usage={}, task_id="view-task",
                          drive_root=tmp_path, budget_drive_root=tmp_path, repo_dir=None)
    messages = [{"role": "system", "content": "core"}, {"role": "user", "content": "Owner assignment"},
                {"role": "assistant", "content": "My own reply."}]
    record_context_view(ctx, messages, [])
    first = json.loads(_compact_context(ctx, inspect=True))
    assert calls == {"notes": 1, "transfers": 1, "totals": 1}
    assert "origin_totals" in first and "review_decisions" in first
    record_context_view(ctx, [*messages, {"role": "user", "content": "The owner wrote again"}], [])
    second = json.loads(_compact_context(ctx, inspect=True, offset=1))
    assert calls == {"notes": 1, "transfers": 1, "totals": 1}  # the new observation's later page builds nothing
    assert second["view_revision"] != first["view_revision"]
    assert "origin_totals" not in second and "review_decisions" not in second and second["units"]


def test_big_review_menu_is_bounded_and_every_entry_stays_addressable(tmp_path, monkeypatch):
    """A consumer only needs page one's reader, including for decisions absent from its preview."""
    import ouroboros.review_history_view as history
    from ouroboros.review_history_view import _sha, resolve_observed_review_notes
    from ouroboros.tools.tool_context import ToolContext

    def entry(n):
        binding = {"kind": "review_history_body", "root": "/fictional/repo", "path": f"r{n}.json",
                   "field": "findings", "content_sha256": f"{n:064d}"[:64],
                   "source_ref": {"path": f"r{n}.json", "size": 10, "sha256": "a" * 64}}
        return {"bound_decision": binding, "decision_ref": "decision:" + _sha(binding),
                "decision_kind": "change_finding" if n % 2 else "plan_objection",
                "groupable": False, "representation": "full",
                "history_role": "current" if n % 3 == 0 else ("historical" if n % 3 == 1 else "open"),
                "status": {"verdict": "x"}, "note": {"text": f"Проверка №{n} 🗂️\x85a\u2028b\u2029c"},
                "reason": "not_selected" if n % 2 else "selected",
                "source": {"path": f"r{n}.json", "sha256": "a" * 64}}

    entries = [entry(n) for n in range(122)]
    fields = [f"history.{n}." + "a" * 2048 for n in range(8)]
    decisions = {"preserved_fields": fields, "entries": entries, "rule": "fictional"}
    monkeypatch.setattr(history, "review_note_options", lambda _ctx: decisions)
    monkeypatch.setattr(history, "attachment_transfer_options", lambda _ctx: {})
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, budget_drive_root=str(tmp_path),
                      task_id="view-task", active_context_mode="low")
    messages = [{"role": "system", "content": "core"}, {"role": "user", "content": "Owner assignment"},
                {"role": "assistant", "content": "My own reply."}]
    record_context_view(ctx, messages, [])
    first = json.loads(_compact_context(ctx, inspect=True))
    menu = first["review_decisions"]
    assert menu["counts"]["total"] == 122
    assert menu["counts"]["by_decision_kind"] == {"change_finding": 61, "plan_objection": 61}
    assert menu["counts"]["by_reason"] == {"not_selected": 61, "selected": 61}
    assert menu["counts"]["by_history_role"] == {"current": 41, "historical": 41, "open": 40}
    assert "preserved_fields" not in menu and "preserved field names are listed in the source (8 in total)" in menu["rule"]
    assert 0 < len(menu["entries"]) < 101
    assert menu["remaining_entries"] == 122 - len(menu["entries"])
    assert all("bound_decision" not in e and "status" not in e and e["decision_ref"] for e in menu["entries"])
    assert menu["source_status"] == "retained" and menu["source"]["read"]["tool"] == "read_file"
    assert "page" not in menu
    captured = read_menu_json(ctx, menu["source"], multipage=True)
    assert captured == decisions
    found = captured["entries"]
    assert getattr(ctx, "_pending_compaction", None) is None
    resolved = resolve_observed_review_notes(
        [{"bound_decision": found[-1]["decision_ref"], "remark": "m", "reason": "r"}],
        ctx._last_context_observation)
    assert resolved[0]["bound_decision"] == entries[-1]["bound_decision"]  # the full last element, by its old selector

    small_options = {"entries": [entry(0)], "rule": "fictional", "preserved_fields": ["rule"]}
    monkeypatch.setattr(history, "review_note_options", lambda _ctx: small_options)
    ctx2 = SimpleNamespace(active_context_mode="low", accumulated_usage={}, task_id="view-task",
                           drive_root=tmp_path, budget_drive_root=tmp_path, repo_dir=None)
    record_context_view(ctx2, messages, [])
    small = json.loads(_compact_context(ctx2, inspect=True))["review_decisions"]
    assert small == small_options


@pytest.mark.parametrize("source_status", ["reader_unavailable", "unavailable", "retained"])
def test_large_review_menu_selects_a_middle_decision_from_the_delivered_rows(tmp_path, monkeypatch, source_status):
    from ouroboros import artifacts, review_history_view, review_ledger
    from ouroboros.context_measurement import estimate_context_prompt_tokens
    from ouroboros.loop_tool_execution import process_tool_results
    from ouroboros.tool_capabilities import tool_result_limit
    from ouroboros.tools.tool_context import ToolContext
    from tests._tool_result_delivery_shared import measured_fit
    from ouroboros.context import _task_authority_projection
    from ouroboros.loop_round_limits import _run_authored_context_view

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path / "data", task_id="view-task", active_context_mode="low")
    if source_status == "reader_unavailable":
        ctx.task_contract = {"disabled_tools": ["read_file"]}
    contract = copy.deepcopy(ctx.task_contract)
    store = artifacts.store_actor_source_bytes
    menu_writes = []

    def write(*args, **kwargs):
        if kwargs.get("source_id") == "review-menu":
            menu_writes.append(kwargs["source_id"])
            if source_status == "unavailable":
                raise OSError("synthetic menu write failure")
        return store(*args, **kwargs)

    monkeypatch.setattr(artifacts, "store_actor_source_bytes", write)
    finding = {"item": "export", "verdict": "FAIL", "severity": "critical", "reason": "The export loses its return code."}
    passed = {"change": {"status": "responded", "verdict": "PASS", "coverage": "n/a"},
              "coupling": {"status": "responded", "verdict": "PASS", "coverage": "complete"}}
    middle = {"change": {"status": "responded", "verdict": "FAIL", "findings": [finding], "critical": 1},
              "coupling": {"status": "unanswered", "error": "Export dependencies are unverified.",
                           "test_evidence": "The export log is incomplete."}}
    seats, plans = [], []
    brief = "Review the export and its dependencies."
    brief_sha = hashlib.sha256(brief.encode()).hexdigest()
    for i in range(61):
        slot = f"seat-{i:02d}"
        answers = middle if i == 30 else passed
        plans.append({"slot_id": slot, "model": "fixture", "route": "api_chat", "retrieves": True,
                      "parts": ["change", "coupling"], "brief_sha": brief_sha})
        seats.append({"slot_id": slot, "model_id": "fixture", "status": "responded",
                      "parts": ["change", "coupling"], "answers": answers, "raw_text": json.dumps(answers)})
    facts = {"task_id": ctx.task_id, "root_task_id": ctx.task_id, "repo_dir": str(ctx.repo_dir),
             "binding": {"tree_sha": "a" * 40, "parents": ["b" * 40], "diff_sha256": "c" * 64},
             "review_wave_id": "wave-1", "enforcement": "advisory", "triad_raw": seats,
             "structured": {"rows": plans, "brief_texts": {brief_sha: brief}}}
    record = review_ledger.build_commit_gate_record(facts, drive_root=ctx.drive_root)
    canonical = review_ledger.write_record(ctx.drive_root, record)
    runtime = _task_authority_projection(ctx, {"id": ctx.task_id})
    prefix, tail = review_history_view.capture_review_history_messages(
        runtime, task_id=ctx.task_id, drive_root=ctx.drive_root)
    messages = [{"role": "system", "content": json.dumps(prefix)},
                {"role": "user", "content": "Review the export."}, *tail]
    inspect = {"inspect": True, "offset": 0}
    baseline = estimate_context_prompt_tokens([*messages, _own_call("inspect", inspect)], [])
    fit = measured_fit(window=baseline + 8_000, target=baseline + 1_200, reserve=512)
    frame = _context(ctx.drive_root, ctx, [], monkeypatch, fit=fit)

    def submit(call_id, args):
        assert ctx.active_context_mode == "low" and ctx.task_contract == contract
        ctx.messages = messages
        record_context_view(ctx, messages, [])
        result = _compact_context(ctx, **args)
        messages.append(_own_call(call_id, args))
        execution = {"fn_name": "compact_context", "tool_call_id": call_id, "is_error": False, "result": result,
                     "tool_args": args, "args_for_log": args, "trace_ref": {}}
        trace = {"tool_calls": []}
        process_tool_results([execution], messages, trace, lambda _: None, frame.tools,
                             fit_candidate=fit, tool_schemas=[])
        return result, trace

    result, trace = submit("inspect", inspect)
    assert len(result) <= tool_result_limit("compact_context")
    assert estimate_context_prompt_tokens(messages, []) + 512 <= baseline + 8_000
    assert not trace["tool_calls"][-1].get("result_partial")
    delivered = next(m["content"] for m in messages if m.get("tool_call_id") == "inspect")
    assert delivered == result
    menu = json.loads(delivered)["review_decisions"]
    assert menu["source_status"] == source_status and "page" not in menu
    assert menu_writes == ([] if source_status == "reader_unavailable" else ["review-menu"])
    assert 0 < len(menu["entries"]) < menu["counts"]["total"] == 122
    assert menu["remaining_entries"] == 122 - len(menu["entries"])
    assert "preserved_fields" not in menu and "preserved field" in menu["rule"]
    if source_status == "retained":
        exact = read_menu_json(ctx, menu["source"], multipage=True)
        assert exact == review_history_view.review_note_options(ctx)
        assert any(field["path"][-1] == "test_evidence" for field in exact["preserved_fields"])
        assert review_ledger.load_record(ctx.drive_root, record.record_id) == canonical
        return
    assert "source" not in menu and "[Current review decisions]" in menu["rule"]
    assert "preserved field names are omitted here" in menu["rule"]

    def visible_indexes(transcript):
        return [json.loads(row["content"].split("\n", 1)[1])["current"] for row in transcript
                if review_history_view.REVIEW_CONTEXT_INDEX_KEY in row]

    (current,) = [part for part in visible_indexes(messages) if part.get("review_record")]
    rows = current["decision_rows"]
    (failed,) = [row for row in rows if row["status"]["recorded_verdict"] == "FAIL"]
    (unanswered,) = [row for row in rows if row["status"]["response_status"] == "unanswered"]
    assert len(rows) // 3 < rows.index(failed) < 2 * len(rows) // 3
    ref = failed["decision_ref"]
    assert ref not in {entry["decision_ref"] for entry in menu["entries"]}
    remark, reason = "Fix the export.", "Preserve the return code."
    assert ref != unanswered["decision_ref"]
    annotation = {
        "working_note": "I will fix the export and check its dependencies.", "keep_unit_ids": [],
        "review_notes": [
            {"bound_decision": ref, "remark": remark, "reason": reason},
            {"bound_decisions": [ref, unanswered["decision_ref"]], "remark": "Group exports.", "reason": "Related checks."},
        ],
    }
    response, _ = submit("annotate", annotation)
    assert "requested" in response, response
    after = _run_authored_context_view(messages, frame, ctx._pending_compaction, None)
    assert ctx.active_context_mode == "low" and ctx.task_contract == contract
    receipt = ctx._context_view_receipt
    assert receipt["status"] == "applied", receipt
    (note,) = receipt["review_notes"]["applied"]
    assert any(gap["reason"] == "current_or_unresolved_decision_stays_explicit"
               for gap in receipt["review_notes"]["unshortened"])
    latest = next(part for part in reversed(visible_indexes(after))
                  if part.get("review_record") == current["review_record"])
    assert latest["review_record"]["aggregate"] == canonical["verdict"]["aggregate"] == "FAIL"
    by_ref = {row["decision_ref"]: row for row in latest["decision_rows"]}
    shown = by_ref[ref]
    assert (shown["remark"], shown["reason"]) == (remark, reason)
    assert shown["authored_view"]["authorship"] == "actor"
    assert shown["authored_view"]["bound_decision"] == note["bound_decision"]
    assert shown["status"] == failed["status"] and shown["history_role"] == failed["history_role"] == "current"
    still_open = by_ref[unanswered["decision_ref"]]
    assert still_open["history_role"] == "open" and "authored_view" not in still_open
    assert still_open["status"] == unanswered["status"] and still_open["reason"] == unanswered["reason"]
    assert review_ledger.load_record(ctx.drive_root, latest["review_record"]["review_record_id"]) == canonical


@pytest.mark.parametrize("case", ["bound_usage", "physical", "different_route", "unknown_effort", "unbound",
                                 "unknown_openai_api", "unknown_compatible_layout"])
def test_origin_totals_basis_names_raw_estimate_or_measured_density(tmp_path, monkeypatch, case):
    """The actual ToolContext's usable attempt supplies a witness, or the estimator names the gap."""
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from ouroboros.tools.tool_context import ToolContext
    from ouroboros.usage_accounting import PhysicalAttemptCapture

    messages = [{"role": "system", "content": "core"}, {"role": "user", "content": "Owner assignment"},
                {"role": "assistant", "content": "My own reply."}]
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, active_context_mode="low")
    ctx._accumulated_usage = {
        "_last_llm_call_meta": {"round_id": "r7", "usable_solve_response": True},
        "_context_route_fp": "other-route" if case in {"physical", "different_route"} else "current-route",
        "_context_measurement_basis": "fresh_route_usage", "_context_measurement_density": 1.4,
    }
    physical = PhysicalAttemptContext(
        profile="owner_low", rendered_mode="low", measurement_basis="fresh_route_usage", route_fp="current-route",
        round_id="r7", target_total_tokens=100000, capacity_total_tokens=120000, context_target_miss=False,
        automatic_pass_used=False, measurement_density=1.2 if case == "physical" else None,
    )
    provider = {"unknown_openai_api": "openai", "unknown_compatible_layout": "openai-compatible"}.get(case, "anthropic")
    capture = PhysicalAttemptCapture(
        attempt_id="a7", model="fictional", provider=provider, state="settled",
        candidate_measurement_kind="opaque", physical_context=physical,
        effort=None if case == "unknown_effort" else {"requested": "high"},
    )
    record_context_view(ctx, messages, _origin_schemas(), physical_capture=None if case == "unbound" else capture)
    ctx._accumulated_usage["_context_measurement_density"] = 9.9  # later read cannot relabel a pinned observation
    from math import ceil
    from ouroboros import context_compaction

    unit_walks, original = [], context_compaction.context_units

    def measure(*args, **kwargs):
        unit_walks.append(kwargs.get("measurement_density", 1.0))
        return original(*args, **kwargs)

    monkeypatch.setattr(context_compaction, "context_units", measure)
    page = json.loads(_compact_context(ctx, inspect=True))
    totals = page["origin_totals"]
    expected_density = {"bound_usage": 1.4, "physical": 1.2}.get(case)
    assert totals["estimator"]["density"] == expected_density
    assert unit_walks == [1.0]  # one raw unit walk powers both views
    reply_tokens = next(tokens for kind, tokens, _ in totals["kinds"] if kind == "my replies")
    raw_tokens = next(unit["tokens"] for unit in page["units"] if unit["kind"] == "assistant")
    from ouroboros.context_measurement import estimate_context_prompt_tokens

    assert raw_tokens == estimate_context_prompt_tokens([messages[-1]])  # independent unit/reclaim cost
    assert 0 < reply_tokens < ceil(raw_tokens * (expected_density or 1.0))
    assert totals["total"] == ceil(estimate_context_prompt_tokens(messages, _origin_schemas()) * (expected_density or 1.0))
    if expected_density:
        assert f"calibrated estimate (fresh_route_usage, density {expected_density})" in totals["basis"]
    else:
        assert "raw estimate, no bound calibration" in totals["basis"]
    if case in {"unbound", "unknown_effort", "unknown_openai_api"}:
        assert "generic schema estimate" in totals["basis"]
    elif case == "unknown_compatible_layout":
        assert "endpoint system layout unknown; generic message shape" in totals["basis"]
    else:
        assert "schema estimate uses provider anthropic, requested effort high" in totals["basis"]


@pytest.mark.parametrize("surface", ["chat.completions", "responses", None], ids=["chat", "responses", "legacy"])
def test_origin_totals_keep_the_attempt_api_surface_after_plan_change(tmp_path, surface):
    from contextvars import Context
    from dataclasses import replace
    from tests._context_fit_fixtures import _plan

    from ouroboros import usage_accounting as ua
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.context_measurement import estimate_context_prompt_tokens, tool_schema_tokens
    from ouroboros.llm_attempt import _attempt_request
    from ouroboros.openai_chat_custom import project_function_tools_to_openai_custom
    from ouroboros.openai_responses import responses_payload
    from ouroboros.owner_wait import continuation_state, restore_continuation_state, store_continuation_source
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    messages = [{"role": "user", "content": "Read the sample."}]
    schemas = _origin_schemas()
    chat, responses, effort = "chat.completions", "responses", "high"
    prices = {api: tool_schema_tokens(schemas, provider="openai", reasoning_effort=effort, api_surface=api)
              for api in (chat, responses)}
    generic = tool_schema_tokens(schemas)
    assert prices[chat] > prices[responses] == generic  # Chat's custom declaration includes the grammar.
    target = {"provider": "openai", "base_url": "https://api.openai.com/v1", "api_surface": surface or chat,
              "resolved_model": "fixture-model", "requested_reasoning_effort": effort}
    if surface is not None:
        target["api_key"] = "synthetic-key-only"  # selects the receipt binding; no SDK/client/send is used
    if surface == responses:
        payload = responses_payload(target, messages, effort=effort, max_tokens=256, tool_choice="auto",
                                    temperature=None, tools=schemas, response_format=None, cache_identity="", stream=False)
    else:
        payload = {"model": target["resolved_model"], "messages": messages, "reasoning_effort": effort,
                   "tools": project_function_tools_to_openai_custom(schemas).wire_tools()}
    physical = PhysicalAttemptContext(
        profile="owner_low", rendered_mode="low", measurement_basis="cold_estimate", route_fp="fixture-route",
        round_id="fixture-round", target_total_tokens=100000, capacity_total_tokens=120000,
        context_target_miss=False, automatic_pass_used=False,
    )
    with ua.bind_physical_attempt_context(physical):
        request = _attempt_request(target, payload, source="test")
    reservation = ua.AttemptReservation("fixture-attempt", tmp_path, request.model, request.provider, None)
    capture = Context().run(ua._record_attempt_capture, reservation, request, "settled")
    assert capture.api_surface == (surface or "")

    ctx = SimpleNamespace(task_id="schema-view", drive_root=tmp_path, budget_drive_root=tmp_path, repo_dir=None,
                          active_context_mode="low",
                          context_fit_plan=SimpleNamespace(provider="anthropic", route_api_surface="messages"))
    record_context_view(ctx, messages, schemas, physical_capture=capture)
    state = continuation_state(ctx, messages, {}, {}, 1, schemas, set())
    if surface is None:
        state["context_observations"]["_last_context_observation"]["origin_estimator"].pop("api_surface", None)
    ref = store_continuation_source(ctx, state, "schema-surface")
    saved = json.loads(read_actor_source_bytes(tmp_path, ctx.task_id, ref))
    resumed = SimpleNamespace(task_id=ctx.task_id, drive_root=tmp_path, budget_drive_root=tmp_path, repo_dir=None)
    restore_continuation_state(SimpleNamespace(_ctx=resumed), saved, [], {}, {}, set())
    resumed.active_context_mode, resumed.active_effort = "low", effort
    resumed.context_fit_plan = replace(_plan(), route_fp="replacement-route", route_api_surface=responses if surface == chat else chat)
    page = json.loads(_compact_context(resumed, inspect=True))
    assert page["fit_measurement"]["route_fp"] == "replacement-route"
    totals = page["origin_totals"]
    assert totals["estimator"]["provider"] == "openai"
    assert totals["estimator"]["requested_effort"] == effort
    assert totals["estimator"]["api_surface"] == surface
    assert next(tokens for kind, tokens, _ in totals["kinds"] if kind == "tool schemas") == prices.get(surface, generic)
    assert totals["total"] == estimate_context_prompt_tokens(
        messages, schemas, provider="openai" if surface else "", reasoning_effort=effort, api_surface=surface or "")
    if surface is None:
        assert "generic schema estimate" in totals["basis"] and "API surface unknown" in totals["basis"]
    else:
        assert f"API {surface}" in totals["basis"] and "generic schema estimate" not in totals["basis"]


def test_inspect_origin_totals_without_review_data_or_task(tmp_path):
    ctx = SimpleNamespace(active_context_mode="low", accumulated_usage={})
    messages = [{"role": "system", "content": "core"}, {"role": "user", "content": "Owner assignment"},
                {"role": "assistant", "content": "My own reply."}]
    record_context_view(ctx, messages, [])
    seen = json.loads(_compact_context(ctx, inspect=True))
    kinds = {kind for kind, _tokens, _rows in seen["origin_totals"]["kinds"]}
    assert "review decisions" not in kinds and "assignment" in kinds and "tool schemas" in kinds
    assert "my replies" in kinds and "system block (origin unrecorded)" in kinds
    assert "review_decisions" not in seen and "review_attachment_transfer" not in seen
    assert seen["origin_totals"]["total"] > 0


@pytest.mark.parametrize("density", [None, 1.37], ids=["raw", "calibrated"])
def test_origin_totals_conserve_one_request_with_small_rows_and_system_blocks(tmp_path, density):
    from math import ceil

    from ouroboros.context_measurement import estimate_context_prompt_tokens

    ctx = SimpleNamespace(active_context_mode="low", accumulated_usage={})
    messages = [
        {"role": "system", "content": [{"type": "text", "text": 'я\n"core"'}, {"type": "text", "text": "map\\path"}]},
        {"role": "user", "content": "Assignment"},
        *({"role": "assistant", "content": "x"} for _ in range(101)),
    ]
    schemas = _origin_schemas()
    record_context_view(ctx, messages, schemas)
    ctx._last_context_observation["origin_estimator"] = {
        "provider": "anthropic", "requested_effort": "high", "density": density,
        "calibration_basis": "fresh_route_usage" if density else None,
    }
    # A retained page predating the fix must discard its inconsistent totals, without rebuilding raw unit prices.
    ctx._last_context_observation["origin_totals"] = {"total": -1, "estimator": {"api_surface": None}}
    page = json.loads(_compact_context(ctx, inspect=True))
    totals = page["origin_totals"]
    kinds = {kind: (tokens, rows) for kind, tokens, rows in totals["kinds"]}
    whole = ceil(estimate_context_prompt_tokens(messages, schemas) * (density or 1.0))
    assert totals["total"] == whole == sum(value for value, _rows in kinds.values())
    assert kinds["my replies"][1] == 101
    assert kinds["system block (origin unrecorded)"][1] == 1
    assert kinds["tool schemas"][0] > 0 and kinds["tool schemas"][1] == 0
    assert kinds["request framing and unattributed projection"][0] > 0
    reply = next(unit for unit in page["units"] if unit["kind"] == "assistant")
    standalone = estimate_context_prompt_tokens([messages[-1]])
    assert reply["tokens"] == standalone
    assert kinds["my replies"][0] < ceil(101 * standalone * (density or 1.0))


@pytest.mark.parametrize("padding", [3, 2000], ids=["route-expands", "route-contracts"])
def test_origin_totals_take_schemas_from_winning_whole_shape(monkeypatch, padding):
    from ouroboros import context_compaction, context_measurement as cm
    from ouroboros.tools.compact_context import _origin_totals

    messages = [{"role": "user", "content": "a" * padding}]
    larger_catalog = [{"description": "schema " * 20}]
    selected_catalog = [{"description": "selected"}]
    monkeypatch.setattr(cm, "_request_shapes", lambda *_a, **_kw: (
        ([{"role": "user", "content": "narrow"}], larger_catalog),
        ([{"role": "user", "content": "projected " * 40}], selected_catalog),
    ))
    units = context_compaction.context_units(messages, scope="dialogue")
    totals = _origin_totals({"messages": messages, "tool_schemas": []}, units)
    kinds = {kind: (tokens, rows) for kind, tokens, rows in totals["kinds"]}
    schema_chars = len(json.dumps(selected_catalog, separators=(",", ":")))
    assert kinds["tool schemas"] == ((schema_chars + 3) // 4, 0)
    assert totals["total"] == cm.estimate_context_prompt_tokens(messages, [])
    assert all(tokens >= 0 for tokens, _rows in kinds.values())
    if padding == 3:
        assert kinds["request framing and unattributed projection"][0] > kinds["assignment"][0]
    else:
        assert kinds["assignment"][0] < (padding + 3) // 4
