"""Ordinary exposed-source recovery and separately disclosed late unconfirmed-exposure rescue."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import json
import os
import pathlib
import subprocess
import sys

import pytest

from ouroboros import context_compaction as cc
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, bound_host_row
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.context_source_view import _EMERGENCY_LABELS, emergency_address_view
from ouroboros.loop_messages import CONTEXT_FACTS_NAME
from ouroboros.peer_roster import ROSTER_SNAPSHOT_NAME, ROSTER_UPDATE_NAME
from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY
from tests.test_context_reclaim_materializer import _request
from tests._main_loop import main_loop as _main_loop
from tests._context_source_fixtures import BODY, _observation, _tool

main_loop = _main_loop

OWNER = "Keep the original contract until the replacement is verified."


def test_the_view_and_compaction_import_in_either_order_in_a_fresh_interpreter():
    """Neither module needs the other to have loaded first (razzant/ouroboros#3008: a worker or process that
    met the view before ``context_compaction`` died on the import)."""
    repo = pathlib.Path(__file__).resolve().parents[1]
    for first, second in (("context_source_view", "context_compaction"), ("context_compaction", "context_source_view")):
        done = subprocess.run([sys.executable, "-c", f"import ouroboros.{first}, ouroboros.{second}"], cwd=repo,
                              env={**os.environ, "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1"},
                              check=False, capture_output=True, text=True, timeout=120)
        assert done.returncode == 0, (first, done.stderr[-2000:])


def _prefix():
    return [{"role": "system", "content": "Required core."}, {"role": "user", "content": "Inspect the result."}]


def _records(messages):
    return [m for m in messages if cc._capsule_metadata(m)[1]]


def _visible(message):
    return message["content"][0]["text"]


def _checkpoint(tmp_path, receipt, task="source-view"):
    return json.loads(read_actor_source_bytes(tmp_path, task, receipt.checkpoint_ref))


def _assert_exact_restore(tmp_path, original, request, receipt):
    checkpoint = _checkpoint(tmp_path, receipt)
    assert checkpoint["messages"] == original
    assert cc.context_reclaim_transcript_sha256(checkpoint["messages"]) == request.transcript_sha256
    units = {u.unit_id: u for u in cc.context_units(original, scope="dialogue")}
    members = [ref for ref in receipt.source_refs if "unit_id" in ref]
    restored, _ = cc._restored_source_views(members, drive_root=tmp_path, task_id="source-view", request=request)
    assert len(restored) == len(members) > 0
    for ref, row in zip(members, restored):
        unit = units[ref["unit_id"]]
        assert ref["raw_sha256"] == unit.raw_sha256
        source = json.loads(_visible(row).split("\n", 2)[2])
        # The view shows the rows as a send does; their outcome records stay in the exact checkpoint above.
        assert source == [{key: value for key, value in message.items() if key != TOOL_RESULT_RECORD_KEY}
                          for message in original[unit.start:unit.end + 1]]
        assert row["role"] == "user" and not row.get("tool_calls")  # source, never live protocol replay


def test_only_producer_labelled_replaced_host_snapshots_become_addresses(tmp_path):
    old_facts = bound_host_row(CONTEXT_FACTS_NAME, "Past exact facts. " * 1600)
    old_roster = bound_host_row(ROSTER_SNAPSHOT_NAME, "Past full roster. " * 1600)
    old_delta = bound_host_row(ROSTER_UPDATE_NAME, "Past delta. " * 1600)
    warning = {"role": "user", "content": "A warning that remains operative. " * 600}
    latest_facts = bound_host_row(CONTEXT_FACTS_NAME, "Current full facts")
    latest_roster = bound_host_row(ROSTER_SNAPSHOT_NAME, "Current full roster")
    latest_delta = bound_host_row(ROSTER_UPDATE_NAME, "Current later change. " * 1000)
    messages = [*_prefix(), old_facts, warning, old_roster, old_delta,
                {"role": "user", "content": OWNER}, latest_facts, latest_roster, latest_delta]
    before = deepcopy(messages)
    request = _request(messages, 1)
    rebuilt, receipt = emergency_address_view(messages, request, rung="host_copies",
                                             drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "applied" and receipt.reclaimed_tokens > 0
    assert messages == before
    assert all(row not in rebuilt for row in (old_facts, old_roster, old_delta))
    assert all(row in rebuilt for row in (warning, latest_facts, latest_roster, latest_delta, messages[6]))
    assert rebuilt[:2] == messages[:2]
    assert all(_EMERGENCY_LABELS["host_copies"] in _visible(row) for row in _records(rebuilt))
    assert all("nothing summarized" in _visible(row) for row in _records(rebuilt))
    assert len(_records(rebuilt)) == 1 and receipt.selected_unit_ids == ()
    payload = _checkpoint(tmp_path, receipt)
    assert payload["positions"] == [2, 4, 5]
    assert payload["rows"] == [old_facts, old_roster, old_delta]
    assert payload["observed_view_revision"] == request.transcript_sha256 and "messages" not in payload
    assert '"units"' not in _visible(_records(rebuilt)[0])  # host indexes are not selectable body units
    assert emergency_address_view(messages, replace(request, transcript_sha256="0" * 64), rung="host_copies",
                                  drive_root=tmp_path, task_id="source-view")[1].status == "binding_mismatch"


def test_latest_delta_and_unlabelled_host_prose_do_not_replace_a_full_snapshot(tmp_path):
    messages = [*_prefix(),
        bound_host_row(ROSTER_SNAPSHOT_NAME, "Full roster. " * 1600),
        bound_host_row(ROSTER_UPDATE_NAME, "Later delta. " * 1600),
        bound_host_row(CONTEXT_FACTS_NAME, "Only facts row. " * 1600),
        {"role": "user", "content": "[CONTEXT_FACTS] unlabelled legacy text " * 1600},
        {"role": "user", "content": "[INDEPENDENT_ROOTS] unlabelled legacy roster " * 1600},
        {"role": "user", "content": "[Context view receipt] still relevant warning " * 1600}]
    rebuilt, receipt = emergency_address_view(messages, _request(messages, 1), rung="host_copies",
                                             drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "no_eligible" and receipt.checkpoint_ref is None
    assert rebuilt == messages


def test_reused_call_id_and_identical_text_keep_both_visible_outcomes(tmp_path):
    failed = _tool(invocation="failed-attempt", facts={"status": "error", "code": "EXIT_NONZERO", "is_error": True, "exit_code": 17})
    succeeded = _tool(invocation="successful-attempt", facts={"status": "ok", "code": "OK", "is_error": False, "exit_code": 0})
    assert failed[-1]["content"] == succeeded[-1]["content"] and failed[-1]["tool_call_id"] == succeeded[-1]["tool_call_id"]
    messages = [*_prefix(), *failed, {"role": "user", "content": "Separate recorded attempts."}, *succeeded]
    request = _request(messages, 100_000)
    rebuilt, receipt = emergency_address_view(messages, request, rung="bodies",
        observation=_observation(messages),
        trace_refs_by_tool_call_id={"reused": {"path": "WRONG-global-most-recent.json"}},
        drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "applied"
    records = _records(rebuilt)
    assert len(records) == 2 and not any(m.get("role") == "tool" for m in rebuilt)
    for row, invocation, exit_code, is_error in zip(records, ("failed-attempt", "successful-attempt"), (17, 0), (True, False)):
        text = _visible(row)
        assert f'"exit_code":{exit_code}' in text and f'"is_error":{json.dumps(is_error)}' in text
        assert f"invocation {invocation}" in text and f"source/{invocation}.txt" in text
        assert f"trace/{invocation}.json" not in text  # the exact checkpoint retains the bulky diagnostic receipt
        assert "outcome binding unknown" not in text and "CONSEQUENTIAL-TAIL" not in text
        assert "WRONG-global-most-recent" not in json.dumps(row)
    _assert_exact_restore(tmp_path, messages, request, receipt)


@pytest.mark.parametrize("sent", ["sidecar_omitted", "result_shortened"])
def test_the_bodies_rung_reads_a_shown_unit_by_its_source_never_its_sidecar(tmp_path, sent):
    """A recorded synthetic result whose turn carried a flat reasoning field (synthetic label M): a send without the
    field still shows the unit to the bodies rung, which may fold it; a send with a shortened body never does."""
    from ouroboros.context_source_view import _exposed_units
    from ouroboros.model_send_seal import replay_field_exposure

    pair = _tool(invocation="recorded-occurrence", facts={"status": "ok", "is_error": False, "exit_code": 0})
    pair[0]["reasoning_content"] = "Synthetic label M."
    messages = [*_prefix(), *pair]
    wire = [{key: value for key, value in row.items() if key not in ("reasoning_content", TOOL_RESULT_RECORD_KEY)}
            for row in messages]
    if sent == "result_shortened":
        wire[-1]["content"] = wire[-1]["content"][:-len("CONSEQUENTIAL-TAIL\r\n")]
    refs = list(replay_field_exposure(messages, cc._source_atoms(wire)))
    [unit] = cc.context_units(messages, scope="dialogue")
    shown = sent == "sidecar_omitted"
    assert refs == ([{"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256, "replay_field": "omitted"}] if shown else [])
    observation = {"messages": deepcopy(messages), "exposed_units": refs}
    assert _exposed_units(messages, [unit], observation) == ({unit.unit_id} if shown else set())
    rebuilt, receipt = emergency_address_view(messages, _request(messages, 100_000), rung="bodies",
                                              observation=observation, drive_root=tmp_path, task_id="source-view")
    assert receipt.status == ("applied" if shown else "no_eligible")
    assert any(row.get("role") == "tool" for row in rebuilt) is not shown


@pytest.mark.parametrize("change,reason", [("legacy", "record_missing"), ("content", "content_mismatch"),
                                          ("call", "tool_result_mismatch")])
def test_unbound_outcome_does_not_borrow_a_global_call_id_trace(tmp_path, change, reason):
    pair = _tool(invocation="supposed-success", facts={"status": "ok", "is_error": False, "exit_code": 0})
    row = pair[-1]
    if change == "legacy":
        row.pop(TOOL_RESULT_RECORD_KEY)
    elif change == "content":
        row["content"] += "Changed after the producer record."
    elif change == "invocation":
        row[TOOL_RESULT_RECORD_KEY]["invocation"].pop("invocation_id")
    else:
        row[TOOL_RESULT_RECORD_KEY]["invocation"]["tool_call_id"] = "another-call"
    messages = [*_prefix(), *pair]
    request = _request(messages, 1)
    rebuilt, receipt = emergency_address_view(messages, request, rung="unseen_bodies",
        trace_refs_by_tool_call_id={"reused": {"path": "unbound-success-trace.json"}},
        drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "applied"
    text = _visible(_records(rebuilt)[0])
    assert f"outcome binding unknown ({reason})" in text and '"status":"unknown"' in text
    assert '"exit_code":null' in text and '"is_error":null' in text
    assert "supposed-success" not in text and "unbound-success-trace" not in json.dumps(_records(rebuilt))
    _assert_exact_restore(tmp_path, messages, request, receipt)


def test_dialogue_question_quiz_warning_and_opaque_protocol_survive_body_relocation(tmp_path):
    from ouroboros.owner_quiz import quiz_answer_frame

    question = {"role": "assistant", "content": "Which behavior: A keeps the old API; B removes it?"}
    answer = {"role": "user", "content": "A"}
    quiz = {"role": "user", "content": quiz_answer_frame({"quiz_id": "bound-quiz", "asked_at": "2026-01-01",
        "answered_at": "2026-01-02", "question": "Ship now or preserve the old route?",
        "options": ["A: preserve", "B: ship"]}, 0, "Keep the original contract.")}
    warning = {"role": "user", "content": "The previous unknown mutation remains unresolved. " * 500}
    opaque = {"role": "assistant", "content": [{"type": "thinking", "thinking": "Native opaque unit", "signature": "signed"}]}
    active_call = _tool("still-running")[:1]
    fixed = [question, answer, quiz, warning, {"role": "user", "content": OWNER}, opaque]
    messages = [*_prefix(), *fixed, *_tool(), *active_call]
    request = _request(messages, 1)
    rebuilt, receipt = emergency_address_view(messages, request, rung="unseen_bodies",
                                             drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "applied"
    assert all(row in rebuilt for row in fixed) and rebuilt[-1] == active_call[0]
    assert question in rebuilt and answer in rebuilt  # plain A remains with the actual question
    _assert_exact_restore(tmp_path, messages, request, receipt)


@pytest.mark.parametrize("rung", ["unseen_bodies", "host_copies"])
def test_short_unit_stays_raw_while_an_independent_large_unit_shrinks(tmp_path, rung):
    divider = {"role": "user", "content": "Keep these units separate."}
    if rung == "unseen_bodies":
        small = _tool("small", text="ok")
        large = _tool("large")
        tail = []
    else:
        small = [bound_host_row(CONTEXT_FACTS_NAME, "small")]
        large = [bound_host_row(ROSTER_SNAPSHOT_NAME, "Large old roster. " * 2000)]
        tail = [bound_host_row(CONTEXT_FACTS_NAME, "current facts"),
                bound_host_row(ROSTER_SNAPSHOT_NAME, "current roster")]
    messages = [*_prefix(), *small, divider, *large, *tail]
    rebuilt, receipt = emergency_address_view(messages, _request(messages, 1), rung=rung,
                                             drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "applied" and receipt.reclaimed_tokens > 0
    assert all(row not in rebuilt for row in large)
    assert all((row in rebuilt) == (rung == "unseen_bodies") for row in small)
    assert all(row in rebuilt for row in tail)


@pytest.mark.parametrize("rung", ["bodies", "host_copies"])
def test_text_that_mentions_an_embedded_image_leaves_by_its_address_like_any_text(tmp_path, rung):
    """An image is a typed block, never a word: a shown page that quotes ``data:image/`` leaves in its turn, named with
    its outcome, and one superseded host row that quotes it does not keep every other superseded row in view."""
    page = '<img src="data:image/png;base64,iVBORw0KGgo=">' + BODY
    if rung == "bodies":
        leaves = _tool("page", invocation="read-page", text=page, facts={"status": "ok"})
        messages = [*_prefix(), *leaves]
    else:
        leaves = [bound_host_row(ROSTER_SNAPSHOT_NAME, page), bound_host_row(CONTEXT_FACTS_NAME, "Old facts. " * 600)]
        messages = [*_prefix(), *leaves, bound_host_row(ROSTER_SNAPSHOT_NAME, "current roster"),
                    bound_host_row(CONTEXT_FACTS_NAME, "current facts")]
    request = _request(messages, 100_000)
    rebuilt, receipt = emergency_address_view(messages, request, rung=rung, observation=_observation(messages),
                                              drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "applied" and not any(row in rebuilt for row in leaves)
    if rung == "bodies":
        assert "invocation read-page" in _visible(_records(rebuilt)[0])
        _assert_exact_restore(tmp_path, messages, request, receipt)
    else:
        assert _checkpoint(tmp_path, receipt)["rows"] == leaves


def test_address_recovery_does_not_relax_authored_exposure(tmp_path):
    messages = [*_prefix(), *_tool()]
    request = _request(messages, 1)
    unchanged, ordinary = emergency_address_view(messages, request, rung="bodies", drive_root=tmp_path, task_id="source-view")
    assert unchanged == messages and ordinary.status == "no_eligible"
    relocated, receipt = emergency_address_view(messages, request, rung="unseen_bodies", drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "applied" and relocated != messages
    # A successful source relocation is not evidence that the actor understood it.
    authored = replace(request, working_note="", expected_view_revision=request.transcript_sha256, keep_unit_ids=())
    unchanged, receipt = cc.compact_tool_history_llm(messages, request=authored, observed_messages=messages,
        exposed_units=[], tool_schemas=[], fit_candidate=lambda *_: {"accepted": True},
        drive_root=tmp_path, task_id="source-view")
    assert unchanged == messages and receipt.status == "no_op"


def test_first_main_refusal_recovers_unobserved_body_on_same_model_and_effort(main_loop, monkeypatch):
    import httpx
    from ouroboros import usage_accounting as ua
    from ouroboros.llm_attempt import _attempt_request, _physical_candidate
    from ouroboros import loop_model_call

    f = main_loop
    f.messages.extend([*_tool(), {"role": "user", "content": OWNER}])
    before_observation = []
    rungs = []
    apply_step = loop_model_call._apply_refusal_step

    def apply(ctx, step, fit, target, slack=None):
        rungs.append(step)
        return apply_step(ctx, step, fit, target)

    monkeypatch.setattr(loop_model_call, "_apply_refusal_step", apply)

    def refuse(kwargs):
        if any(_EMERGENCY_LABELS["unseen_bodies"] in str(row.get("content")) for row in kwargs["messages"]):
            return {"content": "Recovered from the exact address."}
        before_observation.append(getattr(f.ctx, "_last_context_observation", None))
        candidate = _physical_candidate({key: kwargs[key] for key in ("messages", "tools", "model")})
        request = _attempt_request({"provider": "openai", "usage_model": kwargs["model"]}, candidate)
        ua.adopt_physical_attempt_capture(ua.PhysicalAttemptCapture(
            "first-refused", kwargs["model"], "openai", "unresolved", "canonical_json_v1",
            physical_context=request.physical_context, candidate_raw_sha256=request.candidate_raw_sha256,
            candidate_raw_size_bytes=request.candidate_raw_size_bytes, candidate_context_sha256=request.candidate_context_sha256,
            candidate_context_size_bytes=request.candidate_context_size_bytes))
        raise httpx.HTTPStatusError("context_length_exceeded", request=httpx.Request("POST", "https://fixture.invalid"),
            response=httpx.Response(400, json={"error": {"code": "context_length_exceeded", "message": "Input exceeds context window"}}))

    monkeypatch.setattr("ouroboros.loop_llm_call._sleep_within_deadline", lambda *_a, **_kw: True)
    answer, _, _ = f.run([refuse] * 8)
    assert answer == "Recovered from the exact address." and len(f.inputs) >= 2
    assert rungs == ["host_copies", "bodies", "floor", "books", "unseen_bodies", "memory_rest"]  # books already navigation
    assert before_observation and all(observation is None for observation in before_observation)
    assert len({entry["model"] for entry in f.inputs}) == 1
    assert len({entry["reasoning_effort"] for entry in f.inputs}) == 1
    first_facts = [row for row in f.inputs[0]["messages"] if row.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME]
    retry_facts = [row for row in f.inputs[-1]["messages"] if row.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME]
    assert first_facts and retry_facts
    assert first_facts[-1] in retry_facts  # already sent facts remain exact history
    assert retry_facts[-1] != first_facts[-1]  # the rebuilt send gets a fresh measured line
    assert any(row.get("tool_call_id") == "reused" for row in f.inputs[0]["messages"])
    assert not any(row.get("tool_call_id") == "reused" for row in f.inputs[-1]["messages"])
    records = _records(f.ctx.messages)
    record = next(row for row in records if _EMERGENCY_LABELS["unseen_bodies"] in _visible(row))
    assert "exposure is UNCONFIRMED" in _visible(record)
    checkpoint_ref = cc._capsule_metadata(record)[1]["checkpoint_ref"]
    checkpoint = json.loads(read_actor_source_bytes(f.ctx.drive_root, "authored-main", checkpoint_ref))
    # The late rescue runs in the second pass after the floor lowered the view: its checkpoint holds the
    # refused send's turns under the floor's system row, never a row the floor rewrote.
    assert checkpoint["messages"][1:] == f.inputs[-2]["messages"][1:]
    assert (checkpoint["messages"][0]["content"], f.inputs[-2]["messages"][0]["content"]) == ("LOW_SYSTEM", "MAX_SYSTEM")
    assert next(row["content"] for row in checkpoint["messages"] if row.get("tool_call_id") == "reused") == BODY
    assert {"role": "user", "content": OWNER} in f.ctx.messages


def test_short_obsolete_host_rows_and_review_indexes_share_one_exact_source(tmp_path):
    from ouroboros.review_history_view import _index_message

    obsolete = [bound_host_row(CONTEXT_FACTS_NAME, f"round {n}: input 90000, reply 16000, window 128000, quota unknown")
                for n in range(199)]
    old_index = _index_message({"closed": "Prior exact review state. " * 60}, "plan")
    latest_index = _index_message({"open": "Current obligation remains."}, "plan")
    foreign = _index_message({"open": "Another repository's current obligation."}, "commit", "/other")
    malformed = deepcopy(latest_index)
    malformed["content"] += "an unbound alteration"
    opaque = {"role": "user", HOST_CONTEXT_KIND_KEY: CONTEXT_FACTS_NAME,
              "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}]}
    messages = [*_prefix(), old_index]
    for n, row in enumerate(obsolete):
        messages.extend([row, {"role": "assistant", "content": f"Retained narration {n}."}])
    latest = bound_host_row(CONTEXT_FACTS_NAME, "Current complete facts.")
    messages.extend([latest, latest_index, foreign, malformed, opaque, *_tool(invocation="still-raw")])
    rebuilt, receipt = emergency_address_view(messages, _request(messages, 1), rung="host_copies",
                                              drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "applied" and receipt.reclaimed_tokens > 0
    assert len(_records(rebuilt)) == 1 and "200 obsolete host rows" in _visible(_records(rebuilt)[0])
    assert all(row not in rebuilt for row in [old_index, *obsolete])
    assert all(row in rebuilt for row in [latest, latest_index, foreign, malformed, opaque, *messages[-2:]])
    assert len([row for row in rebuilt if row.get("role") == "assistant"]) == 200
    payload = _checkpoint(tmp_path, receipt)
    assert payload["positions"] == [2, *range(3, 401, 2)]
    assert payload["rows"] == [old_index, *obsolete] and receipt.selected_unit_ids == ()


def test_repeated_host_copies_keep_legacy_and_new_sources_through_an_authored_fold(tmp_path, monkeypatch):
    from ouroboros import observability
    from tests._working_notes import _lineage
    from tests.test_context_reclaim_materializer import _authored, _fold

    task = "source-view"
    old = bound_host_row(CONTEXT_FACTS_NAME, "Old exact café \r\n" * 1000)
    kept = {"role": "assistant", "content": "private-retained-canary " * 10_000}
    current = bound_host_row(CONTEXT_FACTS_NAME, "First replacement. " * 1000)
    legacy_view = [*_prefix(), old, kept, current]
    request = _request(legacy_view, 1)
    selection = cc._Selection((), "d" * 64, 0)
    legacy = cc._persist_reclaim_checkpoint(legacy_view, request, selection, drive_root=tmp_path, task_id=task)
    unit = cc._unit_from_slice([old], 0, 0, trace_refs_by_tool_call_id={})
    old_card, _ = cc._capsule_message(replace(unit, unit_id=f"host-copies:{selection.fingerprint}"),
        "legacy source", [cc._part(unit.unit_id, unit.source_text)], legacy, request, retention="source_view")
    malformed = deepcopy(old_card)
    malformed["content"][0]["text"] += "altered text"
    shown = [*_prefix(), old_card, kept, current, malformed]
    from tests._source_store_helpers import list_retained_sources

    existing_handles = set(list_retained_sources(tmp_path, task))
    passes, registered = [], []
    real_persist = observability.persist_call

    def register(*args, **kwargs):
        registered.append(kwargs)
        return real_persist(*args, **kwargs)

    with monkeypatch.context() as guard:
        guard.setattr(observability, "persist_call", register)
        for index in (1, 2):
            incoming = [*shown, bound_host_row(CONTEXT_FACTS_NAME, f"New fact {index}: Юникод\n" * 1000)]
            retired_fact = next(row for row in reversed(shown) if row.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME)
            (prior_card,) = _records(shown)
            positions = [incoming.index(prior_card), incoming.index(retired_fact)]
            shown, receipt = emergency_address_view(incoming, _request(incoming, 1), rung="host_copies",
                                                   drive_root=tmp_path, task_id=task)
            assert receipt.status == "applied" and receipt.selected_unit_ids == ()
            payload = _checkpoint(tmp_path, receipt)
            assert payload["positions"] == positions and payload["rows"] == [incoming[i] for i in positions]
            assert payload["observed_view_revision"] == cc.context_reclaim_transcript_sha256(incoming)
            assert "messages" not in payload and "private-retained-canary" not in json.dumps(payload)
            assert len(_records(shown)) == 1 and malformed in shown and kept in shown
            # No authored note: the fresh card stands at the earliest removed position, the receipt it absorbs.
            assert shown.index(_records(shown)[0]) == positions[0]
            # One compact reference registers the source for promotion. Read back from the task's call inventory,
            # the record names that source and its selection; no removed row or kept conversation rides along.
            assert len(registered) == index and registered[-1]["call_type"] == "context_reclaim_checkpoint"
            manifest, stored, _ref = observability.read_call_payload(tmp_path, task_id=task,
                                                                      call_id=registered[-1]["call_id"])
            assert stored == {"checkpoint_ref": receipt.checkpoint_ref,
                              "observed_view_revision": payload["observed_view_revision"],
                              "selection_fingerprint": payload["selection_fingerprint"]}
            persisted = json.dumps([manifest, stored], ensure_ascii=False, default=str)
            assert not any(text in persisted for text in (
                "private-retained-canary", "First replacement", "New fact", "replaced together", "legacy source"))
            # Its address is a read_file call on that same source; the bytes it names are verified below.
            address = stored["checkpoint_ref"]
            assert (address["kind"], address["root"], address["read"]["tool"]) == (
                "task_source", "artifact_store", "read_file")
            assert (address["read"]["arguments"]["root"], address["read"]["arguments"]["path"]) == (
                address["root"], address["path"])
            passes.append((receipt.checkpoint_ref, payload))
    assert len(set(list_retained_sources(tmp_path, task)) - existing_handles) == 2
    assert json.loads(read_actor_source_bytes(tmp_path, task, legacy))["messages"] == legacy_view

    # The ordinary fold owns the new note. Its checkpoint keeps the whole exact source chain: the note names the card
    # it took there, the card names its source, whose rows hold the earlier card, whose source holds the legacy card.
    (latest_card,) = _records(shown)
    folded, result = _fold(shown, _authored(shown, note="The earlier evidence was retained."), tmp_path, task_id=task)
    assert result.status == "applied" and latest_card not in folded
    note = next(meta for row in folded if (meta := cc._capsule_metadata(row)[1]) and meta.get("authorship") == "actor")
    chain = _lineage(note, lambda ref: read_actor_source_bytes(tmp_path, task, ref))
    assert passes[-1][0] not in result.source_refs and chain == [note, cc._capsule_metadata(latest_card)[1]]
    assert passes[-1][0] in chain[-1]["source_refs"]
    parent = tmp_path / "promoted"
    # The public entry a round uses after a fold promotes the whole closure and raises on any pending or
    # unavailable source, so its return proves the promotion completed without a gap.
    assert observability.promote_task_source_ref(tmp_path, parent, result.checkpoint_ref,
                                                 task_id=task) == result.checkpoint_ref
    assert read_actor_source_bytes(parent, task, result.checkpoint_ref, retained=False) == read_actor_source_bytes(
        tmp_path, task, result.checkpoint_ref)
    for ref, payload in passes:
        assert read_actor_source_bytes(tmp_path, task, ref) == cc._canonical_bytes(payload)
        assert read_actor_source_bytes(parent, task, ref, retained=False) == cc._canonical_bytes(payload)
        with pytest.raises(FileNotFoundError):
            read_actor_source_bytes(tmp_path, "another-task", ref)
    assert read_actor_source_bytes(parent, task, legacy, retained=False) == read_actor_source_bytes(tmp_path, task, legacy)


@pytest.mark.parametrize("status", ["checkpoint_failed", "no_measurable_shrink", "no_eligible"])
def test_host_copies_nonpublication_keeps_the_original_view(tmp_path, monkeypatch, status):
    from ouroboros import artifacts

    old = bound_host_row(CONTEXT_FACTS_NAME, "Prior exact facts. " * 2000)
    current = bound_host_row(CONTEXT_FACTS_NAME, "Current facts")
    messages = [*_prefix(), old] + ([] if status == "no_eligible" else [current])
    before = deepcopy(messages)
    writes = []

    def refuse(*_args, **_kwargs):
        writes.append(True)
        raise OSError("synthetic write refusal")

    monkeypatch.setattr(artifacts, "store_actor_source_bytes", refuse)
    rebuilt, receipt = emergency_address_view(messages, _request(messages, 1), rung="host_copies",
        drive_root=tmp_path, task_id="source-view", measure_candidate=(lambda _rows: 1) if status == "no_measurable_shrink" else None)
    assert rebuilt is messages and messages == before
    assert receipt.status == status and receipt.checkpoint_ref is None
    assert len(writes) == (1 if status == "checkpoint_failed" else 0)
    assert not list(tmp_path.rglob("*.json"))


def test_host_copies_registration_failure_keeps_the_original_view(tmp_path, monkeypatch):
    from ouroboros import observability

    old = bound_host_row(CONTEXT_FACTS_NAME, "Prior exact facts. " * 2000)
    messages = [*_prefix(), old, bound_host_row(CONTEXT_FACTS_NAME, "Current facts")]
    before = deepcopy(messages)

    def refuse(*_args, **_kwargs):
        raise OSError("synthetic registration refusal")

    monkeypatch.setattr(observability, "persist_call", refuse)
    rebuilt, receipt = emergency_address_view(messages, _request(messages, 1), rung="host_copies",
                                              drive_root=tmp_path, task_id="source-view")
    assert rebuilt is messages and messages == before
    assert receipt.status == "checkpoint_failed" and receipt.checkpoint_ref is None


@pytest.mark.parametrize("order", ["receipt-before-note", "roster-before-note-receipt-after", "all-before-note"])
def test_the_one_fresh_receipt_after_the_newest_note_survives_the_next_renewal(tmp_path, order):
    """``renewal_seed`` keeps the address records written since my newest authored note, so the one fresh receipt
    stands after that note wherever the removed rows stand: an earlier receipt before the note with the retired facts
    after it, an old roster before the note with the earlier receipt and facts after it, or every removed row before
    the note. Its source keeps each removed row at its exact position in the input, wherever the card stands."""
    from ouroboros.context_renewal import RENEWAL_RECORD_NAME, _newest_note, renewal_view

    task = "source-view"
    f0 = bound_host_row(CONTEXT_FACTS_NAME, "Facts zero. " * 1600)
    f1 = bound_host_row(CONTEXT_FACTS_NAME, "Facts one, later retired. " * 1600)
    first = [*_prefix(), f0, f1]
    earlier_view, earlier = emergency_address_view(first, _request(first, 1), rung="host_copies",
                                                   drive_root=tmp_path, task_id=task)
    (receipt_a,) = _records(earlier_view)
    assert earlier.status == "applied" and earlier_view == [*_prefix(), receipt_a, f1]
    roster0 = bound_host_row(ROSTER_SNAPSHOT_NAME, "Roster still current before my note. " * 1600)
    said = {"role": "assistant", "content": "Earlier reply my note covers. " * 1600}
    unit = cc._unit_from_slice([said], 0, 0, trace_refs_by_tool_call_id={})
    note, _ = cc._capsule_message(unit, "My note on the earlier work.", [cc._part(unit.unit_id, unit.source_text)],
                                  earlier.checkpoint_ref, _request(earlier_view, 1))
    roster1 = bound_host_row(ROSTER_SNAPSHOT_NAME, "Fresh full roster.")
    f2 = bound_host_row(CONTEXT_FACTS_NAME, "Fresh facts.")
    incoming, positions, removed = {
        "receipt-before-note": ([*_prefix(), receipt_a, said, note, f1, roster1, f2], [2, 5], [receipt_a, f1]),
        "roster-before-note-receipt-after": ([*_prefix(), roster0, said, note, receipt_a, f1, roster1, f2],
                                             [2, 5, 6], [roster0, receipt_a, f1]),
        "all-before-note": ([*_prefix(), receipt_a, roster0, f1, said, note, roster1, f2], [2, 3, 4],
                            [receipt_a, roster0, f1]),
    }[order]
    newest = _newest_note(incoming)
    assert incoming[newest] is note and min(positions) < newest
    assert (max(positions) > newest) is (order != "all-before-note")
    shown, receipt = emergency_address_view(incoming, _request(incoming, 1), rung="host_copies",
                                            drive_root=tmp_path, task_id=task)
    assert receipt.status == "applied"
    payload = _checkpoint(tmp_path, receipt)  # the source's positions are the input's, wherever the card stands
    assert payload["positions"] == positions and payload["rows"] == removed
    assert [id(incoming[i]) for i in positions] == [id(row) for row in removed]
    assert "messages" not in payload and "Earlier reply" not in json.dumps(payload)  # the kept reply is not copied
    (card,) = [row for row in _records(shown) if row != note]
    assert shown == [*_prefix(), said, note, card, roster1, f2]
    assert cc._capsule_metadata(card)[1]["checkpoint_ref"] == receipt.checkpoint_ref
    older = json.loads(read_actor_source_bytes(tmp_path, task, cc._capsule_metadata(receipt_a)[1]["checkpoint_ref"]))
    assert older["positions"] == [2] and older["rows"] == [f0]  # the absorbed receipt still opens its own rows
    measure = lambda rows: cc._context_tokens_for_messages(rows, 1.0)
    seed, record = renewal_view(shown, observation=None, drive_root=tmp_path, task_id=task, measure=measure)
    assert record is not None and record["covered_replies"] == 1 and record["host_rows"] == 2
    assert seed[:4] == [*_prefix(), note, card] and len(seed) == 5
    assert seed[4].get(HOST_CONTEXT_KIND_KEY) == RENEWAL_RECORD_NAME and _records(seed) == [note, card]
    assert card in json.loads(read_actor_source_bytes(tmp_path, task, record["source"]))


def test_a_cancelled_childs_receipt_reads_back_after_ordinary_promotion_and_settlement(tmp_path):
    from ouroboros import headless, observability
    from ouroboros.task_results import STATUS_CANCELLED, write_task_result
    from tests._store_shared import remove_store_tree

    parent = tmp_path / "canonical"
    parent.mkdir()
    task = "cancelled-host-copies"
    child = headless.prepare_task_drive(parent, task, "empty")
    old = bound_host_row(CONTEXT_FACTS_NAME, "Old exact facts. " * 1600)
    messages = [*_prefix(), old, bound_host_row(CONTEXT_FACTS_NAME, "Current facts.")]
    shown, receipt = emergency_address_view(messages, _request(messages, 1), rung="host_copies",
                                            drive_root=child, task_id=task)
    assert receipt.status == "applied"
    (card,) = _records(shown)
    link = cc._capsule_metadata(card)[1]["checkpoint_ref"]
    assert link == receipt.checkpoint_ref
    exact = read_actor_source_bytes(child, task, link, retained=False)
    # Cancelled after the recovery event and before its next model request: no request manifest carries the
    # card, and the settled result names no trace, card or checkpoint.
    child_result = write_task_result(child, task, STATUS_CANCELLED, result="cancelled before the next request")
    write_task_result(parent, task, "running", child_drive_root=str(child))
    _result, promotion = observability.promote_child_task_refs(parent, child, task, child_result)
    assert promotion["status"] == "complete"
    remove_store_tree(child)  # settlement removes the execution drive
    assert read_actor_source_bytes(parent, task, link, retained=False) == exact
    assert json.loads(exact)["positions"] == [2] and json.loads(exact)["rows"] == [old]


def test_exposure_matches_shifted_cache_wrapped_occurrence_but_not_a_new_equal_body(tmp_path):
    old_facts = bound_host_row(CONTEXT_FACTS_NAME, "Old facts. " * 600)
    old = _tool(invocation="old-occurrence", facts={"status": "ok", "exit_code": 0})
    observed = [*_prefix(), old_facts, *old]
    observation = _observation(observed)
    latest = bound_host_row(CONTEXT_FACTS_NAME, "Current facts.")
    fresh = _tool(invocation="new-occurrence", facts={"status": "ok", "exit_code": 0})
    current = [*observed, latest, *fresh]
    compacted, host_receipt = emergency_address_view(current, _request(current, 1), rung="host_copies",
                                                    drive_root=tmp_path, task_id="source-view")
    assert host_receipt.status == "applied"
    # A new retained row shifts the old tool unit; its original positional ID
    # cannot match. Its result also gains the host's cache presentation wrapper.
    compacted.insert(2, {"role": "user", "content": "A new retained notice before the old call."})
    result = next(row for row in compacted if row.get(TOOL_RESULT_RECORD_KEY, {}).get("invocation", {}).get("invocation_id") == "old-occurrence")
    result["content"] = [{"type": "text", "text": result["content"], "cache_control": {"type": "ephemeral"}}]
    before = deepcopy(compacted)
    rebuilt, receipt = emergency_address_view(compacted, _request(compacted, 1), rung="bodies",
        observation=observation, drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "applied" and len(receipt.selected_unit_ids) == 1
    assert compacted == before
    remaining = [row for row in rebuilt if row.get("role") == "tool"]
    assert len(remaining) == 1 and remaining[0][TOOL_RESULT_RECORD_KEY]["invocation"]["invocation_id"] == "new-occurrence"
    text = "\n".join(_visible(row) for row in _records(rebuilt))
    assert "invocation old-occurrence" in text and '"exit_code":0' in text
    assert "exposure proves no understanding" in text
    _assert_exact_restore(tmp_path, compacted, _request(compacted, 1), receipt)


def test_exposure_multiplicity_and_missing_invocation_do_not_credit_new_calls(tmp_path):
    known = _tool(invocation="one-recorded-occurrence", facts={"status": "ok"})
    observed = [*_prefix(), *known]
    current = [*deepcopy(observed), {"role": "user", "content": "another occurrence"}, *deepcopy(known)]
    rebuilt, receipt = emergency_address_view(current, _request(current, 100_000), rung="bodies",
        observation=_observation(observed), drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "applied" and len(receipt.selected_unit_ids) == 1
    assert len([row for row in rebuilt if row.get("role") == "tool"]) == 1
    unbound = [*_prefix(), *_tool()]
    unchanged, ordinary = emergency_address_view(unbound, _request(unbound, 1), rung="bodies",
        observation=_observation(unbound), drive_root=tmp_path, task_id="source-view")
    assert unchanged == unbound and ordinary.status == "no_eligible"
    rescued, late = emergency_address_view(unbound, _request(unbound, 1), rung="unseen_bodies",
        observation=_observation(unbound), drive_root=tmp_path, task_id="source-view")
    assert late.status == "applied" and "exposure is UNCONFIRMED" in _visible(_records(rescued)[0])


def test_body_prefix_stops_at_final_measured_goal_and_checkpoints_once(tmp_path, monkeypatch):
    messages = _prefix()
    for n in range(3):
        messages += _tool(f"call-{n}", invocation=f"occurrence-{n}", text="x" * 50_000, facts={"status": "ok"})
    writes = []
    persist = cc._persist_reclaim_checkpoint

    def save(*args, **kwargs):
        writes.append(True)
        return persist(*args, **kwargs)

    def final_measure(rows):
        # Final request work can add more than the raw capsule. The selector must
        # keep going when an intermediate materializer alone would meet the goal.
        actual = deepcopy(rows)
        if _records(actual):
            actual.append(bound_host_row(CONTEXT_FACTS_NAME, "f" * 30_000))
        return cc._context_tokens_for_messages(actual, 1.0)

    monkeypatch.setattr(cc, "_persist_reclaim_checkpoint", save)
    request = _request(messages, 6000)
    rebuilt, receipt = emergency_address_view(messages, request, rung="bodies", observation=_observation(messages),
        measure_candidate=final_measure, drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "applied" and receipt.goal_reached and len(receipt.selected_unit_ids) == 2
    assert [row["tool_call_id"] for row in rebuilt if row.get("role") == "tool"] == ["call-2"]
    assert receipt.reclaimed_tokens == final_measure(messages) - final_measure(rebuilt)
    assert len(writes) == 1
    _assert_exact_restore(tmp_path, messages, request, receipt)


@pytest.mark.parametrize("priced,facts,status,units,reclaimed", [
    (False, 450, "applied", 4, 1_150), (True, 450, "applied", 3, 1_200), (False, 2_000, "no_measurable_shrink", 0, 0)],
    ids=["facts-unpriced", "facts-priced", "facts-exceed-the-bodies"])
def test_a_facts_row_every_candidate_carries_is_paid_once_by_adjacent_bodies_together(
        tmp_path, priced, facts, status, units, reclaimed):
    """#4207: fresh facts unpriced in the view before and added to every candidate are paid once by adjacent shown
    bodies together, never refused body by body (illustrative: 20,000 before, goal 1,000, facts 450, bodies of 400)."""
    messages = _prefix()
    for n in range(4):
        messages += _tool(f"call-{n}", invocation=f"occurrence-{n}", facts={"status": "ok"})

    def final_measure(rows):
        return 20_000 - 400 * (4 - sum(row.get("role") == "tool" for row in rows)) + (facts if priced or rows is not messages else 0)

    rebuilt, receipt = emergency_address_view(messages, _request(messages, 1_000), rung="bodies",
        observation=_observation(messages), measure_candidate=final_measure, drive_root=tmp_path, task_id="source-view")
    assert receipt.status == status and len(receipt.selected_unit_ids) == units  # none named when nothing applied
    assert receipt.reclaimed_tokens == reclaimed == final_measure(messages) - final_measure(rebuilt)


def test_adjacent_small_units_share_real_capsule_overhead_even_when_singletons_lose(tmp_path):
    """Four adjacent 500-char tool outputs each lose individually to the real capsule envelope,
    but sharing one merged capsule recovers net positive tokens for a small physical goal."""
    messages = _prefix()
    for n in range(4):
        messages += _tool(f"call-{n}", invocation=f"occurrence-{n}", text="x" * 500, facts={"status": "ok"})
    rebuilt, receipt = emergency_address_view(
        messages, _request(messages, 32), rung="bodies",
        observation=_observation(messages), drive_root=tmp_path, task_id="source-view",
    )
    assert receipt.status == "applied" and receipt.goal_reached and receipt.reclaimed_tokens >= 32
    assert len(receipt.selected_unit_ids) == 4
    _assert_exact_restore(tmp_path, messages, _request(messages, 32), receipt)


def test_short_unprofitable_tool_prefix_never_hides_following_profitable_group(tmp_path):
    """Five short 120-char tool outputs whose per-member capsule address exceeds their body must not
    poison four following 500-char tool outputs that together cover a 32-token physical shortfall."""
    messages = _prefix()
    for n in range(5):
        messages += _tool(f"short-{n}", invocation=f"short-occ-{n}", text="s" * 120, facts={"status": "ok"})
    for n in range(4):
        messages += _tool(f"body-{n}", invocation=f"body-occ-{n}", text="x" * 500, facts={"status": "ok"})
    rebuilt, receipt = emergency_address_view(
        messages, _request(messages, 32), rung="bodies",
        observation=_observation(messages), drive_root=tmp_path, task_id="source-view",
    )
    assert receipt.status == "applied" and receipt.goal_reached and receipt.reclaimed_tokens >= 32
    assert len(receipt.selected_unit_ids) == 4
    _assert_exact_restore(tmp_path, messages, _request(messages, 32), receipt)


def test_separated_profitable_tool_turns_batch_without_quadratic_remeasurement(tmp_path):
    """24 profitable tool turns separated by ordinary user rows must share a single measurement batch
    instead of triggering one whole-transcript measurement per turn."""
    messages = _prefix()
    for n in range(24):
        messages += _tool(f"sep-{n}", invocation=f"sep-occ-{n}", text="b" * 2400, facts={"status": "ok"})
        messages.append({"role": "user", "content": f"step {n}"})
    calls = 0

    def counting_measure(rows):
        nonlocal calls
        calls += 1
        return cc._context_tokens_for_messages(rows, 1.0)

    rebuilt, receipt = emergency_address_view(
        messages, _request(messages, 100_000), rung="bodies",
        observation=_observation(messages), measure_candidate=counting_measure,
        drive_root=tmp_path, task_id="source-view",
    )
    assert receipt.status == "applied" and len(receipt.selected_unit_ids) == 24 and receipt.reclaimed_tokens > 5_000
    assert calls <= 4, f"expected O(1) batched measurements across 24 separated runs, got {calls}"


def test_exact_capsule_dp_bridges_short_interior_unit_and_rejects_losing_separated_runs(tmp_path):
    """Exact compact-JSON capsule pricing must:
    (a) bridge a short 120-char interior result inside [500, 500, 120, 500, 500] into one profitable capsule,
    (b) drop borderline losing prefixes (20x168 chars) before profitable tails (4x420 chars),
    (c) exclude separated losing turns (500 or 375 chars) so they never poison a later large turn, and
    (d) skip 24 separated 500-char turns in <= 2 measurements without quadratic re-probing."""
    # (a) Short interior bridge: [500, 500, 120, 500, 500] saves > 32 tokens as one merged capsule.
    m_bridge = _prefix()
    for i, size in enumerate((500, 500, 120, 500, 500)):
        m_bridge += _tool(f"br-{i}", invocation=f"br-occ-{i}", text="x" * size, facts={"status": "ok"})
    _, r_bridge = emergency_address_view(
        m_bridge, _request(m_bridge, 32), rung="bodies",
        observation=_observation(m_bridge), drive_root=tmp_path, task_id="source-view",
    )
    assert r_bridge.status == "applied" and r_bridge.goal_reached and len(r_bridge.selected_unit_ids) == 5
    _assert_exact_restore(tmp_path, m_bridge, _request(m_bridge, 32), r_bridge)

    # (b) Borderline 168-char prefix (20 units) never poisons 4x500-char tail.
    m_border = _prefix()
    for i in range(20):
        m_border += _tool(f"bshort-{i}", invocation=f"bshort-occ-{i}", text="s" * 168, facts={"status": "ok"})
    for i in range(4):
        m_border += _tool(f"btail-{i}", invocation=f"btail-occ-{i}", text="x" * 500, facts={"status": "ok"})
    _, r_border = emergency_address_view(
        m_border, _request(m_border, 32), rung="bodies",
        observation=_observation(m_border), drive_root=tmp_path, task_id="source-view",
    )
    assert r_border.status == "applied" and r_border.goal_reached and len(r_border.selected_unit_ids) == 4

    # (c) Separated losing 375-char / 500-char turns never piggyback on large turns.
    m_sep = [*_prefix(), *_tool("big-a", invocation="occ-a", text="a" * 12_000, facts={"status": "ok"}),
             {"role": "user", "content": "next"},
             *_tool("small-b", invocation="occ-b", text="b" * 375, facts={"status": "ok"}),
             {"role": "user", "content": "next2"},
             *_tool("big-c", invocation="occ-c", text="c" * 12_000, facts={"status": "ok"})]
    rebuilt_sep, r_sep = emergency_address_view(
        m_sep, _request(m_sep, 5_400), rung="bodies",
        observation=_observation(m_sep), drive_root=tmp_path, task_id="source-view",
    )
    assert r_sep.status == "applied" and r_sep.goal_reached and len(r_sep.selected_unit_ids) == 2
    assert any(row.get("tool_call_id") == "small-b" for row in rebuilt_sep)

    # (d) 24 separated 500-char turns are filtered before measure() (no quadratic re-probing).
    m_lose = _prefix()
    for i in range(24):
        m_lose += _tool(f"l-{i}", invocation=f"l-occ-{i}", text="m" * 500, facts={"status": "ok"})
        m_lose.append({"role": "user", "content": f"u-{i}"})
    lose_calls = 0

    def count_lose(rows):
        nonlocal lose_calls
        lose_calls += 1
        return cc._context_tokens_for_messages(rows, 1.0)

    _, r_lose = emergency_address_view(
        m_lose, _request(m_lose, 100_000), rung="bodies",
        observation=_observation(m_lose), measure_candidate=count_lose, drive_root=tmp_path, task_id="source-view",
    )
    assert r_lose.status == "no_measurable_shrink" and lose_calls <= 2


def test_failed_checkpoint_does_not_publish_any_emergency_view(tmp_path, monkeypatch):
    messages = [*_prefix(), *_tool(invocation="known", facts={"status": "ok"})]
    original = deepcopy(messages)
    monkeypatch.setattr(cc, "_persist_reclaim_checkpoint", lambda *_args, **_kwargs: None)
    rebuilt, receipt = emergency_address_view(messages, _request(messages, 1), rung="bodies",
        observation=_observation(messages), drive_root=tmp_path, task_id="source-view")
    assert rebuilt == messages == original and receipt.status == "checkpoint_failed"


def test_main_emergency_measurement_uses_sealed_final_facts_without_mutating_live_usage(tmp_path, monkeypatch):
    from ouroboros import loop
    from ouroboros.context_fit import seal_task_transcript
    from ouroboros.loop_messages import append_context_facts
    from ouroboros.loop_round_limits import _run_emergency_address_pass
    from tests.test_loop_compaction import _ctx, _fit

    ctx = _ctx(tmp_path)
    ctx.messages += _tool(invocation="previously-seen", facts={"status": "ok"})
    ctx.tools._ctx._last_context_observation = _observation(ctx.messages)
    ctx.accumulated_usage["retained_fact"] = "unchanged"
    measured = []

    def measure(trial, **_kwargs):
        from ouroboros.loop_model_call import _remember_main_fit
        disposition = _fit(estimated_input=cc._context_tokens_for_messages(trial.messages, 1.0), goal=1)
        _remember_main_fit(trial, disposition)
        measured.append((trial is ctx, deepcopy(trial.messages)))
        return disposition

    monkeypatch.setattr(loop, "_measure_round_main_fit", measure)
    monkeypatch.setattr(loop, "_wrapup_global_remaining", lambda: None)
    append_context_facts(ctx)
    before = cc._context_tokens_for_messages(ctx.messages, 1.0)
    usage_before = deepcopy(ctx.accumulated_usage)
    measured.clear()
    receipt = _run_emergency_address_pass(ctx, _fit(goal=1), rung="bodies")
    assert receipt.status == "applied" and ctx.accumulated_usage == usage_before
    assert measured and not any(is_live for is_live, _rows in measured)
    # What dispatch actually prepares includes the same new host facts and seal.
    seal_task_transcript(ctx.messages)
    assert append_context_facts(ctx)
    facts_rows = [row for row in ctx.messages if row.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME]
    assert facts_rows == [ctx.messages[-1]]
    assert facts_rows[0]["content"] == ctx.accumulated_usage["_context_facts_line"]
    after = cc._context_tokens_for_messages(ctx.messages, 1.0)
    assert receipt.reclaimed_tokens == before - after
    last_trial_rows = next(rows for is_live, rows in reversed(measured) if not is_live)
    assert any(row.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME for row in last_trial_rows)
    # The applied pass keeps its round's record of the rows the first show did not count; a later
    # round's pass that changes nothing names nothing (C2 S3; Astra RV4).
    from types import SimpleNamespace
    from ouroboros import context_source_view
    from ouroboros.transcript_prefix import SIZE_PASS_ROWS_ATTR
    assert getattr(ctx.tools._ctx, SIZE_PASS_ROWS_ATTR)["round"] == ctx.round_idx
    ctx.round_idx += 1
    monkeypatch.setattr(context_source_view, "emergency_address_view", lambda messages, *_a, **_k: (messages, SimpleNamespace(
        status="no_eligible", reclaimed_tokens=0, checkpoint_ref=None, selected_unit_ids=())))
    assert _run_emergency_address_pass(ctx, _fit(goal=1), rung="bodies").status == "no_eligible"
    assert getattr(ctx.tools._ctx, SIZE_PASS_ROWS_ATTR) is None


def test_a_non_ok_outcome_keeps_its_text_while_its_record_is_shorter_than_its_body(tmp_path):
    """Audit of early stops (06.11): the error a work must act on stays verbatim in the address record while
    that unit's record is shorter than its body; a log too long to keep inline leaves only its exact reader.
    Each unit decides alone, so a short error beside a long one keeps its text inside one combined record."""
    short = _tool("short", invocation="short-error", text="ERROR: commit_message must be non-empty.",
                  facts={"status": "argument_error", "code": "TOOL_ARG_ERROR", "is_error": True})
    short[0]["tool_calls"][0]["function"]["arguments"] = json.dumps({"cmd": ["fixture"], "note": "x" * 6_000})
    long = _tool("long", invocation="long-error", facts={"status": "error", "code": "EXIT_NONZERO", "is_error": True})
    passed = _tool("passed", invocation="passed-run", facts={"status": "ok", "code": "OK", "is_error": False})
    messages = [*_prefix(), *short, *long, *passed]
    request = _request(messages, 100_000)
    rebuilt, receipt = emergency_address_view(messages, request, rung="bodies", observation=_observation(messages),
                                             drive_root=tmp_path, task_id="source-view")
    assert receipt.status == "applied" and not any(m.get("role") == "tool" for m in rebuilt)
    text = "\n".join(_visible(row) for row in _records(rebuilt))
    assert "argument_error result, verbatim:\nERROR: commit_message must be non-empty." in text
    assert "invocation long-error" in text and "CONSEQUENTIAL-TAIL" not in text  # the long log: its reader, no text
    assert text.count("result, verbatim") == 1  # neither the long error nor the ok run is copied inline
    _assert_exact_restore(tmp_path, messages, request, receipt)


@pytest.mark.parametrize("provider_refused", [False, True])
def test_a_shown_chosen_read_is_an_ordinary_shown_body_only_after_a_providers_refusal(tmp_path, provider_refused):
    """06.11: a chosen read a usable turn already showed becomes an ordinary shown body only when a provider's
    refusal started the round (BIBLE P1: a chosen read is cut only by a fact; an estimate never cuts one)."""
    read = _tool("read", invocation="chosen-read")
    read[0]["tool_calls"][0]["function"] = {"name": "read_file", "arguments": json.dumps(
        {"path": "notes.txt", "start_line": 1, "max_lines": 400})}
    other = _tool("other", invocation="other-run")
    messages = [*_prefix(), *read, *other]
    request = _request(messages, 10_000_000)  # every eligible body would go
    rebuilt, _receipt = emergency_address_view(messages, request, rung="bodies", observation=_observation(messages),
                                              drive_root=tmp_path, task_id="source-view",
                                              release_shown_chosen=provider_refused)
    kept = {m["tool_call_id"] for m in rebuilt if m.get("role") == "tool"}
    assert kept == (set() if provider_refused else {"read"})
