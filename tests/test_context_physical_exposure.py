"""Physical source exposure, restore handles and author attribution survive rewriting."""
from __future__ import annotations

import copy
from dataclasses import asdict, replace
import json
import sys
from types import SimpleNamespace

import pytest

from ouroboros import context_compaction as cc
from ouroboros.model_send_seal import EXPOSURE_ATOMS_BASIS
from tests.test_context_reclaim_materializer import _request


def source(call_id="read", text="exact evidence " * 500):
    return [{"role": "assistant", "content": "I inspected the source", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": "read_file", "arguments": '{"path": "x.py"}'}}]},
        {"role": "tool", "tool_call_id": call_id, "content": text}]


@pytest.mark.parametrize("dialect", ["function", "gigachat", "claudexor", "responses"])
def test_complete_source_survives_real_transport_syntax(dialect):
    from ouroboros.llm import LLMClient

    canonical = source(text='<img src="data:image/png;base64,iVBORw0KGgo="> ' * 500)  # a page that embeds one is text
    client = LLMClient.__new__(LLMClient)
    if dialect == "custom":
        from ouroboros.openai_chat_custom import project_function_tools_to_openai_custom, project_messages_for_openai_custom
        catalog = project_function_tools_to_openai_custom([{"type": "function", "function": {
            "name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}])
        physical = project_messages_for_openai_custom(canonical, catalog)
    elif dialect == "native":
        _system, physical = client._build_anthropic_messages(canonical)
    elif dialect == "gigachat":
        physical = client._gigachat_messages(canonical)
    elif dialect == "claudexor":
        from ouroboros.llm_messages import project_declared_system_prefix
        physical = project_declared_system_prefix({"provider": "claudexor"}, canonical)
    elif dialect == "responses":
        from ouroboros.openai_responses import input_items
        physical = input_items({"resolved_model": "m"}, canonical)
    else:
        physical = canonical
    unit = cc._atomic_units(canonical)[0]
    assert cc.exposed_context_units(canonical, physical) == ({"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256},)
    altered = copy.deepcopy(canonical)
    altered[1]["content"] = "a new result reusing the same call id"
    assert cc.exposed_context_units(altered, physical) == ()


def test_unexposed_new_result_is_not_folded_by_an_exposure_bound_view(tmp_path):
    """Both directions: a view bound to the exposure of an earlier send folds the unit that send
    showed and leaves the unit added since raw; an empty exposure folds nothing."""
    observed = source()
    current = observed + source("read", "new result " * 500)
    exposed = cc.exposed_context_units(observed, observed)
    request = replace(_request(current, 20_000), working_note="The original evidence was inspected.",
                      expected_view_revision=cc.context_reclaim_transcript_sha256(current), keep_unit_ids=())
    candidate, receipt = cc.compact_tool_history_llm(
        current, request=request, observed_messages=current, tool_schemas=[],
        fit_candidate=lambda *_: {"accepted": True}, drive_root=tmp_path, task_id="exposure", exposed_units=exposed,
    )
    assert receipt.status == "applied"
    assert candidate[1:] == current[2:]
    assert candidate[0]["role"] == "user"  # the host returns the note; it is no turn of the mind's
    assert cc._capsule_metadata(candidate[0])[1]["authorship"] == "actor"
    assert candidate[0]["content"][0]["text"].startswith("[Self-authored working note, written ")
    noted, receipt = cc.compact_tool_history_llm(
        current, request=request, observed_messages=current, tool_schemas=[],
        fit_candidate=lambda *_: {"accepted": True}, drive_root=tmp_path, task_id="exposure", exposed_units=[],
    )
    assert receipt.status == "applied" and noted[:len(current)] == current  # the note is added; nothing unshown folds
    assert len(noted) == len(current) + 1 and cc._capsule_metadata(noted[-1])[1]["authorship"] == "actor"


def test_result_bytes_do_not_prove_the_wrong_call_received_them():
    canonical = source("a", "first result") + source("b", "second result")
    canonical[2]["tool_calls"][0]["function"]["arguments"] = '{"path":"other.py"}'
    physical = copy.deepcopy(canonical)
    physical[1]["content"], physical[3]["content"] = physical[3]["content"], physical[1]["content"]
    assert cc.exposed_context_units(canonical, physical) == ()


@pytest.mark.parametrize("manifest_has_atoms", [True, False])
def test_exposure_recognizes_a_sent_unit_whose_stored_projection_was_redacted(tmp_path, monkeypatch, manifest_has_atoms):
    """The sent bytes carried a credential; observability stores a redacted projection. The
    manifest's pre-redaction content identities (hashes and counts, never the bytes) still
    recognize the unit as sent; an older manifest without them falls back to the redacted
    projection and, by construction, cannot (the trap this fixes)."""
    from ouroboros import model_send_seal
    from ouroboros.model_send_seal import persist_physical_candidate
    from ouroboros.observability import read_blob_ref, read_call_manifest_ref
    from ouroboros.tools.compact_context import record_context_view

    secret = "api_key = sk-live-ABCDEF1234567890abcdef1234567890XYZ"
    canonical = source("dump", f"config dump\n{secret}\n" + "exact evidence " * 300)
    if not manifest_has_atoms:
        monkeypatch.setattr(model_send_seal, "_exposure_atoms_manifest", lambda _candidate: {})
    persisted = persist_physical_candidate(tmp_path, task_id="exposure", attempt_id="attempt-secret",
        candidate={"messages": canonical}, candidate_facts={})
    manifest = read_call_manifest_ref(tmp_path, persisted["manifest_ref"], task_id="exposure")
    stored = json.dumps(read_blob_ref(tmp_path, manifest["full_payload_ref"]))
    assert secret not in stored and json.dumps(manifest).count(secret) == 0  # the stored custody is redacted
    if manifest_has_atoms:
        assert set(manifest["exposure_atoms"]) and all(len(key) == 64 for key in manifest["exposure_atoms"])
        assert "exact evidence" not in json.dumps(manifest["exposure_atoms"])  # identities only
    capture = SimpleNamespace(candidate_manifest_ref=persisted["manifest_ref"], attempt_id="attempt-secret")
    ctx = SimpleNamespace(task_id="exposure", drive_root=tmp_path, budget_drive_root=tmp_path)
    record_context_view(ctx, canonical, [], physical_capture=capture)
    observed = ctx._last_context_observation
    unit = cc._atomic_units(canonical)[0]
    if manifest_has_atoms:
        assert observed["exposure_basis"] == EXPOSURE_ATOMS_BASIS
        assert observed["exposed_units"] == [{"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256}]
    else:
        assert observed["exposure_basis"] == "redacted_projection"
        assert observed["exposed_units"] == []  # the legacy projection cannot prove the redacted bytes were sent
    assert observed["physical_source_status"] == "observed_projection"


@pytest.mark.parametrize("wire", ["chat", "responses"])
def test_observation_reads_exact_physical_source_and_inspection_restores_it(tmp_path, wire):
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.context_input_selection import _historical_anchor
    from ouroboros.model_send_seal import persist_physical_candidate
    from ouroboros.openai_responses import input_items
    from ouroboros.tools.compact_context import record_context_view, _compact_context

    canonical = source() + source("new", "not sent")
    sent = canonical[:2]
    candidate = ({"input": input_items({"resolved_model": "m"}, sent)} if wire == "responses" else {"messages": sent})
    persisted = persist_physical_candidate(tmp_path, task_id="exposure", attempt_id="attempt-one",
        candidate=candidate, candidate_facts={})
    capture = SimpleNamespace(candidate_manifest_ref=persisted["manifest_ref"], attempt_id="attempt-one")
    ctx = SimpleNamespace(task_id="exposure", drive_root=tmp_path, budget_drive_root=tmp_path)
    record_context_view(ctx, canonical, [], physical_capture=capture)
    observed = ctx._last_context_observation
    assert observed["physical_source_status"] == "observed_projection"
    assert observed["exposure_basis"] == EXPOSURE_ATOMS_BASIS
    assert len(observed["exposed_units"]) == 1
    anchor = _historical_anchor(ctx, observed, [tmp_path], "exposure", birth=True)
    retained = json.loads(read_actor_source_bytes(tmp_path, "exposure", anchor["source_ref"]))
    assert retained["physical_source_identity"] == persisted["manifest_ref"]
    assert retained["physical_messages"] == candidate.get("messages", candidate.get("input"))
    inspected = json.loads(_compact_context(ctx, inspect=True))
    assert [unit["exposed"] for unit in inspected["units"]] == [True, False]
    # The inventory always names the memory view's elements (C7); this context observed none.
    assert inspected["inventory"] == {"units": 2, "eligible": 2, "tokens": sum(u["tokens"] for u in inspected["units"]),
                                      "by_kind": {"memory": {"units": 0, "tokens": 0},
                                                  "tool": {"units": 2, "tokens": sum(u["tokens"] for u in inspected["units"])}}}
    first = inspected["units"][0]
    restore = {"checkpoint_ref": inspected["restore_checkpoint"], "unit_id": first["unit_id"], "raw_sha256": first["raw_sha256"]}
    messages, _ = cc._restored_source_views([restore], drive_root=tmp_path, task_id="exposure",
                                          request=_request([], 0))
    assert messages[0]["role"] == "user" and "exact evidence" in messages[0]["content"][0]["text"]
    assert cc._capsule_metadata(messages[0])[1]["retention"] == "source_view"
    record_context_view(ctx, canonical, [], physical_capture=None)
    assert ctx._last_context_observation["exposed_units"] == []


@pytest.mark.parametrize("legacy_native", [False, True], ids=["recorded", "legacy_native"])
def test_exposure_restores_through_one_continuation(tmp_path, legacy_native):
    """Adapted from PR #1449: the context-fit plan half belongs to the memory frame and is
    not part of this patch; the exposure observation must survive an owner-wait resume."""
    from ouroboros.owner_wait import continuation_state, restore_continuation_state
    from ouroboros.tools.compact_context import record_context_view
    from tests.test_owner_wait import context

    ctx = context(tmp_path)
    if legacy_native:
        messages = _folded_view(tmp_path, "A second, adjacent assistant block.")
        current = _observe_native(tmp_path, messages, legacy=True, task_id=ctx.task_id)._last_context_observation
        assert current["exposed_units"] == [_ref(unit) for unit in cc.context_units(messages, scope="dialogue")]
        # Serialize the v1 observer's actual failure mode: it saved an empty
        # proof for these complete rows, even for a pinned or pending choice.
        ctx._last_context_observation = {**current, "exposed_units": [],
                                         "exposure_basis": "source_atoms_v1_pre_redaction"}
        del ctx._last_context_observation["exposure_version"]
        ctx._inspected_context_view = copy.deepcopy(ctx._last_context_observation)
        ctx._pending_compaction = {"observed": copy.deepcopy(ctx._last_context_observation)}
    else:
        messages = source()
        record_context_view(ctx, messages, [], physical_capture=None)
        ctx._last_context_observation["exposed_units"] = list(cc.exposed_context_units(messages, messages))
    state = json.loads(json.dumps(continuation_state(ctx, messages, {}, {}, 3, [], set())))
    restored = context(tmp_path)
    assert getattr(restored, "_last_context_observation", None) is None
    restore_continuation_state(SimpleNamespace(_ctx=restored), state, [], {}, {}, set())
    if legacy_native:
        assert ctx._last_context_observation["exposed_units"] == []
        assert restored._last_context_observation == current
        assert restored._inspected_context_view == restored._pending_compaction["observed"] == current
        note = cc.context_units(messages, scope="dialogue")[0]
        _, receipt, _ = _apply_choice(restored, expected_view_revision=current["revision"],
                                      replace_note_ids=[note.unit_id])
        assert receipt.status == "applied"
    else:
        assert restored._last_context_observation == ctx._last_context_observation
        assert restored._last_context_observation["exposed_units"]


def test_inspected_child_handle_is_readable_now_and_retained_canonically(tmp_path):
    import shutil
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.tool_access_roots import resource_root_path
    from ouroboros.tools.compact_context import _compact_context, record_context_view
    from tests._source_store_helpers import read_retained_source_bytes

    canonical, child = tmp_path / "canonical", tmp_path / "child"
    ctx = SimpleNamespace(task_id="child", drive_root=child, budget_drive_root=canonical)
    record_context_view(ctx, source(), [])
    inspected = json.loads(_compact_context(ctx, inspect=True))
    ref = inspected["restore_checkpoint"]
    restore_ref = {"checkpoint_ref": ref, "unit_id": inspected["units"][0]["unit_id"],
                   "raw_sha256": inspected["units"][0]["raw_sha256"]}
    own = read_actor_source_bytes(child, "child", ref)
    assert read_actor_source_bytes(canonical, "child", ref) == own
    assert resource_root_path(ctx, ref["root"]) == child / "task_results" / "artifacts" / "child"
    assert read_retained_source_bytes(child, "child", ref) == own
    relocated = tmp_path / "relocated-child"
    shutil.move(child, relocated)
    assert read_actor_source_bytes(relocated, "child", ref) == own
    restored, _ = cc._restored_source_views([restore_ref], drive_root=relocated, task_id="child", request=_request([], 0))
    assert "exact evidence " * 500 in restored[0]["content"][0]["text"]
    original = source()
    request = replace(_request(original, 0), working_note="I kept the evidence.",
        expected_view_revision=cc.context_reclaim_transcript_sha256(original), keep_unit_ids=(),
        restore_unit_refs=(restore_ref,))
    _authored, receipt = cc.compact_tool_history_llm(original, request=request,
        drive_root=relocated, task_id="child", observed_messages=original, observed_tool_schemas=[],
        fit_candidate=lambda *_args: {"accepted": True})
    assert receipt.status == "applied" and receipt.restored_unit_refs[0]["checkpoint_ref"]["read"]
    assert read_actor_source_bytes(relocated, "child", receipt.restored_unit_refs[0]["checkpoint_ref"]) == own
    for field, value in (("kind", "unowned"), ("sha256", "0" * 64)):
        bad = copy.deepcopy(restore_ref)
        bad["checkpoint_ref"][field] = value
        _, refused = cc.compact_tool_history_llm(original,
            request=replace(request, restore_unit_refs=(bad,)), drive_root=relocated, task_id="child",
            observed_messages=original, fit_candidate=lambda *_args: {"accepted": True})
        assert refused.status == "source_unavailable"


def test_legacy_helper_capsule_with_the_retired_contract_digest_stays_readable(tmp_path):
    """A record the retired helper summarizer wrote (third-person host record, its own contract digest,
    no authorship) still validates as a capsule, so live transcripts keep rendering and restoring it;
    a digest nobody ever stamped does not."""
    current = source()
    request = _request(current, 500)
    unit = cc._atomic_units(current)[0]
    checkpoint = cc._persist_reclaim_checkpoint(current, request, cc._Selection((unit,), "l" * 64, 0),
                                                drive_root=tmp_path, task_id="legacy")
    legacy, _ = cc._capsule_message(unit, "The helper's retelling of the source.",
                                    [cc._part(unit.unit_id, unit.source_text)], checkpoint, request,
                                    label="Host memory record from a summarization helper, generation 1; exact source retained by checkpoint")
    meta = legacy["content"][0]["_context_capsule"]
    meta.pop("authorship")
    for digest, readable in ((cc._LEGACY_CAPSULE_CONTRACT_DIGEST, True), (cc._CAPSULE_CONTRACT_DIGEST, True), ("f" * 64, False)):
        meta["summary_contract_digest"] = digest
        assert (cc._capsule_metadata(legacy)[1] is not None) is readable
    meta["summary_contract_digest"] = cc._LEGACY_CAPSULE_CONTRACT_DIGEST
    restored, _ = cc._restored_source_views([{"checkpoint_ref": checkpoint, "unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256}],
                                            drive_root=tmp_path, task_id="legacy", request=request)
    assert "exact evidence" in restored[0]["content"][0]["text"]


DEEP_KEY = "unencodable_here"


def _unencodable_here(monkeypatch):
    """This reader's encoder fails on the decoded sentinel value only, as it really does for nesting its decoder
    still accepts near the stack limit (that band is reproduced in the real loop, not here). The raw JSON text,
    its decoding and the transcript's unit hashing stay real."""
    encode = cc._canonical_bytes

    def canonical_bytes(value):
        caller = sys._getframe(1)
        if (caller.f_code.co_name == "add" and caller.f_back.f_code is cc._source_atoms.__code__
                and any(isinstance(part, dict) and DEEP_KEY in part for part in value)):
            raise RecursionError("maximum recursion depth exceeded while encoding a JSON object")
        return encode(value)

    monkeypatch.setattr(cc, "_canonical_bytes", canonical_bytes)


def _unencodable(part, value, *, two_calls=False):
    """One unit whose call arguments or result decode to the sentinel; ``two_calls`` puts a healthy call beside it."""
    rows = source("deep", "plain result")
    if part == "arguments":
        rows[0]["tool_calls"][0]["function"]["arguments"] = json.dumps({"path": value, DEEP_KEY: 1})
    else:
        rows[1]["content"] = json.dumps({DEEP_KEY: value})
    if two_calls:
        rows[0]["tool_calls"].insert(0, {"id": "fine", "type": "function",
                                         "function": {"name": "read_file", "arguments": '{"path": "fine.py"}'}})
        rows.insert(1, {"role": "tool", "tool_call_id": "fine", "content": "fine result"})
    return rows


def _ref(unit):
    return {"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256}


@pytest.mark.parametrize("two_calls", [False, True], ids=["call_with_text", "two_calls"])
@pytest.mark.parametrize("part", ["arguments", "result"])
def test_a_part_this_reader_cannot_encode_leaves_its_whole_unit_unproven(monkeypatch, part, two_calls):
    """Neither the unit's healthy atoms nor a marker on the sent side prove it: the same send (the in-memory and
    live readers see the marker on both sides) and a send with other content in that part both leave it unexposed,
    while the healthy neighbour stays exposed and the transcript is untouched."""
    _unencodable_here(monkeypatch)
    canonical = source("near", "neighbour evidence") + _unencodable(part, "x.py", two_calls=two_calls)
    before = copy.deepcopy(canonical)
    near, deep = cc.context_units(canonical, scope="dialogue")
    assert deep.end == len(canonical) - 1
    assert cc._source_atoms(canonical)[cc.UNENCODABLE_SOURCE_ATOM] == (2 if part == "arguments" else 1)
    other = source("near", "neighbour evidence") + _unencodable(part, "other.py", two_calls=two_calls)
    for label, sent in (("other content", other), ("same send", canonical)):
        assert cc.exposed_context_units(canonical, sent) == (_ref(near),), label
        assert cc.exposed_context_units(canonical, sent) == (_ref(near),), label
    assert canonical == before


def test_a_send_record_keeps_only_real_digests_and_a_marker_only_send_records_none(tmp_path, monkeypatch):
    """The persisted identities are sha256/count only: the marker is filtered before the empty check, so a send
    whose only parts are unencodable records no atoms and the view falls back to the redacted projection, which
    proves nothing either; the healthy neighbour of a mixed send is proven from the recorded atoms."""
    from ouroboros import model_send_seal
    from ouroboros.model_send_seal import persist_physical_candidate
    from ouroboros.observability import read_call_manifest_ref
    from ouroboros.tools.compact_context import record_context_view

    _unencodable_here(monkeypatch)
    ctx = SimpleNamespace(task_id="exposure", drive_root=tmp_path, budget_drive_root=tmp_path)

    def recorded(messages, attempt_id):
        persisted = persist_physical_candidate(tmp_path, task_id="exposure", attempt_id=attempt_id,
                                               candidate={"messages": messages}, candidate_facts={})
        record_context_view(ctx, messages, [], physical_capture=SimpleNamespace(
            candidate_manifest_ref=persisted["manifest_ref"], attempt_id=attempt_id))
        return read_call_manifest_ref(tmp_path, persisted["manifest_ref"], task_id="exposure"), ctx._last_context_observation

    mixed = source("near", "neighbour evidence") + _unencodable("result", "x.py")
    manifest, observed = recorded(mixed, "attempt-mixed")
    atoms = cc._source_atoms(mixed)
    assert atoms[cc.UNENCODABLE_SOURCE_ATOM] == 1
    del atoms[cc.UNENCODABLE_SOURCE_ATOM]
    assert manifest["exposure_atoms"] == dict(atoms) and manifest["exposure_atoms_basis"] == EXPOSURE_ATOMS_BASIS
    assert all(len(key) == 64 and set(key) <= set("0123456789abcdef") for key in manifest["exposure_atoms"])
    assert observed["exposure_basis"] == EXPOSURE_ATOMS_BASIS
    assert observed["exposed_units"] == [_ref(cc.context_units(mixed, scope="dialogue")[0])]

    lone = _unencodable("arguments", "x.py")
    lone[0]["content"] = ""  # no text: the call and its result are the unit's only parts
    assert set(cc._source_atoms(lone)) == {cc.UNENCODABLE_SOURCE_ATOM}
    assert model_send_seal._exposure_atoms_manifest({"messages": lone}) == {}
    manifest, observed = recorded(lone, "attempt-lone")
    assert "exposure_atoms" not in manifest
    assert observed["exposure_basis"] == "redacted_projection" and observed["exposed_units"] == []
    assert observed["physical_source_status"] == "observed_projection"


@pytest.mark.parametrize("shape", ["truncated", "balanced"])
@pytest.mark.parametrize("part", ["arguments", "result"])
def test_a_part_nesting_past_the_decoder_is_its_own_raw_text(part, shape):
    """Real decoder depth: the raw text is the part's identity, so the whole part is exposed by its own bytes and
    one bracket fewer is not; no marker is needed and the transcript is unchanged."""
    depth = 1_000_000  # exceeds decoder limits measured on CPython 3.10, 3.12 and 3.14
    deep = '{"path": ' + ("[" * depth if shape == "truncated" else "[" * depth + "]" * depth + "}")
    with pytest.raises(RecursionError):
        json.loads(deep)

    def transcript(text):
        rows = source("deep", "plain result")
        if part == "arguments":
            rows[0]["tool_calls"][0]["function"]["arguments"] = text
        else:
            rows[1]["content"] = text
        return rows

    canonical = transcript(deep)
    before = copy.deepcopy(canonical)
    assert cc.UNENCODABLE_SOURCE_ATOM not in cc._source_atoms(canonical)
    assert cc.exposed_context_units(canonical, transcript(deep)) == (_ref(cc._atomic_units(canonical)[0]),)
    fewer = deep.replace("[", "", 1)
    assert cc.exposed_context_units(canonical, transcript(fewer)) == ()
    assert canonical == before


def test_structured_sent_input_nesting_past_this_encoder_is_counted_without_failing_the_reader():
    """A sent part with no raw text (native structured input) nesting past the encoder is one marker per atom it
    enters; the reader stays total and the healthy canonical unit is still proven by its own atoms."""
    nested: list = []
    for _ in range(1_000_000):  # exceeds measured encoder depths; built iteratively, never compared or copied here
        nested = [nested]
    canonical = source()
    sent = canonical + [
        {"role": "assistant", "content": [{"type": "tool_use", "id": "deep", "name": "read_file", "input": {"path": nested}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "deep", "content": "ok"}]},
    ]
    atoms = cc._source_atoms(sent)
    assert atoms[cc.UNENCODABLE_SOURCE_ATOM] == 2  # the call and its result, which names the call
    assert cc.exposed_context_units(canonical, sent) == (_ref(cc._atomic_units(canonical)[0]),)


def test_normalized_malformed_arguments_prove_exposure_and_a_dropped_reasoning_field_is_only_named():
    """D3b with G33's full delivery: the strict-JSON projection of malformed, non-object, NaN or non-string
    arguments is the call's own identity on the wire and a different payload is not. A reasoning_content a
    strict-server recovery dropped (synthetic label M) neither proves nor withholds the unit; the send names it."""
    from ouroboros.llm_messages import normalize_replayed_tool_call_arguments
    from ouroboros.model_send_seal import replay_field_exposure

    canonical = source("call-1", "TOOL_ARG_ERROR")
    canonical[0]["reasoning_content"] = "Synthetic label M."
    canonical[0]["tool_calls"][0]["function"]["arguments"] = '{"path": "a.py'
    before = copy.deepcopy(canonical)
    [unit] = cc.context_units(canonical, scope="dialogue")

    sent = normalize_replayed_tool_call_arguments(canonical)
    assert sent[0]["tool_calls"][0]["function"]["arguments"] == '{"raw": "{\\"path\\": \\"a.py"}'
    assert sent[0]["reasoning_content"] == canonical[0]["reasoning_content"] and canonical == before
    assert cc.exposed_context_units(canonical, sent) == (_ref(unit),)

    dropped = copy.deepcopy(sent)
    dropped[0].pop("reasoning_content")
    assert cc.exposed_context_units(canonical, dropped) == (_ref(unit),)
    assert replay_field_exposure(canonical, cc._source_atoms(sent)) == (_ref(unit),)
    assert replay_field_exposure(canonical, cc._source_atoms(dropped)) == ({**_ref(unit), "replay_field": "omitted"},)
    # The same call ID with the result cut short or absent is no delivery of this unit.
    for damage in ("cut", "absent"):
        broken = copy.deepcopy(dropped)
        if damage == "cut":
            broken[1]["content"] = "TOOL_ARG_ERR"
        else:
            broken.pop()
        assert cc.exposed_context_units(canonical, broken) == (), damage

    # Non-dict and NaN arguments also match their normalized wire projection.
    for raw_args in ("[1, 2]", '{"x": NaN}'):
        canon2 = source("call-2", "TOOL_ARG_ERROR")
        canon2[0]["tool_calls"][0]["function"]["arguments"] = raw_args
        [u2] = cc.context_units(canon2, scope="dialogue")
        sent2 = normalize_replayed_tool_call_arguments(canon2)
        assert cc.exposed_context_units(canon2, sent2) == (_ref(u2),)

    # Negative direction: a different malformed string does NOT prove the canonical unit exposed.
    different = copy.deepcopy(sent)
    different[0]["tool_calls"][0]["function"]["arguments"] = '{"raw": "{\\"path\\": \\"other.py"}'
    assert cc.exposed_context_units(canonical, different) == ()
    # A lost argument under the same call ID: the cut '{"path":"A' never stands in for '{"path":"B'.
    cut = source("call-1", "TOOL_ARG_ERROR")
    cut[0]["tool_calls"][0]["function"]["arguments"] = '{"path":"A'
    other = copy.deepcopy(cut)
    other[0]["tool_calls"][0]["function"]["arguments"] = '{"path":"B'
    [cut_unit] = cc.context_units(cut, scope="dialogue")
    assert cc.exposed_context_units(cut, normalize_replayed_tool_call_arguments(cut)) == (_ref(cut_unit),)
    assert cc.exposed_context_units(cut, normalize_replayed_tool_call_arguments(other)) == ()

    # Non-string canonical arguments (None, list) also match their normalized wire projections (INFO-1).
    for non_str in (None, [1, 2]):
        canon_ns = source("call-ns", "ok")
        canon_ns[0]["tool_calls"][0]["function"]["arguments"] = non_str
        [u_ns] = cc.context_units(canon_ns, scope="dialogue")
        assert cc.exposed_context_units(canon_ns, normalize_replayed_tool_call_arguments(canon_ns)) == (_ref(u_ns),)


@pytest.mark.parametrize("dialect", ["chat", "native"])
@pytest.mark.parametrize("lose_representation", [False, True], ids=["literal", "projection-loss"])
def test_identical_wire_arguments_prove_only_the_represented_unit(monkeypatch, dialect, lose_representation):
    """An ordinary literal and an unrepresentable source produce the same wire value, not the same evidence."""
    from ouroboros import llm_messages

    expected = {"raw": "<unrepresentable nested arguments>"}
    arguments = expected.copy()
    if lose_representation:
        arguments = ["synthetic value neither serializer can represent"]
        strict = llm_messages._strict_json_dumps
        monkeypatch.setattr(llm_messages, "_strict_json_dumps",
                            lambda value: None if value == arguments else strict(value))

        def synthetic_repr(value):
            if value == arguments:
                raise RecursionError("synthetic repr failure")
            return repr(value)

        monkeypatch.setattr(llm_messages, "repr", synthetic_repr, raising=False)

    neighbour, target = source("near", "neighbour evidence"), source("target", "plain result")
    target[0]["tool_calls"][0]["function"]["arguments"] = arguments
    view = neighbour + target
    near, unit = cc.context_units(view, scope="dialogue")
    if dialect == "native":
        from ouroboros.llm import LLMClient
        from ouroboros.llm_anthropic import anthropic_exposed_units, anthropic_wire_exposure

        _system, physical = LLMClient.__new__(LLMClient)._build_anthropic_messages(view)
        assert physical[-2]["content"][-1]["input"] == expected
        exposed = anthropic_exposed_units(view, anthropic_wire_exposure(physical))
    else:
        physical = llm_messages.normalize_replayed_tool_call_arguments(view)
        assert physical[2]["tool_calls"][0]["function"]["arguments"] == json.dumps(expected)
        exposed = cc.exposed_context_units(view, physical)
    assert exposed == ((_ref(near),) if lose_representation else (_ref(near), _ref(unit)))


@pytest.mark.parametrize("dialect", ["string", "native", "object"])
@pytest.mark.parametrize("repeated", ['{"accent": "teal", "accent": "ochre"}',
                                      '{"shade": {"tone": "coral", "tone": "amber"}}'], ids=["top", "nested"])
def test_a_repeated_json_key_is_proven_only_by_the_whole_string(dialect, repeated):
    """A string lane sends arguments that repeat a key whole; an object lane sends the object JSON keeps, without the
    earlier value. Only the whole string proves that call; a literal equal to the kept object proves only itself."""
    from ouroboros.llm import LLMClient

    kept = json.loads(repeated)
    literal, target = source("literal", "neighbour evidence"), source("repeated", "plain result")
    literal[0]["tool_calls"][0]["function"]["arguments"] = json.dumps(kept)
    target[0]["tool_calls"][0]["function"]["arguments"] = repeated
    view = literal + target
    before = copy.deepcopy(view)
    shown, unit = cc.context_units(view, scope="dialogue")
    client = LLMClient.__new__(LLMClient)
    if dialect == "string":
        compatible = {"provider": "openai-compatible", "resolved_model": "example-model",
                      "supports_openrouter_extensions": False}
        physical = LLMClient()._build_remote_kwargs(compatible, copy.deepcopy(view), "low", 128, "auto", None, None,
                                                    skip_capability_fetch=True)["messages"]
        assert physical[2]["tool_calls"][0]["function"]["arguments"] == repeated  # the sender keeps the bytes
        exposed = cc.exposed_context_units(view, physical)
        for stand_in in (json.dumps(kept), json.dumps({"raw": repeated})):  # literals equal to an object or fallback
            altered = copy.deepcopy(physical)
            altered[2]["tool_calls"][0]["function"]["arguments"] = stand_in
            assert cc.exposed_context_units(view, altered) == (_ref(shown),)
    elif dialect == "native":
        from ouroboros.llm_anthropic import anthropic_exposed_units, anthropic_wire_exposure

        _system, physical = client._build_anthropic_messages(view)
        assert [row["content"][-1]["input"] for row in physical[::2]] == [kept, kept]  # the sender is unchanged
        exposed = anthropic_exposed_units(view, anthropic_wire_exposure(physical))
    else:
        physical = client._gigachat_messages(view)
        assert [row["function_call"]["arguments"] for row in physical[::2]] == [kept, kept]
        exposed = cc.exposed_context_units(view, physical)
    assert exposed == ((_ref(shown), _ref(unit)) if dialect == "string" else (_ref(shown),))
    assert view == before


def _folded_view(root, text, *, legacy=False):
    """A folded note, then a later call whose visible words are ``text``. ``legacy``: the note as a work saved before
    notes returned as host rows still holds it (an ``assistant`` row under the old label, ``_undated``), beside which a
    native route coalesces the call into one turn."""
    from tests._working_notes import _undated

    original = source()
    request = replace(_request(original, 20_000), working_note="The previous reads prove the ordinary case.",
                      expected_view_revision=cc.context_reclaim_transcript_sha256(original), keep_unit_ids=())
    noted, receipt = cc.compact_tool_history_llm(original, request=request, observed_messages=original,
        observed_tool_schemas=[], fit_candidate=lambda *_: {"accepted": True}, drive_root=root, task_id="joined")
    assert receipt.status == "applied" and len(noted) == 1 and noted[0]["role"] == "user"
    call = source("next", "a later outcome from the tool " * 200)
    call[0]["content"] = text
    return [_undated(noted[0]) if legacy else noted[0]] + call


def _observe_prepared(root, view, sent, *, task_id="joined", legacy_basis=None):
    from ouroboros.model_send_seal import persist_physical_candidate
    from ouroboros.tools.compact_context import record_context_view

    facts = {} if legacy_basis is None else {"exposure_facts": {
        "exposure_atoms_basis": legacy_basis, "exposure_atoms": dict(cc._source_atoms(sent)),
    }}
    saved = persist_physical_candidate(root, task_id=task_id, attempt_id="prepared-fold",
                                      candidate=sent if isinstance(sent, dict) else {"messages": sent}, candidate_facts=facts)
    ctx = SimpleNamespace(task_id=task_id, drive_root=root, budget_drive_root=root)
    capture = SimpleNamespace(candidate_manifest_ref=saved["manifest_ref"], attempt_id="prepared-fold")
    record_context_view(ctx, view, [], physical_capture=capture)
    return ctx


@pytest.mark.parametrize(("field", "value"), [
    ("reasoning", "synthetic prior thought"),
    ("reasoning_details", [{"type": "reasoning.text", "text": "synthetic prior detail"}]),
    ("reasoning_content", "synthetic prior trace"),
], ids=["reasoning", "details", "content"])
def test_a_dropped_reasoning_carrier_is_named_and_never_withholds_the_fold(tmp_path, field, value):
    """The strict retry drops a prior turn's carrier; its complete text, call and long result (a synthetic list of
    paints) still prove the unit. Inspect, the stored receipt and a restored older observation name the omission."""
    from ouroboros.context_source_view import restore_context_exposure
    from ouroboros.llm import LLMClient
    from ouroboros.tools.compact_context import _compact_context, fold_receipt_facts

    paints = ", ".join(["teal", "coral", "ochre", "umber", "viridian", "madder", "sienna", "ultramarine"] * 120)
    view = source("affected", paints) + source("whole", "A separately complete result. " * 200)
    view[0][field] = value
    affected, whole = cc.context_units(view, scope="dialogue")
    before = copy.deepcopy(view)
    kept = _observe_prepared(tmp_path / "kept", view, copy.deepcopy(view))
    assert kept._last_context_observation["exposed_units"] == [_ref(affected), _ref(whole)]
    _, receipt, _ = _apply_choice(kept, fold_last_n=2)
    assert receipt.status == "applied" and receipt.replay_fields is None

    stripped = LLMClient._strip_openrouter_roundtrip_metadata(view)
    assert field not in stripped[0]
    omitted = _observe_prepared(tmp_path / "omitted", view, stripped)
    named = [{**_ref(affected), "replay_field": "omitted"}, _ref(whole)]
    assert omitted._last_context_observation["exposed_units"] == named
    rows = {row["unit_id"]: row for row in json.loads(_compact_context(omitted, inspect=True))["units"]}
    assert rows[affected.unit_id]["exposed"] and rows[affected.unit_id]["replay_field"] == "omitted"
    assert rows[whole.unit_id]["exposed"] and "replay_field" not in rows[whole.unit_id]
    candidate, receipt, _ = _apply_choice(omitted, fold_last_n=2)
    assert receipt.status == "applied" and candidate != view and view == before
    assert receipt.replay_fields == {affected.unit_id: "omitted"}
    bodies = fold_receipt_facts(view, candidate, asdict(receipt))["bodies_removed"]
    assert [body.get("replay_field") for body in bodies] == ["omitted", None]
    assert json.dumps(value) not in json.dumps(asdict(receipt)) + json.dumps(bodies)  # only the fact, never its value

    omitted._last_context_observation["exposure_version"] = 2  # an older proof is read again on restore
    omitted._last_context_observation["exposed_units"] = [_ref(whole)]
    restore_context_exposure(omitted, view)
    assert omitted._last_context_observation["exposed_units"] == named


@pytest.mark.parametrize("flat,details,remaining", [
    ("alpha-beta", [{"type": "reasoning.text", "text": "alpha-"}, {"type": "reasoning.text", "text": "beta"}], True),
    (None, None, True), ("", [], True), ("alpha-beta", [{"type": "reasoning.text", "text": "alpha-"}], False),
], ids=["exact-duplicate", "null", "empty", "distinct"])
def test_openrouter_reasoning_copy_and_empty_slots_name_only_a_real_omission(tmp_path, flat, details, remaining):
    from ouroboros.llm import LLMClient

    view = source("roundtrip")
    view[0].update(reasoning=flat, reasoning_details=details)
    [unit] = cc.context_units(view, scope="dialogue")
    target = {"provider": "openrouter", "resolved_model": "example/model", "supports_openrouter_extensions": True}
    sent = LLMClient()._build_remote_kwargs(target, copy.deepcopy(view), "low", 128, "auto", None, None,
                                             skip_capability_fetch=True)["messages"]
    if flat == "alpha-beta":
        assert ("reasoning" not in sent[0]) is remaining
    kept = _observe_prepared(tmp_path / "prepared", view, sent)
    assert kept._last_context_observation["exposed_units"] == [_ref(unit)]
    assert _apply_choice(kept, fold_last_n=1)[1].status == "applied"
    missing = copy.deepcopy(sent)
    missing[0].pop("reasoning", None)
    if not details:
        missing[0].pop("reasoning_details", None)
    partial = _observe_prepared(tmp_path / "partial", view, missing)
    assert partial._last_context_observation["exposed_units"] == [
        _ref(unit) if remaining else {**_ref(unit), "replay_field": "omitted"}]
    assert _apply_choice(partial, fold_last_n=1)[1].status == "applied"
    if details:
        missing[0].pop("reasoning_details")
        stripped = _observe_prepared(tmp_path / "stripped", view, missing)
        assert stripped._last_context_observation["exposed_units"] == [{**_ref(unit), "replay_field": "omitted"}]
        candidate, receipt, _ = _apply_choice(stripped, fold_last_n=1)
        assert receipt.status == "applied" and candidate != view and receipt.replay_fields == {unit.unit_id: "omitted"}


@pytest.mark.parametrize("lane", ["compatible", "openrouter", "native"])
def test_a_route_only_block_never_costs_the_shown_proof_of_its_unit(tmp_path, lane):
    """A known thinking block (synthetic, with a signature) is route-only: the compatible and native lanes drop it and
    name it omitted, OpenRouter replays it; the shown text, call and complete result prove the unit on every lane."""
    from ouroboros.llm import LLMClient

    view = [{"role": "user", "content": "Inspect both sources."}, *source("near", "neighbour evidence"), *source("structured")]
    view[3]["content"] = [{"type": "thinking", "thinking": "teal, coral, ochre", "signature": "synthetic-signature"},
                          {"type": "text", "text": "I inspected the source"}]
    near, structured = cc.context_units(view, scope="dialogue")
    before = copy.deepcopy(view)

    def no_thinking(physical):
        assert not any(block["type"] == "thinking" for row in physical for block in row["content"])

    if lane == "native":
        ctx = _observe_native(tmp_path, view, wire_edit=no_thinking)
    else:
        target = {"provider": "openrouter", "resolved_model": "example/model", "supports_openrouter_extensions": True}
        if lane == "compatible":
            target = {"provider": "openai-compatible", "resolved_model": "example-model",
                      "supports_openrouter_extensions": False}
        sent = LLMClient()._build_remote_kwargs(target, copy.deepcopy(view), "low", 128, "auto", None, None,
                                                 skip_capability_fetch=True)["messages"]
        assert [block["type"] for block in sent[3]["content"]] == (
            ["thinking", "text"] if lane == "openrouter" else ["text"])
        ctx = _observe_prepared(tmp_path, view, sent)
    shown = _ref(structured) if lane == "openrouter" else {**_ref(structured), "replay_field": "omitted"}
    assert ctx._last_context_observation["exposed_units"] == [_ref(near), shown]
    candidate, receipt, _ = _apply_choice(ctx, fold_last_n=1)
    assert receipt.status == "applied" and candidate != view and view == before
    assert receipt.replay_fields == (None if lane == "openrouter" else {structured.unit_id: "omitted"})


@pytest.mark.parametrize("case", ["kept", "omitted", "legacy", "untyped-visible"])
def test_a_typeless_thought_is_optional_in_the_ordered_chat_proof(tmp_path, case):
    from ouroboros.llm import LLMClient

    view = source("structured")
    thought = {"thought": True, "text": "A synthetic planning label."}
    display = {"type": "text", "text": "I inspected the swatch."}
    target = {"provider": "openai-compatible", "resolved_model": "fixture-model",
              "usage_model": "fixture-model", "supports_openrouter_extensions": False,
              "supports_generation_cost": False}
    client = LLMClient(api_key="fixture")
    reply = {**view[0], "content": [thought, display]}
    normalized, _ = client._normalize_remote_response(
        {"choices": [{"message": reply, "finish_reason": "tool_calls"}]}, target, skip_cost_fetch=True)
    assert normalized["content"] == [thought, display]
    view[0] = normalized
    if case == "untyped-visible":
        view[0]["content"] = [*normalized["content"], {"description": "A second visible swatch."}]
    [unit] = cc.context_units(view, scope="dialogue")
    sent = client._build_remote_kwargs(target, copy.deepcopy(view), "low", 128, "auto", None, None,
                                      skip_capability_fetch=True)["messages"]
    assert thought in sent[0]["content"]  # the actual compatible shaper does not delete this shape
    if case != "kept":
        sent[0]["content"] = [display]  # compare a wire copy that did not carry the optional part
    legacy_basis = "source_atoms_v1_pre_redaction" if case == "legacy" else None
    ctx = _observe_prepared(tmp_path, view, sent, legacy_basis=legacy_basis)
    state = {"omitted": "omitted", "legacy": "unknown"}.get(case)
    assert ctx._last_context_observation["exposed_units"] == (
        [] if case == "untyped-visible" else [{**_ref(unit), **({"replay_field": state} if state else {})}])
    _, receipt, _ = _apply_choice(ctx, fold_last_n=1)
    assert receipt.status == ("selection_not_exposed" if case == "untyped-visible" else "applied")
    assert receipt.replay_fields == ({unit.unit_id: state} if state else None)


@pytest.mark.parametrize("damage", ["none", "unknown_block_dropped", "result_shortened"])
def test_a_shown_unknown_block_or_a_short_result_still_withholds_the_unit(damage):
    """A known reasoning block with text is route-only and its text is never shown text; a shown block of a type no
    reader knows (synthetic) and a shortened result body are content, so losing either leaves the unit unproven."""
    view = source("near", "neighbour evidence") + source("structured")
    view[2]["content"] = [{"type": "reasoning", "text": "synthetic plan"}, {"type": "text", "text": "I inspected the source"}]
    if damage == "unknown_block_dropped":
        view[2]["content"].insert(0, {"type": "x-synthetic-figure", "caption": "teal square"})
    near, structured = cc.context_units(view, scope="dialogue")
    sent = copy.deepcopy(view)
    sent[2]["content"] = [{"type": "text", "text": "I inspected the source"}]  # the wire kept only the shown text
    if damage == "result_shortened":
        sent[3]["content"] = sent[3]["content"][:-15]
    assert cc.exposed_context_units(view, sent) == ((_ref(near), _ref(structured)) if damage == "none" else (_ref(near),))


@pytest.mark.parametrize("damage", ["none", "shown_text_dropped"])
def test_the_native_text_made_of_a_reasoning_block_is_never_required(damage):
    """The Anthropic adapter turns a known reasoning block with text (synthetic) into a text block; the wire stays as it
    is, the proof needs only the shown text, call and result in order, and losing the shown text still withholds it."""
    from ouroboros.anthropic_native_custody import anthropic_replay_scope
    from ouroboros.llm import LLMClient
    from ouroboros.llm_anthropic import anthropic_exposed_units, anthropic_wire_exposure

    view = [{"role": "user", "content": "Inspect the source."}, *source("structured")]
    view[1]["content"] = [{"type": "reasoning", "text": "synthetic plan"}, {"type": "text", "text": "I inspected the source"}]
    [unit] = cc.context_units(view, scope="dialogue")
    with anthropic_replay_scope():
        _system, physical = LLMClient.__new__(LLMClient)._build_anthropic_messages(view, None)
    assert "synthetic plan" in json.dumps(physical)
    if damage == "shown_text_dropped":
        for row in physical:
            row["content"] = [block for block in row["content"] if block.get("text") != "I inspected the source"]
    assert anthropic_exposed_units(view, anthropic_wire_exposure(physical)) == (
        (_ref(unit),) if damage == "none" else ())


@pytest.mark.parametrize(("dropped", "proof"), [(None, {}), (0, {"replay_field": "omitted"}), (2, None)],
                         ids=["whole", "route_only_copy_absent", "shown_copy_absent"])
def test_a_shown_block_and_a_route_only_one_of_the_same_bytes_keep_their_own_places(tmp_path, dropped, proof):
    """The Anthropic adapter makes a reasoning block's text (synthetic) into a text block, here with the very bytes of a
    shown one. The shown block is proven at its own place, beside the other copy or alone; the route-only copy, sent
    before the rest of the text, never stands in for it."""
    words = "The swatch is teal."
    view = [{"role": "user", "content": "Inspect the source."}, *source("structured")]
    view[1]["content"] = [{"type": "reasoning", "text": words}, {"type": "text", "text": "I inspected it. "},
                          {"type": "text", "text": words}]
    [unit] = cc.context_units(view, scope="dialogue")

    def edit(physical):
        blocks = physical[1]["content"]
        assert [block.get("text") for block in blocks] == [words, "I inspected it. ", words, None]
        if dropped is not None:
            del blocks[dropped]

    ctx = _observe_native(tmp_path, view, wire_edit=edit)
    assert ctx._last_context_observation["exposed_units"] == ([] if proof is None else [{**_ref(unit), **proof}])


def test_one_copy_of_bytes_a_shown_block_and_a_route_only_one_beside_it_share_proves_neither(tmp_path):
    """Here the route-only block (synthetic) lies right before the shown one of its bytes, with nothing sent between
    them. Both copies prove the unit; dropping either leaves the same wire, so that one copy proves nothing."""
    words = "The swatch is teal."
    view = [{"role": "user", "content": "Inspect the source."}, *source("structured")]
    view[1]["content"] = [{"type": "text", "text": "I inspected it. "}, {"type": "reasoning", "text": words},
                          {"type": "text", "text": words}]
    [unit] = cc.context_units(view, scope="dialogue")
    wires = {}

    def exposed(dropped):
        def edit(physical):
            blocks = physical[1]["content"]
            assert [block.get("text") for block in blocks] == ["I inspected it. ", words, words, None]
            if dropped is not None:
                del blocks[dropped]
            wires[dropped] = copy.deepcopy(physical)

        return _observe_native(tmp_path / str(dropped), view, wire_edit=edit)._last_context_observation["exposed_units"]

    assert exposed(None) == [_ref(unit)]
    assert exposed(1) == exposed(2) == [] and wires[1] == wires[2]


NATIVE = {"provider": "anthropic", "base_url": "https://native.example/v1", "resolved_model": "test-model"}


def _exposed(root, lane, view, sent=None):
    """The units of ``view`` proven by what a lane's real encoder makes of ``sent`` (all of ``view`` by default). Direct
    Anthropic is the turn's own route (``replay``) or another model's; ``live`` is the delivered canonical rows."""
    from ouroboros.llm import LLMClient
    from ouroboros.openai_responses import input_items

    sent = copy.deepcopy(view if sent is None else sent)
    if lane == "live":
        return list(cc.exposed_context_units(view, sent))
    if lane in ("replay", "anthropic"):
        target = NATIVE if lane == "replay" else {**NATIVE, "resolved_model": "other-model"}
        return _observe_native(root, view, sent=sent, target=target)._last_context_observation["exposed_units"]
    if lane == "responses":
        payload = {"input": input_items({"resolved_model": "m"}, sent)}
    elif lane == "gigachat":
        payload = {"messages": LLMClient._gigachat_messages(sent)}
    else:
        target = {"provider": lane, "resolved_model": "example-model", "supports_openrouter_extensions": False}
        payload = {"messages": LLMClient()._build_remote_kwargs(target, sent, "low", 128, "auto", None, None,
                                                                skip_capability_fetch=True)["messages"]}
    return _observe_prepared(root, view, payload)._last_context_observation["exposed_units"]


@pytest.mark.parametrize("said", ["text", "text_and_caption"])
@pytest.mark.parametrize("lane", ["openai-compatible", "deepseek", "gigachat", "anthropic", "responses"])
def test_a_part_without_a_type_is_proven_where_the_lane_sends_all_it_says(tmp_path, lane, said):
    """A reply part that names no type (synthetic) says its text. The compatible lane sends the part as it is; DeepSeek,
    GigaChat and direct Anthropic flatten it to that text, so anything else it says is lost there; Responses sends no
    such part."""
    view = [{"role": "user", "content": "Inspect the source."}, *source("bare")]
    view[1]["content"] = [{"text": "I inspected ", **({"caption": "teal square"} if said == "text_and_caption" else {})},
                          {"type": "text", "text": "the source"}]
    [unit] = cc.context_units(view, scope="dialogue")
    whole = lane == "openai-compatible" or said == "text" and lane != "responses"
    assert _exposed(tmp_path, lane, view) == ([_ref(unit)] if whole else [])


@pytest.mark.parametrize("body", ["", "(no tool output)", '{"accent": "teal"}', "A plain teal swatch."],
                         ids=["empty", "literal", "document", "text"])
def test_a_serial_lane_result_is_proven_by_its_own_document_alone(tmp_path, body):
    """GigaChat takes every result as a JSON document: its encoder wraps plain and empty text and passes JSON unchanged.
    A result is proven by exactly that document, so an empty one and the words other lanes put in its place never stand
    for each other."""
    view = [{"role": "user", "content": "Inspect the source."}, *source("serial", body)]
    [unit] = cc.context_units(view, scope="dialogue")
    assert _exposed(tmp_path / "own", "gigachat", view) == [_ref(unit)]
    for other in {"", "(no tool output)"} - {body}:
        assert _exposed(tmp_path / f"other-{len(other)}", "gigachat", view, [view[0], *source("serial", other)]) == []


def _consumed_native(shown):
    """A finished direct-Anthropic turn (synthetic) and the later reply that consumed its exact blocks: thinking, text
    and a call, with what ``shown`` adds to the text and call its canonical row holds (``text_after_call``: the same
    words, part of them shown after the call)."""
    from ouroboros.anthropic_native_custody import (ANTHROPIC_CONSUMED_RECEIPTS_KEY, ANTHROPIC_NATIVE_RECEIPT_KEY,
                                                     retain_native_assistant_content)

    rows = source("next", "a later outcome from the tool")
    text, page = rows[0]["content"], {"title": "Teal swatch", "url": "https://swatch.example/teal"}
    citations = [{"type": "web_search_result_location", "cited_text": "teal", **page}] if shown == "citation" else []
    searched = [{"type": "server_tool_use", "id": "server", "name": "web_search", "input": {"query": "teal"}},
                {"type": "web_search_tool_result", "tool_use_id": "server",
                 "content": [{"type": "web_search_result", **page}]}] if shown == "server_tool" else []
    blocks = [
        {"type": "thinking", "thinking": "synthetic native thought", "signature": "synthetic-signature"},
        {"type": "text", "text": text[:12], "citations": citations}, *searched, {"type": "text", "text": text[12:]},
        {"type": "tool_use", "id": "next", "name": "read_file", "input": {"path": "x.py"}, "caller": {"type": "direct"}},
    ]
    if shown == "text_after_call":
        blocks[-2:] = blocks[:-3:-1]
    rows[0] = retain_native_assistant_content(rows[0], blocks, NATIVE)
    receipt = rows[0][ANTHROPIC_NATIVE_RECEIPT_KEY]
    later = {"role": "assistant", "content": "A later reply on the same route.",
             ANTHROPIC_CONSUMED_RECEIPTS_KEY: [receipt["content_sha256"]]}
    if shown == "damaged_receipt":
        receipt["content_json"] += " "
    return [*rows, later]


@pytest.mark.parametrize("shown", ["its_row", "server_tool", "citation", "text_after_call", "damaged_receipt"])
@pytest.mark.parametrize("lane", ["replay", "anthropic", "openai-compatible", "gigachat", "responses", "live"])
def test_a_consumed_native_turn_is_proven_by_its_replay_or_by_a_row_that_holds_it_whole(tmp_path, lane, shown):
    """Off its own route a native turn travels as its row's text and call. That copy proves the finished unit when the
    row holds all the reply showed; a server block, a citation or text shown after the call (the row puts all its text
    first) is shown content or order only the exact replay carries, and a receipt that no longer binds cannot say what
    was shown. The plain neighbour is proven in every case."""
    view = [{"role": "user", "content": "Inspect both sources."}, *source("near", "neighbour evidence"),
            *_consumed_native(shown)]
    near, unit = cc.context_units(view, scope="dialogue")
    before = copy.deepcopy(view)
    proven = shown == "its_row" or lane == "replay" and shown != "damaged_receipt"
    field = {} if lane in ("replay", "live") else {"replay_field": "omitted"}
    assert _exposed(tmp_path, lane, view) == [_ref(near), *([{**_ref(unit), **field}] if proven else [])]
    assert view == before


@pytest.mark.parametrize("copies", [2, 1], ids=["both_sent", "one_sent"])
@pytest.mark.parametrize("lane", ["anthropic", "openai-compatible", "gigachat", "responses", "live"])
def test_a_plain_twin_never_borrows_the_flat_copy_of_a_turn_that_showed_more(tmp_path, lane, copies):
    """A native turn showed a server block its row does not hold; a later plain turn has the same text, call and result.
    The native one's flat copy proves nothing and stays its own: the twin is proven beside it, never by it."""
    from ouroboros.anthropic_native_custody import ANTHROPIC_NATIVE_RECEIPT_KEY

    native = _consumed_native("server_tool")
    twin = [{key: value for key, value in row.items() if key != ANTHROPIC_NATIVE_RECEIPT_KEY} for row in native[:2]]
    view = [{"role": "user", "content": "Inspect the source."}, *native, *twin]
    _native, plain = cc.context_units(view, scope="dialogue")
    assert _exposed(tmp_path, lane, view, view if copies == 2 else view[:-2]) == ([_ref(plain)] if copies == 2 else [])


@pytest.mark.parametrize("shown", ["its_row", "server_tool", "citation", "text_after_call", "damaged_receipt"])
def test_a_route_change_never_makes_a_partial_copy_the_whole_reply(tmp_path, shown):
    """A switch discards a consumed turn's receipt, the only record that its reply showed more than its row. The working
    row keeps that verdict through a save, a restore and a return: no lane's flat copy proves the turn, and its plain
    twin is proven by a copy of its own alone. No send carries the mark, and a physical cut may still spend the turn."""
    from ouroboros.anthropic_native_custody import ANTHROPIC_NATIVE_RECEIPT_KEY
    from ouroboros.context_renewal import _cut_units
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.loop_routes import working_messages_on_model_switch
    from ouroboros.owner_wait import continuation_state, restore_continuation_state

    home, away, native = "anthropic/test-model", "openrouter::other/fixture", _consumed_native(shown)
    twin = [{key: value for key, value in row.items() if key != ANTHROPIC_NATIVE_RECEIPT_KEY} for row in native[:2]]
    call, result = source("near", "neighbour evidence")
    view = [{"role": "user", "content": "Inspect both sources."}, {**call, "content": "I read its neighbour first."},
            result, *native, *twin]
    saving, resumed = (SimpleNamespace(task_id="joined", drive_root=tmp_path, budget_drive_root=tmp_path,
                                       active_context_mode="low") for _ in range(2))
    left, rows = working_messages_on_model_switch(view, home, away), []
    saved = json.loads(json.dumps(continuation_state(saving, left, {}, {}, 1, [], set())))
    restore_continuation_state(SimpleNamespace(_ctx=resumed), saved, rows, {}, {}, set())
    assert rows == left == working_messages_on_model_switch(rows, away, home)
    assert project_wire_messages(rows) == LLMClient.sanitize_reasoning_on_model_switch(view, home, away)
    near, unit, later, plain = (_ref(each) for each in cc.context_units(rows, scope="dialogue"))
    if shown == "text_after_call":  # the flat row says the same words in another order: the switch keeps that verdict
        from ouroboros.context_budget import NATIVE_TOOL_FOLD_HOLD_KEY
        assert rows[3]["content"] == native[0]["content"] and rows[3].get(NATIVE_TOOL_FOLD_HOLD_KEY) == "partial"
    proven = [unit] if shown == "its_row" else []
    for lane in ("live", "replay", "anthropic", "openai-compatible", "gigachat", "responses"):
        assert _exposed(tmp_path / lane, lane, rows) == [near, *proven, later, plain], lane
        assert _exposed(tmp_path / f"{lane}-one", lane, rows, rows[:-2]) == [near, later], lane  # one copy of two twins
    assert (3, 4) in _cut_units(rows)[0]


@pytest.mark.parametrize("sent", ["both", "active_only", "plain_only"])
@pytest.mark.parametrize(("lane", "attachment"), [
    ("live", None), ("openai-compatible", None), ("gigachat", None), ("responses", None),
    ("live", "inline"), ("live", "evicted"),
])
def test_an_active_native_twin_claims_its_own_copy_and_is_never_proven(tmp_path, lane, attachment, sent):
    """A finished plain exchange and a still active native one (synthetic, unconsumed) show the same text, call and
    result under other IDs. The active one is no unit, yet its delivered copy may be the one the plain twin would
    borrow: an indistinguishable single copy proves neither, both prove the plain exchange alone, and the active one never."""
    from ouroboros.anthropic_native_custody import ANTHROPIC_NATIVE_RECEIPT_KEY, retain_native_assistant_content

    twin = source("plain", "the same synthetic outcome")
    active = source("next", "the same synthetic outcome")
    active[0] = retain_native_assistant_content(active[0], [
        {"type": "text", "text": active[0]["content"]},
        {"type": "tool_use", "id": "next", "name": "read_file", "input": {"path": "x.py"}},
    ], NATIVE)
    assert ANTHROPIC_NATIVE_RECEIPT_KEY in active[0]
    if attachment:
        from ouroboros.context_images import image_placeholder

        caption = "[image: synthetic-swatch.png]"
        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,c3dhdGNo"},
                 "_caption": caption, "_source_path": "uploads/views/synthetic-swatch.png"}
        active.insert(1, {"role": "user", "content": [{"type": "text", "text": caption},
                          image_placeholder(image) if attachment == "evicted" else image]})
    ask = {"role": "user", "content": "Inspect the source."}
    view = [ask, *twin, *active]
    [plain] = cc.context_units(view, scope="tool")  # the active exchange stays raw
    delivered = {"both": view, "active_only": [ask, *active], "plain_only": [ask, *twin]}[sent]
    # Chat and Responses keep call IDs; the serial named lane and Live evidence do not distinguish this pair.
    proven = sent == "both" or (sent == "plain_only" and lane in {"openai-compatible", "responses"})
    shown = _exposed(tmp_path, lane, view, delivered)
    # The attachment, its pixels or the note an eviction left, is a row its caption tells. Its delivery is independent
    # of either exchange.
    caption_refs = [_ref(u) for u in cc.context_units(view, scope="dialogue") if attachment and u.start == u.end == 4]
    assert len(caption_refs) == int(bool(attachment))
    assert shown == ([_ref(plain)] if proven else []) + (caption_refs if sent != "plain_only" else [])
    if attachment == "inline" and sent == "plain_only":
        opening, interlude, result = active
        for label, rows in {
            "missing": [opening, interlude],
            "foreign": [opening, interlude, {**result, "tool_call_id": "unrelated"}],
            "next_turn": [opening, interlude, {"role": "assistant", "content": "A different turn."}, result],
        }.items():
            assert _exposed(tmp_path / label, lane, [ask, *twin, *rows], delivered) == [_ref(plain)], label
        # Interleaved words neither sever an exact call/result binding nor acquire exposure from it.
        words = {"role": "user", "content": "A separate remark."}
        assert _exposed(tmp_path / "words", lane, [ask, *twin, opening, words, result], delivered) == []


@pytest.mark.parametrize("lane", ["openai-compatible", "gigachat", "responses"])
def test_a_plain_answer_and_an_exchange_of_the_same_words_are_each_proven_by_their_own_turn(tmp_path, lane):
    """A plain answer repeats the words a finished exchange began with. An answer the send left out borrows nothing from
    that exchange, and an exchange whose result was cut short takes nothing from the answer."""
    call, result = source("near", "neighbour evidence")
    answer = {"role": "assistant", "content": call["content"]}
    view = [{"role": "user", "content": "Inspect the source."}, call, result, answer]
    exchange, plain = cc.context_units(view, scope="dialogue")
    for name, sent, proven in (("whole", view, [exchange, plain]), ("no_answer", view[:3], [exchange]),
                               ("short_result", [*view[:2], {**result, "content": "neighbour"}, answer], [plain])):
        assert _exposed(tmp_path / name, lane, view, sent) == [_ref(unit) for unit in proven], name


def test_identical_shown_units_prove_together_or_not_at_all(tmp_path):
    """Two finished synthetic calls show the same text, call and result under other IDs and optional flat fields. One
    sent copy binds to neither; two prove both; a distinguishable neighbour proves alone in every case."""
    twin = "The same complete synthetic result. " * 40
    view = source("twin-a", twin) + source("twin-b", twin) + source("other", "A distinct synthetic result. " * 40)
    view[0]["reasoning_content"], view[2]["reasoning"] = "Synthetic label M.", "Synthetic label N."
    first, second, other = cc.context_units(view, scope="dialogue")
    plain = [{key: value for key, value in row.items() if key not in ("reasoning", "reasoning_content")} for row in view]
    both = _observe_prepared(tmp_path / "both", view, plain)._last_context_observation
    assert both["exposed_units"] == [{**_ref(first), "replay_field": "omitted"},
                                     {**_ref(second), "replay_field": "omitted"}, _ref(other)]
    one = _observe_prepared(tmp_path / "one", view, plain[2:])
    assert one._last_context_observation["exposed_units"] == [_ref(other)]
    assert cc.exposed_context_units(view, view[2:]) == (_ref(other),)  # the fields never pick the copy's owner
    candidate, receipt, _ = _apply_choice(one, fold_last_n=3)
    assert receipt.status == "selection_not_exposed" and candidate == view and receipt.replay_fields is None


@pytest.mark.parametrize("sent", ["unit_dropped", "both_dropped", "both_sent"])
def test_a_carrier_copy_from_a_row_no_unit_owns_binds_to_neither(tmp_path, sent):
    """An unanswered later call (no unit) carries the same synthetic label: its sent copy never counts as the
    unit's replay, so the unit's state is unbound, not replayed; without any copy it is omitted."""
    view = source("first") + [{"role": "assistant", "content": "Checking once more.", "reasoning_content": "Synthetic label M.",
                               "tool_calls": [{"id": "pending", "type": "function",
                                               "function": {"name": "read_file", "arguments": '{"path": "y.py"}'}}]}]
    view[0]["reasoning_content"] = "Synthetic label M."
    [unit] = cc.context_units(view, scope="dialogue")
    wire = copy.deepcopy(view)
    del wire[0]["reasoning_content"]
    if sent == "both_dropped":
        del wire[2]["reasoning_content"]
    elif sent == "both_sent":
        wire = copy.deepcopy(view)
    field = {"unit_dropped": "unbound", "both_dropped": "omitted"}.get(sent)
    observed = _observe_prepared(tmp_path, view, wire)._last_context_observation
    assert observed["exposed_units"] == [{**_ref(unit), "replay_field": field} if field else _ref(unit)]


@pytest.mark.parametrize("basis", ["source_atoms_v1_pre_redaction", EXPOSURE_ATOMS_BASIS], ids=["v1", "v2"])
def test_legacy_atoms_leave_the_carrier_unknown_and_v2_tells_each_carrier_apart(tmp_path, basis):
    view = source("legacy") + source("new-field", "A distinct later result. " * 200)
    same_text = "The same synthetic text in two different carriers."
    view[0]["reasoning_content"] = view[2]["reasoning"] = same_text
    # An older writer could attest only reasoning_content, never the other
    # field. Give it the same text twice under the old tag to catch aliasing.
    sent = copy.deepcopy(view)
    sent[2]["reasoning_content"] = sent[2].pop("reasoning")
    older, newer = cc.context_units(view, scope="dialogue")
    observed = _observe_prepared(tmp_path, view, sent, legacy_basis=basis)._last_context_observation
    assert observed["exposure_basis"] == basis
    assert observed["exposed_units"] == (
        [{**_ref(older), "replay_field": "unknown"}, {**_ref(newer), "replay_field": "unknown"}] if basis != EXPOSURE_ATOMS_BASIS
        else [_ref(older), {**_ref(newer), "replay_field": "omitted"}])


def test_one_sent_copy_of_a_carrier_two_rows_share_binds_to_neither(tmp_path):
    view = source("first") + source("second", "Another complete result. " * 200)
    view[0]["reasoning_content"] = view[2]["reasoning_content"] = "Synthetic label M."
    sent = copy.deepcopy(view)
    del sent[2]["reasoning_content"]
    first, second = cc.context_units(view, scope="dialogue")
    observed = _observe_prepared(tmp_path, view, sent)._last_context_observation
    assert observed["exposed_units"] == [{**_ref(first), "replay_field": "unbound"},
                                         {**_ref(second), "replay_field": "unbound"}]


@pytest.mark.parametrize(("case", "selector", "saved_call", "legacy", "complete"), [
    ("fold-refused", "fold", True, True, False),
    ("fold-refused", "fold", False, True, False),
    ("entire-tail", "fold", False, True, True),
    ("prose-only", "same-keep", "inspect", True, False),
    ("fold-refused", "same-keep", "ambiguous", True, False),
    ("prose-only", "same-keep", True, True, False),
    ("earlier-tool-only", "different-keep", False, True, False),
    ("prose-only", "same-keep", False, False, False),
], ids=["retained-fold-call", "ambiguous-partial", "ambiguous-complete", "inspected-then-kept",
        "two-acknowledged-choices", "retained-keep-call",
        "distinct-legacy-keep", "current-keep"])
def test_resumed_legacy_tail_choice_is_atomic_without_misclassifying_ordinary_keep(
    tmp_path, case, selector, saved_call, legacy, complete,
):
    from ouroboros.context_budget import authored_view_fields
    from ouroboros.owner_wait import continuation_state, restore_continuation_state
    from ouroboros.tools.compact_context import _compact_context, receipt_head
    from ouroboros.tools.tool_context import ToolContext

    def context(root):
        return ToolContext(repo_dir=root, drive_root=root, budget_drive_root=str(root), task_id="resume-choice", active_context_mode="max")

    view = [{"role": "user", "content": "Keep the research evidence."},
            *source("earlier"), *source("newer", "The newer result. " * 300),
            {"role": "assistant", "content": "A later factual clarification. " * 80}]
    view[3]["reasoning"] = "Synthetic replay text in the newest tool unit."
    earlier, newer, prose = cc.context_units(view, scope="dialogue")
    sent = copy.deepcopy(view)
    del sent[3]["reasoning"]  # a prior carrier's fate never decides the choice
    if not complete:
        sent[4]["content"] = sent[4]["content"][:-15]  # the newest result reached the wire cut short
    ctx = context(tmp_path)
    ctx._last_context_observation = _observe_prepared(tmp_path, view, sent, task_id=ctx.task_id)._last_context_observation
    arguments = {"working_note": "A note about the evidence.", **(
        {"fold_last_n": 1} if selector == "fold" else
        {"keep_unit_ids": [earlier.unit_id if selector == "same-keep" else prose.unit_id]})}
    if saved_call == "inspect":
        inspection = _compact_context(ctx, inspect=True)
        arguments["expected_view_revision"] = json.loads(inspection)["view_revision"]
    output = _compact_context(ctx, **arguments)
    assert output.startswith("Working view requested.")
    pending = ctx._pending_compaction
    assert pending["keep_unit_ids"] == (prose.unit_id if selector == "different-keep" else earlier.unit_id,)
    if legacy:
        del pending["required_exposed_unit_ids"]  # 68c3d6bb saved the normalized keep list alone
    messages = list(view)
    if saved_call in ("inspect", "ambiguous"):
        other = {"inspect": True} if saved_call == "inspect" else {"working_note": arguments["working_note"], "fold_last_n": 1}
        messages.extend([{"role": "assistant", "tool_calls": [{"id": "queued-view", "type": "function",
            "function": {"name": "compact_context", "arguments": json.dumps(other)}}]},
            {"role": "tool", "tool_call_id": "queued-view", "content": inspection if saved_call == "inspect" else output}])
    if saved_call:
        messages.extend([{"role": "assistant", "tool_calls": [{"id": "queued-view", "type": "function",
            "function": {"name": "compact_context", "arguments": json.dumps(arguments)}}]},
            {"role": "tool", "tool_call_id": "queued-view", "content": output}])
    state = json.loads(json.dumps(continuation_state(ctx, messages, {}, {}, 3, [], set())))
    restored, transcript = context(tmp_path), []
    restore_continuation_state(SimpleNamespace(_ctx=restored), state, transcript, {}, {}, set())
    choice = restored._pending_compaction
    observed = choice["observed"]
    request = replace(_request(transcript, 20_000), **authored_view_fields(choice))
    candidate, receipt = cc.compact_tool_history_llm(transcript, request=request,
        observed_messages=observed["messages"], observed_tool_schemas=[], fit_candidate=lambda *_: {"accepted": True},
        drive_root=tmp_path, task_id=restored.task_id, exposed_units=observed["exposed_units"])
    if case == "fold-refused":
        assert receipt.status == "selection_not_exposed" and candidate == messages
        assert "no note or replacement was applied" in receipt_head(asdict(receipt), view, candidate)["reason"]
    else:
        selected = {"entire-tail": {newer.unit_id, prose.unit_id}, "prose-only": {prose.unit_id},
                    "earlier-tool-only": {earlier.unit_id}}[case]
        assert receipt.status == "applied" and set(receipt.selected_unit_ids) == selected


def _restored_fold_count(root, asked, saved, between=None):
    """A continuation saved with the fold an earlier version queued for ``fold_last_n=asked`` over two tool turns: it
    clamped a larger count to both, so its queue is the one today's tool queues for two, ``required_exposed_unit_ids``
    included. ``between``: a row the batch's canonical history holds after its call row, before its results, beside a
    ``view_image`` call of the same batch. Returns that queue, the saved transcript, and the restored context and
    transcript."""
    from ouroboros.owner_wait import continuation_state, restore_continuation_state
    from ouroboros.tools.compact_context import _MAX_ASKED, _compact_context
    from ouroboros.tools.tool_context import ToolContext

    def context():
        return ToolContext(repo_dir=root, drive_root=root, budget_drive_root=str(root), task_id="resume-count",
                           active_context_mode="max")

    view = [{"role": "user", "content": "Compare the two results."}, *source("first"), *source("second")]
    ctx, note = context(), "Both results are compared."
    ctx._last_context_observation = _observe_prepared(root, view, copy.deepcopy(view),
                                                      task_id=ctx.task_id)._last_context_observation
    output = _compact_context(ctx, working_note=note, fold_last_n=min(asked, 2))
    queued = copy.deepcopy(ctx._pending_compaction)
    if saved == "keep-only":  # the versions before the saved IDs wrote the keep list alone
        del ctx._pending_compaction["required_exposed_unit_ids"]
    look = [{"id": "look", "type": "function",
             "function": {"name": "view_image", "arguments": '{"path": "chart.png"}'}}]
    messages = [*view, {"role": "assistant", "tool_calls": [*(look if between else ()), {
        "id": "queued-view", "type": "function", "function": {
            "name": "compact_context", "arguments": json.dumps({"working_note": note, "fold_last_n": asked})}}]},
        *((between, {"role": "tool", "tool_call_id": "look", "content": "Image attached."}) if between else ()),
        {"role": "tool", "tool_call_id": "queued-view",
         "content": output + (_MAX_ASKED.format(" with it, only if it applies") if saved == "max-ask" else "")}]
    state = json.loads(json.dumps(continuation_state(ctx, messages, {}, {}, 3, [], set())))
    restored, transcript = context(), []
    restore_continuation_state(SimpleNamespace(_ctx=restored), state, transcript, {}, {}, set())
    return queued, messages, restored, transcript


def _attached_image(*extra):
    """The row ``tools/vision.attach_local_image_to_context`` writes while its batch runs; ``extra`` blocks merged."""
    from ouroboros.loop_messages import _append_or_merge_user_content

    rows = [{"role": "assistant", "content": ""}]
    _append_or_merge_user_content(rows, [{"type": "text", "text": "[image: chart.png]"}, {
        "type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
        "_caption": "[image: chart.png]", "_source_path": "/original/chart.png"}, *extra])
    return rows.pop()


@pytest.mark.parametrize("viewed", [False, True], ids=["alone", "beside-view-image"])
@pytest.mark.parametrize("saved", ["saved-ids", "keep-only", "max-ask"])
def test_a_restored_fold_count_an_earlier_version_clamped_is_refused_in_each_saved_form(tmp_path, saved, viewed):
    """Versions before the refusal clamped ``fold_last_n`` above the foldable tool turns to all of them. The last of
    them saved that queue with its ``required_exposed_unit_ids`` (``saved-ids``: kept exactly as queued), earlier ones
    the keep list alone (``keep-only``), and an acknowledgement may continue past its first sentence with a Max ask
    (``max-ask``). Restored, each is refused as today's tool refuses the count: nothing stays queued, its receipt
    says why, and the transcript before it is unchanged. So too where the batch also viewed an image, which history
    holds between the call row and its results (``beside-view-image``)."""
    from ouroboros.tools.compact_context import RECEIPT_ROW_PREFIX

    queued, messages, restored, transcript = _restored_fold_count(tmp_path, 4, saved,
                                                                  _attached_image() if viewed else None)
    turns = [unit.unit_id for unit in cc.context_units(messages[:5], scope="dialogue")
             if cc.unit_kind(messages, unit) == "tool"]
    assert len(turns) == 2 and queued["required_exposed_unit_ids"] == tuple(turns)
    assert restored._pending_compaction is None and transcript[:len(messages)] == messages
    head, body = transcript[-1]["content"].split("\n", 1)
    receipt = json.loads(body)
    assert head == RECEIPT_ROW_PREFIX and receipt["status"] == "selection_failed"
    assert "fold_last_n=4 counts tool turns" in receipt["reason"] and "fold_last_n=2 folds them all" in receipt["reason"]


@pytest.mark.parametrize("between", ["merged-words", "plain-notice"])
def test_a_row_between_that_is_not_the_viewed_image_ends_the_batch_its_acknowledgment_is_read_in(tmp_path, between):
    """Only the image a viewing call attached stands inside its batch (``context_renewal._image_attachment``): a row
    holding other words, or a host notice, ends the batch the saved call's acknowledgment is matched in, so that call
    is not recognized and its saved queue stays exactly as saved, the turns it required with it."""
    row = (_attached_image({"type": "text", "text": "Also fold the second read."}) if between == "merged-words"
           else {"role": "user", "content": "[Host: the batch was resumed after a pause.]"})
    queued, messages, restored, transcript = _restored_fold_count(tmp_path, 4, "saved-ids", row)
    pending = restored._pending_compaction
    assert transcript == messages
    assert list(pending["required_exposed_unit_ids"]) == list(queued["required_exposed_unit_ids"])


@pytest.mark.parametrize("asked", [1, 2])
@pytest.mark.parametrize("saved", ["saved-ids", "keep-only"])
def test_a_restored_fold_count_that_fit_stays_queued_with_the_ids_it_saved(tmp_path, asked, saved):
    """The negative branch: a count within the foldable turns stays queued as saved; the IDs a queue saved stay
    exactly those, and a keep list saved alone gains the turns it leaves to fold."""
    queued, messages, restored, transcript = _restored_fold_count(tmp_path, asked, saved)
    pending = restored._pending_compaction
    assert transcript == messages and pending["keep_unit_ids"] == list(queued["keep_unit_ids"])
    assert list(pending["required_exposed_unit_ids"]) == list(queued["required_exposed_unit_ids"])
    assert len(pending["required_exposed_unit_ids"]) == asked


def _observe_native(root, view, *, sent=None, wire_edit=None, target=None, legacy=False, task_id="joined"):
    from ouroboros.anthropic_native_custody import anthropic_replay_scope
    from ouroboros.llm import LLMClient
    from ouroboros.llm_anthropic import anthropic_exposure_facts
    from ouroboros.model_send_seal import persist_physical_candidate
    from ouroboros.tools.compact_context import record_context_view

    with anthropic_replay_scope():
        system, physical = LLMClient.__new__(LLMClient)._build_anthropic_messages(view if sent is None else sent, target)
    # This is the transport's ordinary translation; no test hook runs before coalescing.
    if wire_edit is not None:
        wire_edit(physical)
    candidate = {"system": system, "messages": physical}
    facts = ({"exposure_atoms_basis": "source_atoms_v1_pre_redaction", "exposure_atoms": dict(cc._source_atoms(physical))}
             if legacy else anthropic_exposure_facts(candidate))
    saved = persist_physical_candidate(root, task_id=task_id, attempt_id="native-fold",
                                      candidate=candidate, candidate_facts={"exposure_facts": facts})
    ctx = SimpleNamespace(task_id=task_id, drive_root=root, budget_drive_root=root)
    capture = SimpleNamespace(candidate_manifest_ref=saved["manifest_ref"], attempt_id="native-fold")
    record_context_view(ctx, view, [], physical_capture=capture)
    return ctx


def _apply_choice(ctx, **selection):
    from ouroboros.context_budget import authored_view_fields
    from ouroboros.tools.compact_context import _compact_context, receipt_head

    assert "Working view requested" in _compact_context(ctx, working_note="An updated account of the checked rows.",
                                                         **selection)
    pending = ctx._pending_compaction
    observed = pending["observed"]
    original = observed["messages"]
    request = replace(_request(original, 20_000), **authored_view_fields(pending))
    candidate, receipt = cc.compact_tool_history_llm(original, request=request, observed_messages=original,
        observed_tool_schemas=[], fit_candidate=lambda *_: {"accepted": True}, drive_root=ctx.drive_root,
        task_id=ctx.task_id, exposed_units=observed["exposed_units"])
    return candidate, receipt, receipt_head(asdict(receipt), original, candidate)


@pytest.mark.parametrize("shape", ["container", "display", "substring", "short", "swapped", "wrong-call"])
@pytest.mark.parametrize("legacy", [False, True], ids=["sealed", "older-v2"])
def test_the_host_display_requires_one_whole_bound_exchange(tmp_path, monkeypatch, shape, legacy):
    from ouroboros.llm_local import stamp_display
    from ouroboros.llm_messages import DISPLAY_KEY, project_wire_messages
    from ouroboros.observability import read_blob_ref
    import ouroboros.observability as observability

    view = source("first", "The first sample: purple. " * 180)
    first = view[0]
    first["content"] = "<think>Synthetic local preamble.</think>\nHere are the samples."
    first["tool_calls"].append({**first["tool_calls"][0], "id": "second"})
    view.append({"role": "tool", "tool_call_id": "second", "content": "The second sample: orange. " * 180})
    stamp_display(first)
    assert first[DISPLAY_KEY]["text"] == "Here are the samples."
    wire = project_wire_messages(view)
    assert wire[0]["content"] == first["content"] and DISPLAY_KEY not in wire[0]
    if shape == "display":
        wire[0]["content"] = first[DISPLAY_KEY]["text"]
    elif shape == "substring":
        wire[0]["content"] = "A different turn quotes: " + first[DISPLAY_KEY]["text"]
    elif shape == "short":
        wire[2]["content"] = wire[2]["content"][:-12]
    elif shape == "swapped":
        wire[1], wire[2] = wire[2], wire[1]
    elif shape == "wrong-call":
        wire[0]["tool_calls"][0]["id"] = wire[1]["tool_call_id"] = "unrelated"

    reads = []

    def payload_read(*args, **kwargs):
        reads.append(1)
        return read_blob_ref(*args, **kwargs)

    monkeypatch.setattr(observability, "read_blob_ref", payload_read)
    ctx = _observe_prepared(tmp_path, view, wire, legacy_basis=EXPOSURE_ATOMS_BASIS if legacy else None)
    assert bool(reads) is legacy  # the healthy producer already stamped its whole span
    [unit] = cc.context_units(view, scope="dialogue")
    complete = shape in {"container", "display"}
    assert ctx._last_context_observation["exposed_units"] == ([_ref(unit)] if complete else [])
    rewritten, receipt, _ = _apply_choice(ctx, fold_last_n=1)
    assert receipt.status == ("applied" if complete else "selection_not_exposed")
    assert (rewritten != view) is complete


@pytest.mark.parametrize("both", [False, True], ids=["ambiguous", "both"])
def test_a_display_container_cannot_borrow_the_only_literal_exchange(tmp_path, both):
    from ouroboros.llm_local import stamp_display
    from ouroboros.llm_messages import project_wire_messages

    literal = source("reused")
    literal[0]["content"] = "<think>Synthetic local preamble.</think>\nThese are the samples."
    displayed = copy.deepcopy(literal)
    stamp_display(displayed[0])
    view = displayed + literal
    sent = project_wire_messages(view if both else literal)
    observed = _observe_prepared(tmp_path, view, sent)._last_context_observation["exposed_units"]
    assert observed == ([_ref(unit) for unit in cc.context_units(view, scope="dialogue")] if both else [])


@pytest.mark.parametrize("swapped", [False, True], ids=["same", "swapped"])
def test_an_ordinary_two_result_exchange_requires_order(tmp_path, swapped):
    view = source("first")
    view[0]["tool_calls"].append({**view[0]["tool_calls"][0], "id": "second"})
    view.append({"role": "tool", "tool_call_id": "second", "content": "A second complete result. " * 200})
    [unit] = cc.context_units(view, scope="dialogue")
    sent = [view[0], view[2], view[1]] if swapped else view
    ctx = _observe_prepared(tmp_path, view, sent)
    assert ctx._last_context_observation["exposed_units"] == ([] if swapped else [_ref(unit)])
    assert _apply_choice(ctx, fold_last_n=1)[1].status == ("selection_not_exposed" if swapped else "applied")


@pytest.mark.parametrize("text", ["I have more evidence from the same run.", ""], ids=["two_text_blocks", "one"])
def test_native_send_proves_adjacent_units_and_applies_each_explicit_selection(tmp_path, text):
    view = _folded_view(tmp_path, text)
    note, tool = cc.context_units(view, scope="dialogue")
    ctx = _observe_native(tmp_path, view)
    assert ctx._last_context_observation["exposed_units"] == [_ref(note), _ref(tool)]
    candidate, receipt, head = _apply_choice(ctx, replace_note_ids=[note.unit_id])
    assert receipt.status == "applied" and note.unit_id not in receipt.retained_unit_ids
    assert head["note"] and candidate[1:] == view[1:]
    candidate, receipt, head = _apply_choice(ctx, fold_last_n=1)
    assert receipt.status == "applied" and tool.unit_id not in receipt.retained_unit_ids
    assert head["note"] and candidate[0] == view[0] and len(candidate) == 2


@pytest.mark.parametrize("damage", ["missing_note", "wrong_role", "swapped_text", "missing_result", "different_result"])
def test_native_partial_or_unordered_send_does_not_apply_the_requested_fold(tmp_path, damage):
    view = _folded_view(tmp_path, "I have more evidence.", legacy=True)  # the note coalesced beside its call
    note, tool = cc.context_units(view, scope="dialogue")

    def edit(physical):
        blocks = physical[0]["content"]
        assert [block["type"] for block in blocks] == ["text", "text", "tool_use"]
        if damage == "wrong_role":
            physical.insert(0, {"role": "user", "content": [blocks.pop(0)]})
        elif damage == "missing_note":
            blocks.pop(0)
        elif damage == "swapped_text":
            blocks[0], blocks[1] = blocks[1], blocks[0]
        elif damage == "missing_result":
            physical.pop()
        else:
            physical[1]["content"][0]["content"] = "a different result for the same call"

    ctx = _observe_native(tmp_path, view, wire_edit=edit)
    exposure = ctx._last_context_observation["exposed_units"]
    if damage in {"missing_result", "different_result"}:
        assert exposure == [_ref(note)]
        selector = {"fold_last_n": 1}
    else:
        assert exposure == ([] if damage == "swapped_text" else [_ref(tool)])
        selector = {"replace_note_ids": [note.unit_id]}
    candidate, receipt, head = _apply_choice(ctx, **selector)
    assert candidate == view and receipt.status == "selection_not_exposed"
    assert "no note or replacement was applied" in head["reason"] and "note" not in head


def test_native_one_sent_copy_cannot_prove_either_of_two_identical_source_rows(tmp_path):
    one = _folded_view(tmp_path, "I have more evidence.")
    view = [copy.deepcopy(one[0]), *one]

    def edit(physical):
        blocks = physical[0]["content"]
        assert blocks[0] == blocks[1]
        blocks.pop(1)

    ctx = _observe_native(tmp_path, view, wire_edit=edit)
    assert ctx._last_context_observation["exposed_units"] == [_ref(cc.context_units(view, scope="dialogue")[-1])]


@pytest.mark.parametrize(("field", "value"), [
    ("reasoning", "synthetic prior thought"),
    ("reasoning_details", [{"type": "reasoning.text", "text": "synthetic prior detail"}]),
    ("reasoning_content", "synthetic prior trace"),
], ids=["reasoning", "reasoning_details", "reasoning_content"])
def test_native_send_names_a_flat_carrier_omitted_and_still_folds_the_unit(tmp_path, field, value):
    view = _folded_view(tmp_path, "An earlier assistant on the compatible route.")
    view[1][field] = value
    before = copy.deepcopy(view)
    note, tool = cc.context_units(view, scope="dialogue")
    ctx = _observe_native(tmp_path, view)
    assert ctx._last_context_observation["exposed_units"] == [_ref(note), {**_ref(tool), "replay_field": "omitted"}]
    candidate, receipt, _ = _apply_choice(ctx, fold_last_n=1)
    assert tool.unit_id not in receipt.retained_unit_ids and receipt.replay_fields == {tool.unit_id: "omitted"}
    assert receipt.status == "applied" and candidate != view and view == before


@pytest.mark.parametrize("case", [
    "replayed", "other_endpoint", "other_model", "other_endpoint_reordered", "other_model_reordered",
    "legacy_projection", "legacy_projection_short", "legacy_masked_caller", "other_endpoint_short", "other_model_changed_argument",
    "replayed_argument_loss", "other_model_argument_loss", "other_endpoint_unknown_block",
    "replayed_unknown_block", "replayed_moved_thinking",
])
def test_native_send_requires_the_complete_consumed_receipt(tmp_path, case):
    """The native and fallback forms can each prove the same visible unit; neither borrows omitted evidence."""
    from ouroboros.anthropic_native_custody import (ANTHROPIC_CONSUMED_RECEIPTS_KEY,
                                                     ANTHROPIC_NATIVE_RECEIPT_KEY,
                                                     retain_native_assistant_content)

    target = {"provider": "anthropic", "base_url": "https://native.example/v1", "resolved_model": "test-model"}
    view = _folded_view(tmp_path, "Text originally sent beside the tool call.", legacy=True)
    text = view[1]["content"]
    caller = {} if case.startswith("legacy_projection") else {"caller": {"type": "direct"}}
    if case.endswith("argument_loss"):
        view[1]["tool_calls"][0]["function"]["arguments"] = '{"path":"old.py","path":"x.py"}'
    native = [
        {"type": "thinking", "thinking": "synthetic native thought", "signature": "synthetic-signature"},
        {"type": "text", "text": text[:12]},
        {"type": "tool_use", "id": "next", "name": "read_file", "input": {"path": "x.py"}, **caller},
        {"type": "text", "text": text[12:]},
    ]
    if case.startswith("other_") and not case.endswith("reordered"):
        # The fallback joins adjacent text. Put both fragments before the call unless the reorder itself is under test.
        native[2], native[3] = native[3], native[2]
    if case.endswith("unknown_block"):
        native.insert(2, {"type": "synthetic_visible", "caption": "Teal square"})
    view[1] = retain_native_assistant_content(view[1], native, target)
    digest = view[1][ANTHROPIC_NATIVE_RECEIPT_KEY]["content_sha256"]
    view.append({"role": "assistant", "content": "A later response on the original route.",
                 ANTHROPIC_CONSUMED_RECEIPTS_KEY: [digest]})
    before = copy.deepcopy(view)
    note, tool = cc.context_units(view, scope="dialogue")
    switched = case.startswith("other_")

    def check_wire(physical):
        blocks = physical[0]["content"]
        assert blocks[1:] == ([{"type": "text", "text": text},
                              {"type": "tool_use", "id": "next", "name": "read_file", "input": {"path": "x.py"}}]
                              if switched else native)
        if case.endswith("_short"):
            result = next(block for row in physical for block in row["content"] if block["type"] == "tool_result")
            assert isinstance(result["content"], str)
            result["content"] = result["content"][:-15]
        elif case.endswith("changed_argument"):
            blocks[-1]["input"] = {"path": "other.py"}
        elif case.endswith("moved_thinking"):
            physical[-1]["content"].append(blocks.pop(1))

    actual = dict(target)
    if case.startswith("other_endpoint"):
        actual["base_url"] = "https://other.example/v1"
    elif case.startswith("other_model"):
        actual["resolved_model"] = "other-test-model"
    ctx = _observe_native(tmp_path, view, target=actual, legacy=case.startswith("legacy"), wire_edit=check_wire)
    shown = case in {"replayed", "other_endpoint", "other_model", "legacy_projection", "replayed_unknown_block",
                     "replayed_moved_thinking"}
    field = {"other_endpoint": "omitted", "other_model": "omitted", "legacy_projection": "unknown",
             "replayed_moved_thinking": "unbound"}.get(case)
    tool_ref = {**_ref(tool), "replay_field": field} if field else _ref(tool)
    assert ctx._last_context_observation["exposed_units"] == [_ref(note), *([tool_ref] if shown else [])]
    candidate, receipt, _ = _apply_choice(ctx, fold_last_n=1)
    assert receipt.status == ("applied" if shown else "selection_not_exposed")
    assert receipt.replay_fields == ({tool.unit_id: field} if shown and field else None)
    assert (candidate != view) is shown and view == before


@pytest.mark.parametrize("case", ["both", "only_one", "swapped_results"])
def test_native_fallback_attributes_repeated_calls_by_complete_ordered_results(tmp_path, case):
    from ouroboros.anthropic_native_custody import (ANTHROPIC_CONSUMED_RECEIPTS_KEY,
                                                     ANTHROPIC_NATIVE_RECEIPT_KEY,
                                                     retain_native_assistant_content)

    target = {"provider": "anthropic", "base_url": "https://native.example/v1", "resolved_model": "test-model"}
    view = _folded_view(tmp_path, "A complete explanation.", legacy=True)
    first, result = view[1:]
    native = [{"type": "text", "text": first["content"]},
              {"type": "tool_use", "id": "next", "name": "read_file", "input": {"path": "x.py"},
               "caller": {"type": "direct"}}]
    first = retain_native_assistant_content(first, native, target)
    # The visible assistant shape is identical even when the native caller metadata is not.
    native[-1]["caller"] = {"type": "code_execution_20250825", "tool_id": "synthetic-parent"}
    second = retain_native_assistant_content(view[1], native, target)
    other_result = {**result, "content": "A different complete result. " * 400} if case != "only_one" else result
    digests = [message[ANTHROPIC_NATIVE_RECEIPT_KEY]["content_sha256"] for message in (first, second)]
    view = [view[0], first, result, second, other_result, {"role": "assistant", "content": "Done reading.",
            ANTHROPIC_CONSUMED_RECEIPTS_KEY: digests}]
    note, left, right = cc.context_units(view, scope="dialogue")

    def edit(wire):
        if case == "only_one":
            del wire[2:4]
        elif case == "swapped_results":
            wire[1], wire[3] = wire[3], wire[1]

    ctx = _observe_native(tmp_path, view, target={**target, "resolved_model": "other-model"}, wire_edit=edit)
    both = case == "both"
    shown = [{**_ref(unit), "replay_field": "omitted"} for unit in (left, right)] if both else []
    assert ctx._last_context_observation["exposed_units"] == [_ref(note), *shown]
    assert _apply_choice(ctx, fold_last_n=2)[1].status == ("applied" if both else "selection_not_exposed")


@pytest.mark.parametrize("case", ["marked", "shortened", "reordered", "split", "unmarked"])
def test_native_tool_exposure_reads_the_real_cache_boundary(tmp_path, case):
    from ouroboros.context_fit import seal_task_transcript
    from ouroboros.tools.compact_context import _compact_context

    text = "Chapter notes. " * 900
    view = [{"role": "user", "content": "Read the chapter."}, *source("chapter", text),
            {"role": "assistant", "content": "I read it."}]
    if case != "unmarked":
        seal_task_transcript(view)
        assert view[2]["cache_control"]["type"] == "ephemeral" and view[2]["content"] == text
    before = copy.deepcopy(view)
    unit = next(u for u in cc.context_units(view, scope="dialogue") if u.start == 1)

    def edit(wire):
        row = next(row for row in wire if any(b["type"] == "tool_result" for b in row["content"]))
        result = next(b for b in row["content"] if b["type"] == "tool_result")
        if case == "unmarked":
            assert result["content"] == text
            return
        assert len(result["content"]) == 1
        block = result["content"][0]
        assert block["text"] == text and block["cache_control"]["type"] == "ephemeral"
        if case == "shortened":
            block["text"] = text[:-15]
        elif case == "split":
            result["content"] = [{"type": "text", "text": text[:15]}, {**block, "text": text[15:]}]
        elif case == "reordered":
            wire.remove(row)
            wire.append(row)

    ctx = _observe_native(tmp_path, view, wire_edit=edit)
    page = json.loads(_compact_context(ctx, inspect=True))
    row = next(row for row in page["units"] if row["unit_id"] == unit.unit_id)
    assert row["exposed"] is (case in {"marked", "unmarked"})
    assert row["raw_sha256"] == unit.raw_sha256 and view == before


@pytest.mark.parametrize("wire", ["anthropic", "responses", "claudexor"])
def test_a_note_returned_as_input_is_proven_shown_and_can_be_named(tmp_path, wire):
    """The note is the host's input row (ARCHITECTURE §10 invariant 33): beside the assignment Anthropic carries it as a
    block of that user turn, Responses as an input message and Claudexor as the canonical row; each proves it shown,
    so the next fold can name it."""
    from ouroboros.llm_messages import project_declared_system_prefix
    from ouroboros.openai_responses import input_items

    view = [{"role": "user", "content": "Study the sample."}, *_folded_view(tmp_path, "I have more evidence.")]
    note = next(u for u in cc.context_units(view, scope="dialogue") if cc.unit_kind(view, u) == "capsule")
    assert view[1]["role"] == "user" and note.start == 1
    if wire == "anthropic":
        ctx = _observe_native(tmp_path, view)
    else:
        ctx = _observe_prepared(tmp_path, view, {"input": input_items({"resolved_model": "m"}, view)} if wire == "responses"
                                else project_declared_system_prefix({"provider": "claudexor"}, view))
    assert _ref(note) in ctx._last_context_observation["exposed_units"]
    candidate, receipt, head = _apply_choice(ctx, replace_note_ids=[note.unit_id])
    assert receipt.status == "applied" and head["note"] and note.unit_id not in receipt.retained_unit_ids


@pytest.mark.parametrize("lane", ["native Ollama", "built-in"])
def test_a_strict_string_copy_keeps_each_note_a_turn_of_its_own_on_either_edge(tmp_path, lane):
    """A copy of strings whose turns must alternate (``llm_messages.alternating_turns``) would join a note to the user
    turn beside it, and the joined string proves neither shown nor nameable. The copy keeps each note a turn of its
    own behind the one-space bridge it already uses: after the assignment, and as the last turn before the clock line,
    whose inverse gives back that exact copy. Ordinary user turns still join."""
    from ouroboros import send_clock
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import TURN_BRIDGE, TURN_SEPARATOR
    from ouroboros.llm_ollama_wire import native_copy

    note, *exchange = _folded_view(tmp_path, "")
    ask = {"role": "user", "content": "Study the sample."}

    def strict(rows):
        if lane == "native Ollama":
            target = {}
            return target, {"messages": native_copy(target, copy.deepcopy(rows), alternating=True)[1]}
        return LLMClient.__new__(LLMClient)._build_local_candidate(copy.deepcopy(rows), None, 512, "auto",
                                                                   alternating=True)

    def named(view, sent, root):
        unit = next(u for u in cc.context_units(view, scope="dialogue") if cc.unit_kind(view, u) == "capsule")
        return _apply_choice(_observe_prepared(root, view, sent), replace_note_ids=[unit.unit_id])[1].status

    after_ask = [ask, note, *exchange]
    target, sent = strict(after_ask)
    assert sent["messages"][1:3] == [TURN_BRIDGE, {"role": "user", "content": note["content"][0]["text"]}]
    assert named(after_ask, sent, tmp_path / "after-ask") == "applied"
    last = [ask, note]
    target, sent = strict(last)
    with send_clock.MainSendClock(send_clock.SendClockPolicy()).bound() as clock:
        stamped = send_clock.stamp_clock_note(sent, alternating=send_clock.alternating_layout(target), fresh_source=True)
        assert stamped["messages"][-3:] == [{"role": "user", "content": note["content"][0]["text"]}, TURN_BRIDGE,
                                            {"role": "user", "content": clock.notes[-1]}]
        assert send_clock.split_clock_note(stamped, alternating=send_clock.alternating_layout(target)) == (
            clock.notes[-1], sent)  # no extra bridge left behind
    assert named(last, stamped, tmp_path / "before-clock") == "applied"
    _, plain = strict([ask, {"role": "user", "content": "A host notice."}])
    assert [row["content"] for row in plain["messages"]] == ["Study the sample." + TURN_SEPARATOR + "A host notice."]


def test_a_refused_ordinary_local_copy_retries_with_its_note_apart_in_the_form_the_forced_final_admits(tmp_path):
    """A local route without a record is sent its ordinary copy, a note the last turn before the clock line; a strict
    template refuses it before generation. The one retry ``local_role_order.role_order_retry`` makes from it keeps the
    note a turn of its own behind the bridge, apart from the line too, so it is proven shown and the next fold can name
    it; the line's inverse (``split_clock_note`` on the fact the retry left on the target) gives back that exact
    clock-free retry copy, which is the alternating form of the ordinary copy the forced final admits beside it
    (``send_clock.alternating_form``, ``AttemptRequest.alternate_clock_free_sha256``)."""
    from ouroboros import send_clock
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import TURN_BRIDGE
    from ouroboros.local_role_order import role_order_retry

    class Refused(Exception):  # the server's own 400 before generation
        status_code = 400

    note = _folded_view(tmp_path, "")[0]
    view, text = [{"role": "user", "content": "Study the sample."}, note], note["content"][0]["text"]
    target, ordinary = LLMClient.__new__(LLMClient)._build_local_candidate(copy.deepcopy(view), None, 512, "auto",
                                                                          alternating=False)
    with send_clock.MainSendClock(send_clock.SendClockPolicy()).bound() as clock:
        sent = send_clock.stamp_clock_note(ordinary, alternating=send_clock.alternating_layout(target), fresh_source=True)
        assert sent["messages"][-2:] == [{"role": "user", "content": text}, {"role": "user", "content": clock.notes[-1]}]
        retry = role_order_retry(target, sent, sent, Refused())  # the refused body is the ladder's candidate
        line = clock.notes[-1]
        assert retry["messages"] == [view[0], TURN_BRIDGE, {"role": "user", "content": text}, TURN_BRIDGE,
                                     {"role": "user", "content": line}]
        assert send_clock.split_clock_note(retry, alternating=send_clock.alternating_layout(target)) == (
            line, {**retry, "messages": retry["messages"][:-2]})
        assert send_clock.alternating_form(ordinary, target) == {**retry, "messages": retry["messages"][:-2]}
    unit = next(u for u in cc.context_units(view, scope="dialogue") if cc.unit_kind(view, u) == "capsule")
    candidate, receipt, head = _apply_choice(_observe_prepared(tmp_path / "retry", view, retry),
                                             replace_note_ids=[unit.unit_id])
    assert receipt.status == "applied" and head["note"]
