"""Selected task documents reach delegated runs as engine-owned immutable refs (C505).

The engine double follows the keyed-import wire of the C505 engine contract
(``POST /v2/uploads/imports`` + ``PUT /v2/uploads/:id/bytes``, ``expectedStoreId`` /
``storeId``) behind the REAL gateway methods; the producer is the real
``_delegate_start`` / ``exact_start`` / scheduling path, and every custody fact is read
back from the durable store and chain.
"""
from __future__ import annotations

import copy
import json
import pathlib
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import delegate_custody as custody
from ouroboros import delegate_custody_current as current
from ouroboros.delegate_documents import (
    DOCUMENT_IMPORT_REQUESTED, carried_receipts, material_id, task_document_imports,
)
from ouroboros.delegate_pending import request_body
from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable
from tests import _delegate_plan_shared
from tests._delegate_documents_shared import BRIEF, IMPORT_DESCRIPTOR, STORE, DocumentEngine
from tests._delegated_transport_shared import (  # noqa: F401
    _delegating_ctx,
    _gateway,
    _owned_gateway_uses_each_test_transport,
    _select_transport_access,
)

plan_setup = _delegate_plan_shared.plan_setup


@pytest.fixture
def docs(tmp_path, monkeypatch):
    """A delegating task with two staged documents and one staged image, and the engine double."""
    from ouroboros.artifacts import attachment_manifest_projection, stage_task_attachments
    from ouroboros.gateways import claudexor as gateway_module

    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=weak-model:low")
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "snap_root"))
    _select_transport_access(monkeypatch, "readonly")  # a read-only reader of its task inputs
    ctx = _delegating_ctx(tmp_path, acting=False, task_id="t-docs")
    sources = tmp_path / "owner-files"
    sources.mkdir()
    (sources / "brief.md").write_bytes(BRIEF)
    (sources / "notes.txt").write_bytes(b"plain notes\n")
    (sources / "photo.png").write_bytes(b"\x89PNG\r\n\x1a\n" + b"\0" * 32)
    rows = stage_task_attachments(tmp_path, "t-docs", [
        {"path": str(sources / name), "label": name} for name in ("brief.md", "notes.txt", "photo.png")])
    assert [row["status"] for row in rows] == ["staged"] * 3, rows
    ctx.task_metadata = {**ctx.task_metadata,
                         "task_contract": attachment_manifest_projection(tmp_path, "t-docs", rows)}
    engine = DocumentEngine()
    monkeypatch.setattr(gateway_module, "ClaudexorGateway", lambda *a, **k: engine)
    return SimpleNamespace(ctx=ctx, engine=engine, root=tmp_path, rows={row["relpath"]: row for row in rows},
                           sources=sources)


def _start(ctx, *, memo=True, **kwargs):
    from ouroboros.tools import delegate

    if memo:  # concurrent callers keep the shared process memo (the durable rows decide)
        delegate._CUSTODY.clear()
    return json.loads(delegate._delegate_start(ctx, "Summarize the attached brief.", **kwargs).text)


def _chain(root, kind):
    return [row for row in custody._iter_rows(custody.event_log_path(root)) if row.get("type") == kind]


def _record(docs, path="attachments/brief.md", task_id="t-docs"):
    return task_document_imports(docs.root, task_id)[material_id(docs.rows[path])]


def _entry(docs, monkeypatch, ctx=None, **params):
    """The registered delegate_start handler, as a model's tool call reaches it."""
    from ouroboros import subagent_runtime
    from tests._shared import configure_test_subagent

    selected = configure_test_subagent(monkeypatch, subagent_id="docs-session", kind="agent_session",
                                       target="some-route=weak-model")
    custody._CUSTODY.clear()
    result = subagent_runtime.delegate_start_entry(ctx or docs.ctx, "Summarize the attached brief.",
                                                   subagent_id=selected, **params)
    return json.loads(result.text)


def _settle(docs, run_id):
    """The predecessor's observed terminal, as the continuation suites record it."""
    assert custody.emit(docs.root, custody.SETTLED, {"run_id": run_id, "task_id": "t-docs", "route": "some-route",
                                                     "state": "failed", "outcome_reason": "subscription_window_exhausted"})
    custody._CUSTODY.clear()


def _child(docs, paths=None):
    """A declared child copy made by the real scheduling materializer."""
    from ouroboros.tools.control_scheduling import _materialize_child_attachment_manifest

    authority, error = _materialize_child_attachment_manifest(
        docs.ctx.task_metadata["task_contract"], docs.root, "t-kid", owner_drive=docs.root, owner_task_id="t-docs",
        custody_drive=docs.root, selected=paths or ["attachments/brief.md"], declared=True)
    assert not error, error
    child = _delegating_ctx(docs.root, acting=False, task_id="t-kid")
    child.task_metadata = {**child.task_metadata, "task_contract": authority}
    return child, authority


def _retained(docs, path="attachments/brief.md"):
    from pathlib import Path

    return Path(docs.rows[path]["abs_path"])


# -- the ordinary path ------------------------------------------------------------------

def test_omitted_and_empty_selection_keep_the_canonical_body_and_touch_no_import(docs):
    omitted = _start(docs.ctx)
    empty = _start(docs.ctx, attachment_paths=[])
    assert omitted["status"] == empty["status"] == "started", (omitted, empty)
    # Each fresh start checks the operations catalog for start claims, even without documents.
    assert [call[0] for call in docs.engine.calls] == ["operations", "run"] * 2
    first, second = (call[2] for call in docs.engine.of("run"))
    assert "attachments" not in first and first == second
    assert "documents" not in omitted and "documents" not in empty
    assert not _chain(docs.root, DOCUMENT_IMPORT_REQUESTED)


def test_selected_document_is_imported_once_and_rides_the_recorded_run_body(docs):
    payload = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert payload["status"] == "started", payload
    (_, key, declaration), (_, _, replay) = docs.engine.of("import")
    row = docs.rows["attachments/brief.md"]
    assert declaration == {"expectedStoreId": STORE, "kind": "file", "mime": "text/markdown", "name": "brief.md",
                           "source": "ouroboros-task-input:t-docs/attachments/brief.md",
                           "content": {"sizeBytes": len(BRIEF), "sha256": f"sha256:{row['sha256']}"}}
    assert replay == {k: v for k, v in declaration.items() if k != "content"}
    assert key.startswith("ouroboros-document-")
    assert [call[2] for call in docs.engine.of("put")] == [BRIEF]
    (_, _, body), = docs.engine.of("run")
    assert body["attachments"] == [{"resourceId": "res_1"}]
    started, = _chain(docs.root, custody.START_REQUESTED)
    assert request_body(docs.root, started)["attachments"] == [{"resourceId": "res_1"}]
    fact, = started["document_attachments"]
    assert (fact["path"], fact["resource_id"], fact["store_id"], fact["import_key"], fact["origin"]) == (
        "attachments/brief.md", "res_1", STORE, key, "imported")
    assert payload["documents"] == [{"path": "attachments/brief.md", "resource_id": "res_1", "origin": "imported"}]
    record = _record(docs)
    assert (record["state"], record["import_key"], record["resource"]["resourceId"]) == ("ready", key, "res_1")
    # The intent row landed before the first import call: the chain orders them.
    kinds = [row["type"] for row in custody._iter_rows(custody.event_log_path(docs.root))]
    assert kinds.index("delegate_run_document_import_requested") < kinds.index("delegate_run_document_import_sending")


def test_a_start_refused_for_another_reason_imports_nothing(docs):
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md"], continue_from="run-that-never-existed")
    assert refused["status"] == "refused" and refused["definitely_unrun"] is True, refused
    assert docs.engine.of("import") == [] and not _chain(docs.root, DOCUMENT_IMPORT_REQUESTED)


def _admit_images(docs):
    docs.engine.inputs.append({"kind": "image", "mime_types": ["image/png"], "max_bytes": 4096,
                               "max_count": 1, "transport": "file_path"})


def test_mixed_native_inputs_preserve_kind_order_and_continuation_selection(docs, monkeypatch):
    import wave

    from ouroboros.artifacts import attachment_manifest_projection, stage_task_attachments

    with wave.open(str(docs.sources / "tone.wav"), "wb") as tone:
        tone.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        tone.writeframes(b"\0\0" * 16)
    [audio] = stage_task_attachments(docs.root, "t-docs", [str(docs.sources / "tone.wav")])
    docs.rows[audio["relpath"]] = audio
    docs.ctx.task_metadata["task_contract"] = attachment_manifest_projection(docs.root, "t-docs", list(docs.rows.values()))
    _admit_images(docs)
    docs.engine.inputs.append({"kind": "file", "mime_types": ["audio/wav"], "max_bytes": 4096,
                               "max_count": 1, "transport": "base64_inline"})
    paths = ["attachments/tone.wav", "attachments/photo.png", "attachments/brief.md"]
    first = _entry(docs, monkeypatch, attachment_paths=paths)
    assert first["status"] == "started", first
    declarations = [call[2] for call in docs.engine.of("import") if "content" in call[2]]
    assert [(item["kind"], item["mime"]) for item in declarations] == [
        ("file", "audio/wav"), ("image", "image/png"), ("file", "text/markdown")]
    assert all("purpose" not in item for item in declarations)
    assert [item["content"]["sha256"] for item in declarations] == ["sha256:" + docs.rows[p]["sha256"] for p in paths]
    assert [call[2] for call in docs.engine.of("put")] == [_retained(docs, p).read_bytes() for p in paths]
    body = docs.engine.of("run")[-1][2]
    assert body["attachments"] == [{"resourceId": f"res_{i}"} for i in (1, 2, 3)]
    _settle(docs, first["run_id"])
    continued = _entry(docs, monkeypatch, continue_from=first["run_id"], attachment_paths=paths[1::-1])
    assert continued["status"] == "started", continued
    assert docs.engine.of("run")[-1][2]["attachments"] == [{"resourceId": f"res_{i}"} for i in (2, 1)]
    assert len(docs.engine.of("put")) == 3


def test_image_import_keeps_parent_key_and_rejects_a_model_purpose_receipt(docs):
    from ouroboros.contracts.task_contract import normalize_engine_import_receipts

    _admit_images(docs)
    path = "attachments/photo.png"
    assert _start(docs.ctx, attachment_paths=[path])["status"] == "started"
    original = _record(docs, path)
    child, authority = _child(docs, [path])
    [row] = authority["attachment_manifest"]
    [receipt] = row["engine_imports"]
    assert receipt["request"]["kind"] == "image"
    assert not normalize_engine_import_receipts([{**receipt, "request": {**receipt["request"], "purpose": "model"}}], row)
    assert not normalize_engine_import_receipts([{**receipt, "request": {**receipt["request"], "kind": "file"}}], row)
    answer = _start(child, attachment_paths=[path])
    assert answer["status"] == "started", answer
    assert _record(docs, path, "t-kid")["import_key"] == original["import_key"]
    assert len(docs.engine.of("put")) == 1


def test_a_second_run_reuses_the_resource_by_lookup_without_reading_any_source(docs):
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["status"] == "started"
    key = _record(docs)["import_key"]
    _retained(docs).unlink()
    (docs.sources / "brief.md").write_bytes(b"# Brief\nEdited after the import.\n")
    docs.engine.calls.clear()
    payload = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert payload["status"] == "started", payload
    (_, replay_key, lookup), = docs.engine.of("import")
    assert replay_key == key and "content" not in lookup and lookup["expectedStoreId"] == STORE
    assert docs.engine.of("put") == [] and len(docs.engine.resources) == 1
    assert docs.engine.of("run")[0][2]["attachments"] == [{"resourceId": "res_1"}]
    assert payload["documents"][0]["origin"] == "replayed"
    assert len(_chain(docs.root, DOCUMENT_IMPORT_REQUESTED)) == 1


# -- lost responses and source stability --------------------------------------------------

def test_a_lost_declaration_recovers_under_the_same_key_and_never_sends_changed_bytes(docs):
    docs.engine.faults = [("import", "lose")]
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert refused["reason"] == "document_import_outcome_unknown" and refused["definitely_unrun"] is True
    assert docs.engine.of("run") == [] and "pending_invocation_id" not in refused
    key = _record(docs)["import_key"]
    assert _record(docs)["state"] == "send_possible"
    retained = _retained(docs)
    retained.write_bytes(b"# Brief\nA different edition.\n")  # the retained copy no longer matches
    changed = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert changed["reason"] == "document_source_unavailable", changed
    lookups = [call for call in docs.engine.of("import")[1:]]
    assert all(call[1] == key and "content" not in call[2] for call in lookups)
    assert docs.engine.of("put") == [] and docs.engine.of("run") == []
    retained.write_bytes(BRIEF)
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["status"] == "started"
    assert {call[1] for call in docs.engine.of("import")} == {key}
    assert [call[2] for call in docs.engine.of("put")] == [BRIEF] and len(docs.engine.bindings) == 1


def test_lost_bytes_answer_publishes_on_replay_after_the_source_is_gone(docs):
    docs.engine.faults = [("put", "lose")]
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["reason"] == "document_import_outcome_unknown"
    _retained(docs).unlink()
    payload = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert payload["status"] == "started", payload
    assert len(docs.engine.of("put")) == 1 and len(docs.engine.resources) == 1


def test_retry_of_keeps_documents_without_reposting_an_unproven_admission(docs):
    docs.engine.faults = [("run", "lose")]
    unknown = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    pending = unknown["pending_invocation_id"]
    imports = len(docs.engine.of("import"))
    retried = _start(docs.ctx, retry_of=pending)
    assert (retried["status"], retried["reason"]) == ("refused", "invocation_store_unproven")
    first, = docs.engine.of("run")
    assert first[1] == pending and first[2]["attachments"] == [{"resourceId": "res_1"}]
    assert len(docs.engine.of("import")) == imports, "neither imported documents nor the unknown run are duplicated"
    from ouroboros import delegate_custody
    retained = delegate_custody.invocation_record(docs.ctx.drive_root, pending)
    assert retained["state"] == "pending" and retained["request"] == first[2]


def _parallel_starts(docs, monkeypatch, *, wait_for_lookup):
    """Pause the first start before its first declaration, then let a second start run."""
    import threading
    import time

    from ouroboros import delegate_documents

    entered, release, results = threading.Event(), threading.Event(), []
    real_post = delegate_documents._post

    def paused_post(gateway, drive, facts, record, fresh):
        if fresh and not entered.is_set():
            entered.set()
            release.wait(20)
        return real_post(gateway, drive, facts, record, fresh)

    def start():
        results.append(_start(docs.ctx, memo=False, attachment_paths=["attachments/brief.md"]))

    monkeypatch.setattr(delegate_documents, "_post", paused_post)
    first = threading.Thread(target=start)
    first.start()
    assert entered.wait(20)
    second = threading.Thread(target=start)
    second.start()
    deadline = time.monotonic() + (20 if wait_for_lookup else 0.5)
    while time.monotonic() < deadline and not (wait_for_lookup and docs.engine.of("import")):
        time.sleep(0.02)
    release.set()
    first.join(30)
    second.join(30)
    return results


def test_a_parallel_start_waits_for_the_first_declaration_instead_of_reading_a_gap(docs, monkeypatch):
    results = _parallel_starts(docs, monkeypatch, wait_for_lookup=False)
    assert [payload["status"] for payload in results] == ["started", "started"], results
    assert len(docs.engine.bindings) == 1 and len(docs.engine.resources) == 1
    assert "content" in docs.engine.of("import")[0][2]  # the first engine call is the declaration
    assert [call[2].get("attachments") for call in docs.engine.of("run")] == [[{"resourceId": "res_1"}]] * 2


def test_without_the_input_lock_the_parallel_lookup_would_record_a_false_gap(docs, monkeypatch):
    """Negative control for the lock above: the same interleaving, lock removed."""
    from contextlib import nullcontext

    from ouroboros import delegate_documents

    monkeypatch.setattr(delegate_documents, "_import_lock", lambda *a: nullcontext())
    results = _parallel_starts(docs, monkeypatch, wait_for_lookup=True)
    assert sorted(payload.get("reason", payload["status"]) for payload in results) == [
        "document_import_binding_gap", "started"], results


# -- finished keys, gaps and the explicit new intent ------------------------------------------------

def test_cancelled_import_refuses_by_default_and_an_explicit_new_intent_succeeds(docs):
    docs.engine.faults = [("put", "drop")]
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["reason"] == "document_import_outcome_unknown"
    old_key = _record(docs)["import_key"]
    docs.engine.bindings[old_key]["state"] = "cancelled"  # the operator cancelled the upload
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert refused["reason"] == "document_import_finished" and refused["definitely_unrun"] is True
    assert _record(docs)["state"] == "cancelled"
    calls = len(docs.engine.calls)
    again = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert again["reason"] == "document_import_finished"
    assert [call[0] for call in docs.engine.calls[calls:]] == ["operations"]  # no import call under a finished key
    fresh = _start(docs.ctx, attachment_paths=["attachments/brief.md"], _document_intent="explicit-new-1")
    assert fresh["status"] == "started", fresh
    record = _record(docs)
    assert record["import_key"] != old_key and record["state"] == "ready" and record["intent"] == "explicit-new-1"
    assert [item["import_key"] for item in record["previous"]] == [old_key]
    assert record["previous"][0]["state"] == "cancelled"
    assert fresh["documents"] == [{"path": "attachments/brief.md", "resource_id": "res_1", "origin": "imported",
                                   "superseded": old_key}]
    assert [row["import_key"] for row in _chain(docs.root, DOCUMENT_IMPORT_REQUESTED)] == [old_key, record["import_key"]]
    started = _chain(docs.root, custody.START_REQUESTED)[-1]
    assert started["document_import"] == "new"


def test_lost_answer_on_a_new_intent_recovers_the_same_key_without_a_duplicate(docs):
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["status"] == "started"
    docs.engine.faults = [("import", "lose")]
    unknown = _start(docs.ctx, attachment_paths=["attachments/brief.md"], _document_intent="explicit-new-2")
    assert unknown["reason"] == "document_import_outcome_unknown"
    assert "reuse" in unknown["detail"] and "another resource" in unknown["detail"]
    new_key = _record(docs)["import_key"]
    # The same intent (a restarted host bootstrap) and a plain reuse start both replay it.
    for kwargs in ({"_document_intent": "explicit-new-2"}, {}):
        payload = _start(docs.ctx, attachment_paths=["attachments/brief.md"], **kwargs)
        assert payload["status"] == "started", payload
    assert _record(docs)["import_key"] == new_key and len(docs.engine.bindings) == 2
    assert len(docs.engine.resources) == 2 and len(_chain(docs.root, DOCUMENT_IMPORT_REQUESTED)) == 2
    assert _record(docs)["previous"][0]["state"] == "ready"  # the former receipt stays visible


def test_a_retained_binding_gap_refuses_and_mints_nothing_on_its_own(docs):
    docs.engine.faults = [("import", "drop")]
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["reason"] == "document_import_outcome_unknown"
    key = _record(docs)["import_key"]
    gap = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert gap["reason"] == "document_import_binding_gap" and "not proof" in gap["detail"]
    assert docs.engine.of("import")[-1][1] == key and "content" not in docs.engine.of("import")[-1][2]
    assert _record(docs)["state"] == "gap" and docs.engine.bindings == {} and docs.engine.of("put") == []
    assert len(_chain(docs.root, DOCUMENT_IMPORT_REQUESTED)) == 1


def test_an_answer_naming_other_bytes_is_refused_and_finishes_the_key(docs):
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["status"] == "started"
    key = _record(docs)["import_key"]
    docs.engine.bindings[key]["content"] = {"sizeBytes": 7, "sha256": "sha256:" + "0" * 64}  # bound elsewhere
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert refused["reason"] == "document_import_conflict" and refused["definitely_unrun"] is True
    assert (_record(docs)["state"], _record(docs)["code"]) == ("conflict", "content_mismatch")
    assert len(docs.engine.of("run")) == 1  # the second run never started with a foreign resource
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["reason"] == "document_import_finished"


@pytest.mark.parametrize("status,code,refusal,state", [
    (404, "resource_not_found", "document_import_binding_gap", "gap"),
    (500, "upload_import_binding_invalid", "document_import_binding_invalid", "damaged"),
])
def test_missing_resources_and_store_damage_are_typed_and_mint_nothing(docs, status, code, refusal, state):
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["status"] == "started"
    key = _record(docs)["import_key"]

    def damaged(body, idempotency_key):
        docs.engine.calls.append(("import", idempotency_key, body))
        raise ClaudexorUnavailable(code, "engine store fact", status_code=status)

    docs.engine._import = damaged
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert refused["reason"] == refusal and refused["definitely_unrun"] is True, refused
    assert "content" not in docs.engine.of("import")[-1][2] and docs.engine.of("import")[-1][1] == key
    assert (_record(docs)["state"], _record(docs)["code"], _record(docs)["import_key"]) == (state, code, key)
    assert len(docs.engine.of("run")) == 1 and len(_chain(docs.root, DOCUMENT_IMPORT_REQUESTED)) == 1


def test_a_definite_no_effect_answer_leaves_a_fresh_intent_unsent(docs):
    real = docs.engine._import

    def store_changed_once(body, key):  # answered before any binding, as INTERFACE "Errors" requires
        docs.engine._import = real
        docs.engine.calls.append(("import", key, body))
        raise ClaudexorUnavailable("store_mismatch", "the daemon now serves another store", status_code=409)

    docs.engine._import = store_changed_once
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert refused["reason"] == "document_import_refused" and "store_mismatch" in refused["detail"]
    key = _record(docs)["import_key"]
    assert _record(docs)["state"] == "minted"
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["status"] == "started"
    assert list(docs.engine.bindings) == [key] and "content" in docs.engine.of("import")[1][2]


# -- capability and selection ---------------------------------------------------------------

@pytest.fixture
def attachment_catalog_reads(docs, monkeypatch):
    """Drive the real gateway's two metadata readers through a strict legacy / opt-in catalog double."""
    read_catalog, request = docs.engine.agent_capabilities, docs.engine._request
    reads = []

    def exchange(method, path, *, headers=None, **kwargs):
        if method != "GET" or path not in ("/v2/agent-capabilities", "/v2/harnesses"):
            return request(method, path, headers=headers, **kwargs)
        extension = (headers or {}).get("X-Claudexor-Attachment-Input-Limits")
        reads.append((path, extension))
        body = read_catalog()
        if extension != "1":
            for row in body["harnesses"]:
                for item in row["attachmentInputs"]:
                    item.pop("max_total_bytes", None)
                    item.pop("max_turn_bytes", None)
        if path == "/v2/harnesses":
            return {"harnesses": [{"id": row["id"], "manifest": {"capability_profile": {
                "attachment_inputs": row["attachmentInputs"]}}} for row in body["harnesses"]]}
        return body

    monkeypatch.setattr(docs.engine, "_request", exchange)
    monkeypatch.setattr(docs.engine, "agent_capabilities", ClaudexorGateway.agent_capabilities.__get__(docs.engine))
    return reads


@pytest.mark.parametrize("case, refused_on", [
    ("legacy", ""), ("class-boundary", ""), ("class-over", "max_total_bytes"),
    ("turn-boundary", ""), ("turn-over", "max_turn_bytes"), ("inactive-class", ""),
    ("overlap-admits", ""), ("overlap-refuses", "max_total_bytes"), ("invalid-limit", "max_turn_bytes"),
])
def test_selected_attachments_use_advertised_aggregate_limits_before_import(
        docs, attachment_catalog_reads, monkeypatch, case, refused_on):
    from ouroboros import delegate_documents

    _admit_images(docs)
    paths = ["attachments/notes.txt", "attachments/photo.png", "attachments/brief.md"]
    class_bytes = sum(docs.rows[path]["size"] for path in paths if not path.endswith(".png"))
    turn_bytes = sum(docs.rows[path]["size"] for path in paths)
    file_class = docs.engine.inputs[0]
    if case.startswith(("class", "overlap")):
        file_class["max_total_bytes"] = class_bytes - int(case != "class-boundary")
    if case.startswith("turn"):
        file_class["max_turn_bytes"] = turn_bytes - int(case == "turn-over")
    if case == "invalid-limit":
        file_class["max_turn_bytes"] = True  # JSON booleans are not bytes
    if case == "inactive-class":
        docs.engine.inputs.append({**file_class, "mime_types": ["application/pdf"], "max_turn_bytes": 1})
    if case.startswith("overlap"):
        # A narrower class suffices for that file; it does not remove the file from the broad class's sum.
        for path in ([paths[0], paths[-1]] if not refused_on else [paths[0]]):
            row = docs.rows[path]
            docs.engine.inputs.append({**file_class, "mime_types": [row["mime"]], "max_total_bytes": row["size"]})
    if refused_on:
        monkeypatch.setattr(delegate_documents, "_retained_bytes", lambda row: pytest.fail(f"read {row['relpath']}"))

    result = _start(docs.ctx, attachment_paths=paths)
    assert ("/v2/agent-capabilities", "1") in attachment_catalog_reads
    if refused_on:
        assert result["reason"] == "document_route_unsupported" and result["definitely_unrun"] is True, result
        assert refused_on in result["detail"]
        assert not docs.engine.of("import") and not docs.engine.of("put") and not docs.engine.of("run")
        assert not _chain(docs.root, DOCUMENT_IMPORT_REQUESTED) and not _chain(docs.root, custody.START_REQUESTED)
    else:
        assert result["status"] == "started", result
        assert [call[2] for call in docs.engine.of("put")] == [_retained(docs, path).read_bytes() for path in paths]
        (_, _, run), = docs.engine.of("run")
        assert run["attachments"] == [{"resourceId": f"res_{i}"} for i in (1, 2, 3)]
        # These file-path imports establish resources, not whether the agent read any of the files.
        assert result["documents"] == [{"path": path, "resource_id": ref["resourceId"], "origin": "imported"}
                                       for path, ref in zip(paths, run["attachments"], strict=True)]


def test_only_opted_in_gateway_reads_receive_the_extended_attachment_catalog(docs, attachment_catalog_reads):
    docs.engine.inputs[0].update(max_total_bytes=60, max_turn_bytes=100)
    agent = docs.engine.agent_capabilities
    harnesses = ClaudexorGateway.harnesses.__get__(docs.engine)
    for requested in (False, True):
        kwargs = {"include_attachment_input_limits": True} if requested else {}
        [row_a], [row_h] = agent(**kwargs)["harnesses"], harnesses(**kwargs)
        assert row_a["attachmentInputs"] == row_h["manifest"]["capability_profile"]["attachment_inputs"]
        actual = row_a["attachmentInputs"][0]
        assert (actual.get("max_total_bytes"), actual.get("max_turn_bytes")) == (
            (60, 100) if requested else (None, None))
    assert attachment_catalog_reads == [("/v2/agent-capabilities", None), ("/v2/harnesses", None),
                                        ("/v2/agent-capabilities", "1"), ("/v2/harnesses", "1")]


def test_an_engine_without_keyed_import_refuses_an_explicit_selection_and_keeps_old_starts(docs):
    docs.engine.catalog = [{**IMPORT_DESCRIPTOR, "requestSchema": "ControlUploadCreateRequest"}]
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert refused["reason"] == "document_import_unsupported" and refused["definitely_unrun"] is True
    assert docs.engine.of("import") == docs.engine.of("run") == []
    assert [row["reason"] for row in _chain(docs.root, "delegate_run_start_blocked")] == ["document_import_unsupported"]
    assert _start(docs.ctx)["status"] == "started"
    assert "attachments" not in docs.engine.of("run")[0][2]


def test_route_admission_and_store_identity_come_from_the_engine(docs):
    docs.engine.inputs = [{"kind": "file", "mime_types": ["application/pdf"], "max_bytes": 10, "max_count": 1}]
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert refused["reason"] == "document_route_unsupported" and "text/markdown" in refused["detail"]
    docs.engine.inputs = [{"kind": "file", "mime_types": ["text/markdown", "text/plain"], "max_bytes": 65_536,
                           "max_count": 1}]
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md", "attachments/notes.txt"])["reason"] == \
        "document_route_unsupported"
    docs.engine.store_identity = ""
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["reason"] == "document_store_identity_unknown"
    assert docs.engine.of("import") == [] and not _chain(docs.root, DOCUMENT_IMPORT_REQUESTED)


def test_wrong_attachment_kind_or_overlapping_count_refuses_before_first_import(docs):
    first = docs.engine.inputs[0]
    first["mime_types"].append("image/png")  # the wrong kind cannot admit a known image
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md", "attachments/photo.png"])
    assert refused["reason"] == "document_route_unsupported" and "image/png" in refused["detail"]
    assert docs.engine.of("import") == []
    # The small file would pass the narrower one-MIME class. The large file
    # cannot use it, and the broader class counts both, not just assigned rows.
    docs.engine.inputs = [{**first, "mime_types": ["text/plain"], "max_bytes": 12, "max_count": 1},
                          {**first, "max_count": 1}]
    refused = _start(docs.ctx, attachment_paths=["attachments/notes.txt", "attachments/brief.md"])
    assert refused["reason"] == "document_route_unsupported" and "brief.md" in refused["detail"]
    assert docs.engine.of("import") == [] and not _chain(docs.root, DOCUMENT_IMPORT_REQUESTED)


def test_attachment_recipient_change_after_import_reservation_never_sends_bytes(docs, monkeypatch):
    reserve = docs.engine._import

    def replace_after_reservation(body, key):
        answer = reserve(body, key)
        docs.engine.store_identity = "replaced-store"
        return answer

    monkeypatch.setattr(docs.engine, "_import", replace_after_reservation)
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert refused["reason"] == "document_import_recipient_mismatch" and refused["definitely_unrun"] is True
    assert docs.engine.of("put") == docs.engine.of("run") == []
    binding = _record(docs)
    assert binding["store_id"] == STORE and binding["state"] == "send_possible"


def test_a_recorded_octet_stream_markdown_row_still_refuses(docs):
    contract = docs.ctx.task_metadata["task_contract"]
    for row in contract["attachment_manifest"]:
        if row["relpath"] == "attachments/brief.md":
            row["mime"] = "application/octet-stream"  # a row staged before the label fix
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert refused["reason"] == "document_route_unsupported" and "application/octet-stream" in refused["detail"]


@pytest.mark.parametrize("first", ["ready", "unknown"])
def test_a_store_change_never_rebinds_a_default_start_and_only_new_does(docs, first):
    """Default replay cannot change store. The A-bound intent refuses before any source read or
    import call (its retained copy is gone to prove it); attachment_import='new' rebinds to B."""
    if first == "unknown":
        docs.engine.faults = [("import", "lose")]
    outcome = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert outcome.get("reason", outcome["status"]) == {
        "ready": "started", "unknown": "document_import_outcome_unknown"}[first], outcome
    bound = _record(docs)
    retained = _retained(docs)
    retained.unlink()
    docs.engine.store_identity = "store-b"
    calls = len(docs.engine.calls)
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert refused["reason"] == "document_import_store_mismatch" and refused["definitely_unrun"] is True, refused
    assert STORE in refused["detail"] and "store-b" in refused["detail"]
    assert [call[0] for call in docs.engine.calls[calls:]] == ["operations"]  # no lookup, begin, PUT or run
    assert _record(docs) == bound  # the A-bound key and store stay exactly as they were
    retained.write_bytes(BRIEF)
    fresh = _start(docs.ctx, attachment_paths=["attachments/brief.md"], _document_intent="explicit-store-b")
    assert fresh["status"] == "started", fresh
    record = _record(docs)
    assert (record["store_id"], record["request"]["expectedStoreId"], record["state"]) == ("store-b", "store-b", "ready")
    assert record["import_key"] != bound["import_key"]
    assert [(item["import_key"], item["store_id"]) for item in record["previous"]] == [(bound["import_key"], STORE)]
    declaration = next(call[2] for call in docs.engine.of("import") if call[1] == record["import_key"])
    assert declaration["content"]["sha256"] == f"sha256:{docs.rows['attachments/brief.md']['sha256']}"
    assert fresh["documents"][0]["superseded"] == bound["import_key"]


def test_an_inherited_receipt_from_another_store_refuses_until_an_explicit_new_import(docs):
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["status"] == "started"
    parent_key = _record(docs)["import_key"]
    child, authority = _child(docs)
    copy_path = pathlib.Path(authority["attachment_manifest"][0]["abs_path"])
    copy_path.unlink()  # a refusal that read the source would answer document_source_unavailable instead
    docs.engine.store_identity = "store-b"
    calls = len(docs.engine.calls)
    refused = _start(child, attachment_paths=["attachments/brief.md"])
    assert refused["reason"] == "document_import_store_mismatch", refused
    assert [call[0] for call in docs.engine.calls[calls:]] == ["operations"]
    inherited = _record(docs, task_id="t-kid")
    assert (inherited["import_key"], inherited["store_id"], inherited["origin"]) == (parent_key, STORE, "inherited")
    copy_path.write_bytes(BRIEF)
    fresh = _start(child, attachment_paths=["attachments/brief.md"], _document_intent="child-new-b")
    assert fresh["status"] == "started" and fresh["documents"][0]["origin"] == "imported", fresh
    assert _record(docs, task_id="t-kid")["previous"][-1]["import_key"] == parent_key


@pytest.mark.parametrize("field,value", [("mime", "application/pdf"), ("name", "other.md"), ("kind", "image")])
def test_a_ready_answer_with_other_bound_semantics_is_refused(docs, field, value):
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["status"] == "started"
    docs.engine.bindings[_record(docs)["import_key"]]["resource"][field] = value
    refused = _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    assert refused["reason"] == "document_import_conflict", refused
    assert _record(docs)["state"] == "conflict" and len(docs.engine.of("run")) == 1


def test_unreadable_parent_import_records_refuse_the_child_copy_before_it_exists(docs, monkeypatch):
    from ouroboros import delegate_documents
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.store import StoreError
    from ouroboros.tools import control
    from ouroboros.tools.control_scheduling import _materialize_child_attachment_manifest
    from tests._shared import configure_test_subagent

    def unreadable(drive, task_id):
        raise StoreError("custody store unreadable")

    monkeypatch.setattr(delegate_documents, "task_document_imports", unreadable)
    authority, error = _materialize_child_attachment_manifest(
        docs.ctx.task_metadata["task_contract"], docs.root, "t-kid", owner_drive=docs.root, owner_task_id="t-docs",
        custody_drive=docs.root, selected=["attachments/brief.md"], declared=True)
    assert authority == {} and error.startswith("document_import_custody_unavailable"), error
    assert not (task_artifact_dir_path(docs.root, "t-kid") / "attachments").exists()
    selected = configure_test_subagent(monkeypatch, kind="agent_session", target="some-route=model")
    ctx = _scheduler_ctx(docs)
    result = control._schedule_task(ctx, subagent_id=selected, objective="Read the brief", expected_output="Summary")
    assert "SUBTASK_ATTACHMENT_ERROR: document_import_custody_unavailable" in result
    assert not [row for row in ctx.pending_events if row["type"] == "schedule_subagent"]


def test_a_continuation_through_the_tool_entry_reattaches_only_what_it_selects(docs, monkeypatch):
    first = _entry(docs, monkeypatch, attachment_paths=["attachments/brief.md"])
    assert first["status"] == "started", first
    _settle(docs, first["run_id"])
    imports, puts = len(docs.engine.of("import")), len(docs.engine.of("put"))
    kept = _entry(docs, monkeypatch, attachment_paths=["attachments/brief.md"], continue_from=first["run_id"])
    assert kept["status"] == "started" and kept["continuation"]["continuation_of"] == first["run_id"], kept
    body = docs.engine.of("run")[-1][2]
    assert body["continueFrom"] == first["run_id"] and body["attachments"] == [{"resourceId": "res_1"}]
    assert ["content" in call[2] for call in docs.engine.of("import")[imports:]] == [False]  # lookup-only reuse
    assert len(docs.engine.of("put")) == puts and len(docs.engine.resources) == 1
    started = _chain(docs.root, custody.START_REQUESTED)[-1]
    assert request_body(docs.root, started)["attachments"] == [{"resourceId": "res_1"}]
    assert kept["documents"] == [{"path": "attachments/brief.md", "resource_id": "res_1", "origin": "replayed"}]
    _settle(docs, kept["run_id"])
    imports = len(docs.engine.of("import"))
    omitted = _entry(docs, monkeypatch, continue_from=kept["run_id"])
    assert omitted["status"] == "started", omitted
    body = docs.engine.of("run")[-1][2]
    assert body["continueFrom"] == kept["run_id"] and "attachments" not in body
    assert len(docs.engine.of("import")) == imports and "documents" not in omitted


def test_each_explicit_new_invocation_mints_one_identity_and_reuse_recovers_it(docs, monkeypatch):
    assert _entry(docs, monkeypatch, attachment_paths=["attachments/brief.md"])["status"] == "started"
    first_key = _record(docs)["import_key"]
    docs.engine.faults = [("import", "lose")]
    lost = _entry(docs, monkeypatch, attachment_paths=["attachments/brief.md"], attachment_import="new")
    assert lost["reason"] == "document_import_outcome_unknown", lost
    lost_key = _record(docs)["import_key"]
    recovered = _entry(docs, monkeypatch, attachment_paths=["attachments/brief.md"])  # reuse: the same new key
    assert recovered["status"] == "started" and _record(docs)["import_key"] == lost_key, recovered
    again = _entry(docs, monkeypatch, attachment_paths=["attachments/brief.md"], attachment_import="new")
    assert again["status"] == "started", again
    keys = [row["import_key"] for row in _chain(docs.root, DOCUMENT_IMPORT_REQUESTED)]
    assert keys == [first_key, lost_key, _record(docs)["import_key"]] and len(set(keys)) == 3
    assert len(docs.engine.bindings) == 3 and [item["import_key"] for item in _record(docs)["previous"]] == keys[:2]


def test_a_cold_restored_bootstrap_replays_its_saved_new_intent_without_minting(docs):
    """The host's first start dies after the engine accepted its declaration; a fresh worker
    reruns the real bootstrap and replays the intent saved with the task, minting nothing."""
    from ouroboros import subagent_bootstrap
    from ouroboros.subagents import DelegationRoute
    from tests._delegated_transport_shared import _transport_snapshot

    class WorkerDied(BaseException):
        pass

    accepted = docs.engine._import

    def dies_after_acceptance(body, key):
        accepted(body, key)
        docs.engine._import = accepted
        raise WorkerDied("the worker died before reading the answer")

    contract = {**docs.ctx.task_metadata["task_contract"], "objective": "Summarize the brief"}
    task = {"id": "t-docs", "objective": "Summarize the brief", "task_contract": contract,
            "configured_subagent": _transport_snapshot(DelegationRoute("some-route", "weak-model"), "readonly"),
            "attachment_paths": ["attachments/brief.md"], "attachment_import": "new",
            "document_import_intent": "intent-saved-at-schedule"}
    dispatch = SimpleNamespace(executor="harness", blocked=False, availability={})
    docs.engine._import = dies_after_acceptance
    with pytest.raises(WorkerDied):
        subagent_bootstrap.bootstrap_before_context(docs.ctx, task, dispatch)
    saved = _record(docs)
    assert (saved["state"], saved["intent"]) == ("send_possible", "intent-saved-at-schedule")
    assert docs.engine.of("run") == []
    custody._CUSTODY.clear()
    restored = _delegating_ctx(docs.root, acting=False, task_id="t-docs")  # a fresh worker's context
    restored.task_metadata = {**restored.task_metadata, "task_contract": contract}
    receipt = json.loads(subagent_bootstrap.bootstrap_before_context(restored, task, dispatch))
    assert receipt["status"] == "configured_session_started", receipt
    assert _record(docs)["import_key"] == saved["import_key"] and len(docs.engine.bindings) == 1
    assert ["content" in call[2] for call in docs.engine.of("import")] == [True, False, False]
    assert docs.engine.of("run")[0][2]["attachments"] == [{"resourceId": "res_1"}]
    assert len(_chain(docs.root, DOCUMENT_IMPORT_REQUESTED)) == 1


@pytest.mark.parametrize("spec,code", [
    ({"attachment_paths": ["attachments/missing.md"]}, "attachment_path_unknown"),
    ({"attachment_paths": ["./attachments/brief.md"]}, "attachment_path_invalid"),
    ({"attachment_paths": "attachments/brief.md"}, "attachment_paths_invalid"),
    ({"attachment_paths": ["attachments/brief.md", "attachments/brief.md"]}, "attachment_paths_invalid"),
    ({"attachment_paths": ["attachments/brief.md"], "attachment_import": "fresh"}, "attachment_import_invalid"),
])
def test_exact_start_refuses_bad_selection_before_the_daemon(docs, monkeypatch, spec, code):
    from ouroboros import subagent_runtime
    from ouroboros.tools import delegate
    from tests._shared import configure_test_subagent

    selected = configure_test_subagent(monkeypatch, subagent_id="docs-session", kind="agent_session",
                                       target="some-route=weak-model")
    monkeypatch.setattr(delegate, "_delegate_start", lambda *a, **k: pytest.fail("the daemon path ran"))
    spec = {**spec, **({} if "retry_of" in spec else {"subagent_id": selected})}
    payload = json.loads(subagent_runtime.exact_start(docs.ctx, "Read the brief.", spec).text)
    assert payload["status"] == "refused" and payload["reason"] == code, payload


def test_exact_start_mints_one_new_intent_per_call_and_keeps_a_saved_one(docs, monkeypatch):
    from ouroboros import subagent_runtime
    from ouroboros.tools import delegate
    from tests._shared import configure_test_subagent

    selected = configure_test_subagent(monkeypatch, subagent_id="docs-session", kind="agent_session",
                                       target="some-route=weak-model")
    seen = []
    monkeypatch.setattr(delegate, "_delegate_start", lambda ctx, *a, **k: seen.append(k) or
                        delegate.delegate_result({"status": "started", "run_id": "r", "custody_durable": True}))
    for spec in ({"attachment_import": "new"}, {"attachment_import": "new"},
                 {"attachment_import": "new", "_document_intent": "saved-intent"},
                 {"attachment_import": "reuse", "_document_intent": "stray"}, {}):
        subagent_runtime.exact_start(docs.ctx, "Read.", {"subagent_id": selected,
                                                         "attachment_paths": ["attachments/brief.md"], **spec})
    intents = [call.get("_document_intent") for call in seen]
    assert intents[0] and intents[1] and intents[0] != intents[1]
    assert intents[2:] == ["saved-intent", None, None]
    assert [call.get("_document_first_start") for call in seen] == [False, False, True, None, None]
    assert all(call["attachment_paths"] == ["attachments/brief.md"] and "attachment_import" not in call for call in seen)


# -- children: scheduling, bootstrap and inherited receipts ------------------------------------

def _scheduler_ctx(docs):
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=docs.root / "repo", drive_root=docs.root)
    ctx.task_id, ctx.pending_events = "t-docs", []
    ctx.task_metadata = dict(docs.ctx.task_metadata)
    return ctx


def test_api_children_refuse_document_selection(docs, monkeypatch):
    from ouroboros.tools import control
    from tests._shared import configure_test_subagent

    selected = configure_test_subagent(monkeypatch, kind="api_model", target="openai/test-model")
    ctx = _scheduler_ctx(docs)
    for extra in ({"attachment_paths": ["attachments/brief.md"]}, {"attachment_import": "reuse"}):
        result = control._schedule_task(ctx, subagent_id=selected, objective="Read the brief",
                                        expected_output="A summary", **extra)
        assert "attachment_paths_unsupported" in result
    assert not [row for row in ctx.pending_events if row["type"] == "schedule_subagent"]


@pytest.mark.parametrize("sources, copies", [("shared", {}), ("declared", {}),
                                            ("shared", {"inherited_attachment_paths": ["attachments/brief.md"]})])
def test_scheduled_session_child_receives_selection_inputs_and_the_parents_receipt(docs, monkeypatch, sources, copies):
    from ouroboros.subagent_work_order import compile_external_work_order
    from ouroboros.tools import control
    from tests._shared import configure_test_subagent
    from tests._store_shared import read_result

    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["status"] == "started"
    parent_key = _record(docs)["import_key"]
    selected = configure_test_subagent(monkeypatch, kind="agent_session", target="some-route=model")
    ctx = _scheduler_ctx(docs)
    result = control._schedule_task(ctx, subagent_id=selected, objective="Read the brief",
                                    expected_output="A summary", attachment_paths=["attachments/brief.md"],
                                    attachment_import="new", input_sources=sources, **copies)
    events = [row for row in ctx.pending_events if row["type"] == "schedule_subagent"]
    assert len(events) == 1, result
    saved = read_result(ctx.drive_root, events[0]["task_id"])
    assert saved["attachment_paths"] == ["attachments/brief.md"]
    assert saved["attachment_import"] == "new" and len(saved["document_import_intent"]) == 32
    rows = saved["task_contract"]["attachment_manifest"]
    expected = {"attachments/brief.md"} if sources == "declared" or copies else set(docs.rows)
    assert {row["relpath"] for row in rows} == expected
    brief = next(row for row in rows if row["relpath"] == "attachments/brief.md")
    receipt, = brief["engine_imports"]
    assert (receipt["store_id"], receipt["import_key"], receipt["resource_id"]) == (STORE, parent_key, "res_1")
    order = compile_external_work_order(saved)
    assert "SELECTED DOCUMENTS" in order and "- attachments/brief.md" in order
    assert ("explicitly selected task documents" in order) is (sources == "declared")


def test_schedule_refuses_a_selection_the_parent_does_not_hold(docs, monkeypatch):
    from ouroboros.tools import control
    from tests._shared import configure_test_subagent

    selected = configure_test_subagent(monkeypatch, kind="agent_session", target="some-route=model")
    ctx = _scheduler_ctx(docs)
    result = control._schedule_task(ctx, subagent_id=selected, objective="Read", expected_output="Summary",
                                    attachment_paths=["attachments/not-retained.png"], input_sources="declared")
    assert "attachment_path_unknown" in result
    result = control._schedule_task(ctx, subagent_id=selected, objective="Read", expected_output="Summary",
                                    attachment_import="new")
    assert "attachment_import='new' needs a nonempty attachment_paths" in result


@pytest.mark.parametrize("collision", [False, True], ids=["dotfile", "collision"])
@pytest.mark.parametrize("select", [False, True], ids=["omitted", "selected-and-imported"])
def test_shared_copies_keep_long_staged_names(docs, monkeypatch, collision, select):
    from ouroboros import subagent_bootstrap
    from ouroboros.artifacts import attachment_manifest_projection, resolve_attachment_manifest, stage_task_attachments
    from ouroboros.tools import control
    from supervisor.task_dispatch import build_scheduled_task_payload
    from tests._shared import configure_test_subagent

    parent = _scheduler_ctx(docs)
    name = ("x" if collision else ".") + "x" * 195 + ".txt"
    source = docs.sources / name
    if collision:
        source.write_bytes(b"Earlier same-name document.\n")
        [earlier] = stage_task_attachments(docs.root, parent.task_id, [str(source)])
    source.write_bytes(b"The selected long-name document.\n")
    [row] = stage_task_attachments(docs.root, parent.task_id, [str(source)])
    path = row["relpath"]
    staged_name = pathlib.PurePosixPath(path).name
    expected_name = f"{source.stem}.{row['sha256'][:12]}.txt" if collision else f"_{name}"
    assert staged_name == expected_name and len(staged_name) > 200
    parent_rows = [*docs.rows.values(), *([earlier] if collision else []), row]
    parent.task_metadata["task_contract"].update(attachment_manifest_projection(
        docs.root, parent.task_id, parent_rows))
    selected = configure_test_subagent(monkeypatch, kind="agent_session", target="some-route=weak-model")
    options = {"inherited_attachment_paths": [path], "attachment_paths": [path]} if select else {}
    result = control._schedule_task(parent, subagent_id=selected, objective="Read the long-name document",
                                    expected_output="A summary", input_sources="shared", **options)
    [event] = [event for event in parent.pending_events if event["type"] == "schedule_subagent"]
    task = build_scheduled_task_payload({**event, "tid": event["task_id"], "parent_id": parent.task_id,
                                         "desc": event["objective"]})
    child_drive = pathlib.Path(task["drive_root"])
    copies = resolve_attachment_manifest(child_drive, task["id"], task["task_contract"])
    assert [item["relpath"] for item in copies] == ([path] if select else [item["relpath"] for item in parent_rows]), result
    assert pathlib.Path(copies[-1]["abs_path"]).read_bytes() == source.read_bytes()
    if not select:
        return
    child = _delegating_ctx(child_drive, acting=False, task_id=task["id"])
    child.budget_drive_root = docs.root
    child.task_metadata = task["metadata"]
    custody._CUSTODY.clear()
    receipt = json.loads(subagent_bootstrap.bootstrap_before_context(
        child, task, SimpleNamespace(executor="harness", blocked=False, availability={})))
    assert receipt["status"] == "configured_session_started", receipt
    (_, _, declared), (_, _, replay) = docs.engine.of("import")
    assert declared["name"] == replay["name"] == staged_name
    assert [call[2] for call in docs.engine.of("put")] == [source.read_bytes()]
    assert docs.engine.of("run")[0][2]["attachments"] == [{"resourceId": "res_1"}]


def test_bootstrap_carries_only_the_saved_first_start_selection(plan_setup, monkeypatch):
    from ouroboros import subagent_bootstrap, subagent_runtime
    from ouroboros.delegate_shared import delegate_result

    p, calls = plan_setup, []
    monkeypatch.setattr(subagent_runtime, "exact_start", lambda ctx, prompt, spec:
                        calls.append(spec) or delegate_result({"status": "started", "run_id": "initial",
                                                                "custody_durable": True}))
    task = {"id": p.ctx.task_id, "objective": "Read the brief", "configured_subagent": p.snapshot,
            "task_contract": {"objective": "Read the brief"}, "attachment_paths": ["attachments/brief.md"],
            "attachment_import": "new", "document_import_intent": "intent-saved-at-schedule"}
    result = json.loads(subagent_bootstrap.bootstrap_before_context(
        p.ctx, task, SimpleNamespace(executor="harness", blocked=False)))
    assert result["status"] == "configured_session_started", result
    spec, = calls
    assert (spec["attachment_paths"], spec["attachment_import"], spec["_document_intent"]) == (
        ["attachments/brief.md"], "new", "intent-saved-at-schedule")


def test_a_child_copy_reuses_the_parents_resource_through_its_receipt(docs):
    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["status"] == "started"
    parent_key = _record(docs)["import_key"]
    child, _authority = _child(docs)
    docs.engine.calls.clear()
    payload = _start(child, attachment_paths=["attachments/brief.md"])
    assert payload["status"] == "started", payload
    (_, key, lookup), = docs.engine.of("import")
    assert key == parent_key and "content" not in lookup and docs.engine.of("put") == []
    assert payload["documents"] == [{"path": "attachments/brief.md", "resource_id": "res_1", "origin": "inherited"}]
    assert len(docs.engine.resources) == 1


def test_ordinary_image_copy_survives_unreadable_custody_without_allowing_silent_reimport(docs, monkeypatch):
    """Preserve the old image-only child path, but do not silently mint a native import later."""
    from ouroboros import delegate_documents
    from ouroboros.store import StoreError
    from ouroboros.tools import control
    from tests._shared import configure_test_subagent
    from tests._store_shared import read_result

    reads = []

    def unreadable(drive, task_id):
        reads.append(task_id)
        if task_id == "t-docs":
            raise StoreError("parent custody store unreadable")
        return {}

    monkeypatch.setattr(delegate_documents, "task_document_imports", unreadable)
    selected = configure_test_subagent(monkeypatch, kind="api_model", target="openai/test-model")
    ctx = _scheduler_ctx(docs)
    contract = ctx.task_metadata["task_contract"]
    images = [row for row in contract["attachment_manifest"] if row["relpath"] == "attachments/photo.png"]
    ctx.task_metadata = {**ctx.task_metadata, "task_contract": {**contract, "attachment_manifest": images}}
    queued = control._schedule_task(ctx, subagent_id=selected, objective="Describe the photo",
                                    expected_output="A caption")
    events = [row for row in ctx.pending_events if row["type"] == "schedule_subagent"]
    assert len(events) == 1 and reads == ["t-docs"], queued
    child_id = events[0]["task_id"]
    child_contract = read_result(ctx.drive_root, child_id)["task_contract"]
    copied, = child_contract["attachment_manifest"]
    assert copied["relpath"] == "attachments/photo.png" and copied["is_image"] and "engine_imports" not in copied
    assert copied["engine_import_unavailable"] is True
    ctx.task_metadata = {**ctx.task_metadata, "task_contract": contract}
    refused = control._schedule_task(ctx, subagent_id=selected, objective="Read the notes", expected_output="A summary")
    assert "SUBTASK_ATTACHMENT_ERROR: document_import_custody_unavailable" in refused and reads == ["t-docs"] * 2
    assert len([row for row in ctx.pending_events if row["type"] == "schedule_subagent"]) == 1
    from ouroboros.delegate_documents import attach_selected_documents

    _admit_images(docs)
    child = _delegating_ctx(docs.root, acting=False, task_id=child_id)
    child.task_metadata = {**child.task_metadata, "task_contract": child_contract}
    with pytest.raises(ClaudexorUnavailable) as held:
        attach_selected_documents(child, docs.engine, "some-route", [copied["relpath"]])
    assert held.value.code == "document_import_custody_unavailable" and docs.engine.of("import") == []


# -- a scheduled child's first start refused before any run ------------------------------------

_HARNESS = SimpleNamespace(executor="harness", blocked=False, availability={})


def _first_start_task(docs, mode):
    """The saved first-start selection, as admission hands it to the child's bootstrap."""
    from ouroboros.subagents import DelegationRoute
    from tests._delegated_transport_shared import _transport_snapshot

    contract = {**docs.ctx.task_metadata["task_contract"], "objective": "Summarize the brief"}
    return {"id": "t-docs", "objective": "Summarize the brief", "task_contract": contract,
            "configured_subagent": _transport_snapshot(DelegationRoute("some-route", "weak-model"), "readonly"),
            "attachment_paths": ["attachments/brief.md"], "attachment_import": mode,
            **({"document_import_intent": "intent-saved-at-schedule"} if mode == "new" else {})}


@pytest.mark.parametrize(("mode", "fault", "reason"), [
    pytest.param("reuse", ("import", "lose"), "document_import_outcome_unknown", id='reuse-lost'),
    pytest.param("new", ("put", "stall"), "document_import_in_flight", id='new-stalled'),
])
def test_an_unsettled_first_start_import_wakes_the_child_whose_next_start_keeps_the_key(docs, mode, fault, reason):
    """The host's first start is refused unrun with an import a later start settles. The child is
    woken (no $0 terminal, its route still available) and its next start, naming no selection of
    its own, is still the work order's first start: the saved selection and intent, the same key."""
    from ouroboros import subagent_bootstrap, subagent_runtime

    task = _first_start_task(docs, mode)
    docs.engine.faults = [fault]
    wake = subagent_bootstrap.bootstrap_before_context(docs.ctx, task, _HARNESS)
    assert wake, ("the host ended the child unrun", getattr(docs.ctx, "_configured_startup_refusal", None))
    receipt = json.loads(wake)
    assert receipt["status"] == "configured_session_startup_fault", receipt
    assert (receipt["startup"]["reason"], receipt["startup"]["definitely_unrun"]) == (reason, True)
    assert "subagent_availability" not in task and docs.engine.of("run") == []
    saved = _record(docs)
    assert saved["state"] == "send_possible" and saved.get("intent") == task.get("document_import_intent")
    if fault[0] == "put":
        docs.engine.bindings[saved["import_key"]]["state"] = "uploaded"  # the engine finished verifying
    custody._CUSTODY.clear()
    started = json.loads(subagent_runtime.delegate_start_entry(docs.ctx, "").text)
    assert started["status"] == "started", started
    (_, _, body), = docs.engine.of("run")
    assert body.get("attachments") == [{"resourceId": "res_1"}] and "- attachments/brief.md" in body["prompt"]
    assert {call[1] for call in docs.engine.of("import")} == {saved["import_key"]} and len(docs.engine.resources) == 1
    assert [call[2] for call in docs.engine.of("put")] == [BRIEF]
    assert _record(docs)["state"] == "ready" and len(_chain(docs.root, DOCUMENT_IMPORT_REQUESTED)) == 1


def test_a_busy_first_start_import_wakes_the_child_with_guidance_and_its_retry_mints_the_saved_intent(
        docs, monkeypatch):
    """Busy refuses before any custody read: nothing is minted, the child is woken and told the run is
    absent. An intervening independent run does not consume the work order's saved import intent."""
    from ouroboros import delegate_documents, delegate_supervision, subagent_bootstrap, subagent_runtime

    real_lock = delegate_documents._import_lock

    def busy_once(*args):
        monkeypatch.setattr(delegate_documents, "_import_lock", real_lock)
        raise delegate_documents._refusal("document_import_busy", "Another start is importing this document now.")

    monkeypatch.setattr(delegate_documents, "_import_lock", busy_once)
    wake = subagent_bootstrap.bootstrap_before_context(docs.ctx, _first_start_task(docs, "new"), _HARNESS)
    assert wake, ("the host ended the child unrun", getattr(docs.ctx, "_configured_startup_refusal", None))
    assert json.loads(wake)["startup"]["reason"] == "document_import_busy" and docs.engine.of("import") == []
    monkeypatch.setattr(delegate_supervision, "acknowledge_pending_wake", lambda *_a, **_k: True)
    messages = []
    subagent_bootstrap.append_startup_receipt(SimpleNamespace(), messages, wake)
    assert "no run of this work order exists" in messages[0]["content"]
    assert "Physical custody is unresolved" not in messages[0]["content"]
    independent = _entry(docs, monkeypatch)
    assert independent["status"] == "started" and "attachments" not in docs.engine.of("run")[0][2], independent
    assert not docs.engine.of("import") and docs.ctx._configured_actor_bootstrap["physical_started"]
    _settle(docs, independent["run_id"])
    custody._CUSTODY.clear()
    started = json.loads(subagent_runtime.delegate_start_entry(docs.ctx, "").text)
    assert started["status"] == "started", started
    assert len(docs.engine.of("run")) == 2
    assert docs.engine.of("run")[1][2].get("attachments") == [{"resourceId": "res_1"}]
    (minted,) = _chain(docs.root, DOCUMENT_IMPORT_REQUESTED)
    assert minted["intent"] == "intent-saved-at-schedule" and _record(docs)["state"] == "ready"


def test_unreadable_initial_identity_does_not_drop_saved_documents(docs):
    from ouroboros import delegate_bootstrap_identity, subagent_bootstrap, subagent_runtime

    task = _first_start_task(docs, "new")
    subagent_bootstrap._prepare_actor_first_bootstrap(docs.ctx, task, _HARNESS)
    path = delegate_bootstrap_identity._path(docs.root, docs.ctx.task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{damaged identity", encoding="utf-8")
    receipt = json.loads(subagent_runtime.delegate_start_entry(docs.ctx, "Use the assignment").text)
    assert receipt["reason"] == "initial_invocation_unknown" and not receipt.get("definitely_unrun"), receipt
    assert not docs.engine.of("import") and not docs.engine.of("run")


@pytest.mark.parametrize("own,attached", [(["attachments/brief.md"], True), ([], False)], ids=["reselected", "none"])
def test_a_woken_childs_own_selection_replaces_the_saved_one(docs, own, attached):
    """Naming a selection is the child's own decision: the same paths replay the saved key even
    after a saved new intent (no attachment_import means reuse), and [] starts without documents."""
    from ouroboros import subagent_bootstrap, subagent_runtime

    docs.engine.faults = [("import", "lose")]
    wake = subagent_bootstrap.bootstrap_before_context(docs.ctx, _first_start_task(docs, "new"), _HARNESS)
    assert wake, ("the host ended the child unrun", getattr(docs.ctx, "_configured_startup_refusal", None))
    key, imports = _record(docs)["import_key"], len(docs.engine.of("import"))
    custody._CUSTODY.clear()
    started = json.loads(subagent_runtime.delegate_start_entry(docs.ctx, "", attachment_paths=own).text)
    assert started["status"] == "started", started
    (_, _, body), = docs.engine.of("run")
    assert body.get("attachments") == ([{"resourceId": "res_1"}] if attached else None)
    assert {call[1] for call in docs.engine.of("import")} == {key}
    assert (len(docs.engine.of("import")) > imports) is attached
    assert len(_chain(docs.root, DOCUMENT_IMPORT_REQUESTED)) == 1


@pytest.mark.parametrize("choice", ["reuse", "new"])
def test_a_woken_childs_import_choice_alone_still_attaches_the_saved_documents(docs, choice):
    """Following the refusal detail, attachment_import without attachment_paths keeps the saved
    documents: reuse replays the saved key, while an explicit new begins one more import."""
    from ouroboros import subagent_bootstrap, subagent_runtime

    docs.engine.faults = [("import", "lose")]
    wake = subagent_bootstrap.bootstrap_before_context(docs.ctx, _first_start_task(docs, "new"), _HARNESS)
    assert wake, ("the host ended the child unrun", getattr(docs.ctx, "_configured_startup_refusal", None))
    saved = _record(docs)
    custody._CUSTODY.clear()
    started = json.loads(subagent_runtime.delegate_start_entry(docs.ctx, "", attachment_import=choice).text)
    assert started["status"] == "started", started
    (_, _, body), = docs.engine.of("run")
    assert body.get("attachments") == [{"resourceId": "res_1"}]
    minted = [row["import_key"] for row in _chain(docs.root, DOCUMENT_IMPORT_REQUESTED)]
    assert minted[0] == saved["import_key"] and len(minted) == {"reuse": 1, "new": 2}[choice]
    assert _record(docs)["import_key"] == minted[-1] and len(docs.engine.bindings) == len(minted)


@pytest.mark.parametrize("case", ["verified", "changed", "missing", "lost-start"])
def test_a_restored_episode_that_started_nothing_still_carries_the_saved_documents(docs, monkeypatch, case):
    """A pause or restart between the wake and the child's own start restores its episode, and the
    host starts nothing then; the child's next start still gets the first work order's inputs."""
    from ouroboros import dialogue_store, subagent_bootstrap, subagent_runtime
    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.chat_uploads import store_upload, upload_specs
    from ouroboros.held_note_sources import chat_upper
    from ouroboros.owner_held_state import ATTACHMENT_SELECTION_UPPER
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.tools import delegate
    from ouroboros.utils import utc_now_iso

    # Keep the actual configured order; the transport suite's default actor fixture replaces it.
    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", subagent_runtime.prepare_delegate_start_actor)
    task = _first_start_task(docs, "new")
    opening = docs.sources / "opening.mp4"
    opening.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom")
    [video] = stage_task_attachments(docs.root, "t-root", [str(opening)])
    assert (video["status"], video["mime"]) == ("staged", "video/mp4"), video
    task["task_contract"]["inherited_attachment_paths"] = ["attachments/brief.md"]
    docs.ctx.task_metadata.update(task_contract=task["task_contract"], resource_intent={"kind": "explicit_none"})
    docs.ctx.task_metadata[ATTACHMENT_SELECTION_UPPER] = chat_upper(docs.root)
    docs.engine.faults = [("import", "lose")]
    assert subagent_bootstrap.bootstrap_before_context(docs.ctx, task, _HARNESS)
    key = _record(docs)["import_key"]
    custody._CUSTODY.clear()
    restored = _delegating_ctx(docs.root, acting=False, task_id="t-docs")  # a fresh worker's context
    restored.task_metadata = dict(docs.ctx.task_metadata)
    receipt = json.loads(subagent_bootstrap.bootstrap_before_context(
        restored, {**task, "_working_recovery": {}}, _HARNESS))
    assert receipt["status"] == "configured_session_continuation", receipt
    assert receipt["continuation"]["delegated_runs_started"] == 0 and docs.engine.of("run") == []
    assert restored._configured_actor_bootstrap["exact_start_pending"] is False

    # Two independent uploads with the same bytes and display name. The one already in the child's
    # store must never stand in for the newly addressed one. No child drains the parent's new mail.
    data = b"A late attachment.\n"
    child_source, _ = store_upload(data, "note.txt", data_dir=docs.root)
    [own] = stage_task_attachments(docs.root, restored.task_id, [str(child_source)])
    _, upload = store_upload(data, "note.txt", data_dir=docs.root)
    row = dialogue_store.append(docs.root, "chat", {
        "chat_id": 1, "source": "web", "direction": "in",
        "ts": utc_now_iso(), "client_message_id": "late-docs-file", "text": "Read the next note.",
        "attachments": [upload],
    }).row
    source_ref, text = owner_row_source(row)
    [late] = stage_task_attachments(docs.root, "t-root", upload_specs(row, docs.root))
    assert own["sha256"] == late["sha256"] and own["relpath"] != late["relpath"]
    assert write_owner_message(docs.root, text, "t-root", client_message_id=row["client_message_id"],
                               origin_message_ref=source_ref, attachment_manifest=[late])
    late_path = pathlib.Path(late["abs_path"])
    if case == "changed":
        late_path.write_bytes(b"X" + data[1:])  # same length, different SHA
    elif case == "missing":
        late_path.unlink()
    elif case == "lost-start":
        docs.engine.faults = [("run", "lose")]
    started = json.loads(subagent_runtime.delegate_start_entry(restored, "").text)
    if case in {"changed", "missing"}:
        assert (started["status"], started["reason"], started["definitely_unrun"]) == (
            "refused", "readonly_inputs_unavailable", True), started
        assert docs.engine.of("run") == []
        return
    (_, _, body), = docs.engine.of("run")
    assert body["attachments"] == [{"resourceId": "res_1"}]
    scope = pathlib.Path(body["scope"]["root"])
    scope_manifest = scope / "inputs.json"
    manifest_bytes = scope_manifest.read_bytes()
    copied = {pathlib.Path(item["source"]): scope / item["local"] for item in json.loads(manifest_bytes)}
    assert copied[late_path].read_bytes() == copied[pathlib.Path(own["abs_path"])].read_bytes() == data
    assert copied[late_path] != copied[pathlib.Path(own["abs_path"])]
    assert not list(scope.rglob(opening.name)) and pathlib.Path(video["abs_path"]).read_bytes() == opening.read_bytes()
    assert {call[1] for call in docs.engine.of("import")} == {key}
    assert len(_chain(docs.root, DOCUMENT_IMPORT_REQUESTED)) == 1

    if case == "lost-start":
        pending = started["pending_invocation_id"]
        scopes = set(scope.parent.iterdir())
        # The pending invocation already owns a scope. Losing the original after
        # staging cannot create a new preparation or replace the custody refusal.
        late_path.unlink()
        retried = json.loads(subagent_runtime.delegate_start_entry(restored, "", retry_of=pending).text)
        assert (retried["status"], retried["reason"]) == ("refused", "invocation_store_unproven"), retried
        assert len(docs.engine.of("run")) == 1 and set(scope.parent.iterdir()) == scopes
        assert scope_manifest.read_bytes() == manifest_bytes and copied[late_path].read_bytes() == data
        return

    assert started["status"] == "started", started
    _settle(docs, started["run_id"])
    later = json.loads(subagent_runtime.delegate_start_entry(restored, "").text)
    assert later["status"] == "started", later
    (_, _, later_body) = docs.engine.of("run")[-1]
    later_scope = pathlib.Path(later_body["scope"]["root"])
    assert later_scope != scope and "attachments" not in later_body
    assert not list(later_scope.rglob(late_path.name)) and not list(later_scope.rglob(opening.name))
    [own_copy] = later_scope.rglob(child_source.name)
    assert own_copy.read_bytes() == data


@pytest.mark.parametrize("identity_unreadable", [False, True], ids=["readable-identity", "unreadable-identity"])
def test_empty_inherited_attachment_selection_applies_to_first_assignment_not_first_run(docs, monkeypatch,
                                                                                          identity_unreadable):
    """An explicit empty opening selection alone still needs the assignment's first-start decision."""
    from ouroboros import delegate_bootstrap_identity, dialogue_store, subagent_bootstrap, subagent_runtime
    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.chat_uploads import store_upload, upload_specs
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.tools import control, delegate
    from ouroboros.utils import utc_now_iso
    from supervisor.task_dispatch import build_scheduled_task_payload
    from tests._shared import configure_test_subagent

    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", subagent_runtime.prepare_delegate_start_actor)
    actor = configure_test_subagent(monkeypatch, kind="agent_session", target="some-route=weak-model")
    parent = _scheduler_ctx(docs)
    parent.current_chat_id = 1
    parent.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    queued = control._schedule_task(parent, subagent_id=actor, objective="Summarize the work",
                                    expected_output="A summary", access="readonly", inherited_attachment_paths=[])
    events = [row for row in parent.pending_events if row["type"] == "schedule_subagent"]
    assert len(events) == 1, queued
    [event] = events
    task = build_scheduled_task_payload({**event, "tid": event["task_id"], "parent_id": parent.task_id,
                                         "desc": event["objective"]})
    contract = task["task_contract"]
    assert contract["inherited_attachment_paths"] == [] and not contract["attachment_manifest"]
    assert all(key not in task and key not in task["metadata"] for key in (
        "knowledge_notes", "attachment_paths", "attachment_import", "prepared_input_files", "persistent"))

    def episode(**carrier):
        custody._CUSTODY.clear()
        ctx = _delegating_ctx(pathlib.Path(task["drive_root"]), acting=False, task_id=task["id"])
        ctx.budget_drive_root = docs.root
        ctx.task_metadata = dict(task["metadata"])
        wake = subagent_bootstrap.bootstrap_before_context(ctx, {**task, **carrier}, _HARNESS)
        return ctx, json.loads(wake)

    def unreadable_identity(*_args):
        raise OSError("Cannot read the initial invocation identity")

    # A real read fault can wake the nanny before any POST; its saved episode resumes without auto-starting.
    with monkeypatch.context() as fault:
        fault.setattr(delegate_bootstrap_identity, "read_identity", unreadable_identity)
        _, wake = episode()
    assert wake["status"] == "configured_session_recovery_wake", wake
    assert wake["recovery"]["reason"] == "initial_invocation_unknown"
    child, wake = episode(_working_recovery={})
    assert wake["status"] == "configured_session_continuation", wake
    assert wake["continuation"]["delegated_runs_started"] == 0 and not docs.engine.of("run")

    data = b"Late owner attachment.\n"
    _, upload = store_upload(data, "late-note.txt", data_dir=docs.root)
    row = dialogue_store.append(docs.root, "chat", {
        "chat_id": 1, "source": "web", "direction": "in", "ts": utc_now_iso(),
        "client_message_id": "late-assignment-file", "text": "Use the new note.", "attachments": [upload],
    }).row
    source, text = owner_row_source(row)
    [late] = stage_task_attachments(docs.root, parent.task_id, upload_specs(row, docs.root))
    assert late["status"] == "staged", late
    assert write_owner_message(docs.root, text, parent.task_id, client_message_id=row["client_message_id"],
                               origin_message_ref=source, attachment_manifest=[late])

    def scope_attachments():
        _, _, body = docs.engine.of("run")[-1]
        assert body["access"] == "readonly" and "attachments" not in body
        scope = pathlib.Path(body["scope"]["root"])
        assert (scope / "inputs.json").is_file(), scope
        return sorted((path.name, path.read_bytes()) for path in scope.rglob("attachments/*") if path.is_file())

    # Even with the same actor and work-order text, the explicit selector makes this independent.
    independent = json.loads(subagent_runtime.delegate_start_entry(
        child, child._configured_actor_bootstrap["canonical_work_order"], subagent_id=actor, access="readonly").text)
    assert independent["status"] == "started" and len(docs.engine.of("run")) == 1, independent
    assert scope_attachments() == []

    if identity_unreadable:
        with monkeypatch.context() as fault:
            fault.setattr(delegate_bootstrap_identity, "read_identity", unreadable_identity)
            refused = json.loads(subagent_runtime.delegate_start_entry(child, "Start the assignment.").text)
        assert (refused["status"], refused["reason"]) == ("refused", "initial_invocation_unknown"), refused
        assert not refused.get("definitely_unrun") and len(docs.engine.of("run")) == 1
        return

    assigned = json.loads(subagent_runtime.delegate_start_entry(child, "Start the assignment.").text)
    assert assigned["status"] == "started" and len(docs.engine.of("run")) == 2, assigned
    assert scope_attachments() == [(pathlib.Path(late["abs_path"]).name, data)]
    assert _retained(docs).read_bytes() == BRIEF  # the excluded opening file still exists

    child, wake = episode(_working_recovery={})
    assert wake["continuation"]["delegated_runs_started"] == 2 and len(docs.engine.of("run")) == 2
    later = json.loads(subagent_runtime.delegate_start_entry(child, "Check a further detail.").text)
    assert later["status"] == "started" and len(docs.engine.of("run")) == 3, later
    assert scope_attachments() == [] and not docs.engine.of("import")


def _own_new_publication_lost(docs, ctx, paths):
    """The woken child's own attachment_import='new' start: each import is declared, sent and published,
    but the answer to the last publication is lost, so the start is refused with an unknown outcome."""
    from ouroboros import subagent_runtime

    docs.engine.faults = [*[("import", ""), ("put", ""), ("import", "")] * (len(paths) - 1),
                          ("import", ""), ("put", ""), ("import", "lose")]
    custody._CUSTODY.clear()
    lost = json.loads(subagent_runtime.delegate_start_entry(
        ctx, "", attachment_paths=paths, attachment_import="new").text)
    assert lost["reason"] == "document_import_outcome_unknown" and docs.engine.faults == [], lost


@pytest.mark.parametrize("episode", ["same", "restored"])
def test_an_omitted_retry_after_the_childs_own_new_import_keeps_its_key(docs, episode):
    """The saved new intent begins only an input's first import. After the child's own new import of
    it was published with the answer lost, an omitted retry restores the saved intent yet replays that
    current key: no third key and no second resource."""
    from ouroboros import subagent_bootstrap, subagent_runtime

    task = _first_start_task(docs, "new")
    docs.engine.faults = [("import", "lose")]
    assert subagent_bootstrap.bootstrap_before_context(docs.ctx, task, _HARNESS)
    first = _record(docs)["import_key"]
    _own_new_publication_lost(docs, docs.ctx, ["attachments/brief.md"])
    own = _record(docs)
    assert own["import_key"] != first and own["state"] == "send_possible" and len(docs.engine.resources) == 1
    ctx = docs.ctx
    if episode == "restored":
        custody._CUSTODY.clear()
        ctx = _delegating_ctx(docs.root, acting=False, task_id="t-docs")  # a fresh worker's context
        ctx.task_metadata = {**ctx.task_metadata, "task_contract": task["task_contract"]}
        receipt = json.loads(subagent_bootstrap.bootstrap_before_context(
            ctx, {**task, "_working_recovery": {}}, _HARNESS))
        assert receipt["status"] == "configured_session_continuation", receipt
    custody._CUSTODY.clear()
    started = json.loads(subagent_runtime.delegate_start_entry(ctx, "").text)
    assert started["status"] == "started", started
    assert started["documents"] == [{"path": "attachments/brief.md", "resource_id": "res_1", "origin": "replayed"}]
    assert [row["import_key"] for row in _chain(docs.root, DOCUMENT_IMPORT_REQUESTED)] == [first, own["import_key"]]
    assert docs.engine.of("run")[0][2]["attachments"] == [{"resourceId": "res_1"}] and len(docs.engine.resources) == 1


@pytest.mark.parametrize("own", [["attachments/notes.txt", "attachments/brief.md"], ["attachments/brief.md"]],
                         ids=["all-reimported", "one-reimported"])
def test_an_omitted_retry_keeps_each_inputs_current_key_and_begins_only_a_missing_import(docs, own):
    """Mixed inputs: the omitted retry replays each input's current key, whether the saved intent or
    the child's own new import made it, and begins under the saved intent only an input never imported."""
    from ouroboros import subagent_bootstrap, subagent_runtime

    saved = ["attachments/brief.md", "attachments/notes.txt"]
    task = {**_first_start_task(docs, "new"), "attachment_paths": saved}
    docs.engine.faults = [("import", "lose")]  # brief's first declaration is lost; notes is never reached
    assert subagent_bootstrap.bootstrap_before_context(docs.ctx, task, _HARNESS)
    _own_new_publication_lost(docs, docs.ctx, own)
    keys = {path: _record(docs, path)["import_key"] for path in own}
    custody._CUSTODY.clear()
    started = json.loads(subagent_runtime.delegate_start_entry(docs.ctx, "").text)
    assert started["status"] == "started", started
    assert [(fact["path"], fact["origin"]) for fact in started["documents"]] == [
        (path, "replayed" if path in own else "imported") for path in saved]
    assert all(_record(docs, path)["import_key"] == key for path, key in keys.items())
    minted = _chain(docs.root, DOCUMENT_IMPORT_REQUESTED)
    assert len(minted) == 1 + len(own) + len(set(saved) - set(own)) and len(docs.engine.resources) == 2
    if "attachments/notes.txt" not in own:
        assert minted[-1]["intent"] == task["document_import_intent"]
    assert docs.engine.of("run")[0][2]["attachments"] == [
        {"resourceId": _record(docs, path)["resource"]["resourceId"]} for path in saved]


@pytest.mark.parametrize("answer,reason", [
    ([], "document_import_outcome_unknown"),
    ({"content": None}, "document_import_outcome_unknown"),
    ({"storeId": "store-b"}, "document_import_store_mismatch"),
], ids=["list-answer",
        "content", "other-store"])
def test_an_unusable_import_answer_is_an_unknown_outcome_the_childs_next_start_recovers(docs, answer, reason):
    """An accepted declaration answered by an object too malformed to compare leaves the outcome unknown:
    the child is woken and its next start replays the same key. An answer naming another store or other
    bytes is evidence and still ends the child unrun."""
    from ouroboros import subagent_bootstrap, subagent_runtime

    accepted = docs.engine._import

    def unusable_once(body, key):
        docs.engine._import = accepted
        result = accepted(body, key)
        return {**result, **answer} if isinstance(answer, dict) else answer

    docs.engine._import = unusable_once
    task = _first_start_task(docs, "reuse")
    wake = subagent_bootstrap.bootstrap_before_context(docs.ctx, task, _HARNESS)
    if reason != "document_import_outcome_unknown":
        assert wake == "" and docs.ctx._configured_startup_refusal["reason"] == reason
        return
    assert wake, ("the host ended the child unrun", getattr(docs.ctx, "_configured_startup_refusal", None))
    receipt = json.loads(wake)
    assert (receipt["startup"]["reason"], receipt["startup"]["definitely_unrun"]) == (reason, True), receipt
    saved = _record(docs)
    assert "subagent_availability" not in task and saved["state"] == "send_possible"
    custody._CUSTODY.clear()
    started = json.loads(subagent_runtime.delegate_start_entry(docs.ctx, "").text)
    assert started["status"] == "started", started
    assert {call[1] for call in docs.engine.of("import")} == {saved["import_key"]}
    assert docs.engine.of("run")[0][2]["attachments"] == [{"resourceId": "res_1"}] and len(docs.engine.resources) == 1


def test_a_definite_document_refusal_still_ends_the_child_unrun(docs):
    """Only an import a later start settles wakes the child: a route that admits no such document
    ends it unrun and typed, as before."""
    from ouroboros import subagent_bootstrap

    docs.engine.inputs = [{"kind": "file", "mime_types": ["application/pdf"], "max_bytes": 10, "max_count": 1}]
    task = _first_start_task(docs, "reuse")
    assert subagent_bootstrap.bootstrap_before_context(docs.ctx, task, _HARNESS) == ""
    assert docs.ctx._configured_startup_refusal["reason"] == "document_route_unsupported"
    assert task["subagent_availability"]["status"] == "unavailable" and docs.engine.of("import") == []


# -- the record vocabulary --------------------------------------------------------------------

def test_receipts_survive_normalization_only_for_their_own_bytes(docs):
    from ouroboros.contracts.task_contract import normalize_attachment_manifest

    assert _start(docs.ctx, attachment_paths=["attachments/brief.md"])["status"] == "started"
    row = dict(docs.rows["attachments/brief.md"])
    receipts = carried_receipts(row, task_document_imports(docs.root, "t-docs"))
    plain = normalize_attachment_manifest([row])
    assert "engine_imports" not in plain[0]
    kept = normalize_attachment_manifest([{**row, "engine_imports": receipts}])[0]["engine_imports"]
    assert kept == receipts and kept[0]["request"]["expectedStoreId"] == STORE
    for field, value in (("content", {"sizeBytes": row["size"], "sha256": "sha256:" + "0" * 64}),
                         ("mime", "application/pdf"), ("name", "other.md"), ("kind", "image"), ("source", 7)):
        forged = copy.deepcopy(receipts)
        forged[0]["request"][field] = value  # other bytes, or a resource admitted under other semantics
        assert "engine_imports" not in normalize_attachment_manifest([{**row, "engine_imports": forged}])[0], field


def test_the_chain_fold_rebuilds_the_same_import_records(docs):
    docs.engine.faults = [("put", "drop")]
    _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    docs.engine.bindings[_record(docs)["import_key"]]["state"] = "cancelled"
    _start(docs.ctx, attachment_paths=["attachments/brief.md"])
    _start(docs.ctx, attachment_paths=["attachments/brief.md"], _document_intent="explicit")
    live = task_document_imports(docs.root, "t-docs")
    current.rebuild(docs.root, replace=True)
    assert task_document_imports(docs.root, "t-docs") == live


@pytest.mark.parametrize("name", ["brief.md", "BRIEF.markdown"])
def test_markdown_label_does_not_depend_on_the_interpreter(monkeypatch, name):
    import mimetypes

    from ouroboros.chat_uploads import detect_media

    monkeypatch.setattr(mimetypes, "guess_type", lambda *a, **k: (None, None))  # Python 3.10 has no .md
    assert detect_media(b"# Title\n", name) == ("text/markdown", "file")
    assert detect_media(b"plain\n", "notes.txt") == ("application/octet-stream", "file")


def test_a_new_docx_staging_is_labelled_without_a_system_mime_table(tmp_path, monkeypatch):
    """The interpreter's own table (no system mime.types; 3.10 to 3.12 have no .docx) still labels
    a new DOCX staging with the DOCX MIME a route can declare; other suffixes follow the table."""
    import mimetypes

    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.chat_uploads import detect_media

    builtin = mimetypes.MimeTypes(filenames=())
    monkeypatch.setattr(mimetypes, "guess_type", lambda url, strict=True: builtin.guess_type(url, strict))
    docx = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    zipped = b"PK\x03\x04" + b"\0" * 26
    assert detect_media(zipped, "Memo.DOCX") == (docx, "file")
    assert detect_media(zipped, "sheet.xlsx") == (builtin.guess_type("x.xlsx")[0] or "application/octet-stream", "file")
    (tmp_path / "memo.docx").write_bytes(zipped)
    row, = stage_task_attachments(tmp_path, "t-docx", [{"path": str(tmp_path / "memo.docx"), "label": "memo.docx"}])
    assert (row["status"], row["mime"]) == ("staged", docx), row


# -- the transport --------------------------------------------------------------------------

def test_gateway_sends_the_saved_key_and_exact_body_and_types_engine_refusals():
    from ouroboros.gateways.claudexor_uploads import upload_import_supported

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, request.headers.get("Idempotency-Key"),
                     request.headers.get("Content-Type"), request.content))
        if request.url.path == "/v2/uploads/imports" and json.loads(request.content).get("expectedStoreId") != STORE:
            return httpx.Response(409, json={"code": "store_mismatch", "message": "another store"})
        if request.url.path == "/v2/uploads/imports":
            return httpx.Response(200, json={"storeId": STORE, "state": "open", "uploadId": "upl_1"})
        return httpx.Response(200, json={"uploadId": "upl_1", "state": "uploaded"})

    gateway = _gateway(handler)
    body = {"expectedStoreId": STORE, "kind": "file", "mime": "text/markdown", "name": "brief.md",
            "source": "ouroboros-task-input:t/attachments/brief.md", "content": {"sizeBytes": 3, "sha256": "sha256:x"}}
    assert gateway.import_upload(body, idempotency_key="key-1")["state"] == "open"
    assert gateway.put_upload_bytes("upl_1", b"abc")["state"] == "uploaded"
    with pytest.raises(ClaudexorUnavailable) as refused:
        gateway.import_upload({**body, "expectedStoreId": "other"}, idempotency_key="key-1")
    assert (refused.value.code, refused.value.status_code) == ("store_mismatch", 409)
    (m1, p1, k1, _, raw), (m2, p2, _, ctype, data), _ = seen
    assert (m1, p1, k1, json.loads(raw)) == ("POST", "/v2/uploads/imports", "key-1", body)
    assert (m2, p2, ctype, data) == ("PUT", "/v2/uploads/upl_1/bytes", "application/octet-stream", b"abc")
    assert upload_import_supported([IMPORT_DESCRIPTOR])
    assert not upload_import_supported([{**IMPORT_DESCRIPTOR, "path": "/v2/uploads"}])
    assert not upload_import_supported([{k: v for k, v in IMPORT_DESCRIPTOR.items() if k != "requestSchema"}])
