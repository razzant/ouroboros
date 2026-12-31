"""The BATCH child-disposition form's all-or-nothing refusals are typed (I8).

The single ``child_result_disposition`` form publishes a typed
``TOOL_ARG_ERROR``; the batch form returned bare strings, which the classifier
read as ``LEGACY_WARNING`` - an argument error shown to the model as a warning.
Both all-or-nothing branches now publish through the single form's publisher,
with the SAME identifier, so the approved differential row covers both
producers and no golden is regenerated. The registry counts a typed
publication only while ``published.text == result``, so every text here is
asserted byte-identical to the returned string.

A new module because tests/test_child_result_disposition.py sits at 938 of the
1001-line band and these cases would push it over.
"""

import pytest

from tests.test_child_result_disposition import _parent_ctx, _payload, _write_child


def _published_tree_note(ctx, *args, **kwargs):
    """Return (returned_text, published_result_or_sentinel) for one tree_note."""
    from ouroboros.tools.task_tree import _tree_note
    from ouroboros.tools.tool_result import (
        _install_tool_result_sidecar, _published_tool_result, _restore_tool_result_sidecar,
    )

    sentinel = object()
    token = _install_tool_result_sidecar(ctx, sentinel)
    try:
        text = _tree_note(ctx, *args, **kwargs)
        return text, _published_tool_result(ctx, sentinel), sentinel
    finally:
        _restore_tool_result_sidecar(token)


@pytest.mark.parametrize("form", ["single", "batch", "mixed_batch"])
@pytest.mark.parametrize("landed", [False, True])
def test_disposition_append_without_confirmation(tmp_path, monkeypatch, form, landed):
    from ouroboros import task_tree_ledger as ledger, utils
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.tools.join_ledger import _child_result_sha256

    def entry(tid):
        _write_child(tmp_path, tid)
        return {"child_task_id": tid, "disposition": "integrated",
                "child_result_sha256": _child_result_sha256(load_effective_task_result(tmp_path, tid))}

    child = entry("child1")
    payload = {"type": "child_result_disposition"}
    if form == "single":
        payload.update(child)
    else:
        payload["children"] = [child]
        if form == "mixed_batch":
            payload["children"] += [entry("child2"), "not-an-object"]

    path = ledger.tree_ledger_path("parent1", data_root=tmp_path)
    write = utils._write_fd_fully

    def lose_confirmation(fd, data, target):
        if target != path or b'"child1"' not in data:
            return write(fd, data, target)
        if landed:
            write(fd, data, target)  # The complete canonical row exists despite the I/O error.
        raise OSError("lost confirmation on the first decision")

    ctx = _parent_ctx(tmp_path)
    with monkeypatch.context() as fault:
        fault.setattr(utils, "_write_fd_fully", lose_confirmation)
        text, result, _ = _published_tree_note(ctx, "decision", "why", payload=payload)
    assert (result.status, result.code, result.text) == ("unavailable", "LEGACY_UNAVAILABLE", text)
    assert result.meta["operation_outcome"] == "unknown" and result.meta["reason"] == "append_unconfirmed"
    if form != "single":
        confirmed = int(form == "mixed_batch")
        assert result.meta["recorded"] == confirmed and result.meta["unconfirmed"] == 1
        assert f"{confirmed}/{len(payload['children'])} entries confirmed; 1 unconfirmed" in text
    if form == "mixed_batch":
        assert "[child2] OK:" in text and "[entry 2] ⚠️ CHILD_RESULT_DISPOSITION_INVALID:" in text

    def decided():
        return [row["payload"]["child_task_id"] for row in ledger.tree_ledger_rows("parent1", data_root=tmp_path)]

    assert sorted(decided()) == (["child1"] if landed else []) + (["child2"] if form == "mixed_batch" else [])
    retry, _, _ = _published_tree_note(ctx, "decision", "why", payload={"type": "child_result_disposition", **child})
    assert retry.startswith("OK:") and ("idempotent" in retry) == landed
    assert decided().count("child1") == 1


@pytest.mark.parametrize(("tool", "fault"), [
    ("discard_child_result", "before_write"),
    ("discard_child_result", "after_write"),
    ("tree_note", "before_write"),
])
def test_disposition_write_result_survives_registry(tmp_path, monkeypatch, tool, fault):
    from ouroboros import task_tree_ledger as ledger, utils
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.tools.join_ledger import _child_result_sha256
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *a, **k: (True, ""))
    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    parent = _parent_ctx(tmp_path)
    registry._ctx.task_id, registry._ctx.task_metadata = parent.task_id, parent.task_metadata
    _write_child(tmp_path)
    target = ledger.tree_ledger_path(parent.task_id, data_root=tmp_path)
    open_append, write = utils._open_jsonl_append, utils._write_fd_fully

    def refuse_open(path):
        if path == target:
            raise OSError("cannot open this ledger")
        return open_append(path)

    def lose_write_confirmation(fd, data, path):
        write(fd, data, path)
        if path == target:
            raise OSError("lost confirmation after writing the row")

    if fault == "before_write":
        monkeypatch.setattr(utils, "_open_jsonl_append", refuse_open)
    else:
        monkeypatch.setattr(utils, "_write_fd_fully", lose_write_confirmation)
    if tool == "discard_child_result":
        args = {"task_id": "child1", "reason": "not needed"}
    else:
        digest = _child_result_sha256(load_effective_task_result(tmp_path, "child1"))
        args = {"kind": "decision", "text": "not needed", "payload": {
            "type": "child_result_disposition", "children": [
                {"child_task_id": "child1", "disposition": "irrelevant", "child_result_sha256": digest},
            ],
        }}
    result = registry.execute_result(tool, args)
    assert (result.status, result.code) == ("unavailable", "LEGACY_UNAVAILABLE")
    assert result.text.startswith("⚠️ CHILD_RESULT_DISPOSITION_WRITE_FAILED:")
    rows = ledger.tree_ledger_rows(parent.task_id, data_root=tmp_path)
    if fault == "after_write":
        assert result.meta["operation_outcome"] == "unknown" and result.meta["reason"] == "append_unconfirmed"
        assert "may already be" in result.text
        assert [row["payload"]["disposition"] for row in rows] == ["irrelevant"]
    else:
        assert result.meta["operation_outcome"] == "completed_no_effect" and result.meta["reason"] == "append_not_started"
        assert "could not start writing" in result.text and rows == []


def test_batch_envelope_refusal_is_a_typed_argument_error(tmp_path):
    from ouroboros.tools.tool_result import ToolResult

    _write_child(tmp_path)
    text, published, _sentinel = _published_tree_note(
        _parent_ctx(tmp_path), "decision", "why",
        payload={"type": "child_result_disposition", "children": []},
    )
    assert isinstance(published, ToolResult)
    assert published.status == "error"
    assert published.code == "TOOL_ARG_ERROR"
    assert published.text == text  # byte-identical, or the registry untypes it
    assert "CHILD_RESULT_DISPOSITION_INVALID" in text and "atomic no-op" in text


def test_tree_writer_argument_refusal_stays_typed(tmp_path):
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.task_tree_ledger import _MAX_TEXT_CHARS, tree_ledger_rows
    from ouroboros.tools.join_ledger import _child_result_sha256

    _write_child(tmp_path)
    digest = _child_result_sha256(load_effective_task_result(tmp_path, "child1"))
    text, published, _ = _published_tree_note(_parent_ctx(tmp_path), "decision", "x" * (_MAX_TEXT_CHARS + 1), payload={
        "type": "child_result_disposition", "child_task_id": "child1", "disposition": "integrated", "child_result_sha256": digest,
    })
    assert (published.code, published.text) == ("TOOL_ARG_ERROR", text)
    assert f"text has {_MAX_TEXT_CHARS + 1} characters, 1 more than the {_MAX_TEXT_CHARS} of one entry" in text
    assert tree_ledger_rows("parent1", data_root=tmp_path) == []


def test_zero_recorded_batch_publishes_the_whole_returned_string(tmp_path):
    from ouroboros.task_tree_ledger import tree_ledger_rows
    from ouroboros.tools.tool_result import ToolResult

    _write_child(tmp_path)
    text, published, _sentinel = _published_tree_note(
        _parent_ctx(tmp_path), "decision", "why",
        payload={"type": "child_result_disposition", "children": [
            {"child_task_id": "stranger9", "disposition": "irrelevant",
             "child_result_sha256": "1" * 64},
            "not-an-object",
        ]},
    )
    assert isinstance(published, ToolResult)
    assert published.code == "TOOL_ARG_ERROR"
    # The per-entry lines are part of it: publishing the header alone would
    # break the equality and silently fall back to LEGACY_WARNING.
    assert published.text == text
    assert "[stranger9]" in published.text and "[entry 1]" in published.text
    assert text.startswith("⚠️ CHILD_RESULT_DISPOSITION_INVALID: 0/2 batch entries were recorded.")
    assert tree_ledger_rows("parent1", data_root=tmp_path) == []


def test_partial_batch_keeps_todays_untyped_text(tmp_path):
    """Explicit residual pin: typing the MIXED case needs a new identifier plus
    a sanctioned regeneration of the classification golden, so it stays a
    warning whose text already names the exact counts."""
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.tools.join_ledger import _child_result_sha256

    _write_child(tmp_path)
    good_hash = _child_result_sha256(load_effective_task_result(tmp_path, "child1"))
    text, published, sentinel = _published_tree_note(
        _parent_ctx(tmp_path), "decision", "why",
        payload={"type": "child_result_disposition", "children": [
            {"child_task_id": "child1", "disposition": "integrated",
             "child_result_sha256": good_hash},
            "not-an-object",
        ]},
    )
    assert published is sentinel, "the mixed case publishes nothing (today's shape)"
    assert text.startswith("⚠️ CHILD_RESULT_DISPOSITION_PARTIAL: 1/2 entries recorded;")


def test_result_disposition_read_gap_is_projected_only_on_the_failed_full_read(tmp_path, monkeypatch):
    from ouroboros import task_tree_ledger as ledger
    from ouroboros.task_status import effective_task_result, load_effective_task_result
    from ouroboros.tools.join_ledger import _child_result_sha256, _current_child_result_disposition

    raw = {**_write_child(tmp_path), "child_result_disposition_read_status": "unavailable"}
    healthy = effective_task_result(tmp_path, raw)
    assert "child_result_disposition_read_status" not in healthy
    assert "child_result_disposition" not in healthy  # readable, undecided
    digest = _child_result_sha256(healthy)
    text, _, _ = _published_tree_note(_parent_ctx(tmp_path), "decision", "used it",
                                      payload=_payload("child1", "integrated", digest))
    assert text.startswith("OK:")

    def interrupted(*_args, **_kwargs):
        raise OSError("fixture: task-tree read interrupted")

    with monkeypatch.context() as patched:
        patched.setattr(ledger, "tree_ledger_rows", interrupted)
        assert "child_result_disposition_read_status" not in effective_task_result(
            tmp_path, raw, materialize_artifacts=False)
        effective = load_effective_task_result(tmp_path, "child1")
        assert effective["child_result_disposition_read_status"] == "unavailable"
        assert _current_child_result_disposition(effective) == ""
        assert _child_result_sha256(effective) == digest
        text, refusal, _ = _published_tree_note(_parent_ctx(tmp_path), "decision", "a new decision",
                                                payload=_payload("child1", "irrelevant", digest))
        assert refusal.status == "unavailable" and refusal.text == text
        assert refusal.meta["operation_outcome"] == "completed_no_effect"
        assert "no decision append was attempted" in text

    restored = load_effective_task_result(tmp_path, "child1")
    assert "child_result_disposition_read_status" not in restored
    assert _current_child_result_disposition(restored) == "integrated"
    assert len(ledger.tree_ledger_rows("parent1", data_root=tmp_path)) == 1


@pytest.mark.parametrize("healthy_peer", [False, True])
def test_batch_keeps_each_disposition_outcome_across_read_failures(tmp_path, monkeypatch, healthy_peer):
    from ouroboros import task_tree_ledger as ledger
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.tools import join_ledger

    children = ["pre", "post"] + (["healthy"] if healthy_peer else [])
    entries = []
    for child in children:
        _write_child(tmp_path, child_id=child)
        digest = join_ledger._child_result_sha256(load_effective_task_result(tmp_path, child))
        entries.append(_payload(child, "integrated", digest))
    entries.append({"child_task_id": "malformed"})
    lookup, append = ledger.child_result_disposition_row, join_ledger.tree_ledger_append
    attempts = []

    def append_once(*args, **kwargs):
        attempts.append(kwargs["payload"]["child_task_id"])
        return append(*args, **kwargs)

    def interrupted(root, parent, child, digest, **kwargs):
        if child == "pre" or (child == "post" and child in attempts):
            raise OSError("fixture: task-tree disposition read interrupted")
        return lookup(root, parent, child, digest, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(ledger, "child_result_disposition_row", interrupted)
        patched.setattr(join_ledger, "tree_ledger_append", append_once)
        text, published, _ = _published_tree_note(_parent_ctx(tmp_path), "decision", "used the results",
            payload={"type": "child_result_disposition", "children": entries})

    assert published.text == text
    assert published.code == ("LEGACY_WARNING" if healthy_peer else "LEGACY_UNAVAILABLE")
    assert published.meta["operation_outcome"] == "unknown"
    assert f"{int(healthy_peer)}/{len(entries)} entries confirmed" in text
    assert "1 unavailable before append, 1 unconfirmed after append" in text
    assert "[pre] ⚠️ Child pre: the prior disposition could not be read; no decision append was attempted." in text
    assert "[post] ⚠️ Child post: its decision append was acknowledged, but the exact decision remains unconfirmed. Inspect the ledger before issuing another disposition." in text
    assert ("[healthy] OK:" in text) == healthy_peer
    assert "[malformed] ⚠️ CHILD_RESULT_DISPOSITION_INVALID" in text
    assert attempts == children[1:]
    assert [row["payload"]["child_task_id"] for row in ledger.tree_ledger_rows("parent1", data_root=tmp_path)] == attempts


def test_batch_meets_read_and_write_failures_beside_a_confirmed_neighbor(tmp_path, monkeypatch):
    """Both #5690 and #5691 failure kinds in ONE batch, beside one confirmed entry."""
    from ouroboros import task_tree_ledger as ledger, utils
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.tools import join_ledger

    entries = []
    for child in ("pre", "lost", "ok"):
        _write_child(tmp_path, child_id=child)
        entries.append(_payload(child, "integrated",
                                join_ledger._child_result_sha256(load_effective_task_result(tmp_path, child))))
    path = ledger.tree_ledger_path("parent1", data_root=tmp_path)
    lookup, write = ledger.child_result_disposition_row, utils._write_fd_fully

    def interrupted(root, parent, child, digest, **kwargs):
        if child == "pre":  # #5690: this child's ledger observation cannot be read
            raise OSError("fixture: task-tree disposition read interrupted")
        return lookup(root, parent, child, digest, **kwargs)

    def lose_confirmation(fd, data, target):
        write(fd, data, target)
        if target == path and b'"lost"' in data:  # #5691: a whole decision loses its confirmation
            raise OSError("fixture: lost confirmation on the lost decision")

    with monkeypatch.context() as patched:
        patched.setattr(ledger, "child_result_disposition_row", interrupted)
        patched.setattr(utils, "_write_fd_fully", lose_confirmation)
        text, published, _ = _published_tree_note(_parent_ctx(tmp_path), "decision", "used the results",
                                                  payload={"type": "child_result_disposition", "children": entries})
    assert published.text == text
    assert (published.status, published.code) == ("unavailable", "LEGACY_UNAVAILABLE")
    assert published.meta["operation_outcome"] == "unknown" and published.meta["reason"] == "append_unconfirmed"
    assert published.meta["recorded"] == 1 and published.meta["unconfirmed"] == 1
    assert "1/3 entries confirmed; 1 unavailable before append, 1 unconfirmed" in text
    assert "[pre] ⚠️ Child pre: the prior disposition could not be read; no decision append was attempted." in text
    assert "[lost] ⚠️ CHILD_RESULT_DISPOSITION_WRITE_FAILED:" in text and "may already be" in text
    assert "[ok] OK:" in text
    assert [row["payload"]["child_task_id"] for row in ledger.tree_ledger_rows("parent1", data_root=tmp_path)] == ["lost", "ok"]


def test_tree_note_text_maxlength_comes_from_the_validator_constant():
    from ouroboros.task_tree_ledger import _MAX_TEXT_CHARS
    from ouroboros.tools.task_tree import get_tools

    schema = next(t.schema for t in get_tools() if t.schema["name"] == "tree_note")
    text_schema = schema["parameters"]["properties"]["text"]
    assert text_schema["maxLength"] == _MAX_TEXT_CHARS
    assert f"<={_MAX_TEXT_CHARS} chars" in text_schema["description"]
    payload_description = schema["parameters"]["properties"]["payload"]["description"]
    assert "tree_note text is the rationale." in payload_description and "500" not in payload_description
    # Disposition enum is shared from the validator SSOT; full prose lives once on payload.disposition
    # (not duplicated on payload.description or children[].disposition).
    payload_props = schema["parameters"]["properties"]["payload"]["properties"]
    single_disp = payload_props["disposition"]
    batch_disp = payload_props["children"]["items"]["properties"]["disposition"]
    assert single_disp["enum"] == batch_disp["enum"] == ["deferred", "integrated", "irrelevant"]
    assert "degraded/best_effort" in single_disp["description"]
    assert "payload.disposition" in batch_disp["description"]
    assert "degraded/best_effort" not in batch_disp["description"]
    assert "degraded/best_effort" not in payload_description
