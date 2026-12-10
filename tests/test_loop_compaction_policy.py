"""Deletion-first loop policy: the round rewrites nothing unless the mind asked for a view."""

from __future__ import annotations

from types import SimpleNamespace

import pytest


def _ctx(tmp_path, *, pending=None, progress=None):
    from ouroboros import loop

    inner = SimpleNamespace(_pending_compaction=pending)
    return loop._CompactionRoundContext(
        tools=SimpleNamespace(_ctx=inner),
        drive_root=tmp_path,
        drive_logs=tmp_path / "logs",
        task_id="task",
        round_idx=77,
        event_queue=None,
        emit_progress=lambda text, *, incident=None: (progress.append(text) if progress is not None else None),
    )


def test_no_manual_request_is_byte_identical_at_every_round(tmp_path, monkeypatch):
    from ouroboros import context_compaction as cc, loop

    def forbidden(*_a, **_kw):
        raise AssertionError("fixed/routine compaction must not run")

    monkeypatch.setattr(cc, "compact_tool_history_llm", forbidden)
    messages = [{"role": "user", "content": "x" * 1_500_000}]
    result = loop._run_round_compaction(messages, _ctx(tmp_path))
    assert result is messages


def test_a_saved_count_only_request_is_dropped_and_disclosed_without_a_materializer(tmp_path, monkeypatch):
    """Restore rechecks independent observations before the round discards the old request.

    The mind's authored view (a dict) still reaches the authored path.
    """
    import json

    from ouroboros import context_compaction as cc, loop, loop_round_limits, model_send_seal
    from ouroboros.owner_wait import continuation_state, restore_continuation_state

    monkeypatch.setattr(cc, "compact_tool_history_llm",
                        lambda *_a, **_kw: pytest.fail("a count-only request must not reach the materializer"))
    progress: list[str] = []
    context = _ctx(tmp_path, progress=progress)
    resumed = context.tools._ctx
    resumed.task_id = context.task_id
    resumed.drive_root = resumed.budget_drive_root = tmp_path
    resumed.task_metadata = {"delegation_role": "subagent"}  # no unrelated root roster or skill rows

    source = [{"role": "user", "content": "go"}]
    saved = SimpleNamespace(task_id=context.task_id, drive_root=tmp_path, budget_drive_root=tmp_path,
                            _pending_compaction=4)
    observations = (("_last_context_observation", "a" * 64), ("_inspected_context_view", "b" * 64))
    for name, digest in observations:
        setattr(saved, name, {"revision": digest, "messages": source, "tool_schemas": [],
                              "physical_source_ref": {"sha256": digest}})
    monkeypatch.setattr(model_send_seal, "read_context_observation_exposure",
                        lambda _ctx, _rows, ref, **_kw: ("redacted_projection", [
                            {"unit_id": "unit:0:0:fixture", "raw_sha256": ref["sha256"]}], [ref["sha256"]]))
    state = json.loads(json.dumps(continuation_state(saved, source, {}, {}, 77, [], set())))
    messages = []
    restore_continuation_state(context.tools, state, messages, {}, {}, set())
    assert messages == source and type(resumed._pending_compaction) is int and resumed._pending_compaction == 4
    assert not progress
    for name, digest in observations:
        view = getattr(resumed, name)
        assert view["exposure_version"] == model_send_seal.PHYSICAL_EXPOSURE_VERSION
        assert view["exposed_units"] == [{"unit_id": "unit:0:0:fixture", "raw_sha256": digest}]
        assert view["physical_carriers"] == [digest]

    result = loop._run_round_compaction(messages, context)
    assert result is messages and result == source and resumed._pending_compaction is None
    assert progress == ["Context view kept unchanged: a saved count-only reclaim named a retired helper; "
                        "fold with compact_context(working_note=...)."]

    seen = []
    monkeypatch.setattr(loop_round_limits, "_run_authored_context_view",
                        lambda messages, ctx, pending, names: seen.append(pending) or messages)
    authored = {"observed": {}, "working_note": "My own account."}
    context = _ctx(tmp_path, pending=authored, progress=progress)
    assert loop._run_round_compaction(messages, context) is messages
    assert seen == [authored] and len(progress) == 1
