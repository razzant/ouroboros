"""Positive and negative controls for composed ChatOutbound metadata."""
from __future__ import annotations

import pytest

from tests import test_contracts as contracts


SOURCE = '''
def send(evt, ctx):
    meta = evt.get("progress_meta") if isinstance(evt.get("progress_meta"), dict) else {}
    def row(text, **marks):
        ctx.send(progress_meta={
            **{key: value for key, value in meta.items() if key not in ("task_phase",)},
            "card_row": "timeline", **marks})
    row("receipt", terminal_receipt="retained_work")
'''


def collect(tmp_path, source):
    path = tmp_path / "producer.py"
    path.write_text(source, encoding="utf-8")
    return contracts._collect_literal_progress_meta_keys(path)


def test_closed_helper_keywords_are_collected_including_new_keys(tmp_path):
    assert collect(tmp_path, SOURCE) == {"card_row", "terminal_receipt"}
    assert collect(tmp_path, SOURCE.replace("marks", "flags")) == {"card_row", "terminal_receipt"}
    widened = SOURCE.replace('terminal_receipt="retained_work"',
                             'terminal_receipt="retained_work", undeclared=True')
    assert collect(tmp_path, widened) == {"card_row", "terminal_receipt", "undeclared"}


@pytest.mark.parametrize("old,new", [
    (', **marks})', ', **unknown})'),
    ('terminal_receipt="retained_work"', '**dynamic'),
    ('key: value', 'key + "_renamed": value'),
])
def test_unproven_compositions_fail_closed(tmp_path, old, new):
    with pytest.raises(AssertionError, match="dynamic keys"):
        collect(tmp_path, SOURCE.replace(old, new))


def test_sibling_function_cannot_certify_a_helper_call(tmp_path):
    source = SOURCE.replace('    row("receipt", terminal_receipt="retained_work")', '')
    source += '\ndef other():\n    row("receipt", terminal_receipt="retained_work")\n'
    with pytest.raises(AssertionError, match="dynamic keys"):
        collect(tmp_path, source)


def test_removing_the_receipt_field_from_the_wire_contract_fails(tmp_path, monkeypatch):
    from ouroboros.gateway.contracts import ChatOutbound

    monkeypatch.delitem(ChatOutbound.__annotations__, "terminal_receipt")
    with pytest.raises(AssertionError, match="terminal_receipt"):
        contracts.test_chat_outbound_declares_progress_meta_keys_used_by_runtime(tmp_path)


def test_the_published_chat_frame_keeps_the_optional_receipt_discriminator():
    from ouroboros.gateway.schema import contract_document

    document = contract_document()
    name = next(frame["outbound"] for frame in document["ws"]["messages"] if frame["type"] == "chat")
    schema = document["schemas"][name]
    assert schema["properties"]["terminal_receipt"] == {"enum": ["retained_work"]}
    assert "terminal_receipt" not in schema.get("required", ())


def test_a_childs_lineage_merges_beneath_the_frames_own_metadata_through_one_helper():
    """``_send_message`` puts a child's lineage beneath the frame's own metadata through ``_beneath_lineage``, never a
    dict literal with dynamic keys the wire-contract scan cannot read: the event's facts win, in the order the merge
    always had (the child's keys first); without child lineage the metadata is returned as it was."""
    from supervisor.events_chat_delivery import _beneath_lineage

    meta, child = {"delegation_role": "own", "x": 1}, {"delegation_role": "subagent", "subagent_task_id": "c"}
    merged = _beneath_lineage(meta, child)
    assert merged == {"delegation_role": "own", "subagent_task_id": "c", "x": 1}
    assert list(merged) == ["delegation_role", "subagent_task_id", "x"] and merged is not child
    assert meta == {"delegation_role": "own", "x": 1} and child == {"delegation_role": "subagent", "subagent_task_id": "c"}
    assert _beneath_lineage(None, {}) is None and _beneath_lineage(meta, {}) is meta
    assert _beneath_lineage(None, child) == child
