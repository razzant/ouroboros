"""One context build holds one instance of its captured memory view; no consumer copies or mutates it.

The fit plan, the floor's inventory and selection, and the memory line each read ``core.memory_view``: the capture as
its canonical JSON gives it back, made piece by piece (``memory_view_job.canonical_view``). No text of the whole view is
built for a plan and none is parsed: at a long history that text is the largest object of a start.
"""

from __future__ import annotations

import gc
import weakref

import pytest


def test_one_build_holds_one_instance_of_its_view_and_no_reader_takes_another(tmp_path, monkeypatch):
    from ouroboros import context_view_facts, memory_floor, memory_view as mv, memory_view_job
    from tests.test_memory_view_modes import _built

    core, plan = _built(tmp_path, monkeypatch, books=0)
    before = mv.snapshot_json(core.memory_view)
    monkeypatch.setattr(mv, "snapshot_json", lambda *_: (_ for _ in ()).throw(AssertionError("the whole text was built")))
    monkeypatch.setattr(mv, "snapshot_from_json", lambda *_: (_ for _ in ()).throw(AssertionError("a text was parsed")))
    monkeypatch.setattr(memory_view_job, "view_of", lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("a second instance")))
    monkeypatch.setattr(memory_view_job, "frames", lambda _view: (_ for _ in ()).throw(AssertionError("the view was written out")))

    built = plan(10_000_000)
    assert memory_floor.view_inventory(built, "max")
    assert context_view_facts.memory_snapshot(built) is core.memory_view is built.core.memory_view
    context_view_facts.memory_facts(built, "max")
    assert memory_floor.select_view(built, "max", []).core.memory_view is core.memory_view

    monkeypatch.undo()
    assert mv.snapshot_json(core.memory_view) == before


def test_the_held_view_is_its_canonical_json_and_its_fingerprint_is_the_whole_texts(monkeypatch):
    import dataclasses
    import hashlib
    import json

    from ouroboros import memory_view as mv, memory_view_job
    from ouroboros.memory_view_job import canonical_view, core_fingerprint, frames, joined, view_sha256
    from tests import _memory_view_synthetic as syn

    captured = syn.snapshot(room_facts=syn.room(lane1=[{"line": 'quote " back\\slash\nline \U0001f600 кириллица', "pos": 1, "kind": "human"}]),
                            story=[{"id": "a", "text": "\u2028 control \x07"}, {"id": "b"}], conversations=[])
    text = mv.snapshot_json(captured)
    assert "".join(joined(frames(captured))) == text
    held, digest = canonical_view(captured), hashlib.sha256(text.encode("utf-8")).hexdigest()
    with monkeypatch.context() as patch:
        patch.setattr(memory_view_job, "frames", lambda _view: pytest.fail("the view was written out once more"))
        assert view_sha256(held) == digest, "taken as the view was made"
    assert held == mv.snapshot_from_json(text) and mv.snapshot_json(held) == text
    assert held.chronicle_sequence == captured.chronicle_sequence and view_sha256(captured) == digest
    payload = {"base_prompt": "b", "user_content": ["u", {"z": 1}], "bible_md": 'q"', "semi_stable_text": "\U0001f600"}
    for view, name in ((held, digest), (None, "")):
        whole = json.dumps({**payload, "memory_view_sha256": name}, ensure_ascii=False, sort_keys=True)
        assert core_fingerprint(dict(reversed(payload.items())), view) == hashlib.sha256(whole.encode("utf-8")).hexdigest()
    other = dataclasses.replace(held, story=({"id": "a", "text": "another word"},))
    assert core_fingerprint(payload, other) != core_fingerprint(payload, held), "a changed copy carries no old name"


def test_a_view_leaves_with_its_plan(tmp_path, monkeypatch):
    from tests.test_memory_view_modes import _built

    core, plan = _built(tmp_path, monkeypatch, books=0)
    built = plan(10_000_000)
    gone = weakref.ref(core.memory_view)
    del core, plan, built
    gc.collect()
    assert gone() is None  # no cache of this process keeps a view beyond the plan that held it
