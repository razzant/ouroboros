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

    from ouroboros import memory_view as mv, memory_view_job
    from ouroboros.memory_view_job import canonical_view, core_fingerprint, frames, joined, view_sha256
    from tests import _memory_view_synthetic as syn

    captured = syn.snapshot(room_facts=syn.room(lane1=[{"line": 'quote " back\\slash\nline \U0001f600 кириллица', "pos": 1, "kind": "human"}]),
                            story=[{"id": "a", "text": "\u2028 control \x07"}, {"id": "b"}], conversations=[])
    text = mv.snapshot_json(captured)
    assert "".join(joined(frames(captured))) == text
    held = canonical_view(captured)
    assert held == mv.snapshot_from_json(text) and mv.snapshot_json(held) == text
    assert held.chronicle_sequence == captured.chronicle_sequence
    assert view_sha256(held) == view_sha256(captured) == hashlib.sha256(text.encode("utf-8")).hexdigest()
    payload = {"base_prompt": "b", "user_content": ["u", {"z": 1}], "bible_md": 'q"', "semi_stable_text": "\U0001f600"}
    other = dataclasses.replace(captured, story=({"id": "a", "text": "another word"},))
    names = [core_fingerprint(*core) for core in ((payload, captured), (payload, None), (payload, other),
                                                  ({**payload, "base_prompt": "c"}, captured))]
    assert len(set(names)) == 4, "the view, its absence and every other part tell two cores apart"
    monkeypatch.setattr(memory_view_job, "frames", lambda _view: pytest.fail("the view was written out once more"))
    assert core_fingerprint(payload, held) == names[0], "the same view, by the fingerprint it already has"


def test_a_view_leaves_with_its_plan(tmp_path, monkeypatch):
    from tests.test_memory_view_modes import _built

    core, plan = _built(tmp_path, monkeypatch, books=0)
    built = plan(10_000_000)
    gone = weakref.ref(core.memory_view)
    del core, plan, built
    gc.collect()
    assert gone() is None  # no cache of this process keeps a view beyond the plan that held it
