"""Every whole-map reader of the task bindings shares one projection per revision; a bind moves it by its delta.

The bindings grow with every bound task (thousands of rows on long-lived installs) and routing, the census and the
live-log addressing seam read them per root and per frame: one process map per ``(epoch, seq)``
(``store_bindings.projection``), refreshed by the rows written since, never re-read whole while it stands.
"""

from __future__ import annotations

import pytest

from ouroboros import projects_registry as registry
from ouroboros import store_bindings
from tests._bindings import load_bindings, save_bindings


@pytest.fixture
def bound(tmp_path):
    """A room with one bound task."""
    registry.bind_task_to_project(tmp_path, "t1", "alpha", origin={"absent": "system"})
    yield tmp_path
    store_bindings.forget(tmp_path)


def _row_reads(monkeypatch) -> list:
    """The ``where`` of every bindings row read (``store_bindings._Rows``): whole map, delta or addressed."""
    seen, real = [], store_bindings._Rows.__init__

    def spy(self, txn, where="", params=(), **kwargs):
        seen.append(where)
        real(self, txn, where, params, **kwargs)

    monkeypatch.setattr(store_bindings._Rows, "__init__", spy)
    return seen


def _read_everything(root) -> None:
    registry.project_chat_for_task(root, "t1")
    registry.project_id_for_task(root, "t1", strict=True)
    registry.all_task_project_bindings(root)
    registry.all_task_project_bindings(root, strict=True)
    registry.project_task_bindings(root)
    registry.RoomResolver(root)("t1")
    registry.RoomResolver(root, strict=True)("t1")


def test_whole_map_readers_share_one_projection_until_a_bind_moves_it_by_its_delta(bound, monkeypatch):
    store_bindings.forget(bound)
    reads = _row_reads(monkeypatch)
    _read_everything(bound)
    assert reads == [""], "one whole read serves every map reader of this revision"
    shared = store_bindings.projection(bound)
    assert store_bindings.projection(bound) is shared and registry.RoomResolver(bound).bindings is shared
    assert load_bindings(bound)["bindings"] == dict(shared), "no reader mutated it"

    registry.bind_task_to_project(bound, "t2", "alpha", origin={"absent": "system"})
    reads.clear()
    assert registry.project_id_for_task(bound, "t2", strict=True) == "alpha"
    assert reads == ["WHERE b.seq > ?"], "the next reader takes only the rows written since"
    assert store_bindings.projection(bound) is not shared and list(store_bindings.projection(bound)) == ["t1", "t2"]
    assert registry.project_binding_for_task(bound, "t2")["project_id"] == "alpha"


def test_display_bindings_place_a_card_only_by_an_exact_positive_binding(bound):
    """The display map keeps the binding its writer stored and places nothing for any other spelling of one."""
    data = load_bindings(bound)
    kept = data["bindings"]["t1"]
    odd = {"string-chat": {"project_chat_id": str(kept["project_chat_id"])}, "boolean-chat": {"project_chat_id": True},
           "negative-chat": {"project_chat_id": -5}, "padded-id": {"project_id": " alpha "},
           "number-id": {"project_id": 7}}
    data["bindings"].update({tid: {**kept, **change, "task_id": tid} for tid, change in odd.items()})
    save_bindings(bound, data)
    shown = registry.all_task_project_bindings(bound, strict=True)
    assert set(shown) == {"t1"} and shown["t1"]["project_id"] == "alpha"
    assert registry.all_task_bindings(bound) == {"t1": kept["project_chat_id"]}


def test_a_failed_bind_leaves_no_trace_in_any_reader(bound, monkeypatch):
    _read_everything(bound)  # the projection is warm

    def refused(*_args, **_kwargs):
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(store_bindings, "bind", refused)
        with pytest.raises(OSError):
            registry.bind_task_to_project(bound, "t2", "alpha", origin={"absent": "system"})

    assert registry.project_binding_for_task(bound, "t2") is None
    assert registry.project_id_for_task(bound, "t2", strict=True) == ""
    assert "t2" not in registry.project_task_bindings(bound) and "t2" not in registry.all_task_project_bindings(bound)
    assert registry.RoomResolver(bound)("t2") == 0
    assert registry.project_chat_for_task(bound, "t1") > 0  # the stored binding still reads


@pytest.mark.parametrize("held_chat", [None, True, "1200", 0, -1, 2**63])
def test_strict_binding_validates_the_held_address_before_using_the_reservation(tmp_path, monkeypatch, held_chat):
    data = {"work": {"project_id": "alpha", "project_chat_id": held_chat}}
    monkeypatch.setattr(registry, "_map", lambda *_: data)
    rooms = registry.RoomResolver(tmp_path, strict=True, reserved={"alpha": {"chat_id": 1300}})
    with pytest.raises(ValueError):
        rooms.binding_chat("work")
    assert rooms.binding_chat("unbound") == 0


def test_strict_binding_keeps_the_registry_address_for_a_valid_held_address(tmp_path, monkeypatch):
    data = {"work": {"project_id": "alpha", "project_chat_id": 1200}}
    monkeypatch.setattr(registry, "_map", lambda *_: data)
    rooms = registry.RoomResolver(tmp_path, strict=True, reserved={"alpha": {"chat_id": 1300}})
    assert rooms.binding_chat("work") == 1300
    assert registry.RoomResolver(tmp_path).binding_chat("work") == 1200


def test_a_held_malformed_row_is_unavailable_to_a_strict_reader_and_absent_to_a_display(bound):
    save_bindings(bound, {"bindings": {**load_bindings(bound)["bindings"], "broken": None}})
    for read in (lambda: registry.project_binding_for_task(bound, "broken", strict=True),
                 lambda: registry.project_id_for_task(bound, "broken", strict=True),
                 lambda: registry.project_chat_for_task(bound, "broken", strict=True),
                 lambda: registry.project_task_bindings(bound, strict=True)):
        with pytest.raises(ValueError):
            read()
    assert registry.project_binding_for_task(bound, "broken") is None and registry.project_chat_for_task(bound, "broken") == 0
    assert registry.project_binding_for_task(bound, "absent", strict=True) is None, "an absent row is unbound"
