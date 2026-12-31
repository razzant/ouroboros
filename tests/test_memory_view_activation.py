"""The memory view's capture and the one activation of the chronicle (``ouroboros.memory_view``).

A capture activates the chronicle exactly once (the one legacy import, no model call);
until the import has completed the view still renders, names the reason and reads no
chat chain. The first capture on an empty install creates the chronicle, the second
writes nothing. The module imports no model client and computes no "folded" verdict of
its own. Each rule is pinned in both directions.
"""
from __future__ import annotations

import ast
import dataclasses
import hashlib
import json
import pathlib

import pytest

from ouroboros import chat_chain
from ouroboros import memory_view as mv
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.store import StoreBusy
from tests import _memory_inventory_shared as shared

REPO = pathlib.Path(__file__).resolve().parents[1]
MAIN_TASK = {"id": "turn0001", "chat_id": 1}


def _files(root: pathlib.Path) -> dict:
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(root.rglob("*")) if path.is_file()}


def _count_activations(monkeypatch) -> list:
    calls = []
    real = ChronicleStore.ensure_activated

    def counting(self, **kwargs):
        calls.append(kwargs)
        return real(self, **kwargs)

    monkeypatch.setattr(ChronicleStore, "ensure_activated", counting)
    return calls


def test_a_capture_activates_the_chronicle_exactly_once_and_imports_the_legacy_memory(tmp_path, monkeypatch):
    rooms = shared.world(tmp_path, activate=False)
    calls = _count_activations(monkeypatch)
    spec = mv.view_spec_for_task(MAIN_TASK, tmp_path)
    assert calls == []  # choosing the spec activates nothing
    snapshot = mv.capture_memory_view(tmp_path, MAIN_TASK, spec)
    assert len(calls) == 1 and calls[0] == {}  # one non-waiting activation per capture
    # The first capture after activation reads its open rows live: their stored facts are the job's to fill.
    assert snapshot.active and snapshot.store_status == {"state": "active", "tail_facts": "filling"}
    assert snapshot.frontier == {"status": "exact", "pos": 10}
    assert ChronicleStore(tmp_path).activation()["kind"] == "activation"
    # The next capture finds the receipt (the fast path) and still activates once.
    mv.capture_memory_view(tmp_path, {"id": "proj0001", "chat_id": rooms["alpha"]}, spec)
    assert len(calls) == 2


@pytest.mark.parametrize("receipt", [
    {"kind": "import_pending", "reason": "legacy_memory_lock_busy"},
    {"kind": "import_refused", "reason": "invalid", "detail": "x", "conflict_ids": ["a"]},
])
def test_an_import_not_completed_leaves_a_view_with_its_reason_and_reads_no_chain(tmp_path, monkeypatch, receipt):
    shared.world(tmp_path, activate=False)
    spec = mv.view_spec_for_task(MAIN_TASK, tmp_path)
    monkeypatch.setattr(ChronicleStore, "ensure_activated", lambda self, **kw: dict(receipt))

    def no_chain(*_a, **_k):
        raise AssertionError("the chain is not read before the import has completed")

    monkeypatch.setattr(chat_chain, "iter_rows", no_chain)
    monkeypatch.setattr(chat_chain, "iter_room_rows", no_chain)
    snapshot = mv.capture_memory_view(tmp_path, MAIN_TASK, spec)
    assert not snapshot.active
    assert snapshot.store_status == {"state": receipt["kind"], "reason": receipt["reason"]}
    assert snapshot.story == () and snapshot.conversations == () and snapshot.marks == ()
    assert snapshot.room == {"room_id": "1", "label": "Main"} and snapshot.frontier == {}
    assert mv.snapshot_json(snapshot) == _old_snapshot_json(snapshot)


@pytest.mark.parametrize("error", [ValueError("chronicle authority shortened"), TimeoutError("lock"), OSError("io")])
def test_a_journal_that_cannot_be_opened_still_leaves_a_view(tmp_path, monkeypatch, error):
    shared.world(tmp_path)

    def broken(self, **_kw):
        raise error

    monkeypatch.setattr(ChronicleStore, "ensure_activated", broken)
    snapshot = mv.capture_memory_view(tmp_path, MAIN_TASK, mv.ROLE_DEFAULTS["integrator"])
    assert snapshot.store_status["state"] == "journal_unreadable"
    assert type(error).__name__ in snapshot.store_status["reason"]
    assert not snapshot.active and snapshot.story == ()
    assert mv.snapshot_json(snapshot) == _old_snapshot_json(snapshot)


def test_the_first_capture_on_an_empty_install_creates_the_chronicle_and_the_second_writes_nothing(tmp_path):
    spec = mv.view_spec_for_task(MAIN_TASK, tmp_path)
    assert not (tmp_path / "memory" / "chronicle").exists()
    first = mv.capture_memory_view(tmp_path, MAIN_TASK, spec)
    assert first.active and (tmp_path / "memory" / "chronicle" / "records.jsonl").is_file()
    before = _files(tmp_path)
    second = mv.capture_memory_view(tmp_path, MAIN_TASK, spec)
    assert second == first and _files(tmp_path) == before


def test_the_snapshot_round_trips_through_its_canonical_json(tmp_path):
    shared.world(tmp_path)
    task = {"id": "kid00001", "chat_id": 1, "delegation_role": "subagent",
            "metadata": {"governing_owner_words": [{"text": "Do the inventory", "source": "initial_user"}]}}
    spec = mv.view_spec_for_task(task, tmp_path)
    snapshot = mv.capture_memory_view(tmp_path, task, spec)
    text = mv.snapshot_json(snapshot)
    assert text == _old_snapshot_json(snapshot)
    assert mv.snapshot_from_json(text) == snapshot and mv.snapshot_json(mv.snapshot_from_json(text)) == text
    assert "Do the inventory" in snapshot.owner_words  # the helper's owner words are captured
    no_words = mv.capture_memory_view(tmp_path, task, mv.ROLE_DEFAULTS["integrator"])
    assert no_words.owner_words == ""


def test_a_default_childs_capture_holds_the_story_floor_its_parent_carried(tmp_path, caplog):
    """A default child's start reads its parent's level of my story from its own capture, as carried; an integrating
    focus holds the whole horizon and never takes one (BIBLE P1), a declared child holds no story, and a floor written
    for other forms is named once in the log and not held."""
    from ouroboros import context, memory_floor

    shared.world(tmp_path)
    floor = {"forms": memory_floor.FORMS_VERSION, "sequence": 3, "F5": [[[14, 0, 1], [14, 0, 2]]]}
    child = {"id": "kid00001", "chat_id": 1, "delegation_role": "subagent", "story_floor": floor}

    def held(task, **kwargs):
        return context._capture_memory_view(task, tmp_path, None, **kwargs)[1].story_floor
    assert held(child) == floor
    assert held({**child, "delegation_role": ""}) == {} and held(child, declared=True) == {}
    assert held({**child, "story_floor": {**floor, "forms": memory_floor.FORMS_VERSION + 1}}) == {}
    assert "A carried story floor of other forms is not read" in caplog.text


def _old_snapshot_json(snapshot):
    data = dataclasses.asdict(snapshot)
    data.pop("chronicle_sequence")
    if not data["owner_words_sources"]:
        del data["owner_words_sources"]  # no coordinates: preserve the original wire document
    if not data["story_floor"]:
        del data["story_floor"]  # no default child's story floor: preserve the original wire document
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


@pytest.mark.parametrize("name", ["main", "project", "consciousness", "child_project", "child_main", "nanny"])
def test_snapshot_json_keeps_exact_canonical_bytes(name):
    from tests import _memory_view_synthetic as syn

    snapshot = dataclasses.replace(
        syn.actor(name), frontier={"status": "exact", "pos": 2**60},
        fallback_refusals=({"id": "source", "kind": "unreadable", "path": ""},),
        waiting={"notes": {"rooms": [("1", 2)]},
                 "values": [None, True, False, -0.0, 1.25, [], {}, "Кириллица / 雪 / \"quoted\" / \\ / \n"]},
        owner_words="Exact owner words\nSecond line.", chronicle_sequence=17,
    )
    before = dataclasses.asdict(snapshot)
    expected = _old_snapshot_json(snapshot)
    assert mv.snapshot_json(snapshot) == expected
    assert "chronicle_sequence" not in json.loads(expected)
    assert mv.snapshot_json(dataclasses.replace(snapshot, chronicle_sequence=99)) == expected
    assert dataclasses.asdict(snapshot) == before
    assert mv.snapshot_json(mv.snapshot_from_json(expected)) == expected
    # Only a default child's view carries its parent's story floor; it round-trips, and no other view's bytes move.
    assert "story_floor" not in json.loads(expected)
    floor = {"forms": 3, "sequence": 7, "F5": [[[14, 1_000, 100], [14, 1_009, 109]]], "F3": ["1001"]}
    seeded = mv.snapshot_json(dataclasses.replace(snapshot, story_floor=floor))
    assert json.loads(seeded)["story_floor"] == floor and mv.snapshot_from_json(seeded).story_floor == floor
    assert mv.snapshot_json(mv.snapshot_from_json(seeded)) == seeded != expected


@pytest.mark.parametrize("error,state", [(OSError("busy"), "journal_unreadable"), (MemoryError("no room"), None)])
def test_a_journal_that_cannot_be_opened_is_named_and_an_out_of_memory_is_never_called_one(error, state):
    """A view is drawn without my story only where the journal itself refuses; for want of memory none is drawn."""
    from types import SimpleNamespace

    def refuses():
        raise error

    store = SimpleNamespace(ensure_activated=refuses)
    if state is None:
        with pytest.raises(MemoryError):
            mv._activation(store)
    else:
        assert mv._activation(store)["state"] == state


def test_snapshot_json_excludes_local_attributes_and_keeps_payload_unchanged():
    from ouroboros import memory_floor
    from tests import _memory_view_synthetic as syn

    snapshot = syn.actor("main")
    expected, before = _old_snapshot_json(snapshot), dataclasses.asdict(snapshot)
    story, room, groups = snapshot.story, snapshot.room, snapshot.conversations
    snapshot.piece(("probe",), lambda: "not canonical")
    memory_floor.degradable_elements(snapshot)
    object.__setattr__(snapshot.spec, "_not_a_field", object())
    assert "_pieces" in snapshot.__dict__ and "_floor_elements" in snapshot.__dict__
    assert mv.snapshot_json(snapshot) == expected
    assert dataclasses.asdict(snapshot) == before
    assert snapshot.story is story and snapshot.room is room and snapshot.conversations is groups


def test_snapshot_json_does_not_build_an_asdict_copy(monkeypatch):
    from tests import _memory_view_synthetic as syn

    snapshot = syn.actor("main")
    expected = _old_snapshot_json(snapshot)

    def forbidden(*args, **kwargs):
        raise AssertionError("snapshot serialization rebuilt an asdict tree")

    monkeypatch.setattr(mv.dataclasses, "asdict", forbidden)
    assert mv.snapshot_json(snapshot) == expected


def test_snapshot_json_rejects_unknown_payload_objects():
    snapshot = mv.MemoryViewSnapshot(mv.ViewSpec("integrator"), {"state": "active"}, {"bad": object()})
    with pytest.raises(TypeError):
        mv.snapshot_json(snapshot)


def _imports(name: str):
    tree = ast.parse((REPO / "ouroboros" / name).read_text(encoding="utf-8"))
    top, nested = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            (top if node in tree.body else nested).update(names)
    return tree, top, nested


def test_the_view_imports_no_model_client_or_retired_memory_machinery_and_crosses_domains_lazily():
    tree, top, nested = _imports("memory_view.py")
    imported = top | nested
    forbidden = ("ouroboros.llm", "ouroboros.consolidator", "ouroboros.room_consolidation", "ouroboros.chronicle_view")
    assert not [name for name in imported if name.startswith(forbidden)], imported
    # D17 (owner words, projects), D06 (own room) and D07 (the nanny fact) are reached only inside functions.
    lazy = {"ouroboros.owner_words", "ouroboros.dialogue_evidence", "ouroboros.subagent_dispatch_notes"}
    assert lazy <= nested and not lazy & top
    assert not {"ouroboros.project_dialogue", "ouroboros.projects_registry"} & top
    # The guard has teeth: the same check flags a module that imports the model client.
    probe = ast.parse("from ouroboros.llm import LLMClient\n")
    assert any(isinstance(node, ast.ImportFrom) and node.module.startswith(forbidden) for node in ast.walk(probe))


def test_the_floor_imports_no_model_client_and_reads_nothing_of_its_own():
    tree, top, nested = _imports("memory_floor.py")
    imported = top | nested
    assert not [name for name in imported if name.startswith(("ouroboros.llm", "ouroboros.consolidator"))], imported
    assert {"ouroboros.chronicle_store", "ouroboros.memory_inventory"}.isdisjoint(imported)
    chain = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.module == "ouroboros.chat_chain"]
    assert [alias.name for node in chain for alias in node.names] == ["parse_address"]  # a parser, not a reader
    assert "ouroboros" in top  # memory_view and context_budget, the view's renderer and the one budget frame


def test_the_view_takes_open_and_folded_from_the_inventory_and_reads_no_row_stream_of_its_own():
    tree, _top, _nested = _imports("memory_view.py")
    names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    assert {"legacy_units", "legacy_progress"} <= names  # the one folded rule, consumed
    own = {"iter_rows", "iter_room_rows", "_stream_rows", "_exact_range", "_legacy_row_sets", "_legacy_stream"}
    assert not own & names, own & names
    # The guard has teeth: a module that walks the chain itself is flagged.
    probe = ast.parse("from ouroboros import chat_chain\nrows = chat_chain.iter_rows(root)\n")
    assert own & {node.attr for node in ast.walk(probe) if isinstance(node, ast.Attribute)}


def test_a_journal_that_fails_while_the_story_is_read_still_leaves_a_view(tmp_path, monkeypatch):
    from ouroboros import memory_inventory

    shared.world(tmp_path)

    def broken(*_a, **_k):
        raise ValueError("chronicle authority shortened")

    monkeypatch.setattr(memory_inventory, "legacy_units", broken)
    snapshot = mv.capture_memory_view(tmp_path, MAIN_TASK, mv.ROLE_DEFAULTS["integrator"])
    assert snapshot.store_status == {"state": "journal_unreadable",
                                     "reason": "ValueError: chronicle authority shortened"}
    assert mv.render_story(snapshot).startswith("## My story — unavailable now (ValueError: chronicle authority")
    monkeypatch.undo()
    healthy = mv.capture_memory_view(tmp_path, MAIN_TASK, mv.ROLE_DEFAULTS["integrator"])
    assert healthy.active and mv.render_story(healthy).startswith("## My story\n")


def _busy(*_a, **_k):
    raise StoreBusy("another writer holds it")


@pytest.mark.parametrize("where", ["a row's body", "the whole store", "under my other rooms"])
def test_a_dialogue_that_cannot_be_read_takes_the_conversations_and_nothing_my_journal_gave(tmp_path, monkeypatch, where):
    """A dialogue store that fails after my journal answered: my marks, the story if it was read, what waits in my journal
    and its position stay, each reader is told the gap, and the view is not ``active``: nothing follows from what it lacks."""
    from ouroboros import dialogue_store, memory_sealing
    from ouroboros.context_view_facts import registry_fact
    from tests.test_mark_anchors import ctx_for, mark

    shared.world(tmp_path)
    assert mark(ctx_for(tmp_path), "KEEP_THIS: read the diff before editing.", {"tool": "edit_text"})["ok"]
    child = {"id": "kid00001", "chat_id": 1, "delegation_role": "subagent", "parent_task_id": "turn0001"}
    spec, helper = mv.view_spec_for_task(MAIN_TASK, tmp_path), mv.view_spec_for_task(child, tmp_path)
    whole = mv.capture_memory_view(tmp_path, MAIN_TASK, spec)
    assert whole.active and whole.story and whole.conversations and registry_fact(whole) == ""
    assert "not be read at this start" not in mv.working_sources_line(helper, mv.capture_memory_view(tmp_path, child, helper))
    if where == "a row's body":
        monkeypatch.setattr(chat_chain, "rows_by_address", _busy)
        monkeypatch.setattr(chat_chain, "read_by_address", _busy)
    elif where == "the whole store":
        monkeypatch.setattr(dialogue_store, "transaction", _busy)
    else:
        monkeypatch.setattr(memory_sealing, "linked_rows", _busy)
    pinned, marks_of = [], ChronicleStore.active_marks
    monkeypatch.setattr(ChronicleStore, "active_marks",
                        lambda self, *args: pinned.append(self._pinned() is not None) or marks_of(self, *args))
    short = mv.capture_memory_view(tmp_path, MAIN_TASK, spec)

    assert not short.active and short.store_status["state"] == "dialogue_unreadable"
    assert short.chronicle_sequence == whole.chronicle_sequence and short.marks == whole.marks and pinned and all(pinned)
    assert set(whole.waiting) - set(short.waiting) == {"conversations"}  # not counted: never a zero
    room, story = mv.render_room(short), mv.render_story(short)
    assert "KEEP_THIS" in room and "activated" not in room and "## Other conversations" not in room
    assert "what waits is unknown here, not absent" in registry_fact(short)
    gap = "## This room (Main [chat_id=1])\n\nOpen conversation unavailable now (StoreBusy: another writer holds it)"
    if where == "under my other rooms":  # this one was read before them
        assert short.room == whole.room and gap not in room and room == mv.render_room(dataclasses.replace(whole, conversations=()))
        assert "; my other conversations could not be read" in registry_fact(short)
    else:
        assert short.room == {"room_id": "1", "label": "Main"} and gap in room and "; my conversations could" in registry_fact(short)
    if where == "the whole store":  # the story's own first read met it
        assert story.startswith("## My story — unavailable now (StoreBusy") and mv.LEGACY_FILE not in story
    else:
        assert short.story == whole.story and story == mv.render_story(whole)
    assert mv.snapshot_json(mv.snapshot_from_json(mv.snapshot_json(short))) == mv.snapshot_json(short)
    if where != "the whole store":  # a helper reads neither my other rooms nor a body of this one
        return
    line = mv.working_sources_line(helper, mv.capture_memory_view(tmp_path, child, helper))
    loaded, missing = line.split("Not loaded: ")
    assert "the memory marks of that room" in loaded and "the page of your parent's room" not in loaded
    assert "(it could not be read at this start: StoreBusy: another writer holds it)" in missing


@pytest.mark.parametrize("seam", ["the works", "their focus"])
def test_works_that_cannot_be_listed_leave_my_conversations_and_are_named(tmp_path, monkeypatch, seam):
    from ouroboros import memory_view_conversations, task_store
    from ouroboros.context_view_facts import registry_fact

    shared.world(tmp_path)
    spec = mv.view_spec_for_task(MAIN_TASK, tmp_path)
    whole = mv.capture_memory_view(tmp_path, MAIN_TASK, spec)
    monkeypatch.setattr(*((task_store, "task_facts") if seam == "the works" else
                          (memory_view_conversations, "_running_focus")), _busy)
    short = mv.capture_memory_view(tmp_path, MAIN_TASK, spec)
    assert short.active and short.store_status["running_works"] == "StoreBusy" and "running_works" not in whole.store_status
    assert short.story == whole.story and [group["key"] for group in short.conversations] == [
        group["key"] for group in whole.conversations]
    assert "which works run now could not be read whole (StoreBusy)" in registry_fact(short)


def test_the_answer_path_takes_no_model_client_and_runs_no_paid_memory_upkeep():
    """Rendering my memory is free, never a paid pass: the builder accepts no model client
    or fit callback, and the assembler imports no model client or memory writer."""
    import inspect

    from ouroboros.context import build_llm_messages

    params = inspect.signature(build_llm_messages).parameters
    assert {"llm", "fit_candidate"}.isdisjoint(params) and "tool_schemas" in params
    _tree, top, nested = _imports("context.py")
    forbidden = ("ouroboros.llm", "ouroboros.consolidator", "ouroboros.room_consolidation", "ouroboros.chronicle_view")
    assert not [name for name in top | nested if name.startswith(forbidden)], top | nested
    # The guard has teeth: the retired upkeep's own import is flagged.
    probe = ast.parse("def f():\n    from ouroboros.consolidator import maintain_memory_pressure\n")
    assert [node.module for node in ast.walk(probe) if isinstance(node, ast.ImportFrom)][0].startswith(forbidden)
