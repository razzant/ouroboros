"""What bind, update and create of one Project cost beside unrelated rooms, with the admission basis prepared first.

``measure`` drives the real writers and checks what they saved. ``check`` holds the law: one whole decode of the
registry under each writer hold on identifiable files. Count the clone a macOS cell commit reads back, a decode
outside the lock (the basis, the date of the room) and the parts of one operation (``:seed``, ``:touch``, ``:dialog``)
apart. Only ``check`` fails on an extra decode, so ``measure`` also serves to compare two versions.
"""
from __future__ import annotations

import collections
import contextlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from ouroboros.contracts.chat_id_policy import project_chat_id
from tests._cost_meter import CostMeter, caller, tag_of, tagged

TARGET, NEW, TASK = "target", "new-room", "incoming"
_OLD = "2020-01-01T00:00:00.000001+00:00"  # as wide as a live stamp: a cell commit keeps the length
_SAID = "2020-01-01T09:00:00Z"
_CLOSURE = {"at": "2022-01-01T00:00:00+00:00", "by": "owner", "note": "Filed"}

# Each metered part: the function that takes the writer lock, and whether it commits.
PARTS = {
    "bind": ("bind_task_to_project", False), "bind:touch": ("update_project", True), "bind:dialog": (None, False),
    "bind_again": ("bind_task_to_project", False),
    "pin": ("update_project", True), "pin_again": ("update_project", False), "empty": ("update_project", False),
    "create:seed": ("ensure_project_cognition", False), "create": ("create_project", True),
    "create_again:seed": ("ensure_project_cognition", False), "create_again": ("create_project", False),
}
OPERATIONS = tuple(tag for tag in PARTS if ":" not in tag)
_WRITES = ("registry_write_bytes", "registry_clone_attempts", "registry_clones", "registry_clone_bytes", "registry_update_reads",
           "registry_replaces")


class ExtraDecode(AssertionError):
    """Writers that decode the whole registry once more than they take its lock."""


class _Meter(CostMeter):
    def __init__(self, root):
        super().__init__(root, registry_io=True)
        self.decodes = collections.defaultdict(collections.Counter)

    def add(self, kind, amount=1, **kwargs):
        if kind == "json_chars":
            from ouroboros import project_registry_recovery as recovery

            stack = [name.rsplit(".", 1)[-1] for name in caller(4).split(" <- ")]
            if stack[0] == "read_document":
                where = ("clone" if "_save_cell" in stack else "certify" if "_certify_commit" in stack
                         else "writer" if recovery._HELD.get() is not None else "outside")
                self.decodes[tag_of()].update({where: 1, "chars": amount})
        return super().add(kind, amount, **kwargs)


def _seed(root: Path, size: int):
    """``size`` rooms with the target in the middle. Every other room has one bound task, and Main
    has one message of another task for each. All rooms already carry their cognition."""
    from ouroboros import project_registry_recovery as recovery, projects_registry as registry, room_messages
    from ouroboros.project_closure import apply_closed
    from tests._bindings import save_bindings
    from tests._dialogue import import_all, seed

    template = registry.create_project(root, TARGET, name="Target", origin="owner_ui", settings={})
    assert template.pop("created") and template["cognition"]
    said = [dict(chat_id=1, ts="2020-01-01T05:00:00Z", direction="out", task_id=f"unrelated-{index}", text="Other work")
            for index in range(size)]
    said.append(dict(chat_id=1, ts=_SAID, direction="out", task_id=TASK, text="Work before binding"))
    seed(root, archives={"chat_20200101T000000.jsonl": said})
    import_all(root)
    # Date the history while the target is the only room: dating each neighbour reads the whole registry.
    assert room_messages.run(root, lambda: False)["state"] == "done"

    rows, bindings, chats = [], {}, {project_chat_id(TARGET), project_chat_id(NEW)}
    states, serial = collections.Counter(), 0
    while len(rows) < size - 1:
        pid, serial = f"quiet-{serial:08d}", serial + 1
        chat = project_chat_id(pid)
        if chat in chats:
            continue
        chats.add(chat)
        row = dict(template, id=pid, name=f"Room {pid}", chat_id=chat, routing_incarnation=f"{chat:032x}",
                   created_at=_OLD, last_active_at=_OLD)
        state = ("active", "closed", "tombstoned")[len(rows) % 3]
        if state == "closed":
            assert apply_closed(row, _CLOSURE)
        elif state == "tombstoned":
            row.update(lifecycle=recovery.PROJECT_TOMBSTONED, tombstoned_at=_OLD)
        states[state] += 1
        rows.append(row)
        task = "task-" + pid
        bindings[task] = dict(task_id=task, project_id=pid, project_chat_id=chat, bound_at=_OLD, origin_absent="system")
    rows.insert(len(rows) // 2, dict(template, last_active_at=_OLD))
    registry._save(root, {"projects": rows})
    save_bindings(root, {"bindings": bindings})
    return dict(size=size, neighbours=dict(states), skipped_collisions=serial - len(bindings),
                registry_bytes=recovery.registry_path(root).stat().st_size)


def measure(root: Path, size: int, *, cold=False) -> dict:
    """``{"manifest", "parts": {tag: {"counts", "decodes", "holds"}}}`` for ``PARTS`` and each ``basis:<operation>``."""
    from ouroboros import install_identity, store

    with install_identity.acting_as(root):
        install_identity.initialize_install()
        try:
            return _exercise(root, size, cold)
        finally:
            store.close_connections_under(root)


def _exercise(root, size, cold):
    from ouroboros import project_registry_recovery as recovery, projects_registry as registry, room_messages
    from ouroboros import store, store_bindings, utils

    manifest = _seed(root, size)
    path, chat = recovery.registry_path(root), project_chat_id(TARGET)
    # Without an inode the writer deliberately reloads and certification can read the primary again.
    with path.open("rb") as source:
        if not (path.parent.stat().st_ino and path.lstat().st_ino and os.fstat(source.fileno()).st_ino):
            pytest.skip("Single-decode cost requires non-zero file identities")
    neighbours = registry.project_task_bindings(root, strict=True)  # also warms this process's map
    assert len(neighbours) == size - 1 and not room_messages.read(root)[0].get(chat)
    holds, enter, widths, certified = collections.defaultdict(list), recovery._qualified_writer, {}, set()

    @contextlib.contextmanager
    def held(*args, **kwargs):
        owners = [name.rsplit(".", 1)[-1] for name in caller(5).split(" <- ")]
        holds[tag_of()].append(next(name for name in owners if name not in ("writer_lock", "_file_write_lock")))
        with enter(*args, **kwargs) as writer:
            if writer.enforced and writer.certificate:
                certified.add(tag_of())
            yield writer

    def part(name, call):
        return lambda *args, **kwargs: tagged(f"{tag_of()}:{name}", lambda: call(*args, **kwargs))

    def step(tag, call, pid=TARGET):
        """The answer, and the fields that changed by room, or None when the very file is still there."""
        def published():
            return path.read_bytes(), utils.file_identity(path.stat())

        before = published()
        basis = tagged("basis:" + tag, lambda: registry.project_admission_view(
            root, pid, allow_unregistered=True, frozen=tag not in ("pin", "pin_again", "empty")))
        answer = tagged(tag, lambda: call(basis))
        after = published()
        assert before[0].isascii() and after[0].isascii()
        widths["bind:touch" if tag == "bind" else tag] = len(before[0]), len(after[0])
        if after == before:
            return answer, None
        old, new = ({row["id"]: row for row in json.loads(raw)["projects"]} for raw, _ in (before, after))
        assert list(new)[:len(old)] == list(old), tag
        return answer, {room: {key for key in row.keys() | old.get(room, {}).keys()
                               if row.get(key) != old.get(room, {}).get(key)}
                        for room, row in new.items() if row != old.get(room)}

    def bind(basis):
        return registry.bind_task_to_project(
            root, TASK, TARGET, chat, origin={"absent": "system"}, admission_basis=basis)

    def update(**fields):
        return lambda basis: registry.update_project(root, TARGET, admission_basis=basis, return_changed=True, **fields)

    def create(basis):
        return registry.create_project(root, NEW, name="New", origin="owner_ui", settings={}, admission_basis=basis)

    if cold:
        store_bindings.forget(root)
    store.close_connections_under(root)  # the meter installs callbacks on freshly opened handles
    with patch.object(recovery, "_qualified_writer", held), \
            patch.object(registry, "utc_now_iso", lambda: "2026-01-01T00:00:00.000001+00:00"), \
            patch.object(registry, "touch_project", part("touch", registry.touch_project)), \
            patch.object(registry, "ensure_project_cognition", part("seed", registry.ensure_project_cognition)), \
            patch.object(room_messages, "bound", part("dialog", room_messages.bound)), _Meter(root) as meter:
        first, changed = step("bind", bind)
        assert changed == {TARGET: {"last_active_at"}}, changed
        assert room_messages.read(root)[0][chat] == _SAID
        bound = registry.project_task_bindings(root, strict=True)
        assert bound.keys() - neighbours.keys() == {TASK} and neighbours.items() <= bound.items()
        assert (bound[TASK]["project_id"], bound[TASK]["project_chat_id"]) == (TARGET, chat)
        again, changed = step("bind_again", bind)
        assert changed is None and again["bound_at"] == first["bound_at"]
        assert registry.project_task_bindings(root, strict=True) == bound

        (row, wrote), changed = step("pin", update(pinned=True))
        assert wrote and row["pinned"] is True and changed == {TARGET: {"pinned"}}, changed
        for tag, fields in (("pin_again", {"pinned": True}), ("empty", {})):
            (row, wrote), changed = step(tag, update(**fields))
            assert not wrote and row["pinned"] is True and changed is None, (tag, changed)

        made, changed = step("create", create, NEW)
        assert made.pop("created") and changed.keys() == {NEW}, changed
        replay, changed = step("create_again", create, NEW)
        assert replay.pop("created") is False and replay == made and changed is None, changed

        tags = {tag for tag in meter.tags() if not tag.startswith("bg:")}
        assert tags == {*PARTS, *("basis:" + tag for tag in OPERATIONS)}, tags
        parts = {tag: dict(counts=meter.snapshot(tag)["counts"], decodes=dict(meter.decodes[tag]), holds=holds[tag])
                 for tag in sorted(tags)}
    return {"manifest": manifest, "cold_bindings": cold, "parts": parts, "widths": widths, "certified": sorted(certified)}


def unrelated(sample: dict, tag: str) -> dict:
    """The counters of one part without the registry documents it decoded: what must not grow with other rooms."""
    counts, chars = dict(sample["parts"][tag]["counts"]), sample["parts"][tag]["decodes"].get("chars", 0)
    counts["json_chars"] = counts.get("json_chars", 0) - chars
    counts["read_bytes:root"] -= chars + counts.get("registry_update_reads", 0)
    return counts


def check(sample: dict) -> None:
    """Owners, commits and decodes of one sample. ``ExtraDecode`` only when a second decode is all that is wrong."""
    from ouroboros import platform_layer

    extra = {}
    for tag, part in sample["parts"].items():
        counts, decodes, holds = part["counts"], part["decodes"], part["holds"]
        owner, commits = PARTS.get(tag, (None, False))  # a basis takes no lock
        assert holds == ([owner] if owner else []), (tag, holds)
        assert decodes.get("outside", 0) == (not owner) and not decodes.get("certify"), (tag, decodes)
        # A cell commit decodes its clone only once it holds both; a refused first or second one publishes whole.
        clones = counts.get("registry_clones", 0)
        assert clones in (0, 1, 2) and decodes.get("clone", 0) == (clones == 2), (tag, decodes, counts)
        checks = counts.get("registry_update_reads", 0)
        assert counts.get("registry_read_bytes") == decodes["chars"] + checks, (tag, decodes, counts)
        if commits:
            before, after = sample["widths"][tag]
            assert counts.get("registry_replaces") == 1, (tag, counts)
            assert counts.get("registry_clone_bytes", 0) == clones * before, (tag, counts)
            attempts = counts.get("registry_clone_attempts", 0)
            if tag == "create" or not platform_layer.IS_MACOS:
                assert not attempts, (tag, counts)
            elif tag in sample["certified"]:
                assert attempts == min(2, clones + 1), (tag, counts)
            written = counts.get("registry_write_bytes", 0)
            if clones == 2:  # both staged cells are read back in full, but only the cells were written
                assert checks == 2 * before == 2 * after, (tag, counts)
                assert written == 2 * (5 if tag == "pin" else len(json.dumps(_OLD))), (tag, counts)
            else:  # on an unqualified file system only the primary is written
                assert not checks and written == after * (2 if tag in sample["certified"] else 1), (tag, counts)
        else:
            assert not any(counts.get(key) for key in _WRITES), (tag, counts)
        spare = decodes.get("writer", 0) - len(holds)
        assert spare in (0, 1), (tag, decodes)
        if spare:
            extra[tag] = decodes["writer"]
    for tag in ("bind", "bind_again", "bind:dialog"):  # a growth bound also accepts two samples that metered no SQL
        counts = sample["parts"][tag]["counts"]
        assert counts.get("vm_steps", 0) > 0 and counts.get("statements", 0) > 0, (tag, counts)
        if tag != "bind:dialog":
            assert (counts.get("writes", 0) > 0) == (tag == "bind"), (tag, counts)
    if extra:
        raise ExtraDecode(f"whole registry decodes under one writer hold: {extra}")
