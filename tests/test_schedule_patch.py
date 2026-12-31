"""The patch seam changes authored fields without borrowing lifecycle authority."""
import copy
import datetime
import json
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros.cancel_intents import request_cancel
from ouroboros.owner_pause import install_fence
from ouroboros.owner_words import SCHEDULE_TEXT, scheduled_text_items
from ouroboros.presence_authority import presence_ceiling_payload
from ouroboros.projects_registry import bind_task_to_project, project_binding_for_task, project_scope_admission
from ouroboros.task_results import list_task_results, load_task_result, write_task_result
from ouroboros.tools.followup import _manage_schedules
from ouroboros.tools.registry_guards import _resource_allowed
from supervisor import queue_schedules as store, schedule_lifecycle as lifecycle, schedule_occurrence as occurrence
from tests._presence_authority_fixtures import _ceiling
from tests._schedule_inputs import (
    _bind, _clock, _events, _gateway, _once_row, _owner_root, _project, _rows, _skill_row, _write, q as _q,
)

q = _q  # private queue, real admission and task-result store


@pytest.fixture
def root(tmp_path, monkeypatch):
    _bind(monkeypatch, tmp_path)
    _write(tmp_path, [{"id": "s1", "name": "Check", "enabled": False, "timezone": "UTC",
                      "trigger": {"type": "once", "run_at": "2099-01-01T00:00:00+00:00"},
                      "task": {"text": "Old objective", "context": "Kept", "metadata": {}},
                      "followup_relation": {"kind": "independent"}}])
    return tmp_path


def patch(root, fields, **kw):
    return lifecycle.patch_scheduled_task("s1", fields, drive_root=root, actor="task:root", reason="Changed promise", **kw)


def test_patch_changes_only_supplied_fields_and_audits_names(root):
    before = _rows(root)[0]
    reply = patch(root, {"name": "New label"})
    row = _rows(root)[0]
    # The audit names the editor; renaming a legacy row supplies no assignment provenance.
    assert row == {**before, "name": "New label", "updated_at": row["updated_at"]}
    assert reply["status"] == "updated" and reply["changed_fields"] == ["name"]
    assert not reply["reconsidered_claim"] and reply["audit"] == "recorded"
    events = _events(root)
    assert [e["phase"] for e in events] == ["intent", "outcome"]
    assert events[0]["operation_id"] == events[1]["operation_id"]
    assert all(e["changed_fields"] == ["name"] for e in events)


def test_new_schedule_resource_default_does_not_require_a_text_supplier(root):
    intent = {"kind": "explicit_none"}
    row = {**_rows(root)[0], "id": "new"}
    lifecycle.upsert_scheduled_task(row, drive_root=root, new_resource_intent=intent)
    saved = next(item for item in _rows(root) if item["id"] == "new")
    assert saved["task"]["metadata"]["resource_intent"] == intent


def test_unchanged_patch_does_not_write_the_table(root):
    path = root / "state/scheduled_tasks.json"
    before = path.read_bytes(), path.stat().st_mtime_ns
    assert patch(root, {"name": "Check"})["status"] == "unchanged"
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before


@pytest.mark.parametrize("fields,status", [
    ({"enabled": True}, "invalid_patch"), ({"objective": ""}, "invalid_template"), ({"trigger": {}}, "invalid_template"),
    ({"trigger": {"type": "cron", "expr": "bad"}}, "invalid_template"),
    ({"trigger": {"type": "once", "run_at": "bad"}}, "invalid_template"),
    ({"timezone": "No/SuchZone"}, "invalid_template"),
    ({"context": None}, "invalid_template"),
])
def test_invalid_patch_is_byte_identical_even_on_legacy_rows(root, fields, status):
    row = {**_rows(root)[0], "skill_content_hash": "old"}
    _write(root, [row])
    before = (root / "state/scheduled_tasks.json").read_bytes()
    assert patch(root, fields)["status"] == status
    assert (root / "state/scheduled_tasks.json").read_bytes() == before
    assert patch(root, {"objective": "Valid"})["status"] == "updated"
    assert "skill_content_hash" not in _rows(root)[0]
    assert [e["phase"] for e in _events(root) if e["action"] == "adopt"] == ["intent", "outcome"]


def test_missing_id_reason_and_withdrawal_refuse_without_writes(root):
    path = root / "state/scheduled_tasks.json"
    before = path.read_bytes()
    assert lifecycle.patch_scheduled_task("absent", {}, drive_root=root, actor="owner", reason="edit")["status"] == "not_found"
    assert lifecycle.patch_scheduled_task("s1", {}, drive_root=root, actor="owner", reason="")["status"] == "reason_required"
    assert path.read_bytes() == before
    row = {**_rows(root)[0], "delete_requested_at": "2026-10-21T00:00:00+00:00"}
    _write(root, [row])
    before = path.read_bytes()
    assert patch(root, {"objective": "Changed"})["status"] == "withdrawn"
    assert path.read_bytes() == before
    lifecycle.mutate_scheduled_task("restore", "s1", drive_root=root, actor="owner", reason="resume")
    assert patch(root, {"objective": "Changed"})["status"] == "updated"


@pytest.mark.parametrize("fields,rearmed", [
    ({"name": "History"}, False), ({"timezone": "Europe/Paris"}, False),
    ({"trigger": {"type": "once", "run_at": "2026-09-21T15:00:00+03:00"}}, False),
    ({"trigger": {"type": "once", "run_at": "2099-01-01T00:00:00+00:00"}}, True),
    ({"trigger": {"type": "cron", "expr": "0 9 * * *"}}, True),
])
def test_consumed_rearm_requires_a_new_trigger(root, fields, rearmed):
    row = _once_row(id="s1", trigger={"type": "once", "run_at": "2026-09-21T12:00:00+00:00"})
    _write(root, [row])
    reply = patch(root, fields)
    same_instant = fields.get("trigger", {}).get("run_at") == "2026-09-21T15:00:00+03:00"
    assert reply["status"] == ("unchanged" if same_instant else "updated")
    assert reply["enabled"] is rearmed
    assert ("completed_at" not in reply) is rearmed
    if rearmed:
        once = fields["trigger"]["type"] == "once"
        assert reply["next_run_at"] == "" if once else reply["next_run_at"]  # a one-shot is due at run_at


def test_paused_unconsumed_row_stays_paused_and_context_can_be_cleared(root):
    reply = patch(root, {"trigger": {"type": "once", "run_at": "2099-02-01T00:00:00+00:00"}, "context": ""})
    assert not reply["enabled"] and reply["task"]["context"] == ""
    assert reply["changed_fields"] == ["context", "trigger"]


@pytest.mark.parametrize("accepted", [False, True])
def test_fingerprint_edit_preserves_basis_and_only_reconsiders_unstarted_claim(root, monkeypatch, accepted):
    row = {**_rows(root)[0], "enabled": True, "hold": {"reason": "capacity"},
           "followup_hold": {"hold_id": "owner-stop"}, "continuation_of": {"task_id": "original"},
           "occurrence": {"phase": "claimed", "task_id": "fired", "token": "original"}}
    _write(root, [row])
    monkeypatch.setattr(occurrence, "_read_back", lambda *a, **k: {"status": "scheduled"} if accepted else {})
    reply = patch(root, {"name": "Renamed"})
    assert reply["reconsidered_claim"] is not accepted
    assert reply["occurrence"] == {"fingerprint": occurrence.fingerprint(row), **row["occurrence"]}
    assert "hold" not in reply and reply["followup_hold"] == row["followup_hold"]
    assert reply["continuation_of"] == row["continuation_of"]


def test_note_edit_preserves_authorship_and_changes_written_time(root):
    row = {**_rows(root)[0], "kind": "notify", "notification": {"text": "Remember", "set_at": "old", "author": "mind"}}
    _write(root, [row])
    assert patch(root, {"context": "extra"})["status"] == "invalid_patch"
    reply = patch(root, {"objective": "Remember this"})
    assert reply["notification"]["text"] == "Remember this"
    assert reply["notification"]["author"] == "mind" and reply["notification"]["set_at"] != "old"


def test_audit_failure_blocks_intent_but_discloses_lost_outcome(root, monkeypatch):
    before = (root / "state/scheduled_tasks.json").read_bytes()
    monkeypatch.setattr(store, "_audit_schedule_mutation", lambda **kw: False)
    refused = patch(root, {"name": "Changed"})
    assert refused["status"] == "audit_unavailable" and refused["audit"] == "not_written"
    assert "operation_id" not in refused and not refused["changed"]
    assert (root / "state/scheduled_tasks.json").read_bytes() == before
    monkeypatch.setattr(store, "_audit_schedule_mutation", lambda **kw: kw["phase"] == "intent")
    reply = patch(root, {"name": "Changed"})
    assert reply["status"] == "updated" and reply["audit"] == "incomplete"
    assert _rows(root)[0]["name"] == "Changed"


def test_patch_refusal_names_a_readable_intent_with_an_unconfirmed_receipt(root, monkeypatch):
    from ouroboros import utils

    path = root / "state/scheduled_tasks.json"
    before = path.read_bytes()
    append = utils.append_jsonl

    def lose_receipt(target, row, **kwargs):
        assert append(target, row, **kwargs)
        return False

    monkeypatch.setattr(utils, "append_jsonl", lose_receipt)
    refused = patch(root, {"name": "Changed"})
    [intent] = _events(root)
    assert (refused["ok"], refused["changed"], refused["status"], refused["audit"]) == (
        False, False, "audit_unavailable", "unconfirmed")
    assert intent["phase"] == "intent" and refused["operation_id"] == intent["operation_id"]
    assert path.read_bytes() == before


def test_corrupt_store_and_lock_timeout_are_typed(root, monkeypatch):
    path = root / "state/scheduled_tasks.json"
    valid = path.read_bytes()
    path.write_text("{torn")
    assert patch(root, {})["status"] == "store_unreadable" and path.read_text(encoding="utf-8") == "{torn"
    path.write_bytes(valid)
    transaction = lifecycle.schedule_table_transaction
    @contextmanager
    def busy(*a):
        raise store.ScheduleLockTimeout("busy")
        yield
    monkeypatch.setattr(lifecycle, "schedule_table_transaction", busy)
    assert patch(root, {})["status"] == "lock_timeout" and path.read_bytes() == valid
    monkeypatch.setattr(lifecycle, "schedule_table_transaction", transaction)
    assert patch(root, {"name": "Changed"})["status"] == "updated"


def test_equal_description_copies_collapse_after_claim_basis_is_remembered(root):
    row = {**_rows(root)[0], "description": "Old objective", "task": {"text": "Old objective", "description": "Old objective"},
           "occurrence": {"phase": "claimed", "task_id": "fired", "token": "same"}}
    _write(root, [row])
    reply = patch(root, {"name": "New name"})
    assert "description" not in reply and "description" not in reply["task"]
    assert reply["occurrence"]["fingerprint"] == occurrence.fingerprint(row)
    _write(root, [row])
    reply = patch(root, {"objective": "New objective"})
    assert "description" not in reply and "description" not in reply["task"]
    row["description"] = "Different description"
    _write(root, [row])
    reply = lifecycle.upsert_scheduled_task(copy.deepcopy(row), drive_root=root)
    assert reply["description"] == "Different description" and "description" not in reply["task"]
    row["task"]["description"] = "Distinct task description"
    _write(root, [row])
    reply = patch(root, {"name": "Keep distinct descriptions"})
    assert reply["description"] == "Different description" and reply["task"]["description"] == "Distinct task description"


def test_legacy_deleted_row_is_refused_without_losing_its_marker(root):
    row = _skill_row("s1", manual_override="deleted")
    _write(root, [row])
    assert patch(root, {"name": "Changed"})["status"] == "withdrawn"
    assert _rows(root) == [row]


@pytest.mark.parametrize("source", ["owner", "skill_manifest"])
def test_retime_does_not_rewrite_non_followup_contract(root, source):
    row = {**_rows(root)[0], "source": source, **({"skill": "demo"} if source == "skill_manifest" else {})}
    task = row["task"]
    contract = {"objective": "Contract objective", "context": "Contract context"}
    task["task_contract"] = contract
    _write(root, [row])
    reply = patch(root, {"trigger": {"type": "once", "run_at": "2099-01-02T00:00:00Z"}})
    assert reply["status"] == "updated" and reply["task"]["task_contract"] == contract


def test_all_allowed_fields_accept_valid_values_without_enabling_a_paused_row(root):
    fields = {"name": "Weekly review", "objective": "Read the updates", "context": "Include the notes",
              "trigger": {"type": "cron", "expr": "0 8 * * 1"}, "timezone": "Europe/Paris", "reasoning_effort": "high"}
    reply = patch(root, fields)
    assert reply["status"] == "updated" and reply["changed_fields"] == sorted(fields)
    assert not reply["enabled"] and reply["next_run_at"]
    assert reply["task"]["text"] == fields["objective"] and reply["task"]["context"] == fields["context"]
    assert reply["task"]["reasoning_effort"] == "high" and reply["timezone"] == "Europe/Paris"
    assert reply["trigger"] == fields["trigger"]


ORIGIN = {"task_id": "earlier-run", "root_task_id": "earlier-tree"}
SCHEDULE_ID = "notes-digest"
NEW_CRON = "15 12 * * *"


def _seed_followup(q, tmp_path, due, *, shape="legacy-project"):
    """Start with stored bytes, before either current writer normalizes the template."""
    folder = tmp_path / "earlier-work"
    folder.mkdir()
    address = {"chat_id": 42}
    template = {"type": "task", "text": "Summarize the notes"}
    metadata = {"source": "task_followup"}
    if shape in {"legacy-place", "place-with-ceiling"}:
        metadata["presence"] = {"binding_id": "b" * 32, "place_id": "test-place"}
        template["task_contract"] = {"workspace": {"root": str(folder.resolve()), "mode": "external"}}
        if shape == "place-with-ceiling":
            template["task_contract"]["capability_ceiling"] = presence_ceiling_payload(
                replace(_ceiling(), inline_max_rounds=10))
    else:
        room_folder = tmp_path / "room-folder"
        room_folder.mkdir()
        room = _project(q, pid="notes", folder=room_folder)
        address = {"chat_id": room["chat_id"], "project_id": room["id"]}
    row = {"id": SCHEDULE_ID, "name": "Notes digest", "source": "task_followup", "enabled": True,
           "timezone": "UTC", "trigger": {"type": "cron", "expr": "0 12 * * *"},
           "next_run_at": due.isoformat(), "task": {**template, **address, "metadata": metadata}}
    if shape == "modern-project":
        row.update(followup_origin=ORIGIN, followup_relation={"kind": "independent"},
                   writer_kind="owner", assignment_writer_recorded=True)
        metadata["resource_intent"] = {"kind": "explicit_resource", "root": str(folder.resolve())}
    elif shape != "legacy-unbound":
        if shape == "legacy-root-only":
            metadata["resource_intent"] = {"kind": "explicit_resource", "root": str(folder.resolve())}
        else:
            metadata["origin_task_id"] = ORIGIN["task_id"]
        if shape != "legacy-task-only":
            metadata["origin_root_task_id"] = ORIGIN["root_task_id"]
    if shape != "legacy-unbound":
        origin, root_id = ORIGIN["task_id"], ORIGIN["root_task_id"]
        if shape == "legacy-task-only":
            root_id = origin
        else:
            write_task_result(q.root, root_id, "running", root_task_id=root_id)
        write_task_result(q.root, origin, "running", root_task_id=root_id,
                          workspace_root=str(folder.resolve()), workspace_mode="external", **address)
    _write(q.root, [row])
    return row, folder.resolve()


def _retime(ctx, cron=NEW_CRON):
    return json.loads(_manage_schedules(ctx, action="update", schedule_id=SCHEDULE_ID,
                                        reason="Move the digest", cron=cron))


def _read_definition(ctx):
    return json.loads(_manage_schedules(ctx, action="get", schedule_id=SCHEDULE_ID))["schedule"]


def _post_edit(ctx, row, task=None, *, trigger=None, **extra):
    with _gateway(ctx.drive_root) as client:
        response = client.post("/api/schedules", json={
            **{key: row[key] for key in ("id", "name", "enabled", "timezone")},
            "trigger": row["trigger"] if trigger is None else trigger,
            **({"task": task} if task is not None else {}), **extra,
        })
    assert response.status_code == 200, response.text
    answer = response.json()
    assert answer["ok"], answer
    return answer


def _admit(q):
    q.queue.check_scheduled_tasks()
    assert len(q.pending) == 1, _rows(q.root)
    [task] = q.pending
    result = load_task_result(q.root, task["id"])
    assert result["schedule_admission"]["status"] == "accepted"
    return task, result


def _retime_by_door(ctx, door, row, *, address=None):
    if door == "tool":
        reply = _retime(ctx)
        assert reply["ok"] and reply["changed_fields"] == ["trigger"], reply
        return
    # A time edit need not send the current row's private contract or lineage.
    if address is None:
        address = {key: row["task"][key] for key in ("chat_id", "project_id") if key in row["task"]}
    task = {"type": row["task"]["type"], "text": row["task"]["text"], **address}
    if "project_id" in task:
        task["metadata"] = {"resource_intent": {"kind": "explicit_none"}, "source": "owner"}
    if door in {"post-stale-task", "post-stale-metadata"}:
        task["metadata"] = {"presence": {"binding_id": "c" * 32}, "source": "owner",
                            "resource_intent": {"kind": "explicit_none"}}
        carrier = task if door == "post-stale-task" else task["metadata"]
        carrier["task_contract"] = {
            "workspace": {"root": "", "mode": ""},
            "capability_ceiling": presence_ceiling_payload(replace(_ceiling(), inline_max_rounds=2)),
        }
    answer = _post_edit(ctx, row, task, trigger={"type": "cron", "expr": NEW_CRON},
                        source="owner", followup_origin={"task_id": "stale-run", "root_task_id": "stale-tree"})
    if door in {"post-stale-task", "post-stale-metadata"}:
        contract_field = "task.task_contract" if door == "post-stale-task" else "task.metadata.task_contract"
        assert {contract_field, "task.metadata.source", "task.metadata.resource_intent",
                "task.metadata.presence"} <= set(answer["ignored_fields"])
        saved = answer["schedule"]["task"]
        assert saved["task_contract"] == row["task"]["task_contract"]
        assert saved["metadata"]["source"] == "task_followup" and "resource_intent" not in saved["metadata"]
        assert "task_contract" not in saved["metadata"]
    return answer


@pytest.mark.parametrize(("door", "shape"), [
    ("tool", "legacy-project"), ("post", "legacy-project"),
    ("tool", "modern-project"), ("post", "modern-project"),
    ("tool", "legacy-place"), ("post", "legacy-place"), ("post-empty-project", "legacy-place"),
    ("post", "place-with-ceiling"), ("post-stale-task", "place-with-ceiling"),
    ("post-stale-metadata", "place-with-ceiling"),
    ("tool", "legacy-task-only"), ("post", "legacy-task-only"),
])
def test_retimed_followup_admits_with_its_original_lineage_and_destination(q, tmp_path, monkeypatch, door, shape):
    clock = _clock(monkeypatch)
    row, folder = _seed_followup(q, tmp_path, clock.instant, shape=shape)
    ctx = _owner_root(tmp_path)
    before = _read_definition(ctx)
    trigger = {"type": "cron", "expr": NEW_CRON}
    origin = {**ORIGIN, "root_task_id": ORIGIN["task_id"]} if shape == "legacy-task-only" else ORIGIN
    assert before["followup_origin"] == origin
    address = {"project_id": ""} if door == "post-empty-project" else None
    _retime_by_door(ctx, door, row, address=address)
    saved = _read_definition(ctx)
    due = clock.instant + datetime.timedelta(minutes=15)
    assert (saved["id"], saved["trigger"], saved["next_run_at"]) == (SCHEDULE_ID, trigger, due.isoformat())
    q.queue.check_scheduled_tasks()
    assert q.pending == [], "the old firing time must no longer admit work"
    clock.instant = due
    task, result = _admit(q)
    receipt = result["schedule_admission"]
    assert (result["status"], receipt["status"], receipt["due_at"], receipt["schedule_id"]) == (
        "scheduled", "accepted", due.isoformat(), SCHEDULE_ID)
    assert _read_definition(ctx)["last_task_id"] == task["id"]
    assert saved["source"] == "task_followup" and saved["followup_origin"] == origin
    expected = {**before["destination"], **(address or {})}
    assert saved["destination"] == expected and saved["author"] == before["author"]
    original_meta = row["task"]["metadata"]
    stored_intent = original_meta.get("resource_intent")
    for admitted in (task, receipt["task"]):
        assert admitted["root_task_id"] == task["id"]  # a new root that carries its origin, not a child of it
        assert admitted["metadata"]["followup_origin"] == origin
        assert admitted["chat_id"] == result["chat_id"] == row["task"]["chat_id"]
        assert (admitted.get("project_id") or "") == result["project_id"] == (row["task"].get("project_id") or "")
        assert admitted["workspace_root"] == str(folder)
        assert admitted["metadata"]["source"] == "task_followup"
        if "presence" in original_meta:
            for key, value in original_meta["presence"].items():
                assert admitted["metadata"]["presence"][key] == value
        else:
            assert admitted["metadata"]["resource_intent"] == (stored_intent or {
                "kind": "explicit_resource", "root": str(folder), "recovered_from": origin["task_id"]})
    stored_meta = saved["task"]["metadata"]
    assert stored_meta["source"] == result["metadata"]["source"] == "task_followup"
    assert stored_meta.get("resource_intent") == stored_intent
    if contract := row["task"].get("task_contract"):
        for admitted in (result, task, receipt["task"]):
            assert {key: admitted["task_contract"][key] for key in contract} == contract


@pytest.mark.parametrize(("door", "control", "shape"), [
    ("tool", "stop", "legacy-project"), ("tool", "pause", "legacy-project"),
    ("post", "stop", "legacy-project"), ("post", "pause", "legacy-project"),
    ("post", "stop", "legacy-root-only"), ("tool", "pause", "legacy-root-only"),
])
def test_retiming_legacy_followup_keeps_origin_stop_and_pause(q, tmp_path, monkeypatch, door, control, shape):
    clock = _clock(monkeypatch)
    row, _ = _seed_followup(q, tmp_path, clock.instant, shape=shape)
    ctx = _owner_root(tmp_path)
    control_id = ORIGIN["root_task_id"]
    if control == "stop":
        if shape == "legacy-project":
            control_id = ORIGIN["task_id"]
        receipt = request_cancel(q.root, control_id, source="http_single", reason="Stop", requested_by="owner")
    else:
        install_fence(q.root, control_id, request_id="pause-earlier-tree")
    _retime_by_door(ctx, door, row)
    if shape == "legacy-root-only":
        saved_origin = _read_definition(ctx)["followup_origin"]
        assert saved_origin["root_task_id"] == ORIGIN["root_task_id"] and not saved_origin.get("task_id")
    clock.instant += datetime.timedelta(minutes=15)
    q.queue.check_scheduled_tasks()
    assert not q.pending
    assert {r["task_id"] for r in list_task_results(q.root)} == set(ORIGIN.values())
    [saved] = _rows(q.root)
    if control == "stop":
        assert saved["followup_hold"]["controls"] == {f"stop:{control_id}": receipt["followup_stop"]["control_id"]}
    else:
        assert saved["followup_wait"] == "origin_owner_paused"


@pytest.mark.parametrize("door", ["tool", "post"])
def test_retiming_legacy_followup_without_origin_does_not_choose_one(q, tmp_path, monkeypatch, door):
    clock = _clock(monkeypatch)
    row, _folder = _seed_followup(q, tmp_path, clock.instant, shape="legacy-unbound")
    ctx = _owner_root(tmp_path)
    _retime_by_door(ctx, door, row)
    visible = _read_definition(ctx)
    assert visible["source"] == "task_followup" and not any(visible["followup_origin"].values())
    clock.instant += datetime.timedelta(minutes=15)
    q.queue.check_scheduled_tasks()
    [saved] = _rows(q.root)
    assert not q.pending and not list_task_results(q.root)
    assert saved["hold"]["reason"] == "resource_intent_unknown" and not saved.get("followup_hold")


@pytest.mark.parametrize(("shape", "bind_root"), [
    pytest.param("legacy-unbound", False, id="legacy-unbound"),
    pytest.param("legacy-root-only", False, id="legacy-root-only"),
    pytest.param("legacy-root-only", True, id="legacy-root-only-in-project"),
])
def test_retiming_followup_with_known_resource_never_credits_an_unknown_task(q, tmp_path, monkeypatch, shape, bind_root):
    clock = _clock(monkeypatch)
    row, folder = _seed_followup(q, tmp_path, clock.instant, shape=shape)
    expected_workspace = str(folder)
    expected_project = row["task"]["project_id"]
    intent = {"kind": "explicit_resource", "root": str(folder)}
    if bind_root:
        # With neither a named Project nor a folder to imply one, only the known root's binding can place the run.
        row["task"].pop("project_id")
        bind_task_to_project(q.root, ORIGIN["root_task_id"], expected_project, origin={"absent": "system"})
        intent, expected_workspace = {"kind": "explicit_none"}, ""
    row["task"]["metadata"]["resource_intent"] = intent
    _write(q.root, [row])
    _retime_by_door(_owner_root(tmp_path), "post", row)
    clock.instant += datetime.timedelta(minutes=15)
    admitted, result = _admit(q)
    expected_root = ORIGIN["root_task_id"] if shape == "legacy-root-only" else ""
    for task in (admitted, result["schedule_admission"]["task"]):
        meta = task["metadata"]
        origin = meta.get("followup_origin") or {}
        assert (task.get("project_id"), task.get("workspace_root") or "") == (expected_project, expected_workspace)
        assert task["root_task_id"] == task["id"]
        assert not meta.get("origin_task_id") and not origin.get("task_id")
        assert (origin.get("root_task_id") or "") == (meta.get("origin_root_task_id") or "") == expected_root
        [objective] = scheduled_text_items(meta, task["task_contract"])
        assert objective["content"] == row["task"]["text"]
        assert "supplier_task_id" not in objective and "supplier" not in objective
        assert meta["billing_group"]["billing_group_id"] == admitted["id"]


@pytest.mark.parametrize("kind", ["system_repo", "explicit_none", "explicit_resource"])
def test_editing_a_followup_with_no_launcher_does_not_attest_a_room(q, tmp_path, monkeypatch, kind):
    from ouroboros.room_membership import OpeningUnavailable, reply_project, reply_rooms
    from ouroboros.work_reply import received_place

    clock = _clock(monkeypatch)
    row, folder = _seed_followup(q, tmp_path, clock.instant, shape="legacy-unbound")
    intent = {"kind": kind}
    if kind == "explicit_resource":
        intent["root"] = str(folder)
    row["task"]["metadata"]["resource_intent"] = intent
    _write(q.root, [row])
    write_task_result(q.root, "editor", "running", chat_id=1)
    edit = q.queue.patch_scheduled_task(row["id"], {"objective": "Review the notes"},
                                        reason="revise", actor="agent:schedule_update", task_id="editor")
    assert edit["status"] == "updated"
    assert edit["task"]["metadata"]["objective_author"]["task_id"] == "editor"
    clock.instant += datetime.timedelta(days=1)
    task, result = _admit(q)
    tid = task["id"]
    rooms = reply_rooms(q.root, [tid])
    for record in (task, result["schedule_admission"]["task"]):
        assert record["project_id"] == "notes" and record["chat_id"] == row["task"]["chat_id"]
        assert record["metadata"]["schedule_occurrence"]["room_proven"] is False
        with pytest.raises(OpeningUnavailable):
            reply_project(rooms, tid, record=record)
    with pytest.raises(OpeningUnavailable):
        reply_project(rooms, tid)
    assert received_place(q.root, tid) is None


def test_same_cron_does_not_rewrite_legacy_followup(q, tmp_path, monkeypatch):
    clock = _clock(monkeypatch)
    row, _folder = _seed_followup(q, tmp_path, clock.instant)
    ctx = _owner_root(tmp_path)
    path = q.root / "state/scheduled_tasks.json"
    before = path.read_bytes(), path.stat().st_mtime_ns
    reply = _retime(ctx, cron=row["trigger"]["expr"])
    assert reply["ok"] and reply["status"] == "unchanged" and not reply["changed"], reply
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert _read_definition(ctx)["followup_origin"] == ORIGIN


def test_unedited_legacy_place_followup_still_fires_from_nested_lineage(q, tmp_path, monkeypatch):
    row, folder = _seed_followup(q, tmp_path, _clock(monkeypatch).instant, shape="legacy-place")
    q.queue.check_scheduled_tasks()
    [task] = q.pending
    receipt = load_task_result(q.root, task["id"])["schedule_admission"]
    assert receipt["status"] == "accepted"
    for admitted in (task, receipt["task"]):
        assert admitted["metadata"]["followup_origin"] == ORIGIN
        assert admitted["metadata"]["presence"]["binding_id"] == row["task"]["metadata"]["presence"]["binding_id"]
        assert admitted["chat_id"] == row["task"]["chat_id"] and admitted["workspace_root"] == str(folder)


def test_editing_legacy_followup_objective_keeps_origin_and_records_editor(q, tmp_path, monkeypatch):
    _, folder = _seed_followup(q, tmp_path, _clock(monkeypatch).instant)
    ctx = _owner_root(tmp_path)
    objective = "Summarize the new notes"
    reply = json.loads(_manage_schedules(ctx, action="update", schedule_id=SCHEDULE_ID,
                                        reason="Update the digest", objective=objective))
    assert reply["ok"] and "objective" in reply["changed_fields"], reply
    [saved] = store.load_schedule_store(q.root)["tasks"]
    assert saved["task"]["text"] == objective
    supplier = saved["task"]["metadata"]["objective_author"]
    assert supplier == {"kind": "task", "task_id": ctx.task_id, "at": supplier["at"]} and supplier["at"]
    q.queue.check_scheduled_tasks()
    [admitted] = q.pending
    assert admitted["description"] == objective and admitted["workspace_root"] == str(folder)
    assert admitted["metadata"]["source"] == "task_followup"
    assert admitted["metadata"]["followup_origin"] == ORIGIN and admitted["metadata"]["objective_author"] == supplier


@pytest.mark.parametrize(("door", "carrier"), [
    ("tool", "task"), ("tool", "metadata"), ("post", "task"), ("post", "metadata"),
    ("post", "ceiling-without-presence"), ("post", "ceiling-without-producer"),
])
def test_editing_a_place_followup_admits_the_edited_text_under_its_original_ceiling(
    q, tmp_path, monkeypatch, door, carrier,
):
    row, folder = _seed_followup(q, tmp_path, _clock(monkeypatch).instant, shape="place-with-ceiling")
    template = row["task"]
    previous = template["task_contract"]
    template["context"] = "Use the earlier notes"
    previous.update(objective=template["text"], context=template["context"])
    if carrier == "metadata":
        template["metadata"]["task_contract"] = template.pop("task_contract")
    elif carrier == "ceiling-without-presence":
        template["metadata"].pop("presence")
    elif carrier == "ceiling-without-producer":
        row.pop("source")  # the folder can still be recovered; the old Place cannot be reattached
        template["metadata"].pop("presence")
    _write(q.root, [row])
    ctx = _owner_root(tmp_path)
    text = {"objective": "Summarize the latest notes", "context": "Use the new notes"}
    if door == "post":  # The editor supplies new text, not a replacement execution contract.
        _post_edit(ctx, row, {"type": "task", "text": text["objective"], "context": text["context"],
                              "chat_id": template["chat_id"]})
        supplier, supplier_task = "schedule_api", None
    else:
        reply = json.loads(_manage_schedules(ctx, action="update", schedule_id=SCHEDULE_ID,
                                            reason="Use the current notes", **text))
        assert reply["ok"] and set(text) <= set(reply["changed_fields"]), reply
        supplier, supplier_task = "task", ctx.task_id
    admitted, result = _admit(q)
    for task in (admitted, result["schedule_admission"]["task"]):
        meta, contract = task["metadata"], task["task_contract"]
        items = scheduled_text_items(meta, contract)
        assert {item["field"]: item["content"] for item in items} == text
        assert all(item["source"] == SCHEDULE_TEXT and item["schedule_id"] == SCHEDULE_ID and item["supplied_at"]
                   and item["supplier"] == supplier and item.get("supplier_task_id") == supplier_task for item in items)
        assert contract["workspace"] == previous["workspace"] and task["workspace_root"] == str(folder)
        assert contract["capability_ceiling"] == previous["capability_ceiling"]
        if carrier == "ceiling-without-producer":
            assert not any(meta["followup_origin"].values())
        else:
            assert meta["followup_origin"] == ORIGIN
        expected_binding = (template["metadata"].get("presence") or {}).get("binding_id")
        assert (meta.get("presence") or {}).get("binding_id") == expected_binding


@pytest.mark.parametrize("replacement", [
    pytest.param({"text": "Summarize the latest notes"}, id="omit-context"),
    pytest.param({"text": "Summarize the latest notes", "context": None}, id="null-context"),
    pytest.param({"description": "Check the reconciled ledger", "context": "Use this month's entries"}, id="omit-text"),
    pytest.param({"text": "", "description": "Check the reconciled ledger", "context": "Use this month's entries"},
                 id="empty-text"),
])
def test_place_post_replaces_stale_text_in_both_contract_carriers(q, tmp_path, monkeypatch, replacement):
    row, folder = _seed_followup(q, tmp_path, _clock(monkeypatch).instant, shape="place-with-ceiling")
    template = row["task"]
    previous = template["task_contract"]
    template["context"] = "Use the earlier notes"
    previous.update(objective=template["text"], context=template["context"])
    meta = template["metadata"]
    meta["task_contract"] = {**previous, "allowed_resources": {"network": False}}
    meta["context_author"] = {"kind": "task", "task_id": ORIGIN["task_id"]}
    _write(q.root, [row])

    _post_edit(_owner_root(tmp_path), row, replacement)
    task, result = _admit(q)
    objective = replacement.get("text") or replacement["description"]
    context = replacement.get("context") or ""
    expected_items = {"objective": objective, **({"context": context} if context else {})}
    for admitted in (task, result["schedule_admission"]["task"]):
        contract, metadata = admitted["task_contract"], admitted["metadata"]
        assert (contract["objective"], contract["context"]) == (objective, context)
        assert {item["field"]: item["content"] for item in scheduled_text_items(metadata, contract)} == expected_items
        assert metadata["objective_author"]["kind"] == "schedule_api"
        if not context:
            assert "context_author" not in metadata
        assert contract["capability_ceiling"] == previous["capability_ceiling"]
        assert contract["allowed_resources"] == {"network": False}
        assert (admitted["chat_id"], admitted["workspace_root"]) == (template["chat_id"], str(folder))
        assert metadata["presence"]["binding_id"] == meta["presence"]["binding_id"]


@pytest.mark.parametrize("replacement", [None, {}, {"type": "task", "text": ""}], ids=["omitted", "empty", "blank"])
def test_place_post_replaces_the_objective_from_the_row_description(q, tmp_path, monkeypatch, replacement):
    row, _ = _seed_followup(q, tmp_path, _clock(monkeypatch).instant, shape="place-with-ceiling")
    ctx = _owner_root(tmp_path)
    _post_edit(ctx, row, {"type": "task", "text": "Summarize the old ledger", "description": "Ledger digest"})
    previous = _read_definition(ctx)["task"]
    assert previous["task_contract"]["objective"] == previous["text"] == "Summarize the old ledger"
    assert previous["description"] == "Ledger digest"

    objective = "Summarize the new ledger"
    _post_edit(ctx, row, replacement, description=objective)
    stored = _read_definition(ctx)["task"]
    assert stored["task_contract"]["objective"] == objective
    supplier = stored["metadata"]["objective_author"]
    assert supplier["kind"] == "schedule_api" and supplier["at"]
    _post_edit(ctx, row, replacement, description=objective)
    assert _read_definition(ctx)["task"]["metadata"]["objective_author"] == supplier

    task, result = _admit(q)
    assert task["text"] == result["objective"] == objective
    for admitted in (task, result, result["schedule_admission"]["task"]):
        contract = admitted["task_contract"]
        assert contract["objective"] == objective
        assert scheduled_text_items(admitted["metadata"], contract) == [{
            "source": SCHEDULE_TEXT, "schedule_id": SCHEDULE_ID, "field": "objective",
            "content": objective, "supplier": "schedule_api", "supplied_at": supplier["at"],
        }]


@pytest.mark.parametrize(("saved_limits", "posted_limits", "nested_limits"), [
    pytest.param({"network": True}, {"network": False}, None, id="tighten-network"),
    pytest.param({"network": False}, {"network": True}, None, id="keep-network-denied"),
    pytest.param({"allow_network": False}, {"network": True}, None, id="keep-legacy-network-denied"),
    pytest.param({"allow_network": False}, {"network": True}, {"network": True, "web": False},
                 id="deny-in-both-contracts"),
])
def test_place_post_keeps_the_stricter_network_limit(q, tmp_path, monkeypatch, saved_limits, posted_limits, nested_limits):
    row, folder = _seed_followup(q, tmp_path, _clock(monkeypatch).instant, shape="place-with-ceiling")
    template = row["task"]
    previous = template["task_contract"]
    previous["allowed_resources"] = saved_limits
    if nested_limits is not None:
        template["metadata"]["task_contract"] = {**previous, "allowed_resources": nested_limits}
    _write(q.root, [row])
    ctx = _owner_root(tmp_path)
    _post_edit(ctx, row, {"type": "task", "text": row["task"]["text"],
                          "metadata": {"allowed_resources": posted_limits}})
    stored = _rows(q.root)[0]["task"]
    task, result = _admit(q)
    assert task["workspace_root"] == str(folder)
    for admitted in (stored, task, result, result["schedule_admission"]["task"]):
        contract = admitted["task_contract"]
        assert contract["workspace"] == previous["workspace"]
        assert contract["capability_ceiling"] == previous["capability_ceiling"]
        # The registry's consumer must reject network use even when two aliases are involved.
        assert not _resource_allowed(SimpleNamespace(task_metadata=admitted["metadata"], task_contract=contract),
                                     "network")
    if nested_limits is not None:
        for part in (stored, stored["metadata"]):
            limits = part["task_contract"]["allowed_resources"]
            assert limits["network"] is False and limits["web"] is False


def test_ordinary_followup_post_does_not_save_an_invalid_ceiling(q, tmp_path, monkeypatch):
    row, folder = _seed_followup(q, tmp_path, _clock(monkeypatch).instant)
    ctx = _owner_root(tmp_path)
    assignment = {"text": row["task"]["text"]}
    table = q.root / "state" / "scheduled_tasks.json"
    before = table.read_bytes()
    with _gateway(q.root) as client:
        response = client.post("/api/schedules", json={
            **{key: row[key] for key in ("id", "name", "enabled", "timezone", "trigger")},
            "task": {**assignment, "metadata": {"task_contract": {"capability_ceiling": {}}}},
        })
    assert response.status_code == 400 and "capability_ceiling" in response.text
    assert table.read_bytes() == before
    stored = _read_definition(ctx)["task"]
    assert all((part.get("task_contract") or {}).get("capability_ceiling") is None
               for part in (stored, stored["metadata"]))

    objective = "Summarize the corrected notes"
    _post_edit(ctx, row, {"text": objective})
    task, result = _admit(q)
    assert task["workspace_root"] == str(folder)
    for admitted in (task, result, result["schedule_admission"]["task"]):
        assert admitted["task_contract"]["objective"] == objective
        assert admitted["task_contract"].get("capability_ceiling") is None


@pytest.mark.parametrize("posted_task", [
    pytest.param(None, id="omitted-task"), pytest.param({}, id="empty-task"),
    pytest.param({"type": "task", "text": ""}, id="blank-text"),
])
def test_place_post_retime_preserves_a_legacy_contract_only_objective(q, tmp_path, monkeypatch, posted_task):
    clock = _clock(monkeypatch)
    row, folder = _seed_followup(q, tmp_path, clock.instant, shape="place-with-ceiling")
    label = row["description"] = "Ledger digest"
    template = row["task"]
    objective, context = template["text"], "Use the earlier ledger entries"
    template["task_contract"].update(objective=objective, context=context)
    template["text"] = ""
    author = {"kind": "task", "task_id": ORIGIN["task_id"], "at": "2026-09-26T12:00:00+00:00"}
    template["metadata"].update(objective_author=author, context_author=author)
    _write(q.root, [row])
    _post_edit(_owner_root(tmp_path), row, posted_task, description=label,
               trigger={"type": "cron", "expr": NEW_CRON})
    [stored] = _rows(q.root)
    saved = stored["task"]
    assert (saved["task_contract"]["objective"], saved["task_contract"]["context"]) == (objective, context)
    assert stored["trigger"]["expr"] == NEW_CRON and stored["description"] == label
    assert saved["chat_id"] == template["chat_id"] and saved["task_contract"]["workspace"]["root"] == str(folder)
    assert saved["metadata"]["objective_author"] == saved["metadata"]["context_author"] == author

    clock.instant += datetime.timedelta(minutes=15)
    task, result = _admit(q)
    assert task["text"] == result["objective"] == objective
    frozen = result["schedule_admission"]["task"]
    assert task["workspace_root"] == frozen["workspace_root"] == str(folder)
    for admitted in (task, result, frozen):
        assert admitted["chat_id"] == template["chat_id"]
        items = scheduled_text_items(admitted["metadata"], admitted["task_contract"])
        assert {item["field"]: item["content"] for item in items} == {"objective": objective, "context": context}
        assert all((item["supplier"], item["supplier_task_id"], item["supplied_at"]) ==
                   ("task", ORIGIN["task_id"], author["at"]) for item in items)


@pytest.mark.parametrize("door", ["tool", "post"])
def test_retime_uses_public_place_assignment_when_the_legacy_contract_is_stale(q, tmp_path, monkeypatch, door):
    clock = _clock(monkeypatch)
    row, folder = _seed_followup(q, tmp_path, clock.instant, shape="place-with-ceiling")
    template = row["task"]
    label = "Weekly digest for the team"
    template.update(description=label, context="Use the latest notes")
    limits = dict(template["task_contract"], constraints="Read only")
    template["task_contract"].update(limits, objective="Summarize the old notes", context="Use yesterday's notes")
    text = {"objective": template["text"], "context": template["context"]}
    supplied_at = clock.instant.isoformat()
    for field in text:
        template["metadata"][f"{field}_author"] = {"kind": "task", "task_id": "earlier-editor", "at": supplied_at}
    _write(q.root, [row])
    ctx = _owner_root(tmp_path)
    if door == "post":
        _post_edit(ctx, row, {"type": "task", "text": text["objective"], "context": text["context"],
                              "description": label}, trigger={"type": "cron", "expr": NEW_CRON})
    else:
        assert _retime(ctx)["changed_fields"] == ["trigger"]
    clock.instant += datetime.timedelta(minutes=15)
    task, result = _admit(q)
    for admitted in (task, result["schedule_admission"]["task"]):
        meta, contract = admitted["metadata"], admitted["task_contract"]
        assert admitted["description"] == label and admitted["workspace_root"] == str(folder)
        assert {key: contract[key] for key in limits} == limits
        items = scheduled_text_items(meta, contract)
        assert {item["field"]: item["content"] for item in items} == text
        assert all((item["supplier"], item["supplier_task_id"], item["supplied_at"]) ==
                   ("task", "earlier-editor", supplied_at) for item in items)


def test_retime_keeps_a_places_chat_and_folder_despite_its_inherited_room(q, tmp_path, monkeypatch):
    clock = _clock(monkeypatch)
    row, folder = _seed_followup(q, tmp_path, clock.instant, shape="place-with-ceiling")
    room_folder = tmp_path / "room-folder"
    room_folder.mkdir()
    room = _project(q, pid="notes", folder=room_folder)
    meta = row["task"]["metadata"]
    authority = {"binding_id": meta.pop("presence")["binding_id"]}
    meta.update(presence_binding_authority=authority, resource_intent={"kind": "room_default", "project_id": room["id"]})
    _write(q.root, [row])
    _retime_by_door(_owner_root(tmp_path), "post", row, address={"project_id": ""})
    clock.instant += datetime.timedelta(minutes=15)
    task, result = _admit(q)
    for admitted in (task, result["schedule_admission"]["task"]):
        assert admitted["chat_id"] == 42 and admitted["workspace_root"] == str(folder)
        assert not admitted.get("project_id")
        assert admitted["metadata"]["presence_binding_authority"] == authority


@pytest.mark.parametrize("door", ["tool", "post"])
def test_retime_keeps_the_stored_modern_origin_without_a_root(q, tmp_path, monkeypatch, door):
    row, _ = _seed_followup(q, tmp_path, _clock(monkeypatch).instant, shape="modern-project")
    origin = {"task_id": ORIGIN["task_id"]}
    _write(q.root, [{**row, "followup_origin": origin}])
    _retime_by_door(_owner_root(tmp_path), door, row)
    [saved] = store.load_schedule_store(q.root)["tasks"]
    assert saved["followup_origin"] == origin and saved["trigger"]["expr"] == NEW_CRON


@pytest.mark.parametrize(("destination", "recover"), [
    *(pytest.param(case, False, id=case) for case in (
        "same-room", "same-room-null-address", "project-only-same-room", "chat-only", "hidden",
        "other-room", "explicit-other-room", "other-room-pinned", "other-room-no-folder", "other-room-system",
        "other-room-padded",
        "main-from-room-default", "main-with-null-ceiling", "main-without-workspace", "intent-only-same-room", "intent-only-main",
    )),
    *(pytest.param(case, True, id=f"recovered-{case}") for case in (
        "same-room", "explicit-other-room", "main-from-room-default", "main-without-workspace", "other-room-pinned",
    )),
])
def test_full_post_admits_the_selected_schedule_address_and_resource(q, tmp_path, monkeypatch, destination, recover):
    clock = _clock(monkeypatch)
    row, folder = _seed_followup(q, tmp_path, clock.instant)
    old_chat, old_project = row["task"]["chat_id"], row["task"]["project_id"]
    chat, project, workspace = old_chat, old_project, str(folder)
    expected_kind = "explicit_resource"
    address = {}
    intent = None
    if destination == "hidden":
        row["task"].update(chat_id=0, project_id="")
        chat, project = 0, ""
    elif destination == "same-room-null-address":
        address = {"project_id": None, "chat_id": None}  # JSON null leaves both destination fields alone
    elif destination == "project-only-same-room":
        address = {"project_id": old_project}  # project supplied, chat omitted
    elif destination == "chat-only":
        chat = 0
        address = {"chat_id": chat}  # an explicit delivery change does not select a new workspace
    elif destination.startswith("intent-only-"):
        row["task"].pop("project_id")
        intent = {"kind": "room_default", "project_id": old_project}
        if destination == "intent-only-same-room":
            expected_kind, workspace = "room_default", str((tmp_path / "room-folder").resolve())
        else:
            chat, project, workspace, expected_kind = 1, "", "", "system_repo"
        address = {"project_id": project}  # the comparison uses the stored intent, not the posted copy
    elif destination != "same-room":
        pinned = destination in ("other-room-pinned", "other-room-padded")
        no_folder = destination in ("main-without-workspace", "other-room-no-folder")
        intent_kind = "explicit_none" if no_folder else "room_default"
        if not pinned:
            intent = {"kind": intent_kind, "project_id": old_project}
        if destination.startswith("main-"):
            # The origin has a result but no Project binding; isolate the stored intent from lineage-based membership.
            for task_id in ORIGIN.values():
                assert not project_binding_for_task(q.root, task_id, strict=True)
            chat, project, workspace = 1, "", ""
            address = {"chat_id": chat, "project_id": project}
            expected_kind = "explicit_none" if intent_kind == "explicit_none" else "system_repo"
        else:
            new_folder = tmp_path / "other-folder"
            new_folder.mkdir()
            room = _project(q, pid="other", folder=new_folder)
            # Without an explicit chat the scheduler uses owner_chat_id, separate from Project scope.
            chat, project, workspace = 1, room["id"], str(new_folder.resolve())
            address = {"project_id": project}
            if destination != "other-room":
                chat = room["chat_id"]
                address["chat_id"] = chat
            expected_kind, workspace = ("explicit_resource", str(folder)) if pinned else ("room_default", workspace)
            if no_folder:
                expected_kind, workspace = "explicit_none", ""
            if pinned and not recover:
                intent = {"kind": "explicit_resource", "root": str(folder)}
            if destination == "other-room-padded":
                address["project_id"] = f" {project} "
            if destination == "other-room-system":
                intent = {"kind": "system_repo"}
                expected_kind, workspace = "system_repo", ""
        assert chat != old_chat
    if recover:
        # A scheduled Project root can name its intent in the result without its own task-to-room binding.
        assert not project_binding_for_task(q.root, ORIGIN["task_id"], strict=True)
        row["task"]["metadata"]["resource_intent"] = {}
        if destination == "same-room":
            intent = {"kind": "room_default", "project_id": old_project}
            expected_kind, workspace = "room_default", str((tmp_path / "room-folder").resolve())
        if intent:
            write_task_result(q.root, ORIGIN["task_id"], "running", metadata={"resource_intent": intent})
    elif intent:
        row["task"]["metadata"]["resource_intent"] = intent
    _write(q.root, [row])
    ctx = _owner_root(tmp_path)
    if destination == "main-with-null-ceiling":
        _post_edit(ctx, row, {"text": row["task"]["text"], "metadata": {"task_contract": {"capability_ceiling": None}}})
        [stored] = _rows(q.root)
        assert stored["task"]["metadata"]["task_contract"]["capability_ceiling"] is None
    saved = _retime_by_door(ctx, "post", row, address=address)["schedule"]["task"]
    clock.instant += datetime.timedelta(minutes=15)
    admitted, result = _admit(q)
    assert saved.get("project_id", "") == (address["project_id"] if destination == "other-room-padded" else project)
    if destination in ("other-room-pinned", "other-room-no-folder", "other-room-system", "other-room-padded"):
        from ouroboros.room_membership import reply_project, reply_rooms

        tid = admitted["id"]
        rooms = reply_rooms(q.root, [tid])
        assert reply_project(rooms, tid, record=admitted) == reply_project(rooms, tid) == chat
    if destination in {"other-room", "intent-only-main"}:
        assert saved.get("chat_id") != old_chat
    else:
        assert saved["chat_id"] == chat
    if destination == "hidden":
        # An explicit folder supplies its own scope at admission; chat 0 still stays hidden.
        project = project_scope_admission(q.root, workspace_root=workspace)["project_id"]
    for task in (admitted, result["schedule_admission"]["task"]):
        assert (task["chat_id"], task.get("project_id") or "", task.get("workspace_root") or "") == (chat, project, workspace)
        intent = task["metadata"]["resource_intent"]
        assert intent["kind"] == expected_kind
        if expected_kind == "explicit_resource":
            assert intent["root"] == workspace
        elif destination == "other-room-system":
            assert intent == {"kind": "system_repo"}
        else:
            assert (intent.get("project_id") or "") == project


@pytest.mark.parametrize("intent_source", ["stored", "origin", "move", "omit-project"])
def test_project_repost_preserves_a_hidden_chat_only_without_a_move(q, tmp_path, monkeypatch, intent_source):
    clock = _clock(monkeypatch)
    row, _ = _seed_followup(q, tmp_path, clock.instant)
    template = row["task"]
    original_project = template.pop("project_id")
    template["chat_id"] = 0
    intent = {"kind": "room_default", "project_id": original_project}
    if intent_source == "origin":
        write_task_result(q.root, ORIGIN["task_id"], "running", metadata={"resource_intent": intent})
    else:
        template["project_id"] = ""  # an older writer's placeholder, not a move out of the room
        template["metadata"]["resource_intent"] = intent
    folder, project, chat = tmp_path / "room-folder", original_project, 0
    if intent_source == "move":
        folder = tmp_path / "new-room"
        folder.mkdir()
        project, chat = _project(q, pid="other", folder=folder)["id"], 1
    _write(q.root, [row])
    address = {} if intent_source == "omit-project" else {"project_id": project}
    saved = _retime_by_door(_owner_root(tmp_path), "post", row, address=address)["schedule"]["task"]
    if intent_source == "omit-project":
        assert saved["project_id"] == "" and saved["chat_id"] == 0
    clock.instant += datetime.timedelta(minutes=15)
    task, result = _admit(q)
    for admitted in (task, result["schedule_admission"]["task"]):
        assert (admitted["chat_id"], admitted["project_id"], admitted["workspace_root"]) == (
            chat, project, str(folder.resolve()))


@pytest.mark.parametrize("interruption", ["unreadable", "removed", "replaced"])
def test_unresolved_project_repost_does_not_guess_after_a_failed_origin_read(q, tmp_path, monkeypatch, interruption):
    row, _ = _seed_followup(q, tmp_path, _clock(monkeypatch).instant)
    project = row["task"].pop("project_id")
    row["task"]["chat_id"] = 0
    _write(q.root, [row])
    table = q.root / "state" / "scheduled_tasks.json"
    expected = table.read_bytes()
    reads = []

    def read(root, task_id, *, strict):
        nonlocal expected
        reads.append((task_id, strict))
        if interruption == "unreadable":
            raise OSError("temporary failure")
        row["task"]["metadata"]["origin_task_id"] = "other-run"
        _write(root, [] if interruption == "removed" else [row])
        expected = table.read_bytes()
        return {"resource_intent": {"kind": "room_default", "project_id": project}}

    monkeypatch.setattr("ouroboros.task_results.load_task_result", read)
    with _gateway(q.root) as client:
        response = client.post("/api/schedules", json={
            "id": SCHEDULE_ID, "trigger": {"type": "cron", "expr": NEW_CRON},
            "task": {"text": row["task"]["text"], "project_id": project},
        })
    assert response.status_code == 409, response.text
    assert reads == [(ORIGIN["task_id"], True)]
    assert table.read_bytes() == expected


@pytest.mark.parametrize(("resource", "target"), [
    ("room_default", "original"), ("room_default", "other"), ("recovered", "other"),
    ("system_repo", "other"), ("unknown", "other"),
])
def test_round_trip_through_main_does_not_pin_a_room_defaults_resource(q, tmp_path, monkeypatch, resource, target):
    clock = _clock(monkeypatch)
    shape = "legacy-unbound" if resource == "unknown" else "legacy-project"
    row, _ = _seed_followup(q, tmp_path, clock.instant, shape=shape)
    original = row["task"]["project_id"]
    if resource in {"room_default", "recovered"}:
        intent = {"kind": "room_default", "project_id": original}
        if resource == "recovered":
            write_task_result(q.root, ORIGIN["task_id"], "running", metadata={"resource_intent": intent})
        else:
            row["task"]["metadata"]["resource_intent"] = intent
    elif resource == "system_repo":
        row["task"]["metadata"]["resource_intent"] = {"kind": "system_repo"}
    folder, project = tmp_path / "room-folder", original
    if target == "other":
        folder = tmp_path / "new-room"
        folder.mkdir()
        project = _project(q, pid="other", folder=folder)["id"]
    _write(q.root, [row])
    ctx = _owner_root(tmp_path)
    main = _retime_by_door(ctx, "post", row, address={"project_id": ""})["schedule"]["task"]
    assert main["project_id"] == ""
    _retime_by_door(ctx, "post", row, address={"project_id": project})
    clock.instant += datetime.timedelta(minutes=15)
    if resource == "unknown":
        q.queue.check_scheduled_tasks()
        assert not q.pending and _rows(q.root)[0]["hold"]["reason"] == "resource_intent_unknown"
        return
    task, result = _admit(q)
    expected_kind = "system_repo" if resource == "system_repo" else "room_default"
    expected_folder = "" if resource == "system_repo" else str(folder.resolve())
    for admitted in (task, result["schedule_admission"]["task"]):
        assert (admitted["chat_id"], admitted["project_id"], admitted.get("workspace_root") or "") == (
            1, project, expected_folder)
        assert admitted["metadata"]["resource_intent"]["kind"] == expected_kind
