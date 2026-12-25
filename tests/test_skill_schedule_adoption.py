"""Former manifest rows converge once without changing accepted work or provenance."""
import copy

import pytest

from supervisor import schedule_lifecycle as lifecycle, queue_schedules as store
from supervisor.schedule_occurrence import fingerprint
from tests.test_consciousness_schedule_controls import _events, _skill_row
from tests.test_schedule_occurrence import q, _rows  # noqa: F401


@pytest.mark.parametrize("extra,enabled,withdrawn", [
    ({}, True, False),
    ({"enabled": False}, False, False),
    ({"manual_override": "deleted"}, False, True),
    ({"manual_override": "disabled"}, False, False),
    ({"followup_relation": {"kind": "related", "revision": "original"}}, True, False),
])
def test_adoption_preserves_the_authored_row_and_relation(extra, enabled, withdrawn):
    row = _skill_row(skill_content_hash="old", **extra)
    before = copy.deepcopy(row)
    assert lifecycle.adopt_legacy_skill_row(row)
    assert row["enabled"] is enabled
    assert bool(row.get("delete_requested_at")) is withdrawn
    assert "manual_override" not in row and "skill_content_hash" not in row
    if withdrawn:
        assert row["delete_requested_by"] == "host:skill_schedule_adoption"
        assert row["delete_reason"] == "deleted while skills managed schedules"
    for key in ("id", "name", "source", "skill", "task", "trigger", "timezone", "next_run_at"):
        assert row[key] == before[key]
    assert row.get("followup_relation") == before.get("followup_relation")
    assert ("followup_relation" in row) == ("followup_relation" in before)
    adopted = copy.deepcopy(row)
    assert not lifecycle.adopt_legacy_skill_row(row)
    assert row == adopted


@pytest.mark.parametrize("phase", ["claimed", "admitted"])
def test_adoption_keeps_claim_basis_and_admitted_identity(phase):
    row = _skill_row(manual_override="disabled", skill_content_hash="old",
                     occurrence={"phase": phase, "token": "receipt", "task_id": "fired"},
                     completed_at="2026-10-20T00:00:00+00:00", last_task_id="last",
                     hold={"reason": "capacity"})
    basis = fingerprint(row)
    assert lifecycle.adopt_legacy_skill_row(row)
    assert row["occurrence"] == {"phase": phase, "token": "receipt", "task_id": "fired", "fingerprint": basis}
    assert row["completed_at"] == "2026-10-20T00:00:00+00:00" and row["last_task_id"] == "last"
    assert row["hold"] == {"reason": "capacity"}


@pytest.mark.parametrize("enabled", [True, False])
def test_scan_adopts_before_policy_skip_and_the_second_scan_writes_nothing(q, enabled):  # noqa: F811
    row = _skill_row(enabled=enabled, skill_content_hash="old", next_run_at="2099-01-01T00:00:00+00:00")
    store._write_scheduled_tasks({"tasks": [row]}, q.root)
    q.queue.check_scheduled_tasks()
    path = q.root / "state/scheduled_tasks.json"
    first = path.read_bytes(), path.stat().st_mtime_ns
    q.queue.check_scheduled_tasks()
    assert (path.read_bytes(), path.stat().st_mtime_ns) == first
    assert "skill_content_hash" not in _rows(q)[row["id"]]
    audit = [e for e in _events(q.root) if e.get("action") == "adopt"]
    assert [e["phase"] for e in audit] == ["intent", "outcome"]
    assert audit[0]["operation_id"] == audit[1]["operation_id"]


@pytest.mark.parametrize("override", ["deleted", "disabled"])
def test_restore_before_first_scan_adopts_before_the_action(q, override):  # noqa: F811
    row = _skill_row(enabled=False, manual_override=override, skill_content_hash="old",
                     next_run_at="2099-01-01T00:00:00+00:00")
    store._write_scheduled_tasks({"tasks": [row]}, q.root)
    reply = q.queue.mutate_scheduled_task("restore", row["id"], actor="owner", reason="resume")
    assert reply["status"] == "updated"
    assert reply["adopted"] is True and reply["adoption_audit"] == "recorded"
    q.queue.check_scheduled_tasks()
    q.queue.check_scheduled_tasks()
    saved = _rows(q)[row["id"]]
    assert saved["enabled"] and not saved.get("delete_requested_at")
    assert "manual_override" not in saved and "skill_content_hash" not in saved
    assert len([e for e in _events(q.root) if e.get("action") == "adopt"]) == 2


def test_upsert_adopts_the_current_row_before_merging(q):  # noqa: F811
    row = _skill_row(manual_override="disabled", skill_content_hash="old")
    store._write_scheduled_tasks({"tasks": [row]}, q.root)
    saved = q.queue.upsert_scheduled_task({**row, "enabled": False, "name": "Changed"})
    assert saved["name"] == "Changed" and not saved["enabled"]
    assert "manual_override" not in saved and "skill_content_hash" not in saved
    assert len([e for e in _events(q.root) if e.get("action") == "adopt"]) == 2


def test_adoption_requires_an_auditable_intent(q, monkeypatch):  # noqa: F811
    row = _skill_row(enabled=False, skill_content_hash="old")
    store._write_scheduled_tasks({"tasks": [row]}, q.root)
    audit = store._audit_schedule_mutation
    monkeypatch.setattr(store, "_audit_schedule_mutation", lambda **kw: False)
    q.queue.check_scheduled_tasks()
    assert _rows(q)[row["id"]] == row
    monkeypatch.setattr(store, "_audit_schedule_mutation", audit)
    q.queue.check_scheduled_tasks()
    assert "skill_content_hash" not in _rows(q)[row["id"]]


def _lose_adoption_outcome(monkeypatch):
    """Both facts land; only the conversion outcome loses its write receipt."""
    real = store._audit_schedule_mutation

    def lose_receipt(**kwargs):
        assert real(**kwargs)
        return (kwargs["phase"], kwargs["result"]) != ("outcome", "adopted")

    monkeypatch.setattr(store, "_audit_schedule_mutation", lose_receipt)


def test_restore_receipt_discloses_a_lost_conversion_audit(q, monkeypatch):  # noqa: F811
    row = _skill_row(enabled=False, manual_override="disabled", skill_content_hash="old",
                     next_run_at="2099-01-01T00:00:00+00:00")
    store._write_scheduled_tasks({"tasks": [row]}, q.root)
    _lose_adoption_outcome(monkeypatch)
    reply = q.queue.mutate_scheduled_task("restore", row["id"], actor="owner", reason="resume")
    assert reply["ok"] is False and reply["changed"] is True
    assert reply["status"] == "changed_audit_incomplete" and reply["audit"] == "incomplete"
    assert reply["adopted"] is True and reply["adoption_audit"] == "incomplete"
    assert reply["adoption_operation_id"] and reply["adoption_operation_id"] != reply["operation_id"]
    assert "conversion's audit outcome was not confirmed" in reply["detail"]
    saved = _rows(q)[row["id"]]
    assert saved["enabled"] and "skill_content_hash" not in saved  # requested action and conversion both durable
    adopt = [e for e in _events(q.root) if e.get("action") == "adopt"]
    assert [e["phase"] for e in adopt] == ["intent", "outcome"]
    assert adopt[0]["operation_id"] == adopt[1]["operation_id"] == reply["adoption_operation_id"]
    action = [e for e in _events(q.root) if e.get("action") == "restore"]
    assert [e["phase"] for e in action] == ["intent", "outcome"]
    assert action[1]["result"] == "updated"  # the requested action's own audit landed


def test_recorded_conversion_keeps_a_clean_success_receipt(q):  # noqa: F811
    row = _skill_row(enabled=False, manual_override="disabled", skill_content_hash="old",
                     next_run_at="2099-01-01T00:00:00+00:00")
    store._write_scheduled_tasks({"tasks": [row]}, q.root)
    reply = q.queue.mutate_scheduled_task("restore", row["id"], actor="owner", reason="resume")
    assert reply["ok"] is True and reply["status"] == "updated" and reply["audit"] == "recorded"
    assert reply["adopted"] is True and reply["adoption_audit"] == "recorded"
    assert reply["adoption_operation_id"]


def test_upsert_receipt_discloses_a_lost_conversion_audit(q, monkeypatch):  # noqa: F811
    row = _skill_row(manual_override="disabled", skill_content_hash="old")
    store._write_scheduled_tasks({"tasks": [row]}, q.root)
    _lose_adoption_outcome(monkeypatch)
    saved = q.queue.upsert_scheduled_task({**row, "enabled": False, "name": "Changed"})
    assert saved["name"] == "Changed" and "skill_content_hash" not in saved
    assert saved["audit"] == "incomplete" and saved["adopted"] is True
    assert saved["adoption_audit"] == "incomplete" and saved["adoption_operation_id"]


def test_an_invalid_edit_after_adoption_names_the_conversion_in_the_refusal(q):  # noqa: F811
    row = _skill_row(skill_content_hash="old")
    store._write_scheduled_tasks({"tasks": [row]}, q.root)
    with pytest.raises(store.ScheduleRefused) as refused:
        lifecycle.upsert_scheduled_task({
            "id": row["id"], "name": row["name"], "enabled": True, "timezone": "UTC",
            "trigger": row["trigger"],
            "task": {"type": "task", "text": "run", "metadata": {"reasoning_effort": "high"}},
        }, drive_root=q.root)
    receipt = refused.value.audit_receipt
    assert refused.value.status == "invalid_template"
    assert refused.value.message.endswith(lifecycle._ADOPTION_SAVED)
    # The refusing answer still names the durable conversion: its own operation and audit.
    assert receipt["adopted"] is True and receipt["adoption_audit"] == "recorded"
    adoption = [e for e in _events(q.root) if e.get("action") == "adopt"][-1]
    assert adoption["phase"] == "outcome" and receipt["adoption_operation_id"] == adoption["operation_id"]
    assert "skill_content_hash" not in _rows(q)[row["id"]]
    # The refused edit announced no intent of its own: nothing of it was written.
    assert not [e for e in _events(q.root) if e.get("action") == "edit"]


def test_a_consumed_edit_after_adoption_names_both_receipts(q):  # noqa: F811
    row = {"id": "once-skill", "name": "once", "enabled": False, "completed_at": "2026-09-21T00:00:00+00:00",
           "trigger": {"type": "once", "run_at": "2026-09-20T00:00:00+00:00"},
           "task": {"type": "task", "text": "run"}, "skill_content_hash": "old"}
    store._write_scheduled_tasks({"tasks": [row]}, q.root)
    with pytest.raises(store.ScheduleRefused) as refused:
        lifecycle.upsert_scheduled_task({
            "id": "once-skill", "name": "once", "enabled": True,
            "trigger": {"type": "once", "run_at": "2026-09-20T00:00:00+00:00"},
            "task": {"type": "task", "text": "run"},
        }, drive_root=q.root)
    receipt = refused.value.audit_receipt
    assert refused.value.status == "consumed_not_rearmed"
    assert refused.value.message.endswith(lifecycle._ADOPTION_SAVED)
    # Both durable facts ride one answer: the separate conversion and the refusal's own outcome.
    assert receipt["adopted"] is True and receipt["adoption_audit"] == "recorded"
    assert receipt["audit"] == "recorded" and receipt["operation_id"]
    adopt, intent, outcome = _events(q.root)[-3:]
    assert adopt["action"] == "adopt" and adopt["operation_id"] == receipt["adoption_operation_id"]
    assert receipt["operation_id"] == intent["operation_id"] == outcome["operation_id"]
    assert outcome["result"] == "consumed_not_rearmed"
