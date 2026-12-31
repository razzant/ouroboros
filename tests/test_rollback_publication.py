"""Read the deferred rollback publication produced by the store switch in a temporary profile."""

import hashlib
import json

import pytest

from ouroboros import store, store_switch as switch, usage_store, utils
from ouroboros.task_results import task_result_path
from supervisor import update_handoff as handoff
from tests import _update_handoff as profiles
from tests._legacy_store_fixture import result
from tests._workspace_git import current_store_files, stub_switch_target

case = profiles.case
exported = profiles.exported


def _replace_receipt(c):
    profiles._replace(c)
    profiles._save(c.state, dict(c.primary, current_sha=c.tip))
    intent = dict(door="update_replace", reason="ui_update_apply", requested_at=profiles.REQUEST,
                  attempt_id=c.tx["attempt_id"], target_sha=c.tip, target_ref=c.tx["target_ref"])
    needs = dict(facts=False, money=False, handles=True, dialogue=False, threads=True)
    steps = dict(threads={}, handles=dict(status="no_packs", packs=0, handles=0, bytes=0))
    return dict(intent=intent, attempts=1, steps=steps, retired={},
                export=dict(status="completed", needs=needs, completed_at=profiles.OBSERVED),
                switched=dict(ok=True, head=c.tip, message="replaced", at=profiles.OBSERVED))


@pytest.mark.parametrize("historical", [True, False], ids=["replace", "rollback"])
@pytest.mark.parametrize("failed", [False, True], ids=["skipped", "failed"])
def test_partial_exports_preserve_the_exact_report(case, monkeypatch, historical, failed):
    c = case
    if historical:
        record = _replace_receipt(c)
        kind = switch.task_source_export.STEP_1
    else:
        record = profiles._exported(c, monkeypatch, profiles._observe(c)).record
        monkeypatch.setattr(switch, "lacks_wake_chain_reader", lambda *_: True)
        kind = switch.task_source_export.BEFORE_CONTAINERS
    steps = record["steps"]
    ref = dict(chat_id=1, client_message_id="m", ts=profiles.REQUEST, text_sha256="a" * 64)
    row = dict(task_id="t", project_id="room", project_chat_id=2, source_ref=ref)
    raw = json.dumps({"_schema_version": 1, "bindings": {"t": row}}).encode()
    # A historical export may already have been imported and removed.
    if not historical:
        c.bindings.write_bytes(raw)
    steps["bindings"] = dict(status="completed", door=record["intent"]["door"], at=record["export"]["completed_at"],
                             path=str(switch.store_bindings.LEGACY_REL), size=len(raw), rows=1,
                             sha256=hashlib.sha256(raw).hexdigest(), texts_missing=["t"])
    steps["wake_transitions"] = dict(status="failed", error="OSError: wake unavailable")

    def partial(drive, target, report):
        skip = switch.task_source_export._skip_record
        report.update(call_bodies=1, bytes=9, skipped_containers=[
            skip("", drive / "call_containers", OSError("listing")), skip("t", drive / "t.sqlite", OSError("busy"))])
        if failed:
            raise OSError("drive unavailable")

    monkeypatch.setattr(switch, "supervisor_row", lambda *args: None)
    monkeypatch.setattr(switch, "_export_drive_roots", lambda root: [root])
    monkeypatch.setattr(switch, "_export_drive", partial)
    source = steps["source_containers"] = switch.export_sources_for_older_body(c.root, kind)
    assert source["status"] == ("failed" if failed else "restored")
    for name, patch in (
        ("source_containers", dict(error=" " if failed else "unexpected")),
        ("source_containers", dict(skipped_containers=[dict(task_id="t", container="file", error="")])),
        ("source_containers", dict(call_bodies=True)), ("source_containers", dict(bytes=-1)),
        ("source_containers", dict(target=switch.task_source_export.CURRENT)),
        ("wake_transitions", dict(error=None)), ("wake_transitions", dict(tasks=1)),
        ("bindings", dict(texts_missing=[])), ("bindings", dict(texts_missing=[True])),
        ("bindings", dict(texts_missing=["t", "t"], rows=2)), ("bindings", dict(sha256="")),
        ("bindings", dict(status="legacy_file_kept")), ("bindings", dict(status="failed")),
        ("handles", dict(status="failed", error="OSError: busy")),
        ("handles", dict(skipped_containers=source["skipped_containers"])),
    ):
        bad = dict(record, steps={**steps, name: {**steps[name], **patch}})
        profiles._save(c.receipt, bad)
        with pytest.raises(ValueError):
            if historical:
                handoff.observe(c.root, c.repo, c.tx)
            else:
                handoff.prepare(c.root, c.repo, c.future, receipt=bad)

    if not historical:
        steps["bindings"]["texts_missing"] = ["another"]
        profiles._save(c.receipt, record)
        with pytest.raises(ValueError, match="Missing opening"):
            handoff.prepare(c.root, c.repo, c.future, receipt=record)
        steps["bindings"]["texts_missing"] = ["t"]
    profiles._save(c.receipt, record)
    tx = profiles._finish(c, profiles._observe(c)) if historical else profiles._finish(c, c.future, record)
    source["skipped_containers"][0]["error"] = "OSError: changed"
    profiles._save(c.receipt, record)
    with pytest.raises(ValueError, match="no longer matches"):
        handoff.verify(c.root, c.repo, tx)


def test_only_a_landed_replace_can_report_failure_before_identifying_the_source_reader(case, monkeypatch):
    c = case
    record = _replace_receipt(c)
    source = record["steps"]["source_containers"] = dict(status="failed", error="OSError: unavailable",
                                                        packs=0, handles=0, bytes=0)
    for patch in (dict(packs=1), dict(target=None), dict(error="")):
        profiles._save(c.receipt, dict(record, steps=dict(record["steps"], source_containers=source | patch)))
        with pytest.raises(ValueError):
            handoff.observe(c.root, c.repo, c.tx)
    profiles._save(c.receipt, record)
    future = profiles._observe(c)
    assert future["rollback_observation"]["replace_receipt_sha256"]
    rollback = profiles._exported(c, monkeypatch, future).record
    rollback["steps"]["source_containers"] = source
    profiles._save(c.receipt, rollback)
    with pytest.raises(ValueError, match="Unknown source reader"):
        handoff.prepare(c.root, c.repo, future, receipt=rollback)


def test_rollback_handoff_reads_the_publication_before_and_after_checkout(case, monkeypatch):
    c = case
    root, repo = c.root, c.repo
    # Undo the profile fixture's frozen observation clock before the real writers run.
    monkeypatch.setattr(utils, "utc_now_iso", switch.utc_now_iso)
    from ouroboros import dialogue_import, projects_registry, remote_engines

    future = profiles._observe(c)
    base = c.tx["pre_update_sha"]
    stub_switch_target(monkeypatch, dict.fromkeys(current_store_files()))
    # The separate Git probe for remote readers sees a compatible target.
    monkeypatch.setattr(remote_engines, "target_kinds", lambda repo, sha: frozenset(remote_engines.BINDING_KINDS))
    monkeypatch.setattr(switch, "rev_parse", lambda repo, ref: {"HEAD": c.tip, base: base}[ref])

    store.update_task(root, "t1", lambda _: result("t1"))
    projects_registry.bind_task_to_project(root, "t1", "alpha", origin={"absent": "system"})
    event = {"type": "llm_usage", "task_id": "t1", "cost": 0.125}
    assert utils.append_jsonl(root / "logs/events.jsonl", event, live=False)
    usage_store.migrate_from_journal(root)
    dialogue_import.cutover(root)
    from ouroboros import dialogue_store

    dialogue_store.append(root, "chat", {"chat_id": 1, "text": "alpha"}, emit_live=False)
    ledger = root / switch.LEDGER_REL
    assert not ledger.exists() and not task_result_path(root, "t1").exists()

    # Model the boot owner's proposed attempt binding at the existing intent writer.
    intent = switch.record_switch_intent(
        root, door="boot_smoke_rollback", target_sha=base, target_ref=c.tx["pre_update_branch"],
        reason=future["rollback_reason"], attempt_id=handoff.rollback_switch_attempt(c.tx),
    )
    assert set(intent) == {"door", "target_sha", "target_ref", "reason", "requested_at", "attempt_id"}

    # Until the writer lands, supply only the final empty chat flush and the
    # write-ahead status. The switching owner updates this same record on return.
    publish = switch._write_receipt

    def publication(profile, receipt):
        if "retired" in receipt and "switched" not in receipt:
            publish(profile, receipt)
            with pytest.raises(ValueError):
                handoff.prepare(root, repo, future, receipt=receipt)
            cursor = receipt["steps"]["dialogue"][str(root)]["chat"]["to"]
            receipt["steps"]["dispatch_notices"] = {"rows": 0, "from": cursor, "to": cursor}
            receipt["switched"] = {"status": "unconfirmed", "at": utils.utc_now_iso()}
        publish(profile, receipt)

    monkeypatch.setattr(switch, "_write_receipt", publication)

    def owner(recorded):
        assert c.tip == c.tx["merge_commit"] != base
        assert not (root / switch.INTENT_REL).exists()
        saved = json.loads(c.receipt.read_bytes())
        assert saved["intent"] == recorded == intent
        assert saved["export"]["status"] == "completed"
        assert (root / "state" / saved["retired"][str(root)]).is_file()
        assert saved["steps"]["facts"]["roots"][str(root)]["written"] == 1
        assert json.loads(task_result_path(root, "t1").read_bytes())["task_id"] == "t1"
        bindings = json.loads(switch.store_bindings.legacy_path(root).read_bytes())
        assert bindings["bindings"]["t1"]["project_id"] == "alpha"
        usage = json.loads(ledger.read_bytes())
        assert usage["task_id"] == "t1" and usage["cost_usd"] == event["cost"]
        assert saved["steps"]["dialogue"][str(root)]["chat"]["rows"] == 1
        proof = handoff.prepare(root, repo, future, receipt=saved)
        assert proof["before_checkout"] == saved["switched"]
        assert proof["mode"] == "deferred"
        proposed = dict(future, rollback_handoff=proof)
        utils.atomic_write_json(c.marker, proposed, fsync=True)
        with pytest.raises(ValueError, match="has not reached its base"):
            handoff.verify(root, repo, proposed)
        c.tip = recorded["target_sha"]
        return True, "restored"

    outcome = switch.run_switch_seam(root, repo_dir=repo, owner=owner)
    assert outcome["status"] == "switched", outcome
    switched = json.loads(c.receipt.read_bytes())["switched"]
    assert switched["ok"] is True and switched["head"] == c.tip == base
    tx = json.loads(c.marker.read_bytes())
    handoff.verify(root, repo, tx)

    chat = root / dialogue_store.LIVE_REL["chat"]
    snapshot = chat.read_bytes()
    assert b"alpha" in snapshot
    chat.write_bytes(snapshot.replace(b"alpha", b"omega"))
    with pytest.raises(ValueError):
        handoff.verify(root, repo, tx)
    chat.write_bytes(snapshot)
    handoff.verify(root, repo, tx)

    # The target and journal size still match, but the exported task has changed.
    ledger.write_bytes(ledger.read_bytes().replace(b'"t1"', b'"t2"'))
    with pytest.raises(ValueError, match="usage journal changed"):
        handoff.verify(root, repo, tx)


@pytest.mark.parametrize("change", ["missing", "gap", "overlap", "zero", "bool", "empty", "unknown"])
def test_last_chat_flush_follows_the_export(exported, change):
    from ouroboros.dialogue_store import STREAMS

    c = exported
    root = str(c.root)
    (c.root / profiles.launch_roots.DIALOGUE_STORE_REL).write_bytes(b"temporary dialogue")
    steps = c.record["steps"]
    steps["threads"] = {root: {k: {"rows": 0} for k in STREAMS}}
    steps["dialogue"] = {root: {k: {"rows": 0, "from": 12, "to": 12} for k in STREAMS}}
    good = {"rows": 1, "from": 12, "to": 34, "bytes": 22}
    bad = {"gap": {"from": 13}, "overlap": {"from": 11}, "zero": {"bytes": 0},
           "bool": {"rows": True}, "empty": {"to": 12}, "unknown": {"status": "failed"}}
    if change != "missing":
        steps["dispatch_notices"] = good | bad[change]
    profiles._save(c.receipt, c.record)
    with pytest.raises(ValueError):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    steps["dispatch_notices"] = good
    (c.root / "logs").mkdir(exist_ok=True)
    (c.root / "logs/chat.jsonl").write_bytes(b"x" * 21 + b"\n")
    profiles._save(c.receipt, c.record)
    profiles._finish(c, c.future, c.record)


def test_first_chat_created_during_final_flush_is_covered(exported):
    c = exported
    path = c.root / profiles.launch_roots.DIALOGUE_STORE_REL
    assert c.record["steps"]["dialogue"] == {} and not path.exists()
    path.write_bytes(b"first chat")
    with pytest.raises(ValueError):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    c.record["steps"]["dispatch_notices"] = {"rows": 1, "from": 0, "to": 51, "bytes": 51}
    profiles._save(c.receipt, c.record)
    chat = c.root / "logs/chat.jsonl"
    chat.parent.mkdir(exist_ok=True)
    chat.write_bytes(b"a" * 50 + b"\n")
    tx = profiles._finish(c, c.future, c.record)
    chat.unlink()
    with pytest.raises(profiles.ERROR):
        handoff.verify(c.root, c.repo, tx)
    chat.write_bytes(b"a" * 50 + b"\n")
    path.unlink()
    with pytest.raises(profiles.ERROR):
        handoff.verify(c.root, c.repo, tx)
