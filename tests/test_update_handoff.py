"""Rollback evidence in a synthetic profile. Git observations are supplied, never executed."""
from __future__ import annotations

import hashlib
import json

import pytest

from ouroboros import launch_roots, store_switch as switch, utils
from supervisor import update_handoff as handoff
from tests._workspace_git import stub_switch_target
from tests._update_handoff import (
    case as case, exported as exported,
    BASE, ERROR, EXPORTED, MERGE, OBSERVED, REQUEST, STASH, TARGET, _adoption, _before_dialogue, _before_link,
    _dialogue_export, _exported, _finish, _install, _legacy_auto, _observe, _reject_unlinked, _replace, _resolver,
    _save, _snapshot,
)


def test_switch_address_keeps_the_original_json_encoding():
    tx = dict(pre_update_sha=BASE, target_sha=TARGET, merge_commit=MERGE, requested_at=REQUEST,
              pre_update_branch="branch/雪", task_id="update_assisted_merge_abc123ef")
    raw = json.dumps([None, REQUEST, BASE, "branch/雪", TARGET, MERGE, None], sort_keys=True).encode()
    assert handoff.rollback_switch_attempt(tx) == "rollback" + hashlib.sha256(raw).hexdigest()


def test_inline_leaves_an_earlier_settled_switch_alone(case):
    c = case
    _save(c.receipt, {"intent": {"door": "ui_rollback", "target_sha": BASE},
                      "export": {"status": "completed"}, "retired": {}, "switched": {"ok": True, "head": BASE}})
    tx = _finish(c, _observe(c))
    c.receipt.unlink()
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)


def test_inline_needs_the_observation_and_then_the_exact_saved_handoff(case, monkeypatch):
    c = case
    first = handoff.observe(c.root, c.repo, c.tx)
    future = dict(c.tx, phase="rollback_handoff", rollback_reason="failed", rollback_observation=first)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, future)
    c.tx.update(rollback_observation=first, boot_attempts=1)
    _save(c.marker, c.tx)
    monkeypatch.setattr(utils, "utc_now_iso", lambda: EXPORTED)
    assert handoff.observe(c.root, c.repo, c.tx) == first
    future.update(boot_attempts=1, rollback_rescue_error="partial snapshot", failed_update_ref="failed-update-b")
    proof = handoff.prepare(c.root, c.repo, future)
    assert proof["mode"] == "inline"
    tx = dict(future, rollback_handoff=proof)
    c.tip = BASE
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)
    _save(c.marker, tx)
    handoff.verify(c.root, c.repo, tx)
    for patch in ({"rollback_reason": "another"}, {"_schema_version": True}, {"boot_attempts": 2},
                  {"rollback_rescue_error": ""}, {"rollback_handoff": {**proof, "_schema_version": True}}):
        altered = {**tx, **patch}
        _save(c.marker, altered)
        with pytest.raises(ERROR):
            handoff.verify(c.root, c.repo, altered)


@pytest.mark.parametrize("version,assisted", [("7.0", False), ("7.0", True), ("7.1", False), ("7.1", True)])
def test_legacy_update_keeps_the_early_bytes_across_adoption(case, version, assisted, monkeypatch):
    c = case
    if assisted:
        c.tip = MERGE
        c.tx.update(task_id="update_assisted_merge_0123abcd", local_snapshot=BASE, merge_commit=MERGE,
                    owner_chat_id=1, resolution_attempts=0, conflict_paths=["sample.py"])
        del c.tx["rollback_attempted"]
    if version == "7.0":
        absent = ("attempt_id", "stash_sha") if assisted else ("base_sha", "requested_at")
        for key in ("_schema_version", "local_work_carrier", *absent):
            del c.tx[key]
    _save(c.meta, {"managed_local_branch": "ouroboros"})
    _before_link(c, progress=version == "7.1")
    old = dict(session_id="prior", created_at=REQUEST, current_branch="ouroboros", current_sha=BASE)
    _save(c.state, old)
    digest = hashlib.sha256(c.state.read_bytes()).hexdigest()
    _save(c.marker, c.tx)
    with pytest.raises(ValueError, match="did not record the initiating profile"):
        handoff.require_origin(c.root, c.repo, c.tx)
    future = _observe(c)
    observation = future["rollback_observation"]
    assert observation["observed_at"] == OBSERVED and observation["origin"] == "boot_before_import"
    assert observation["legacy_source_sha256"] == digest and observation["operation_id"] is None
    assert observation["initialization_id"] is observation["install_id"] is None
    assert "managed_update_attempt" not in json.loads(c.state.read_bytes()) and not c.identity.exists()
    assert observation["diagnostic_only"] is True
    c.state.write_bytes(c.state.read_bytes() + b" ")
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    _save(c.state, dict(old, initialization_id="4" * 32, current_sha=c.tip))
    adopted = dict(schema_version=1, initialization_id="4" * 32, phase="complete", origin="legacy_adopted",
                   created_at=EXPORTED, completed_at=EXPORTED, legacy_source_sha256=digest)
    _save(c.witness, adopted)
    assert handoff.observe(c.root, c.repo, c.tx) == observation
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, {**future, "rollback_observation": {**observation, "observed_at": EXPORTED}})
    _save(c.witness, dict(adopted, legacy_source_sha256="0" * 64))
    with pytest.raises(ValueError, match="does not descend"):
        handoff.observe(c.root, c.repo, c.tx)
    _save(c.witness, adopted)
    assert handoff.observe(c.root, c.repo, c.tx) == observation
    _exported(c, monkeypatch, future)
    with pytest.raises(ValueError, match="did not record the initiating profile"):
        handoff.prepare(c.root, c.repo, future, receipt=c.record)
    _save(c.identity, dict(root=str(c.root), id="7" * 32, created_at=EXPORTED))
    assert handoff.observe(c.root, c.repo, c.tx) == observation
    _reject_unlinked(c, future, c.record)


@pytest.mark.parametrize("profile", ["legacy", "initialized", "pair"])
@pytest.mark.parametrize("marked", [False, True])
def test_saved_pre_link_observation_never_authorizes_handoff(case, monkeypatch, profile, marked):
    c = case
    if profile == "pair":
        _before_dialogue(c)
    elif profile == "legacy":
        _legacy_auto(c)
    else:
        _before_link(c, initialized=True)
    future = _observe(c)
    first = future["rollback_observation"]
    if not marked:
        # Recreate the former format with a valid binding.
        first.pop("diagnostic_only", None)
        del first["binding_sha256"]
        first["binding_sha256"] = handoff._observation_digest(c.tx, first)
        _save(c.marker, c.tx)
        with pytest.raises(ValueError, match="Invalid diagnostic observation"):
            handoff.observe(c.root, c.repo, c.tx)
    if profile == "legacy":
        _adoption(c, first["legacy_source_sha256"], written=True, complete=True)
    else:
        _install(c)
    if profile == "pair":
        (c.root / "state/dialog.sqlite").write_bytes(bytes(4096))
        record = _dialogue_export(c, future)
        _save(c.receipt, record)
    else:
        record = _exported(c, monkeypatch, future).record
    publication = _reject_unlinked(c, future, record)

    # An older helper also pinned the later installation and the complete export.
    adopted = [json.loads(path.read_bytes()) for path in (c.identity, c.witness)]
    source = dict(first["checkout"], adopted_profile_sha256=handoff._digest(adopted))
    proof = dict(_schema_version=1, source=source, initialization_id=adopted[1]["initialization_id"],
                 stash_ref=None, **publication)
    proof["binding_sha256"] = handoff._digest([future, proof])
    tx = dict(future, rollback_handoff=proof)
    c.tip = BASE
    _save(c.marker, tx)
    before = _snapshot(c)
    with pytest.raises(ValueError, match="did not record the initiating profile"):
        handoff.verify(c.root, c.repo, tx)
    assert _snapshot(c) == before


def test_first_observation_cannot_backdate_a_completed_adoption(case):
    c = case
    _before_link(c, initialized=True)
    _save(c.witness, dict(schema_version=1, phase="complete", initialization_id="1" * 32, origin="legacy_adopted",
                          legacy_source_sha256="d" * 64, created_at=OBSERVED, completed_at=EXPORTED))
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)


@pytest.mark.parametrize("prior", ["boot", "intent", "consumed"])
def test_a_later_first_observation_is_not_a_pre_import_witness(case, prior):
    c = case
    if prior == "boot":
        c.tx["boot_attempts"] = 1
        _save(c.marker, c.tx)
    else:
        intent = dict(door="boot_smoke_rollback", target_sha=BASE, attempt_id=handoff.rollback_switch_attempt(c.tx))
        if prior == "intent":
            _save(c.root / switch.INTENT_REL, intent)
        else:
            _save(c.receipt, dict(intent=intent, export={"status": "completed"}, retired={},
                                  switched={"ok": True, "head": BASE}))
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)


@pytest.mark.parametrize("legacy", [True, False])
def test_replace_can_move_backwards_but_must_match_one_of_its_pins(case, legacy, monkeypatch):
    c = case
    _replace(c)
    c.tx["pre_update_dirty_count"] = 1
    if legacy:
        del c.tx["_schema_version"]
        _before_link(c, progress=False)
        c.primary = dict(session_id="prior", created_at=REQUEST, current_branch="ouroboros", current_sha=TARGET)
        _save(c.state, c.primary)
    c.ancestor = False
    c.tip = MERGE
    with pytest.raises(ERROR):
        _observe(c)
    c.tip = TARGET
    future = _observe(c)
    if legacy:
        with pytest.raises(ERROR):
            handoff.prepare(c.root, c.repo, future)
        _adoption(c, future["rollback_observation"]["legacy_source_sha256"], written=True, complete=True)
    c.tx["phase"] = "pending_boot_smoke"
    _save(c.marker, c.tx)
    if legacy:
        assert handoff.observe(c.root, c.repo, c.tx) == future["rollback_observation"]
        _exported(c, monkeypatch, future)
        _reject_unlinked(c, future, c.record)
    else:
        _finish(c, future)


def test_merge_checks_both_parents_and_keeps_the_assisted_identity(case):
    c = case
    c.tip = MERGE
    c.tx.update(merge_commit=MERGE, local_snapshot=BASE, task_id="update_assisted_merge_aabbccdd")
    del c.tx["rollback_attempted"]
    future = _observe(c)
    for parents in ([TARGET, BASE], [BASE, TARGET, STASH], [BASE]):
        c.parents = parents
        with pytest.raises(ERROR):
            handoff.prepare(c.root, c.repo, future)
    c.parents = [BASE, TARGET]
    c.tx["task_id"] = future["task_id"] = "update_assisted_merge_00000000"
    _save(c.marker, c.tx)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, future)


@pytest.mark.parametrize("patch", [
    {"phase": "rolling_back"}, {"_schema_version": None}, {"_schema_version": 2}, {"_schema_version": True},
    {"boot_attempts": True}, {"attempt_id": ""}, {"base_sha": STASH}, {"target_sha": TARGET[:12]},
    {"stash_restore": {}}, {"stash_restored": True}, {"stash_restore_status": "preserved"},
])
def test_unsupported_update_markers_remain_untouched(case, patch):
    c = case
    c.tx.update(patch)
    _save(c.marker, c.tx)
    before = _snapshot(c)
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    assert _snapshot(c) == before


@pytest.mark.parametrize("change", ["copy", "reminted", "unknown", "reset", "backup", "duplicate", "unconfirmed",
                                    "other", "terminal", "branch", "repo", "settings", "diverged", "head"])
def test_repeated_observation_rechecks_authority(case, monkeypatch, change):
    c = case
    future = _observe(c)
    if change == "copy":
        _save(c.identity, {"root": str(c.root.parent), "id": "3" * 32})
    elif change == "reminted":
        _save(c.identity, {"root": str(c.root), "id": "3" * 32, "copied_from": ["previous"]})
    elif change == "unknown":
        c.identity.unlink()
    elif change == "reset":
        _save(c.witness, {"phase": "resetting", "initialization_id": "1" * 32})
    elif change == "backup":
        c.state.rename(c.state.with_name("state.last_good.json"))
    elif change == "duplicate":
        c.state.write_bytes(b'{"initialization_id":"other",' + c.state.read_bytes()[1:])
    elif change == "unconfirmed":
        _save(c.state, dict(c.primary, _recovery={"unconfirmed": ["managed_update_attempt"]}))
    elif change in ("other", "terminal"):
        link = c.primary["managed_update_attempt"]
        link.update({"operation_id": "8" * 32} if change == "other" else {"outcome": "applied"})
        _save(c.state, c.primary)
    elif change == "branch":
        c.branch = "refs/heads/other"
    elif change == "repo":
        _save(c.meta, dict(managed_local_branch="ouroboros", managed_repo_dir=str(c.root)))
    elif change == "settings":
        monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(c.root / "other.json"))
    elif change == "diverged":
        c.ancestor = False
    else:
        c.tip = BASE
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, future)


@pytest.mark.parametrize("preserved", [True, False])
def test_stash_must_stay_pinned_on_both_sides(case, preserved):
    c = case
    c.tx.update(stash_sha=STASH, local_work_carrier="stash")
    future = _observe(c)
    if preserved:
        future["stash_restore_status"] = "preserved"
    c.pin = None
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, future)
    c.pin, c.stash_base = STASH, MERGE
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, future)
    c.stash_base = BASE
    tx = _finish(c, future)
    assert tx["rollback_handoff"]["stash_ref"] == "refs/heads/rescue-local-" + STASH[:12]
    c.pin = STASH[:12] + "0" * 28
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)


@pytest.mark.parametrize("missing", ["store", "usage_store", "evidence_packs", "store_bindings", "dialogue_store",
                                     "task_source_store", "consciousness_transitions", "delegate_restart_records"])
def test_inline_requires_positive_reader_evidence(case, monkeypatch, missing):
    c = case
    future = _observe(c)
    stub_switch_target(monkeypatch, {f"ouroboros/{missing}.py": None})
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, future)


def test_a_failed_reader_probe_cannot_turn_into_an_inline_handoff(case, monkeypatch):
    c = case
    future = _observe(c)
    read = switch.read_target_files

    def incomplete(repo, sha, paths):
        if "ouroboros/consciousness_transitions.py" in paths:
            raise switch.TargetReadError("missing local object")
        return read(repo, sha, paths)

    monkeypatch.setattr(switch, "read_target_files", incomplete)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, future)


def test_deferred_accepts_only_the_saved_complete_export_and_its_confirmation(exported):
    c = exported
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, c.future, receipt=dict(c.record, attempts=2))
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, c.future)
    tx = _finish(c, c.future, c.record)
    _save(c.receipt, {k: v for k, v in c.record.items() if k != "switched"})
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)
    for result in ({"ok": False, "head": BASE}, {"ok": True, "head": TARGET}, {"status": "failed"}):
        _save(c.receipt, dict(c.record, switched=result))
        with pytest.raises(ERROR):
            handoff.verify(c.root, c.repo, tx)
    c.record["switched"] = {"ok": True, "head": BASE, "at": EXPORTED, "message": "confirmed"}
    _save(c.receipt, c.record)
    handoff.verify(c.root, c.repo, tx)
    _save(c.receipt, dict(c.record, attempts=2))
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)
    _save(c.receipt, c.record)
    c.bindings.write_bytes(c.bindings.read_bytes() + b" ")
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)


def _thread_reader(c, monkeypatch):
    stub_switch_target(monkeypatch, {"ouroboros/dialogue_store.py": b"# no shared threads",
                                     "ouroboros/store_bindings.py": None})
    c.record["export"]["needs"].update(facts=False, dialogue=False, money=False, handles=False)
    c.record["retired"] = {}
    steps = c.record["steps"]
    for key in ("facts", "dialogue", "money", "handles"):
        del steps[key]
    steps["source_containers"].update(status="nothing_to_export", target=switch.task_source_export.CURRENT)
    c.retired.unlink()
    return steps


def test_bindings_are_independent_of_the_facts_reader(exported, monkeypatch):
    c = exported
    steps = _thread_reader(c, monkeypatch)
    bindings = steps.pop("bindings")
    _save(c.receipt, c.record)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    steps["bindings"] = bindings
    _save(c.receipt, c.record)
    _finish(c, c.future, c.record)


def test_expanded_dialogue_keeps_its_identity_across_writes_and_journal_changes(exported, monkeypatch):
    from ouroboros import dialogue_import, dialogue_store, store

    c = exported
    steps = _thread_reader(c, monkeypatch)
    root, name = c.root, str(c.root)
    database = dialogue_store.create(root, tier=store.TIER_NAME)

    def close_store():
        dialogue_store.hand_off(root)
        store.close_connections(database)  # no open SQLite handles during fixture snapshots

    dialogue_store.append(root, "chat", {"chat_id": 1, "text": "start", "transport": {
        "conversation": {"history": {"rows": [{"text": "first"}]}}}}, emit_live=False)
    close_store()
    # A well-shaped expansion report cannot stand in for the actual expansion.
    steps["threads"][name] = {key: {"rows": 0} for key in dialogue_store.STREAMS}
    _save(c.receipt, c.record)
    with pytest.raises(ValueError, match="dialogue expansion"):
        handoff.prepare(root, c.repo, c.future, receipt=c.record)
    steps["threads"] = dialogue_import.expand_for_older_body(root)
    close_store()
    assert steps["threads"][name]["chat"]["rows"] == 1
    _save(c.receipt, c.record)
    tx = _finish(c, c.future, c.record)
    # A Windows writer and the offline reader can use different CPython releases.
    from types import SimpleNamespace

    with monkeypatch.context() as patch:
        original = handoff.offline._regular
        stat = database.stat()
        values = {k: getattr(stat, k) for k in ("st_dev", "st_ino", "st_size", "st_mtime_ns", "st_ctime_ns")}
        values["st_dev"] = 0x12345678
        observed = SimpleNamespace(name="nt", path=handoff.os.path, fstat=lambda fd: SimpleNamespace(**values))
        patch.setattr(handoff, "os", observed)
        patch.setattr(handoff.offline, "_regular", lambda path: SimpleNamespace(**values) if path == database else original(path))
        old, _ = handoff._expanded_dialogue(database, publishing=True)
        values["st_birthtime_ns"] = values["st_ctime_ns"]
        values["st_dev"] |= 0xABCD << 32
        assert handoff._expanded_dialogue(database, publishing=False)[0] == old
        values["st_dev"] ^= 1
        assert handoff._expanded_dialogue(database, publishing=False)[0] != old
        values["st_dev"] ^= 1
        values["st_birthtime_ns"] += 1
        assert handoff._expanded_dialogue(database, publishing=False)[0] != old
        observed.fstat = lambda fd: SimpleNamespace(st_dev=0x12345678, st_ino=values["st_ino"])
        with pytest.raises(ValueError, match="was replaced"):
            handoff._expanded_dialogue(database, publishing=False)
    size = database.stat().st_size
    dialogue_store.append(root, "chat", {"chat_id": 1, "text": "later" * 65536}, emit_live=False)
    close_store()
    assert database.stat().st_size > size
    assert handoff.verify(root, c.repo, tx) is None

    steps["threads"][name]["chat"]["rows"] = 0
    _save(c.receipt, c.record)
    with pytest.raises(ERROR):
        handoff.verify(root, c.repo, tx)
    steps["threads"][name]["chat"]["rows"] = 1
    _save(c.receipt, c.record)

    # Model a later WAL-mode header on the closed fixture. Never connect to these edited bytes.
    raw = bytearray(database.read_bytes())
    raw[18:20] = b"\x02\x02"
    database.write_bytes(raw)
    journal = database.with_name(database.name + "-wal")
    journal.write_bytes(b"later frames")
    monkeypatch.setattr(store, "connect", lambda *a, **kw: pytest.fail("opened a live SQLite connection"))
    before = _snapshot(c)
    assert handoff.verify(root, c.repo, tx) is None
    assert _snapshot(c) == before
    journal.unlink()
    for version in (dialogue_store.SHARED_VERSION, dialogue_store.PACKED_VERSION):
        changed = raw.copy()
        changed[60:64] = version.to_bytes(4, "big")
        database.write_bytes(changed)
        with pytest.raises(ERROR):
            handoff.verify(root, c.repo, tx)
    page = int.from_bytes(raw[16:18], "big")
    database.write_bytes(raw[:size - (65536 if page == 1 else page)])
    with pytest.raises(ValueError, match="Truncated live dialogue"):
        handoff.verify(root, c.repo, tx)
    database.write_bytes(raw)
    assert handoff.verify(root, c.repo, tx) is None
    replacement = database.with_name("replacement")
    replacement.write_bytes(raw)
    replacement.replace(database)
    with pytest.raises(ERROR):
        handoff.verify(root, c.repo, tx)


def test_checkout_may_die_before_acknowledgement_and_the_journal_must_remain_intact(exported):
    c = exported
    # The switching owner did not return. Its write-ahead disposition is still on disk.
    ledger = c.root / switch.LEDGER_REL
    ledger.write_bytes(b'{"attempt_id":"old"}\n')
    retired = ledger.with_name("usage.sqlite.exported-20260101T000002Z")
    retired.write_bytes(b"retired usage fixture")
    from ouroboros import usage_journal

    _save(c.root / usage_journal.IMPORT_REL, {"completed": True})
    c.record["steps"]["money"] = dict(
        status="completed", completed_at=EXPORTED, store_retired_as=retired.name, marker=[0, 1], pre_export_as=None,
        journal=dict(path=str(ledger), size=ledger.stat().st_size,
                     sha256=hashlib.sha256(ledger.read_bytes()).hexdigest()))
    _save(c.receipt, c.record)
    for marker in ([0, True], [0, 2]):
        _save(c.state, dict(c.primary, usage_ledger_high_water_seq=marker))
        with pytest.raises(ERROR):
            handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    _save(c.state, dict(c.primary, usage_ledger_high_water_seq=[0, 1]))
    tx = _finish(c, c.future, c.record)
    ledger.write_bytes(ledger.read_bytes().replace(b"old", b"new"))
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)


@pytest.mark.parametrize("field,value", [
    ("attempts", True), ("attempts", 0), ("attempts", 3), ("retired", {}), ("abandonment", {"status": "completed"}),
    ("intent.door", "update_replace"), ("intent.attempt_id", "older"), ("intent.requested_at", REQUEST),
    ("intent.target_sha", TARGET), ("intent.source_sha", STASH), ("intent.reason", "different"),
    ("export.status", "failed"), ("export.needs.money", 1), ("export.needs.threads", False),
    ("steps.facts.completed_at", REQUEST), ("steps.money.completed_at", None),
    ("steps.facts.status", "started"), ("steps.money.status", "started"), ("steps.bindings.status", "abandoned"),
    ("steps.bindings.door", "update_replace"), ("steps.bindings.at", REQUEST), ("steps.bindings.size", True),
    ("steps.bindings.path", "state/other.json"), ("steps.bindings.texts_missing", ["unknown"]),
    ("steps.handles.packs", 1), ("steps.dialogue.ok", False), ("steps.bindings.rows", True),
    ("steps.handles.status", "failed"), ("steps.threads", {"status": "started"}), ("steps.dialogue", None),
    ("steps.handles.status", "restored"), ("steps.source_containers.target", switch.task_source_export.CURRENT),
    ("steps.source_containers.skipped_containers", [{"task_id": "t"}]), ("steps.queue", {"status": "completed"}),
    ("switched", {"ok": True, "head": BASE}), ("switched", {"status": "unconfirmed"}),
    ("switched", {"status": "unconfirmed", "at": REQUEST}),
    ("switched", {"status": "unconfirmed", "at": EXPORTED, "ok": False}),
])
def test_incomplete_or_unrelated_publication_never_permits_handoff(exported, field, value):
    c = exported
    parts, row = field.split("."), c.record
    for key in parts[:-1]:
        row = row[key]
    row[parts[-1]] = value
    _save(c.receipt, c.record)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)


@pytest.mark.parametrize("missing", ["bindings", "money", "threads", "dialogue", "handles", "source_containers"])
def test_missing_receipt_step_is_distinct_from_empty_export(exported, missing):
    c = exported
    del c.record["steps"][missing]
    _save(c.receipt, c.record)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)


@pytest.mark.parametrize("change", ["intent", "refused", "retired", "active", "bindings", "receipt", "stamp"])
def test_export_evidence_is_read_again_after_checkout(exported, change):
    c = exported
    tx = _finish(c, c.future, c.record)
    if change == "intent":
        _save(c.root / switch.INTENT_REL, c.record["intent"])
    elif change == "refused":
        attempt = c.record["intent"]["attempt_id"]
        _save(c.root / "state" / f"switch_intent.refused-{attempt}.json", c.record["intent"])
    elif change == "active":
        c.retired.rename(c.root / launch_roots.CURRENT_STORE_REL)
    elif change == "stamp":
        _save(c.root / "state/migrations.json", {switch.GENERATION_KEY: 1})
    else:
        getattr(c, change).unlink()
    before = _snapshot(c)
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)
    assert _snapshot(c) == before


@pytest.mark.parametrize("written", [False, True])
def test_diagnostic_rechecks_the_source_across_each_pending_adoption_write(case, written, monkeypatch):
    c = case
    digest = _legacy_auto(c)
    future = _observe(c)
    original = future["rollback_observation"]
    assert original["legacy_source_sha256"] == digest
    assert "requested_at" not in c.tx
    witness = _adoption(c, digest, written=written)
    _exported(c, monkeypatch, future)
    monkeypatch.setattr(utils, "utc_now_iso", lambda: pytest.fail("redated the first observation"))
    before = _snapshot(c)
    assert handoff.observe(c.root, c.repo, c.tx) == original
    with pytest.raises(ValueError, match="did not record the initiating profile"):
        handoff.prepare(c.root, c.repo, future, receipt=c.record)
    assert _snapshot(c) == before
    _save(c.witness, dict(witness, completed_at=EXPORTED))
    with pytest.raises(ValueError, match="adoption to complete"):
        handoff.observe(c.root, c.repo, c.tx)
    _save(c.witness, dict(witness, legacy_source_sha256="0" * 64))
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    _save(c.witness, witness)
    if written:
        _save(c.state, dict(c.primary, initialization_id="8" * 32))
    else:
        c.state.write_bytes(c.state.read_bytes() + b" ")
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    _adoption(c, digest, written=True, complete=True)
    assert handoff.observe(c.root, c.repo, c.tx) == original
    _reject_unlinked(c, future, c.record)


def test_progress_does_not_override_the_update_or_replace_the_early_witness(case):
    c = case
    future = dict(c.tx, phase="rollback_handoff", rollback_reason="failed")
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, future)
    future = _observe(c)
    c.primary["managed_update_attempt"].update(outcome="failed", concluded_by="boot", reason="rollback_incomplete")
    _save(c.state, c.primary)
    assert handoff.observe(c.root, c.repo, c.tx) == future["rollback_observation"]
    c.primary["managed_update_attempt"]["generation"] = "other"
    _save(c.state, c.primary)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, future)


@pytest.mark.parametrize("written,complete", [(False, False), (True, False), (True, True)])
def test_no_late_witness_or_invented_request_time_for_70_auto(case, written, complete):
    c = case
    digest = _legacy_auto(c)
    _adoption(c, digest, written=written, complete=complete)
    _save(c.marker, c.tx)
    before = _snapshot(c)
    with pytest.raises(ValueError, match="adoption|initialization") as failure:
        handoff.observe(c.root, c.repo, c.tx)
    assert "requested_at" not in str(failure.value) and _snapshot(c) == before


@pytest.mark.parametrize("record", ["missing", "unbound", "wrong", "applied", "not_applied", "rolled_back"])
def test_writer_with_persistent_progress_needs_its_own_open_link(case, record):
    c = case
    link = c.primary["managed_update_attempt"]
    if record == "missing":
        del c.primary["managed_update_attempt"]
    elif record == "unbound":
        del link["tx_attempt_id"]
    elif record == "wrong":
        link.update(tx_attempt_id="0" * 12)
    else:
        link.update(outcome=record)
    _save(c.state, c.primary)
    before = _snapshot(c)
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    with pytest.raises(ERROR):
        handoff.require_origin(c.root, c.repo, c.tx)
    assert _snapshot(c) == before


@pytest.mark.parametrize("prior", ["facts", "stamp", "usage", "dialogue"])
def test_unlinked_first_observation_cannot_follow_import_even_with_an_initialized_profile(case, prior):
    c = case
    _before_link(c, initialized=True)
    if prior == "stamp":
        _save(c.root / "state/migrations.json", {switch.GENERATION_KEY: 1})
    else:
        path = {"facts": launch_roots.CURRENT_STORE_REL, "usage": switch.usage_store.STORE_REL,
                "dialogue": launch_roots.DIALOGUE_STORE_REL}[prior]
        (c.root / path).write_bytes(b"existing database")
    before = _snapshot(c)
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    assert _snapshot(c) == before


@pytest.mark.parametrize("version", ["7.0", "7.1", "current", "empty_snapshot"])
def test_unresolved_merge_has_two_pins_and_no_claim_of_a_landed_update(case, version, monkeypatch):
    c = case
    _resolver(c, version)
    if version == "empty_snapshot":
        c.tx["local_snapshot"] = ""
    future = _observe(c)
    first = future["rollback_observation"]
    assert first["landed_sha"] is None and first["checkout"]["merge_head"] == TARGET
    assert "merge_commit" not in future and "pre_restart_smoke" not in future
    if version in ("7.0", "7.1"):
        _adoption(c, first["legacy_source_sha256"], written=True, complete=True)
    future.update(rollback_rescue=dict(path="rescue", reason=future["rollback_reason"], ts=EXPORTED, count=1),
                  failed_update_ref="failed-update-" + TARGET[:12])
    if version in ("7.0", "7.1"):
        assert first["diagnostic_only"] is True and first["checkout"]["head"] == BASE
        assert handoff.observe(c.root, c.repo, c.tx) == first
        _exported(c, monkeypatch, future)
        _reject_unlinked(c, future, c.record)
    else:
        tx = _finish(c, future)
        assert tx["rollback_handoff"]["source"]["head"] == BASE


@pytest.mark.parametrize("bad", [None, "", BASE, TARGET[:12], TARGET + "\n" + TARGET, TARGET + "\n" + MERGE])
def test_unresolved_merge_needs_exactly_one_recorded_merge_head(case, bad):
    c = case
    path = _resolver(c)
    if bad is None:
        path.unlink()
    else:
        path.write_bytes((bad + "\n").encode())
    before = _snapshot(c)
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    assert _snapshot(c) == before


@pytest.mark.parametrize("version", ["7.0", "7.1", "current"])
def test_a_resolver_commit_preserves_the_original_attempt_and_changes_the_switch_address(case, version, monkeypatch):
    c = case
    marker = _resolver(c, version)
    before_commit = handoff.rollback_switch_attempt(c.tx)
    first = _observe(c)["rollback_observation"]
    if version in ("7.0", "7.1"):
        _adoption(c, first["legacy_source_sha256"], written=True, complete=True)
    else:
        # The updater pins the original ID when a terminal resolver needs a fresh one.
        c.tx.update(original_root_task_id=c.tx["task_id"], task_id="update_assisted_merge_76543210",
                    resolver_submitted_id="update_assisted_merge_76543210")
    c.tx.update(resolution_attempts=1, resolution_tree="9" * 40, conflict_paths=[])
    _save(c.marker, c.tx)
    assert handoff.observe(c.root, c.repo, c.tx) == first
    marker.unlink()
    c.tip = MERGE
    c.tx.update(phase="pending_boot_smoke", merge_commit=MERGE, pre_restart_smoke="passed")
    if version == "current":
        c.tx.update(postcommit_resume={}, tests_evidence={"tree": "9" * 40})
    _save(c.marker, c.tx)
    assert handoff.rollback_switch_attempt(c.tx) != before_commit
    assert handoff.observe(c.root, c.repo, c.tx) == first
    future = dict(c.tx, phase="rollback_handoff", rollback_reason="post_boot_smoke_failed")
    for parents in ([TARGET, BASE], [BASE], [BASE, TARGET, STASH]):
        c.parents = parents
        with pytest.raises(ValueError, match="both recorded parents"):
            handoff.prepare(c.root, c.repo, future)
    c.parents = [BASE, TARGET]
    if version != "current":
        assert first["diagnostic_only"] is True and first["landed_sha"] is None
        _exported(c, monkeypatch, future)
        _reject_unlinked(c, future, c.record)
        return
    tx = _finish(c, future)
    assert tx["rollback_handoff"]["source"]["head"] == MERGE
    assert tx["rollback_observation"]["landed_sha"] is None
    c.parents = [TARGET, BASE]
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)


def test_commit_before_its_gates_does_not_backfill_the_marker(case):
    c = case
    _resolver(c).unlink()
    c.tip = MERGE
    c.tx.update(phase="committing_assisted")
    future = _observe(c)
    assert "merge_commit" not in future and "pre_restart_smoke" not in future
    assert _finish(c, future)["rollback_handoff"]["source"]["head"] == MERGE


@pytest.mark.parametrize("change", ["branch", "merge_head", "owner", "root", "base", "target_ref", "snapshot", "stash"])
def test_resolver_progress_cannot_change_its_origin(case, change):
    c = case
    marker = _resolver(c)
    _observe(c)
    if change == "branch":
        c.branch = "refs/heads/other"
    elif change == "merge_head":
        marker.write_bytes((BASE + "\n").encode())
    elif change == "stash":
        c.tx.update(stash_sha=STASH, local_work_carrier="stash")
    else:
        key, value = {"owner": ("owner_chat_id", 2), "root": ("original_root_task_id", "update_assisted_merge_99999999"),
                      "base": ("base_sha", MERGE), "target_ref": ("target_ref", "another"),
                      "snapshot": ("local_snapshot", "")}[change]
        c.tx[key] = value
    _save(c.marker, c.tx)
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, dict(c.tx, phase="rollback_handoff", rollback_reason="failed"))


@pytest.mark.parametrize("head", [BASE, TARGET])
def test_interrupted_replace_records_the_checkout_it_found(case, head):
    c = case
    _replace(c)
    c.tip = head
    c.ancestor = False
    future = _observe(c)
    first = future["rollback_observation"]
    assert first["checkout"]["head"] == head and first["landed_sha"] == (None if head == BASE else TARGET)
    assert "outcome" not in first
    if head == BASE:
        # Observation alone cannot turn a missing Replace intent into a second reset.
        before = _snapshot(c)
        with pytest.raises(ValueError, match="unlanded Replace"):
            handoff.prepare(c.root, c.repo, future)
        assert _snapshot(c) == before
    else:
        _finish(c, future)


def test_future_handoff_cannot_be_confirmed_by_an_older_helper(case):
    c = case
    tx = _finish(c, _observe(c))
    proof = tx["rollback_handoff"]
    proof.update(_schema_version=2, queue={"pending": True})
    _save(c.marker, tx)
    before = _snapshot(c)
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)
    assert _snapshot(c) == before


@pytest.mark.parametrize("status", [(0, " M newer", ""), (1, "", "cannot read index"), (0, "", "partial scan")])
def test_no_unlanded_replace_on_dirty_or_unknown_base(case, status):
    c = case
    _replace(c)
    c.tip = BASE
    future = _observe(c)
    c.status = status
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, future)


def test_landed_update_cannot_be_reinterpreted_as_unlanded_before_handoff(case):
    c = case
    _replace(c)
    future = _observe(c)
    c.tip = BASE
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, future)


def test_stash_pin_changes_the_gate_detail_but_not_the_attempt(case):
    c = case
    c.tx.update(phase="gate_blocked", gate_blocked_from_phase="pending_boot_smoke", gate_blocked_at=OBSERVED,
                gate_blocked_reason="pre_restart_smoke_failed", gate_blocked_detail="initial problem",
                pre_restart_smoke="pending", stash_sha=STASH, local_work_carrier="stash")
    c.pin = None
    future = _observe(c)
    future.update(stash_restore_status="preserved", gate_blocked_detail="pin " + STASH, rollback_rescue_error="partial")
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, future)
    c.pin = STASH
    for patch in (dict(gate_blocked_reason="changed"), dict(stash_restore_status="restored"), dict(stash_sha=MERGE),
                  dict(stash_restore_status=""), dict(pre_restart_smoke="passed")):
        with pytest.raises(ERROR):
            handoff.prepare(c.root, c.repo, {**future, **patch})
    _finish(c, future)


@pytest.mark.parametrize("head", [BASE, TARGET])
def test_rolling_back_cannot_reuse_the_observation_even_with_a_rescue_and_matching_head(case, head):
    c = case
    _observe(c)
    c.tip = head
    c.tx.update(phase="rolling_back", rollback_reason="post_boot_smoke_failed",
                rollback_rescue=dict(path="rescue", ts=EXPORTED, count=1))
    _save(c.marker, c.tx)
    before = _snapshot(c)
    with pytest.raises(ValueError, match="another checkout"):
        handoff.prepare(c.root, c.repo, dict(c.tx, phase="rollback_handoff"))
    assert _snapshot(c) == before


@pytest.mark.parametrize("blocked,reason", [
    ("rolling_back", "rollback_failed"), ("gate_blocked", "rollback_failed"),
    ("marker_cleanup_retry", "rollback_restart_pending"), ("pending_boot_smoke", "finalize_marker_cleanup_failed"),
    ("pending_boot_smoke", "finalize_intent_cleanup_failed"), ("pending_boot_smoke", "stash_marker_cleanup_failed"),
])
def test_gate_cannot_turn_a_retry_or_cleanup_into_a_fresh_checkout(case, blocked, reason):
    c = case
    _observe(c)
    c.tx.update(phase="gate_blocked", gate_blocked_from_phase=blocked, gate_blocked_reason=reason,
                gate_blocked_detail="held", gate_blocked_at=EXPORTED)
    _save(c.marker, c.tx)
    with pytest.raises(ERROR):
        handoff.observe(c.root, c.repo, c.tx)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, dict(c.tx, phase="rollback_handoff", rollback_reason="failed"))


def test_legacy_file_kept_binds_the_bytes_even_without_a_writer_digest(exported):
    c = exported
    c.record["steps"]["bindings"] = dict(status="legacy_file_kept", door="boot_smoke_rollback",
                                         at=EXPORTED, path=str(switch.store_bindings.LEGACY_REL))
    _save(c.receipt, c.record)
    for bad in (b"", b"{}", b'{"bindings":null}', b'{"bindings":{},"bindings":{}}'):
        c.bindings.write_bytes(bad)
        with pytest.raises(ERROR):
            handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    _save(c.bindings, {"bindings": {"t": {"project_id": "A"}}})
    tx = _finish(c, c.future, c.record)
    _save(c.bindings, {"bindings": {"t": {"project_id": "B"}}})
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)


@pytest.mark.parametrize("wake", [{"status": "nothing_to_export"},
                                  {"status": "exported", "source": "source_handles/wake.jsonl",
                                   "link": "a" * 64, "tasks": 2}])
def test_wake_reports_are_the_transition_writer_results(exported, monkeypatch, wake):
    c = exported
    stub_switch_target(monkeypatch, {f"ouroboros/{module}.py": None for module in
                                     ("store", "usage_store", "dialogue_store", "evidence_packs", "task_source_store",
                                      "consciousness_transitions")})
    for bad in ({"status": "failed"}, {"status": "completed"}, {"status": "restored"}, {"status": "exported"},
                dict(wake, tasks=True), dict(wake, source="")):
        c.record["steps"]["wake_transitions"] = bad
        _save(c.receipt, c.record)
        with pytest.raises(ERROR):
            handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    c.record["steps"]["wake_transitions"] = wake
    _save(c.receipt, c.record)
    _finish(c, c.future, c.record)


def test_drive_and_stream_reports_are_not_status_records(exported):
    from ouroboros.dialogue_store import STREAMS

    c = exported
    steps = c.record["steps"]
    root = str(c.root)
    database = c.root / launch_roots.DIALOGUE_STORE_REL
    database.write_bytes(b"dialogue fixture")
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    steps["threads"] = {root: {name: {"rows": 0} for name in STREAMS}}
    steps["dialogue"] = {root: {name: {"rows": 0, "from": 0, "to": 0} for name in STREAMS}}
    steps["dispatch_notices"] = {"rows": 0, "from": 0, "to": 0}
    name = next(iter(STREAMS))
    steps["threads"][root][name] = {"rows": 1}
    steps["dialogue"][root][name] = {"rows": 1, "from": 0, "to": 24, "bytes": 24}
    (c.root / "logs").mkdir(exist_ok=True)
    (c.root / f"logs/{name}.jsonl").write_bytes(b"x" * 23 + b"\n")
    end = steps["dialogue"][root]["chat"]["to"]
    steps["dispatch_notices"].update({"from": end, "to": end})
    steps["handles"].update(status="restored", packs=1, handles=1, bytes=10)
    for key, bad in (("threads", {}), ("threads", {root: {}}), ("threads", {str(c.repo): steps["threads"][root]}),
                     ("dialogue", {root: {**steps["dialogue"][root], name: {"rows": True, "from": 1, "to": 2}}}),
                     ("dialogue", {root: {**steps["dialogue"][root], name: {"rows": 1}}})):
        old, steps[key] = steps[key], bad
        _save(c.receipt, c.record)
        with pytest.raises(ERROR):
            handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
        steps[key] = old
    _save(c.receipt, c.record)
    tx = _finish(c, c.future, c.record)
    database.unlink()
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)


@pytest.mark.parametrize("bad", [dict(written=2), dict(results=True), dict(sets=-1), dict(bytes=None),
                                 dict(status="failed")])
def test_incomplete_facts_manifest_does_not_cover_a_retired_store(exported, bad):
    c = exported
    c.record["steps"]["facts"]["roots"][str(c.root)].update(bad)
    _save(c.receipt, c.record)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)


def test_export_belongs_to_the_actual_pre_checkout_head_and_all_retired_drives(exported):
    c = exported
    child = c.root / "task_drives" / "child"
    (child / "state").mkdir(parents=True)
    child_copy = child / "state" / c.retired.name
    child_copy.write_bytes(b"retired child")
    c.record["retired"][str(child)] = child_copy.name
    _save(c.receipt, c.record)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    c.record["steps"]["facts"]["roots"][str(child)] = dict(results=0, written=0, removed=0, bytes=0, sets=2)
    _save(c.receipt, c.record)
    tx = _finish(c, c.future, c.record)
    child_copy.write_bytes(b"another store")
    with pytest.raises(ERROR):
        handoff.verify(c.root, c.repo, tx)


def test_deferred_handoff_rejects_an_export_for_the_precommit_switch_address(case, monkeypatch):
    c = case
    marker = _resolver(c)
    first = _observe(c)["rollback_observation"]
    early = handoff.rollback_switch_attempt(c.tx)
    marker.unlink()
    c.tip = MERGE
    c.tx.update(phase="pending_boot_smoke", merge_commit=MERGE, pre_restart_smoke="passed", postcommit_resume={})
    _save(c.marker, c.tx)
    _exported(c, monkeypatch, dict(c.tx, phase="rollback_handoff", rollback_reason="post_boot_smoke_failed"))
    del c.record["intent"]["attempt_id"]
    _save(c.receipt, c.record)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    c.record["intent"]["attempt_id"] = early
    _save(c.receipt, c.record)
    with pytest.raises(ERROR):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    c.record["intent"].update(attempt_id=handoff.rollback_switch_attempt(c.tx))
    _save(c.receipt, c.record)
    tx = _finish(c, c.future, c.record)
    assert tx["rollback_observation"] == first
