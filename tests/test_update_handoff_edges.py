"""Rollback boundaries on synthetic Update records with a stub checkout."""
import hashlib
import json
from types import SimpleNamespace

import pytest

from ouroboros import store_switch as switch
from ouroboros.tools.git_managed_postcommit import managed_postcommit_receipt
from scripts import finish_rollback
from supervisor import update_handoff as handoff
from tests import _update_handoff as profiles


case = profiles.case
_save = profiles._save


@pytest.mark.parametrize("version", ["7.0", "7.1"])
def test_unlinked_assisted_must_agree_with_the_original_chat(case, version):
    c = case
    profiles._resolver(c, version)
    _save(c.state, dict(c.primary, owner_chat_id=202))
    before = profiles._snapshot(c)
    for read in (handoff.require_origin, handoff.observe):
        with pytest.raises(ValueError):
            read(c.root, c.repo, c.tx)
    assert profiles._snapshot(c) == before


@pytest.mark.parametrize("change", ["owner_id", "owner_chat_id", "unconfirmed", "filled"])
def test_adoption_preserves_known_owner_bindings_without_freezing_empty_fields(case, change):
    c = case
    profiles._legacy_auto(c)
    c.primary.update(owner_id=101, owner_chat_id=202, owner_external_id=None)
    _save(c.state, c.primary)
    first = profiles._observe(c)["rollback_observation"]
    profiles._adoption(c, first["legacy_source_sha256"], written=True, complete=True)
    patch = {"unconfirmed": {"_recovery": {"unconfirmed": ["owner_id"]}},
             "filled": {"owner_external_id": "linked"}}.get(change, {change: 303})
    _save(c.state, {**json.loads(c.state.read_bytes()), **patch})
    before = profiles._snapshot(c)
    if change == "filled":
        assert handoff.observe(c.root, c.repo, c.tx) == first
    else:
        for read in (handoff.observe, handoff.require_origin):
            with pytest.raises(ValueError):
                read(c.root, c.repo, c.tx)
    assert profiles._snapshot(c) == before


def test_earlier_move_does_not_disqualify_a_later_linked_update(case):
    c = case
    _save(c.identity, dict(root=str(c.root), id="3" * 32, created_at="2025-12-30T19:00:00+00:00",
                           copied_from=[str(c.root.with_name("former"))]))
    profiles._finish(c, profiles._observe(c))


def _not_performed(c, monkeypatch, *, retired=True):
    sources = dict(status="nothing_to_export", target=switch.task_source_export.CURRENT,
                   packs=0, handles=0, bytes=0)
    record = dict(
        intent=dict(door="ui_rollback", target_sha=profiles.BASE, reason="restore", target_ref="old",
                    requested_at="2025-12-31T23:59:50Z"),
        attempts=1, steps=dict(threads={}, source_containers=sources),
        export=dict(status="completed", completed_at="2025-12-31T23:59:51Z",
                    needs=dict(facts=False, money=False, handles=False, threads=True, dialogue=False)),
    )
    if retired:
        record["retired"] = {}
    _save(c.receipt, record)
    monkeypatch.setattr(switch, "utc_now_iso", lambda: "2025-12-31T23:59:52Z")
    monkeypatch.setattr(switch, "_progress", lambda *a, **kw: None)
    result = switch.resume_pending_switch(c.root, repo_dir=c.repo, owner=lambda _: pytest.fail("switch replayed"))
    assert result["status"] == "switch_not_performed"
    return json.loads(c.receipt.read_bytes())


@pytest.mark.parametrize("replace", [False, True])
def test_a_previous_non_switch_stays_untouched_through_a_later_update(case, monkeypatch, replace):
    c = case
    record = _not_performed(c, monkeypatch, retired=not replace)
    if replace:
        profiles._replace(c)
    before = c.receipt.read_bytes()
    tx = profiles._finish(c, profiles._observe(c))
    assert c.receipt.read_bytes() == before and tx["rollback_handoff"]["mode"] == "inline"
    _save(c.receipt, dict(record, attempts=2))
    with pytest.raises(profiles.ERROR):
        handoff.verify(c.root, c.repo, tx)


def test_boot_notice_after_a_refused_handoff_allows_a_later_update(case, monkeypatch):
    c = case

    def no_checkout(intent):
        pytest.fail("the refused switch ran")

    with monkeypatch.context() as prior:
        profiles.stub_switch_target(prior, {"ouroboros/dialogue_store.py": b"# no shared threads"})
        prior.setattr(switch, "_progress", lambda *a, **kw: None)
        prior.setattr(switch, "_hand_off_stores", lambda root: "busy")
        prior.setattr(switch, "utc_now_iso", lambda: "2025-12-31T23:59:51Z")
        intent = switch.record_switch_intent(c.root, door="ui_rollback", target_sha=profiles.MERGE,
                                             target_ref="old", reason="restore")
        refused = switch.run_switch_seam(c.root, repo_dir=c.repo, owner=no_checkout)
        assert refused["status"] == "refused" and refused["reason"] == "store hand-off: busy"
        prior.setattr(switch, "utc_now_iso", lambda: "2025-12-31T23:59:52Z")
        resumed = switch.resume_pending_switch(c.root, repo_dir=c.repo, owner=no_checkout)
        assert resumed["status"] == "switch_not_performed"
    record = json.loads(c.receipt.read_bytes())
    assert record["abandonment"]["status"] == "completed" and record["switched"]["ok"] is False
    future = profiles._observe(c)
    pending = c.root / switch.INTENT_REL
    _save(pending, intent)
    with pytest.raises(profiles.ERROR):
        handoff.prepare(c.root, c.repo, future)
    pending.unlink()
    tx = profiles._finish(c, future)
    assert tx["rollback_handoff"]["previous_receipt_sha256"] == handoff._digest(record)


def test_refusal_must_finish_between_export_and_the_non_switch(case, monkeypatch):
    c = case
    record = _not_performed(c, monkeypatch, retired=False)
    abandoned = dict(status="completed", at="2025-12-31T23:59:51.500Z")
    record["abandonment"] = abandoned
    result = record["switched"]
    _save(c.receipt, record)
    handoff.observe(c.root, c.repo, c.tx)
    for patch in (
        dict(abandonment=dict(abandoned, status="started")), dict(abandonment=dict(status="completed")),
        dict(abandonment=dict(abandoned, error="busy")), dict(switched=dict(result, message="checkout failed")),
        dict(abandonment=dict(abandoned, at=record["intent"]["requested_at"])),
        dict(abandonment=dict(abandoned, at="2025-12-31T23:59:53Z")),
        dict(retired={}), dict(switched=dict(result, ok=0)), dict(switched=dict(result, head=profiles.BASE)),
        dict(retired={}, switched=dict(result, ok=True, head=profiles.BASE, message="restored")),
        dict(retired={}, switched=dict(result, head=profiles.BASE, message="checkout failed")),
        dict(export=dict(record["export"], status="failed")), dict(switched=dict(result, at=profiles.REQUEST)),
        dict(intent=dict(record["intent"], attempt_id=c.tx["attempt_id"])),
        dict(intent=dict(record["intent"], attempt_id=handoff.rollback_switch_attempt(c.tx))),
    ):
        _save(c.receipt, {**record, **patch})
        with pytest.raises(profiles.ERROR):
            handoff.observe(c.root, c.repo, c.tx)


@pytest.mark.parametrize("advanced", [False, True])
def test_prior_failed_checkout_must_identify_the_head_it_left(case, monkeypatch, advanced):
    c = case
    record = _not_performed(c, monkeypatch)
    prior = "e" * 40 if advanced else profiles.BASE
    record["switched"].update(head=prior, message="checkout failed")
    for head in ("", "unknown", "f" * 40):
        _save(c.receipt, dict(record, switched=dict(record["switched"], head=head)))
        with pytest.raises(profiles.ERROR):
            handoff.observe(c.root, c.repo, c.tx)
    _save(c.receipt, record)
    profiles._finish(c, profiles._observe(c))


@pytest.mark.parametrize("fault", ["update", "rollback", "overlap", "future", "order", "head", "failed", "open"])
def test_non_switch_must_be_complete_and_independent(case, monkeypatch, fault):
    c = case
    c.tx["requested_at"] = profiles.OBSERVED  # the operation already started at REQUEST
    record = _not_performed(c, monkeypatch)
    if fault in ("update", "rollback"):
        record["intent"].update(door="update_replace", attempt_id=c.tx["attempt_id"])
        if fault == "rollback":
            record["intent"].update(door="boot_smoke_rollback", attempt_id=handoff.rollback_switch_attempt(c.tx))
    elif fault in ("overlap", "future"):
        record["switched"]["at"] = profiles.REQUEST if fault == "overlap" else profiles.EXPORTED
    elif fault == "order":
        record["export"]["completed_at"] = profiles.REQUEST
    elif fault == "head":
        record["switched"]["head"] = profiles.BASE
    elif fault == "failed":
        record["switched"]["message"] = "checkout failed"
    else:
        record["switched"] = dict(status="unconfirmed", at="2025-12-31T23:59:52Z")
    _save(c.receipt, record)
    with pytest.raises(profiles.ERROR):
        profiles._observe(c)


def test_missing_update_start_cannot_date_an_earlier_non_switch(case, monkeypatch):
    profiles._legacy_auto(case)
    _not_performed(case, monkeypatch)
    with pytest.raises(profiles.ERROR):
        profiles._observe(case)


@pytest.mark.parametrize("assisted", [False, True])
def test_bound_merge_verifies_the_rescue_written_before_staging(case, assisted):
    c = case
    if assisted:
        profiles._resolver(c)
    profiles._bound(c)
    path = c.root / "archive/rescue/merge"
    path.mkdir(parents=True)
    reason = "ui_update_assisted_merge" if assisted else "ui_update_apply_merge"
    meta = dict(path=str(path), target_branch=c.tx["pre_update_branch"], reason=reason)
    _save(path / "rescue_meta.json", meta)
    c.tx["rescue_path"] = str(path)
    _save(c.marker, c.tx)
    handoff.require_origin(c.root, c.repo, c.tx)
    future = profiles._observe(c)
    _save(path / "rescue_meta.json", dict(meta, reason="ui_update_replace"))
    with pytest.raises(ValueError, match="rescue metadata"):
        handoff.require_origin(c.root, c.repo, c.tx)
    _save(path / "rescue_meta.json", meta)
    profiles._finish(c, future)


def _same_commit(c):
    profiles._replace(c)
    c.tip = profiles.BASE
    c.tx.update(phase="pending_boot_smoke", pre_restart_smoke="passed", pre_update_dirty_count=1,
                target_sha=c.tip, merge_commit=c.tip)
    c.primary["managed_update_attempt"]["target_sha"] = c.tip
    _save(c.state, c.primary)


def test_completed_replace_of_dirty_files_can_have_one_commit(case):
    c = case
    _same_commit(c)
    future = profiles._observe(c)
    c.status = (0, " M later", "")
    with pytest.raises(profiles.ERROR):
        handoff.prepare(c.root, c.repo, future)
    c.status = (0, "", "")
    tx = profiles._finish(c, future)
    assert tx["rollback_handoff"]["source"]["head"] == profiles.BASE == tx["target_sha"]


@pytest.mark.parametrize("patch", [dict(pre_update_dirty_count=0), dict(pre_update_dirty_count=True),
                                   dict(pre_restart_smoke="pending"), dict(phase="applying_replace"),
                                   dict(merge_commit=profiles.TARGET), dict(phase="rolling_back"),
                                   dict(phase="gate_blocked", gate_blocked_from_phase="pending_boot_smoke",
                                        gate_blocked_reason="held")])
def test_equal_sha_does_not_prove_replace(case, patch):
    _same_commit(case)
    case.tx.update(patch)
    with pytest.raises(profiles.ERROR):
        profiles._observe(case)


def _retained(c, monkeypatch):
    profiles._resolver(c).unlink()
    c.tip, c.tree = profiles.MERGE, "e" * 40
    monkeypatch.setattr("ouroboros.review_overrides.landing_reason", lambda ctx: "")
    fingerprint = {"binding": {"tree_sha": c.tree}}
    saved = managed_postcommit_receipt(SimpleNamespace(), "Resolve update", fingerprint, fingerprint)
    c.tx.update(phase="committing_assisted", merge_commit=c.tip, postcommit_resume=saved)
    read = handoff._git

    def git(*args):
        if args == ("rev-parse", "--verify", profiles.MERGE + "^{tree}"):
            return c.tree
        return read(*args)

    monkeypatch.setattr(handoff, "_git", git)


def test_pause_keeps_the_commit_until_the_owner_reports_an_orphan(case, monkeypatch):
    c = case
    _retained(c, monkeypatch)
    future = profiles._observe(c)
    with pytest.raises(profiles.ERROR):  # the ordinary smoke path cannot settle a paused resolver
        handoff.prepare(c.root, c.repo, future)
    future["rollback_reason"] = "assisted_resolution_orphaned"
    tx = profiles._finish(c, future)
    assert tx["postcommit_resume"] == c.tx["postcommit_resume"] and "pre_restart_smoke" not in tx
    c.tree = profiles.STASH
    with pytest.raises(profiles.ERROR):
        handoff.verify(c.root, c.repo, tx)


@pytest.mark.parametrize("fault", ["phase", "commit", "tree", "parents", "receipt", "resolver"])
def test_unverified_retained_commit_cannot_enter_handoff(case, monkeypatch, fault):
    c = case
    _retained(c, monkeypatch)
    if fault == "phase":
        c.tx.update(phase="pending_boot_smoke", pre_restart_smoke="passed")
    elif fault == "commit":
        del c.tx["merge_commit"]
    elif fault == "tree":
        c.tree = profiles.STASH
    elif fault == "parents":
        c.parents.reverse()
    elif fault == "receipt":
        c.tx["postcommit_resume"] = {"review_context": {}}
    else:
        c.tx["resolver_submitted_id"] = "update_assisted_merge_00000000"
    with pytest.raises(profiles.ERROR):
        profiles._observe(c)


@pytest.mark.parametrize("dirty", [0, 2])
def test_replace_discloses_only_linked_addresses_and_where_to_find_original_edits(case, dirty):
    c = case
    profiles._replace(c)
    c.tx["pre_update_dirty_count"] = dirty
    link = c.primary["managed_update_attempt"]
    link.update(keep_branch="saved-local", stash_note="private")
    _save(c.state, c.primary)
    future = profiles._observe(c)
    future["rollback_rescue"] = {"path": "later"}
    tx = profiles._finish(c, future)
    work = finish_rollback._local_work(tx, c.root)
    assert work["keep_branch"] == "saved-local"
    if not dirty:
        assert "pre_update_dirty_count" not in work and "replace_rescue_lookup" not in work
        return
    assert work["pre_update_dirty_count"] == 2
    assert work["rollback_rescue"] == {"path": "later"} and "rescue_path" not in work
    lookup = work["replace_rescue_lookup"]
    assert "ui_update_requested" in lookup and "private" not in str(work)
    assert "logs/supervisor.jsonl" in lookup and "archive/supervisor_*.jsonl" in lookup
    for mismatch in (dict(operation_id="0" * 32), dict(tx_attempt_id="0" * 12), dict(target_sha=profiles.BASE)):
        _save(c.state, dict(c.primary, managed_update_attempt={**link, **mismatch}))
        fallback = finish_rollback._local_work(tx, c.root)
        assert "keep_branch" not in fallback and fallback["replace_rescue_lookup"] == lookup


def _directory_alias(path, target):
    try:
        path.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f"Cannot create a directory link on this host: {exc}")
    return path


@pytest.mark.parametrize("strategy", ["merge", "stash", "replace"])
def test_rescue_keeps_the_writers_address_when_offline_uses_the_physical_root(case, strategy):
    c = case
    if strategy == "replace":
        profiles._replace(c)
    profiles._bound(c)
    alias = _directory_alias(c.root.with_name("data-link"), c.root)
    saved = alias / "archive/rescue/saved"
    saved.mkdir(parents=True)
    reason = "ui_update_apply_merge"
    if strategy == "stash":
        c.tx.update(stash_sha=profiles.STASH, local_work_carrier="stash", stash_rescue_path=str(saved))
        reason = "managed_update_pre_stash:" + c.tx["attempt_id"]
    else:
        c.tx["rescue_path"] = str(saved)
        if strategy == "replace":
            c.tx["pre_update_dirty_count"] = 1
            reason = "ui_update_replace"
    meta = dict(path=str(saved), target_branch=c.tx["pre_update_branch"], reason=reason)
    _save(saved / "rescue_meta.json", meta)
    _save(c.marker, c.tx)
    handoff.require_origin(alias, c.repo, c.tx)
    tx = profiles._finish(c, profiles._observe(c))
    _save(saved / "rescue_meta.json", dict(meta, path=str(saved.resolve())))
    with pytest.raises(ValueError, match="rescue metadata"):
        handoff.verify(c.root, c.repo, tx)
    other = c.root.with_name("other")
    alias.unlink()
    _directory_alias(alias, other)
    (other / "archive/rescue/saved").mkdir(parents=True)
    _save(saved / "rescue_meta.json", meta)
    with pytest.raises(ValueError, match="profile"):
        handoff.verify(c.root, c.repo, tx)


def test_rescue_rejects_a_link_inside_the_aliased_profile(case):
    c = case
    profiles._bound(c)
    alias = _directory_alias(c.root.with_name("data-link"), c.root)
    (alias / "archive").mkdir()
    _directory_alias(alias / "archive/rescue", c.root / "copies")
    (c.root / "copies/saved").mkdir(parents=True)
    c.tx["rescue_path"] = str(alias / "archive/rescue/saved")
    meta = dict(path=c.tx["rescue_path"], target_branch=c.tx["pre_update_branch"], reason="ui_update_apply_merge")
    _save(c.root / "copies/saved/rescue_meta.json", meta)
    _save(c.marker, c.tx)
    with pytest.raises(ValueError, match="physical directory"):
        handoff.require_origin(c.root, c.repo, c.tx)


def _aliased_dialogue(c, future):
    alias = _directory_alias(c.root.with_name("data-link"), c.root)
    (c.root / profiles.launch_roots.DIALOGUE_STORE_REL).write_bytes(b"published dialogue")
    record = profiles._dialogue_export(c, future)
    for key in ("threads", "dialogue"):
        drives = record["steps"][key]
        drives[str(alias)] = drives.pop(str(c.root))
    return alias, record


@pytest.fixture
def aliased_export(case, monkeypatch):
    from ouroboros import usage_journal

    c = profiles._exported(case, monkeypatch, profiles._observe(case))
    steps = c.record["steps"]
    c.chat = c.root / "logs/chat.jsonl"
    c.chat.parent.mkdir(exist_ok=True)
    c.chat.write_bytes(b"")
    c.alias, dialogue = _aliased_dialogue(c, c.future)
    for key in ("dialogue", "threads", "dispatch_notices"):
        steps[key] = dialogue["steps"][key]
    c.batch = c.chat.read_bytes()
    notice = b'{"text":"notice"}\n'
    c.chat.write_bytes(c.batch + notice)
    steps["dispatch_notices"].update(rows=1, to=len(c.batch) + len(notice), bytes=len(notice))
    for drives in (steps["facts"]["roots"], c.record["retired"]):
        drives[str(c.alias)] = drives.pop(str(c.root))
    ledger = c.root / switch.LEDGER_REL
    payload = b'{"attempt_id":"old"}\n'
    ledger.write_bytes(payload)
    retired = ledger.with_name("usage.sqlite.exported-20260101T000002Z")
    retired.write_bytes(b"retired usage")
    _save(c.root / usage_journal.IMPORT_REL, {"completed": True})
    steps["money"] = dict(status="completed", completed_at=profiles.EXPORTED, marker=[0, 1],
                          store_retired_as=retired.name, pre_export_as=None,
                          journal=dict(path=str(c.alias / switch.LEDGER_REL), size=len(payload),
                                       sha256=hashlib.sha256(payload).hexdigest()))
    _save(c.receipt, c.record)
    return c


def test_alias_covers_the_root_notice_and_a_separate_nested_drive(aliased_export):
    c = aliased_export
    child = c.alias / "task_drives/one/state/headless_tasks/two/data"
    (child / "state").mkdir(parents=True)
    copy = child / "state" / c.retired.name
    copy.write_bytes(b"child")
    c.record["retired"][str(child)] = copy.name
    steps = c.record["steps"]
    steps["facts"]["roots"][str(child)] = dict(results=0, written=0, removed=0, bytes=0, sets=1)
    (child / profiles.launch_roots.DIALOGUE_STORE_REL).write_bytes(b"child dialogue")
    (child / "logs").mkdir()
    (child / "logs/chat.jsonl").write_bytes(c.batch)
    for key in ("threads", "dialogue"):
        steps[key][str(child)] = steps[key][str(c.alias)]
    _save(c.receipt, c.record)
    published = c.chat.read_bytes()
    c.chat.write_bytes(c.batch)
    with pytest.raises(ValueError, match="Truncated dialogue"):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    c.chat.write_bytes(published)
    tx = profiles._finish(c, c.future, c.record)
    assert tx["rollback_handoff"]["prefixes"]["dialogue"] == {
        str(c.alias): {"chat": len(published)}, str(child): {"chat": len(c.batch)}}
    assert json.loads(c.receipt.read_bytes()) == c.record
    journal = steps["money"]["journal"]
    journal["path"] = str(c.root / switch.LEDGER_REL)  # Same file, different receipt after publication.
    _save(c.receipt, c.record)
    with pytest.raises(ValueError, match="no longer matches"):
        handoff.verify(c.root, c.repo, tx)
    journal["path"] = str(c.alias / switch.LEDGER_REL)
    _save(c.receipt, c.record)
    copy.write_bytes(b"changed child")
    with pytest.raises(ValueError, match="no longer matches"):
        handoff.verify(c.root, c.repo, tx)


@pytest.mark.parametrize("fault,reason", [
    ("facts", "Duplicate drive"), ("threads", "Duplicate drive"), ("retired", "retired stores differ"),
    ("dialogue", "thread drives differ"), ("cursor", "final chat flush"), ("money", "usage journal export"),
    ("parent", "Invalid address"), ("child", "Foreign drive"),
])
def test_root_alias_keeps_conflicting_addresses_and_internal_links_invalid(aliased_export, fault, reason):
    c = aliased_export
    steps, alias = c.record["steps"], str(c.alias)
    if fault in ("facts", "threads"):
        pair = ((steps["facts"]["roots"], c.record["retired"]) if fault == "facts"
                else (steps["threads"], steps["dialogue"]))
        for drives in pair:
            drives[str(c.root)] = drives[alias]
    elif fault in ("retired", "dialogue"):
        drives = c.record["retired"] if fault == "retired" else steps["dialogue"]
        drives[str(c.root)] = drives.pop(alias)
    elif fault == "cursor":
        steps["dispatch_notices"]["from"] = 0
    elif fault == "money":
        link = _directory_alias(c.root / "other-state", c.root / "state")
        steps["money"]["journal"]["path"] = str(c.alias / link.name / switch.LEDGER_REL.name)
    else:
        if fault == "child":
            (c.alias / "task_drives").mkdir()
            wrong = _directory_alias(c.alias / "task_drives/back", c.root)
        else:
            wrong = c.alias / ".." / c.root.name
        for drives in (steps["threads"], steps["dialogue"]):
            drives[str(wrong)] = drives.pop(alias)
    _save(c.receipt, c.record)
    before = profiles._snapshot(c)
    with pytest.raises(ValueError, match=reason):
        handoff.prepare(c.root, c.repo, c.future, receipt=c.record)
    assert profiles._snapshot(c) == before


def test_aliased_export_proves_the_first_dialogue_but_cannot_authorize_an_unlinked_update(case):
    c = case
    profiles._before_dialogue(c)
    future = profiles._observe(c)
    profiles._install(c)
    _, record = _aliased_dialogue(c, future)
    _save(c.receipt, record)
    profiles._reject_unlinked(c, future, record)


def test_replace_keeps_the_aliased_cursor_after_a_child_drive_is_gone(case):
    c = case
    profiles._replace(c)
    alias = _directory_alias(c.root.with_name("data-link"), c.root)
    names = [str(alias), str(alias / "task_drives/gone")]
    needs = dict(facts=False, money=False, handles=False, dialogue=True, threads=True)
    intent = dict(door="update_replace", reason="ui_update_apply", requested_at=profiles.REQUEST,
                  attempt_id=c.tx["attempt_id"], target_sha=profiles.TARGET, target_ref=c.tx["target_ref"])
    steps = dict(threads={name: {k: {"rows": 0} for k in ("chat", "progress")} for name in names},
                 dialogue={name: {k: {"rows": 0, "from": 9, "to": 9} for k in ("chat", "progress")} for name in names},
                 dispatch_notices={"rows": 0, "from": 9, "to": 9},
                 source_containers=dict(status="nothing_to_export", target=switch.task_source_export.CURRENT,
                                        packs=0, handles=0, bytes=0))
    record = dict(intent=intent, attempts=1, steps=steps, retired={},
                  export=dict(status="completed", needs=needs, completed_at=profiles.OBSERVED),
                  switched=dict(ok=True, head=profiles.TARGET, message="replaced", at=profiles.OBSERVED))
    _save(c.receipt, record)
    assert profiles._observe(c)["rollback_observation"]["replace_receipt_sha256"] == handoff._digest(record)


def _dialogue_page():
    from ouroboros import dialogue_store

    # Only the handoff header is read. Never open this fixture as a database.
    page = bytearray(512)
    page[:20] = b"SQLite format 3\0\x02\x00\x01\x01"
    page[60:64] = dialogue_store.SCHEMA_VERSION.to_bytes(4, "big")
    page[68:72] = next(iter(dialogue_store._APPLICATION_ID.values())).to_bytes(4, "big")
    return page


def _thread_export(c, monkeypatch, future, threads):
    profiles.stub_switch_target(monkeypatch, {"ouroboros/dialogue_store.py": b"# no shared threads"})
    needs = dict(facts=False, money=False, handles=False, dialogue=False, threads=True)
    steps = dict(threads=threads,
                 source_containers=dict(status="nothing_to_export", target=switch.task_source_export.CURRENT,
                                        packs=0, handles=0, bytes=0))
    record = dict(intent=profiles._rollback_intent(c, future), attempts=1, steps=steps, retired={},
                  export=dict(status="completed", needs=needs, completed_at=profiles.EXPORTED),
                  switched=dict(status="unconfirmed", at=profiles.EXPORTED))
    _save(c.receipt, record)
    return record


def test_thread_only_export_finds_the_live_store_once_under_its_saved_name(case, monkeypatch):
    from ouroboros import dialogue_store

    c = case
    future = profiles._observe(c)
    alias = _directory_alias(c.root.with_name("data-link"), c.root)
    page = _dialogue_page()
    path = c.root / profiles.launch_roots.DIALOGUE_STORE_REL
    path.write_bytes(page)
    threads = {str(alias): {k: {"rows": 0} for k in dialogue_store.STREAMS}}
    record = _thread_export(c, monkeypatch, future, threads)
    tx = profiles._finish(c, future, record)
    assert tx["rollback_handoff"]["prefixes"]["live_dialogue"] == {str(alias): len(page)}
    with path.open("ab") as stream:
        stream.write(page)
    handoff.verify(c.root, c.repo, tx)


def test_thread_only_reader_can_create_its_first_dialogue_store(case, monkeypatch):
    from ouroboros import dialogue_store, store

    c = case
    future = profiles._observe(c)
    record = _thread_export(c, monkeypatch, future, {})
    tx = profiles._finish(c, future, record)
    path = dialogue_store.create(c.root, tier=store.TIER_NAME)
    store.close_connections(path)
    monkeypatch.setattr(store, "connect", lambda *a, **kw: pytest.fail("opened SQLite during verification"))
    before = profiles._snapshot(c)
    handoff.verify(c.root, c.repo, tx)
    assert profiles._snapshot(c) == before

    # A later boot can change the journal, but the target still only reads the baseline schema.
    page = bytearray(path.read_bytes())
    page[18:20] = b"\x02\x02"
    path.write_bytes(page)
    handoff.verify(c.root, c.repo, tx)
    for offset, value in ((60, dialogue_store.SHARED_VERSION), (68, 0)):
        bad = page.copy()
        bad[offset:offset + 4] = value.to_bytes(4, "big")
        path.write_bytes(bad)
        with pytest.raises(ValueError, match="dialogue expansion"):
            handoff.verify(c.root, c.repo, tx)


def test_thread_report_cannot_omit_a_store_present_at_handoff(case, monkeypatch):
    c = case
    future = profiles._observe(c)
    record = _thread_export(c, monkeypatch, future, {})
    (c.root / profiles.launch_roots.DIALOGUE_STORE_REL).write_bytes(_dialogue_page())
    with pytest.raises(profiles.ERROR):
        handoff.prepare(c.root, c.repo, future, receipt=record)


def test_jsonl_reader_cannot_create_a_first_dialogue_store(case, monkeypatch):
    c = profiles._exported(case, monkeypatch, profiles._observe(case))
    tx = profiles._finish(c, c.future, c.record)
    (c.root / profiles.launch_roots.DIALOGUE_STORE_REL).write_bytes(_dialogue_page())
    with pytest.raises(profiles.ERROR):
        handoff.verify(c.root, c.repo, tx)
