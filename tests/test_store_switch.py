"""The authority switch (``ouroboros/store_switch.py``): intent and receipt, the needs read
from the target tree, preflight refusals that move nothing, the seam's order (export,
receipt, intent consumed, store retired, THEN the door's own switching owner), the
idempotent money step around every crash point, abandonment restoring both authorities,
and the chain new -> old -> new with failures around the consume and the switch."""
from __future__ import annotations

import errno
import hashlib
import json
import os
import pathlib
import shutil
import sqlite3

import pytest

from ouroboros import store, store_switch, usage_store
from ouroboros.store_import import ensure_current_store
from ouroboros.task_results import task_result_path
from ouroboros.usage_ledger import LEDGER_REL
from ouroboros.utils import atomic_write_json
from tests._legacy_store_fixture import result
from tests._store_shared import release_store_handles
from tests._store_switch_fixtures import Owner, REPO, git, switch_root as _switch_root, target_repo as _target_repo
from tests._workspace_git import restart_checkout, stub_switch_target
from tests.test_store_import import drives_of, load, meta, rows, snapshot

switch_root, target_repo = _switch_root, _target_repo


def intent(root: pathlib.Path, target_sha: str, door: str = "ui_rollback") -> dict:
    return store_switch.record_switch_intent(root, target_sha=target_sha, target_ref="v7.6.0", reason="test", door=door)


def state(root: pathlib.Path) -> dict:
    return {"intent": (root / store_switch.INTENT_REL).exists(), "facts_store": store.probe(root)[0],
            "money_store": (root / usage_store.STORE_REL).exists(), "journal": (root / LEDGER_REL).exists(),
            "retired_facts": sorted(p.name for p in (root / "state").glob("current.sqlite.exported-*")),
            "retired_money": sorted(p.name for p in (root / "state").glob("usage.sqlite.exported-*"))}


def receipt(root: pathlib.Path) -> dict:
    return json.loads((root / store_switch.RECEIPT_REL).read_text(encoding="utf-8"))


@pytest.mark.skipif(os.name == "nt", reason="POSIX exchanges the Project lock with a directory")
@pytest.mark.parametrize("deferred", [False, True], ids=["direct-rollback", "deferred-update"])
def test_switch_hands_the_registry_to_the_previous_file_writer(tmp_path, monkeypatch, deferred):
    from ouroboros import platform_layer, project_registry_recovery as recovery, projects_registry as projects

    root = tmp_path / "data"
    room = projects.create_project(root, "room", name="Before handoff")
    path, witness = recovery.registry_path(root), recovery.witness_path(root)
    lock, partner = path.with_suffix(".json.lock"), path.with_name(".projects.registry-writer")
    saved = path.read_bytes()
    recovery.rename_exclusive(lock, partner, exchange=True)  # the on-disk layout left by a stopped writer
    os.utime(partner)  # a private file may still have a fresh timestamp

    target = "a" * 40
    stub_switch_target(monkeypatch, {"ouroboros/dialogue_store.py": b"# no shared threads"} if deferred else {})
    monkeypatch.setattr(store_switch, "rev_parse", lambda *_: target)

    def previous_writer(*_):
        assert lock.is_file() and partner.is_dir()
        assert path.read_bytes() == witness.read_bytes() == saved
        fd = platform_layer.acquire_exclusive_file_lock(lock, timeout_sec=0)
        assert fd is not None
        try:
            data = json.loads(path.read_bytes())
            assert data["_schema_version"] == 2 and data["projects"][0]["chat_id"] == room["chat_id"]
            data["projects"][0]["name"] = "After handoff"
            atomic_write_json(path, data)
            witness.touch()
        finally:
            platform_layer.release_exclusive_file_lock(lock, fd)
        return True, "saved"

    door = "update_replace" if deferred else "ui_rollback"
    ok, _, pending = store_switch.switch_or_reset(root, tmp_path, target_sha=target, target_ref="older",
                                                  reason="test", door=door, reset=previous_writer)
    assert ok and pending is deferred
    if deferred:
        assert lock.is_dir()  # recording intent never converts a writer's name
        report = store_switch.run_switch_seam(root, repo_dir=tmp_path, owner=previous_writer)
        assert report["status"] == "switched"
    assert projects.get_project(root, "room")["name"] == "After handoff"
    assert not lock.exists() and recovery._released_proof(path) is None


@pytest.mark.skipif(os.name == "nt", reason="POSIX writer gate")
def test_project_handoff_preserves_a_held_exchange(tmp_path):
    from ouroboros import project_registry_recovery as recovery, projects_registry as projects

    projects.create_project(tmp_path, "room")
    path = recovery.registry_path(tmp_path)
    lock, partner = path.with_suffix(".json.lock"), path.with_name(".projects.registry-writer")
    with recovery.writer_lock(path):
        held, private = lock.stat(), partner.stat()
        assert "TimeoutError" in store_switch._hand_off_stores(tmp_path)
        assert os.path.samestat(held, lock.stat()) and os.path.samestat(private, partner.stat())
    assert store_switch._hand_off_stores(tmp_path) == ""
    assert lock.is_file() and recovery._released_proof(path)


def test_project_handoff_leaves_an_unrecognized_directory_in_place(tmp_path):
    lock = tmp_path / "state/projects.json.lock"
    lock.mkdir(parents=True)
    retained = lock / "retained.txt"
    retained.write_bytes(b"keep")
    assert store_switch._hand_off_stores(tmp_path)
    assert retained.read_bytes() == b"keep"
    assert not lock.with_name(".projects.registry-writer").exists()


# ---- intent, needs, pin --------------------------------------------------------------

def test_the_intent_is_write_once_and_typed(tmp_path):
    recorded = intent(tmp_path, "a" * 40)
    assert store_switch.read_switch_intent(tmp_path) == recorded and recorded["door"] == "ui_rollback"
    with pytest.raises(RuntimeError):
        intent(tmp_path, "b" * 40)
    with pytest.raises(ValueError):
        store_switch.record_switch_intent(tmp_path / "other", target_sha="c", target_ref="r", reason="x", door="front")
    assert store_switch.resume_pending_switch(tmp_path / "other", repo_dir=tmp_path) == {"status": "nothing_pending"}


def test_needs_and_the_engine_pin_come_from_the_target_tree(target_repo):
    repo, old, new = target_repo
    assert store_switch.switch_needs(repo, old) == {"facts": True, "money": True, "handles": True, "dialogue": True,
                                                    "threads": True}
    assert store_switch.switch_needs(repo, new) == {"facts": False, "money": False, "handles": True, "dialogue": False,
                                                    "threads": False}
    (repo / "ouroboros" / "dialogue_store.py").write_text("# a dialogue store that reads no reference\n", encoding="utf-8")
    git(repo, "commit", "-q", "-am", "older dialogue store")
    assert store_switch.switch_needs(repo, git(repo, "rev-parse", "HEAD"))["threads"] is True
    pin = store_switch.next_engine_pin(repo, old)
    assert pin is not None and pin.version == json.loads(
        (REPO / "ouroboros" / "claudexor_runtime_pin.json").read_text(encoding="utf-8"))["release"]["version"]
    git(repo, "rm", "-q", "ouroboros/claudexor_runtime_pin.json")
    git(repo, "commit", "-q", "-m", "no pin")
    assert store_switch.next_engine_pin(repo, git(repo, "rev-parse", "HEAD")) is None


@pytest.mark.parametrize(("constitution", "missing", "defer"), [
    (None, "store", True), (b"", "dialogue_store", True),
    (b" ", "usage_store", False), (b"text", "evidence_packs", False),
])
def test_replay_measures_the_constitution_and_store_readers_together(monkeypatch, tmp_path, constitution, missing, defer):
    sha = "a" * 40
    reads = stub_switch_target(monkeypatch, {f"ouroboros/{missing}.py": None, "BIBLE.md": constitution})
    readers = store_switch.target_readers(tmp_path, tmp_path, sha, replace=True)
    assert readers.constitution is bool(constitution)
    needs = readers.needs
    assert store_switch.defers_switch(needs) is defer
    assert needs == store_switch.switch_needs(tmp_path, sha)
    assert all((repo, commit) == (tmp_path, sha) for repo, commit, _ in reads)
    combined, ordinary = [paths for _, _, paths in reads]
    assert sorted(combined) == sorted(["BIBLE.md", "ouroboros/store_bindings.py", *ordinary]) and len(ordinary) == 4


@pytest.mark.parametrize("constitution", [None, b""], ids=["absent", "empty"])
def test_deferred_replace_requires_the_constitution_before_any_export(switch_root, monkeypatch, constitution):
    sha = "a" * 40
    reads = stub_switch_target(monkeypatch, {"BIBLE.md": constitution, "ouroboros/store.py": None})
    before = state(switch_root)
    intent(switch_root, sha, door="update_replace")
    monkeypatch.setattr(store_switch, "_preflight", lambda *_: pytest.fail("reached exporter preflight"))
    outcome = store_switch.run_switch_seam(switch_root, repo_dir=switch_root, owner=lambda _: pytest.fail("checkout"))
    assert (outcome["status"], outcome["reason"]) == ("refused", "missing_constitution")
    assert "BIBLE.md" in outcome["message"] and state(switch_root) == before
    [(_, _, paths)] = reads
    assert {"BIBLE.md", "ouroboros/store.py", "ouroboros/store_bindings.py"} <= set(paths)
    assert not receipt(switch_root)["steps"]


def test_only_a_new_reset_needs_another_target_read_after_the_stop(monkeypatch, tmp_path):
    from ouroboros import launch_roots

    sha = "a" * 40
    reset = "supervisor/state_initialization.py"
    reads = stub_switch_target(monkeypatch, {reset: None})
    initial = store_switch.target_readers(tmp_path, tmp_path, sha)
    assert initial.reset_refusal is None and initial.legacy_reader is None
    [(_, _, first)] = reads
    assert reset not in first and "ouroboros/delegate_restart_records.py" not in first
    monkeypatch.setattr(launch_roots, "read_witness", lambda *_: (launch_roots.RESETTING, {}))
    with pytest.raises(store_switch.TargetReadError):
        store_switch.target_readers(tmp_path, tmp_path, "b" * 40, initial)
    checked = store_switch.target_readers(tmp_path, tmp_path, sha, initial)
    assert checked.reset_refusal and checked.needs == initial.needs
    assert store_switch.target_readers(tmp_path, tmp_path, sha, checked) == checked
    for state in ("unreadable", "invalid"):
        monkeypatch.setattr(launch_roots, "read_witness", lambda *_: (state, {}))
        with pytest.raises(store_switch.ResetRecordError, match="pending Reset"):
            store_switch.target_readers(tmp_path, tmp_path, sha, checked)
    monkeypatch.setattr(launch_roots, "read_witness", lambda *_: ("ok", {}))
    assert store_switch.target_readers(tmp_path, tmp_path, sha, checked) == initial
    assert reads == [(tmp_path, sha, first), (tmp_path, sha, (reset,))]


def test_reset_record_lost_after_qualification_refuses_before_export(switch_root, monkeypatch):
    from ouroboros import launch_roots
    from supervisor import message_bus

    sha = "a" * 40
    stub_switch_target(monkeypatch, {"ouroboros/store.py": None})
    before = state(switch_root)
    initial = store_switch.target_readers(switch_root, switch_root, sha)
    monkeypatch.setattr(launch_roots, "read_witness", lambda *_: ("unreadable", {}))
    refused = store_switch.switch_or_reset(switch_root, switch_root, target_sha=sha, target_ref="old",
                                          reason="test", door="ui_rollback", readers=initial,
                                          reset=lambda: pytest.fail("unexpected checkout"))
    assert not refused.ok and "pending Reset" in refused.message and "switch target" not in refused.message
    assert state(switch_root) == before

    intent(switch_root, sha)
    monkeypatch.setattr(store_switch, "_preflight", lambda *a, **kw: pytest.fail("reached exporter preflight"))
    report = store_switch.run_switch_seam(switch_root, repo_dir=switch_root, owner=lambda _: pytest.fail("checkout"))
    assert (report["status"], report["reason"]) == ("refused", "reset_record_unreadable")
    assert state(switch_root) == before and not receipt(switch_root)["steps"]
    sent = []
    monkeypatch.setattr(message_bus, "send_with_budget", lambda chat, text, **kw: sent.append((text, kw)))
    store_switch.report_outcomes(switch_root, 7)
    [(text, kw)] = sent
    assert "Reset" in text and "step" not in kw["progress_meta"]["notice"]


def test_a_door_writes_the_wake_transitions_back_only_for_a_target_without_their_reader(target_repo, tmp_path,
                                                                                      monkeypatch):
    """A door that resets now to a tree without the reader of the wake transition chain first writes the accepted
    chain back in the form that tree reads; the export's failure is logged and the reset still runs. A tree with the
    reader gets no export. The missing reader is never one of the needs (``switch_needs`` above): the safe-restart
    fallback refuses a recovery point on any need (``tests/test_recovery_point.py``)."""
    from ouroboros import consciousness_transitions

    repo, _old, new = target_repo
    root, calls, resets = tmp_path / "data", [], []
    assert store_switch.lacks_wake_chain_reader(repo, new) is True

    def export(drive):
        calls.append(drive)
        raise OSError("chain unreadable")

    def reset():
        resets.append(True)
        return True, "reset done"

    monkeypatch.setattr(consciousness_transitions, "export_for_older_body", export)
    assert store_switch.switch_or_reset(root, repo, target_sha=new, target_ref="v-new", reason="test",
                                        door="ui_rollback", reset=reset) == (True, "reset done", False)
    assert calls == [root] and resets == [True]
    (repo / "ouroboros" / "consciousness_transitions.py").write_text("# the chain reader\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "chain reader")
    reader = git(repo, "rev-parse", "HEAD")
    assert store_switch.lacks_wake_chain_reader(repo, reader) is False
    assert store_switch.switch_or_reset(root, repo, target_sha=reader, target_ref="v-reader", reason="test",
                                        door="ui_rollback", reset=reset) == (True, "reset done", False)
    assert calls == [root] and resets == [True, True]
    # The marker exists but its object cannot be read. The optional probe authorizes no write.
    oid = git(repo, "rev-parse", f"{reader}:ouroboros/consciousness_transitions.py")
    (repo / ".git" / "objects" / oid[:2] / oid[2:]).rename(tmp_path / "missing-wake-blob")
    assert store_switch.lacks_wake_chain_reader(repo, reader) is None
    assert store_switch.switch_or_reset(root, repo, target_sha=reader, target_ref="v-reader", reason="test",
                                        door="ui_rollback", reset=reset) == (True, "reset done", False)
    assert calls == [root] and len(resets) == 3


def test_unreadable_bindings_refuse_even_a_deferred_target_before_any_export(switch_root, target_repo, monkeypatch):
    repo, old, new = target_repo
    git(repo, "checkout", "-q", "--detach", old)
    directory = repo / "ouroboros" / "store_bindings.py"
    directory.mkdir()
    (directory / "data").write_bytes(b"not a reader")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "a directory at the reader path")
    target = git(repo, "rev-parse", "HEAD")
    before = state(switch_root)
    qualified = store_switch.target_readers(switch_root, repo, new)

    def unexpected(*_args, **_kwargs):
        pytest.fail("an unqualified reader reached an export or checkout")

    monkeypatch.setattr(store_switch, "export_sources_for_older_body", unexpected)
    monkeypatch.setattr(store_switch, "_export_wake_transitions", unexpected)
    monkeypatch.setattr(store_switch, "_preflight", unexpected)
    for readers in (None, qualified):  # an answer about a different commit must never authorize this switch
        result = store_switch.switch_or_reset(switch_root, repo, target_sha=target, target_ref="previous", reason="test",
                                              door="ui_rollback", reset=unexpected, readers=readers)
        assert isinstance(result, store_switch.UnappliedSwitch) and not result[0] and not result[2]
        assert state(switch_root) == before
    intent(switch_root, target)
    refused = store_switch.run_switch_seam(switch_root, repo_dir=repo, owner=unexpected)
    assert (refused["status"], refused["reason"]) == ("refused", "target_unreadable")
    assert state(switch_root) == before and not receipt(switch_root)["steps"]


def test_failed_head_lookup_uses_selected_local_git_and_keeps_restart_available(
        target_repo, switch_root, monkeypatch, caplog):
    from ouroboros.git_selection import SELECTED_GIT_ENV
    from ouroboros.tools import shell_process

    repo, _, _ = target_repo
    monkeypatch.setenv(SELECTED_GIT_ENV, "selected-git")
    calls = []

    def failed(_popen, cmd, *, env, cwd, **kwargs):
        assert cmd[0] == "selected-git" and cmd[-1] == "HEAD^{commit}"
        assert env["GIT_NO_LAZY_FETCH"] == "1" and env["GIT_ALLOW_PROTOCOL"] == ""
        calls.append(pathlib.Path(cwd))
        raise OSError("cannot start Git")

    monkeypatch.setattr(shell_process, "contained_popen", failed)
    assert store_switch.rev_parse(repo, "HEAD") == ""
    assert store_switch.restart_preflight(switch_root, repo) == ""
    assert calls == [repo, repo]
    assert "Could not verify readers" in caplog.text
    assert store_switch.no_switch_intent(switch_root)


def test_head_must_belong_to_the_requested_checkout(target_repo, monkeypatch):
    repo, _, new = target_repo
    assert store_switch.rev_parse(repo, "HEAD") == new
    assert store_switch.rev_parse(repo / "ouroboros", "HEAD") == ""
    monkeypatch.setenv("GIT_DIR", str(repo / ".git"))
    assert store_switch.rev_parse(repo, "HEAD") == ""


def test_every_door_calls_its_own_owner_bound_to_the_intent(target_repo, monkeypatch):
    """Each door's adapter calls the owner the door calls today, with the intent's target and
    reason; the update doors refuse, without calling it, when the managed update record
    they would act on names another commit."""
    import supervisor.git_ops as git_ops
    import supervisor.update_merge as update_merge
    import supervisor.update_recovery as update_recovery

    repo, old, new = target_repo
    calls: list = []
    records = {"update_intent": {"target_sha": old}, "tx": {"pre_update_sha": old}}

    def fake(name):
        def call(*args, **kwargs):
            calls.append((name, args, kwargs))
            git(repo, "checkout", "-q", "--detach", old)
            return True, name
        return call

    monkeypatch.setattr(update_recovery, "rollback_to_version", fake("rollback_to_version"))
    monkeypatch.setattr(update_merge, "rollback_managed_update", fake("rollback_managed_update"))
    monkeypatch.setattr(git_ops, "checkout_and_reset", fake("checkout_and_reset"))
    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("valid", records["tx"]))
    monkeypatch.setattr(git_ops, "_read_update_intent", lambda: records["update_intent"])
    expected = {
        "ui_rollback": ("rollback_to_version", (old,), {"reason": "because"}),
        "vcs_rollback": ("rollback_to_version", (old,), {"reason": "because"}),
        "boot_smoke_rollback": ("rollback_managed_update", ("because",), {"reopen_writer_admission": False}),
        "update_replace": ("checkout_and_reset", (git_ops.BRANCH_DEV,),
                           {"reason": "ui_update_apply", "unsynced_policy": "rescue_and_reset"}),
    }
    for door in store_switch.DOORS:
        git(repo, "checkout", "-q", "--detach", new)
        calls.clear()
        recorded = {"target_sha": old, "target_ref": "v7.6.0", "reason": "because", "door": door}
        assert store_switch.switching_owner(door)(recorded) == (True, expected[door][0])
        assert calls == [expected[door]] and git(repo, "rev-parse", "HEAD") == old
    # the update doors are bound to the record they act on: another target refuses, nothing is called
    records["update_intent"], records["tx"] = {"target_sha": new}, {"pre_update_sha": new}
    for door in ("update_replace", "boot_smoke_rollback"):
        git(repo, "checkout", "-q", "--detach", new)
        calls.clear()
        ok, message = store_switch.switching_owner(door)({"target_sha": old, "reason": "because", "door": door})
        assert ok is False and new[:12] in message and old[:12] in message and calls == []
        assert git(repo, "rev-parse", "HEAD") == new
    with pytest.raises(ValueError):
        store_switch.switching_owner("window")


def test_the_seam_reports_an_owner_that_returns_without_moving_head(switch_root, target_repo):
    root, (repo, old, new) = switch_root, target_repo
    intent(root, old)
    report = store_switch.run_switch_seam(root, repo_dir=repo, owner=lambda recorded: (True, "said so"))
    assert report["status"] == "switch_failed" and new[:12] in report["message"] and old[:12] in report["message"]
    assert receipt(root)["switched"] == {**receipt(root)["switched"], "ok": False, "head": new}
    assert git(repo, "rev-parse", "HEAD") == new
    # the failure is reported where it happened (receipt, progress); the current code boots on the complete export
    assert json.loads((root / store_switch.PROGRESS_REL).read_text(encoding="utf-8"))["phase"] == "switch_failed"
    assert store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo)) == {"status": "nothing_pending"}
    assert ensure_current_store(root)["status"] == "completed" and store.probe(root)[0] == "present"


# ---- the seam -----------------------------------------------------------------------------

def test_the_seam_exports_consumes_the_intent_retires_the_store_and_only_then_switches(switch_root, target_repo,
                                                                                      monkeypatch):
    from ouroboros import consciousness_transitions

    root, (repo, old, _new) = switch_root, target_repo
    expected = snapshot(root)
    intent(root, old)
    seen = {}
    # The wake transitions' export is best effort: its failure is its step's record, never the switch's.
    monkeypatch.setattr(consciousness_transitions, "export_for_older_body",
                        lambda _root: (_ for _ in ()).throw(OSError("chain unreadable")))

    def owner(recorded):
        seen.update(state(root), receipt=receipt(root))
        git(repo, "checkout", "-q", "--detach", recorded["target_sha"])
        return True, "rolled back"

    report = store_switch.run_switch_seam(root, repo_dir=repo, owner=owner)
    assert report["status"] == "switched" and report["exit"] == 42
    # at the owner call: intent consumed, export completed, both stores retired, journal written
    assert seen["intent"] is False and seen["facts_store"] == "absent" and seen["money_store"] is False
    assert seen["journal"] is True and seen["receipt"]["export"]["status"] == "completed"
    assert seen["receipt"]["steps"]["money"]["status"] == "completed"
    assert seen["receipt"]["steps"]["handles"] == {"status": "no_packs", "handles": 0, "bytes": 0, "packs": 0}
    assert seen["receipt"]["steps"]["dialogue"] == {}, "the export step ran; this fixture root holds no dialogue store"
    assert seen["receipt"]["steps"]["threads"] == {}, "so did the expansion of rows held by reference"
    assert seen["receipt"]["steps"]["wake_transitions"] == {"status": "failed", "error": "OSError: chain unreadable"}
    assert len(seen["retired_facts"]) == 1 and len(seen["retired_money"]) == 1
    assert snapshot(root) == expected  # the files the old body reads are the ones the store imported
    assert receipt(root)["switched"]["ok"] is True
    phases = [row["phase"] for row in rows(root / "logs" / "supervisor.jsonl", "storage_switch")]
    assert phases == ["preflight", "exporting", "money", "handles", "threads", "dialogue", "wake_transitions",
                      "bindings", "switching", "switched"]  # the target lacks the bindings reader too
    assert json.loads((root / store_switch.PROGRESS_REL).read_text(encoding="utf-8"))["phase"] == "switched"
    assert store_switch.resume_pending_switch(root, repo_dir=repo) == {"status": "nothing_pending"}
    # the child drive's store and its own child's were retired with the canonical one
    for drive in drives_of(root):
        assert store.probe(drive)[0] == "absent" and list((drive / "state").glob("current.sqlite.exported-*"))
    assert sorted(receipt(root)["retired"]) == sorted(str(d) for d in (root, *drives_of(root)))


def test_switch_materializes_framed_checkpoint_before_entering_old_tree(switch_root, target_repo, monkeypatch):
    from ouroboros import evidence_packs
    from ouroboros.artifacts import store_actor_source_bytes
    from tests import _legacy_packs as legacy
    from tests.test_evidence_packs import _handle_path, _loose, _task

    root, (repo, old, new) = switch_root, target_repo
    task, prefix, tail = "rollback-framed", b"p" * 1024, b"checkpoint for the old reader"
    refs, first = _task(root, task, blobs=1, payloads=[b"blob"], handle=prefix)
    second = store_actor_source_bytes(root, task, category="context_checkpoints", source_id="z-checkpoint",
                                      data=tail, extension="md")
    monkeypatch.setattr(evidence_packs, "XZ_FRAME_BYTES", 512)
    assert legacy.pack_settled(root)["packed"] == 1
    sidecar_path = evidence_packs.packs_dir(root) / f"{task}.members.json"
    sidecar = evidence_packs.read_sidecar(sidecar_path)
    assert sidecar["xz_frames"][1][0] == len(prefix)
    assert [m["path"] for m in sidecar["members"][:2]] == [first["path"], second["path"]]
    paths = [_handle_path(root, task, ref) for ref in (first, second)]
    assert all(not path.exists() for path in paths) and not _loose(refs[0])
    assert store_switch.switch_needs(repo, old)["handles"]
    intent(root, old)

    def owner(recorded):
        assert git(repo, "rev-parse", "HEAD") == new
        assert [path.read_bytes() for path in paths] == [prefix, tail]
        assert not _loose(refs[0])
        return Owner(repo)(recorded)

    report = store_switch.run_switch_seam(root, repo_dir=repo, owner=owner)
    assert report["status"] == "switched" and git(repo, "rev-parse", "HEAD") == old
    assert receipt(root)["steps"]["handles"]["handles"] == 2


def test_a_target_with_the_store_switches_without_an_export(switch_root, target_repo):
    root, (repo, _old, new) = switch_root, target_repo
    intent(root, new)
    owner = Owner(repo)
    report = store_switch.run_switch_seam(root, repo_dir=repo, owner=owner)
    assert report["status"] == "switched" and len(owner.calls) == 1
    assert state(root) == {"intent": False, "facts_store": "present", "money_store": True, "journal": True,
                           "retired_facts": [], "retired_money": []}
    assert meta(root, "phase") == store.PUBLISHED
    assert receipt(root)["steps"].get("handles") == {"status": "no_packs", "handles": 0, "bytes": 0, "packs": 0}


def test_an_unconfirmed_stop_refuses_before_anything_moves(switch_root, target_repo):
    root, (repo, old, _new) = switch_root, target_repo
    intent(root, old)
    before = state(root)
    owner = Owner(repo)
    report = store_switch.run_switch_seam(root, repo_dir=repo, owner=owner, blockers=["worker:4242"])
    assert report["status"] == "refused" and report["reason"] == "quiescence_unconfirmed" and not owner.calls
    assert state(root) == {**before, "intent": False}
    assert meta(root, "phase") == store.PUBLISHED
    assert list((root / "state").glob("switch_intent.refused-*.json"))
    refused = [row for row in rows(root / "logs" / "supervisor.jsonl", "storage_switch") if row["phase"] == "refused"]
    assert refused[0]["reason"] == "quiescence_unconfirmed" and refused[0]["blockers"] == ["worker:4242"]
    # the quiet direction: no blockers, the same intent re-recorded, the switch runs
    intent(root, old)
    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=owner)["status"] == "switched"


def test_preflight_refusals_move_nothing_and_repeat_honestly(switch_root, target_repo, monkeypatch):
    from collections import namedtuple

    root, (repo, old, _new) = switch_root, target_repo
    before = state(root)
    # the space the export needs: the money store file (the journal's bound) + the LARGEST single result file (one
    # atomic temp file at a time), no corpus multiple; no handles term (a full disk in their restore raises OSError)
    roots, largest = [root, *drives_of(root)], 0
    for drive in roots:
        with store.open_store(drive, write=False) as txn:
            largest = max([largest, *(len(store.document_text(txn.load(t)).encode("utf-8")) for t in txn.task_ids())])
    required = largest + (root / usage_store.STORE_REL).stat().st_size
    usage = namedtuple("usage", "total used free")
    needs, blank = {"facts": True, "money": True, "handles": True}, {"steps": {}}
    with monkeypatch.context() as patched:
        patched.setattr(shutil, "disk_usage", lambda path: usage(required, 0, required))
        assert store_switch._preflight(root, needs, blank, roots) == ""  # exactly the bytes needed are enough
        patched.setattr(shutil, "disk_usage", lambda path: usage(required, 0, required - 1))
        assert str(required) in store_switch._preflight(root, needs, blank, roots)
        intent(root, old)
        report = store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))
    assert report["status"] == "refused" and "free space" in report["reason"]
    # the money exporter's own refusal: a journal that changed after the import
    with (root / LEDGER_REL).open("ab") as handle:
        handle.write(b'{"appended": "by an older body"}\n')
    for _ in range(2):  # a repeated refusal leaves both authorities exactly as they were
        intent(root, old)
        report = store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))
        assert report["status"] == "refused" and "changed after the import" in report["reason"]
        assert state(root) == {**before, "intent": False} and meta(root, "phase") == store.PUBLISHED


# ---- the money step around every crash point --------------------------------------------

def test_a_crash_before_the_journal_is_written_resumes_cleanly(switch_root, target_repo, monkeypatch):
    from ouroboros import usage_journal

    root, (repo, old, _new) = switch_root, target_repo
    intent(root, old)
    real = usage_journal.write_journal
    monkeypatch.setattr(usage_journal, "write_journal", lambda *a, **k: (_ for _ in ()).throw(OSError("disk went away")))
    report = store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))
    assert report["status"] == "failed" and report["attempt"] == 1
    assert state(root)["money_store"] is True and (root / store_switch.INTENT_REL).exists()
    assert meta(root, "phase") == store.EXPORTING and receipt(root)["steps"]["money"]["status"] == "started"
    monkeypatch.setattr(usage_journal, "write_journal", real)
    owner = Owner(repo)
    report = store_switch.resume_pending_switch(root, repo_dir=repo, owner=owner)
    assert report["status"] == "switched" and len(owner.calls) == 1
    assert state(root)["money_store"] is False and state(root)["journal"] is True


def test_a_crash_after_the_journal_before_the_store_rename_recognises_its_own_journal(switch_root, target_repo, monkeypatch):
    root, (repo, old, _new) = switch_root, target_repo
    intent(root, old)
    real_replace = os.replace

    def refuse_store_rename(src, dst, *args, **kwargs):
        if "usage.sqlite.exported-" in str(dst):
            raise OSError("the rename never happened")
        return real_replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, "replace", refuse_store_rename)
    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "failed"
    assert state(root)["money_store"] is True and state(root)["journal"] is True  # our own journal, store still here
    monkeypatch.setattr(os, "replace", real_replace)
    report = store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo))
    assert report["status"] == "switched"
    assert state(root)["money_store"] is False and len(state(root)["retired_money"]) == 1
    assert receipt(root)["steps"]["money"]["journal"]["size"] == (root / LEDGER_REL).stat().st_size


def test_a_crash_after_the_store_rename_before_the_receipt_completes_from_the_facts(switch_root, target_repo):
    root, (repo, old, _new) = switch_root, target_repo
    intent(root, old)
    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "switched"
    # the receipt the crash never wrote: money started, export open, intent still recorded
    kept = receipt(root)
    kept["steps"]["money"] = {"status": "started"}
    kept["export"] = {}
    kept.pop("switched")
    atomic_write_json(root / store_switch.RECEIPT_REL, kept)
    atomic_write_json(root / store_switch.INTENT_REL, kept["intent"])
    owner = Owner(repo)
    report = store_switch.run_switch_seam(root, repo_dir=repo, owner=owner)
    assert report["status"] == "switched" and len(owner.calls) == 1
    money = receipt(root)["steps"]["money"]
    assert money["status"] == "completed" and money["store_retired_as"].startswith("usage.sqlite.exported-")


@pytest.mark.parametrize("failure", ["blocked", "bindings_unreadable"])
def test_abandonment_after_a_partial_export_restores_both_authorities(switch_root, target_repo, monkeypatch, failure):
    root, (repo, old, _new) = switch_root, target_repo
    before, journal_before = state(root), (root / LEDGER_REL).read_bytes()  # captured BEFORE the export
    (root / "state" / "state.json").write_text(json.dumps({"usage_ledger_high_water_seq": [0, 40]}), encoding="utf-8")
    intent(root, old)

    def handles_fail(_root):
        raise OSError("the handle restore died")

    report = store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo), restore_handles=handles_fail)
    assert report["status"] == "failed"
    assert state(root)["money_store"] is False and meta(root, "phase") == store.EXPORTING  # money exported, facts open
    assert (root / LEDGER_REL).read_bytes() != journal_before  # the export's own journal is in place
    assert json.loads((root / "state" / "state.json").read_text(encoding="utf-8"))["usage_ledger_high_water_seq"] != [0, 40]

    def unreadable(_repo, sha, paths):
        assert sha == old and "ouroboros/store_bindings.py" in paths
        raise store_switch.TargetReadError("bindings object missing on retry")

    with monkeypatch.context() as retry:
        if failure == "bindings_unreadable":
            retry.setattr(store_switch, "read_target_files", unreadable)
            retry.setattr(store_switch, "_preflight", lambda *_: pytest.fail("export started before qualification"))
        report = store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo),
                                                    blockers=["packer:7"] if failure == "blocked" else [])
    if failure == "bindings_unreadable":
        assert report["reason"] == "target_unreadable" and "bindings object missing" in report["message"]
    assert report["status"] == "refused"
    assert report["restored"]["money"] == {"store": "restored", "journal": "restored", "state_marker": "restored",
                                           "mark": "cleared"}
    assert state(root) == {**before, "intent": False}
    assert meta(root, "phase") == store.PUBLISHED
    assert (root / LEDGER_REL).read_bytes() == journal_before  # the import-kept journal, byte for byte
    assert not list((root / "state").glob("usage_attempts.jsonl.pre-export-*"))
    assert json.loads((root / "state" / "state.json").read_text(encoding="utf-8"))["usage_ledger_high_water_seq"] == [0, 40]
    with usage_store.read(root) as txn:  # the republished money store serves again, and takes writes
        assert len(txn.attempts()) == 2 and txn.meta("export") is None
    with usage_store.hold(root) as txn:
        assert txn.writable
    assert store.update_task(root, "done1", lambda current: {**current, "after": "abandonment"})["after"] == "abandonment"
    assert receipt(root)["abandonment"]["status"] == "completed"
    intent(root, old)  # a new switch works after the abandonment
    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "switched"


def test_abandonment_after_a_partial_facts_export_keeps_the_db_only_rows(switch_root, target_repo, monkeypatch):
    """The store's own partial writes are recognised by the manifest at abandonment; the next
    boot sees nothing out of band and keeps every row, a DB-only owner-held set row included."""
    from ouroboros import store_import

    root, (repo, old, _new) = switch_root, target_repo
    # the DB era: two rows changed in the store (their files are stale) and one DB-only custody row
    for task_id in ("done1", "root1"):
        store.update_task(root, task_id, lambda current: {**current, "db_era": True})
    with store.open_store(root, write=True) as txn:
        txn.replace_set("custody_open", {**txn.set_rows("custody_open"), "run:r9": {"task_id": "root1", "custody": "{}"}})
        assert len(txn.set_rows("custody_open")) == 3
    intent(root, old)
    real, calls = store_import.write_text_atomic, []

    def dies_on_the_second_file(path, text, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk went away")
        return real(path, text, **kwargs)

    monkeypatch.setattr(store_import, "write_text_atomic", dies_on_the_second_file)
    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "failed"
    monkeypatch.setattr(store_import, "write_text_atomic", real)
    assert [p.name for p in calls] == ["done1.json", "root1.json"] and meta(root, "phase") == store.EXPORTING
    report = store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo), blockers=["worker:1"])
    assert report["status"] == "refused" and report["restored"]["facts"] == [str(d) for d in (root, *drives_of(root))]
    boot = ensure_current_store(root)
    with store.open_store(root, write=False) as txn:
        assert len(txn.set_rows("custody_open")) == 3 and "run:r9" in txn.set_rows("custody_open")  # 3 stays 3
        assert txn.load("done1")["db_era"] is True and txn.load("root1")["db_era"] is True
    assert boot["status"] == "unchanged"  # the own write of done1.json is not an old body's change
    assert "db_era" not in task_result_path(root, "root1").read_text(encoding="utf-8")  # the stale file stays stale
    # adopted: done1 (written) and child1 (already identical); root1's stale file matches nothing
    assert meta(root, "export") == {**meta(root, "export"), "status": "abandoned", "adopted": 2, "planned": 3}
    assert store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo)) == {"status": "nothing_pending"}


def retired_attempt_ids(root: pathlib.Path) -> list:
    """The attempt ids inside the retired money store, read with plain sqlite."""
    retired = sorted((root / "state").glob("usage.sqlite.exported-*"))[-1]
    with sqlite3.connect(retired) as conn:
        return sorted(r[0] for r in conn.execute("SELECT attempt_id FROM attempts WHERE kind != 'usage_baseline_group'"))


def test_a_money_write_during_the_export_window_is_refused_typed(switch_root, target_repo, monkeypatch):
    """From the export mark's commit until the store is retired no money write lands: a writer
    arriving while the journal is being written gets ``UsageExportInProgress`` inside its own
    transaction; the journal and the retired store hold the same attempts."""
    from ouroboros import usage_journal
    from ouroboros.usage_ledger import UsageExportInProgress

    root, (repo, old, _new) = switch_root, target_repo
    intent(root, old)
    real, refused = usage_journal.write_journal, []

    def late_writer_then_write(target, rows):
        with pytest.raises(UsageExportInProgress):
            with usage_store.hold(root) as txn:  # the late writer: refused before it can touch a row
                txn.conn.execute("DELETE FROM attempts")
        with usage_store.read(root) as txn:  # a reader is not refused
            refused.append(len(txn.attempts()))
        return real(target, rows)

    monkeypatch.setattr(usage_journal, "write_journal", late_writer_then_write)
    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "switched"
    assert refused == [2]  # the late writer's DELETE never committed
    journal_ids = sorted({str(row.get("attempt_id") or "") for row in usage_journal.read_journal_records(root)[0]
                          if row.get("kind") not in {"usage_baseline", "usage_baseline_group"}} - {""})
    assert journal_ids == retired_attempt_ids(root) and len(journal_ids) == 2


def test_a_crash_right_after_the_money_store_rename_is_completed_on_resume(switch_root, target_repo, monkeypatch):
    root, (repo, old, _new) = switch_root, target_repo
    intent(root, old)
    real_replace = os.replace

    def die_after_the_rename(src, dst, *args, **kwargs):
        real_replace(src, dst, *args, **kwargs)
        if "usage.sqlite.exported-" in str(dst):
            raise KeyboardInterrupt("died right after renaming the money store aside")

    monkeypatch.setattr(os, "replace", die_after_the_rename)
    with pytest.raises(KeyboardInterrupt):
        store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))
    monkeypatch.setattr(os, "replace", real_replace)
    assert state(root)["money_store"] is False and state(root)["journal"] is True
    assert receipt(root)["steps"]["money"]["status"] == "started"  # the receipt never saw the completion
    owner = Owner(repo)
    report = store_switch.resume_pending_switch(root, repo_dir=repo, owner=owner)
    assert report["status"] == "switched" and len(owner.calls) == 1
    money = receipt(root)["steps"]["money"]
    assert money["status"] == "completed" and len(state(root)["retired_money"]) == 1
    assert money["journal"]["sha256"] == hashlib.sha256((root / LEDGER_REL).read_bytes()).hexdigest()
    assert money["pre_export_as"] and (root / "state" / money["pre_export_as"]).exists()


def partial_journal_write(root):
    """A ``write_journal`` that dies in the middle: the mark is committed, the kept journal is
    aside, a partial own journal is on disk, the store is NOT renamed."""
    from ouroboros import usage_journal

    def write(target, rows):
        (root / LEDGER_REL).write_bytes(usage_journal.journal_bytes(rows)[:40])
        raise OSError("disk died in the middle of the journal")

    return write


def test_a_crash_before_the_money_store_rename_is_completed_on_resume(switch_root, target_repo, monkeypatch):
    """A partial own journal (neither the import's digest nor the mark's) is recognised by the
    mark's set-aside record, rewritten whole, and the retry completes both authorities."""
    from ouroboros import usage_journal

    root, (repo, old, _new) = switch_root, target_repo
    journal_before = (root / LEDGER_REL).read_bytes()
    intent(root, old)
    with monkeypatch.context() as patched:
        patched.setattr(usage_journal, "write_journal", partial_journal_write(root))
        assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "failed"
    pre_export = list((root / "state").glob("usage_attempts.jsonl.pre-export-*"))
    assert state(root)["money_store"] is True and len(pre_export) == 1 and pre_export[0].read_bytes() == journal_before
    assert len((root / LEDGER_REL).read_bytes()) == 40  # the partial own journal
    with usage_store.read(root) as txn:
        mark = txn.meta("export")
    assert mark["status"] == "writing" and mark["pre_export_as"] == pre_export[0].name
    owner = Owner(repo)
    report = store_switch.resume_pending_switch(root, repo_dir=repo, owner=owner)
    assert report["status"] == "switched" and len(owner.calls) == 1
    money = receipt(root)["steps"]["money"]
    assert money["status"] == "completed" and state(root)["money_store"] is False and len(state(root)["retired_money"]) == 1
    assert money["journal"]["sha256"] == hashlib.sha256((root / LEDGER_REL).read_bytes()).hexdigest() == mark["journal"]["sha256"]
    assert pre_export[0].read_bytes() == journal_before  # the import-kept journal was never overwritten by the partial
    journal_ids = sorted({str(row.get("attempt_id") or "") for row in usage_journal.read_journal_records(root)[0]
                          if row.get("kind") not in {"usage_baseline", "usage_baseline_group"}} - {""})
    assert journal_ids == retired_attempt_ids(root) and len(journal_ids) == 2


def test_a_crash_before_the_money_store_rename_is_abandoned_cleanly(switch_root, target_repo, monkeypatch):
    from ouroboros import usage_journal

    root, (repo, old, _new) = switch_root, target_repo
    before, journal_before = state(root), (root / LEDGER_REL).read_bytes()
    intent(root, old)
    with monkeypatch.context() as patched:
        patched.setattr(usage_journal, "write_journal", partial_journal_write(root))
        assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "failed"
    report = store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo), blockers=["packer:7"])
    assert report["status"] == "refused" and report["restored"]["money"] == {"journal": "restored", "mark": "cleared"}
    assert state(root) == {**before, "intent": False}
    assert (root / LEDGER_REL).read_bytes() == journal_before and not list((root / "state").glob("usage_attempts.jsonl.pre-export-*"))
    with usage_store.hold(root) as txn:
        assert txn.writable and txn.meta("export") is None and len(txn.attempts()) == 2
    intent(root, old)
    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "switched"


def test_a_crash_inside_the_abandonment_after_the_journal_step_resumes_it(switch_root, target_repo, monkeypatch):
    root, (repo, old, _new) = switch_root, target_repo
    journal_before = (root / LEDGER_REL).read_bytes()
    intent(root, old)

    def handles_fail(_root):
        raise OSError("the handle restore died")

    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo), restore_handles=handles_fail)["status"] == "failed"
    real_replace = os.replace

    def die_after_the_journal_comes_back(src, dst, *args, **kwargs):
        real_replace(src, dst, *args, **kwargs)
        if pathlib.Path(dst) == root / LEDGER_REL:
            raise KeyboardInterrupt("died inside the abandonment, after the journal step")

    monkeypatch.setattr(os, "replace", die_after_the_journal_comes_back)
    with pytest.raises(KeyboardInterrupt):
        store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo), blockers=["packer:7"])
    monkeypatch.setattr(os, "replace", real_replace)
    # the store is back and the journal is back, but the mark still freezes the store and the intent is in place
    assert state(root)["money_store"] is True and (root / LEDGER_REL).read_bytes() == journal_before
    assert receipt(root)["abandonment"]["status"] == "started" and (root / store_switch.INTENT_REL).exists()
    with pytest.raises(usage_store.UsageExportInProgress):
        with usage_store.hold(root):
            pass
    owner = Owner(repo)
    report = store_switch.resume_pending_switch(root, repo_dir=repo, owner=owner)  # the next boot finishes it
    assert report["status"] == "refused" and report["reason"] == "abandonment_resumed" and not owner.calls
    assert report["restored"]["money"] == {"mark": "cleared"} and receipt(root)["abandonment"]["status"] == "completed"
    assert not (root / store_switch.INTENT_REL).exists() and meta(root, "phase") == store.PUBLISHED
    with usage_store.hold(root) as txn:
        assert txn.meta("export") is None and len(txn.attempts()) == 2
    intent(root, old)  # a new switch works after the abandonment
    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "switched"


def test_a_second_failure_of_the_same_intent_is_a_refusal_never_a_loop(switch_root, target_repo):
    root, (repo, old, _new) = switch_root, target_repo
    intent(root, old)

    def handles_fail(_root):
        raise OSError("still failing")

    for attempt in (1, 2):
        report = store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo), restore_handles=handles_fail)
        assert report == {"status": "failed", "error": "OSError: still failing", "attempt": attempt}
    report = store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo), restore_handles=handles_fail)
    assert report["status"] == "refused" and report["reason"] == "second_failure"
    assert not (root / store_switch.INTENT_REL).exists() and meta(root, "phase") == store.PUBLISHED
    assert state(root)["money_store"] is True and store.probe(root)[0] == "present"


# ---- retirement -----------------------------------------------------------------------------

def test_the_stamp_is_cleared_before_the_store_is_renamed_aside(switch_root, target_repo, monkeypatch):
    """A death right after the rename must leave «absent, unstamped» (the next import rebuilds
    from the complete export), never «absent beside its completed stamp» (LOST)."""
    root, (repo, old, _new) = switch_root, target_repo
    intent(root, old)
    real_replace = os.replace

    def die_after_the_rename(src, dst, *args, **kwargs):
        real_replace(src, dst, *args, **kwargs)
        if pathlib.Path(dst).parent == root / "state" and "current.sqlite.exported-" in str(dst):
            raise KeyboardInterrupt("died right after renaming the canonical store aside")

    monkeypatch.setattr(os, "replace", die_after_the_rename)
    with pytest.raises(KeyboardInterrupt):
        store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))
    monkeypatch.setattr(os, "replace", real_replace)
    assert store.probe(root)[0] == "absent" and not store.generation_stamped(root)
    with pytest.raises(store.StoreRetired):  # typed for a straggler until the next import
        store.update_task(root, "done1", lambda current: current)
    assert store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo))["status"] == "switch_not_performed"
    report = ensure_current_store(root)
    assert report["status"] == "completed" and report["results"] == 3
    assert report["drives"] == {str(drive): "completed" for drive in drives_of(root)}


def test_a_lost_drive_refuses_the_switch_instead_of_exporting_past_it(switch_root, target_repo):
    root, (repo, old, _new) = switch_root, target_repo
    drive = root / "state" / "headless_tasks" / "root1" / "data"
    release_store_handles(store.store_path(root))  # the fixture's own reads keep it open (Windows)
    store.store_path(root).unlink()  # the canonical store lost beside its completed stamp
    intent(root, old)
    owner = Owner(repo)
    report = store_switch.run_switch_seam(root, repo_dir=repo, owner=owner)
    assert report["status"] == "refused" and "lost" in report["reason"] and not owner.calls
    assert store.probe(drive)[0] == "present" and meta(drive, "phase") == store.PUBLISHED  # never exported nor retired
    assert state(root)["money_store"] is True and state(root)["journal"] is True
    assert not list((drive / "state").glob("current.sqlite.exported-*"))


# ---- the chain new -> old -> new ---------------------------------------------------------------

def test_a_death_after_the_consume_and_before_the_switch_keeps_the_new_code_and_reimports(switch_root, target_repo):
    root, (repo, old, _new) = switch_root, target_repo
    intent(root, old)

    def dies(_intent):
        raise KeyboardInterrupt("the process died between the consume and the switch")

    with pytest.raises(KeyboardInterrupt):
        store_switch.run_switch_seam(root, repo_dir=repo, owner=dies)
    assert not (root / store_switch.INTENT_REL).exists() and store.probe(root)[0] == "absent"
    # the next boot: no intent, a retired store, a complete export -> re-import, nothing lost, the owner told
    report = store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo))
    assert report["status"] == "switch_not_performed"
    assert ensure_current_store(root)["status"] == "completed"
    assert sorted(load(root, tid)["task_id"] for tid in ("root1", "child1", "done1")) == ["child1", "done1", "root1"]
    usage_store.migrate_from_journal(root)  # money re-imports its own export
    with usage_store.read(root) as txn:
        assert len(txn.attempts()) == 2
    assert store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo)) == {"status": "nothing_pending"}
    # pressing the door again runs the whole chain
    usage_store.forget(root)
    intent(root, old)
    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "switched"


def test_the_old_body_runs_and_the_new_body_rebuilds_from_the_complete_export(switch_root, target_repo):
    root, (repo, old, _new) = switch_root, target_repo
    intent(root, old)
    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "switched"
    # the old body: a new task, a deleted one, a changed one, money appended to the journal
    atomic_write_json(task_result_path(root, "by-old"), result("by-old"))
    task_result_path(root, "done1").unlink()
    atomic_write_json(task_result_path(root, "child1"), result("child1", "completed", old_body=True))
    assert not store.generation_stamped(root)
    # the new body boots: a full rebuild from the files the old body left (no reconciliation needed)
    report = ensure_current_store(root)
    assert report["status"] == "completed" and report["results"] == 3
    assert load(root, "by-old")["status"] == "completed" and load(root, "done1") is None
    assert load(root, "child1")["old_body"] is True
    assert store_switch.resume_pending_switch(root, repo_dir=repo, owner=Owner(repo)) == {"status": "nothing_pending"}


def test_a_death_inside_the_facts_export_resumes_from_the_intent(switch_root, target_repo, monkeypatch):
    from ouroboros import store_import

    root, (repo, old, _new) = switch_root, target_repo
    intent(root, old)
    real = store_import.export_facts
    calls = []

    def dies_once(drive):
        calls.append(drive)
        if len(calls) == 1:
            raise OSError("died while writing the files")
        return real(drive)

    monkeypatch.setattr(store_import, "export_facts", dies_once)
    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "failed"
    assert (root / store_switch.INTENT_REL).exists() and meta(root, "phase") == store.EXPORTING
    assert ensure_current_store(root, with_children=False)["status"] == "switch_pending"  # the importer leaves it
    owner = Owner(repo)
    assert store_switch.resume_pending_switch(root, repo_dir=repo, owner=owner)["status"] == "switched"
    assert len(owner.calls) == 1 and receipt(root)["attempts"] == 2


def test_store_roundtrip_preserves_discovery_of_managed_releases(switch_root, target_repo):
    from ouroboros import delegate_custody_current as current, maintenance_jobs, maintenance_retirement
    from ouroboros import review_thread_retention as rt
    from tests.test_managed_document_imports import _owe, ReleaseEngine
    from tests.test_review_thread_retention import _row, _publish_queue

    root, (repo, old, _new) = switch_root, target_repo
    owner = "managed-owner"
    _row(root, owner, "running", tree=owner)
    _owe(root, "k-restored", task=owner)
    _row(root, owner, "completed", tree=owner)
    intent(root, old)
    assert store_switch.run_switch_seam(root, repo_dir=repo, owner=Owner(repo))["status"] == "switched"
    assert ensure_current_store(root)["status"] == "completed"
    assert current.marks(root, owner)["managed_imports"]["k-restored"]["state"] == "ready"
    job = maintenance_jobs.job(root, maintenance_retirement.JOB) or {}
    assert maintenance_retirement.due(root, job, {}, False)
    _publish_queue(root)  # A missing queue is deliberately unknown, not proof this tree ended.
    report = rt.retire_finished_review_threads(root, engine=ReleaseEngine(), live=lambda _task: False, census=set())
    assert any(row.get("import_key") == "k-restored" and row["outcome"] == "released"
               for row in report.get("observed", [])), repr(report)
    assert not current.marks(root, owner).get("managed_imports")


# ---- task bindings: a store hand-off step for a target without their reader (store_bindings) ------------------------

def _bound_root(tmp_path: pathlib.Path) -> pathlib.Path:
    """A root whose published store holds one task binding."""
    from ouroboros import projects_registry

    root = tmp_path / "data"
    projects_registry.bind_task_to_project(root, "t1", "alpha", origin={"absent": "system"})
    return root


def test_a_door_hands_the_bindings_over_and_withdraws_its_export_when_the_switch_is_unapplied(target_repo, tmp_path,
                                                                                            monkeypatch):
    """A target without the bindings reader gets the schema-1 file before the reset; a refused hand-off leaves the
    running body's bindings readable, removes the door's own file and opens binds again; a reset that runs keeps the
    file for the older body. The missing reader is never a need (the safe-restart fallback refuses on any need)."""
    from ouroboros import projects_registry, store_bindings

    repo, _old, new = target_repo
    root = _bound_root(tmp_path)
    readers = store_switch.target_readers(root, repo, new)
    assert readers.bindings_out and "bindings" not in readers.needs
    resets = []
    with monkeypatch.context() as scoped:
        scoped.setattr(store_switch, "_hand_off_stores", lambda _root: "the store is busy")
        refused = store_switch.switch_or_reset(root, repo, target_sha=new, target_ref="v-new", reason="test",
                                               door="ui_rollback", reset=lambda: resets.append(1) or (True, "reset"))
    assert refused.ok is False and resets == [] and not store_bindings.legacy_path(root).exists()
    assert projects_registry.bind_task_to_project(root, "t2", "alpha", origin={"absent": "system"})["task_id"] == "t2"
    assert list(store_bindings.projection(root)) == ["t1", "t2"], "the running body's bindings stay readable"
    assert store_switch.switch_or_reset(root, repo, target_sha=new, target_ref="v-new", reason="test",
                                        door="ui_rollback", reset=lambda: (True, "reset done")) == (True, "reset done", False)
    handed = json.loads(store_bindings.legacy_path(root).read_text(encoding="utf-8"))
    assert list(handed["bindings"]) == ["t1", "t2"] and handed["_schema_version"] == 1


@pytest.mark.parametrize("door", ["ui_rollback", "vcs_rollback", "update_replace", "boot_smoke_rollback",
                                  "safe_restart_fallback"])
def test_every_door_refuses_a_failed_bindings_export_and_proceeds_without_bindings(target_repo, tmp_path, monkeypatch,
                                                                                   door):
    """A failed export of existing bindings is a refused store hand-off at every door, the automatic ones included
    (their message names Restore): an older body that read none would deliver into the original room. A root without
    a store has nothing to export and proceeds, creating nothing."""
    from ouroboros import store_bindings

    repo, _old, new = target_repo
    root, resets = _bound_root(tmp_path), []

    def broken(*_args, **_kwargs):
        raise OSError("no space left on device")

    with monkeypatch.context() as scoped:
        scoped.setattr(store_bindings, "export_for_older_body", broken)
        refused = store_switch.switch_or_reset(root, repo, target_sha=new, target_ref="v-new", reason="test", door=door,
                                               reset=lambda: resets.append(door) or (True, "reset"))
    assert refused.ok is False and resets == [] and "task bindings" in refused.message
    assert ("Restore" in refused.message) == (door in ("boot_smoke_rollback", "safe_restart_fallback"))
    empty = tmp_path / "empty"
    (empty / "state").mkdir(parents=True)
    assert store_switch.switch_or_reset(empty, repo, target_sha=new, target_ref="v-new", reason="test", door=door,
                                        reset=lambda: (True, "reset")) == (True, "reset", False)
    assert not store_bindings.legacy_path(empty).exists() and store.probe(empty)[0] == "absent"


def test_a_door_whose_bindings_file_cannot_be_written_refuses_and_binds_open_again(target_repo, tmp_path, monkeypatch):
    """A real write failure after the export's fence (a full disk): the door refuses, the serving body binds again; a
    rolled-back update (the pre-switch body restored inline) lifts the fence of a completed export too."""
    from ouroboros import projects_registry, store_bindings, utils

    repo, _old, new = target_repo
    root, resets, real = _bound_root(tmp_path), [], utils.write_bytes_atomic

    def full(path, data, **kwargs):
        if pathlib.Path(path).name == "project_task_bindings.json":
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(path, data, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(utils, "write_bytes_atomic", full)
        refused = store_switch.switch_or_reset(root, repo, target_sha=new, target_ref="v-new", reason="test",
                                               door="update_replace", reset=lambda: resets.append(1) or (True, "reset"))
    assert refused.ok is False and resets == [] and "No space left" in refused.message
    assert projects_registry.bind_task_to_project(root, "t2", "alpha", origin={"absent": "system"})["task_id"] == "t2"
    handoff = store_switch.HistoryHandoff()
    assert store_switch.switch_or_reset(root, repo, target_sha=new, target_ref="v-new", reason="test",
                                        door="update_replace", reset=lambda: (True, "reset"), handoff=handoff)[0]
    assert store_bindings.legacy_path(root).exists()
    handoff.resume_inline(restored=True)  # the update's smoke failed: HEAD rolled back, this body serves on
    assert not store_bindings.legacy_path(root).exists()
    assert projects_registry.bind_task_to_project(root, "t3", "alpha", origin={"absent": "system"})["task_id"] == "t3"


def test_a_failed_import_leaves_the_rollback_doors_open_with_the_older_bodys_file(target_repo, tmp_path):
    """After a failed import no bind commits, so the legacy file on disk is complete for the older body: every door
    proceeds and keeps it byte-identical."""
    from ouroboros import store_bindings

    repo, _old, new = target_repo
    root = tmp_path / "failed"
    legacy = store_bindings.legacy_path(root)
    legacy.parent.mkdir(parents=True)
    legacy.write_text("{torn", encoding="utf-8")
    store_bindings.prepare(root)  # the first write: its import fails and records it
    assert store_bindings.import_legacy(root)["state"] == "failed"
    for door in ("ui_rollback", "boot_smoke_rollback", "safe_restart_fallback"):
        assert store_switch.switch_or_reset(root, repo, target_sha=new, target_ref="v-new", reason="test", door=door,
                                            reset=lambda: (True, "reset")) == (True, "reset", False)
        assert legacy.read_text(encoding="utf-8") == "{torn"
    store_bindings.forget(root)


@pytest.mark.parametrize("standalone_bindings", [False, True])
def test_the_seam_exports_the_bindings_before_the_store_retires_and_the_return_merges_them(
        switch_root, target_repo, standalone_bindings):
    """A storeless target: the seam writes the bindings file (a receipt step) before the store is retired; the older
    body extends it; the next boot of this body imports the facts and merges the file, which it then archives."""
    from ouroboros import projects_registry, store_bindings, store_import

    repo, old, _new = target_repo
    projects_registry.bind_task_to_project(switch_root, "t1", "alpha", origin={"absent": "system"})
    if standalone_bindings:
        git(repo, "checkout", "-q", "--detach", old)
        (repo / "ouroboros" / "store_bindings.py").write_bytes(b"# file reader only\n")
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "bindings module without a database reader")
        old = git(repo, "rev-parse", "HEAD")
        assert store_switch.restart_preflight(switch_root, repo) == ""
        assert store_bindings.completed_export(switch_root)["rows"] == 1
        store_bindings.abandon_export(switch_root)
    intent(switch_root, old)
    outcome = store_switch.run_switch_seam(switch_root, repo_dir=repo, owner=Owner(repo))
    assert outcome["status"] == "switched", outcome
    step = receipt(switch_root)["steps"]["bindings"]
    assert step["status"] == "completed" and step["rows"] == 1 and state(switch_root)["retired_facts"]
    legacy = store_bindings.legacy_path(switch_root)
    data = json.loads(legacy.read_text(encoding="utf-8"))
    data["bindings"]["older"] = {"task_id": "older", "project_id": "alpha", "project_chat_id": data["bindings"]["t1"][
        "project_chat_id"], "bound_at": "2026-12-01T00:00:00Z", "origin_absent": "system"}
    legacy.write_text(json.dumps(data), encoding="utf-8")  # the older body bound one more task
    store_bindings.forget(switch_root)
    store_import.ensure_current_store(switch_root)  # the return: the facts come back from the export
    merged = store_bindings.import_legacy(switch_root)
    assert merged["state"] == "done" and merged["inserted"] == 2 and step["sha256"] in merged["merged_exports"]
    assert list(store_bindings.projection(switch_root)) == ["t1", "older"] and not legacy.exists()


def test_a_seam_refused_after_its_bindings_step_owes_no_return_at_the_next_boot(switch_root, target_repo, monkeypatch):
    """The seam exported the bindings, then its store hand-off was refused: the abandonment withdraws the file and
    marks the step, so the next ordinary boot imports nothing owed and the map reads (a switch that completed still
    owes its return: the test below)."""
    from ouroboros import projects_registry, store_bindings

    repo, old, _new = target_repo
    projects_registry.bind_task_to_project(switch_root, "t1", "alpha", origin={"absent": "system"})
    intent(switch_root, old)
    monkeypatch.setattr(store_switch, "_hand_off_stores", lambda _root: "OperationalError: database is locked")
    assert store_switch.run_switch_seam(switch_root, repo_dir=repo, owner=Owner(repo))["status"] != "switched"
    assert receipt(switch_root)["steps"]["bindings"]["status"] == "abandoned"
    assert not store_bindings.legacy_path(switch_root).exists()
    store_bindings.forget(switch_root)
    assert store_bindings.import_legacy(switch_root)["state"] in ("none", "done")
    assert list(store_bindings.projection(switch_root)) == ["t1"] and not store_bindings.owed_notice(switch_root)


def test_a_missing_return_after_the_store_retired_stays_unavailable(switch_root, target_repo):
    """The switch receipt expects the bindings file back; a rebuilt store never publishes an empty table over it."""
    from ouroboros import projects_registry, store_bindings, store_import

    repo, old, _new = target_repo
    projects_registry.bind_task_to_project(switch_root, "t1", "alpha", origin={"absent": "system"})
    intent(switch_root, old)
    assert store_switch.run_switch_seam(switch_root, repo_dir=repo, owner=Owner(repo))["status"] == "switched"
    store_bindings.legacy_path(switch_root).unlink()
    store_bindings.forget(switch_root)
    store_import.ensure_current_store(switch_root)
    assert store_bindings.import_legacy(switch_root)["state"] == "owed"
    with pytest.raises(store.StoreMigrating):
        store_bindings.projection(switch_root)
    assert "retired store" in store_bindings.owed_notice(switch_root)


def test_a_current_restart_checkout_keeps_bindings_writable(tmp_path, monkeypatch):
    from ouroboros import projects_registry, store_bindings

    root = _bound_root(tmp_path)
    repo = restart_checkout(root, monkeypatch)
    assert store_switch.restart_preflight(root, repo) == ""
    census = {"worker_exits": {"unconfirmed": []}, "live_children": [], "owned_stop": {"state": "completed", "unconfirmed": []}}
    assert store_switch.switch_at_restart(root, repo, census, restart_drained=True) == {"status": "no_intent"}
    assert not store_bindings.completed_export(root) and not store_bindings.legacy_path(root).exists()
    assert projects_registry.bind_task_to_project(root, "t2", "alpha", origin={"absent": "system"})["task_id"] == "t2"


def test_a_restart_request_keeps_this_body_serving_when_a_moved_checkouts_bindings_cannot_be_written(
        target_repo, tmp_path, monkeypatch):
    """S10a at the restart REQUEST, before any teardown: HEAD already names a tree without the bindings reader (moved
    by hand). A failed export refuses the restart with the owner's reason and Restore named, its fence lifted (this
    body binds on); a verified export lets the restart go on and the restart exit, in either consumer mode, reuses
    it instead of writing it again."""
    from ouroboros import projects_registry, store_bindings, utils

    repo, _old, new = target_repo
    root, real = _bound_root(tmp_path), utils.write_bytes_atomic
    git(repo, "checkout", "-q", "--detach", new)

    def full(path, data, **kwargs):
        if pathlib.Path(path).name == "project_task_bindings.json":
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(path, data, **kwargs)

    with monkeypatch.context() as scoped:
        scoped.setattr(utils, "write_bytes_atomic", full)
        refusal = store_switch.restart_preflight(root, repo)
    assert refusal.startswith("Restart refused") and "Restore" in refusal and store_bindings.completed_export(root) is None
    assert projects_registry.bind_task_to_project(root, "t2", "alpha", origin={"absent": "system"})["task_id"] == "t2"
    assert store_switch.restart_preflight(root, repo) == ""
    done = store_bindings.completed_export(root)
    assert done and list(json.loads(store_bindings.legacy_path(root).read_text(encoding="utf-8"))["bindings"]) == ["t1", "t2"]

    def again(*_args, **_kwargs):
        raise AssertionError("the restart exit wrote the bindings again")

    monkeypatch.setattr(store_bindings, "export_for_older_body", again)
    census = {"worker_exits": {"unconfirmed": []}, "live_children": [], "owned_stop": {"state": "completed"}}
    outcome = store_switch.switch_at_restart(root, repo, census)
    assert outcome["status"] == "no_intent" and outcome["bindings"]["sha256"] == done["sha256"], outcome
    store_bindings.abandon_export(root)


def test_the_restart_request_refuses_before_teardown_when_its_preflight_refuses(monkeypatch):
    from ouroboros import deployment_policy, server_restart
    from supervisor import update_merge

    monkeypatch.setattr(update_merge, "acquire_update_lock", lambda restart=False: object())
    monkeypatch.setattr(update_merge, "release_update_lock", lambda _handle: None)
    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("absent", {}))
    monkeypatch.setattr(deployment_policy, "body_replacement_refusal", lambda: "managed")
    asked = []

    def preflight(_root, _repo, answer):
        asked.append(answer)
        return answer

    for answer, ran, expected in (("Restart refused: test", (True, "ok"), (False, "Restart refused: test")),
                                  ("", (True, "ok"), (True, "ok")), ("never asked", (False, "no"), (False, "no"))):
        monkeypatch.setattr(server_restart, "restart_preflight", lambda root, repo, _a=answer: preflight(root, repo, _a))
        assert tuple(server_restart._safe_restart_serialized(lambda _ran=ran, **_kw: _ran, reason="owner_restart",
                                                             unsynced_policy="rescue_and_reset")) == expected
    assert asked == ["Restart refused: test", ""], "a refused checkout asks no preflight"


def test_a_checkout_moved_by_hand_gets_the_bindings_at_the_restart_exit(target_repo, tmp_path, monkeypatch):
    """No door recorded an intent and HEAD already names a tree without the bindings reader: the still-running body
    writes the file before the older one starts; a failure is recorded loudly (it cannot hold that start)."""
    from ouroboros import store_bindings

    repo, _old, new = target_repo
    root = _bound_root(tmp_path)
    git(repo, "checkout", "-q", "--detach", new)
    census = {"worker_exits": {"unconfirmed": []}, "live_children": [], "owned_stop": {"state": "completed"}}
    outcome = store_switch.switch_at_restart(root, repo, census)
    assert outcome["status"] == "no_intent" and outcome["bindings"]["status"] == "completed", outcome
    assert list(json.loads(store_bindings.legacy_path(root).read_text(encoding="utf-8"))["bindings"]) == ["t1"]
    store_bindings.abandon_export(root)

    def broken(*_args, **_kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr(store_bindings, "export_for_older_body", broken)
    failed = store_switch.switch_at_restart(root, repo, census)
    assert failed["status"] == "no_intent" and "no space" in failed["bindings_failed"]
    rows = [json.loads(line) for line in (root / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row.get("type") == "bindings_export_failed" for row in rows)

    # A checkout without the container reader: a failed container export is recorded loudly, never the restart's failure.
    from ouroboros import artifacts, task_source_export as tse

    artifacts.store_actor_source_bytes(root, "t-late-ckpt", category="context_checkpoints", source_id="c1", data=b"{}", extension="json")
    with monkeypatch.context() as scoped:
        scoped.setattr(store_bindings, "export_for_older_body", lambda *_a, **_kw: {"status": "completed"})
        scoped.setattr(tse, "export_for_older_body", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))
        c_fail = store_switch.switch_at_restart(root, repo, census)
    assert c_fail["status"] == "no_intent" and c_fail["source_containers"]["status"] == "failed", c_fail
    assert "disk full" in c_fail["source_containers"]["error"]
    rows2 = [json.loads(line) for line in (root / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row.get("type") == "source_containers_export_failed" for row in rows2)

    # A blocker still alive is logged beside the export and never turns a completed export into a failure.
    root2 = _bound_root(tmp_path / "r2")
    artifacts.store_actor_source_bytes(root2, "t-blk", category="context_checkpoints", source_id="c2", data=b'{"x":1}', extension="json")
    exported_with_blockers = store_switch._export_for_checkout(
        root2, repo, new, bindings_out=True, blockers=["worker_exits_unconfirmed"])
    assert exported_with_blockers["status"] == "no_intent"
    assert exported_with_blockers["source_containers"]["status"] == "restored", exported_with_blockers
    assert (root2 / "task_results" / "artifacts" / "t-blk" / "source_handles" / "context_checkpoints").is_dir()

    # A deferred need with an unconfirmed stop: the seam refuses on its blockers as it does for any store.
    root3 = _bound_root(tmp_path / "r3")
    artifacts.store_actor_source_bytes(root3, "t-t2fail", category="context_checkpoints", source_id="c3", data=b"{}", extension="json")
    stub_switch_target(monkeypatch, {"ouroboros/store.py": None})
    t2_fail = store_switch.switch_at_restart(root3, repo, {"worker_exits": None, "live_children": [], "owned_stop": {"state": "completed"}})
    assert t2_fail["status"] == "refused" and t2_fail["reason"] == "quiescence_unconfirmed", t2_fail


def test_store_switch_hardening_and_preflight_abandonment(target_repo, tmp_path, monkeypatch):
    from ouroboros import artifacts, store_bindings, task_source_export as tse

    repo, _old, new = target_repo
    git(repo, "checkout", "-q", "--detach", new)

    # 1. A stale switch_receipt.json does not hide an ENOSPC export failure under T2 switch_at_restart: the failure is
    #    this switch's recorded step, and the switch proceeds (an export never refuses a rollback).
    root_stale = _bound_root(tmp_path / "stale")
    artifacts.store_actor_source_bytes(root_stale, "t-stale", category="context_checkpoints", source_id="c1", data=b"{}", extension="json")
    receipt_p = root_stale / store_switch.RECEIPT_REL
    receipt_p.parent.mkdir(parents=True, exist_ok=True)
    receipt_p.write_text(json.dumps({"steps": {"source_containers": {"status": "restored"}}}), encoding="utf-8")
    census = {"worker_exits": {"unconfirmed": []}, "live_children": [], "owned_stop": {"state": "completed"}}
    with monkeypatch.context() as scoped:
        stub_switch_target(scoped, {"ouroboros/store.py": None, "ouroboros/task_source_store.py": None})
        scoped.setattr(tse, "export_for_older_body", lambda *_a, **_k: (_ for _ in ()).throw(OSError(28, "No space left on device")))
        stale_out = store_switch.switch_at_restart(root_stale, repo, census, restart_drained=True)
    assert stale_out["status"] == "switched", stale_out
    step = json.loads(receipt_p.read_text(encoding="utf-8"))["steps"]["source_containers"]
    assert step["status"] == "failed" and "No space left on device" in step["error"], step

    # 2. restart_preflight: a failed container export is recorded and the restart goes on; the bindings export stays.
    root_pre = _bound_root(tmp_path / "pre")
    artifacts.store_actor_source_bytes(root_pre, "t-pre", category="context_checkpoints", source_id="c3", data=b"{}", extension="json")
    with monkeypatch.context() as scoped:
        scoped.setattr(tse, "export_for_older_body", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk full")))
        msg = store_switch.restart_preflight(root_pre, repo)
    assert msg == ""
    assert store_bindings.completed_export(root_pre) is not None
    rows = [json.loads(line) for line in (root_pre / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row.get("type") == "source_containers_export_failed" and "disk full" in row.get("error", "") for row in rows)
    store_bindings.abandon_export(root_pre)


def test_rollback_export_skips_and_records_a_container_it_cannot_read(target_repo, tmp_path):
    """One damaged container beside a healthy one: the healthy task's checkpoints are written back, the damaged one is
    skipped, recorded and left as it was, and ``workspace_residual`` rows are neither exported nor counted."""
    from ouroboros import artifacts, task_source_export as tse, task_source_store as tss

    root = _bound_root(tmp_path)
    ref = artifacts.store_actor_source_bytes(root, "t-ok", category="context_checkpoints", source_id="c0", data=b'{"ok":1}', extension="json")
    tss.put_source(root, "t-ok", "workspace_residual/r/a.txt", b"residual", category="workspace_residual", source_id="r0")
    bad_db = tss.container_path_for_task(root, "t-bad")
    bad_db.parent.mkdir(parents=True, exist_ok=True)
    bad_db.write_bytes(b"not a database at all, but long enough to be read as one" * 20)
    before = bad_db.read_bytes()
    out = store_switch.export_sources_for_older_body(root, tse.BEFORE_CONTAINERS)
    assert out["status"] == "restored" and out["handles"] == 1, out
    assert [item["task_id"] for item in out["skipped_containers"]] == ["t-bad"] and out["skipped_containers"][0]["error"]
    task_dir = root / "task_results" / "artifacts" / "t-ok"
    assert (task_dir / ref["path"]).read_bytes() == b'{"ok":1}'
    assert not (task_dir / "workspace_residual").exists()
    assert bad_db.read_bytes() == before
    rows = [json.loads(line) for line in (root / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any(row.get("type") == "source_containers_export_failed" and row.get("skipped_containers") for row in rows)
    assert store_switch._hand_off_stores(root) == ""  # a damaged container never refuses a hand-off


@pytest.mark.skipif(os.name == "nt", reason="a POSIX mode-000 folder is the folder that cannot be entered")
def test_managed_rollback_skips_a_task_folder_it_cannot_enter_and_exports_the_rest(target_repo, tmp_path, monkeypatch):
    """One task's ``source_handles`` cannot be entered: the managed door proceeds, the healthy task's checkpoint is a
    loose file again, byte-exact, and the other task is recorded as skipped."""
    from ouroboros import artifacts

    repo, old, new = target_repo
    git(repo, "checkout", "-q", "--detach", new)
    root = _bound_root(tmp_path)
    ref = artifacts.store_actor_source_bytes(root, "t-ok", category="context_checkpoints", source_id="c0",
                                             data=b'{"ok":1}', extension="json")
    artifacts.store_actor_source_bytes(root, "t-shut", category="context_checkpoints", source_id="c1",
                                       data=b'{"shut":1}', extension="json")
    shut = root / "task_results" / "artifacts" / "t-shut" / "source_handles"
    loose = root / "task_results" / "artifacts" / "t-ok" / ref["path"]
    shut.chmod(0)
    at_reset = []
    try:
        with monkeypatch.context() as mp:
            stub_switch_target(mp, {"ouroboros/task_source_store.py": None})
            ok, message, deferred = store_switch.switch_or_reset(
                root, repo, target_sha=old, target_ref="older", reason="t", door="ui_rollback",
                reset=lambda: (at_reset.append(loose.read_bytes()), (True, "ok"))[1])
    finally:
        shut.chmod(0o755)
    assert ok and not deferred, message
    assert at_reset == [b'{"ok":1}']  # a known target is exported while this body still runs, before the reset
    rows = [json.loads(line) for line in (root / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    skipped = [item for row in rows if row.get("type") == "source_containers_export_failed" and row.get("step") == "export"
               for item in row.get("skipped_containers") or ()]
    assert [item["task_id"] for item in skipped] == ["t-shut"], rows


def test_a_rollback_is_never_refused_for_room_and_exports_through_a_linked_task_results(target_repo, tmp_path,
                                                                                      monkeypatch):
    """``task_results`` linked to another volume and no free room reported anywhere: no space check refuses the
    rollback, and the checkpoint is written back at its logical address through the link."""
    from collections import namedtuple

    from ouroboros import artifacts
    from tests.test_task_download_confinement import _junction_or_link

    repo, old, new = target_repo
    git(repo, "checkout", "-q", "--detach", new)
    root, elsewhere = tmp_path / "data", tmp_path / "other-volume"
    root.mkdir()
    elsewhere.mkdir()
    _junction_or_link(root / "task_results", elsewhere)
    root = _bound_root(tmp_path)
    raw = b"A" * 20_000
    ref = artifacts.store_actor_source_bytes(root, "t-linked", category="context_checkpoints", source_id="c0", data=raw,
                                             extension="txt")
    usage = namedtuple("usage", "total used free")
    with monkeypatch.context() as mp:
        mp.setattr(store_switch.shutil, "disk_usage", lambda _path: usage(400_000, 400_000, 0))
        stub_switch_target(mp, {"ouroboros/task_source_store.py": None})
        ok, message, _deferred = store_switch.switch_or_reset(root, repo, target_sha=old, target_ref="older", reason="t",
                                                              door="ui_rollback", reset=lambda: (True, "ok"))
    assert ok, message
    assert (root / "task_results" / "artifacts" / "t-linked" / ref["path"]).read_bytes() == raw
    assert (elsewhere / "artifacts" / "t-linked" / ref["path"]).read_bytes() == raw


def test_a_target_whose_file_cannot_be_read_is_exported_from_the_working_tree_after_the_reset(target_repo, tmp_path,
                                                                                              monkeypatch):
    """The target's own ``task_source_store.py`` cannot be read (Git timed out): nothing is exported before the reset
    and nothing is refused; the reset's working tree, without the reader, is exported after it. An unreadable HEAD at
    the restart exit takes the same working-tree reading."""
    from ouroboros import artifacts

    repo, _old, new = target_repo
    git(repo, "checkout", "-q", "--detach", new)
    root = _bound_root(tmp_path)
    ref = artifacts.store_actor_source_bytes(root, "t-unk", category="context_checkpoints", source_id="c0", data=b'{"u":1}', extension="json")
    loose = root / "task_results" / "artifacts" / "t-unk" / ref["path"]
    at_reset = []

    def unreadable(*_args, **_kwargs):
        raise store_switch.TargetReadError("Git timed out")

    with monkeypatch.context() as mp:
        stub_switch_target(mp)
        mp.setattr(store_switch, "target_file_bytes", unreadable)
        ok, _message, deferred = store_switch.switch_or_reset(
            root, repo, target_sha=new, target_ref="HEAD", reason="t", door="ui_rollback",
            reset=lambda: (at_reset.append(loose.exists()), (True, "ok"))[1])
    assert ok and not deferred and at_reset == [False] and loose.read_bytes() == b'{"u":1}'

    loose.unlink()
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/missing-branch\n", encoding="utf-8")
    census = {"worker_exits": {"unconfirmed": []}, "live_children": [], "owned_stop": {"state": "completed"}}
    out = store_switch.switch_at_restart(root, repo, census, restart_drained=True)
    assert out["status"] == "target_unreadable" and out["source_containers"]["status"] == "restored", out
    assert loose.read_bytes() == b'{"u":1}'


def test_the_export_reads_what_a_target_holds_from_its_own_task_source_store(target_repo):
    """No such file: a body before containers; the file without the marker: a step 1 body; the marker: a body that
    reads every container this one writes (this tree itself is one: an update between such bodies exports nothing)."""
    from ouroboros import task_source_export as tse

    repo, old, new = target_repo
    current = (REPO / "ouroboros" / "task_source_store.py").read_bytes()
    assert store_switch.container_target_kind(current) == tse.CURRENT
    target = repo / "ouroboros" / "task_source_store.py"
    target.write_text('CHECKPOINT_CATEGORY = "context_checkpoints"\n', encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "step 1")
    step_1 = git(repo, "rev-parse", "HEAD")
    target.write_bytes(current)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "current")
    head = git(repo, "rev-parse", "HEAD")
    assert [store_switch._target_kind(repo, sha) for sha in (old, new, step_1, head)] == [
        tse.BEFORE_CONTAINERS, tse.BEFORE_CONTAINERS, tse.STEP_1, tse.CURRENT]
    assert store_switch._working_tree_kind(repo) == tse.CURRENT


def test_a_switch_export_writes_what_the_older_body_reopens_and_nothing_for_a_current_one(tmp_path, monkeypatch):
    """A step 1 body gets the captures it may still open: a run's capture not yet applied or disposed and every
    capture of a task that is not over; an applied capture of a finished task and the checkpoints (it reads them in
    the container) stay in the container. A body before containers gets the checkpoints too. A current body gets
    nothing. No row is deleted."""
    from ouroboros import artifacts, delegate_custody as custody, task_results, task_source_export as tse
    from ouroboros import task_source_store as tss

    root = _bound_root(tmp_path)
    cp = artifacts.store_actor_source_bytes(root, "t-run", category="context_checkpoints", source_id="c0",
                                            data=b'{"cp":1}', extension="json")
    for tid, rel, raw in (("t-run", "delegated_runs/run-pending/after-0", b"pending"),
                          ("t-run", "delegated_runs/run-applied/after-0", b"applied"),
                          ("t-live", "delegated_runs/run-live/before-0", b"live")):
        tss.put_source(root, tid, rel, raw, category=tse.CAPTURE_CATEGORY, source_id=rel.split("/")[1])
    runs = {run: custody.RunCustody(run_id=run, task_id="t-run", patch_captured=True, patch_disposed=disposed)
            for run, disposed in (("run-pending", ""), ("run-applied", "applied"))}
    monkeypatch.setattr(custody, "replay", lambda _drive: runs)
    monkeypatch.setattr(task_results, "load_task_result",
                        lambda _drive, tid, **_kw: {"status": "completed" if tid == "t-run" else "running"})
    run_dir, live_dir = (root / "task_results" / "artifacts" / tid for tid in ("t-run", "t-live"))

    assert store_switch.export_sources_for_older_body(root, tse.CURRENT)["status"] == "nothing_to_export"
    assert not (run_dir / "delegated_runs").exists() and not (live_dir / "delegated_runs").exists()
    out = store_switch.export_sources_for_older_body(root, tse.STEP_1)
    assert out["status"] == "restored" and out["handles"] == 2 and not out.get("skipped_containers"), out
    assert (run_dir / "delegated_runs/run-pending/after-0").read_bytes() == b"pending"
    assert (live_dir / "delegated_runs/run-live/before-0").read_bytes() == b"live"
    assert not (run_dir / "delegated_runs/run-applied").exists() and not (run_dir / cp["path"]).exists()
    out = store_switch.export_sources_for_older_body(root, tse.BEFORE_CONTAINERS)
    assert out["handles"] == 1 and (run_dir / cp["path"]).read_bytes() == b'{"cp":1}', out
    assert tss.get_source_bytes(root, "t-run", "delegated_runs/run-applied/after-0") == b"applied"


def test_a_switch_export_writes_the_call_bodies_an_older_body_reads_on_their_own_drive(tmp_path, monkeypatch):
    """An older body reads call bodies only as loose files: a parked root task's and every child-drive task's bodies
    (a finished child's too) come back as private gzip files on their own drive; a finished root task's stay in its
    call container. An identical loose file is kept, a differing one replaced, a damaged container recorded and
    skipped; a current body gets nothing and no row is deleted."""
    import gzip

    from ouroboros import observability as obs, task_results, task_source_export as tse
    from ouroboros import task_source_store as tss

    root = _bound_root(tmp_path)
    child = root / "task_drives" / "t-child"
    child.mkdir(parents=True)
    view = {"messages": [{"role": "user", "content": "inspect Ω " * 50}, {"role": "assistant", "content": "done"}]}
    calls = {tid: obs.persist_call(drive, task_id=tid, call_id="c1", call_type="llm_request", payload=view)
             for tid, drive in (("t-parked", root), ("t-done", root), ("t-child", child))}
    monkeypatch.setattr(task_results, "load_task_result",
                        lambda _drive, tid, **_kw: {"status": "completed" if tid in ("t-done", "t-child") else "running"})
    bad = tss.call_container_path(root, "t-bad")
    bad.write_bytes(b"not a database at all, but long enough to be read as one" * 20)

    def loose(drive):
        directory = drive / "observability" / "blobs"
        return sorted(path.name for path in directory.glob("*.gz")) if directory.is_dir() else []

    assert store_switch.export_sources_for_older_body(root, tse.CURRENT)["status"] == "nothing_to_export"
    report: dict = {}
    obs.export_call_bodies_for_older_body(root, tse.CURRENT, report)
    assert report == {} and loose(root) == [] and loose(child) == []

    names = {tid: sorted(row["path"] for row in tss.list_sources(drive, tid, container_path=tss.call_container_path(
        drive, tid))) for tid, drive in (("t-parked", root), ("t-child", child))}
    assert any(name.endswith(".json.shared") for name in names["t-parked"]), names
    differing = root / "observability" / "blobs" / f"{names['t-parked'][0]}.gz"
    differing.parent.mkdir(parents=True, exist_ok=True)
    differing.write_bytes(gzip.compress(b"damaged"))
    out = store_switch.export_sources_for_older_body(root, tse.STEP_1)
    assert out["status"] == "restored", out
    assert [item["task_id"] for item in out["skipped_containers"]] == ["t-bad"], out
    assert loose(root) == [f"{name}.gz" for name in names["t-parked"]]
    assert loose(child) == [f"{name}.gz" for name in names["t-child"]]
    for tid, drive in (("t-parked", root), ("t-child", child)):
        for name in names[tid]:
            path = drive / "observability" / "blobs" / f"{name}.gz"
            raw = tss.get_source_bytes(drive, tid, name, container_path=tss.call_container_path(drive, tid))
            assert gzip.decompress(path.read_bytes()) == raw
            if obs.posix_private_modes_supported():
                assert os.stat(path).st_mode & 0o777 == 0o600
        manifest = json.loads(pathlib.Path(calls[tid]["manifest_ref"]["path"]).read_text(encoding="utf-8"))
        older_ref = {key: value for key, value in manifest["full_payload_ref"].items() if key != "task_id"}
        assert obs.read_blob_ref(drive, older_ref) == view, "the older body's loose reader finds the whole"
    kept = {path: (path.stat().st_ino, path.stat().st_mtime_ns) for path in (root / "observability" / "blobs").glob("*.gz")}
    store_switch.export_sources_for_older_body(root, tse.BEFORE_CONTAINERS)
    assert {path: (path.stat().st_ino, path.stat().st_mtime_ns) for path in kept} == kept, "identical files are kept"
    assert tss.list_sources(root, "t-done", container_path=tss.call_container_path(root, "t-done")), "rows stay"
    assert bad.read_bytes().startswith(b"not a database")


def test_forward_handoff_wal_only_and_git_command_timeouts(target_repo, tmp_path, monkeypatch):
    import contextlib
    import os
    import sqlite3
    from ouroboros import artifacts, task_source_store as tss
    from supervisor import git_ops

    repo, _old, new = target_repo
    git(repo, "checkout", "-q", "--detach", new)

    # 1. A hand-off touches no container: read-only containers, a held container lock and a WAL reader leave it as it is
    #    and never refuse it (a container is a rollback-journal file, and every body with the reader reads WAL as is).
    root = _bound_root(tmp_path / "fwd-handoff")
    artifacts.store_actor_source_bytes(root, "t-fwd", category="context_checkpoints", source_id="c1", data=b"{}", extension="json")
    fwd_db = tss.container_path_for_task(root, "t-fwd")
    assert store_switch._hand_off_stores(root) == ""
    if os.name != "nt" and os.geteuid() != 0:
        fwd_db.chmod(0o444)
        fwd_db.parent.chmod(0o555)
        try:
            assert store_switch._hand_off_stores(root) == ""
        finally:
            fwd_db.parent.chmod(0o755)
            fwd_db.chmod(0o644)

    with tss._container_lock(fwd_db) as held:
        assert held
        assert store_switch._hand_off_stores(root) == ""

    wal_reader = sqlite3.connect(str(fwd_db), isolation_level=None)
    try:
        wal_reader.execute("PRAGMA journal_mode = WAL")
        wal_reader.execute("BEGIN")
        wal_reader.execute("SELECT COUNT(*) FROM source").fetchone()
        assert store_switch._hand_off_stores(root) == ""
    finally:
        with contextlib.suppress(sqlite3.Error):
            wal_reader.execute("ROLLBACK")
        wal_reader.close()

    # A timed-out resolution names no commit. A symbolic name cannot stand in for the missing OID.
    monkeypatch.setattr(git_ops, "_run_git_process_bounded", lambda *_a, **_kw: (git_ops.FETCH_TIMEOUT_RC, new, "timeout"))
    assert store_switch.rev_parse(repo, "HEAD") == ""
    with pytest.raises(store_switch.TargetReadError):
        store_switch.target_file_bytes(repo, "HEAD", "ouroboros/store.py")
    assert store_switch._target_kind(repo, "HEAD") is None


def test_switch_at_restart_reset_interrupted_under_a_checkout_without_container_reader(target_repo, tmp_path, monkeypatch):
    """A runtime reset handed off at the restart exit returns its own status, as on any checkout: containers the
    checked-out tree cannot read add nothing to it."""
    from ouroboros import artifacts, task_source_export as tse
    from supervisor import git_ops, state_initialization

    assert store_switch.task_source_export is tse
    repo, old, _new = target_repo
    git(repo, "checkout", "-q", "--detach", old)
    assert not (repo / "ouroboros" / "task_source_store.py").exists()
    data = _bound_root(tmp_path / "zero_git")
    artifacts.store_actor_source_bytes(data, "t-zg", category="context_checkpoints", source_id="c1", data=b"{}", extension="json")
    empty_data = _bound_root(tmp_path / "empty_reset")
    census = {"worker_exits": {"unconfirmed": []}, "live_children": [], "owned_stop": {"state": "completed", "unconfirmed": []}}
    with monkeypatch.context() as mp:
        mp.setattr(git_ops, "_run_git_process_bounded", lambda *_a, **_k: pytest.fail("unexpected git call"))
        mp.setattr(state_initialization, "hand_off_runtime_reset", lambda *_a, **_k: "reset_interrupted")
        assert store_switch.switch_at_restart(data, repo, census, restart_drained=True) == {"status": "reset_interrupted"}
        assert store_switch.switch_at_restart(empty_data, repo, census, restart_drained=True) == {"status": "reset_interrupted"}


@pytest.mark.parametrize("fault", ["permission", "one_failed_read"])
def test_a_restart_whose_checkout_marker_cannot_be_read_is_recorded_and_goes_on(tmp_path, monkeypatch, target_repo, fault):
    """A restart with no switch intent reads the checkout's own ``task_source_store.py`` to learn what that body
    reads. A read that fails never fails the restart: the export reads the file again under its own handler, which
    records a file that stays unreadable and finds a current checkout when the second read answers."""
    import errno

    from ouroboros import task_source_store
    from tests.test_store_activation import _census

    root = tmp_path / "isolated-data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    repo, _, _ = target_repo
    marker = repo / "ouroboros" / "task_source_store.py"
    marker.write_bytes(pathlib.Path(task_source_store.__file__).read_bytes())
    (marker.parent / "store_bindings.py").write_text("# has the bindings reader\n", encoding="utf-8")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "current readers")
    assert store_switch.restart_preflight(root, repo) == ""
    real_read, failed = pathlib.Path.read_bytes, []
    if fault == "permission":
        marker.chmod(0)
        if os.access(marker, os.R_OK):  # a platform or user that reads it anyway cannot show this case
            marker.chmod(0o644)
            pytest.skip("this platform reads a mode-0 file")
    else:
        def read_once(path):
            if path == marker and not failed:
                failed.append(path)
                raise OSError(errno.EIO, "one failed read of the checkout's file")
            return real_read(path)
        monkeypatch.setattr(pathlib.Path, "read_bytes", read_once)
    try:
        outcome = store_switch.switch_at_restart(root, repo, _census(), restart_drained=True)
    finally:
        marker.chmod(0o644)
    assert outcome.get("status") == "no_intent", outcome
    if fault == "permission":
        rows = (root / "logs" / "supervisor.jsonl").read_text(encoding="utf-8").splitlines()
        assert "source_containers_export_failed" in [json.loads(row)["type"] for row in rows]
        assert outcome["source_containers"]["status"] == "failed", outcome
    else:
        assert failed and outcome["source_containers"]["status"] == "nothing_to_export", outcome
