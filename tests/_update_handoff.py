"""Rollback evidence in a synthetic profile. Git observations are supplied, never executed."""
from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace

import pytest

from ouroboros import config, install_identity, launch_roots, store, store_switch as switch, usage_store, utils
from ouroboros.git_observation import host_git_env
from supervisor import git_ops, git_ops_updates, update_handoff as handoff
from tests._workspace_git import current_store_files, stub_switch_target


BASE, TARGET, MERGE, STASH = (letter * 40 for letter in "abcd")
REQUEST, OBSERVED, EXPORTED = (f"2026-01-01T00:00:0{i}+00:00" for i in range(3))
ERROR = (ValueError, OSError)
CONTROL = "ouroboros/gateway/control.py"
PROGRESS = "ouroboros/gateway/update_progress.py"
INSTALL = "ouroboros/install_identity.py"
INIT = "supervisor/state_initialization.py"
_UPDATE = b'tx = {"pre_update_sha": base_sha, "attempt_id": attempt}\n'
_WRITE = b"write_update_tx(tx)\n"
_LINK = b"update_progress.begin(base_sha=base_sha, target_sha=target)\n" + _UPDATE


def _save(path, record):
    path.write_bytes((json.dumps(record, indent=2) + "\n").encode())


def _snapshot(c):
    return {p: p.read_bytes() for directory in (c.repo, c.root) for p in directory.rglob("*") if p.is_file()}


@pytest.fixture
def case(tmp_path, monkeypatch):
    app = tmp_path.resolve()
    root, repo = app / "profile", app / "body"
    (repo / ".git").mkdir(parents=True)
    (repo / ".git/HEAD").write_bytes(b"ref: refs/heads/ouroboros\n")
    (root / "state").mkdir(parents=True)
    c = SimpleNamespace(root=root, repo=repo, tip=TARGET, branch="refs/heads/ouroboros",
                        parents=[BASE, TARGET], ancestor=True, pin=STASH, stash_base=BASE, status=(0, "", ""))
    c.identity = root / install_identity.IDENTITY_PATH
    c.state, c.witness = root / launch_roots.STATE_COPIES[0], launch_roots.witness_path(root)
    c.meta = repo / ".git" / git_ops.MANAGED_REPO_META_NAME
    c.marker = repo / ".git" / git_ops_updates.UPDATE_TX_MARKER_NAME
    c.receipt = root / switch.RECEIPT_REL
    c.tx = dict(_schema_version=1, phase="pending_boot_smoke", pre_update_sha=BASE,
                pre_update_branch="ouroboros", target_sha=TARGET, merge_commit=TARGET,
                target_ref="managed/ouroboros", update_channel="development", attempt_id="f" * 12,
                requested_at=REQUEST, base_sha=BASE, pre_restart_smoke="passed",
                rollback_attempted=False, local_work_carrier="none", stash_sha="")
    c.primary = dict(initialization_id="1" * 32, current_branch="ouroboros", current_sha=BASE,
                     managed_update_attempt=dict(operation_id="2" * 32, tx_attempt_id=c.tx["attempt_id"],
                                                 started_at=REQUEST, base_sha=BASE, target_sha=TARGET, outcome="",
                                                 generation="server", result="restart_requested", active=False))
    _save(c.state, c.primary)
    _save(c.witness, dict(schema_version=1, origin="first_boot", phase="complete", initialization_id="1" * 32,
                          created_at=REQUEST, completed_at=REQUEST))
    _save(c.identity, dict(root=str(root), id="3" * 32, created_at=REQUEST))
    _save(c.meta, dict(managed_repo_dir=str(repo), managed_local_branch="ouroboros"))
    _save(c.marker, c.tx)
    for key, path in dict(APP_ROOT=app, REPO_DIR=repo, DATA_DIR=root, SETTINGS_PATH=app / "custom.json",
                          PID_FILE=app / "custom.pid").items():
        monkeypatch.setenv("OUROBOROS_" + key, str(path))
        monkeypatch.setattr(config, key, path)
    monkeypatch.setitem(vars(git_ops), "REPO_DIR", repo)
    monkeypatch.setitem(vars(git_ops), "DRIVE_ROOT", root)
    monkeypatch.setattr(utils, "utc_now_iso", lambda: OBSERVED)
    c.reads = stub_switch_target(monkeypatch)
    defaults = switch.read_target_files
    # The base writes links, independently of which fields survive in the transaction.
    c.files = {CONTROL: _LINK + b"update_progress.link(tx)\n" + _WRITE,
               INSTALL: b'IDENTITY_PATH = Path("state/install.json")\n',
               INIT: b"def prepare_adoption(root, state): ...\n",
               PROGRESS: (b'STATE_KEY = "managed_update_attempt"\n'
                          b'def link(tx):\n    state[STATE_KEY] = dict(tx_attempt_id=tx["attempt_id"])\n')}

    def read(repo, sha, paths):
        tree = defaults(repo, sha, paths)
        if sha != BASE:
            return tree
        return {path: c.files.get(path, blob) for path, blob in tree.items()}

    monkeypatch.setattr(handoff, "read_target_files", read)
    monkeypatch.setattr(switch, "read_target_files", read)

    def git(cmd, *, timeout, require_settled):
        assert require_settled and timeout > 0
        assert host_git_env()["GIT_ALLOW_PROTOCOL"] == "" and host_git_env()["GIT_OPTIONAL_LOCKS"] == "0"
        assert cmd[:3] == ["git", "--git-dir=.git", "--no-replace-objects"]
        args = cmd[3:]
        if args == ["symbolic-ref", "HEAD"]:
            return 0, c.branch, ""
        if args == ["rev-parse", "--verify", "HEAD"]:
            return 0, c.tip, ""
        if args[:2] == ["cat-file", "-t"]:
            return (0, "commit", "") if args[2] == "e" * 40 else (1, "", "unknown commit")
        if args == ["show-ref", "--verify", "--hash", "refs/heads/ouroboros"]:
            return 0, c.tip, ""
        if args == ["show-ref", "--verify", "--hash", "refs/heads/rescue-local-" + STASH[:12]]:
            return (0, c.pin, "") if c.pin else (1, "", "missing rescue branch")
        if args == ["show-ref", "--verify", "--hash", "refs/heads/keep-local"]:
            return 0, c.keep, ""
        if args == ["rev-parse", "--verify", "--end-of-options", STASH + "^1"]:
            return 0, c.stash_base, ""
        if args == ["-c", "core.fsmonitor=false", "status", "--porcelain", "--untracked-files=all"]:
            return c.status
        if args == ["merge-base", "--is-ancestor", BASE, TARGET]:
            return (0, "", "") if c.ancestor else (1, "", "")
        if args == ["rev-list", "-1", "--parents", MERGE, "--"]:
            return 0, " ".join([MERGE, *c.parents]), ""
        pytest.fail(f"Unexpected Git operation: {cmd}")

    monkeypatch.setattr(git_ops, "git_capture", git)
    monkeypatch.setattr(git_ops, "_run_git_process_bounded", lambda *a, **kw: pytest.fail("Git started"))
    return c


def _observe(c):
    _save(c.marker, c.tx)
    before = _snapshot(c)
    result = handoff.observe(c.root, c.repo, c.tx)
    assert _snapshot(c) == before and "rollback_observation" not in c.tx
    # Simulate a marker already on disk, including diagnostics for replay
    # tests. The reader itself has no authority to save the observation.
    c.tx.update(rollback_observation=result, _schema_version=1)
    _save(c.marker, c.tx)
    return dict(c.tx, phase="rollback_handoff", rollback_reason="post_boot_smoke_failed")


def _bound(c, *, linked=True):
    """The executor that records launch identity, including a copy starting its own Update."""
    c.files[CONTROL] = (b"UPDATE_LAUNCH_BINDING = 1\n" + _LINK +
                        b'tx["launch_binding"] = binding\ntx["progress_linked"] = update_progress.link(tx)\n' + _WRITE)
    c.files[PROGRESS] = (b'STATE_KEY = "managed_update_attempt"\n'
                         b'def link(tx):\n    return _store(lambda old: dict(old, tx_attempt_id=tx["attempt_id"]))\n')
    binding = dict(profile=str(c.root), repo=str(c.repo), install_id=json.loads(c.identity.read_bytes())["id"],
                   initialization_id=c.primary["initialization_id"], attempt_id=c.tx["attempt_id"])
    c.tx.update(launch_binding=binding, progress_linked=linked, requested_at=REQUEST)
    if linked is True:
        _save(c.root / launch_roots.STATE_COPIES[1], c.primary)
    if c.tx.get("strategy") == "replace":
        c.tx.update(keep_branch="", rescue_path="")
    _save(c.marker, c.tx)
    return binding


def _finish(c, future, receipt=None):
    before = _snapshot(c)
    proof = handoff.prepare(c.root, c.repo, future, receipt=receipt)
    assert _snapshot(c) == before and "rollback_handoff" not in future
    tx = dict(future, rollback_handoff=proof)
    _save(c.marker, tx)
    c.tip = BASE
    (c.repo / ".git/MERGE_HEAD").unlink(missing_ok=True)
    before = _snapshot(c)
    assert handoff.verify(c.root, c.repo, tx) is None
    assert _snapshot(c) == before
    return tx


def _reject_unlinked(c, future, receipt):
    """A valid export and a matching marker still cannot establish who started this Update."""
    before = _snapshot(c)
    with handoff._reading():
        publication = handoff._publication(c.root, c.repo, future, receipt=receipt, proof=None)
    assert publication["mode"] == "deferred"
    with pytest.raises(ValueError, match="did not record the initiating profile"):
        handoff.require_origin(c.root, c.repo, c.tx)
    with pytest.raises(ValueError, match="did not record the initiating profile"):
        handoff.prepare(c.root, c.repo, future, receipt=receipt)
    assert _snapshot(c) == before
    return publication


@pytest.fixture
def exported(case, monkeypatch):
    return _exported(case, monkeypatch, _observe(case))


def _exported(c, monkeypatch, future):
    c.future = future
    if c.files[INSTALL]:
        stub_switch_target(monkeypatch, {f"ouroboros/{module}.py": None for module in
                                         ("store", "usage_store", "dialogue_store", "evidence_packs", "task_source_store")})
    c.retired = c.root / "state/current.sqlite.exported-20260101T000002Z"
    c.retired.write_bytes(b"retired fixture")
    c.bindings = switch.store_bindings.legacy_path(c.root)
    _save(c.bindings, {"_schema_version": 1, "bindings": {"t": {"task_id": "t", "project_id": "room"}}})
    c.record = {
        "intent": {"door": "boot_smoke_rollback", "target_sha": BASE, "target_ref": "ouroboros",
                   "requested_at": OBSERVED, "reason": c.future["rollback_reason"],
                   "attempt_id": handoff.rollback_switch_attempt(c.tx)},
        "attempts": 1,
        "steps": {
            "facts": {"status": "completed", "completed_at": EXPORTED,
                      "roots": {str(c.root): dict(results=1, written=1, removed=0, bytes=100, sets=2)}},
            "money": {"status": "nothing_to_export", "completed_at": EXPORTED},
            "bindings": {"status": "completed", "at": EXPORTED, "door": "boot_smoke_rollback",
                         "path": str(switch.store_bindings.LEGACY_REL), "rows": 1, "size": c.bindings.stat().st_size,
                         "sha256": hashlib.sha256(c.bindings.read_bytes()).hexdigest()},
            "handles": {"status": "no_packs", "handles": 0, "bytes": 0, "packs": 0},
            "threads": {}, "dialogue": {},
            "source_containers": {"status": "restored", "handles": 0, "bytes": 0, "packs": 0,
                                  "target": switch.task_source_export.BEFORE_CONTAINERS},
        },
        "export": {"status": "completed", "completed_at": EXPORTED,
                   "needs": dict(facts=True, money=True, handles=True, dialogue=True, threads=True)},
        "retired": {str(c.root): c.retired.name}, "switched": {"status": "unconfirmed", "at": EXPORTED},
    }
    if not c.files[INSTALL]:
        c.record["steps"]["wake_transitions"] = {"status": "nothing_to_export"}
    _save(c.receipt, c.record)
    return c


_STORES = (store.STORE_REL, usage_store.STORE_REL, launch_roots.DIALOGUE_STORE_REL)


def _existing(c, stores=_STORES):
    # Model only the directory entries of the published files. The contents
    # are opaque to Update, even when a store owner has a lock on one of them.
    for name in stores:
        (c.root / name).write_bytes(bytes(4096))
    _save(c.root / "state/migrations.json", {store.GENERATION_KEY: store.GENERATION})
    c.primary.pop("managed_update_attempt", None)
    _save(c.state, c.primary)


def _before_link(c, *, progress=True, initialized=False, pair=False):
    """Capabilities of a base without install.json or a persistent progress record."""
    c.files.update({CONTROL: (b"update_progress.begin()\n" if progress else b"") + _UPDATE + _WRITE,
                    PROGRESS: b"def begin() -> None: ...\n" if progress else None, INSTALL: None,
                    "ouroboros/consciousness_transitions.py": None, "ouroboros/delegate_restart_records.py": None})
    c.files.update(dict.fromkeys(current_store_files()))
    if pair:
        c.files.update({f"ouroboros/{name}.py": b"# reader\n" for name in ("store", "usage_store", "evidence_packs")})
    c.identity.unlink()
    c.primary = dict(session_id="old", created_at=REQUEST, current_branch="ouroboros", current_sha=BASE)
    if initialized:
        c.primary["initialization_id"] = "1" * 32
    else:
        c.files[INIT] = None
        c.witness.unlink()
    _save(c.state, c.primary)


def _before_dialogue(c):
    # The older writer stamped current.sqlite and published usage.sqlite.
    # Its Update progress lived in memory. The initialization witness has both times.
    _before_link(c, initialized=True, pair=True)
    c.primary.update(session_id="prior", created_at="2025-12-31T23:58:00+00:00")
    _existing(c, _STORES[:2])
    assert store.GENERATION == 8
    _save(c.witness, dict(schema_version=1, origin="first_boot", phase="complete",
                          initialization_id=c.primary["initialization_id"], created_at=c.primary["created_at"],
                          completed_at="2025-12-31T23:58:00.076510+00:00"))
    (c.root / "logs").mkdir()
    (c.root / "logs/chat.jsonl").write_bytes(b'{"text":"before"}\n')


def _rollback_intent(c, future):
    return dict(door="boot_smoke_rollback", target_sha=BASE, target_ref=c.tx["pre_update_branch"],
                attempt_id=handoff.rollback_switch_attempt(c.tx), reason=future["rollback_reason"],
                requested_at=OBSERVED)


def _dialogue_export(c, future):
    from ouroboros.dialogue_store import STREAMS

    intent = _rollback_intent(c, future)
    root, at = str(c.root), EXPORTED
    dialogue = {name: {"rows": 0, "from": 0, "to": 0} for name in STREAMS}
    extra = b'{"text":"after"}\n'
    chat = c.root / "logs/chat.jsonl"
    start = chat.stat().st_size
    end = start + len(extra)
    dialogue["chat"] = {"rows": 1, "from": start, "to": end, "bytes": len(extra)}
    with chat.open("ab") as stream:
        stream.write(extra)
    steps = dict(
        dialogue={root: dialogue}, threads={root: {name: {"rows": 0} for name in STREAMS}},
        dispatch_notices={"rows": 0, "from": end, "to": end},
        source_containers=dict(status="restored", target=switch.task_source_export.BEFORE_CONTAINERS,
                               packs=0, handles=0, bytes=0),
        bindings=dict(status="nothing_to_export", door=intent["door"], at=at, path="", rows=0),
        wake_transitions=dict(status="nothing_to_export"),
    )
    needs = dict(facts=False, money=False, threads=True, dialogue=True, handles=False)
    return dict(intent=intent, attempts=1, steps=steps, retired={}, switched=dict(status="unconfirmed", at=at),
                export=dict(status="completed", needs=needs, completed_at=at))


def _install(c):
    _save(c.identity, dict(root=str(c.root), id="9" * 32, created_at=EXPORTED))


def _legacy_auto(c):
    """v7.0.0 control._apply_clean_merge_fenced, after the stash prologue."""
    for name in ("_schema_version", "requested_at", "base_sha", "local_work_carrier"):
        del c.tx[name]
    _before_link(c, progress=False)
    return hashlib.sha256(c.state.read_bytes()).hexdigest()


def _adoption(c, digest, *, written, complete=False):
    _install(c)
    witness = dict(schema_version=1, phase="pending", origin="legacy_adopted", initialization_id="9" * 32,
                   created_at=EXPORTED, legacy_source_sha256=digest)
    if written:
        _save(c.state, dict(c.primary, initialization_id=witness["initialization_id"]))
    if complete:
        witness.update(phase="complete", completed_at=EXPORTED)
    _save(c.witness, witness)
    return witness


def _resolver(c, version="current"):
    """The marker after materialization, before a commit and its smoke."""
    c.tip = BASE
    for key in ("merge_commit", "pre_restart_smoke", "rollback_attempted"):
        del c.tx[key]
    c.tx.update(phase="assisted_resolution", task_id="update_assisted_merge_0123abcd",
                owner_chat_id=1, resolution_attempts=0, conflict_paths=["sample.py"], local_snapshot=BASE)
    if version == "7.0":
        for key in ("_schema_version", "attempt_id", "local_work_carrier", "stash_sha"):
            del c.tx[key]
    else:
        c.tx.update(m0_tree="8" * 40)
    if version in ("7.0", "7.1"):
        _before_link(c, progress=version == "7.1")
    else:
        c.tx["resolver_submitted_id"] = c.tx["task_id"]
        c.primary["managed_update_attempt"].update(result="assisted_started")
    _save(c.state, c.primary)
    _save(c.marker, c.tx)
    marker = c.repo / ".git/MERGE_HEAD"
    marker.write_bytes((TARGET + "\n").encode())
    return marker


def _replace(c):
    for key in ("requested_at", "base_sha", "local_work_carrier", "stash_sha", "rollback_attempted"):
        del c.tx[key]
    c.tx.update(strategy="replace", pre_update_dirty_count=0, phase="applying_replace", pre_restart_smoke="pending")
    _save(c.marker, c.tx)
