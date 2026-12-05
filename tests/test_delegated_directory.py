"""Ordinary-folder dispatch and complete engine result custody without host Git."""
from collections import Counter
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import sys

import httpx
import pytest

from ouroboros import artifact_storage, delegate_custody as custody
from ouroboros.delegate_directory import capture_directory_result, integrate_directory_result
from ouroboros.tools import delegate
from ouroboros.tools.registry import ToolContext
from tests._delegated_transport_shared import _HealthStub, _owned_gateway_uses_each_test_transport  # noqa: F401
from tests.test_artifact_clone import opened  # noqa: F401 -- fixture
from tests.test_execution_domain import posix_host


class DirectoryEngine(_HealthStub):
    def __init__(self, target, strategy="copy", *, lost_apply=False, body=b"\x00complete binary result\xff" * 1000):
        super().__init__(engine_version="99.0.0")
        self.target, self.strategy, self.lost_apply = target, strategy, lost_apply
        self.posts, self.applies, self.decisions, self.streamed = [], [], [], []
        self.body = body
        state = {"kind": "file", "sha256": "sha256:" + sha256(self.body).hexdigest(),
                 "sizeBytes": len(self.body), "mode": 420, "artifactPath": "final/files/output.bin"}
        self.manifest = {"version": 1, "sourceRoot": str(target),
                         "executionRoot": str(target if strategy == "direct" else target.parent / "engine-copy"),
                         "isolation": "live" if strategy == "direct" else "envelope",
                         "scopePaths": ["."], "complete": True,
                         "entries": [{"path": "out.bin", "before": None, "after": state}]}
        self.raw = json.dumps(self.manifest).encode()

    def agent_capabilities(self):
        return {**super().agent_capabilities(), "mutability": {"workspaceKinds": ["git", "directory"]}}

    def find_project_id(self, root):
        assert root == str(self.target)
        return "project-existing"

    def start_run(self, request, *, idempotency_key):
        self.posts.append((request, idempotency_key))
        return {"runId": "directory-run", "runDir": "/engine/run"}

    def get_run(self, rid):
        return {"summary": {"result": {"applyState": "applied" if self.applies else "not_applied"}},
                "workProduct": {"kind": "files", "files": {"manifest": "final/files/manifest.json"},
                                "meta": {"manifest_sha256": "sha256:" + sha256(self.raw).hexdigest(),
                                         "apply_state": "applied" if self.strategy == "direct" else "not_applied"}}}

    def stream_run_artifact(self, rid, path, sink, *, expected=None):
        self.streamed.append(path)
        body = self.raw if path.endswith("manifest.json") else self.body
        facts = {"sha256": sha256(body).hexdigest(), "size": len(body)}
        if expected:
            assert facts["sha256"] == expected["sha256"].removeprefix("sha256:")
            assert expected.get("sizeBytes", len(body)) == len(body)
        sink.write(body)
        return facts

    def apply_run(self, rid, request, *, idempotency_key):
        self.applies.append(idempotency_key)
        (self.target / "out.bin").write_bytes(self.body)
        if self.lost_apply:
            self.lost_apply = False
            raise OSError("response lost after application")
        return {"applied": True, "refused": False, "appliedPaths": ["out.bin"],
                "treeMutated": True, "alreadyApplied": False}

    def decide_run(self, rid, request, *, idempotency_key):
        self.decisions.append((request, idempotency_key))
        return {"accepted": True, "status": "discarded"}


def context(tmp_path, monkeypatch):
    repo, data, target = [tmp_path / name for name in ("system", "data", "documents")]
    for path in (repo, data, target):
        path.mkdir()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_HARNESS", "some-route=weak-model:low")
    return ToolContext(repo_dir=repo, drive_root=data, task_id="parent", workspace_root=target,
                       workspace_mode="external"), target


@pytest.mark.parametrize(("access", "strategy"), [("workspace_write", "direct"), ("full", "copy")])
def test_start_uses_normal_writing_mode_without_git_or_fake_snapshot(tmp_path, monkeypatch, strategy, access):
    from ouroboros.gateways import claudexor
    import tests._delegated_transport_shared as shared
    ctx, target = context(tmp_path, monkeypatch)
    engine = DirectoryEngine(target, strategy)
    engine.profiles = ("readonly", "workspace_write", "full")
    snapshot = shared._transport_snapshot
    monkeypatch.setattr(shared, "_transport_snapshot", lambda route: {**snapshot(route), "access": access})
    grants = []
    monkeypatch.setattr(engine, "ensure_full_access", lambda root: grants.append(root), raising=False)
    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *a, **k: engine)
    result = json.loads(delegate._delegate_start(ctx, "edit documents", directory_strategy=strategy, scope_paths=["."]).text)
    assert result["status"] == "started", result
    request, key = engine.posts[0]
    assert request["scope"]["root"] == str(target)
    assert request["mode"] == "agent" and request["access"] == access
    assert grants == ([str(target)] if access == "full" else [])
    assert request["execution"]["workspaceKind"] == "directory"
    assert request["execution"]["isolation"] == ("live" if strategy == "direct" else "envelope")
    assert request["execution"]["scopePaths"] == ["."]
    assert result["execution_root"] == (str(target) if strategy == "direct" else None)
    recorded = custody.replay(ctx.drive_root)["directory-run"]
    assert recorded.invocation_id == key and not recorded.snapshot_id and not recorded.baseline_sha
    assert recorded.resource_ref["strategy"] == strategy
    assert not (target / ".git").exists()


@pytest.mark.parametrize("options,expected_scope", [
    ({}, None),
    ({"directory_strategy": "direct"}, None),
    ({"scope_paths": []}, []),
    ({"directory_strategy": "direct", "scope_paths": []}, []),
])
def test_a_write_capable_child_keeps_its_attested_folder_shape(
    tmp_path, monkeypatch, options, expected_scope,
):
    """#882 changed nothing for a child that can actually open the session.

    The read-only repair must not quietly rewrite a write-capable request: an
    explicit `direct` still starts the same live directory session as omitting
    it, and an explicit empty footprint still rides the wire as `scopePaths: []`
    — the parent said "capture nothing", which is a different attested choice
    from saying nothing at all, and only the engine gets to interpret it.
    """
    from ouroboros.gateways import claudexor

    ctx, target = context(tmp_path, monkeypatch)
    engine = DirectoryEngine(target, "direct")
    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *a, **k: engine)
    result = json.loads(delegate._delegate_start(ctx, "edit documents", **options).text)
    assert result["status"] == "started", result
    execution = engine.posts[0][0]["execution"]
    assert execution["workspaceKind"] == "directory" and execution["isolation"] == "live"
    assert execution.get("scopePaths") == expected_scope


def _engine_reads(path):
    """The pinned engine's scope grammar (Claudexor ``WorkspaceScopePath``): ``.``, or a relative path whose
    segments are none of ``""``, ``.`` and ``..``, with no backslash, NUL or drive."""
    import re

    return path == "." or (not path.startswith("/") and "\\" not in path and "\0" not in path
                           and not re.match(r"[A-Za-z]:", path)
                           and all(part not in ("", ".", "..") for part in path.split("/")))


@pytest.mark.parametrize("strategy", ["direct", "copy"])
def test_a_leading_dot_slash_starts_once_in_the_engines_spelling_and_nothing_else_is_rewritten(
        tmp_path, monkeypatch, strategy):
    """``./docs`` names ``docs``, yet the engine's scope grammar refuses its ``.`` segment: sent as written, such a
    start was refused and its outcome left unknown. A new start drops a leading ``./``, or a run of them, before an
    ordinary relative path, once: its request, custody record and receipt are the ones a start naming the plain
    paths sends and records. Every other spelling goes as written and the engine answers it as before: a trailing
    ``/`` or ``/.`` asks for a folder where a file may be meant, and only ``.`` itself is the whole folder."""
    from ouroboros.delegate_directory import engine_scope_path
    from ouroboros.gateways import claudexor

    plain, seen = ["docs", "notes/a.txt", "img/cover.png"], {}
    for world, asked in (("prefixed", ["./docs", "././notes/a.txt", "img/cover.png"]), ("plain", plain)):
        (tmp_path / world).mkdir()
        ctx, target = context(tmp_path / world, monkeypatch)
        engine = DirectoryEngine(target, strategy)
        monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *a, **k: engine)
        delegate._CUSTODY.clear()
        result = json.loads(delegate._delegate_start(ctx, "edit documents", directory_strategy=strategy,
                                                     scope_paths=asked).text)
        assert result["status"] == "started", result
        (request, key), = engine.posts
        sent, stored = request["execution"], custody.invocation_record(ctx.drive_root, key)["request"]["execution"]
        held = custody.replay(ctx.drive_root)["directory-run"].resource_ref["scopePaths"]
        # Each view names the plain paths itself, so equally wrong (or empty) views in both worlds cannot pass.
        assert sent["scopePaths"] == stored["scopePaths"] == held == result["scope_paths"] == plain, (
            world, sent, stored, held, result["scope_paths"])
        assert stored == sent, "custody records the request this start sent"
        seen[world] = {name: value for name, value in sent.items() if name != "workspaceRoot"}  # its own folder
    delegate._CUSTODY.clear()
    assert seen["prefixed"] == seen["plain"], seen  # the rest of the request is the same too
    assert all(map(_engine_reads, plain)) and not any(map(_engine_reads, ["./docs", "././notes/a.txt"])), (
        "both prefixed spellings were ones the engine refuses")
    kept = [".", "./", "./.", "readme.txt/", "readme.txt/.", "./readme.txt/", "./docs/.", "img//cover.png",
            "a/./b.txt", ".//docs", "./docs\\a", "a/../b"]  # never another folder, never the whole folder, no guess
    assert [engine_scope_path(path) for path in kept] == kept


@pytest.mark.parametrize("cause", ["folder_gone", "engine_without_folders"])
def test_a_folder_start_refused_before_any_request_says_why_in_its_childs_notice(tmp_path, monkeypatch, cause):
    """A scheduled folder that is gone by its start fails its validation before any request: the producer says its
    working folder was not prepared, and the refused child's notice says that, never an unavailable route or another
    model. An engine that cannot run folder work at all refuses with the same code and keeps the route's words and
    the alternatives: the notice follows what the producer established, not the code's name."""
    from types import SimpleNamespace

    from ouroboros import subagent_bootstrap, subagent_runtime
    from ouroboros.agent_dispatch import executor_blocked_outcome
    from ouroboros.gateways import claudexor
    from ouroboros.subagents import SubagentExecutorResolution

    ctx, target = context(tmp_path, monkeypatch)
    engine = DirectoryEngine(target, "copy")
    if cause == "folder_gone":
        target.rmdir()
    else:
        served = engine.agent_capabilities()
        monkeypatch.setattr(engine, "agent_capabilities", lambda: {**served, "mutability": {"workspaceKinds": ["git"]}})
    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *a, **k: engine)
    refused = delegate._delegate_start(ctx, "edit documents", directory_strategy="copy", scope_paths=["docs"])
    payload = json.loads(refused.text)
    assert (payload["reason"], payload["definitely_unrun"], engine.posts) == (
        "directory_execution_unavailable", True, []), payload
    assert payload.get("workspace_unprepared") is (True if cause == "folder_gone" else None), payload
    monkeypatch.setattr(subagent_runtime, "exact_start", lambda *_a, **_k: refused)
    monkeypatch.setattr(subagent_runtime, "current_subagent_alternatives",
                        lambda _selected: [{"subagent_id": "helper-b"}])
    child, task = SimpleNamespace(task_id="child"), {"configured_subagent": {"selected_subagent_id": "row-a"}}
    assert subagent_bootstrap._pre_start_leaf(child, task, {}) == ""  # a definite refusal: the child ends unrun
    text, usage = executor_blocked_outcome(SubagentExecutorResolution("harness", "blocked", reason=payload["reason"]),
                                           availability=task["subagent_availability"], task_id="child")
    if cause == "folder_gone":
        assert ("could not prepare its working folder (directory_execution_unavailable), so no request to start its "
                "model was sent") in text and "helper-b" not in text, text
        assert usage["reason_code"] == "subagent_workspace_unprepared"
    else:
        assert "its route cannot run: directory_execution_unavailable" in text and '"helper-b"' in text, text
        assert usage["reason_code"] == "subagent_executor_unavailable"


def test_a_request_recorded_in_its_own_spelling_replays_unchanged(tmp_path, monkeypatch):
    """A start an earlier host recorded with ``./docs`` keeps its body: a retry replays the recorded request and
    key byte for byte, because the engine may already hold that exact request; only new starts take the spelling."""
    from ouroboros import delegate_directory
    from ouroboros.gateways import claudexor

    ctx, target = context(tmp_path, monkeypatch)
    engine = DirectoryEngine(target, "copy")

    def start(request, *, idempotency_key):
        engine.posts.append((request, idempotency_key))
        if len(engine.posts) == 1:
            raise claudexor.ClaudexorUnavailable("daemon_unreachable", "response lost")
        return {"runId": "directory-run"}

    monkeypatch.setattr(engine, "start_run", start)
    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *a, **k: engine)
    with monkeypatch.context() as earlier_host:  # its paths went out as written
        earlier_host.setattr(delegate_directory, "engine_scope_path", lambda path: path, raising=False)
        lost = json.loads(delegate._delegate_start(ctx, "edit documents", directory_strategy="copy",
                                                   scope_paths=["./docs"]).text)
    token = lost["pending_invocation_id"]
    recorded = custody.invocation_record(ctx.drive_root, token)["request"]
    assert recorded["execution"]["scopePaths"] == ["./docs"]
    retried = json.loads(delegate._delegate_start(ctx, "edit documents", retry_of=token).text)
    assert retried["status"] == "started", retried
    assert engine.posts[1] == engine.posts[0] and engine.posts[1][1] == token
    assert engine.posts[1][0]["execution"]["scopePaths"] == ["./docs"]
    assert custody.invocation_record(ctx.drive_root, token)["request"] == recorded


def _git_workspace_start(tmp_path, monkeypatch, case, **options):
    """Start one write-capable child against a fresh Git workspace."""
    import subprocess

    from ouroboros.gateways import claudexor

    root = tmp_path / case
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(root / "snaps"))
    ctx, target = context(root, monkeypatch)
    subprocess.run(["git", "init"], cwd=str(target), capture_output=True, check=True)
    engine = DirectoryEngine(target, "direct")
    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda *a, **k: engine)
    delegate._CUSTODY.clear()
    payload = json.loads(delegate._delegate_start(ctx, "edit documents", **options).text)
    delegate._CUSTODY.clear()
    return payload, engine


@pytest.mark.parametrize("kind", ["investigation", "readonly", "writer"])
def test_only_an_investigation_start_says_its_copy_is_evidence_only(tmp_path, monkeypatch, kind):
    """Nothing an investigation's private copy holds can land, so its start's receipt says so in place of a write
    root; a writing start keeps its write root and a plain read-only start says neither."""
    from tests.test_investigation_start_roots import _consumer, _project

    if kind == "writer":
        note = _git_workspace_start(tmp_path, monkeypatch, "omit")[0]["note"]
    else:
        _root, folder = _project(tmp_path)
        started = _consumer(tmp_path, monkeypatch, "workspace_write" if kind == "investigation" else "readonly",
                            workspace=folder)[2]()
        assert started["status"] == "started", started
        note = started["note"]
    said = ("investigation: evidence-only investigation in a private copy (execution_root) of authority_target_root: "
            "its captured changes are kept as evidence and never applied") in note
    assert said is (kind == "investigation"), note
    assert ("write root: private snapshot" in note) is (kind == "writer"), note


def test_a_git_workspace_treats_the_named_default_as_omission_and_still_refuses_real_geometry(
    tmp_path, monkeypatch,
):
    """#882 reaches the sibling refusal site too: a named default is not a request.

    A Git tree keeps its private-snapshot contract, so `copy` or a selected
    footprint is a genuine contradiction for a write-capable child there and stays
    a typed `definitely_unrun` refusal naming that contract. `direct` with nothing
    selected asks for nothing at all — it is the documented spelling of omitting
    both — so it takes the unchanged snapshot path omission takes instead of dying
    at the host's pre-start over a word that changed no behaviour.
    """
    # Each case gets its own folder and its own invocation, so identity fields
    # differ by construction; every OTHER key and value must match, including the
    # key set itself — that is what "took the omitted path" means here.
    per_case = ("root", "execution_root", "snapshot_id", "baseline_sha", "baseline_id",
                "baseline_manifest_read", "run_id", "invocation_id", "authority_target_root",
                "snapshot")  # the receipt's provisioning facts carry wall-clock seconds (#1241)
    import re

    # The note's receipt measures the host text sent, which names each case's own folder: only that count varies.
    compared = lambda payload: {key: ("<per-case identity>" if key in per_case else re.sub(
        r"host instructions \d+ chars", "host instructions N chars", value) if key == "note" else value)
                                for key, value in payload.items()}
    omitted, omitted_engine = _git_workspace_start(tmp_path, monkeypatch, "omit")
    assert omitted["status"] == "started" and omitted["baseline_id"], omitted
    for index, named_default in enumerate((
        {"directory_strategy": "direct"}, {"scope_paths": []},
        {"directory_strategy": "direct", "scope_paths": []},
    )):
        named, engine = _git_workspace_start(tmp_path, monkeypatch, f"named-{index}", **named_default)
        assert compared(named) == compared(omitted), named_default
        assert len(engine.posts) == len(omitted_engine.posts), named_default
    for index, geometry in enumerate((
        {"directory_strategy": "copy", "scope_paths": ["."]},
        {"scope_paths": ["src"]},
        {"directory_strategy": "snapshot"},  # a value outside the defaults, with no scope_paths passed
    )):
        refused, engine = _git_workspace_start(tmp_path, monkeypatch, f"geometry-{index}", **geometry)
        assert refused["status"] == "refused", geometry
        assert refused["reason"] == "directory_execution_unavailable"
        assert "Git workspaces keep their snapshot contract" in refused["detail"]
        # The repair names exactly the options in the way, never a default the call did not ask for.
        assert refused["detail"].endswith(("Omit directory_strategy and scope_paths for this Git workspace.",
                                           "Omit scope_paths for this Git workspace.",
                                           "Omit directory_strategy for this Git workspace.")[index])
        assert refused["definitely_unrun"] is True
        assert engine.posts == []


def entry(ctx, target, strategy):
    return custody.RunCustody(run_id="directory-run", task_id=ctx.task_id, route_id="some-route",
                             target_root=str(target), settled=True, access="workspace_write",
                             resource_ref={"workspace_kind": "directory", "strategy": strategy, "scopePaths": ["."]})


@pytest.mark.parametrize("strategy", ["direct", "copy"])
def test_capture_reopen_and_disposition_use_complete_engine_bytes(tmp_path, monkeypatch, strategy):
    ctx, target = context(tmp_path, monkeypatch)
    engine = DirectoryEngine(target, strategy)
    held = entry(ctx, target, strategy)
    if strategy == "direct":
        (target / "out.bin").write_bytes(engine.body)
    captured = capture_directory_result(ctx.drive_root, held, engine)
    assert Path(captured["file_outputs"][1]["path"]).read_bytes() == engine.body
    assert capture_directory_result(ctx.drive_root, held, engine) == captured
    response = json.loads(integrate_directory_result(ctx, held, "apply", "accepted", engine))
    assert response["status"] == "applied"
    assert (target / "out.bin").read_bytes() == engine.body
    assert len(engine.applies) == (1 if strategy == "copy" else 0)
    assert not (target / ".git").exists()


def test_discard_is_engine_disposition_not_fake_apply(tmp_path, monkeypatch):
    ctx, target = context(tmp_path, monkeypatch)
    engine, held = DirectoryEngine(target), entry(ctx, target, "copy")
    response = json.loads(integrate_directory_result(ctx, held, "reject", "not selected", engine))
    assert response["status"] == "rejected" and held.patch_disposed == "rejected"
    assert engine.decisions[0][0] == {"action": "discard"}
    assert not engine.applies and not (target / "out.bin").exists()


def test_lost_apply_leaves_existing_intent_pending(tmp_path, monkeypatch):
    ctx, target = context(tmp_path, monkeypatch)
    engine, held = DirectoryEngine(target, lost_apply=True), entry(ctx, target, "copy")
    capture_directory_result(ctx.drive_root, held, engine)  # the body's capture, before the decision (#1969)
    with pytest.raises(OSError, match="response lost"):
        integrate_directory_result(ctx, held, "apply", "accepted", engine)
    assert held.patch_apply_pending and not held.patch_disposed
    assert (target / "out.bin").read_bytes() == engine.body
    assert "APPLY_AMBIGUOUS" in integrate_directory_result(ctx, held, "apply", "", engine)
    assert len(engine.applies) == 1
    response = json.loads(integrate_directory_result(ctx, held, "apply", "", engine, acknowledge_ambiguous=True))
    assert response["status"] == "applied"
    assert engine.applies[0] == engine.applies[1]


def test_selected_apply_keeps_remaining_results_undisposed(tmp_path, monkeypatch):
    ctx, target = context(tmp_path, monkeypatch)
    engine, held = DirectoryEngine(target), entry(ctx, target, "copy")
    capture_directory_result(ctx.drive_root, held, engine)  # the body's capture, before the decision (#1969)
    get_run = engine.get_run

    def partially_delivered(run_id):
        detail = get_run(run_id)
        detail["summary"]["result"]["applyState"] = "not_applied"
        return detail

    monkeypatch.setattr(engine, "get_run", partially_delivered)
    response = json.loads(integrate_directory_result(
        ctx, held, "apply", "selected output", engine, paths=["out.bin"]))
    assert response["status"] == "partially_applied"
    assert response["engine_receipt"]["appliedPaths"] == ["out.bin"]
    assert (target / "out.bin").read_bytes() == engine.body
    assert not held.patch_disposed and not held.patch_apply_pending


def test_registered_integration_tool_accepts_selected_paths():
    from ouroboros.tools.subagent_integration import get_tools
    entry = next(item for item in get_tools() if item.name == "integrate_delegated_patch")
    assert entry.handler.__defaults__ is not None
    assert "paths" in __import__("inspect").signature(entry.handler).parameters


def test_lost_start_replays_original_processing_facts_after_setting_changes(tmp_path, monkeypatch):
    from ouroboros.gateways import claudexor

    ctx, target = context(tmp_path, monkeypatch)
    engine = DirectoryEngine(target)
    capabilities = engine.agent_capabilities
    monkeypatch.setattr(engine, "agent_capabilities", lambda: {
        **capabilities(), "harnesses": [{**row, "processingPreferences": ["fast", "economy"]}
                                       for row in capabilities()["harnesses"]]})
    prepare_actor = delegate.prepare_delegate_start_actor
    preference = "economy"

    # The setting that changes is the row's own tier: the history's identity (`row_processing`, #3426), which this
    # run also asks for (`processing_preference`). The replay keeps the original in both.
    def actor(*args, **kwargs):
        captured, refusal = prepare_actor(*args, **kwargs)
        return {**captured, "processing_preference": preference, "row_processing": preference}, refusal

    def start(request, *, idempotency_key):
        engine.posts.append((request, idempotency_key))
        if len(engine.posts) == 1:
            raise claudexor.ClaudexorUnavailable("daemon_unreachable", "response lost")
        return {"runId": "directory-run"}

    monkeypatch.setattr(delegate, "prepare_delegate_start_actor", actor)
    monkeypatch.setattr(engine, "start_run", start)
    monkeypatch.setattr(claudexor, "ClaudexorGateway", lambda: engine)
    lost = json.loads(delegate._delegate_start(ctx, "edit documents", directory_strategy="copy", scope_paths=["."]).text)
    token = lost["pending_invocation_id"]
    original = custody.invocation_record(ctx.drive_root, token)["processing"]
    assert original["requested"] == original["submitted"] == "economy"
    preference = "fast"
    retried = json.loads(delegate._delegate_start(ctx, "edit documents", retry_of=token).text)
    assert retried["status"] == "started" and retried["processing"] == original
    assert engine.posts[0] == engine.posts[1]
    assert engine.posts[1][0]["processingPreference"] == "economy"
    held = custody.replay(ctx.drive_root)["directory-run"]
    assert held.processing_preference == held.row_processing == "economy"
    assert held.effort == engine.posts[1][0].get("effort", "")
    from ouroboros.subagent_history import record_session_execution, subagent_last_delegation
    monkeypatch.setattr(custody, "invocation_record", lambda *_a, **_kw: pytest.fail("history scanned an invocation"))
    record_session_execution(ctx.drive_root, held,
        {"summary": {"state": "succeeded", "finishedAt": "2099-01-01T00:00:00Z"}}, {})
    assert subagent_last_delegation(ctx.drive_root)["identity"]["processing_preference"] == "economy"


@pytest.mark.parametrize('access', ['workspace_write', 'full'])
def test_research_folder_uses_copy_retains_evidence_and_never_applies(tmp_path, monkeypatch, access):
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.gateways import claudexor
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive
    from ouroboros.tools.subagent_integration_delegated import _delegated_disposition_refusal
    import tests._delegated_transport_shared as shared

    ctx, target = context(tmp_path, monkeypatch)
    ctx.task_constraint = TaskConstraint(mode='local_readonly_subagent')
    engine = DirectoryEngine(target, 'copy')
    engine.profiles = ('readonly', 'workspace_write', 'full')
    monkeypatch.setattr(engine, 'ensure_full_access', lambda root: None, raising=False)
    snapshot = shared._transport_snapshot
    monkeypatch.setattr(shared, '_transport_snapshot', lambda route: {**snapshot(route), 'access': access})
    monkeypatch.setattr(claudexor, 'ClaudexorGateway', lambda *a, **k: engine)
    result = json.loads(delegate._delegate_start(ctx, 'Investigate these documents').text)
    assert result['status'] == 'started', result
    wire, key = engine.posts[0]
    assert wire['access'] == access and wire['execution']['workspaceKind'] == 'directory'
    assert wire['execution']['isolation'] == 'envelope' and wire['execution']['scopePaths'] == ['.']
    held = custody.replay(ctx.drive_root)['directory-run']
    assert held.authority_source == 'investigation' and held.resource_ref['strategy'] == 'copy'
    held.settled = True
    captured = capture_terminal_patch_for_drive(ctx.drive_root, held, gateway=engine)
    assert captured['disposition'] == 'evidence_retained'
    assert not engine.applies and not (target / 'out.bin').exists()
    assert 'INVESTIGATION_EVIDENCE' in _delegated_disposition_refusal(custody.OWNED, held, held.run_id)
    assert engine.decisions[0][0] == {'action': 'discard'}
    assert not custody.undisposed_patches(ctx.drive_root, {held.run_id: held})


def test_research_folder_cannot_select_direct_writes(tmp_path, monkeypatch):
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.gateways import claudexor

    ctx, target = context(tmp_path, monkeypatch)
    ctx.task_constraint = TaskConstraint(mode='local_readonly_subagent')
    engine = DirectoryEngine(target, 'copy')
    monkeypatch.setattr(claudexor, 'ClaudexorGateway', lambda *a, **k: engine)
    refused = json.loads(delegate._delegate_start(ctx, 'Investigate', directory_strategy='direct').text)
    assert refused['status'] == 'refused' and refused['definitely_unrun']
    assert refused['reason'] == 'directory_execution_unavailable'
    assert not engine.posts


class _NoProductEngine(DirectoryEngine):
    """A finished run whose engine answer carries no file work product."""

    state = "succeeded"

    def get_run(self, rid):
        return {"summary": {"state": self.state, "result": {"applyState": "not_applied"}}}


@pytest.mark.parametrize(("decision", "strategy"), [("apply", "direct"), ("reject", "copy")])
def test_a_finished_run_without_file_work_product_is_finished_with_no_changes(tmp_path, monkeypatch, strategy, decision):
    """VERIFY_SWEEPS S3: such a run stayed collection-pending, re-collected every sweep pass
    (a daemon read, a capture attempt, a money read) because the engine's final answer was
    kept as a retryable capture failure."""
    from ouroboros.delegate_custody_current import collection_pending

    ctx, target = context(tmp_path, monkeypatch)
    engine, held = _NoProductEngine(target, strategy), entry(ctx, target, strategy)
    captured = capture_directory_result(ctx.drive_root, held, engine)
    assert captured["status"] == "ready" and captured["no_changes"] is True and captured["file_outputs"] == []
    assert held.patch_captured and capture_directory_result(ctx.drive_root, held, engine) == captured
    held.terminal_source = {"sha256": "t"}  # every other collection duty done: only the capture was open
    held.ledger_recorded = held.output_complete = True
    held.output_source, held.output_terminal_sha = "final/answer.md", "t"
    assert not collection_pending(held)
    response = json.loads(integrate_directory_result(ctx, held, decision, "nothing to take", engine))
    assert response["status"] == ("applied" if decision == "apply" else "rejected")
    assert held.patch_disposed == response["status"] and not engine.applies
    assert engine.decisions == ([] if strategy == "direct" else [({"action": "discard"}, engine.decisions[0][1])])


@pytest.mark.parametrize("strategy", ["direct", "copy"])
def test_an_unsuccessful_run_without_file_work_product_is_never_reported_as_no_changes(tmp_path, monkeypatch, strategy):
    """Absence after a failed run proves nothing: its capture is closed (no sweep redo), Apply applies
    nothing and keeps the engine copy, and only Reject releases it."""
    ctx, target = context(tmp_path, monkeypatch)
    engine, held = _NoProductEngine(target, strategy), entry(ctx, target, strategy)
    engine.state = "failed"
    captured = capture_directory_result(ctx.drive_root, held, engine)
    assert captured["status"] == "ready" and captured["no_changes"] is False and captured["work_product"] == "absent"
    assert "changes, if any, were not captured" in captured["note"]
    assert ("already in the folder" in captured["note"]) is (strategy == "direct")
    refused = integrate_directory_result(ctx, held, "apply", "take it", engine)
    assert refused.startswith("⚠️ INTEGRATE_DELEGATED_NOTHING_CAPTURED") and not engine.decisions and not engine.applies
    assert not held.patch_disposed
    response = json.loads(integrate_directory_result(ctx, held, "reject", "nothing to take", engine))
    assert response["status"] == "rejected" and held.patch_disposed == "rejected" and not engine.applies
    assert engine.decisions == ([] if strategy == "direct" else [({"action": "discard"}, engine.decisions[0][1])])


UNCHANGED, TWIN = (b"same bytes\n", 0o644), (b"same bytes\n", 0o755)
OLD, NEW = (b"old\x00" * 64, 0o644), (b"new\xff" * 64, 0o644)
# One unchanged file, its bytes again at another path and mode, distinct content, a shared preimage.
FILES = [("a/unchanged.txt", UNCHANGED, UNCHANGED), ("b/twin.sh", None, TWIN),
         ("c/edited.bin", OLD, NEW), ("d/removed.bin", OLD, None)]


class _CutStream(httpx.SyncByteStream):
    def __init__(self, head):
        self.head = head

    def __iter__(self):
        yield self.head
        raise httpx.ReadError("connection closed mid-body")


class ContentEngine(DirectoryEngine):
    """The engine's complete manifest shape with content objects at ``final/files/content/<hex>``.

    Artifact bytes stream through the real gateway reader over an HTTP transport that
    records every request; apply delivers the selected rows' postimages. ``plain_record`` writes the delivery
    record's names plain, as the tagged producer's serializer (yaml 2.9.1 ``stringify``, YAML 1.2 core schema)
    writes every name that needs no quoting there; ``record`` serves that record's text verbatim instead."""

    def __init__(self, target, strategy, files):
        from ouroboros.gateways.claudexor import ClaudexorGateway, DaemonEndpoint

        super().__init__(target, strategy)
        self.objects, self.requests, self.faults, self.delivered, self.plain_record = {}, [], {}, set(), False
        self.record = None
        self.manifest["entries"] = [{"path": path, "before": self.state(before, strategy == "copy"),
                                     "after": self.state(after, True)} for path, before, after in files]
        self.raw = json.dumps(self.manifest).encode()
        self.objects["final/files/manifest.json"] = self.raw
        self.wire = ClaudexorGateway(DaemonEndpoint("127.0.0.1", 1, "offline"))
        self.wire._client.close()
        self.wire._client = httpx.Client(base_url="http://127.0.0.1:1", transport=httpx.MockTransport(self.serve))

    def state(self, side, retained):
        if side is None:
            return None
        if side[0] == "dir":  # a folder: the manifest records its mode only
            return {"kind": "directory", "mode": side[1]}
        if side[0] == "link":  # a symbolic link: its target text only
            return {"kind": "symlink", "target": side[1]}
        digest = sha256(side[0]).hexdigest()
        self.objects[f"final/files/content/{digest}"] = side[0]
        return {"kind": "file", "sha256": "sha256:" + digest, "sizeBytes": len(side[0]), "mode": side[1],
                **({"artifactPath": f"final/files/content/{digest}"} if retained else {})}

    def serve(self, request):
        import yaml

        path = request.url.path.split("/artifacts/", 1)[1]
        self.requests.append(path)
        body, fault = self.objects.get(path), self.faults.get(path)
        if path == "final/delivery_state.yaml" and self.delivered:  # the run's delivery record, as 6.6.0 keeps it
            rid = request.url.path.split("/runs/", 1)[1].split("/", 1)[0]
            listed = sorted(self.delivered)  # "renamed": a name the route's masking rewrote; "short": one left out
            listed = ["[REDACTED]", *listed[1:]] if fault == "renamed" else listed[:-1] if fault == "short" else listed
            state = self.get_run(rid)["summary"]["result"]["applyState"]
            if self.plain_record:
                body = ("appliedPaths:\n" + "".join(f"  - {name}\n" for name in listed)
                        + f"applyState: {state}\ndeliveredAt: null\n").encode()
            else:
                body = yaml.safe_dump({"applyState": state, "appliedPaths": listed, "deliveredAt": None}).encode()
            body = body if self.record is None else self.record.encode()
        if fault == "too_large":  # the route serves at most 4 MiB of text
            return httpx.Response(413, json={"error": "artifact is 4194305 bytes (limit 4194304)", "bytes": 4194305})
        if body is None or fault == "unavailable":
            return httpx.Response(404, json={"code": "artifact_not_found", "message": "no such artifact"})
        if fault == "corrupt":
            return httpx.Response(200, content=body[:-1] + bytes([body[-1] ^ 1]))
        if fault == "truncated":
            return httpx.Response(200, stream=_CutStream(body[:len(body) // 2]))
        return httpx.Response(200, content=body)

    def stream_run_artifact(self, rid, path, sink, *, expected=None):
        return self.wire.stream_run_artifact(rid, path, sink, expected=expected)

    def get_run(self, rid):  # applied once every recorded change is covered, as the engine's delivery state reads
        detail = super().get_run(rid)
        complete = self.delivered >= {row["path"] for row in self.manifest["entries"] if row["before"] != row["after"]}
        detail["summary"]["result"]["applyState"] = "applied" if complete else "not_applied"
        detail["summary"]["runId"] = rid
        return detail

    def get_run_artifact(self, rid, path):  # through the real gateway's run-artifact read
        return self.wire.get_run_artifact(rid, path)

    def apply_run(self, rid, request, *, idempotency_key):
        self.applies.append(idempotency_key)
        chosen = request.get("paths") or [row["path"] for row in self.manifest["entries"] if row["before"] != row["after"]]
        for row in self.manifest["entries"]:
            if row["path"] in chosen:
                destination = self.target / row["path"]
                destination.parent.mkdir(parents=True, exist_ok=True)
                if row["after"]:
                    destination.write_bytes(self.objects[row["after"]["artifactPath"]])
                else:
                    destination.unlink(missing_ok=True)
        self.delivered.update(chosen)
        return {"applied": True, "refused": False, "appliedPaths": chosen, "treeMutated": True}


def _retained(drive, held):
    cap = custody.delegated_capture_dir(drive, held.task_id, held.run_id)
    return cap, {path.name: (path.stat().st_ino, path.stat().st_mode, path.stat().st_mtime_ns, path.read_bytes())
                 for path in cap.iterdir()}


@pytest.mark.parametrize("strategy", ["direct", "copy"])
def test_one_capture_fetches_and_keeps_each_content_identity_once(tmp_path, monkeypatch, strategy):
    from ouroboros.artifacts import ArtifactIdentityError

    ctx, target = context(tmp_path, monkeypatch)
    engine, held = ContentEngine(target, strategy, FILES), entry(ctx, target, strategy)
    captured = capture_directory_result(ctx.drive_root, held, engine)
    cap, _ = _retained(ctx.drive_root, held)
    sides = [(row["path"], side, row[side]) for row in engine.manifest["entries"] for side in ("before", "after")
             if row[side] and "artifactPath" in row[side]]  # a live run's preimages have no engine bytes
    outputs = captured["file_outputs"][1:]
    assert [(row["source_path"], row["side"]) for row in outputs] == [(path, side) for path, side, _ in sides]
    for row, (_, _, state) in zip(outputs, sides):
        assert ("sha256:" + row["sha256"], row["size"]) == (state["sha256"], state["sizeBytes"]) and row["immutable"]
        assert sha256((cap / row["name"]).read_bytes()).hexdigest() == row["sha256"]
    objects = {state["artifactPath"] for _, _, state in sides}
    assert sorted(engine.requests) == sorted(["final/files/manifest.json", *objects])
    kept = {row["name"] for row in outputs}
    assert len(kept) == len(objects) == (3 if strategy == "copy" else 2)
    assert {path.name for path in cap.iterdir()} == {"engine-files-manifest.json", "workspace_patch.json", *kept}
    assert (cap / "engine-files-manifest.json").read_bytes() == engine.raw  # every entry and mode, exactly
    for name in kept:  # one plain file each: no link to another path, no mode from any row
        assert (cap / name).stat().st_nlink == 1 and not (cap / name).stat().st_mode & 0o111
    engine.requests.clear()
    assert capture_directory_result(ctx.drive_root, held, engine) == captured and not engine.requests
    (cap / outputs[0]["name"]).write_bytes(b"changed after capture\n")
    with pytest.raises(ArtifactIdentityError):
        capture_directory_result(ctx.drive_root, held, engine)


def test_partial_apply_and_consumer_copies_leave_shared_content_unchanged(tmp_path, monkeypatch):
    from ouroboros.artifacts import copy_artifact_file

    ctx, target = context(tmp_path, monkeypatch)
    engine, held = ContentEngine(target, "copy", FILES), entry(ctx, target, "copy")
    shared = capture_directory_result(ctx.drive_root, held, engine)["file_outputs"][1]
    cap, before = _retained(ctx.drive_root, held)
    copy = tmp_path / "user" / "twin.sh"
    copy_artifact_file(cap / shared["name"], copy, expected=shared)
    copy.write_bytes(b"the owner's own edit\n")
    partial = json.loads(integrate_directory_result(ctx, held, "apply", "twin only", engine, paths=["b/twin.sh"]))
    assert partial["status"] == "partially_applied" and not held.patch_disposed
    assert (target / "b/twin.sh").read_bytes() == TWIN[0] and not (target / "a/unchanged.txt").exists()
    assert _retained(ctx.drive_root, held)[1] == before
    rest = json.loads(integrate_directory_result(ctx, held, "apply", "the rest", engine))
    assert rest["status"] == "applied" and held.patch_disposed == "applied"
    assert not (target / "a/unchanged.txt").exists()  # an unchanged entry is never delivered
    assert (target / "c/edited.bin").read_bytes() == NEW[0] and not (target / "d/removed.bin").exists()
    assert _retained(ctx.drive_root, held)[1] == before


OLD3, NEW3 = (b"original\n", 0o644), (b"edited by the run\n", 0o644)
CREATED, LAST = (b"created by the run\n", 0o644), (b"last of the run\n", 0o644)
PARTIAL = [("edited.txt", OLD3, NEW3), ("created.txt", None, CREATED), ("later/last.txt", None, LAST)]


class RefusingEngine(ContentEngine):
    """The engine's apply journal and file delivery in miniature (released 6.6.0), counting every real write.

    A repeated key answers its first outcome, a refusal too, without effects, and one whose command never
    completed answers that it is still in progress. Before any write a request is checked as the engine's verification
    copy checks it (``finalVerifyFiles``: the manifest's original states, the selected changes made there, a folder
    before what lies in it): a selected change below a file that no selected change makes a folder, or below a link of
    the original at all (its preimage is read through no link, ``workspaceFilePath``), refuses the whole request,
    writing nothing; a link still standing in the source folder above one fails the request before that check, the
    route's error with no receipt. Links are modeled there, never made on disk. A delivery skips an entry already
    holding its result,
    refuses before writing when an entry to write differs from its preimage, writes shallow paths first (making
    the missing folders above each first, whatever their entries say) and stops for want of room after ``room``
    writes, naming where: on a file's bytes, the folders above it already made, or (``parent_full``) on making
    them. A folder and a file trading places lose their original first: at ``half`` the delivery stops right
    after, naming that path for want of room or (``half_typed`` false) a permission error that names none; at
    ``chmod_fails`` a new folder is made and its mode cannot be set, a stop that names no path; ``lose_request``
    drops one request before the engine reads it. What a delivery covered (what it wrote or found held, nothing for a refusal that wrote nothing) accumulates as the
    engine's delivery record does, on the delivery or on a replay of its journaled receipt. ``receipt_lost``
    delivers and records the state but never saves the command's receipt; ``state_unrecorded`` journals the
    receipt and fails to record the state, answering HTTP 500 with the delivery's bounded facts. A wholly
    applied copy refuses its discard. ``folder`` adds the run's created folder entry."""

    def __init__(self, target, files=PARTIAL, room=2, folder=""):
        super().__init__(target, "copy", files)
        if folder:
            self.manifest["entries"].insert(0, {"path": folder, "before": None,
                                                "after": {"kind": "directory", "mode": 0o755}})
            self.raw = self.objects["final/files/manifest.json"] = json.dumps(self.manifest).encode()
        self.room, self.journal, self.writes, self.apply_requests, self.lose_reply = room, {}, Counter(), [], False
        self.half, self.half_typed, self.receipt_lost, self.state_unrecorded, self.in_progress = "", True, False, False, set()
        self.parent_full, self.chmod_fails, self.lose_request, self.links = False, "", False, {}
        for row in self.manifest["entries"]:  # the source folder holds every preimage
            if row["before"]:
                self.put(row, "before")

    def side(self, row, name):
        state = row[name]
        return None if state is None else ("directory",) if state["kind"] == "directory" else (
            "symlink", state["target"]) if state["kind"] == "symlink" else ("file", self.objects[state["artifactPath"]])

    def read(self, path):
        found = self.target / path
        return ("symlink", self.links[path]) if path in self.links else ("directory",) if found.is_dir() else (
            "file", found.read_bytes()) if found.is_file() else None

    def put(self, row, name):
        found, state = self.target / row["path"], self.side(row, name)
        found.parent.mkdir(parents=True, exist_ok=True)
        self.links.pop(row["path"], None)
        if found.is_dir() and state != ("directory",):
            found.rmdir()
        elif found.is_file() and state != ("file", found.read_bytes()):
            found.unlink()
        if state == ("directory",):
            found.mkdir(exist_ok=True)
        elif state is not None and state[0] == "symlink":  # modeled, never made on disk
            self.links[row["path"]] = state[1]
        elif state is not None:
            found.write_bytes(state[1])

    def apply_run(self, rid, request, *, idempotency_key):
        from ouroboros.gateways.claudexor import ClaudexorUnavailable

        self.applies.append(idempotency_key)
        if self.lose_request:  # the connection dropped before the engine read the request: nothing journaled
            self.lose_request = False
            raise OSError("connection reset before the request was read")
        if idempotency_key in self.in_progress:
            raise ClaudexorUnavailable("delivery_in_progress", "delivery with this Idempotency-Key is already in progress",
                                       status_code=409)
        if idempotency_key not in self.journal:
            self.apply_requests.append(deepcopy(request))
            receipt, covered = self.deliver(request.get("paths"))
            if self.receipt_lost:
                self.receipt_lost = False
                self.delivered.update(covered)
                self.in_progress.add(idempotency_key)
                raise ClaudexorUnavailable("delivery_receipt_unavailable",
                                           "delivery completed but its durable receipt could not be saved", status_code=500)
            self.journal[idempotency_key] = (receipt, covered)
            if self.state_unrecorded:
                self.state_unrecorded = False
                error = ClaudexorUnavailable("delivery_state_unavailable", "Files delivery: Applied. Separately, the run's "
                                             "result state could not be updated; repeat this request with the same "
                                             "Idempotency-Key to update it (no file is written again).", status_code=500)
                error.problem = {"code": "delivery_state_unavailable", "retryable": True, "context": {
                    "applied": receipt["applied"], "treeMutated": receipt["treeMutated"],
                    "appliedPaths": [path[:4] for path in receipt["appliedPaths"][:1]]}}  # bounded: list and names cut
                raise error
        receipt, covered = self.journal[idempotency_key]
        self.delivered.update(covered)
        if self.lose_reply:
            self.lose_reply = False
            raise OSError("response lost after application")
        return deepcopy(receipt)

    def decide_run(self, rid, request, *, idempotency_key):  # the engine discards only a copy not wholly applied
        from ouroboros.gateways.claudexor import ClaudexorUnavailable

        self.decisions.append((request, idempotency_key))
        if self.get_run(rid)["summary"]["result"]["applyState"] == "applied":
            raise ClaudexorUnavailable("http_409", "Only an unapplied copied files result or a kept stopped run can "
                                       "be discarded; direct effects remain in place", status_code=409)
        return {"accepted": True, "status": "discarded"}

    def unmade(self, selected):
        """The folder above a selected change where the verification copy holds a file or link, else "": a link of the
        original even when its own change is selected, as its preimages are read before any change is made."""
        rows, chosen = {row["path"]: row for row in self.manifest["entries"]}, {row["path"] for row in selected}
        for row in selected:
            parts = row["path"].split("/")
            for prefix in ("/".join(parts[:end]) for end in range(1, len(parts))):
                before = (rows.get(prefix) or {}).get("before")
                state = (rows.get(prefix) or {}).get("after" if prefix in chosen else "before")
                if (isinstance(before, dict) and before["kind"] == "symlink") or (
                        isinstance(state, dict) and state["kind"] != "directory"):
                    return prefix
        return ""

    def deliver(self, paths):
        from ouroboros.gateways.claudexor import ClaudexorUnavailable

        selected = [row for row in self.manifest["entries"] if row["before"] != row["after"] and (
            paths is None or any(row["path"] == chosen or row["path"].startswith(chosen + "/") for chosen in paths))]
        if through := [link for row in selected for link in self.links if row["path"].startswith(link + "/")]:
            # The target's preimages are read first, through no link: the route's error, no receipt.
            raise ClaudexorUnavailable("invalid_request", f"File ancestor is not a directory: {self.target / through[0]}",
                                       status_code=400)
        if blocked := self.unmade(selected):  # refused by its verification copy (``verifyAndDeliverFiles``)
            return {"mode": "apply", "applied": False, "refused": True, "treeMutated": False, "appliedPaths": [],
                    "detail": f"File ancestor is not a directory: {blocked}"}, []
        pending = sorted((row for row in selected if self.read(row["path"]) != self.side(row, "after")),
                         key=lambda row: row["path"].count("/"))
        stale = any(self.read(row["path"]) != self.side(row, "before") for row in pending)
        written, stopped, mutated, detail = [], [], False, "Target preimage changed" if stale else ""
        for row in [] if stale else pending:
            if row["path"] == self.half:  # its original goes first, then the new state cannot be made
                self.put({**row, "after": None}, "after")
                mutated, stopped = True, [row["path"]] if self.half_typed else []
                detail = "" if self.half_typed else f"EACCES: permission denied, mkdir '{self.target / row['path']}'"
                break
            parent = (self.target / row["path"]).parent
            if len(written) == self.room:  # no room: for its bytes once the folders above are made, or for those
                if row["after"] is not None and not self.parent_full and not parent.is_dir():
                    parent.mkdir(parents=True)
                    mutated = True
                stopped = [row["path"]]
                break
            if row["path"] == self.chmod_fails:  # the new folder is made, its mode cannot be set
                (self.target / row["path"]).mkdir(parents=True)
                mutated, detail = True, f"EPERM: operation not permitted, chmod '{self.target / row['path']}'"
                break
            self.put(row, "after")
            self.writes[row["path"]] += 1
            written.append(row["path"])
        refused = stale or bool(stopped) or bool(detail)
        covered = [*written, *(row["path"] for row in selected if row not in pending)] if written or not refused else []
        receipt = {"mode": "apply", "applied": not refused, "refused": refused, "treeMutated": bool(written) or mutated,
                   "appliedPaths": written, "alreadyApplied": not pending}
        if detail:
            receipt["detail"] = detail
        if stopped:
            receipt["refusal"] = {"code": "space_insufficient", "message": "no space left on device",
                                  "paths": stopped, "pathCount": 1}
        return receipt, covered


def test_after_a_refusal_a_lost_reply_still_reconciles_only_under_its_own_request(tmp_path, monkeypatch):
    ctx, target = context(tmp_path, monkeypatch)
    engine, held = RefusingEngine(target, room=1), entry(ctx, target, "copy")
    capture_directory_result(ctx.drive_root, held, engine)
    assert "APPLY_REFUSED" in integrate_directory_result(ctx, held, "apply", "", engine)
    assert held.patch_applied_paths == ["edited.txt"] and not held.patch_apply_pending
    engine.room, engine.lose_reply = 5, True
    with pytest.raises(OSError, match="response lost"):
        integrate_directory_result(ctx, held, "apply", "", engine)
    assert held.patch_apply_pending and engine.apply_requests[-1]["paths"] == ["created.txt", "later/last.txt"]
    assert "APPLY_AMBIGUOUS" in integrate_directory_result(ctx, held, "apply", "", engine)
    assert "retry the original path selection" in integrate_directory_result(
        ctx, held, "apply", "", engine, acknowledge_ambiguous=True, paths=["created.txt"])
    final = json.loads(integrate_directory_result(ctx, held, "apply", "", engine, acknowledge_ambiguous=True))
    assert final["status"] == "applied" and final["engine_receipt"]["appliedPaths"] == ["created.txt", "later/last.txt"]
    first, lost, replayed = engine.applies
    assert replayed == lost != first and len(engine.apply_requests) == 2
    assert dict(engine.writes) == {"edited.txt": 1, "created.txt": 1, "later/last.txt": 1}


def test_an_unrecorded_refusal_reopens_its_intent_for_the_original_key_only(tmp_path, monkeypatch):
    ctx, target = context(tmp_path, monkeypatch)
    engine, held = RefusingEngine(target), entry(ctx, target, "copy")
    capture_directory_result(ctx.drive_root, held, engine)
    emit = custody.emit
    monkeypatch.setattr(custody, "emit", lambda root, kind, payload, **options: (
        kind != custody.PATCH_APPLY_RESOLVED and emit(root, kind, payload, **options)))
    unrecorded = integrate_directory_result(ctx, held, "apply", "", engine)
    assert unrecorded.startswith("⚠️ INTEGRATE_DELEGATED_APPLY_REFUSED:") and "could not be saved" in unrecorded
    assert held.patch_apply_pending and held.patch_applied_paths == []
    monkeypatch.setattr(custody, "emit", emit)
    assert "APPLY_AMBIGUOUS" in integrate_directory_result(ctx, held, "apply", "", engine)
    answered = integrate_directory_result(ctx, held, "apply", "", engine, acknowledge_ambiguous=True)
    assert "APPLY_REFUSED" in answered and "could not be saved" not in answered
    assert engine.applies == [engine.applies[0]] * 2 and len(engine.apply_requests) == 1
    assert held.patch_applied_paths == ["created.txt", "edited.txt"] and not held.patch_apply_pending
    engine.room = 5
    assert json.loads(integrate_directory_result(ctx, held, "apply", "", engine))["status"] == "applied"
    assert engine.apply_requests[-1]["paths"] == ["later/last.txt"]
    assert dict(engine.writes) == {"edited.txt": 1, "created.txt": 1, "later/last.txt": 1}


UNCHANGED = ("later/kept.txt", (b"never changed\n", 0o644), (b"never changed\n", 0o644))


def test_folder_selectors_check_rights_on_what_the_engine_may_change_and_unrecorded_paths_refuse_first(
        tmp_path, monkeypatch):
    """A folder selector asks rights for each change under it and for every folder above one it writes, which the
    engine makes when missing then, ``later`` included though the capture showed it standing; never for an unchanged
    entry beside them, which the engine never writes."""
    from ouroboros import workspace_copies

    ctx, target = context(tmp_path, monkeypatch)
    standing = ("later", ("dir", 0o755), ("dir", 0o755))
    engine, held = RefusingEngine(target, files=[standing, *PARTIAL, UNCHANGED], room=5), entry(ctx, target, "copy")
    capture_directory_result(ctx.drive_root, held, engine)
    checked, forbidden = [], {"later/last.txt", "later/kept.txt"}
    monkeypatch.setattr(workspace_copies, "copy_apply_refusal", lambda ctx, target, touched: (
        checked.append(list(touched)) or ", ".join(sorted(forbidden & set(touched)))))
    refused = integrate_directory_result(ctx, held, "apply", "", engine, paths=["later"])
    assert refused.startswith("⚠️ INTEGRATE_TARGET_FORBIDDEN:") and refused.endswith("later/last.txt")
    assert checked == [["later", "later/last.txt"]] and engine.applies == [] and not held.patch_apply_pending
    forbidden.discard("later/last.txt")  # the unchanged file beside the change stays forbidden: it is never written
    unknown = integrate_directory_result(ctx, held, "apply", "", engine, paths=["later", "nowhere"])
    assert unknown.startswith("⚠️ TOOL_ARG_ERROR") and unknown.endswith("no recorded change: nowhere.")
    assert engine.applies == [] and not held.patch_apply_pending
    partial = json.loads(integrate_directory_result(ctx, held, "apply", "", engine, paths=["later"]))
    assert partial["status"] == "partially_applied" and engine.apply_requests == [
        {"target": {"kind": "original_project"}, "mode": "apply", "paths": ["later"]}]
    assert dict(engine.writes) == {"later/last.txt": 1}


def older_key(held, engine, request):
    """The key a host before attempt numbering minted for REQUEST: the body's digest, naming no attempt."""
    return sha256(json.dumps([held.run_id, sha256(engine.raw).hexdigest(), request], sort_keys=True).encode()).hexdigest()


def test_every_key_this_host_sends_names_its_attempt(tmp_path, monkeypatch):
    ctx, target = context(tmp_path, monkeypatch)
    engine, held = DirectoryEngine(target), entry(ctx, target, "copy")
    capture_directory_result(ctx.drive_root, held, engine)
    response = json.loads(integrate_directory_result(ctx, held, "apply", "", engine))
    whole = {"target": {"kind": "original_project"}, "mode": "apply"}
    assert response["status"] == "applied" and engine.applies == [older_key(held, engine, whole) + ":0"]


@pytest.mark.parametrize("dispatched", [False, True])
def test_an_older_open_intent_is_never_sent_and_reject_keeps_what_it_may_have_written(tmp_path, monkeypatch, dispatched):
    """An older host's open intent may never have reached the engine, where its key would start that apply now:
    no call sends it or rewrites its record, its files stay readable, and an acknowledged reject discards the rest."""
    ctx, target = context(tmp_path, monkeypatch)
    engine, held = RefusingEngine(target, room=5), entry(ctx, target, "copy")
    capture_directory_result(ctx.drive_root, held, engine)
    drive, request = custody.custody_root(ctx), {"target": {"kind": "original_project"}, "mode": "apply", "paths": ["edited.txt"]}
    original = older_key(held, engine, request)
    if dispatched:
        engine.apply_run(held.run_id, request, idempotency_key=original)  # it wrote edited.txt; the reply was lost
        (target / "edited.txt").write_bytes(OLD3[0])  # the owner put the original back
    assert custody.record_patch_apply_started(drive, held, target_root=str(target), apply_idempotency_key=original)
    rows = custody.custody_rows(drive)
    assert "An older Ouroboros recorded it" in integrate_directory_result(ctx, held, "apply", "", engine,
                                                                         paths=["edited.txt"])
    for paths in (["edited.txt"], None, ["created.txt"]):
        stopped = integrate_directory_result(ctx, held, "apply", "", engine, acknowledge_ambiguous=True, paths=paths)
        assert stopped.startswith("⚠️ INTEGRATE_DELEGATED_APPLY_AMBIGUOUS: an older Ouroboros"), stopped
        assert '"file_outputs"' in stopped and "manifest_read" in stopped
    assert custody.custody_rows(drive) == rows and held.patch_apply_pending and held.patch_apply_key == original
    assert len(engine.apply_requests) == int(dispatched) and (target / "edited.txt").read_bytes() == OLD3[0]
    assert "APPLY_AMBIGUOUS" in integrate_directory_result(ctx, held, "reject", "", engine)  # not acknowledged
    rejected = json.loads(integrate_directory_result(ctx, held, "reject", "", engine, acknowledge_ambiguous=True))
    assert rejected["status"] == "rejected" and "outcome is not recorded" in rejected["note"]
    assert held.patch_disposed == "rejected" and not held.patch_apply_pending and len(engine.decisions) == 1
    assert (target / "edited.txt").read_bytes() == OLD3[0] and dict(engine.writes) == ({"edited.txt": 1} if dispatched else {})


def test_an_older_refusal_without_its_paths_stops_every_apply_of_the_copy(tmp_path, monkeypatch):
    """An older host's refusal row names neither its key nor what it wrote: what remains is unknown for good,
    so no selection is sent, not even that request again, and reject keeps every file in the target."""
    ctx, target = context(tmp_path, monkeypatch)
    engine, held = RefusingEngine(target), entry(ctx, target, "copy")
    capture_directory_result(ctx.drive_root, held, engine)
    drive, request = custody.custody_root(ctx), {"target": {"kind": "original_project"}, "mode": "apply"}
    original = older_key(held, engine, request)
    engine.apply_run(held.run_id, request, idempotency_key=original)  # the older host's apply wrote two files
    assert custody.record_patch_apply_started(drive, held, target_root=str(target), apply_idempotency_key=original)
    assert custody.record_patch_apply_resolved(drive, held, reason="engine_refused")  # as that host recorded it
    assert held.patch_apply_unknown and not held.patch_apply_pending and held.patch_applied_paths == []
    (target / "edited.txt").write_bytes(OLD3[0])
    engine.room = 5
    for paths in (None, ["later/last.txt"]):
        for acknowledged in (False, True):
            assert "its records do not name every file those applies delivered" in integrate_directory_result(
                ctx, held, "apply", "", engine, paths=paths, acknowledge_ambiguous=acknowledged)
    assert len(engine.apply_requests) == 1 and engine.applies == [original]
    rejected = json.loads(integrate_directory_result(ctx, held, "reject", "", engine))
    assert rejected["status"] == "rejected" and "outcome is not recorded" in rejected["note"]
    assert (target / "edited.txt").read_bytes() == OLD3[0] and (target / "created.txt").exists()


def test_a_delivered_subset_applied_again_sends_nothing(tmp_path, monkeypatch):
    ctx, target = context(tmp_path, monkeypatch)
    engine, held = RefusingEngine(target, room=5), entry(ctx, target, "copy")
    capture_directory_result(ctx.drive_root, held, engine)
    first = json.loads(integrate_directory_result(ctx, held, "apply", "", engine, paths=["edited.txt"]))
    assert first["status"] == "partially_applied" and held.patch_applied_paths == ["edited.txt"]
    (target / "edited.txt").write_bytes(OLD3[0])  # the owner put the original back
    again = integrate_directory_result(ctx, held, "apply", "", engine, paths=["edited.txt"])
    assert again.startswith("⚠️ TOOL_ARG_ERROR") and "already delivered every selected change" in again
    assert len(engine.applies) == 1 and not held.patch_apply_pending
    assert dict(engine.writes) == {"edited.txt": 1} and (target / "edited.txt").read_bytes() == OLD3[0]


def test_an_unrecorded_partial_delivery_stays_open_for_its_own_request(tmp_path, monkeypatch):
    """A delivered subset whose record could not be saved keeps its intent open: an unacknowledged reject and
    any other selection refuse, and the same selection gets the engine's answer again without a second write."""
    ctx, target = context(tmp_path, monkeypatch)
    engine, held = RefusingEngine(target, room=5), entry(ctx, target, "copy")
    capture_directory_result(ctx.drive_root, held, engine)
    emit = custody.emit
    monkeypatch.setattr(custody, "emit", lambda root, kind, payload, **options: (
        kind != custody.PATCH_APPLY_RESOLVED and emit(root, kind, payload, **options)))
    unrecorded = integrate_directory_result(ctx, held, "apply", "", engine, paths=["edited.txt"])
    assert unrecorded.startswith("⚠️ INTEGRATE_DISPOSITION_UNWRITTEN:") and "stays open" in unrecorded
    assert held.patch_apply_pending and held.patch_applied_paths == []
    monkeypatch.setattr(custody, "emit", emit)
    for decision, paths, acknowledged in (("reject", None, False), ("apply", ["created.txt"], True)):
        refused = integrate_directory_result(ctx, held, decision, "", engine, acknowledge_ambiguous=acknowledged, paths=paths)
        assert refused.startswith("⚠️ INTEGRATE_DELEGATED_APPLY_AMBIGUOUS:"), refused
    answered = json.loads(integrate_directory_result(ctx, held, "apply", "", engine, acknowledge_ambiguous=True,
                                                     paths=["edited.txt"]))
    assert answered["status"] == "partially_applied" and held.patch_applied_paths == ["edited.txt"]
    assert not held.patch_apply_pending and engine.decisions == [] and len(engine.apply_requests) == 1
    assert dict(engine.writes) == {"edited.txt": 1}


def test_an_older_partial_delivery_names_only_its_writes_so_the_copy_sends_no_apply(tmp_path, monkeypatch):
    """An older host's partial delivery names what it wrote, never what it found already holding the run's result,
    and the engine it ran recorded no such files either, so what remains is not known: no apply is sent, acknowledged
    or not, even after the owner put the written file back; its files stay readable and reject keeps every file."""
    ctx, target = context(tmp_path, monkeypatch)
    engine, held, drive = RefusingEngine(target, room=5), entry(ctx, target, "copy"), custody.custody_root(ctx)
    assert custody.record_started(drive, held)  # durable rows, so the fold below sees this run
    assert custody.emit(drive, custody.SETTLED, {"run_id": held.run_id, "task_id": held.task_id, "state": "succeeded"})
    capture_directory_result(ctx.drive_root, held, engine)
    (target / "created.txt").write_bytes(CREATED[0])  # already in place when that older apply ran: never named
    request = {"target": {"kind": "original_project"}, "mode": "apply", "paths": ["edited.txt", "created.txt"]}
    original = older_key(held, engine, request)
    receipt = engine.apply_run(held.run_id, request, idempotency_key=original)
    assert receipt["appliedPaths"] == ["edited.txt"]  # its receipt names only the write
    assert custody.record_patch_apply_started(drive, held, target_root=str(target), apply_idempotency_key=original)
    assert custody.record_patch_apply_resolved(drive, held, reason="engine_partial_delivery", engine_receipt=receipt)
    folded = custody.replay(drive, rows=list(custody.custody_rows(drive)))[held.run_id]
    assert folded.patch_applied_paths == ["edited.txt"] and not folded.patch_apply_unknown
    assert folded.patch_delivery["older"] == [{"key": original, "written": ["edited.txt"]}]  # its key proves no request
    (target / "edited.txt").write_bytes(OLD3[0])  # the owner put the original back
    (target / "created.txt").unlink()  # and removed the file that apply found in place
    for selection in (None, ["later/last.txt"]):
        for acknowledged in (False, True):
            stopped = integrate_directory_result(ctx, folded, "apply", "", engine, paths=selection,
                                                 acknowledge_ambiguous=acknowledged)
            assert "its key proves no request" in stopped and '"file_outputs"' in stopped, stopped
    assert len(engine.apply_requests) == 1 and engine.applies == [original]
    rejected = json.loads(integrate_directory_result(ctx, folded, "reject", "", engine))
    assert rejected["status"] == "rejected" and "outcome is not recorded" in rejected["note"]
    assert (target / "edited.txt").read_bytes() == OLD3[0] and not (target / "created.txt").exists()
    assert dict(engine.writes) == {"edited.txt": 1}


def test_an_older_partial_delivery_whose_key_proves_its_request_continues(tmp_path, monkeypatch):
    """An older host's partial delivery whose intent key is the digest of exactly the files it wrote proves its
    request, and with it all that delivery covered: the next apply is a new attempt for the rest, and the file it
    wrote keeps the owner's later bytes."""
    ctx, target = context(tmp_path, monkeypatch)
    engine, held, drive = RefusingEngine(target, room=5), entry(ctx, target, "copy"), custody.custody_root(ctx)
    assert custody.record_started(drive, held)  # durable rows, so the fold below sees this run
    assert custody.emit(drive, custody.SETTLED, {"run_id": held.run_id, "task_id": held.task_id, "state": "succeeded"})
    capture_directory_result(ctx.drive_root, held, engine)
    request = {"target": {"kind": "original_project"}, "mode": "apply", "paths": ["edited.txt"]}
    original = older_key(held, engine, request)
    receipt = engine.apply_run(held.run_id, request, idempotency_key=original)
    assert custody.record_patch_apply_started(drive, held, target_root=str(target), apply_idempotency_key=original)
    assert custody.record_patch_apply_resolved(drive, held, reason="engine_partial_delivery", engine_receipt=receipt)
    folded = custody.replay(drive, rows=list(custody.custody_rows(drive)))[held.run_id]
    (target / "edited.txt").write_bytes(OLD3[0])  # the owner put the original back
    final = json.loads(integrate_directory_result(ctx, folded, "apply", "", engine))
    assert final["status"] == "applied" and engine.apply_requests[-1]["paths"] == ["created.txt", "later/last.txt"]
    assert engine.applies[-1].endswith(":0") and (target / "edited.txt").read_bytes() == OLD3[0]
    assert dict(engine.writes) == {"edited.txt": 1, "created.txt": 1, "later/last.txt": 1}


def test_a_copy_an_older_host_reduced_sends_nothing_after_its_last_key(tmp_path, monkeypatch):
    """Custody an older host reduced keeps only its last apply's key, never what an apply wrote: after it wrote
    edited.txt and the owner put that back, no selection is sent, acknowledged or not, and reject keeps the file."""
    from ouroboros.delegate_custody_current import _decode

    ctx, target = context(tmp_path, monkeypatch)
    engine, request = RefusingEngine(target), {"target": {"kind": "original_project"}, "mode": "apply"}
    original = older_key(entry(ctx, target, "copy"), engine, request)
    engine.apply_run("directory-run", request, idempotency_key=original)  # wrote two files, then ran out of room
    facts = {name: value for name, value in vars(entry(ctx, target, "copy")).items()
             if name not in ("patch_applied_paths", "patch_apply_refusals", "patch_apply_unknown")}
    held = _decode({**facts, "patch_apply_key": original})
    assert held.patch_apply_unknown and not held.patch_apply_pending
    assert not _decode(facts).patch_apply_unknown  # no apply attempted: nothing unknown, a new apply proceeds
    capture_directory_result(ctx.drive_root, held, engine)
    (target / "edited.txt").write_bytes(OLD3[0])  # the owner put the original back
    engine.room = 5
    for selection in (["later/last.txt"], ["edited.txt", "later/last.txt"], None):
        assert "an older Ouroboros" in integrate_directory_result(ctx, held, "apply", "", engine, paths=selection,
                                                                   acknowledge_ambiguous=True)
    assert len(engine.apply_requests) == 1 and engine.applies == [original]
    rejected = json.loads(integrate_directory_result(ctx, held, "reject", "", engine))
    assert rejected["status"] == "rejected" and (target / "edited.txt").read_bytes() == OLD3[0]
    assert dict(engine.writes) == {"edited.txt": 1, "created.txt": 1}


FOLDER = [("later/a.txt", None, (b"a\n", 0o644)), ("later/b.txt", None, (b"b\n", 0o644))]


@pytest.mark.parametrize("fault,code", [("corrupt", "artifact_integrity_error"), ("unavailable", "artifact_not_found"), ("truncated", "daemon_unreachable")])
def test_failures_of_repeated_content_stay_failures_and_a_new_capture_refetches(tmp_path, monkeypatch, fault, code):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    ctx, target = context(tmp_path, monkeypatch)
    engine, held = ContentEngine(target, "copy", FILES), entry(ctx, target, "copy")
    shared = engine.manifest["entries"][0]["after"]["artifactPath"]
    if fault == "size":  # a later row names the same digest with another size: never reused
        engine.manifest["entries"][1]["after"]["sizeBytes"] += 1
        engine.raw = engine.objects["final/files/manifest.json"] = json.dumps(engine.manifest).encode()
    else:
        engine.faults[shared] = fault
    with pytest.raises(ClaudexorUnavailable) as failed:
        capture_directory_result(ctx.drive_root, held, engine)
    assert failed.value.code == code
    cap, _ = _retained(ctx.drive_root, held)
    assert not held.patch_captured and not (cap / "workspace_patch.json").exists()
    assert engine.requests.count(shared) == (2 if fault == "size" else 1)
    assert not [path for path in cap.iterdir() if path.name.startswith(".")]
    engine.faults.clear()
    engine.requests.clear()
    if fault == "size":  # the manifest itself contradicts its bytes: every new capture fails alike
        with pytest.raises(ClaudexorUnavailable, match="differs from its captured manifest"):
            capture_directory_result(ctx.drive_root, held, engine)
        return
    captured = capture_directory_result(ctx.drive_root, held, engine)
    assert captured["status"] == "ready" and held.patch_captured
    assert engine.requests.count(shared) == 1 and len(engine.requests) == 4


def test_folder_investigation_parent(tmp_path, monkeypatch):
    from ouroboros.delegate_directory import capture_directory_result, directory_capture_block
    from ouroboros.delegate_registration_policy import INVESTIGATION_AUTHORITY

    ctx, target = context(tmp_path, monkeypatch)
    engine = DirectoryEngine(target, "copy")
    engine.manifest["entries"][0]["path"] = ".review-evidence/out.bin"
    engine.raw = json.dumps(engine.manifest).encode()
    held = entry(ctx, target, "copy")
    held.authority_source = INVESTIGATION_AUTHORITY
    receipt = capture_directory_result(ctx.drive_root, held, engine)
    result = directory_capture_block(ctx.drive_root, held, receipt)
    assert result["retained_bytes"] == sum(
        {f["path"]: f["size"] for f in result["file_outputs"] if f.get("side")}.values()
    )


@pytest.mark.parametrize("copied", [True, False], ids=["settings-copy", "mention"])
def test_investigation_keeps_the_public_file_and_receipts_the_private_one(tmp_path, monkeypatch, copied):
    from ouroboros import config, delegate_directory as directory
    from ouroboros.delegate_registration_policy import INVESTIGATION_AUTHORITY

    settings = {"MCP_SERVERS": [{"headers": {"X-Api-Key": "binary result"}}]}
    ctx, target = context(tmp_path, monkeypatch)
    # A copy of the settings file is private; a file that only mentions the header's value is the child's result.
    body = json.dumps(settings, indent=2).encode() if copied else b"\x00complete binary result\xff" * 1000
    engine = DirectoryEngine(target, "copy", body=body)
    held = entry(ctx, target, "copy")
    held.authority_source = INVESTIGATION_AUTHORITY
    monkeypatch.setattr(config, "load_settings", lambda **kw: settings)
    manifest = directory.capture_directory_result(ctx.drive_root, held, engine)
    if not copied:
        assert manifest.get("gaps", []) == [] and directory.directory_capture_block(
            ctx.drive_root, held, manifest)["retained_bytes"] == len(body)
        return
    assert manifest["gaps"] == [
        {
            "path": engine.manifest["entries"][0]["path"],
            "side": "after",
            "reason": "installation_settings",
            "size": len(engine.body),
        }
    ]
    assert all("side" not in f for f in manifest["file_outputs"])
    assert directory.directory_capture_block(ctx.drive_root, held, manifest)["retained_bytes"] == 0


def _clones(monkeypatch, *, refuse=lambda source: False):
    """``artifact_storage.clone_file`` as a real clone where this volume makes one and a byte copy where it cannot,
    the rest of ``clone_bytes`` itself, and the Linux capture's helper (``_FirstClones._ask``) answering through it in
    this process; returns the sources it was asked to clone (a folder's file into a folder of its own in custody
    staging, then that verified clone into the capture folder). ``refuse`` declines a clone."""
    import errno
    import shutil
    from ouroboros import artifact_storage

    asked, real = [], artifact_storage.clone_file

    def clone(source, destination, **kwargs):
        asked.append(Path(source))
        return not refuse(Path(source)) and (real(source, destination, **kwargs)
                                             or bool(shutil.copyfile(source, destination)))

    monkeypatch.setattr(artifact_storage, "clone_file", clone)
    monkeypatch.setattr(artifact_storage._FirstClones, "_ask", lambda self, source, destination: (
        0 if artifact_storage.clone_file(source, destination) else errno.EINVAL))
    return asked


def _left(ctx, held):
    """What a capture left beside the files it kept and in custody staging: any temporary of either."""
    from ouroboros.payload_release_state import staging_dir

    staging = staging_dir(ctx.drive_root)
    folder = custody.delegated_capture_dir(ctx.drive_root, held.task_id, held.run_id)
    return ([path.name for path in folder.iterdir() if path.name.startswith(".")]
            + (sorted(path.name for path in staging.iterdir()) if staging.is_dir() else []))


# A capture clones a folder's file only where ``artifact_storage.clone_supported`` says this platform can; elsewhere
# (Windows) it streams every file and stats, opens or stages nothing of the folder for a clone (proved on every host).
clone_host = pytest.mark.skipif(not artifact_storage.clone_supported(), reason="this platform streams every file")


@clone_host
@pytest.mark.parametrize("umask", [0o077, 0o022], ids=["umask077", "umask022"])
@pytest.mark.parametrize("strategy", ["copy", "direct"])
def test_an_unchanged_source_file_is_kept_as_its_verified_clone_with_a_fresh_writes_mode(
    tmp_path, monkeypatch, strategy, umask,
):
    """#4777: a file the run left as it was is kept as a clone of the folder's own file, its bytes verified against
    the manifest's identity, so the engine streams only its manifest. Until verified the clone is this user's alone
    (0600, in a 0700 folder of its own in custody staging); the kept copy has a fresh write's mode (its capture
    folder made earlier under another umask), never its source's."""
    import os
    import stat
    from ouroboros import artifact_storage, delegate_directory as directory
    from ouroboros.payload_release_state import staging_dir

    ctx, target = context(tmp_path, monkeypatch)
    body, source = b"an unchanged input\n" * 8192, target / "out.bin"
    source.write_bytes(body)
    source.chmod(0o640)
    asked, engine = _clones(monkeypatch), DirectoryEngine(target, strategy, body=body)
    read, scanned = directory.stream_artifact_file, []

    def scan(path, sink=None, **kwargs):  # the clone's one read, in its own folder in custody staging
        scanned.append((stat.S_IMODE(os.stat(path).st_mode), stat.S_IMODE(os.stat(Path(path).parent).st_mode)))
        return read(path, sink, **kwargs)

    monkeypatch.setattr(directory, "stream_artifact_file", scan)
    held = entry(ctx, target, strategy)
    custody.delegated_capture_dir(ctx.drive_root, held.task_id, held.run_id).mkdir(parents=True)
    previous = os.umask(umask)
    try:
        manifest = capture_directory_result(ctx.drive_root, held, engine)
    finally:
        os.umask(previous)
    raw, kept = manifest["file_outputs"]
    assert manifest["complete"] is True and engine.streamed == ["final/files/manifest.json"]
    assert asked == [source, asked[-1]] and asked[-1].parent.parent == staging_dir(ctx.drive_root)
    assert (kept["sha256"], kept["size"], kept["immutable"]) == (sha256(body).hexdigest(), len(body), True)
    assert Path(kept["path"]).read_bytes() == body and os.stat(kept["path"]).st_ino != os.stat(source).st_ino
    modes = {stat.S_IMODE(os.stat(record["path"]).st_mode) for record in (raw, kept)}
    assert os.name == "nt" or (modes == {0o666 & ~umask} and scanned == [(0o600, 0o700)]), (modes, scanned)
    assert _left(ctx, held) == []
    if sys.platform == "darwin":  # the supported macOS data volume is APFS: a real clone, sharing its blocks
        assert artifact_storage._may_share(Path(kept["path"])) is True


@clone_host
@pytest.mark.parametrize("case", ["other_size", "stale_same_size", "replaced", "replaced_by_loop", "clone_refused",
                                  "cross_volume", "escaped", "looped", "sqlite"])
def test_a_source_file_the_capture_cannot_prove_is_read_from_the_engine(tmp_path, monkeypatch, case):
    """A clone stands only for the manifest's exact bytes on this volume: a file of another size or another content
    of the same size (the folder changed since), an entry replaced once checked (another file now, whatever its
    bytes, or a link to itself that only its resolution meets), a refused clone (or, with custody staging on another
    volume, a refused clone into the capture folder), a link out of the folder, a link in the file's place (one to
    itself included: its entry refuses it before any resolution) or a SQLite file (cloned by name, never opened: its
    clone's header tells, and the clone goes) each read the engine's copy, and nothing of the attempt stays in
    staging or beside the result."""
    import os
    from ouroboros.payload_release_state import staging_dir

    ctx, target = context(tmp_path, monkeypatch)
    body = (b"SQLite format 3\x00" if case == "sqlite" else b"") + b"the run's bytes\n" * 4096
    engine, held = DirectoryEngine(target, "copy", body=body), entry(ctx, target, "copy")
    source = target / ("sub/out.bin" if case == "escaped" else "out.bin")
    if case == "escaped":
        (tmp_path / "outside").mkdir()
        (tmp_path / "outside" / "out.bin").write_bytes(body)
        engine.manifest["entries"][0]["path"] = "sub/out.bin"
        engine.raw = json.dumps(engine.manifest).encode()
    elif case != "looped":
        source.write_bytes({"other_size": body + b"!", "stale_same_size": b"X" * len(body)}.get(case, body))
    if case in ("escaped", "looped"):
        try:  # a folder link out of the folder; the file's own entry a link to itself
            os.symlink(*((tmp_path / "outside", target / "sub") if case == "escaped" else ("out.bin", source)),
                       target_is_directory=case == "escaped")
        except OSError:
            pytest.skip("this host makes no symbolic links")
    checked = []  # the entry's facts its check saw, before a writer took its name
    if case in ("replaced", "replaced_by_loop"):
        # once its entry is checked, the same bytes take the name as another file, or a link to itself takes it
        fresh, lstat = target / ".fresh", os.lstat
        if case == "replaced_by_loop":
            try:  # a loop its resolution meets: before Python 3.13 Path.resolve raised RuntimeError for it, not OSError
                os.symlink("out.bin", fresh)
            except OSError:
                pytest.skip("this host makes no symbolic links")

        def replacing(path, *args, **kwargs):
            info = lstat(path, *args, **kwargs)
            if not checked and isinstance(path, (str, os.PathLike)) and os.fspath(path) == str(source):
                checked.append(info)
                if case == "replaced":
                    fresh.write_bytes(body)
                os.replace(fresh, source)
            return info

        monkeypatch.setattr(os, "lstat", replacing)
    staging = staging_dir(ctx.drive_root)
    asked = _clones(monkeypatch, refuse=lambda path: case == "clone_refused"
                    or (case == "cross_volume" and path.parent.parent == staging))  # clonefile's EXDEV
    manifest = capture_directory_result(ctx.drive_root, held, engine)
    assert manifest["complete"] is True and Path(manifest["file_outputs"][1]["path"]).read_bytes() == body
    assert engine.streamed == ["final/files/manifest.json", "final/files/output.bin"]
    folder_files = [path for path in asked if path.parent.parent != staging]
    assert folder_files == ([] if case in ("other_size", "replaced", "replaced_by_loop", "escaped", "looped")
                            else [source])
    assert len(asked) - len(folder_files) == (case == "cross_volume")
    assert _left(ctx, held) == [] and len(checked) == (case in ("replaced", "replaced_by_loop"))


@clone_host
def test_a_file_reached_through_a_link_inside_the_folder_is_cloned_by_its_resolved_name(tmp_path, monkeypatch):
    """A manifest path through a link that stays inside the folder: the file is cloned by its resolved name, the
    one its containment and identity were checked by, and that verified clone is kept in place of the engine's copy."""
    import os

    ctx, target = context(tmp_path, monkeypatch)
    body = b"an unchanged input\n" * 512
    (target / "real").mkdir()
    (target / "real" / "out.bin").write_bytes(body)
    try:
        os.symlink(target / "real", target / "sub", target_is_directory=True)
    except OSError:
        pytest.skip("this host makes no symbolic links")
    engine, held = DirectoryEngine(target, "copy", body=body), entry(ctx, target, "copy")
    engine.manifest["entries"][0]["path"] = "sub/out.bin"
    engine.raw = json.dumps(engine.manifest).encode()
    asked = _clones(monkeypatch)
    manifest = capture_directory_result(ctx.drive_root, held, engine)
    assert manifest["complete"] is True and engine.streamed == ["final/files/manifest.json"]
    assert asked[0] == (target / "real" / "out.bin").resolve() and len(asked) == 2
    assert Path(manifest["file_outputs"][1]["path"]).read_bytes() == body and _left(ctx, held) == []


@pytest.mark.parametrize("sha", ["missing", None, "", "sha256:" + "0" * 63])
def test_an_identity_without_its_whole_sha256_never_takes_a_clone(tmp_path, monkeypatch, sha):
    """Size alone proves nothing: without the manifest's whole sha256 no clone is tried, and the engine's own read
    refuses the unverifiable file as before."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    ctx, target = context(tmp_path, monkeypatch)
    body = b"bytes no digest names\n" * 64
    (target / "out.bin").write_bytes(body)
    asked, engine = _clones(monkeypatch), DirectoryEngine(target, "copy", body=body)
    state = engine.manifest["entries"][0]["after"]
    if sha == "missing":
        del state["sha256"]
    else:
        state["sha256"] = sha
    engine.raw = json.dumps(engine.manifest).encode()

    def stream(rid, path, sink, *, expected=None):  # the gateway checks the digest it was given
        if not path.endswith("manifest.json"):
            raise ClaudexorUnavailable("artifact_integrity_error", "The file has no verifiable sha256.")
        return DirectoryEngine.stream_run_artifact(engine, rid, path, sink, expected=expected)

    monkeypatch.setattr(engine, "stream_run_artifact", stream)
    with pytest.raises(ClaudexorUnavailable):
        capture_directory_result(ctx.drive_root, entry(ctx, target, "copy"), engine)
    assert asked == []


@posix_host
def test_a_folder_in_a_managed_work_domain_is_read_only_through_the_engine(tmp_path, monkeypatch):
    """The service never reads work bytes by their pathname (``work_domain``): capturing a mapped folder asks the
    engine for every file, and neither stats, opens nor clones anything inside it."""
    import os
    from types import SimpleNamespace
    from ouroboros import work_domain
    from tests.test_work_domain import service_effects_on

    ctx, target = context(tmp_path, monkeypatch)
    body = b"work bytes\n" * 1024
    (target / "out.bin").write_bytes(body)
    asked, engine = _clones(monkeypatch), DirectoryEngine(target, "copy", body=body)
    monkeypatch.setattr(work_domain, "_domain", lambda: SimpleNamespace(work_roots=[(str(target), "/work")]))
    looked = []

    def spy(real):
        def call(path, *args, **kwargs):
            name = os.fsdecode(path) if isinstance(path, (str, bytes, os.PathLike)) else ""
            if name == str(target) or name.startswith(str(target) + os.sep):
                looked.append(name)
            return real(path, *args, **kwargs)
        return call

    monkeypatch.setattr(os, "lstat", spy(os.lstat))
    monkeypatch.setattr(os, "stat", spy(os.stat))
    with service_effects_on(target) as seen:
        manifest = capture_directory_result(ctx.drive_root, entry(ctx, target, "copy"), engine)
    assert manifest["complete"] is True and engine.streamed == ["final/files/manifest.json", "final/files/output.bin"]
    assert (asked, looked, seen) == ([], [], [])


@clone_host
def test_an_evidence_capture_reads_its_clone_once_in_custody_staging_and_keeps_no_secret(tmp_path, monkeypatch):
    """An investigation keeps no installation secret. Its clone is hashed and scanned in one read inside custody
    staging, outside the result and every lineage root, so no reader lists it meanwhile (its folder there holds no
    session scratch record), and this user's alone (0600 in a 0700 folder, whatever the umask): a secret withholds
    the file, and a stale secret of the right size fails the identity first, so the engine's clean bytes are kept."""
    import os
    import stat
    from ouroboros import config, delegate_directory as directory, tool_access
    from ouroboros.artifacts import collect_task_artifact_records
    from ouroboros.delegate_registration_policy import INVESTIGATION_AUTHORITY
    from ouroboros.payload_release_state import staging_dir
    from ouroboros.session_scratch import scratch_records

    settings = {"MCP_SERVERS": [{"headers": {"X-Api-Key": "super-secret-token"}}]}
    secret = json.dumps(settings, indent=2).encode()
    clean = b"{" + b" " * (len(secret) - 2) + b"}"
    ctx, target = context(tmp_path, monkeypatch)
    monkeypatch.setattr(config, "load_settings", lambda **kw: settings)
    (target / "out.bin").write_bytes(secret)
    (target / "out.bin").chmod(0o600)
    asked, reads, real = _clones(monkeypatch), [], directory.stream_artifact_file

    def read(path, sink=None, *, expected=None):  # the clone's one read: where it is, its mode, what lists it
        listed = [row["path"] for row in collect_task_artifact_records(ctx.drive_root, ctx.task_id)]
        roots = [base for kind in ("artifact_store", "task_drive")
                 for base in tool_access.lineage_read_roots(ctx, kind)]
        modes = tuple(stat.S_IMODE(os.stat(place).st_mode) for place in (path, Path(path).parent))
        reads.append((Path(path), listed, scratch_records(ctx.drive_root), roots, modes))
        return real(path, sink, expected=expected)

    monkeypatch.setattr(directory, "stream_artifact_file", read)
    captured, previous = {}, os.umask(0o022)
    try:
        for run_id, body in (("secret-run", secret), ("stale-run", clean)):
            engine, held = DirectoryEngine(target, "copy", body=body), entry(ctx, target, "copy")
            held.run_id, held.authority_source = run_id, INVESTIGATION_AUTHORITY
            captured[run_id] = (capture_directory_result(ctx.drive_root, held, engine), engine.streamed,
                                _left(ctx, held))
    finally:
        os.umask(previous)
    withheld, stale = captured["secret-run"], captured["stale-run"]
    assert withheld[0]["gaps"] == [{"path": "out.bin", "side": "after", "reason": "installation_settings",
                                    "size": len(secret)}]
    assert withheld[1] == ["final/files/manifest.json"] and [row["name"] for row in withheld[0]["file_outputs"]] == [
        "engine-files-manifest.json"]
    assert stale[0]["complete"] is True and stale[1] == ["final/files/manifest.json", "final/files/output.bin"]
    assert Path(stale[0]["file_outputs"][1]["path"]).read_bytes() == clean
    assert withheld[2] == stale[2] == [] and len(asked) == len(reads) == 2
    staging = staging_dir(ctx.drive_root)
    for temporary, listed, scratch, roots, modes in reads:
        assert temporary.parent.parent == staging and "+" not in temporary.parent.name
        assert scratch == [] and (os.name == "nt" or modes == (0o600, 0o700))
        assert str(temporary) not in listed and not any(temporary.is_relative_to(root) for root in roots)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
@pytest.mark.parametrize("source_mode", [0o644, 0o640], ids=["source644", "source640"])
def test_a_clone_is_born_in_a_folder_of_its_own_that_no_other_user_may_enter(tmp_path, monkeypatch, source_mode):
    """Until the capture's first clone (``private_clones``) sets 0600, a macOS clone has its source's mode (Linux: the
    helper's new file's), readable by others here. The folder it is born in, made first in custody staging, is this user's, 0700 and without an ACL,
    so no other user reaches those bytes meanwhile, and it holds no session scratch record. A kill that skips the
    capture's cleanup leaves only that folder, kept while fresh and removed by the custody sweep once an hour old."""
    import os
    import stat
    import time
    from types import SimpleNamespace
    from ouroboros import artifact_storage, delegate_directory as directory, task_custody
    from ouroboros.payload_release_state import staging_dir
    from ouroboros.session_scratch import scratch_records

    ctx, target = context(tmp_path, monkeypatch)
    body, source = b"an unchanged input\n" * 64, target / "out.bin"
    source.write_bytes(body)
    source.chmod(source_mode)
    staging, births, scans = staging_dir(ctx.drive_root), [], []
    _clones(monkeypatch)  # a real clone where this volume makes one, as every test here
    clone, read = artifact_storage.clone_file, directory.stream_artifact_file

    def born(origin, destination, **kwargs):  # the private clone as the clone call leaves it, before its mode is set
        made, folder = clone(origin, destination, **kwargs), Path(destination).parent
        if made and folder.parent == staging:
            info, acl = os.stat(folder), sys.platform == "darwin" and artifact_storage._carries_acl(folder)
            births.append((stat.S_IMODE(os.stat(destination).st_mode), stat.S_IMODE(info.st_mode),
                           info.st_uid == os.getuid(), acl))
        return made

    def scan(path, sink=None, **kwargs):
        scans.append((stat.S_IMODE(os.stat(path).st_mode), scratch_records(ctx.drive_root)))
        return read(path, sink, **kwargs)

    monkeypatch.setattr(artifact_storage, "clone_file", born)
    monkeypatch.setattr(directory, "stream_artifact_file", scan)
    held = entry(ctx, target, "copy")
    manifest = capture_directory_result(ctx.drive_root, held, DirectoryEngine(target, "copy", body=body))
    assert manifest["complete"] is True and Path(manifest["file_outputs"][1]["path"]).read_bytes() == body
    born_mode = source_mode if sys.platform == "darwin" else births[0][0]  # macOS: the window this folder closes
    assert births == [(born_mode, 0o700, True, False)] and scans == [(0o600, [])] and _left(ctx, held) == []
    monkeypatch.setattr(directory, "shutil", SimpleNamespace(rmtree=lambda *args, **kwargs: None))  # killed after
    held = entry(ctx, target, "copy")
    held.run_id = "killed-run"
    capture_directory_result(ctx.drive_root, held, DirectoryEngine(target, "copy", body=body))
    left = list(staging.iterdir())
    assert [(path.name.startswith(".clone.tmp."), stat.S_IMODE(path.lstat().st_mode)) for path in left] == [
        (True, 0o700)] and [stat.S_IMODE(path.lstat().st_mode) for path in left[0].iterdir()] == [0o600]
    assert scratch_records(ctx.drive_root) == []
    task_custody.sweep_custody_leftovers(ctx.drive_root)
    assert list(staging.iterdir()) == left  # fresh: a running capture keeps its own
    os.utime(left[0], (time.time() - 3601,) * 2)
    task_custody.sweep_custody_leftovers(ctx.drive_root)
    assert list(staging.iterdir()) == []


@pytest.mark.skipif(sys.platform == "win32", reason="a capture's clone helper is a POSIX process")
def test_a_linux_capture_asks_one_helper_that_ends_with_it_and_opens_no_folder_file_itself(tmp_path, monkeypatch,
                                                                                          opened):  # noqa: F811
    """The Linux capture, run here on this POSIX host with the real helper: the folder's unchanged file goes to one
    helper process, killed and reaped before the capture returns, and this process opens no file of the folder. Where
    the helper's filesystem clones (Btrfs, XFS with reflink) the verified clone is kept; elsewhere (APFS answers
    ENOTTY, ext4 EOPNOTSUPP) the engine streams the file. Nothing is left in custody staging either way."""
    import os
    import subprocess
    from types import SimpleNamespace

    ctx, target = context(tmp_path, monkeypatch)
    body = b"an unchanged input\n" * 8192
    (target / "out.bin").write_bytes(body)
    engine, held = DirectoryEngine(target, "copy", body=body), entry(ctx, target, "copy")
    started, real = [], subprocess.Popen

    def popen(*args, **kwargs):
        started.append(process := real(*args, **kwargs))
        return process

    monkeypatch.setattr(artifact_storage, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
    monkeypatch.setattr(artifact_storage, "subprocess",
                        SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL))
    opened.clear()
    manifest = capture_directory_result(ctx.drive_root, held, engine)
    [helper] = started
    assert helper.returncode is not None, "the helper outlived its capture"
    assert not [path for path in opened if path.startswith(str(target) + os.sep)], opened
    assert manifest["complete"] is True and Path(manifest["file_outputs"][1]["path"]).read_bytes() == body
    assert engine.streamed in (["final/files/manifest.json"], ["final/files/manifest.json", "final/files/output.bin"])
    assert _left(ctx, held) == []


@pytest.mark.skipif(sys.platform == "win32", reason="a capture's clone helper is a POSIX process")
@pytest.mark.parametrize("refused", ["kill", "wait"])
def test_a_helper_whose_end_is_unconfirmed_keeps_the_folder_it_may_write_into(tmp_path, monkeypatch, refused):
    """A helper that gives no answer in time is killed and waited for before the folder it writes into is removed.
    Where that end is unconfirmed (its kill refused, its wait interrupted) the folder stays in custody staging (the
    custody sweep removes it once an hour old), the file reads the engine's copy or the interruption goes on, and the
    capture's context ends the helper again."""
    import contextlib
    import subprocess
    from functools import partial
    from types import SimpleNamespace
    from ouroboros import delegate_directory as directory, runtime_limits

    body = b"an unchanged input\n" * 64
    (tmp_path / "work").mkdir()
    (tmp_path / "work" / "unchanged.bin").write_bytes(body)
    monkeypatch.setattr(artifact_storage, "sys", SimpleNamespace(platform="linux", executable=sys.executable))
    monkeypatch.setattr(artifact_storage, "_CLONE_WORKER", (  # writes into its clone, then never answers
        "import os, sys, time\n"
        "source, clone = (bytes.fromhex(part.decode('ascii')) for part in sys.stdin.buffer.readline().split())\n"
        "os.write(os.open(clone, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), b'partial')\n"
        "time.sleep(3600)\n"))
    monkeypatch.setattr(runtime_limits, "ARTIFACT_CLONE_REPLY_SEC", 0.5)
    started, real = [], subprocess.Popen
    failure = [PermissionError(1, "Operation not permitted") if refused == "kill" else KeyboardInterrupt()]

    def popen(*args, **kwargs):
        started.append(process := real(*args, **kwargs))
        method = getattr(process, refused)

        def once(*a, **k):  # the first kill refused, or the first wait interrupted
            if failure:
                raise failure.pop()
            return method(*a, **k)

        setattr(process, refused, once)
        return process

    monkeypatch.setattr(artifact_storage, "subprocess",
                        SimpleNamespace(Popen=popen, PIPE=subprocess.PIPE, DEVNULL=subprocess.DEVNULL))
    staging, alive = tmp_path / "staging", []
    clone = partial(directory._clone_from_source, "unchanged.bin", tmp_path / "captured.bin",
                    {"sha256": "sha256:" + sha256(body).hexdigest(), "sizeBytes": len(body)},
                    source_root=tmp_path / "work", staging=staging, mode=0o600, secrets=())
    with pytest.raises(KeyboardInterrupt) if refused == "wait" else contextlib.nullcontext():
        with artifact_storage.private_clones() as first:
            assert clone(first=first) is None
            alive.append(started[0].poll() is None)  # its kill refused: still running, its folder kept
    [helper], [folder] = started, list(staging.iterdir())
    assert helper.returncode is not None and alive == ([True] if refused == "kill" else [])
    assert folder.name.startswith(".clone.tmp.") and [path.read_bytes() for path in folder.iterdir()] == [b"partial"]
    assert not (tmp_path / "captured.bin").exists()


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS access-control lists")
@pytest.mark.parametrize("folder,ace", [("capture", "user:nobody allow read,file_inherit"),
                                        ("staging", "user:nobody allow read,file_inherit"),
                                        ("staging", "user:nobody allow read"),
                                        ("staging", "user:nobody allow read,search,file_inherit,directory_inherit")],
                         ids=["capture", "staging-files-inherit", "staging-none-inherited", "staging-folders-inherit"])
def test_a_kept_clone_has_the_acl_a_streamed_write_gets_and_staging_that_passes_one_on_gets_no_clone(
    tmp_path, monkeypatch, folder, ace,
):
    """An ACL is part of a file's rights: the kept file is cloned in the capture folder, so it inherits what the
    manifest streamed beside it inherits. An entry custody staging passes on to the clone's own folder (one folders
    inherit) would reach the unverified clone, and a mode leaves it in force: no clone at all, the engine's copy is
    read. An entry only files inherit, or none inherited, leaves that folder without an ACL: the clone is made."""
    import subprocess
    from ouroboros import artifact_storage
    from ouroboros.payload_release_state import staging_dir

    ctx, target = context(tmp_path, monkeypatch)
    body = b"an unchanged input\n" * 64
    (target / "out.bin").write_bytes(body)
    asked, engine, held = _clones(monkeypatch), DirectoryEngine(target, "copy", body=body), entry(ctx, target, "copy")
    capture = custody.delegated_capture_dir(ctx.drive_root, held.task_id, held.run_id)
    for path in (capture, staging_dir(ctx.drive_root)):
        path.mkdir(parents=True)
    granted = capture if folder == "capture" else staging_dir(ctx.drive_root)
    subprocess.run(["chmod", "+a", ace, str(granted)], check=True)
    raw, kept = capture_directory_result(ctx.drive_root, held, engine)["file_outputs"]

    def acl(path):  # -n: each principal as its UUID, which ls prints anyway when a name lookup fails
        listing = subprocess.run(["ls", "-lend", str(path)], check=True, capture_output=True, text=True)
        return [line.strip() for line in listing.stdout.splitlines()[1:]]

    [grant] = acl(granted)  # user:nobody's entry, its principal the UUID chmod stored
    inherited = [f"0: {grant.split()[1]} inherited allow read"] if folder == "capture" else []
    assert acl(kept["path"]) == acl(raw["path"]) == inherited
    if "directory_inherit" not in ace:
        assert engine.streamed == ["final/files/manifest.json"] and artifact_storage._may_share(Path(kept["path"]))
    else:
        assert asked == [] and engine.streamed == ["final/files/manifest.json", "final/files/output.bin"]
    assert _left(ctx, held) == []


def _remote_spelling(target):
    """A remote host's absolute POSIX path that, read on this host, names TARGET: TARGET itself on POSIX, ``/`` and
    the anchor-relative path elsewhere (a drive-relative spelling of the same folder on Windows)."""
    return "/" + target.relative_to(target.anchor).as_posix()


def test_a_remote_live_folder_is_never_cloned_even_where_its_spelling_exists_here(tmp_path, monkeypatch):
    """A remote manifest names a folder on another host: a local folder of the same spelling and bytes is never
    read, and every file comes from the engine's stream within the return allowance."""
    from ouroboros import delegate_directory as directory, remote_returns

    ctx, target = context(tmp_path, monkeypatch)
    body = b"remote bytes\n" * 64
    (target / "out.bin").write_bytes(body)
    asked, engine, remote = _clones(monkeypatch), DirectoryEngine(target, "direct", body=body), _remote_spelling(target)
    engine.manifest["sourceRoot"] = engine.manifest["executionRoot"] = remote
    engine.raw = json.dumps(engine.manifest).encode()
    held = entry(ctx, target, "direct")
    held.engine_ref = {"workspace": remote}
    monkeypatch.setattr(remote_returns.ReturnBudget, "_free", lambda *_: 1 << 30)
    product = engine.get_run(held.run_id)["workProduct"]
    kept = directory.retain_remote_files_product(engine, held, product, tmp_path / "capture",
                                                 remote_returns.ReturnBudget(tmp_path))
    assert kept["complete"] is True and asked == []
    assert engine.streamed == ["final/files/manifest.json", "final/files/output.bin"]


@pytest.mark.parametrize("decision", ["apply", "reject"])
def test_an_explicit_disposition_of_a_remote_folder_run_is_answered_as_its_collection_projects_it(
    tmp_path, monkeypatch, decision,
):
    """``integrate_delegated_patch`` on a folder run that worked in a declared remote workspace takes the remote
    return its collection takes (``worked_in_place_block``) and is refused as a Git run's explicit disposition is:
    its work is on that host, so a local folder of the same spelling and bytes is never cloned, nothing is applied,
    discarded or recorded, and a repeat gives the same answer."""
    from ouroboros import remote_returns, remote_workspace

    ctx, target = context(tmp_path, monkeypatch)
    body = b"remote bytes\n" * 64
    (target / "out.bin").write_bytes(body)
    asked, engine, remote = _clones(monkeypatch), DirectoryEngine(target, "direct", body=body), _remote_spelling(target)
    engine.manifest["sourceRoot"] = engine.manifest["executionRoot"] = remote
    engine.raw = json.dumps(engine.manifest).encode()
    engine.engine_ref = {"kind": "remote", "connection": "example", "workspace": remote}
    detail = engine.get_run
    monkeypatch.setattr(engine, "get_run", lambda rid: {**detail(rid), "summary": {
        **detail(rid)["summary"], "state": "succeeded"}})
    held = entry(ctx, target, "direct")
    held.engine_ref = dict(engine.engine_ref)
    monkeypatch.setattr(remote_returns.ReturnBudget, "_free", lambda *_: 1 << 30)
    monkeypatch.setattr(remote_workspace, "_bound_host", lambda *_a, **_k: {})
    monkeypatch.setattr(remote_workspace, "_return_evidence", lambda *_a, **_k: {"state": "none"})
    answers = [integrate_directory_result(ctx, held, decision, "", engine) for _ in range(2)]
    assert answers[0] == answers[1] and answers[0].startswith("⚠️ INTEGRATE_DELEGATED_CAPTURE_FAILED")
    assert "status 'remote_workspace'" in answers[0] and remote in answers[0]
    assert (asked, engine.applies, engine.decisions, held.patch_disposed) == ([], [], [], "")  # nothing recorded
    assert engine.streamed == ["final/files/manifest.json", "final/files/output.bin"] * 2  # each call's own return


def test_where_no_clone_is_made_a_capture_streams_every_file_and_reads_nothing_of_the_folder(tmp_path, monkeypatch):
    """Where ``artifact_storage.clone_supported`` says no (Windows), a capture asks the engine for every file: it
    stats, opens and clones no file in the folder (whose root it resolves only to check the manifest's binding),
    and makes nothing in custody staging."""
    import os
    from ouroboros.payload_release_state import staging_dir

    ctx, target = context(tmp_path, monkeypatch)
    body = b"an unchanged input\n" * 1024
    (target / "out.bin").write_bytes(body)
    asked, engine = _clones(monkeypatch), DirectoryEngine(target, "copy", body=body)
    monkeypatch.setattr(artifact_storage, "clone_supported", lambda: False)  # what ``private_clones`` asks
    looked = []

    def spy(real):
        def call(path, *args, **kwargs):
            name = os.fsdecode(path) if isinstance(path, (str, bytes, os.PathLike)) else ""
            if name.startswith(str(target) + os.sep) or kwargs.get("dir_fd") is not None:
                looked.append(name)
            return real(path, *args, **kwargs)
        return call

    for name in ("lstat", "stat", "open"):
        monkeypatch.setattr(os, name, spy(getattr(os, name)))
    manifest = capture_directory_result(ctx.drive_root, entry(ctx, target, "copy"), engine)
    assert manifest["complete"] is True and engine.streamed == ["final/files/manifest.json", "final/files/output.bin"]
    assert Path(manifest["file_outputs"][1]["path"]).read_bytes() == body
    assert (asked, looked) == ([], []) and not staging_dir(ctx.drive_root).exists()
