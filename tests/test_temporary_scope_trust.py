"""A full, genuinely delegated run on a scope this installation made for it writes no Claudexor trust record
(razzant/claudexor#772).

Claudexor starts a delegated run without consulting its scope's trust file, so a grant written for a task's input
copy, drive folder, retained results, review checkout or registered private copy only grows a store nothing reads.
Where the scoped answer names its ``source`` (``CLAUDEXOR_TRUST_SOURCE_MIN_VERSION``; the gateway's reads are in
``test_claudexor_full_access``) such a scope is only read: a written denial still refuses, anything else starts with
nothing written or listed. The folders holding every review checkout, seat and view, ordinary scopes, undelegated
runs and older engines keep the grant-or-refusal. A reused review thread is delegated only by its own record binding
its copy, and the scope it was made on is read too when a later subject left it. A pending START (a review's selected
continuation, a seat's first START, or a delegate's ``retry_of``, where its store fences let it replay) reads again
before each send it may still make; refused, it stays pending under its key. Custody is real; engines are doubles.
"""
from __future__ import annotations

import json
import os
from types import SimpleNamespace
from unittest import mock

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import subagent_worktrees as sw
from ouroboros.delegate_continuation import NO_CONTINUATION, ContinuationStart
from ouroboros.delegate_invocation import HANDOFF_ENTERED, HANDOFF_UNSENT
from ouroboros.delegate_plan import start_full_access
from ouroboros.delegate_registration_policy import (
    delegated_thread,
    scope_full_access,
    temporary_scope,
    thread_full_access,
)
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.review_execution import ReviewRouteUnavailable, _read_continuation_denial as read_continuation_denial
from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY
from ouroboros.subagents import DelegatedRunShape
from tests import _delegate_plan_shared
from tests._private_scratch import _synthetic_temp_parent  # noqa: F401 -- autouse fixture: this run's own scratch

THREAD = {"id": "thread-1", "repoRoot": "/r", "workspaceMode": "delegated", "workspaceRoot": "/w"}
plan_setup = _delegate_plan_shared.plan_setup  # the registered start over a plan engine double


def _never():
    raise AssertionError("an ordinary scope never asks whether its run is delegated")


def _denial():
    return ClaudexorUnavailable("trust_full_access_required", "denied", status_code=403)


def _record(data, copy, **row):
    """A private copy's own record in ``data``, as the registry writes it (``subagent_worktrees._record_file``)."""
    file = sw._record_file(copy, data)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps({"path": str(copy), "task_id": "task-1", **row}), encoding="utf-8")
    return file


class _Reader:
    """The gateway surface the host's trust decision uses, recording each call; ``refusal`` answers every scope, or
    only those in ``denied``."""

    def __init__(self, *, named=True, refusal=None, thread=None, denied=None):
        self.trust_source_named, self.refusal, self.thread, self.denied = named, refusal, thread, denied
        self.calls, self.threads = [], []

    def ensure_full_access(self, root, **kwargs):
        self.calls.append((root, kwargs))
        if self.refusal is not None and (self.denied is None or root in self.denied):
            raise self.refusal
        return {"allowFullAccess": True}

    def get_thread(self, thread_id):
        self.threads.append(thread_id)
        return {"thread": self.thread}


# --- attribution: a scope this installation made for one task ------------------------------------------------------

@pytest.mark.parametrize("place", [
    ("task_drives", "task-1"), ("task_drives", "task-1", "delegated_readonly_inputs", "inv-1"),
    ("state", "headless_tasks", "task-1", "data"), ("state", "review_checkouts", "seats", "abc", "area.noindex"),
    ("state", "review_checkouts", "tok", "repo"), ("task_results", "artifacts", "task-1", "source_handles", "tool_results"),
    ("state", "review_checkouts", "views", "abc"),  # one review's retained view (``review_checking._retained_view``)
])
def test_a_host_folder_for_one_task_or_review_is_temporary(tmp_path, place):
    data = tmp_path / "data"
    folder = data.joinpath(*place)
    folder.mkdir(parents=True)
    assert temporary_scope(str(folder), data) is True
    assert temporary_scope(str(folder), tmp_path / "other-data") is False  # another installation's data root
    assert temporary_scope(str(folder), "") is False and temporary_scope("", data) is False


@pytest.mark.parametrize("place", [
    (), ("task_drives",), ("state",), ("state", "headless_tasks"), ("state", "private_copies"),
    ("state", "review_checkouts"), ("state", "review_checkouts", "seats"),  # every checkout's, seat's and view's folder
    ("state", "review_checkouts", "views"),
    ("task_results",), ("task_results", "artifacts"), ("task_results", "artifacts", "task-1"),
    ("task_results", "artifacts", "task-1", "source_handles"),
    ("task_results", "artifacts", "task-1", "source_handles", "context_checkpoints"),
    ("task_results", "artifacts", "task-1", "source_handles", "tool_results", "deeper"),
    ("task_results", "artifacts", "task-1", "files", "source_handles", "tool_results"),
    ("archive", "artifacts", "task-1", "source_handles", "tool_results"),
])
def test_the_data_root_s_shared_folders_and_results_lookalikes_are_not(tmp_path, place):
    data = tmp_path / "data"
    folder = data.joinpath(*place)
    folder.mkdir(parents=True, exist_ok=True)
    assert temporary_scope(str(folder), data) is False


def test_a_lookalike_outside_the_data_root_is_not(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    for place in (("task_drives", "task-1", "state", "review_checkouts", "x"),
                  ("task_results", "artifacts", "task-1", "source_handles", "tool_results")):
        lookalike = tmp_path.joinpath("elsewhere", *place)
        lookalike.mkdir(parents=True)
        assert temporary_scope(str(lookalike), data) is False


@pytest.mark.parametrize("kind", ["delegated_exec", "body_candidate"])
def test_a_registered_copy_and_its_subfolders_are_temporary_by_their_own_record(tmp_path, kind):
    data, copy = tmp_path / "data", tmp_path / "copies" / "abc"
    (copy / "pkg" / "component").mkdir(parents=True)
    assert temporary_scope(str(copy), data) is False  # a folder no record names
    _record(data, copy, kind=kind)
    assert temporary_scope(str(copy), data) is True
    assert temporary_scope(str(copy / "pkg" / "component"), data) is True
    assert temporary_scope(str(copy.parent), data) is False  # the folder holding copies is none of them
    assert temporary_scope(str(copy), tmp_path / "other-data") is False  # records of another data root


@pytest.mark.parametrize("change", ["another-folder", "no-task", "null-task"])
def test_a_record_naming_another_folder_or_no_task_proves_nothing(tmp_path, change):
    data, copy = tmp_path / "data", tmp_path / "copies" / "abc"
    copy.mkdir(parents=True)
    _record(data, copy, **{"another-folder": {"path": str(tmp_path / "copies" / "other")},
                           "no-task": {"task_id": ""}, "null-task": {"task_id": None}}[change])
    assert temporary_scope(str(copy), data) is False


@pytest.mark.parametrize("content", [b"{", b"[]", b'{"task_id": "task-1"}'], ids=["truncated", "not-an-object", "no-path"])
def test_an_unreadable_record_is_no_proof_for_its_copy_or_what_it_holds(tmp_path, content):
    data, copy = tmp_path / "data", tmp_path / "copies" / "abc"
    (copy / "sub").mkdir(parents=True)
    _record(data, copy).write_bytes(content)
    assert temporary_scope(str(copy), data) is False
    assert temporary_scope(str(copy / "sub"), data) is False


def test_attribution_reads_only_its_own_records_and_lists_nothing(tmp_path, monkeypatch):
    data, copy = tmp_path / "data", tmp_path / "copies" / "abc"
    deep = copy / "a" / "b" / "c"
    deep.mkdir(parents=True)
    _record(data, copy)
    assert temporary_scope(str(deep), data) is True  # every lazy import is made before listing is refused

    def listing(*_args, **_kwargs):
        raise AssertionError("temporary_scope listed a directory")

    monkeypatch.setattr(os, "scandir", listing)
    monkeypatch.setattr(os, "listdir", listing)
    assert temporary_scope(str(deep), data) is True
    assert temporary_scope(str(tmp_path / "owner" / "project"), data) is False


# --- the decision every consumer shares ----------------------------------------------------------------------------

def test_a_delegated_run_on_a_temporary_scope_is_read_and_any_other_keeps_its_grant(tmp_path):
    data = tmp_path / "data"
    scope, project = data / "task_drives" / "task-1", tmp_path / "owner" / "project"
    scope.mkdir(parents=True)
    project.mkdir(parents=True)
    reader, asked = _Reader(), []
    scope_full_access(reader, str(scope), data, delegated=lambda: asked.append(True) or True)
    scope_full_access(reader, str(scope), data, delegated=lambda: False)  # the effective request is not delegated
    scope_full_access(reader, str(project), data, delegated=_never)
    scope_full_access(reader, str(project), data, fresh=True, delegated=lambda: True)  # this start's own new folder
    assert reader.calls == [(str(scope), {"temporary": True}), (str(scope), {}), (str(project), {}),
                            (str(project), {"temporary": True})]
    assert asked == [True]


def test_a_later_send_reads_any_delegated_scope_without_granting_it(tmp_path):
    data = tmp_path / "data"
    scope, project, copy = data / "task_drives" / "task-1", tmp_path / "owner" / "project", tmp_path / "copies" / "abc"
    for folder in (scope, project, copy):
        folder.mkdir(parents=True)
    _record(data, copy).write_bytes(b"{")  # a private copy whose own record cannot be read
    reader = _Reader()
    scope_full_access(reader, str(project), data, read_only=True, delegated=lambda: False)
    scope_full_access(reader, str(scope), data, read_only=True, delegated=lambda: False)
    assert reader.calls == []
    scope_full_access(reader, str(project), data, read_only=True, delegated=lambda: True)
    scope_full_access(reader, str(scope), data, read_only=True, delegated=lambda: True)
    scope_full_access(reader, str(copy), data, read_only=True, delegated=lambda: True)  # unproven is no reason to skip
    scope_full_access(reader, str(copy), data, delegated=_never)  # a start there keeps its grant
    assert reader.calls == [(str(project), {"temporary": True}), (str(scope), {"temporary": True}),
                            (str(copy), {"temporary": True}), (str(copy), {})]


@pytest.mark.parametrize("named", [False, None, "yes", 1])
def test_an_engine_that_does_not_name_its_source_keeps_the_grant_unasked(tmp_path, named):
    data = tmp_path / "data"
    scope = data / "task_drives" / "task-1"
    scope.mkdir(parents=True)
    reader = _Reader(named=named)
    scope_full_access(reader, str(scope), data, delegated=_never)
    scope_full_access(reader, str(scope), data, read_only=True, delegated=_never)
    assert reader.calls == [(str(scope), {})]
    double = mock.MagicMock()  # a double that answers every attribute keeps the legacy call too
    scope_full_access(double, str(scope), data, delegated=_never)
    double.ensure_full_access.assert_called_once_with(str(scope))


def test_a_written_denial_reaches_the_caller(tmp_path):
    data = tmp_path / "data"
    scope = data / "task_drives" / "task-1"
    scope.mkdir(parents=True)
    refusal = _denial()
    with pytest.raises(ClaudexorUnavailable) as caught:
        scope_full_access(_Reader(refusal=refusal), str(scope), data, delegated=lambda: True)
    assert caught.value is refusal


# --- a reused thread is delegated only by its own record -----------------------------------------------------------

def test_a_reused_thread_is_delegated_only_by_its_own_exact_binding():
    in_place = {**THREAD, "workspaceMode": "in_place", "workspaceRoot": None}
    assert delegated_thread({"thread": dict(THREAD)}, "thread-1", "/r", "/w") is True
    assert delegated_thread({"thread": in_place}, "thread-1", "/r", "", in_place=True) is False  # it keeps its grant
    unproven = [({"thread": {**THREAD, **change}}, "thread-1", "/w", False) for change in (
        {"id": "thread-2"}, {"repoRoot": "/r/"}, {"repoRoot": None}, {"workspaceMode": "in_place"},
        {"workspaceMode": None}, {"workspaceRoot": "/other"}, {"workspaceRoot": None})]
    unproven += [(detail, "thread-1", "/w", False) for detail in (
        None, {}, {"thread": None}, {"thread": "thread-1"}, [THREAD], dict(THREAD))]
    unproven += [({"thread": dict(THREAD)}, "", "/w", False), ({"thread": dict(THREAD)}, "thread-1", "", True),
                 ({"thread": in_place}, "thread-1", "", False), ({"thread": in_place}, "thread-1", "/w", True),
                 ({"thread": {**in_place, "workspaceRoot": "/r"}}, "thread-1", "", True)]
    for detail, thread_id, workspace, flag in unproven:  # no binding proven: refused, never a grant on another root
        with pytest.raises(ClaudexorUnavailable) as refused:
            delegated_thread(detail, thread_id, "/r", workspace, in_place=flag)
        assert refused.value.code == "thread_binding_unproven", (detail, thread_id, workspace, flag)


def test_a_full_start_reads_its_own_scope_and_a_continued_turn_by_its_thread_s_record(tmp_path):
    data, live = tmp_path / "data", DelegatedRunShape("full", "agent", isolation="live", delegated=True)
    scope, inputs, project = data / "task_drives" / "task-1", tmp_path / "inputs", tmp_path / "owner" / "project"
    for folder in (scope, inputs, project):
        folder.mkdir(parents=True)
    scope, inputs, project = str(scope), str(inputs), str(project)
    record = {**THREAD, "repoRoot": scope}
    turn = ContinuationStart(custody={"thread_id": "thread-1"}, thread={"thread": record}, folder=scope)
    in_place = turn._replace(thread={"thread": {**record, "workspaceMode": "in_place", "workspaceRoot": None}})
    reader = _Reader()
    for continuation, shape, root, readonly, workspace in (
            (NO_CONTINUATION, live, scope, "", ""),  # its request's own marker, on a task's folder
            (NO_CONTINUATION, live, inputs, inputs, ""),  # the inputs folder this start made
            (NO_CONTINUATION, DelegatedRunShape("full", "agent"), scope, "", ""),  # not delegated
            (NO_CONTINUATION, live, project, inputs, ""),  # the owner's folder
            (ContinuationStart(folder=inputs), live, inputs, inputs, ""),  # a fixed folder it did not make
            (turn, live, scope, scope, "/w"),  # a delegated thread's turn, at its snapshot
            (in_place, live, scope, scope, "")):  # an in-place plan thread's promotion
        start_full_access(reader, data, continuation, shape, root, readonly, workspace)
    assert reader.calls == [(scope, {"temporary": True}), (inputs, {"temporary": True}), (scope, {}), (project, {}),
                            (inputs, {}), (scope, {"temporary": True}), (scope, {})]
    for continuation, workspace in ((turn, ""), (in_place, "/w"), (turn._replace(thread=None), "/w"),
                                    (turn._replace(custody={"thread_id": "thread-2"}), "/w"),
                                    (turn._replace(thread={"thread": {**record, "repoRoot": inputs}}), "/w")):
        with pytest.raises(ClaudexorUnavailable) as refused:
            start_full_access(reader, data, continuation, live, scope, scope, workspace)
        assert refused.value.code == "thread_binding_unproven"
    assert len(reader.calls) == 7  # nothing granted, read or sent for an unproven binding


@pytest.mark.parametrize("made_on", ["ordinary", "checkout"])
def test_a_review_thread_reused_on_a_new_subject_reads_both_scopes_and_grants_neither(tmp_path, made_on):
    """A plan seat's thread made on the system repository (or a review checkout) and asked again after the task bound
    a body candidate: its turns run in its own checking copy whatever the subject, so its own record binds that copy,
    and a denial on either scope refuses before anything is sent."""
    data = tmp_path / "data"
    now = data / "task_drives" / "task-1" / "candidate"
    first = tmp_path / "owner" / "repo" if made_on == "ordinary" else data / "state" / "review_checkouts" / "tok" / "repo"
    for folder in (now, first):
        folder.mkdir(parents=True)
    now, first = str(now), str(first)
    reader = _Reader(thread={**THREAD, "repoRoot": first})
    thread_full_access(reader, now, data, "thread-1", "/w")
    assert reader.threads == ["thread-1"]
    reads = [(first, {"temporary": True}), (now, {"temporary": True})]
    assert reader.calls == reads
    for denied in (now, first):
        refusing = _Reader(thread={**THREAD, "repoRoot": first}, refusal=_denial(), denied={denied})
        with pytest.raises(ClaudexorUnavailable) as refused:
            thread_full_access(refusing, now, data, "thread-1", "/w")
        assert refused.value.code == "trust_full_access_required"
        assert refusing.calls == (reads[:1] if denied == first else reads)
    for change, copy in (({"workspaceRoot": "/other"}, "/w"), ({"workspaceMode": "in_place"}, "/w"),
                         ({"id": "thread-2"}, "/w"), ({"repoRoot": None}, "/w"), ({"repoRoot": " "}, "/w"), ({}, "")):
        unbound = _Reader(thread={**THREAD, "repoRoot": first, **change})
        with pytest.raises(ClaudexorUnavailable) as refused:
            thread_full_access(unbound, now, data, "thread-1", copy)
        assert refused.value.code == "thread_binding_unproven" and unbound.calls == [], change


def test_a_review_thread_on_its_own_scope_a_new_one_or_an_ordinary_scope_reads_as_before(tmp_path):
    data, project = tmp_path / "data", tmp_path / "owner" / "repo"
    scope = data / "task_drives" / "task-1" / "candidate"
    for folder in (scope, project):
        folder.mkdir(parents=True)
    scope, project = str(scope), str(project)
    reader = _Reader(thread={**THREAD, "repoRoot": scope})
    thread_full_access(reader, scope, data, "thread-1", "/w")  # its own scope: one read
    thread_full_access(reader, scope, data, "", "/w")  # a thread this turn makes: delegated, no record yet
    thread_full_access(reader, project, data, "", "/w")  # the first dispatch on an ordinary scope keeps its grant
    thread_full_access(reader, project, data, "thread-1", "/w")  # even an ordinary subject must honor the original scope
    thread_full_access(reader, project, data, "thread-1", "/w", read_only=True)
    assert reader.threads == ["thread-1"] * 3
    assert reader.calls == [(scope, {"temporary": True})] * 2 + [(project, {})] + [
        (scope, {"temporary": True}), (project, {"temporary": True})] * 2


@pytest.mark.parametrize("plan_setup", ["folderless"], indirect=True)
def test_folderless_plan_refuses_copy_promotion_before_full_access(plan_setup, monkeypatch):
    """A ready plan's own input folder cannot become the source of a copy on its existing thread."""
    from pathlib import Path
    from urllib.parse import parse_qs, urlsplit

    from ouroboros.config import CLAUDEXOR_TRUST_SOURCE_MIN_VERSION
    from ouroboros.gateways.claudexor import ClaudexorGateway

    p = plan_setup
    p.snapshot["access"] = "full"
    p.engine.engine_version = CLAUDEXOR_TRUST_SOURCE_MIN_VERSION
    p.engine.trust_source_named = True
    p.engine.questions = {"parse": "found", "questions": []}
    catalog = p.engine.agent_capabilities()
    monkeypatch.setattr(p.engine, "agent_capabilities", lambda: {
        **catalog, "mutability": {"workspaceKinds": ["directory"]}})
    run_request, trust_requests = p.engine._request, []

    def request(method, path, *, json_body=None, headers=None):
        url = urlsplit(path)
        if url.path == "/v2/trust":
            trust_requests.append((method, path, json_body))
            (thread,) = p.engine.threads.values()
            scope = thread["thread"]["repoRoot"]
            state = {"repoRoot": scope, "path": "fixture-trust.yaml", "accessDefault": "workspace_write"}
            if method == "GET":
                assert parse_qs(url.query) == {"repoRoot": [scope]}
                return {"entries": [{**state, "allowFullAccess": False, "source": "default"}]}
            assert method == "POST" and json_body == {"repoRoot": scope, "allowFullAccess": True}
            return {**state, "allowFullAccess": True, "source": "file"}
        result = run_request(method, path, json_body=json_body, headers=headers)
        if path == "/v2/threads":
            p.engine.threads[result["id"]]["thread"].update(
                workspaceMode=json_body["workspace"], workspaceRoot=json_body.get("workspaceRoot"))
        return result

    monkeypatch.setattr(p.engine, "_request", request)
    monkeypatch.setattr(p.engine, "ensure_full_access", ClaudexorGateway.ensure_full_access.__get__(p.engine))

    first = p.start(mode="plan")
    assert first["status"] == "started", first
    prior, retained = p.finish(first["run_id"])
    assert retained["plan"]["readiness"] == "ready"
    assert prior.authority_ceiling["allowed_access"] == "full" and not prior.snapshot_id
    created, turn = p.engine.calls
    assert created[0] == "/v2/threads" and created[1]["workspace"] == "in_place"
    scope = Path(created[1]["scope"]["root"])
    assert scope.parent.parent == Path(prior.target_root) and (scope / "inputs.json").is_file()
    assert turn[0] == f"/v2/threads/{prior.thread_id}/turns" and turn[1]["access"] == "readonly"

    refused = p.start("Implement", continue_from=prior.run_id, mode="agent")
    assert refused["reason"] == "same_session_promotion_unsupported" and refused["definitely_unrun"] is True, refused
    assert p.engine.calls == [created, turn]
    assert not trust_requests


@pytest.mark.parametrize("target", ["copy", "folder", "owner"])
def test_a_promoted_plan_on_a_registered_copy_is_read_only_at_its_snapshot(plan_setup, monkeypatch, target):
    """A full-ceiling plan promoted through the real start on a delegated child's own registered copy: the turn sends
    no execution, so the thread's own record decides, as a source-naming engine projects it (thread-projection.ts
    ``workspaceMode``/``workspaceRoot``). A plan made at its snapshot is only read, again before a ``retry_of`` replay
    of its lost answer re-sends the turn (an engine naming no store lets it): a denial written since holds it pending
    under its key, nothing sent. The owner's ordinary project keeps its first grant, then its delegated replay reads it.
    An in-place thread on a plain folder keeps its first grant and enforces it itself on replay."""
    from dataclasses import replace

    p, grants, denied = plan_setup, [], []

    def trust(scope, temporary=False):
        grants.append((scope, temporary))
        if denied:
            raise _denial()

    p.snapshot["access"] = "full"
    if target == "folder":  # a plain folder's plan thread is made in place (test_delegate_plan_edges)
        folder = p.root.parent / (p.root.name + "-folder")
        folder.mkdir()
        p.ctx.workspace_root = str(folder)
        p.ctx.task_constraint = replace(p.ctx.task_constraint, write_root=str(folder))
    root = p.ctx.workspace_root
    if target != "owner":
        _record(p.root, root, task_id=p.ctx.task_id)
    p.engine.trust_source_named, p.engine.ensure_full_access = True, trust
    p.engine.questions = {"parse": "found", "questions": []}
    first = p.start(mode="plan")
    assert first["status"] == "started", first
    prior = p.finish(first["run_id"])[0]
    [made] = [body for path, body, _key in p.engine.calls if path == "/v2/threads"]
    p.engine.threads[prior.thread_id]["thread"].update(
        workspaceMode=made["workspace"], workspaceRoot=made.get("workspaceRoot"))
    if target == "folder":
        catalog = p.engine.agent_capabilities()
        monkeypatch.setattr(p.engine, "agent_capabilities",
                            lambda: {**catalog, "mutability": {"workspaceKinds": ["directory"]}})
    p.engine.fail_next = True  # the turn is accepted, its answer lost
    token = p.start("Implement it", continue_from=prior.run_id, mode="agent")["pending_invocation_id"]
    sent = list(p.engine.calls)
    path, request, _key = sent[-1]
    assert path == f"/v2/threads/{prior.thread_id}/turns" and request["access"] == "full"
    assert grants == [(root, target == "copy")]  # the read-only plan turn asked for none
    custody._CUSTODY.clear()
    if target != "folder":
        denied.append(True)
        held = p.start("", retry_of=token)
        assert p.engine.calls == sent and custody.invocation_record(p.root, token)["state"] == "pending", held
        assert (held["reason"], held["pending_invocation_id"]) == ("trust_full_access_required", token), held
        denied.clear()
    result = p.start("", retry_of=token)
    assert result["status"] == "started", result
    assert p.engine.calls == sent + [sent[-1]] and len(p.engine.accepted) == 2  # the same key and turn, once more
    assert grants == [(root, target == "copy")] + ([(root, True)] * 2 if target != "folder" else [])


@pytest.mark.parametrize("scope_kind", ["temporary", "ordinary"])
@pytest.mark.parametrize("case", ["denied", "accepted", "store"])
def test_a_lost_full_start_is_read_again_only_before_its_replay_may_re_send(plan_setup, monkeypatch, case, scope_kind):
    """``retry_of`` reads either scope without granting it when the legacy engine permits replay of the same key.
    A later denial holds the unknown invocation pending; allowance sends the same bytes. A lookup of an accepted
    run or a refusal at its store fence never gets as far as this trust read."""
    p, reads, denied = plan_setup, [], []

    def trust(scope, temporary=False):
        reads.append((scope, temporary))
        if denied:
            raise _denial()

    p.snapshot["access"] = "full"
    root = p.ctx.workspace_root
    initial = [(root, scope_kind == "temporary")]
    if scope_kind == "temporary":
        _record(p.root, root, task_id=p.ctx.task_id)
    p.engine.trust_source_named, p.engine.ensure_full_access = True, trust
    p.engine.fail_next = True  # accepted, its answer lost
    token = p.start("Edit README.md")["pending_invocation_id"]
    sent = list(p.engine.calls)
    assert sent[-1][0] == "/v2/runs" and sent[-1][1]["execution"]["delegated"] is True and reads == initial
    if case == "accepted":
        monkeypatch.setattr(p.engine, "operations", lambda: [{"method": "POST", "path": "/v2/runs/lookup"}], raising=False)
        monkeypatch.setattr(p.engine, "lookup_run", lambda body, *, idempotency_key: {
            "status": "found", "storeId": "store-plan", "handle": {
                "jobId": "accepted", "runId": p.engine.accepted[idempotency_key]["runId"], "state": "running"}},
            raising=False)
    elif case == "store":
        p.engine.store_identity = "store-b"
    denied.append(True)
    custody._CUSTODY.clear()
    answer = p.start("", retry_of=token)
    assert p.engine.calls == sent, answer  # nothing re-sent
    assert custody.invocation_record(p.root, token)["state"] == ("started" if case == "accepted" else "pending")
    if case != "denied":
        assert answer.get("recovered_without_start") if case == "accepted" else (
            answer.get("reason") == "invocation_store_unproven"), answer
        assert reads == initial
        return
    assert (answer["reason"], answer["pending_invocation_id"]) == ("trust_full_access_required", token), answer
    assert "definitely_unrun" not in answer
    denied.clear()
    retried = p.start("", retry_of=token)
    assert retried["status"] == "started", retried
    assert p.engine.calls == sent + [sent[-1]] and len(p.engine.accepted) == 1  # one key, one body, one run
    assert reads == initial + [(root, True)] * 2  # neither permitted replay can grant


# --- a pending review START's sends (the coordinator: test_review_explicit_continuation; a seat: test_review_session_rights)

def _continuation(data, root, *, handoff=HANDOFF_UNSENT, operation="", row=None, **body):
    """One newly selected continuation's recorded START (synthetic), as its choice writes it; under another
    ``operation`` with no ``handoff``, a seat's first START."""
    from ouroboros.review_continuation import PREFIX

    operation = operation or f"{PREFIX}synthetic"
    request = {"prompt": "continue", "access": "full", "scope": {"kind": "project", "root": str(root)},
               "execution": {"isolation": "live", "delegated": True, "workspaceRoot": str(data / "area")}, **body}
    assert custody.emit(data, custody.START_REQUESTED, {
        "invocation_id": "selected-token", "task_id": "wave-task", "root_task_id": "wave-task",
        "surface": "scope_review", "slot_id": "scope_slot_1", "operation_id": operation, "request": request,
        "handoff": handoff, **(row or {})})
    invocation = SimpleNamespace(operation_id=operation, surface="scope_review",
                                 retry_state={"pending_invocation_id": "selected-token"})
    return invocation, custody.invocation_record(data, "selected-token")


def _subject(tmp_path, *, ordinary=False):
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    subject = tmp_path / "owner" / "project" if ordinary else data / "task_drives" / "task-1" / "subject"
    subject.mkdir(parents=True)
    return data, subject


@pytest.mark.parametrize("case", ["bound", "workspace-write", "not-delegated", "older-engine"])
def test_no_other_send_reads_trust_here(tmp_path, case):
    data, subject = _subject(tmp_path)
    body = {"access": "workspace_write"} if case == "workspace-write" else (
        {"execution": {"isolation": "live", "workspaceRoot": str(data / "area")}} if case == "not-delegated" else {})
    invocation, record = _continuation(data, subject, **body)
    reader = _Reader(named=case != "older-engine")
    read_continuation_denial(invocation, data, reader, record, "run-2" if case == "bound" else "")
    assert reader.calls == [] and reader.threads == []


@pytest.mark.parametrize("scope_kind", ["temporary", "ordinary"])
@pytest.mark.parametrize("handoff", ["unsent", "entered", "unrecorded", "first-start"])
def test_each_send_a_pending_start_may_still_make_reads_a_denial_and_a_refusal_keeps_it_pending(tmp_path, handoff, scope_kind):
    """A continuation's first send, or a permitted replay of one whose handoff was entered (or never recorded), or of a
    seat's first START: a refusal is held only while its START is durably never handed off (a continuation's choice);
    any other start can now only be looked up."""
    data, subject = _subject(tmp_path, ordinary=scope_kind == "ordinary")
    invocation, record = _continuation(data, subject, operation="op-1" if handoff == "first-start" else "",
                                       handoff=HANDOFF_UNSENT if handoff in ("unsent", "entered") else None)
    if handoff == "entered":  # its admitted send marked it handed off, one way
        assert custody.emit(data, custody.START_HANDOFF, {"invocation_id": "selected-token", "task_id": "wave-task"})
        record = custody.invocation_record(data, "selected-token")
        assert record["handoff"] == HANDOFF_ENTERED
    reader = _Reader()
    read_continuation_denial(invocation, data, reader, record, "")
    assert reader.calls == [(str(subject), {"temporary": True})] and reader.threads == []
    refusing = _Reader(refusal=_denial())
    with pytest.raises(ReviewRouteUnavailable) as refused:
        read_continuation_denial(invocation, data, refusing, record, "")
    unsent = handoff == "unsent"
    assert (refused.value.held_before_send, refused.value.code) == (
        unsent, "trust_full_access_required" if unsent else REVIEW_START_LOOKUP_ONLY)
    assert refusing.calls == [(str(subject), {"temporary": True})]
    assert custody.invocation_record(data, "selected-token") == record  # nothing settled, marked or sent


@pytest.mark.parametrize("case", ["bound", "row-only", "moved", "moved-denied", "rebound", "two-copies", "ordinary"])
def test_a_continued_thread_turn_is_read_only_on_its_own_delegated_binding(tmp_path, case):
    """A thread's turns send no execution: the one copy its START names (body or row) must be the copy its own
    record binds, else nothing is read or sent; the scope it was made on, when its subject moved since, is read too."""
    data, subject = _subject(tmp_path, ordinary=case == "ordinary")
    area, elsewhere, first = str(data / "area"), str(data / "elsewhere"), tmp_path / "owner" / "repo"
    first.mkdir(parents=True)
    row = {"execution_root": area if case == "row-only" else elsewhere} if case in ("row-only", "two-copies") else {}
    invocation, record = _continuation(data, subject, row=row, _use_thread=True, _thread_id="thread-1",
                                       **({"execution": None} if case == "row-only" else {}))
    made_on = str(first) if case.startswith("moved") else str(subject)
    reader = _Reader(thread={"id": "thread-1", "repoRoot": made_on, "workspaceMode": "delegated",
                             "workspaceRoot": elsewhere if case == "rebound" else area},
                     refusal=_denial() if case == "moved-denied" else None, denied={str(first)})
    if case in ("rebound", "two-copies", "moved-denied"):
        with pytest.raises(ReviewRouteUnavailable) as refused:
            read_continuation_denial(invocation, data, reader, record, "")
        assert refused.value.held_before_send is True  # never handed off: its start stays resumable under its key
        assert refused.value.code == ("trust_full_access_required" if case == "moved-denied" else "thread_binding_unproven")
    else:
        read_continuation_denial(invocation, data, reader, record, "")
    assert reader.threads == ["thread-1"]
    current, original = (str(subject), {"temporary": True}), (str(first), {"temporary": True})
    assert reader.calls == {"bound": [current], "row-only": [current], "ordinary": [current],
                            "moved": [original, current], "moved-denied": [original]}.get(case, [])
