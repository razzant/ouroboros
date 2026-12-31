"""Remote reviewer seats (``remote_engines``) at the consumers that actually run them and keep their work.

The production review pool keeps a marked row's remote engine all the way to the seat's gateway: on the slot the pool
builds, in the aligned vectors the commit, skill and result surfaces dispatch from, on the slot their fan-out builds,
at the start that chooses the gateway, and on ``/review``'s deep self-review row; a seat on the owned engine stays
there. A writable remote seat checks a staged copy on the engine's host: its own capture brings that copy's result
and ``.review-evidence/`` home, receipt first, before the local copy goes, and the host copy stays until it has.
Against the stand in ``tests/_remote_engine_stand.py``: no real SSH, host, engine, model or account is used.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import json
import pathlib
import subprocess
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import delegate_custody_current as current
from ouroboros import remote_engines, remote_retirement, remote_workspace
from ouroboros import review_checking as rc
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from tests._remote_engine_stand import STORE
from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool

pytest_plugins = ("tests._remote_engine_stand",)


def _remote_row(subagent_id: str = "remote-reviewer", access: str = "readonly") -> dict:
    row = pool_seat(subagent_id, "codex=gpt-6", kind="agent_session", profile_id="remote-main", access=access)
    row["route"]["engine"] = "vps"
    return row


def _git(root, *args):
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True).stdout


def _author(tmp_path) -> pathlib.Path:
    repo = tmp_path / "author"
    repo.mkdir()
    for args in (("init", "-q"), ("config", "user.email", "a@b"), ("config", "user.name", "a")):
        _git(repo, *args)
    (repo / ".gitignore").write_text(".review-drive/\nbuild/\n.cache/\n")
    (repo / "f.txt").write_text("v0\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "init")
    return repo


def _owned_gateway():
    raise ClaudexorUnavailable("daemon_unreachable", "no owned engine answers in this test")


# --- the pool keeps where a seat runs -----------------------------------------------------------------------

def test_the_pools_remote_seat_keeps_its_engine_through_the_vectors_to_its_gateway(tmp_path, monkeypatch):
    """The pool every review surface reads: a marked remote row's seat carries its engine on the pool's slot, in the
    commit/skill/result aligned vectors (an oversize packet's api drop too), on the slot their fan-out builds and
    into the start that picks the seat's gateway; the local row beside it stays on the owned engine."""
    from ouroboros import execution_domain
    from ouroboros.review_execution import (ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session,
                                            session_route_for_review_slot)
    from ouroboros.reviewer_slot_config import commit_triad_delivery, review_pool_slots
    from ouroboros.tools import review_admission as admission
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_multi_model import _multi_model_review_async

    set_review_pool(monkeypatch, pool_roster(_remote_row(), pool_seat("local-reviewer", "codex=gpt-6",
                                                                      kind="agent_session")))
    slots = review_pool_slots()
    assert [(slot.slot_id, getattr(slot, "engine", "")) for slot in slots] == [("remote-reviewer", "vps"),
                                                                                ("local-reviewer", "")]
    assert [session_route_for_review_slot(slot).engine for slot in slots] == ["vps", ""]
    plan = admission.seat_vectors(commit_triad_delivery())
    assert plan.get("engines") == ["vps", ""] and admission.drop_api_rows(plan).get("engines") == ["vps", ""]

    built: dict = {}

    def _capture(request, *, slots, drive_root, llm, usage_ctx=None):
        built[slots[0].slot_id] = slots[0]
        return SimpleNamespace(actors=[{"slot_id": slots[0].slot_id, "model": slots[0].model, "status": "ok",
                                        "raw_text": "[]", "usage": {}, "prompt_ref": {}, "response_ref": {}}])

    monkeypatch.setattr("ouroboros.review_substrate.run_review_request", _capture)
    (tmp_path / "gov").mkdir()
    (tmp_path / "data").mkdir()
    ctx = ToolContext(repo_dir=tmp_path / "gov", drive_root=tmp_path / "data")
    ctx.task_id = "t-pool"
    asyncio.run(_multi_model_review_async("staged diff", "", list(plan["models"]), ctx, routes=list(plan["routes"]),
                                          row_plan=plan, session_task="BRIEF", session_root=""))
    assert {sid: session_route_for_review_slot(slot).engine for sid, slot in built.items()} == {
        "remote-reviewer": "vps", "local-reviewer": ""}

    asked = []

    def _gateway(record, root, engine="", custody_root=None):
        asked.append(engine)
        raise ReviewRouteUnavailable("stopped at the seat's gateway choice", code="test_stop")

    monkeypatch.setattr(execution_domain, "seat_gateway", _gateway)
    for slot_id in ("remote-reviewer", "local-reviewer"):
        invocation = SessionInvocation(task_id="t-pool", surface="multi_model_review", slot_id=slot_id, timeout_sec=60,
                                       session_route=session_route_for_review_slot(built[slot_id]))
        with pytest.raises(ReviewRouteUnavailable, match="gateway choice"):
            run_delegated_review_session(prompt="review", root=str(tmp_path), custody_drive=tmp_path / "custody",
                                         invocation=invocation)
    assert asked == ["vps", ""]  # the remote seat is never started on the owned engine in its place


def _result(tmp_path, monkeypatch, workspace="", *, drive=None):
    """A result frozen as ``result_subject`` freezes it, on a remote and an owned seat: two produced files' exact copies
    (one named twice) in the task's store beside an earlier result's copy that is not this subject's, and the subject's
    own text retained there: ``(ctx, subject, its retained text)``."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tools import review_result as rr
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_subject import ReviewSubjectSpec

    set_review_pool(monkeypatch, pool_roster(_remote_row(), pool_seat("local-reviewer", "codex=gpt-6",
                                                                      kind="agent_session")))
    drive = drive if drive is not None else tmp_path / "data"
    drive.mkdir()
    ctx = ToolContext(repo_dir=tmp_path, drive_root=drive, task_id="t-result")
    folder = task_artifact_dir_path(ctx.drive_root, "t-result", create=True) / "source_handles" / "tool_results"
    folder.mkdir(parents=True, exist_ok=True)
    copies = []
    for data, ext in ((b"# the report\n", "md"), (b"\x89PNG exact bytes\x00", "png"), (b"# the report\n", "md")):
        sha = hashlib.sha256(data).hexdigest()
        (folder / f"result-material-{sha[:16]}-{sha}.{ext}").write_bytes(data)
        copies.append((str(folder / f"result-material-{sha[:16]}-{sha}.{ext}"), sha, len(data)))
    (folder / "result-material-0123456789abcdef-earlier.md").write_text("an earlier result's copy")
    text = rr._SUBJECT_HEAD + "asked\n\n" + "".join(f"- produced (sha256 {sha}; {size} bytes; exact copy: {path})\n"
                                                    for path, sha, size in copies)
    source = rr.subject_source(ctx, text)
    spec = ReviewSubjectSpec(root_kind=rr.RESULT_ROOT_KIND, root=workspace or str(source.parent), kind=rr.RESULT_KIND,
                             governance_root=str(tmp_path), surface="result", layer=rr.RESULT_LAYER)
    return ctx, rr.FrozenResult(spec=spec, diff_text=text, diff_sha=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                                tree_sha="answer", parent_sha="", copies=tuple(copies), workspace=workspace), source


def test_every_result_seat_reads_one_brief_and_a_remote_one_gets_exactly_what_it_names(tmp_path, monkeypatch):
    """#5066: the retained subject and copies a result brief names travel to a seat on another engine, so every seat
    reads one brief (one digest; one retrieving contract variant per retained subject or none). The wave's typed host
    files are that text and the inventory's copies, each once, bound to their sha256 and size and read from the
    task's store; with no workspace nothing else of the subject's folder travels. A panel on the owned engine names
    none, and a seat there never sends them."""
    from ouroboros.review_execution import SessionInvocation
    from ouroboros.review_session_preparation import prepare_review_session_request
    from ouroboros.subagents import parse_subagent_harness
    from ouroboros.tools import review_result as rr

    ctx, subject, source = _result(tmp_path, monkeypatch)
    plan = rr.prepare_result_review(ctx, subject)[0]["row_plan"]
    assert plan["engines"] == ["vps", ""] and len(set(plan["brief_shas"])) == 1
    assert rr._READ_SUBJECT.format(source=source) in plan["session_tasks"][0]
    assert len(rr.result_contract_words(remote=True)[2]) == 2
    sources = plan["session_host_sources"]
    assert [(row["path"], row["sha256"], row["size"]) for row in sources["_host_inputs"]] == [
        (str(source), subject.diff_sha, len(subject.diff_text.encode("utf-8"))), *dict.fromkeys(subject.copies)]
    assert {(row["kind"], row["type"], row["root"]) for row in sources["_host_inputs"]} == {
        ("input", "file", str(source.parents[2]))}
    assert sources["_result_source"]["neutral"] is True
    assert not rr.result_host_sources(ctx, dataclasses.replace(subject, workspace=str(tmp_path)),
                                      source)["_result_source"]["neutral"]
    route = parse_subagent_harness("codex=gpt-6")
    owned = prepare_review_session_request(
        SessionInvocation(task_id="t-result", surface="multi_model_review", slot_id="local-reviewer", timeout_sec=60,
                          session_route=route, host_sources=sources), route, prompt="p", root=str(tmp_path),
        thread_id="", schema_asked=False, input_limit={"prompt_budget": 10**7}, gateway=SimpleNamespace(),
        capabilities={})
    assert not {"_host_inputs", "_result_source", "_ordinary_ask_input"} & set(owned)
    set_review_pool(monkeypatch, pool_roster(pool_seat("local-reviewer", "codex=gpt-6", kind="agent_session")))
    assert "session_host_sources" not in rr.prepare_result_review(ctx, subject)[0]["row_plan"]


@pytest.mark.parametrize("case", ["historical", "unbound"])
def test_remote_result_refuses_unbound_sources_before_retaining_a_new_subject(tmp_path, monkeypatch, case):
    from ouroboros.tools import review_result as rr

    ctx, subject, _ = _result(tmp_path, monkeypatch)
    if case == "historical":
        subject = rr._historical_subject(subject, subject.diff_text, subject.diff_sha)
        assert subject.copies is None
    else:
        ctx.task_id = ""
        assert subject.copies

    read_source, source_calls = rr.subject_source, []

    def see_source(ctx, text, *, loose=False):
        source_calls.append(loose)
        return read_source(ctx, text, loose=loose)

    monkeypatch.setattr(rr, "subject_source", see_source)
    set_review_pool(monkeypatch, pool_roster(_remote_row()))
    prepared, error, blocked = rr.prepare_result_review(ctx, subject)
    assert prepared is None and blocked is True
    assert "Remote result sources are not bound" in error
    assert ctx._last_review_block_reason == "degraded_source_unreachable"
    assert source_calls == []

    set_review_pool(monkeypatch, pool_roster(pool_seat("local-reviewer", "codex=gpt-6", kind="agent_session")))
    prepared, error, blocked = rr.prepare_result_review(ctx, subject)
    assert error is None and blocked is False
    plan = prepared["row_plan"]
    assert plan["engines"] == [""] and "session_host_sources" not in plan
    assert subject.diff_text in plan["session_tasks"][0]
    assert source_calls == [False]


def test_a_remote_deep_review_row_is_asked_and_run_on_its_engine(tmp_path, monkeypatch):
    """``/review`` on a remote catalog row: its route health is asked of that engine and the slot it runs carries it;
    the same row on the owned engine stays there."""
    from ouroboros import deep_self_review, execution_domain
    from ouroboros.configured_subagents import parse_configured_subagents
    from ouroboros.review_execution import session_route_for_review_slot
    from ouroboros.reviewer_slot_config import _catalog_row_slot

    remote = _catalog_row_slot(parse_configured_subagents({"enabled": True, "items": [_remote_row()]}).items[0], {})
    local = dataclasses.replace(remote, engine="")
    asked = []

    def _gateway(engine="", **_kwargs):
        asked.append(engine)
        raise RuntimeError("no engine is reached in this test")

    monkeypatch.setattr(execution_domain, "native_gateway", _gateway)
    assert deep_self_review._session_route_reason(remote).startswith("agent_service_unavailable")
    assert deep_self_review._session_route_reason(local).startswith("agent_service_unavailable")
    assert asked == ["vps", ""]

    class _Stop(Exception):
        pass

    built = {}

    def _executor(assignment, llm=None):
        built["slot"] = assignment.slot
        raise _Stop()

    monkeypatch.setattr("ouroboros.review_execution._review_route_executor", _executor)
    repo = pathlib.Path(__file__).resolve().parents[1]
    (tmp_path / "drive").mkdir()
    with pytest.raises(_Stop):
        deep_self_review._run_retrieving_review(repo, tmp_path / "drive", None, lambda _text: None, remote,
                                                task_id="t-deep", deadline_at="")
    assert session_route_for_review_slot(built["slot"]).engine == "vps"


# --- a remote seat's work comes home through its own capture -------------------------------------------------

_VIEW = "a" * 64  # the content address of the brief's paged subject view (``review_brief_coupling``)
_DIFF = b"diff --git a/f.txt b/f.txt\n--- a/f.txt\n+++ b/f.txt\n@@ -1 +1 @@\n-v0\n+v1 subject\n"


def _subject(tmp_path):
    """The author's staged change frozen as the commit gate freezes it (``SUBJECT_INDEX``), beside the brief's paged
    view of that change the host materialized in the review root: ``(author, data, source)``."""
    author = _author(tmp_path)
    (author / "f.txt").write_text("v1 subject\n")
    _git(author, "add", "f.txt")
    view = author / ".review-drive" / "t-seat" / f"{_VIEW}.txt"
    view.parent.mkdir(parents=True)
    view.write_bytes(_DIFF)
    data = tmp_path / "data"
    return author, data, rc.freeze_checking_source(author, data_root=data, subject=rc.SUBJECT_INDEX)


def _send(data, request, *, operation, invocation, custody_facts, delivery=None, **start):
    """Prepare retained inputs, record the start, then stage and POST: ``(handle, engine_ref)``."""
    from ouroboros.review_session_preparation import prepare_review_transfer, staged_start_options

    client = remote_engines.gateway("vps")
    try:
        client.custody_root = data
        facts = {} if delivery is None else delivery
        with prepare_review_transfer(client, request, invocation, facts) as transfer:
            assert custody.record_start_requested(
                data, run_id="", task_id="t-seat", invocation_id=invocation, operation_id=operation,
                idempotency_key=invocation, request=request, route="codex", surface="multi_model_review",
                slot_id="remote-reviewer", engine_ref=dict(client.engine_ref),
                **({"work_order_source_request": delivery} if delivery is not None else {}), **custody_facts, **start)
            options = staged_start_options(client, facts, recovering=False, prepared_transfer=transfer)
            return client.start_run(request, idempotency_key=invocation, **options), dict(client.engine_ref)
    finally:
        client.close()


def _remote_seat(host, tmp_path, access="workspace_write", delivery=None, host_sources=None):
    """A seat prepared for the remote engine (``session_checking``; ``delivery`` receives its bare ``service_gap``),
    its real wire request (``prepare_review_session_request``, with the wave's typed ``host_sources``) recorded and
    staged on the host."""
    from ouroboros.review_execution import SessionInvocation
    from ouroboros.review_session_preparation import prepare_review_session_request
    from ouroboros.subagents import delegated_run_shape, parse_subagent_harness

    author, data, source = _subject(tmp_path)
    shape = delegated_run_shape(False, access)
    client = remote_engines.gateway("vps")
    try:
        checking = rc.session_checking(client, custody_drive=data, task_id="t-seat", operation_id="op-remote",
                                       root=str(author), source=source, shape=shape, route_id="codex",
                                       delivery_facts=delivery)
    finally:
        client.close()
    route = dataclasses.replace(parse_subagent_harness("codex=gpt-6"), engine="vps")
    invocation = SessionInvocation(task_id="t-seat", surface="multi_model_review", slot_id="remote-reviewer",
                                   timeout_sec=600, session_route=route, access=access, host_sources=host_sources)
    request = prepare_review_session_request(invocation, route, prompt="review the staged change", root=str(author),
                                             thread_id="", schema_asked=False, ephemeral=True, shape=shape,
                                             execution=checking["execution"], instructions=checking["instructions"],
                                             **({"gateway": client, "capabilities": {}} if host_sources else {}))
    handle, ref = _send(data, request, operation="op-remote", invocation="inv-seat", custody_facts=checking["custody"])
    return SimpleNamespace(author=author, data=data, source=source, checking=checking, request=request, ref=ref,
                           run_id=handle["runId"], work=host.remote_root / "inv-seat" / "work",
                           area=pathlib.Path(checking["execution"]["workspaceRoot"]))


def _sent(host):
    """The body the engine received for the seat's start."""
    return next(call["body"] for call in host.state["calls"] if call["path"] == "/v2/runs" and call["key"] == "inv-seat")


def _review_on_host(work, name="report.md", text="what I checked on the host"):
    """What a reviewer leaves in its host copy: a changed and a new file, an ignored output and its evidence."""
    (work / "f.txt").write_text("v2 by the reviewer\n")
    (work / "new.txt").write_text("a reproduction\n")
    (work / ".cache").mkdir(exist_ok=True)
    (work / ".cache" / "cache.bin").write_bytes(b"\0" * 64)  # Git-ignored on the host: named, never sent
    (work / ".review-evidence").mkdir(exist_ok=True)
    (work / ".review-evidence" / name).write_text(text)


def _started(seat, run_id, *, invocation="inv-seat", continuation_of=""):
    entry = custody.RunCustody(run_id=run_id, task_id="t-seat", invocation_id=invocation, route_id="codex",
                               model="gpt-6", access="workspace_write", mode="agent", ledger_root=str(seat.data),
                               engine_ref=dict(seat.ref), daemon_store_id=STORE, continuation_of=continuation_of,
                               **seat.checking["custody"])
    assert custody.record_started(seat.data, entry)
    assert custody.emit(seat.data, custody.SETTLED, {"run_id": run_id, "task_id": "t-seat"})


def test_a_remote_seat_is_told_what_its_host_copy_holds_and_names_no_path_of_this_computer(host, tmp_path):
    """The engine's actual staged start body: a remote seat is never told that ``git diff --cached``, the frozen
    parent or the original root shows the subject (on that host its copy is one fresh commit, with no parent object
    and no original root); it is pointed at the brief's ``.review-drive/`` view, which travelled byte-exact with its
    copy. A local seat's words are unchanged. The stand's route negotiates no writable root, so the seat owns no
    scratch: it is sent to its own host for one, in the checking text and in the environment facts, and no local
    cache is named."""
    from ouroboros.delegate_start_instructions import scratch_fact
    from ouroboros.workspace_preflight import package_downloads_root

    seat = _remote_seat(host, tmp_path)
    assert "auxiliaryWritableRoots" not in seat.checking["execution"]
    words = _sent(host)["instructions"]
    for local_only in ("`git diff --cached` is the subject", "always is", "linked worktree", "is read-only reference"):
        assert local_only not in words
    assert "fresh Git repository whose one commit is this copy as the run started" in words
    assert "the `.review-drive/` view it names in this copy" in words and f"{seat.area} -> {seat.work}" in words
    assert (seat.work / ".review-drive" / "t-seat" / f"{_VIEW}.txt").read_bytes() == _DIFF  # the change, readable
    assert _git(seat.work, "rev-list", "--count", "HEAD").strip() == "1" and not _git(seat.work, "diff", "--cached")
    assert _git(seat.work, "show", "HEAD:f.txt") == "v1 subject\n"  # the subject's files as frozen
    assert subprocess.run(["git", "-C", str(seat.work), "cat-file", "-e", f"{seat.source['parent']}^{{commit}}"],
                          capture_output=True).returncode != 0  # the parent the local words name is not there
    local = rc.checking_instructions(str(seat.area), seat.source, str(seat.author), "⟨scratch⟩")
    assert local == rc.checking_instructions(str(seat.area), seat.source, str(seat.author), "⟨scratch⟩", remote=False)
    assert "so `git diff --cached` is the subject until you change it" in local and "linked worktree" in local
    assert scratch_fact(remote=True) in words and scratch_fact() not in words
    assert str(package_downloads_root(seat.data)) not in words and "is not mounted on this remote engine" in words


def test_a_remote_full_access_seat_is_not_told_that_a_scratch_of_this_computer_is_its_own(host, tmp_path, monkeypatch):
    """Full access makes (and here really holds) a scratch on THIS computer and sends the engine no root: the staged
    start maps none of it, so the POST body names no path of this computer, claims no grant and no failure, and
    sends the seat to choose its own place on the host; its receipt records no gap. Local allocation is unchanged."""
    from ouroboros import review_session_preparation as preparation
    from ouroboros.delegate_start_instructions import UNOWNED_SCRATCH, scratch_fact
    from ouroboros.workspace_preflight import ServiceDirectories, package_downloads_root

    scratch = tmp_path / "local-scratch"
    scratch.mkdir()
    monkeypatch.setattr(preparation, "seat_service_directories",
                        lambda *_a, **_k: ServiceDirectories(scratch=str(scratch)))
    delivery: dict = {}
    seat = _remote_seat(host, tmp_path, "full", delivery)
    sent = _sent(host)
    words = sent["instructions"]
    assert delivery == {} and scratch.is_dir() and "auxiliaryWritableRoots" not in sent["execution"]
    assert str(scratch) not in words and scratch_fact(remote=True) in words and UNOWNED_SCRATCH in words
    assert "could not be made" not in words and str(package_downloads_root(seat.data)) not in words
    assert "is not mounted on this remote engine" in words


@pytest.mark.parametrize("access", ["full", "workspace_write"])
def test_a_remote_seat_hears_and_records_only_a_failed_preparation_it_could_have_used(host, tmp_path, monkeypatch,
                                                                                       access):
    """The host's real allocation fails on THIS computer (a full disk). A full seat's scratch there would never have
    been a folder of its engine's host, so its failure costs the seat nothing: the start body names neither the failure
    nor that path, keeps the rule for choosing its own place, and the receipt records no gap. A ``workspace_write``
    seat whose granted host folders could not be prepared is still told so, and its receipt keeps the bare code."""
    from ouroboros import workspace_preflight
    from ouroboros.delegate_start_instructions import UNOWNED_SCRATCH, scratch_fact

    full = tmp_path / "full-disk"

    def _no_space(*_args, **_kwargs):
        raise OSError(28, "No space left", str(full))

    monkeypatch.setattr(workspace_preflight, "_route_row",  # a route whose engine negotiates host folders
                        lambda *_a: {"id": "codex", "accessControl": {"auxiliaryWritableRoots": True}})
    monkeypatch.setattr(workspace_preflight, "_session_scratch", _no_space)
    delivery: dict = {}
    _remote_seat(host, tmp_path, access, delivery)
    sent = _sent(host)
    words = sent["instructions"]
    assert "auxiliaryWritableRoots" not in sent["execution"] and "service_gap" not in json.dumps(sent)
    if access == "full":
        assert delivery == {} and "scratch_unavailable" not in words and "No space left" not in words
        assert str(full) not in words and UNOWNED_SCRATCH in words and scratch_fact(remote=True) in words
    else:
        assert delivery == {"service_gap": "service_directories_unavailable"}
        assert ("the host could not prepare the folders to grant this run (service_directories_unavailable: "
                "OSError: ") in words


def test_a_remote_seat_granted_roots_is_told_they_are_its_own_folders_on_the_host(host, tmp_path, monkeypatch):
    """A granted scratch IS mapped by the staged start (``auxiliaryWritableRoots``): the seat keeps it, and its
    download caches are described as this run's own folders on the host, never as a cache shared by sessions."""
    from ouroboros import review_session_preparation as preparation
    from ouroboros.delegate_start_instructions import scratch_fact
    from ouroboros.workspace_preflight import ServiceDirectories

    roots = tuple(str(tmp_path / "grant" / name) for name in ("scratch", "uv", "pip", "npm"))
    monkeypatch.setattr(preparation, "seat_service_directories",
                        lambda *_a, **_k: ServiceDirectories(roots=roots, scratch=roots[0]))
    seat = _remote_seat(host, tmp_path)
    sent = _sent(host)
    words = sent["instructions"]
    assert sent["execution"]["auxiliaryWritableRoots"] != list(roots)  # the host's own folders, not this computer's
    assert scratch_fact(granted=roots[0], remote=True) in words and "removed with its host folder" in words
    assert "never shared across sessions" in words and "Shared download cache" not in words
    assert f"{roots[0]} -> {seat.work.parent / 'aux' / '0'}" in words


def test_a_remote_seats_work_comes_home_through_its_capture_before_either_copy_goes(host, tmp_path, monkeypatch):
    """The terminal capture brings the host copy's changes and ``.review-evidence/`` into the seat's own copy and
    retains them under a receipt naming the run, the patch and the evidence by digest, and the host copy's ignored
    outputs by name only (as a local capture names them); only then does the local copy go, and only after that
    receipt may the reconcile sweep retire the host copy. Nothing reaches the product."""
    from ouroboros import delegate_continuation
    from ouroboros.delegate_custody_reconcile import reconcile_orphaned_runs

    seat = _remote_seat(host, tmp_path)
    _review_on_host(seat.work)
    _started(seat, seat.run_id)
    host.state["run_states"] = {seat.run_id: "succeeded"}
    monkeypatch.setattr(delegate_continuation, "still_continuable", lambda *_a, **_k: False)
    assert remote_retirement.copy_hold(seat.data, current.run(seat.data, seat.run_id)) == "review_capture_owed"
    reconcile_orphaned_runs(seat.data, running_task_ids=set(), gateway_factory=_owned_gateway)
    assert seat.work.is_dir()  # the host copy waits for the seat's receipt

    done = rc.terminal_seat_evidence(seat.data, "t-seat", "op-remote", {"summary": {"state": "succeeded"}})
    assert done["status"] == "retained", done
    returned = done["remote_result"]
    assert (returned["run_id"], returned["state"], returned["evidence"]["state"]) == (seat.run_id, "applied", "returned")
    assert {"M\tf.txt", "A\tnew.txt"} <= set(done["changed"]) and done["ignored_not_retained"] == [".cache/"]
    kept = pathlib.Path(done["evidence_dir"])
    assert (kept / "files" / ".review-evidence" / "report.md").read_text() == "what I checked on the host"
    assert not [path for path in kept.rglob("*") if ".cache" in path.relative_to(kept).parts]  # bytes never sent
    patch = (kept / "remote" / remote_workspace.RESULT_PATCH_NAME).read_bytes()
    assert hashlib.sha256(patch).hexdigest() == returned["sha256"] and b".review-evidence" not in patch
    assert b"cache.bin" not in patch and not seat.area.exists()  # the receipt came first, then the copy went
    assert (seat.author / "f.txt").read_text() == "v1 subject\n" and not (seat.author / "new.txt").exists()
    assert remote_retirement.copy_hold(seat.data, current.run(seat.data, seat.run_id)) == ""
    reconcile_orphaned_runs(seat.data, running_task_ids=set(), gateway_factory=_owned_gateway)
    assert not seat.work.parent.exists() and current.run(seat.data, seat.run_id).remote_copy_retired


def test_a_remote_seat_whose_work_cannot_come_home_keeps_both_copies(host, tmp_path, monkeypatch):
    """A start not yet recorded as started, a host whose evidence cannot be read, or a host copy Git cannot fully
    list never reads as complete: the capture fails closed with the reason, the local copy stays, the host copy is
    held for it; a later capture (the prune pass's retry) brings everything home."""
    from ouroboros import delegate_continuation

    seat = _remote_seat(host, tmp_path)
    _review_on_host(seat.work)
    terminal = {"summary": {"state": "succeeded"}}
    unbound = rc.terminal_seat_evidence(seat.data, "t-seat", "op-remote", terminal)
    assert unbound["status"] == "capture_failed" and "start_unbound" in unbound["error"] and seat.area.is_dir()
    _started(seat, seat.run_id)
    monkeypatch.setattr(delegate_continuation, "still_continuable", lambda *_a, **_k: False)
    with monkeypatch.context() as lost:
        lost.setattr(remote_workspace, "_return_evidence",
                     lambda *_a: {"state": "unreachable", "code": "remote_ssh_timeout"})
        unread = rc.capture_seat_evidence(seat.data, "t-seat", "op-remote")
    assert unread["status"] == "capture_failed" and "evidence_unread" in unread["error"]
    assert seat.area.is_dir() and not (seat.area / "new.txt").exists()  # nothing applied while the evidence is away
    locked = seat.work / "locked"  # a folder the host's Git cannot open: its outputs are unknown, never "none"
    locked.mkdir()
    locked.chmod(0)
    try:
        unlisted = rc.capture_seat_evidence(seat.data, "t-seat", "op-remote")
    finally:
        locked.chmod(0o700)
    assert unlisted["status"] == "capture_failed" and "unlisted" in unlisted["error"] and seat.area.is_dir()
    assert "ignored_not_retained" not in unlisted or unlisted["ignored_not_retained"] == []
    # the names listed before the evidence failed wait as debts, so the host copy is held for them
    assert remote_retirement.copy_hold(seat.data, current.run(seat.data, seat.run_id)) == "files_not_returned"
    locked.rmdir()
    done = rc.capture_seat_evidence(seat.data, "t-seat", "op-remote")
    assert done["status"] == "retained" and done["remote_result"]["state"] in ("applied", "already_applied")
    assert done["ignored_not_retained"] == [".cache/"] and not seat.area.exists()
    assert remote_retirement.copy_hold(seat.data, current.run(seat.data, seat.run_id)) == ""


def test_an_explicit_successor_holds_the_copy_and_brings_its_own_work_home(host, tmp_path, monkeypatch):
    """Explicit Continue of a stopped remote seat (``review_continuation``): the stopped run's capture brings its work
    into the held copy; the copy passes to the successor (``transfer_checking_copy``), whose recorded start (the
    original request, continued) restages it on the same engine; both host copies stay until the successor's own
    receipt, which brings the successor's run (the chain's tail) home with both turns' evidence."""
    from ouroboros import delegate_continuation
    from ouroboros.review_continuation import transfer_checking_copy

    seat = _remote_seat(host, tmp_path)
    _review_on_host(seat.work, "first.md", "the first turn")
    _started(seat, seat.run_id)
    monkeypatch.setattr(delegate_continuation, "still_continuable", lambda *_a, **_k: False)
    stopped = {"summary": {"state": "interrupted", "resumable": True}}
    held = rc.terminal_seat_evidence(seat.data, "t-seat", "op-remote", stopped, hold=True)
    assert held["status"] == "retained" and held["remote_result"]["run_id"] == seat.run_id
    assert (seat.area / "new.txt").is_file()  # the first turn's work waits in the held copy
    transfer_checking_copy(seat.data, "t-seat", "op-remote", "op-next")
    body = {**seat.request, "continueFrom": seat.run_id}
    handle, _ref = _send(seat.data, body, operation="op-next", invocation="inv-next",
                         custody_facts=seat.checking["custody"], continuation_of=seat.run_id)
    following = host.remote_root / "inv-next" / "work"
    assert (following / "new.txt").read_text() == "a reproduction\n"  # restaged from the held copy
    (following / "next.txt").write_text("the successor's check\n")
    (following / ".review-evidence" / "second.md").write_text("the second turn")
    _started(seat, handle["runId"], invocation="inv-next", continuation_of=seat.run_id)
    for run_id in (seat.run_id, handle["runId"]):  # the copy's current holder owes its receipt
        assert remote_retirement.copy_hold(seat.data, current.run(seat.data, run_id)) == "review_capture_owed"
    done = rc.terminal_seat_evidence(seat.data, "t-seat", "op-next", {"summary": {"state": "succeeded"}})
    assert done["status"] == "retained" and done["remote_result"]["run_id"] == handle["runId"], done
    assert {"A\tnext.txt", "A\tnew.txt", "M\tf.txt"} <= set(done["changed"]) and not seat.area.exists()
    kept = pathlib.Path(done["evidence_dir"]) / "files" / ".review-evidence"
    assert (kept / "first.md").read_text() == "the first turn" and (kept / "second.md").read_text() == "the second turn"
    for run_id in (seat.run_id, handle["runId"]):
        assert remote_retirement.copy_hold(seat.data, current.run(seat.data, run_id)) == ""


def _local_seat(tmp_path, monkeypatch):
    """A writable seat on the owned engine with the reviewer's local edit: ``(data, area)``; a remote return asked for
    on its behalf fails the test."""
    author = _author(tmp_path)
    data = tmp_path / "data"
    source = rc.freeze_checking_source(author, data_root=data)
    area = pathlib.Path(rc.prepare_seat_area(data, "t-local", "op-local", source))

    def _never(*_args, **_kwargs):
        raise AssertionError("a local seat's capture asked for a remote return")

    monkeypatch.setattr(remote_workspace, "mirror_seat_result", _never, raising=False)
    (area / "f.txt").write_text("v1 locally\n")
    return data, area


def test_a_local_seats_capture_never_asks_for_a_remote_return(tmp_path, monkeypatch):
    """A seat on the owned engine is prepared, captured and released exactly as before: no remote mark, no remote
    return asked for, its own delta and the receipt as they were."""
    data, area = _local_seat(tmp_path, monkeypatch)
    assert "remote" not in json.loads((area.parent / "checking.json").read_text())
    done = rc.terminal_seat_evidence(data, "t-local", "op-local", {"summary": {"state": "succeeded"}})
    assert done["status"] == "retained" and "M\tf.txt" in done["changed"] and "remote_result" not in done
    assert not area.exists()


def test_the_host_copy_hold_follows_a_seat_copys_receipt_and_nothing_else(tmp_path, monkeypatch):
    """The hold reads the seat copy a run worked in: owed until that copy's receipt stands; a run in no seat copy (a
    delegated run's own copy, or none) owes it nothing."""
    from ouroboros.review_checking_prune import seat_capture_owed

    data, area = _local_seat(tmp_path, monkeypatch)
    row = SimpleNamespace(execution_root=str(area))
    assert seat_capture_owed(data, row)  # its copy has no receipt yet
    assert rc.terminal_seat_evidence(data, "t-local", "op-local", {"summary": {"state": "succeeded"}})["status"] == \
        "retained"
    assert not seat_capture_owed(data, row)
    assert not seat_capture_owed(data, SimpleNamespace(execution_root=str(tmp_path / "copies" / "a-run")))
    assert not seat_capture_owed(data, SimpleNamespace(execution_root=""))


@pytest.mark.parametrize("second_engine, expected", [("disabled", []), ("", ["second", "api"])])
def test_skill_wave_counts_only_configured_engines_before_dispatch(monkeypatch, second_engine, expected):
    from ouroboros import remote_engines
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools.review_admission import skill_credential_admission

    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setattr(remote_engines, "engine_connection_rows", lambda settings=None: [
        {"name": "disabled", "ssh_host": "example.invalid", "enabled": False},
    ])
    session = ReviewRouteKind.AGENT_SESSION
    plan = {"models": ["codex=one", "codex=two", "openai/gpt-5"], "slot_ids": ["first", "second", "api"],
            "routes": [session, session, ReviewRouteKind.API_CHAT], "engines": ["disabled", second_engine, ""],
            "use_local": [False] * 3, "additional": [False] * 3, "retrieves": [True, True, False],
            "parts": [("skill",)] * 3}
    admitted, withheld, refusal = skill_credential_admission(plan)
    assert admitted["slot_ids"] == expected
    assert len(admitted["slot_ids"]) + len(withheld) == len(plan["slot_ids"])
    assert (refusal is None) == bool(expected)
    assert withheld[0]["failure_code"] == "remote_engine_disabled"
    assert "disabled" in withheld[0]["reported_cause"]


@pytest.mark.parametrize("trusted", [False, True])
def test_remote_model_requires_local_trust_before_either_voter_starts(monkeypatch, trusted):
    from ouroboros import remote_engines
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools.review_admission import skill_credential_admission

    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setattr(remote_engines, "engine_connection_rows", lambda settings=None: [
        {"name": "lab", "ssh_host": "example.invalid", "enabled": True, "trusted": trusted,
         "trusted_store": "store", "trusted_principal": "principal"}])
    plan = {"models": ["openai/gpt-5", "claudexor@lab::codex=gpt-5"], "slot_ids": ["paid", "remote"],
            "routes": [ReviewRouteKind.API_CHAT] * 2, "use_local": [False] * 2,
            "additional": [False] * 2, "retrieves": [False] * 2, "parts": [("skill",)] * 2}
    admitted, withheld, refusal = skill_credential_admission(plan)
    if trusted:
        assert admitted["slot_ids"] == plan["slot_ids"] and not withheld and not refusal
    else:
        assert admitted["slot_ids"] == [] and len(withheld) == 2
        assert refusal["kind"] == "remote_engine_untrusted"


# --- a result seat on another engine reads exactly the bytes its brief names (#5066) ----------------------------

def _posts(host, key):
    return [call["body"] for call in host.state["calls"] if call["path"] == "/v2/runs" and call["key"] == key]


def _posted(host, key):
    return next(iter(_posts(host, key)), None)


def _result_start(host, ctx, subject, key, *, budget=None, goal="", delivery=None):
    """The result wave's remote seat (``prepare_result_review``), its real wire request on the remote gateway
    (``prepare_review_session_request``: a turn over ``budget`` paged into its root through the task's store) recorded
    and sent as a seat's start sends it, ``delivery`` its receipt: the body the engine received."""
    from ouroboros.review_execution import SessionInvocation
    from ouroboros.review_session_preparation import prepare_review_session_request
    from ouroboros.subagents import parse_subagent_harness
    from ouroboros.tools import review_result as rr

    plan = rr.prepare_result_review(ctx, subject, goal=goal)[0]["row_plan"]
    route = dataclasses.replace(parse_subagent_harness("codex=gpt-6"), engine="vps")
    invocation = SessionInvocation(task_id="t-result", surface="multi_model_review", slot_id="remote-reviewer",
                                   timeout_sec=600, session_route=route, host_sources=plan["session_host_sources"])
    delivery = {} if delivery is None else delivery
    client = remote_engines.gateway("vps")
    try:
        request = prepare_review_session_request(
            invocation, route, prompt=plan["session_tasks"][0], root=subject.spec.root, thread_id="",
            schema_asked=False, ephemeral=True, input_limit=None if budget is None else {"prompt_budget": budget},
            source_root=ctx.drive_root, delivery_facts=delivery, gateway=client, capabilities={})
    finally:
        client.close()
    _send(ctx.drive_root, request, operation=f"op-{key}", invocation=key, custody_facts={}, delivery=delivery)
    return _posted(host, key)


def _sent_files(work):
    """What a staged copy on the host holds, apart from its own Git store: ``{relative path: bytes}``."""
    return {path.relative_to(work).as_posix(): path.read_bytes() for path in work.rglob("*")
            if path.is_file() and ".git" not in path.relative_to(work).parts}


def _uploads(host):
    return len([call for call in host.ssh_calls() if "tar -xf" in " ".join(call["command"])])


def test_result_wave_opens_paged_inputs_at_the_posted_paths_and_rejoins(host, tmp_path, monkeypatch):
    """At the real result tool, missing or irreducible material spends no cycle; only the mapped, fitting seat sends."""
    from weakref import ref

    from ouroboros import review_execution, subagents
    from ouroboros.artifacts import store_task_artifact_bytes
    from ouroboros.delegate_invocation import invocation_record
    from ouroboros.review_cycles import paid_review_pool
    from ouroboros.tools.review_change import run_review_change
    from ouroboros.tools.registry import ToolContext

    ctx = ToolContext(repo_dir=_author(tmp_path), drive_root=tmp_path / "data", task_id="t-result")
    set_review_pool(monkeypatch, pool_roster(_remote_row()))
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    monkeypatch.setattr(subagents, "route_health", lambda *_a, **_k: ("", ""))  # fixture has no harness inventory
    budget, case = 100_000, "map_overflow"
    monkeypatch.setattr(remote_engines.RemoteEngineGateway, "ask_input_limits", lambda self, *, capabilities=None: {
        "codex": {"prompt_budget": budget}})
    result = b"Frozen result payload\x00"
    store_task_artifact_bytes(ctx.drive_root, ctx.task_id, "report.bin", result)
    host.state.update(run_state="succeeded", primary_output={"text": "[]", "truncated": False}, start_bytes=[])
    real_start, sends, failures = review_execution.run_delegated_review_session, [], []
    start_run, poll = remote_engines.RemoteEngineGateway.start_run, review_execution._poll_session_terminal
    transfers = []

    def see_transfer(self, request, **options):
        if transfer := options.get("prepared_transfer"):
            transfers.append(ref(transfer))
        return start_run(self, request, **options)

    def poll_without_transfer(*args, **kwargs):
        assert len(transfers) == 1 and transfers[0]() is None
        return poll(*args, **kwargs)

    monkeypatch.setattr(remote_engines.RemoteEngineGateway, "start_run", see_transfer)
    monkeypatch.setattr(review_execution, "_poll_session_terminal", poll_without_transfer)

    def remember_seat(**kwargs):
        nonlocal budget
        request = kwargs["invocation"]
        missing = None
        if case == "map_overflow":
            kwargs["prompt"] = "Review the retained result."
            kwargs["invocation"] = dataclasses.replace(request, instructions="Read the copies.")
            budget = len(kwargs["prompt"]) + len(kwargs["invocation"].instructions)
        elif case == "fit":
            budget = len(kwargs["prompt"]) + len(request.instructions)  # the bare request fits exactly
        elif case == "missing":
            missing = next(pathlib.Path(row["path"]) for row in request.host_sources["_host_inputs"]
                           if pathlib.Path(row["path"]).name.startswith("result-material-"))
            assert missing.read_bytes() == result
            missing.unlink()
        try:
            facts = real_start(**kwargs)
        except ClaudexorUnavailable as exc:
            failures.append((exc.code, getattr(exc, "delegated_start_unrequested", False), str(exc)))
            raise
        finally:
            if missing is not None:
                missing.write_bytes(result)
        sends.append((kwargs, facts))
        return facts

    monkeypatch.setattr(review_execution, "run_delegated_review_session", remember_seat)
    for n, (case, budget, expected) in enumerate((
        ("map_overflow", 100_000, "input_too_large"),
        ("too_large", 1, "input_too_large"),
        ("missing", 100_000, "remote_input_missing"),
    ), 1):
        with monkeypatch.context() as scoped:
            if case == "map_overflow":
                # Isolate the real path map from the separate workspace description.
                scoped.setattr(remote_workspace, "remote_note", lambda *_: "")
            refusal = run_review_change(ctx, subject="result", answer=f"Not admitted: {case}")
        assert len(failures) == n, refusal
        code, unrequested, detail = failures[-1]
        assert code == expected, detail
        if case == "map_overflow":
            assert "with its host path map" in detail, detail
        assert not sends and not host.state["start_bytes"] and _uploads(host) == 0
        assert (unrequested, paid_review_pool(ctx, ctx.task_id, "review_result")[0]) == (True, 0)

    case = "fit"
    goal = "Read the exact copies.\n" + "雪" * 12_000
    wave = run_review_change(ctx, subject="result", answer="A retained report", goal=goal)
    assert len(host.state["start_bytes"]) == len(sends) == 1, wave
    assert paid_review_pool(ctx, ctx.task_id, "review_result")[0] == 1 and _uploads(host) == 1
    args, receipt = sends[0]
    body = json.loads(host.state["start_bytes"][0])
    assert (body["access"], body["mode"]) == ("readonly", "ask") and "execution" not in body
    assert f"Its working folder on that host is {body['scope']['root']}." in body["instructions"]
    assert "what you change there returns" not in body["instructions"]
    wire = receipt["review_source_delivery"]
    assert wire["first_send_bytes"] == len(host.state["start_bytes"][0])
    assert wire["input_limit"]["prompt_chars"] == len(body["prompt"]) + len(body["instructions"]) <= budget
    assert wire["first_send_basis"] == "remote_http_body" and wire["input_limit"]["fits"]
    invocation = receipt["answer_read_invocation_id"]
    recorded = invocation_record(args["custody_drive"], invocation)
    folder = host.remote_root / invocation
    materials = {}
    for i, row in enumerate(recorded["request"]["_host_inputs"]):
        there = folder / "inputs" / str(i) / pathlib.Path(row["path"]).name
        data = there.read_bytes()
        assert f"{row['path']} -> {there}" in body["instructions"]
        assert hashlib.sha256(data).hexdigest() == row["sha256"] and len(data) == row["size"]
        materials[there.name] = data
    assert any(name.startswith("result-material-") and data == result for name, data in materials.items())
    assert any(name.startswith("result-subject-") and b"exact copy" in data for name, data in materials.items())
    assert any(name.startswith("review-turn-prompt-") and goal.encode() in data for name, data in materials.items())
    assert "HOST PATH MAP" in body["prompt"] and "_host_inputs" not in body
    assert list(path.name for path in (folder / "work").iterdir()) == [".git"]

    # Direct runner rejoin with the exact invocation and no fresh inventory. The cold wave collector does not
    # restore named remote seats (test_review_operation_collection's separate recorded-assignment case).
    before = _uploads(host)
    args["invocation"] = dataclasses.replace(args["invocation"], retry_state={"pending_invocation_id": invocation},
                                              reconcile_only=True, host_sources=None, source_delivery={})
    recovered = real_start(**args)
    assert recovered["run_id"] == receipt["run_id"] and recovered["idempotent_recovery"]
    assert recovered["review_source_delivery"]["first_send_bytes"] == len(host.state["start_bytes"][0])
    assert len(host.state["start_bytes"]) == 1 and _uploads(host) == before
    assert paid_review_pool(ctx, ctx.task_id, "review_result")[0] == 1


@pytest.mark.parametrize("missing", [False, True], ids=["all-present", "later-member-missing"])
def test_retained_inputs_use_one_spool_and_are_not_reopened(tmp_path, monkeypatch, missing):
    """One descriptor regardless of member count, released on failure as well; tar reads each verified slice."""
    import io
    import tarfile

    from ouroboros import confined_files

    spools, reads, rows = [], [], []
    temp, open_file = remote_workspace.tempfile.TemporaryFile, confined_files.open_confined_file

    def spool():
        spools.append(temp())
        return spools[-1]

    def opened(root, parts):
        reads.append(parts)
        return open_file(root, parts)

    monkeypatch.setattr(remote_workspace.tempfile, "TemporaryFile", spool)
    monkeypatch.setattr(confined_files, "open_confined_file", opened)
    bodies = [b"the frozen bytes", b"", bytes(range(256)) * 70]
    for i, data in enumerate(bodies):
        path = tmp_path / f"result-{i}.bin"
        if not (missing and i == len(bodies) - 1):
            path.write_bytes(data)
        rows.append({"path": str(path), "root": str(tmp_path), "sha256": hashlib.sha256(data).hexdigest(),
                     "size": len(data)})
    if missing:
        with pytest.raises(ClaudexorUnavailable) as refused:
            remote_workspace._input_entries({"_host_inputs": rows}, "/remote", [])
        assert refused.value.code == "remote_input_missing"
        assert len(spools) == 1 and spools[0].closed and len(reads) == len(rows)
        return
    entries, _ = remote_workspace._input_entries({"_host_inputs": rows}, "/remote", [])
    try:
        assert len(spools) == 1 and all(entry[2][2].data is spools[0] for entry in entries)
        meta = remote_workspace._inputs_meta(entries)
        for row in rows:
            pathlib.Path(row["path"]).write_bytes(b"the later bytes")
        stream = io.BytesIO()
        remote_workspace._tar_feed(None, [], meta.items(), members=entries)(stream)
        with tarfile.open(fileobj=io.BytesIO(stream.getvalue())) as archive:
            assert [archive.extractfile(f"inputs/{i}/result-{i}.bin").read() for i in range(len(rows))] == bodies
        assert reads == [(f"result-{i}.bin",) for i in range(len(rows))]
    finally:
        remote_workspace.release_inputs(entries)
    assert spools[0].closed


def test_result_inputs_survive_a_proven_staging_retry_but_not_a_second_post(host, tmp_path, monkeypatch):
    """A recovered staged but unposted start uses the saved request and exact host inputs, without fresh inventory."""
    from ouroboros.delegate_invocation import invocation_record
    from ouroboros.review_session_preparation import staged_start_options

    ctx, subject, _source = _result(tmp_path, monkeypatch)
    key = "inv-result-staged"
    gateway_type = remote_engines.RemoteEngineGateway
    prepare = gateway_type._prepare_start

    def interrupted(client, request, token, **kwargs):
        prepare(client, request, token, **kwargs)
        raise RuntimeError("interrupted after staging")

    with monkeypatch.context() as crash:
        crash.setattr(gateway_type, "_prepare_start", interrupted)
        with pytest.raises(RuntimeError, match="interrupted after staging"):
            _result_start(host, ctx, subject, key)
    assert not _posts(host, key)
    uploads = _uploads(host)
    recorded = invocation_record(ctx.drive_root, key)
    request, facts = recorded["request"], recorded["work_order_source_request"]
    assert facts["first_send_basis"] == "remote_body_unobserved"
    client = remote_engines.gateway("vps")
    client.custody_root = ctx.drive_root
    try:
        client.start_run(request, idempotency_key=key, **staged_start_options(client, facts, recovering=True))
        assert _uploads(host) == uploads and len(_posts(host, key)) == 1
        body = _posted(host, key)
        for index, row in enumerate(request["_host_inputs"]):
            there = host.remote_root / key / "inputs" / str(index) / pathlib.Path(row["path"]).name
            assert f"{row['path']} -> {there}" in body["instructions"]
            assert hashlib.sha256(there.read_bytes()).hexdigest() == row["sha256"]
        assert facts["first_send_basis"] == "remote_http_body"
        with pytest.raises(ClaudexorUnavailable) as refused:
            client.start_run(request, idempotency_key=key, **staged_start_options(client, facts, recovering=True))
        assert refused.value.code == "remote_start_not_replayed"
        assert _uploads(host) == uploads and len(_posts(host, key)) == 1
    finally:
        client.close()


@pytest.mark.parametrize("claimed, late", [(False, False), (True, False), (False, True), (True, True)])
def test_stop_after_staging_never_posts_a_remote_review(host, tmp_path, monkeypatch, claimed, late):
    from ouroboros import remote_deadline, store, subagents
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.delegate_engine_claims import opted_in
    from ouroboros.delegate_invocation import CLAIM, CLAIM_RETURNED
    from ouroboros.review_custody import _review_exception_projection, _ReviewAttemptHistory, review_stop_cause
    from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session
    from ouroboros.task_results import write_task_result

    data, task = tmp_path / "data", "t-stop-staging"
    data.mkdir()
    write_task_result(data, task, "running", root_task_id=task, task_attempt=1)
    owner = SimpleNamespace(drive_root=data, task_id=task, root_task_id=task)
    host.state.update(start_bytes=[], run_state="succeeded", start_claims=claimed,
                      primary_output={"text": "[]", "truncated": False})
    monkeypatch.setattr(subagents, "route_health", lambda *_a, **_kw: ("", ""))
    prepare = remote_engines.RemoteEngineGateway._prepare_start
    keys, state = [], {}

    def stop_task():
        request_cancel(data, task, reason="owner Stop", source="owner",
                       requested_by="owner", requested_stop_policy="immediate")
        assert review_stop_cause(owner) == "stopped"

    stop_wanted = remote_deadline.stop_wanted

    def stop_after_posting(record, root=None):
        key = record["invocation_id"]
        assert keys == [key] and record.get("posted")
        stop_task()
        remote_deadline._mark(root, remote_deadline._path(key, root).stem, "stop")
        return stop_wanted(record, root)

    def stop_after_upload(self, request, key, **kwargs):
        staged = prepare(self, request, key, **kwargs)
        assert (host.remote_root / key / "work" / "f.txt").read_bytes() == b"v0\n"
        record = custody.invocation_record(data, key)
        assert record and bool(opted_in(record)) is claimed
        keys.append(key)
        if not late:
            stop_task()
        return staged

    monkeypatch.setattr(remote_engines.RemoteEngineGateway, "_prepare_start", stop_after_upload)
    if late:
        monkeypatch.setattr(remote_deadline, "stop_wanted", stop_after_posting)
    route = dataclasses.replace(subagents.parse_subagent_harness("codex=gpt-6"), engine="vps")
    refusal = None
    try:
        run_delegated_review_session(
            prompt="review", root=str(_author(tmp_path)), custody_drive=data,
            invocation=SessionInvocation(task_id=task, surface="multi_model_review",
                                         slot_id="remote-reviewer", timeout_sec=600,
                                         session_route=route, operation_id="op-stop-staging",
                                         access="readonly", retry_state=state))
    except Exception as exc:
        refusal = exc

    assert len(keys) == 1, refusal
    key = keys[0]
    assert not host.state["start_bytes"], _posts(host, key)
    assert not [call for call in host.state["calls"] if call["path"].startswith("/v2/start-claims")]
    assert isinstance(refusal, ReviewRouteUnavailable), refusal
    facts, _, _, outcome, code = _review_exception_projection(refusal, state, _ReviewAttemptHistory(), {})
    expected = "remote_start_stopped" if late else "stopped"
    assert (code, outcome, facts["review_failure_phase"]) == (expected, "not_dispatched", "authority")
    cause = refusal.__cause__
    assert isinstance(cause, ClaudexorUnavailable)
    claim_fate = "unsent" if claimed else ""
    assert facts.get("engine_claim", "") == getattr(cause, "engine_claim", "") == claim_fate
    assert bool(getattr(refusal, "unsent", False)) is not claimed
    record = custody.invocation_record(data, key)
    assert record["state"] == "failed_definite"
    assert "pending_invocation_id" not in state
    if claimed:
        assert record[CLAIM] is None
        with store.open_store(data, write=False) as txn:
            duty = txn.get_row(remote_retirement.RUNLESS_DUTIES, key)
            closure = txn.get_row("custody_refused", key)["failure"]
        assert duty == {"closure_event_id": closure["event_id"], "staged": True}
        assert (closure["type"], closure["reason"], closure["expected_phase"], closure[CLAIM_RETURNED]) == (
            custody.START_FAILED, expected, "staging", True)
        assert remote_deadline.read(key)["state"] == "unconfirmed" and (host.remote_root / key).is_dir()
        assert [row["action"] for row in remote_retirement.retire_runless(data, lambda: True)] == [
            remote_retirement.RUNLESS_RETIRED]
    permit = remote_deadline.read(key)
    assert (permit["state"], permit["ended"], bool(permit.get("posted"))) == ("terminal", expected, late)
    assert not (host.remote_root / key).exists()


@pytest.mark.parametrize("target, scope, held, claimed", [
    pytest.param("review-parent", "cascade", True, False, id="ancestor-cascade"),
    pytest.param("review-parent", "cascade", True, True, id="claimed-cascade"),
    pytest.param("review-parent", "single", False, False, id="parent-single"),
    pytest.param("other-root", "cascade", False, False, id="other-tree"),
])
def test_ancestor_stop_during_remote_permission_write(host, tmp_path, monkeypatch, target, scope, held, claimed):
    from ouroboros import remote_deadline, store, subagents
    from ouroboros.delegate_engine_claims import opted_in
    from ouroboros.delegate_invocation import CLAIM, CLAIM_RETURNED
    from ouroboros.cancel_intents import active_intent, cancel_pending, request_cancel
    from ouroboros.review_custody import _review_exception_projection, _ReviewAttemptHistory
    from ouroboros.review_execution import ReviewRouteUnavailable, SessionInvocation, run_delegated_review_session
    from ouroboros.task_results import write_task_result
    from ouroboros.usage_accounting import UsageScope, usage_scope

    data, root, parent, child = tmp_path / "data", "review-root", "review-parent", "review-child"
    data.mkdir()
    for task, above, tree in (
        (root, "", root), (parent, root, root), (child, parent, root), ("other-root", "", "other-root"),
    ):
        write_task_result(data, task, "running", root_task_id=tree, parent_task_id=above, task_attempt=1)
    host.state.update(start_bytes=[], start_claims=claimed, run_state="succeeded",
                      primary_output={"text": "[]", "truncated": False})
    monkeypatch.setattr(subagents, "route_health", lambda *_a, **_kw: ("", ""))
    write, keys, state = remote_deadline._write, [], {}

    def write_then_stop(record, root=None, **kwargs):
        written = write(record, root, **kwargs)
        if not keys and record.get("posted"):
            key = record["invocation_id"]
            assert (host.remote_root / key / "work" / "f.txt").read_bytes() == b"v0\n"
            assert bool(opted_in(custody.invocation_record(data, key))) is claimed
            assert not host.state["start_bytes"]
            request_cancel(data, target, scope=scope, reason="owner Stop", source="owner",
                           requested_by="owner", requested_stop_policy="immediate")
            assert active_intent(data, target, strict=True)["scope"] == scope
            assert not cancel_pending(data, child, strict=True)
            permit = remote_deadline.read(key, root)
            assert permit["posted"] == record["posted"]
            assert not any(permit.get(k) for k in ("stop_requested", "owed_stop", "_intents_unknown"))
            keys.append(key)
        return written

    monkeypatch.setattr(remote_deadline, "_write", write_then_stop)
    route = dataclasses.replace(subagents.parse_subagent_harness("codex=gpt-6"), engine="vps")
    invocation = SessionInvocation(task_id=child, surface="multi_model_review",
                                   slot_id="remote-reviewer", timeout_sec=600, session_route=route,
                                   operation_id="op-ancestor-stop", access="readonly", retry_state=state)
    workspace = _author(tmp_path)
    result = refusal = None
    with usage_scope(UsageScope(drive_root=data, task_id=child, root_task_id=root, parent_task_id=parent)):
        try:
            result = run_delegated_review_session(
                prompt="review", root=str(workspace), custody_drive=data, invocation=invocation)
        except ReviewRouteUnavailable as exc:
            refusal = exc

    assert len(keys) == 1, refusal
    key = keys[0]
    assert not [call for call in host.state["calls"] if call["path"].startswith("/v2/start-claims")]
    if not held:
        assert refusal is None, refusal
        assert len(host.state["start_bytes"]) == len(_posts(host, key)) == 1
        assert result["text"] == "[]"
        return

    assert not host.state["start_bytes"], _posts(host, key)
    assert refusal is not None
    facts, _, _, outcome, code = _review_exception_projection(refusal, state, _ReviewAttemptHistory(), {})
    assert (code, outcome, facts["review_failure_phase"]) == ("stopped", "not_dispatched", "authority")
    if claimed:
        assert facts["engine_claim"] == "unsent" and custody.invocation_record(data, key)[CLAIM] is None
        with store.open_store(data, write=False) as txn:
            duty = txn.get_row(remote_retirement.RUNLESS_DUTIES, key)
            closure = txn.get_row("custody_refused", key)["failure"]
        assert duty == {"closure_event_id": closure["event_id"], "staged": True}
        assert closure["expected_phase"] == "staging" and closure[CLAIM_RETURNED] is True
        assert [row["action"] for row in remote_retirement.retire_runless(data, lambda: True)] == [
            remote_retirement.RUNLESS_RETIRED]
    else:
        assert refusal.unsent is True and not facts.get("engine_claim")
    permit = remote_deadline.read(key)
    assert (permit["state"], permit["ended"], bool(permit.get("posted"))) == ("terminal", "stopped", True)
    assert custody.invocation_record(data, key)["state"] == "failed_definite"
    assert "pending_invocation_id" not in state
    assert not (host.remote_root / key).exists()


def test_a_folderless_result_seat_on_another_engine_reads_exactly_its_subject_and_copies(host, tmp_path, monkeypatch):
    """#5066: a read-only seat of a result that changed no workspace starts in an empty folder on the engine's host;
    the retained subject text and the inventory's copies travel byte-exact, each once, under their own names, mapped
    from the paths its brief names. Nothing else of the store does (an earlier result's copy beside them stays
    here). The start custody recorded names those same files, and the same start is looked for, never sent again."""
    from ouroboros.delegate_invocation import invocation_record

    ctx, subject, source = _result(tmp_path, monkeypatch)
    body = _result_start(host, ctx, subject, "inv-result")
    folder = host.remote_root / "inv-result"
    assert not {"_host_inputs", "_result_source", "_ordinary_ask_input"} & set(body)
    assert [path.name for path in (folder / "work").iterdir()] == [".git"]
    assert f"-> {folder / 'work'}" not in body["instructions"]  # no folder of this computer is mapped onto it
    named = [source, *dict.fromkeys(pathlib.Path(path) for path, _sha, _size in subject.copies)]
    for index, local in enumerate(named):
        there = folder / "inputs" / str(index) / local.name
        assert there.read_bytes() == local.read_bytes() and f"{local} -> {there}" in body["instructions"]
    assert sorted(path.name for path in (folder / "inputs").rglob("*") if path.is_file()) == sorted(
        path.name for path in named)
    recorded = invocation_record(ctx.drive_root, "inv-result")["request"]
    assert recorded["_result_source"]["neutral"] and len(recorded["_host_inputs"]) == len(named)
    uploads, client = _uploads(host), remote_engines.gateway("vps")
    client.custody_root = ctx.drive_root
    try:
        with pytest.raises(ClaudexorUnavailable) as again:
            client.start_run(recorded, idempotency_key="inv-result")
    finally:
        client.close()
    assert again.value.code == "remote_start_not_replayed" and _uploads(host) == uploads
    assert len(_posts(host, "inv-result")) == 1


def test_inline_result_with_no_retained_text_never_uses_its_drive_as_an_upload_root(host, tmp_path, monkeypatch):
    from ouroboros.tools import review_result as rr

    ctx, subject, source = _result(tmp_path, monkeypatch)
    (ctx.drive_root / "other-task-secret.txt").write_text("this did not belong to the review")
    subject = dataclasses.replace(subject, spec=dataclasses.replace(subject.spec, root=str(ctx.drive_root)))
    monkeypatch.setattr(rr, "subject_source", lambda *_a, **_k: None)
    body = _result_start(host, ctx, subject, "inv-inline")
    staged = host.remote_root / "inv-inline"
    assert rr._SUBJECT_HEAD in body["prompt"] and str(source) not in body["instructions"]
    assert str(ctx.drive_root) + " -> " not in body["instructions"]
    assert {path.name for path in (staged / "inputs").rglob("*") if path.is_file()} == {
        pathlib.Path(path).name for path, _, _ in subject.copies}
    assert {path.name for path in (staged / "work").iterdir()} == {".git"}


@pytest.mark.parametrize("git", [True, False], ids=["git", "ordinary"])
def test_a_result_seat_of_a_changed_project_reads_it_beside_the_exact_copies(host, tmp_path, monkeypatch, git):
    """Omit the nested task store and reserved views, while keeping distinct project spellings."""
    author = _author(tmp_path) if git else tmp_path / "author"
    author.mkdir(exist_ok=True)
    (author / "f.txt").write_text("v1 by the task\n")
    (author / ".gitignore").write_text("")  # deliberately no rule excluding the host's reserved views
    for path in (author / ".review-drive" / "tracked", author / ".review-drive" / "untracked"):
        path.parent.mkdir(exist_ok=True)
        path.write_text("other review's evidence")
    if git:
        _git(author, "add", ".review-drive/tracked")
    drive = author / "task-data"
    ctx, subject, source = _result(tmp_path, monkeypatch, workspace=str(author), drive=drive)
    (drive / "neighbor.txt").write_text("not in the result")
    distinct = []
    for differently_named in (".Review-Drive", "Task-Data"):
        sibling = author / differently_named
        if not sibling.exists():  # the source volume can keep this spelling apart
            sibling.mkdir()
            fixture = sibling / "fixture.json"
            fixture.write_bytes(b'{"belongs_to_project": true}\n')
            distinct.append(fixture.relative_to(author).as_posix())
    if git:
        _git(author, "add", "task-data/neighbor.txt", *distinct)
    body = _result_start(host, ctx, subject, "inv-project")
    folder = host.remote_root / "inv-project"
    assert (folder / "work" / "f.txt").read_text() == "v1 by the task\n"
    assert f"{author} -> {folder / 'work'}" in body["instructions"]
    assert not (folder / "work" / ".review-drive").exists()
    assert not (folder / "work" / "task-data").exists()
    for path in distinct:
        assert (folder / "work" / path).read_bytes() == (author / path).read_bytes()
    assert (folder / "inputs" / "0" / source.name).read_bytes() == source.read_bytes()
    assert sorted(path.name for path in (folder / "inputs").iterdir()) == ["0", "1", "2"]


@pytest.mark.parametrize("access", ["workspace_write", "full"])
def test_a_writable_result_seat_checks_its_staged_copy_with_the_exact_copies_beside_it(host, tmp_path, access):
    """A writable seat of a result in a Git project checks its staged private copy (``session_checking``) with its
    configured access and mode; the exact copy its brief names travels beside it, bound to its digest. Reserved
    review views in that copy stay here; paged result text instead travels as a pinned input."""
    from ouroboros.subagents import delegated_run_shape

    kept = tmp_path / "kept" / "result-material-copy.md"
    kept.parent.mkdir()
    kept.write_bytes(b"# the report\n")
    row = {"path": str(kept), "kind": "input", "type": "file", "root": str(kept.parent),
           "sha256": hashlib.sha256(kept.read_bytes()).hexdigest(), "size": kept.stat().st_size}
    seat = _remote_seat(host, tmp_path, access=access, host_sources={"_host_inputs": [row], "_result_source": {
        "neutral": False, "drive": str(tmp_path / "data"), "store": str(kept.parent), "task_id": "t-seat"}})
    there = host.remote_root / "inv-seat" / "inputs" / "0" / kept.name
    shape, body = delegated_run_shape(False, access), _sent(host)
    assert (body["access"], body["mode"]) == (shape.access, shape.mode)
    assert body["execution"]["delegated"] is True
    assert body["execution"]["workspaceRoot"] == body["scope"]["root"] == str(seat.work)
    assert body["scope"]["ephemeral"] is True
    wire = [(c["method"], c["path"], c["query"]) for c in host.state["calls"]
            if c["path"] == "/v2/trust" or (c["path"] == "/v2/runs" and c["method"] == "POST")]
    sent = [("POST", "/v2/runs", {})]
    if access == "full":
        sent.insert(0, ("GET", "/v2/trust", {"repoRoot": [str(seat.work)]}))
    assert wire == sent
    assert _git(seat.work, "show", "HEAD:f.txt") == "v1 subject\n" and there.read_bytes() == kept.read_bytes()
    assert (seat.area / ".review-drive" / "t-seat" / f"{_VIEW}.txt").read_bytes() == _DIFF  # held in its copy here,
    assert not (seat.work / ".review-drive").exists()  # never sent: no result brief names it
    sent = _sent_files(seat.work)
    assert "f.txt" in sent and all(data == (seat.area / rel).read_bytes() for rel, data in sent.items())
    assert f"{kept} -> {there}" in body["instructions"] and f"{seat.area} -> {seat.work}" in body["instructions"]


@pytest.mark.parametrize("change, code", [("gone", "remote_input_missing"), ("rewritten", "remote_input_changed"),
                                          ("denied", "remote_source_unreadable")])
def test_a_named_copy_gone_denied_or_holding_other_bytes_refuses_before_anything_is_sent(host, tmp_path, monkeypatch,
                                                                                           change, code):
    """The bytes a brief names travel or nothing does: a copy deleted since the subject froze, one this computer may
    not read, or one whose bytes are no longer its sha256 and size refuses typed before the host is written or the
    engine asked; no live file is read in its place."""
    ctx, subject, _source = _result(tmp_path, monkeypatch)
    copy = pathlib.Path(subject.copies[0][0])
    if change == "gone":
        copy.unlink()
    elif change == "rewritten":
        copy.write_bytes(b"# another report\n")
    else:
        from ouroboros import confined_files

        real_open = confined_files.open_confined_file

        def denied(root, parts):  # independent of the test runner's uid and OS ACLs
            if pathlib.Path(root, *parts) == copy:
                raise PermissionError(copy)
            return real_open(root, parts)

        monkeypatch.setattr(confined_files, "open_confined_file", denied)
    with pytest.raises(ClaudexorUnavailable) as refused:
        _result_start(host, ctx, subject, "inv-changed")
    assert refused.value.code == code
    assert _posted(host, "inv-changed") is None and not (host.remote_root / "inv-changed").exists()


def test_a_declared_text_limit_prices_the_brief_with_its_host_path_map(host, tmp_path, monkeypatch):
    """A route's declared text limit is priced on what the engine receives, the brief with its host path map: exactly
    that fits without paging; an irreducible limit refuses typed and unstaged."""
    ctx, subject, _source = _result(tmp_path, monkeypatch)
    body = _result_start(host, ctx, subject, "inv-fit-1")
    final = len(body["prompt"]) + len(body["instructions"])
    assert _result_start(host, ctx, subject, "inv-fit-2", budget=final)["prompt"] == body["prompt"]
    with pytest.raises(ClaudexorUnavailable) as over:
        _result_start(host, ctx, subject, "inv-fit-3", budget=1)
    assert over.value.code == "input_too_large" and "with its host path map" in str(over.value)
    assert _posted(host, "inv-fit-3") is None and not (host.remote_root / "inv-fit-3").exists()


@pytest.fixture
def mapped_sender(monkeypatch):
    """Real mapping and encoding, with an in-memory SSH transfer and HTTP transport."""
    import io
    import tarfile

    import httpx

    from ouroboros import remote_deadline
    markers, archives, posts = [], [], []

    def send(_facts, _script, feed, _what):
        stream = io.BytesIO()
        feed(stream)
        stream.seek(0)
        with tarfile.open(fileobj=stream) as archive:
            files = {member.name: archive.extractfile(member).read() for member in archive if member.isfile()}
        archives.append(files)
        return b"a" * 40 + b"\n" + files["meta/identity"] + b"\n"

    def post(request):
        assert (request.method, request.url.path) == ("POST", "/v2/runs")
        assert json.loads(request.content)["deadline"] == {"at": stamp}
        posts.append((request.headers["Idempotency-Key"], request.content))
        return httpx.Response(200, json={"runId": "fixture-run", "deadline": {}})

    gateway = object.__new__(remote_engines.RemoteEngineGateway)
    gateway.tunnel = {"connection": "vps", "remote_root": "/srv", "transport_uid": 501, "engine_owner_uid": 501}
    gateway.engine_ref, gateway._engine_version, gateway._engine_build_sha = {}, "99.0.0", ""
    gateway._store_identity, gateway.deadline_clock = STORE, None
    for name in ("serves", "admit_new", "_record_phase"):
        monkeypatch.setattr(gateway, name, lambda *a, **kw: False)
    for name in ("check_start", "start_deadline", "note_started"):
        monkeypatch.setattr(remote_deadline, name, lambda *a, **kw: False)
    stamp = remote_deadline.ServerClock(0, 0).to_server(1_900_000_000)
    monkeypatch.setattr(remote_deadline, "note_posting", lambda *a, **kw: {"at": stamp})
    monkeypatch.setattr(remote_deadline, "note_unsent", lambda *a, **kw: True)
    monkeypatch.setattr(remote_workspace, "run_folder", lambda root, key: f"{root}/fixture/{key}")
    monkeypatch.setattr(remote_workspace, "_read_marker", lambda *a: markers.append(a[1]) or b"")
    monkeypatch.setattr(remote_workspace, "_send", send)

    with httpx.Client(base_url="http://fixture.invalid", transport=httpx.MockTransport(post)) as client:
        gateway._client = client
        yield gateway, markers, archives, posts


def test_result_host_inputs_reach_the_mapped_post_at_its_text_limit(tmp_path, monkeypatch, mapped_sender):
    from ouroboros.review_execution import SessionInvocation
    from ouroboros.review_session_preparation import prepare_review_session_request, prepare_review_transfer, staged_start_options
    from ouroboros.subagents import parse_subagent_harness
    from ouroboros.tools import review_result as rr

    gateway, markers, archives, posts = mapped_sender
    ctx, subject, _ = _result(tmp_path, monkeypatch)
    plan = rr.prepare_result_review(ctx, subject)[0]["row_plan"]
    sources = plan["session_host_sources"]
    route = dataclasses.replace(parse_subagent_harness("codex=gpt-6"), engine="vps")
    invocation = SessionInvocation(task_id=ctx.task_id, surface="multi_model_review", slot_id="remote-reviewer",
                                   timeout_sec=60, session_route=route, host_sources=sources)
    prompt = plan["session_tasks"][0] + "\n" + "雪" * 30_000

    def start(key, budget):
        facts = {}
        request = prepare_review_session_request(
            invocation, route, prompt=prompt, instructions="Сверь файл.\n", root=subject.spec.root,
            thread_id="", schema_asked=False, ephemeral=True, input_limit={"prompt_budget": budget},
            gateway=gateway, capabilities={}, delivery_facts=facts)
        assert "_ordinary_ask_input" in request and "fits" not in facts["input_limit"]
        with prepare_review_transfer(gateway, request, key, facts) as transfer:
            rows = request["_host_inputs"]
            assert rows[:-1] == sources["_host_inputs"] and len(rows) == 4
            assert pathlib.Path(rows[-1]["path"]).name.startswith("review-turn-prompt-")
            assert facts["input_limit"]["fits"] and facts["first_send_basis"] == "remote_body_unobserved"
            handle = gateway.start_run(request, idempotency_key=key,
                **staged_start_options(gateway, facts, recovering=False, prepared_transfer=transfer))
        posted_key, wire = posts[-1]
        assert posted_key == key and handle["runId"] == "fixture-run"
        body = json.loads(wire)
        assert not any(field.startswith("_") for field in body)
        assert (body["access"], body["mode"], body["scope"]["root"]) == ("readonly", "ask", f"/srv/fixture/{key}/work")
        assert "HOST PATH MAP" in body["prompt"] and "雪" not in body["prompt"]
        expected = {}
        for i, row in enumerate(rows):
            member = f"inputs/{i}/{pathlib.Path(row['path']).name}"
            data = archives[-1][member]
            assert f"{row['path']} -> /srv/fixture/{key}/{member}" in body["instructions"]
            assert len(data) == row["size"] and hashlib.sha256(data).hexdigest() == row["sha256"]
            expected[member] = data
        assert {k: v for k, v in archives[-1].items() if not k.startswith("meta/")} == expected
        paged = f"inputs/{len(rows) - 1}/{pathlib.Path(rows[-1]['path']).name}"
        assert expected[paged] == prompt.encode("utf-8")
        size = len(body["prompt"]) + len(body["instructions"])
        assert facts["input_limit"]["fits"] and facts["input_limit"]["prompt_chars"] == size
        assert facts["first_send_basis"] == "remote_http_body"
        assert facts["first_send_bytes"] == len(wire) > len(wire.decode("utf-8"))
        return size

    limit = start("bound-1", 16_384)
    assert start("bound-2", limit) == limit
    with pytest.raises(ClaudexorUnavailable) as refused:
        start("bound-3", limit - 1)
    assert refused.value.code == "input_too_large"
    assert len(markers) == len(archives) == len(posts) == 2


@pytest.mark.parametrize("grouped", [False, True], ids=["no-text-limit", "writable-with-text-limit"])
def test_remote_result_pages_only_past_the_encoded_post_limit(tmp_path, monkeypatch, mapped_sender, grouped):
    from ouroboros import remote_stops, review_session_preparation as prep
    from ouroboros.review_execution import SessionInvocation
    from ouroboros.subagents import DelegationRoute
    from ouroboros.tools import review_result as rr

    gateway, markers, archives, posts = mapped_sender
    checks = []
    monkeypatch.setattr(gateway, "serves", lambda *route: checks.append(route) or grouped)
    gateway.tunnel["remote_root"] = '/srv/проверка "雪"'
    gateway.engine_ref = {"kind": "remote", "connection": "vps", "store": STORE}
    execution = limit = window = None
    if grouped:
        checking = tmp_path / "checking"
        checking.mkdir()
        execution = {"isolation": "live", "delegated": True, "workspaceRoot": str(checking),
                     "auxiliaryWritableRoots": [str(tmp_path / "scratch")]}
        limit = {"prompt_budget": 100_000}
        window = 1000
    ctx, subject, _ = _result(tmp_path, monkeypatch, workspace=str(tmp_path) if grouped else "")
    plan = rr.prepare_result_review(ctx, subject, goal='Check "雪"\n' * 1_000)[0]["row_plan"]
    prompt = plan["session_tasks"][0]
    route = DelegationRoute("codex", "gpt-6", engine="vps")
    invocation = SessionInvocation(ctx.task_id, "multi_model_review", "remote-reviewer", window,
        session_route=route, access="workspace_write" if grouped else "readonly",
        host_sources=plan["session_host_sources"], row_processing={"processing_preference": "standard"})

    def send(key, *, supported=True):
        facts, elapsed = {}, [0]
        catalog = {"harnesses": [{"id": "codex", "processingPreferences": ["standard"] if supported else []}]}
        with prep.review_first_start_window(window, 0, lambda: elapsed[0]):
            request = prep.prepare_review_session_request(invocation, route, prompt=prompt, root=subject.spec.root,
                thread_id="", schema_asked=False, execution=execution, input_limit=limit, capabilities=catalog,
                gateway=gateway, delivery_facts=facts)
            elapsed[0] = 901  # A live cap drops from four digits to two during preparation.
            with prep.prepare_review_transfer(gateway, request, key, facts) as transfer:
                assert "first_send_bytes" not in facts and "taskGroupId" not in request and "deadline" not in request
                gateway.start_run(request, idempotency_key=key,
                    **prep.staged_start_options(gateway, facts, recovering=False, prepared_transfer=transfer))
        token, wire = posts[-1]
        body = json.loads(wire)
        folder = remote_workspace.run_folder(gateway.tunnel["remote_root"], key)
        assert token == key and facts["first_send_bytes"] == len(wire) > len(wire.decode())
        assert body["scope"] == {"kind": "project", "root": f"{folder}/work", "ephemeral": True}
        assert prep.review_rejoin_prompt(prompt, request, facts) == body["prompt"]
        assert body.get("processingPreference") == ("standard" if supported else None)
        if grouped:
            assert body["maxSeconds"] == request["maxSeconds"] == 99
            assert body["taskGroupId"] == remote_stops.task_group_id(key)
            assert body["execution"] == {**execution, "workspaceRoot": f"{folder}/work",
                                         "auxiliaryWritableRoots": [f"{folder}/aux/0"]}
            assert facts["input_limit"]["fits"]
        else:
            assert not {"maxSeconds", "taskGroupId"} & body.keys() and "input_limit" not in facts
        return body, facts, len(wire)

    inline, _, cap = send("bytes-1")
    assert inline["prompt"] == prompt
    monkeypatch.setattr(prep, "ENGINE_POST_BODY_BYTES", cap)
    exact, facts, size = send("bytes-2")
    assert size == cap and exact["prompt"] == prompt and not facts.get("turn_sources")
    monkeypatch.setattr(prep, "ENGINE_POST_BODY_BYTES", cap - 1)
    plain, _, size = send("bytes-3", supported=False)
    assert plain["prompt"] == prompt and size < cap
    paged, facts, size = send("bytes-4")
    page = facts["turn_sources"]["prompt"]
    assert size < cap and page["sha256"] in paged["prompt"]
    member, = [name for name in archives[-1] if name.endswith("/" + pathlib.Path(page["path"]).name)]
    assert archives[-1][member] == prompt.encode() and member in paged["instructions"]

    monkeypatch.setattr(prep, "ENGINE_POST_BODY_BYTES", 1)
    with pytest.raises(ClaudexorUnavailable) as refused:
        send("bytes-5")
    assert refused.value.code == "input_too_large"
    assert len(markers) == len(archives) == len(posts) == 4
    assert checks == [remote_stops.TASK_GROUPS_ROUTE] * 5


@pytest.mark.parametrize("subject", ["change", "skill"])
def test_staged_review_fits_the_final_post_and_text_without_losing_project_views(
        tmp_path, monkeypatch, mapped_sender, subject):
    """An ordinary seat has no result manifest. Its final map still costs text and its options cost JSON bytes."""
    from ouroboros import remote_stops, review_session_preparation as prep
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.review_execution import SessionInvocation, _submit_review_wire
    from ouroboros.subagents import DelegationRoute

    gateway, markers, archives, posts = mapped_sender
    groups = []
    monkeypatch.setattr(gateway, "serves", lambda *route: groups.append(route) or True)
    gateway.engine_ref = {"kind": "remote", "connection": "vps", "store": STORE}
    gateway.tunnel["remote_root"] = '/srv/проверка "雪"'
    root, drive = tmp_path / "project", tmp_path / "data"
    root.mkdir()
    execution = None
    tree = root
    if subject == "change":
        tree = tmp_path / "checking"
        tree.mkdir()
        execution = {"isolation": "live", "delegated": True, "workspaceRoot": str(tree),
                     "auxiliaryWritableRoots": [str(tmp_path / "scratch")]}
    (tree / "file.txt").write_bytes(b"reviewed file")
    view = tree / ".review-drive" / "task" / (hashlib.sha256(_DIFF).hexdigest() + ".txt")
    view.parent.mkdir(parents=True)
    view.write_bytes(_DIFF)
    prompt = f"Read {view.relative_to(tree).as_posix()}\n" + 'Check "雪"\n' * 1_000
    route = DelegationRoute("codex", "gpt-6", engine="vps")
    call = SessionInvocation("task", "multi_model_review", "reader", 60, session_route=route,
                             access="workspace_write" if execution else "readonly",
                             row_processing={"processing_preference": "standard"})

    def send(key, *, budget=None, supported=True):
        facts = {}
        catalog = {"harnesses": [{"id": "codex", "processingPreferences": ["standard"] if supported else []}]}
        request = prep.prepare_review_session_request(
            call, route, prompt=prompt, instructions="Read the sources.", root=str(root), thread_id="", ephemeral=True,
            schema_asked=False, execution=execution, source_root=drive, delivery_facts=facts, gateway=gateway,
            capabilities=catalog, input_limit={"prompt_budget": budget} if budget is not None else None)
        with prep.prepare_review_transfer(gateway, request, key, facts) as transfer:
            assert "first_send_bytes" not in facts and not any(field.startswith("_") for field in request)
            _submit_review_wire(gateway, None, request, key, False, transfer, facts)
        token, wire = posts[-1]
        body = json.loads(wire)
        assert token == key and body["taskGroupId"] == remote_stops.task_group_id(key)
        assert body.get("processingPreference") == ("standard" if supported else None)
        assert "HOST PATH MAP" in body["instructions"] and not any(field.startswith("_") for field in body)
        assert facts["first_send_basis"] == "remote_http_body" and facts["first_send_bytes"] == len(wire)
        size = len(body["prompt"]) + len(body["instructions"])
        if budget is not None:
            assert size <= budget and facts["input_limit"]["prompt_chars"] == size and facts["input_limit"]["fits"]
        assert prep.review_rejoin_prompt(prompt, request, facts) == body["prompt"]
        assert archives[-1]["work/file.txt"] == b"reviewed file"
        assert archives[-1]["work/" + view.relative_to(tree).as_posix()] == _DIFF
        if body["prompt"] != prompt:
            page = facts["turn_sources"]["prompt"]
            assert page["session_relative_path"] in body["prompt"] and page["sha256"] in body["prompt"]
            assert archives[-1]["work/" + page["session_relative_path"]] == prompt.encode()
            assert read_actor_source_bytes(drive, "task", page) == prompt.encode()
            # If the sender was lost after upload, staging that recorded request must recognize its own copy.
            with monkeypatch.context() as retry:
                marker = b"a" * 40 + b"\n" + archives[-1]["meta/identity"] + b"\n"
                retry.setattr(remote_workspace, "_read_marker", lambda *a: marker)
                retry.setattr(remote_workspace, "_send", lambda *a, **kw: pytest.fail("repeated upload"))
                replay = remote_workspace.staged_request(gateway, request, idempotency_key=key)
            assert replay["prompt"] == body["prompt"] and not replay["_staged_folder"]["created"]
        return body["prompt"], size, len(wire)

    inline, chars, cap = send("map-1")
    assert inline == prompt
    monkeypatch.setattr(prep, "ENGINE_POST_BODY_BYTES", cap)
    assert send("map-2", budget=chars) == (prompt, chars, cap)
    assert send("map-3", budget=chars - 1)[0] != prompt
    monkeypatch.setattr(prep, "ENGINE_POST_BODY_BYTES", cap - 1)
    assert send("map-4", supported=False)[0] == prompt
    paged, _, size = send("map-5")
    assert paged != prompt and size < cap
    with pytest.raises(ClaudexorUnavailable) as refused:
        send("map-6", budget=1)
    assert refused.value.code == "input_too_large"
    assert len(markers) == len(archives) == len(posts) == 5
    assert groups == [remote_stops.TASK_GROUPS_ROUTE] * 6


def test_an_ordinary_staged_review_that_cannot_fit_spends_no_start(tmp_path, monkeypatch, mapped_sender):
    from ouroboros import execution_domain, review_session_preparation, subagents
    from ouroboros.review_execution import SessionInvocation, run_delegated_review_session

    gateway, markers, archives, posts = mapped_sender
    gateway.engine_ref = {"kind": "remote", "connection": "vps", "store": STORE}
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *a, **kw: ({"engine_ref": gateway.engine_ref}, gateway))
    monkeypatch.setattr(subagents, "route_health", lambda *a, **kw: ("", ""))
    monkeypatch.setattr(gateway, "agent_capabilities", lambda: {
        "harnesses": [{"id": "codex", "processingPreferences": ["standard"]}]})
    monkeypatch.setattr(review_session_preparation, "ENGINE_POST_BODY_BYTES", 1)
    monkeypatch.setattr(custody, "record_start_requested", lambda *a, **kw: pytest.fail("unexpected START"))
    root = tmp_path / "review"
    root.mkdir()
    call = SessionInvocation("task", "multi_model_review", "reader", 60,
                             session_route=subagents.DelegationRoute("codex", "gpt-6", engine="vps"),
                             row_processing={"processing_preference": "standard"},
                             dispatch_stamp=lambda: pytest.fail("unexpected paid stamp"))
    with pytest.raises(ClaudexorUnavailable) as refused:
        run_delegated_review_session(prompt="Check the change.", root=str(root),
                                     custody_drive=tmp_path / "data", invocation=call)
    assert refused.value.code == "input_too_large" and refused.value.delegated_start_unrequested
    assert not markers and not archives and not posts


def test_a_writable_seat_of_a_folderless_result_is_refused_typed_before_anything_is_staged(host, tmp_path,
                                                                                            monkeypatch):
    """The real result wave checks directory/live geometry before spooling material, recording or paying for a start."""
    from ouroboros import review_execution, subagents
    from ouroboros.artifacts import store_task_artifact_bytes
    from ouroboros.review_cycles import paid_review_pool
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_change import run_review_change

    ctx = ToolContext(repo_dir=_author(tmp_path), drive_root=tmp_path / "data", task_id="t-result")
    set_review_pool(monkeypatch, pool_roster(_remote_row(access="workspace_write")))
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "1")
    monkeypatch.setattr(subagents, "route_health", lambda *_a, **_k: ("", ""))
    store_task_artifact_bytes(ctx.drive_root, ctx.task_id, "report.bin", b"Frozen material\x00")
    host.state.update(start_bytes=[])
    real_start = review_execution.run_delegated_review_session
    hold_inputs, record_start = remote_workspace._hold_inputs, custody.record_start_requested
    prepared, recorded, failures = [], [], []

    def see_inputs(entries):
        prepared.append(len(entries))
        return hold_inputs(entries)

    def see_record(*args, **kwargs):
        recorded.append(kwargs["invocation_id"])
        return record_start(*args, **kwargs)

    def remember_seat(**kwargs):
        invocation = kwargs["invocation"]
        assert invocation.access == "workspace_write" and invocation.host_sources["_result_source"]["neutral"]
        try:
            return real_start(**kwargs)
        except ClaudexorUnavailable as exc:
            failures.append((exc.code, getattr(exc, "delegated_start_unrequested", False)))
            raise

    monkeypatch.setattr(remote_workspace, "_hold_inputs", see_inputs)
    monkeypatch.setattr(custody, "record_start_requested", see_record)
    monkeypatch.setattr(review_execution, "run_delegated_review_session", remember_seat)
    refusal = run_review_change(ctx, subject="result", answer="A retained report without a project.")
    assert not host.state["start_bytes"] and _uploads(host) == 0, refusal
    assert paid_review_pool(ctx, ctx.task_id, "review_result")[0] == 0, refusal
    assert failures == [("remote_directory_unsupported", True)] and not prepared and not recorded, refusal
