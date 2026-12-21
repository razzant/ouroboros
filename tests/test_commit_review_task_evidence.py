"""Selected commit evidence survives compaction and each reviewer delivery."""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import pathlib
import shutil
import subprocess
import time
from types import SimpleNamespace

import pytest

from ouroboros.artifacts import read_actor_source_bytes, store_actor_source_bytes
from ouroboros.observability import persist_call, promote_child_task_refs, read_blob_ref
from ouroboros.outcomes import collect_trace_refs
from ouroboros.review_evidence import (
    _ACCEPT_NOTES_CAP,
    capture_commit_review_evidence,
    commit_review_evidence_section,
    materialize_commit_review_session_view,
    pending_commit_review_evidence,
    release_commit_review_session_view,
)
from ouroboros.tools.registry import ToolContext
from tests._workspace_executor_shared import _init_repo



@pytest.fixture
def evidence_context(tmp_path):
    repo, child, canonical = (tmp_path / name for name in ("repo", "child", "canonical"))
    _init_repo(repo)
    (repo / ".gitignore").write_text("/.review-drive/\n")
    child.mkdir()
    canonical.mkdir()
    ctx = ToolContext(repo_dir=repo, drive_root=child, budget_drive_root=str(canonical), task_id="evidence-task")
    ctx._execution_trace = {"tool_calls": [], "reasoning_notes": []}
    ctx._accumulated_usage = {"llm_call_refs": []}
    return ctx


def model_response(ctx, name, content, *, execution="solve", call_type="llm_response"):
    trace = persist_call(ctx.drive_root, task_id=ctx.task_id, call_id=name + "_response",
                         call_type=call_type, payload={"message": {"content": content}},
                         manifest={"execution_id": execution, "llm_call_id": name})
    row = {"llm_call_id": name, "execution_id": execution, "response_ref": trace["manifest_ref"]}
    ctx._accumulated_usage["llm_call_refs"].append(row)
    return row


def tool_response(ctx, name, parent, *, tool="view_image", result="image attached", args=None):
    args = args or {"path": "/tmp/view.png"}
    trace = persist_call(ctx.drive_root, task_id=ctx.task_id, call_id=name,
                         call_type="tool_call", payload={"tool": tool, "tool_call_id": name,
                         "args": args, "result": result, "parent_call_id": parent,
                         "execution_id": "solve", "round_id": "round-1", "semantic_ok": True,
                         "result_meta": {"status": "ok"}})
    row = {"tool": tool, "tool_call_id": name, "args": args, "result": result, "trace_ref": trace}
    ctx._execution_trace["tool_calls"].append(row)
    return row


def test_large_task_selected_source_is_complete_and_native_readable(evidence_context):
    ctx = evidence_context
    model_response(ctx, "before", "Inspect the screenshot")
    image = tool_response(ctx, "image", "before")
    assessment = "Visible assessment\n" + ("The button aligns with the field.\n" * 900) + "ASSESSMENT_END"
    model_response(ctx, "after", [{"type": "thinking", "text": "PRIVATE_THINKING"}, {"type": "text", "text": assessment}])
    source = capture_commit_review_evidence(ctx)
    exact = read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, source["source_ref"]).decode()
    assert "ASSESSMENT_END" in exact
    assert "PRIVATE_THINKING" not in exact
    assert source["source_complete"] is True
    assert source["selected_count"] == 1
    for delivery in ("native", "session", "packet"):
        assert len(commit_review_evidence_section(source, delivery=delivery)) <= _ACCEPT_NOTES_CAP
    assert "evidence_delivery=partial" in commit_review_evidence_section(source, delivery="packet")
    assert "host-retained provenance" in commit_review_evidence_section(source, delivery="packet")
    ctx._execution_trace["reasoning_notes"] = ["unrelated" * 300000]
    ctx._execution_trace["tool_calls"].extend([{"tool": "read_file", "result": "unrelated" * 2000}] * 100)
    ctx.messages = []  # Compaction cannot remove the completed tool trace.
    ctx._tool_trace_refs = {}
    again = capture_commit_review_evidence(ctx)
    assert again["source_ref"] == source["source_ref"]
    assert again["unselected_count"] == 100
    assert len(commit_review_evidence_section(again, delivery="native")) <= _ACCEPT_NOTES_CAP
    image["trace_ref"]["call_id"] = "changed-after-freeze"
    assert source["original_refs"][0]["call_id"] == "image"
    from ouroboros.review_native_episode import inspection_registry
    registry, native_ctx, _ = inspection_registry(str(ctx.repo_dir), ctx.budget_drive_root, ctx.task_id)
    result = registry.execute_result("read_file", {"root": "artifact_store", "path": source["source_ref"]["path"], "max_lines": 12})
    assert result.status == "ok", result.text
    assert "Selected browser/vision execution sources" in result.text
    assert native_ctx.last_read_view["opened_root"] == "artifact_store"


@pytest.mark.parametrize("recoverable", [True, False], ids=["projection_recovers", "source_unavailable"])
def test_partial_visual_result_completeness_follows_recovery(evidence_context, recoverable):
    from ouroboros import artifacts

    ctx = evidence_context
    full = "Full observed result\n" + "x" * 20000 + "\nDECISIVE_END"
    model_response(ctx, "before", "Inspect the screen")
    projection = full if recoverable else {"partial": "legacy body unavailable"}
    call = tool_response(ctx, "visual", "before", result=projection)
    _, primary_ref, issue = artifacts.persist_exact_text_source(
        ctx.drive_root, ctx.task_id, source_id="visual", text=full,
    )
    assert not issue
    logged = full[:100]
    call.update(result=logged, result_partial=True, result_source_ref=primary_ref)
    (artifacts.task_artifact_dir_path(ctx.drive_root, ctx.task_id) / primary_ref["path"]).unlink()
    model_response(ctx, "after", "Recorded visible assessment")

    packet = capture_commit_review_evidence(ctx)
    raw = read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, packet["source_ref"]).decode("utf-8")
    selected = json.loads(raw.split("\n\n", 2)[2])

    assert selected["result_complete"] is recoverable
    assert selected["result"] == (full if recoverable else logged)
    assert selected["following_visible_text"] == "Recorded visible assessment"
    assert packet["source_status"] == "ready"
    assert packet["source_complete"] is recoverable
    assert packet["gap_count"] == (0 if recoverable else 1)


@pytest.mark.parametrize("shape", ["missing", "failed", "tampered"])
def test_following_response_gap_never_selects_a_later_success(evidence_context, shape):
    ctx = evidence_context
    model_response(ctx, "before", "Before")
    tool_response(ctx, "image", "before")
    if shape != "missing":
        row = model_response(ctx, "following", "" if shape == "empty" else "IMMEDIATE_TEXT",
                             execution="other" if shape == "other_execution" else "solve",
                             call_type="llm_error" if shape == "failed" else "llm_response")
        if shape == "tampered":
            pathlib.Path(row["response_ref"]["path"]).write_text("{}")
    if shape not in {"missing", "other_execution"}:
        model_response(ctx, "later", "LATER_SUCCESS_MUST_NOT_BE_SELECTED")
    model_response(ctx, "foreign", "FOREIGN_SUCCESS", execution="other")
    source = capture_commit_review_evidence(ctx)
    exact = read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, source["source_ref"]).decode()
    assert "LATER_SUCCESS_MUST_NOT_BE_SELECTED" not in exact
    assert "FOREIGN_SUCCESS" not in exact
    if shape == "empty":
        assert '"following_visible_text_status": "no_visible_text"' in exact
    else:
        assert "following_response_gap" in exact
        assert not source["source_complete"]


def test_multiple_tools_share_one_following_response(evidence_context):
    ctx = evidence_context
    model_response(ctx, "before", "Before")
    tool_response(ctx, "one", "before", tool="browse_page")
    tool_response(ctx, "two", "before")
    model_response(ctx, "after", "ONE_SHARED_ASSESSMENT")
    source = capture_commit_review_evidence(ctx)
    raw = read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, source["source_ref"]).decode()
    assert raw.count("ONE_SHARED_ASSESSMENT") == 1
    assert source["selected_count"] == 2
    assert "evidence_delivery=complete_selected" in commit_review_evidence_section(source, delivery="packet")


def test_session_view_is_identical_ignored_rematerializable_and_disposable(evidence_context):
    ctx = evidence_context
    model_response(ctx, "before", "Before")
    tool_response(ctx, "one", "before")
    model_response(ctx, "after", "Exact assessment")
    source = capture_commit_review_evidence(ctx)
    view = materialize_commit_review_session_view(source, ctx.repo_dir)
    assert view["session_source_status"] == "ready"
    path = pathlib.Path(view["session_path"])
    exact = read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, source["source_ref"])
    assert path.read_bytes() == exact
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ctx.repo_dir, check=True, capture_output=True, text=True)
    assert ".review-drive" not in status.stdout
    path.unlink()
    # The same recorded source (a pending rejoin re-reads it from the frozen
    # request through pending_commit_review_evidence) materializes the identical
    # bytes again; no separate preflight-view restorer exists any more.
    import ouroboros.review_evidence as evidence_module
    assert not hasattr(evidence_module, "restore_commit_review_evidence")
    materialize_commit_review_session_view(source, ctx.repo_dir)
    assert path.read_bytes() == exact
    release_commit_review_session_view(view)
    assert not path.exists()
    assert read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, source["source_ref"]) == exact


def test_unignored_session_root_keeps_a_partial_exhibit_without_widening_policy(evidence_context):
    ctx = evidence_context
    model_response(ctx, "before", "Before")
    tool_response(ctx, "one", "before")
    model_response(ctx, "after", "An assessment")
    source = capture_commit_review_evidence(ctx)
    (ctx.repo_dir / ".gitignore").unlink()
    view = materialize_commit_review_session_view(source, ctx.repo_dir)
    assert view["session_source_status"] == "unavailable"
    assert not (ctx.repo_dir / ".review-drive").exists()
    assert "retrieval is unavailable" in commit_review_evidence_section(view, delivery="session")


def test_original_responses_survive_child_cleanup_without_new_tool_metadata(evidence_context):
    ctx = evidence_context
    model_response(ctx, "before", "Before")
    tool_response(ctx, "one", "before")
    model_response(ctx, "after", "RETAINED_ORIGINAL")
    source = capture_commit_review_evidence(ctx)
    refs = collect_trace_refs(ctx._accumulated_usage, ctx._execution_trace)
    result, promotion = promote_child_task_refs(pathlib.Path(ctx.budget_drive_root), ctx.drive_root, ctx.task_id, {"trace_refs": refs})
    assert promotion["status"] == "complete"
    shutil.rmtree(ctx.drive_root)
    ref = result["trace_refs"]["llm_call_refs"][-1]["response_ref"]
    manifest = json.loads(pathlib.Path(ref["path"]).read_text())
    payload = read_blob_ref(pathlib.Path(ctx.budget_drive_root), manifest["redacted_projection_ref"])
    assert payload["message"]["content"] == "RETAINED_ORIGINAL"
    assert b"RETAINED_ORIGINAL" in read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, source["source_ref"])
    assert "review_evidence_refs" not in ctx._execution_trace["tool_calls"][0]


def test_pending_reconciliation_uses_the_recorded_source(evidence_context):
    ctx = evidence_context
    model_response(ctx, "before", "Before")
    tool_response(ctx, "one", "before")
    model_response(ctx, "after", "Frozen assessment")
    frozen = capture_commit_review_evidence(ctx)
    prompt = persist_call(ctx.drive_root, task_id=ctx.task_id, call_id="review", call_type="review_prompt",
                          payload={"request": {"task_id": ctx.task_id, "evidence": {"task_execution": frozen}}})
    ctx._pending_review_attempt = SimpleNamespace(triad_raw_results=[{"prompt_ref": prompt}], scope_raw_result={})
    ctx._execution_trace["tool_calls"] = []
    assert pending_commit_review_evidence(ctx) == frozen


@pytest.mark.parametrize("delivery", ["packet", "native", "session"])
def test_triad_request_preserves_evidence_and_native_root(evidence_context, monkeypatch, delivery):
    from ouroboros.review_records import ReviewRouteKind
    from ouroboros.tools.review_multi_model import _query_model
    import ouroboros.review_substrate as substrate

    ctx = evidence_context
    model_response(ctx, "before", "Before")
    tool_response(ctx, "one", "before")
    model_response(ctx, "after", "Assessment")
    evidence = capture_commit_review_evidence(ctx)
    if delivery == "session":
        evidence = materialize_commit_review_session_view(evidence, ctx.repo_dir)
    captured = []
    def run(request, **kwargs):
        captured.append(request)
        return SimpleNamespace(actors=[{"status": "ok", "raw_text": "[]"}])
    monkeypatch.setattr(substrate, "run_review_request", run)
    route = ReviewRouteKind.AGENT_SESSION if delivery == "session" else ReviewRouteKind.API_CHAT
    messages = [{"role": "user", "content": "packet"}]
    asyncio.run(_query_model(None, "model", messages, asyncio.Semaphore(1), ctx,
                            route=route, session_task="Review", session_root=str(ctx.repo_dir),
                            task_evidence=evidence, subagent_id="native" if delivery == "native" else "",
                            native_retrieval=delivery == "native", use_local=False))  # F8: the delivery fact, not the id
    request = captured[0]
    assert request.evidence["task_execution"]["source_ref"] == evidence["source_ref"]
    assert evidence["source_ref"] in request.evidence_refs
    if delivery == "native":
        assert request.policy["native_data_root"] == ctx.budget_drive_root
        assert "root='artifact_store'" in request.session_task
    elif delivery == "session":
        assert evidence["session_relative_path"] in request.session_task
        assert "native_data_root" not in request.policy
    else:
        assert request.messages == messages
        assert request.session_task == ""


@pytest.mark.parametrize("fail", [False, True])
def test_loop_borrows_trace_through_tool_calls_and_restores_it(tmp_path, monkeypatch, fail):
    from ouroboros import loop
    from ouroboros.tools.registry import ToolRegistry
    from tests.test_loop_transport_wait import _loop_kwargs

    registry = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
    previous = {"prior": "trace"}
    registry._ctx._execution_trace = previous
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    observed = []
    def call(model_call):
        active = registry._ctx._execution_trace
        assert active is not previous
        observed.append(active)
        if fail:
            raise RuntimeError("fixture stop")
        return {"role": "assistant", "content": "done"}, 0.0, model_call.active_context_mode
    monkeypatch.setattr(loop, "_call_round_model", call)
    if fail:
        with pytest.raises(RuntimeError, match="fixture stop"):
            loop.run_llm_loop(**_loop_kwargs(tmp_path, registry, []))
    else:
        _, _, trace = loop.run_llm_loop(**_loop_kwargs(tmp_path, registry, []))
        assert observed[0] is trace
    assert registry._ctx._execution_trace is previous


def test_canonical_write_failure_keeps_a_bounded_explicit_gap(evidence_context, monkeypatch):
    ctx = evidence_context
    model_response(ctx, "before", "Before")
    tool_response(ctx, "one", "before")
    model_response(ctx, "after", "Assessment")
    monkeypatch.setattr("ouroboros.artifacts.store_actor_source_bytes", lambda *a, **kw: (_ for _ in ()).throw(OSError("storage failure")))
    evidence = capture_commit_review_evidence(ctx)
    assert evidence["source_status"] == "unavailable" and evidence["source_ref"] == {}
    assert evidence["source_complete"] is False
    text = commit_review_evidence_section(evidence, delivery="native")
    assert "full source retrieval is unavailable" in text and "Assessment" in text
    assert len(text) <= _ACCEPT_NOTES_CAP


@pytest.mark.parametrize("pending", [False, True])
def test_session_copy_lifetime_follows_existing_review_custody(evidence_context, monkeypatch, pending):
    from ouroboros.tools import git_review_cycle
    ctx = evidence_context
    model_response(ctx, "before", "Before")
    tool_response(ctx, "one", "before")
    model_response(ctx, "after", "Assessment")
    ctx._commit_review_evidence = materialize_commit_review_session_view(capture_commit_review_evidence(ctx), ctx.repo_dir)
    path = pathlib.Path(ctx._commit_review_evidence["session_path"])
    monkeypatch.setattr(git_review_cycle, "_review_custody_pending", lambda c: pending)
    git_review_cycle._release_review_evidence_if_settled(ctx)
    assert path.exists() is pending
    assert read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, ctx._commit_review_evidence["source_ref"])


@pytest.mark.parametrize("pending", [False, True])
def test_a_delegated_seats_history_copies_leave_the_checkout_at_settlement(evidence_context, monkeypatch, pending):
    """Astra RA4D advisory and RA5F F10, both directions: the project copy of an earlier letter a delegated seat reads
    in the author's own checkout (a synchronous reading) leaves at settlement with its last holder, stays while
    custody is pending or another operation's reader still holds it; the canonical source stays either way."""
    from ouroboros.tools import git_review_cycle
    from ouroboros.tools.review_brief_coupling import BriefInputs, _history_reader, history_views, release_history_views

    ctx, letter = evidence_context, b"AN EARLIER CRITIC'S LETTER"
    ref = store_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, category="context_checkpoints",
                                   source_id="review-ledger-earlier", data=letter, extension="txt")
    reader = _history_reader(ctx.repo_dir, BriefInputs(delegated=True, drive_root=ctx.budget_drive_root,
                                                       task_id=ctx.task_id, source_root=str(ctx.budget_drive_root)))
    path = ctx.repo_dir / reader({"role": "response", "status": "retained", "ref": ref, "task_id": ctx.task_id})["path"]
    assert path.read_bytes() == letter
    ctx._last_review_structured = {"retrieving_manifests": [{"history_views": history_views(
        ctx.repo_dir, reader.stored, reader.token)}]}
    # Astra RA5F F10: another operation's reader of the same letter is still in flight
    other = _history_reader(ctx.repo_dir, BriefInputs(delegated=True, drive_root=ctx.budget_drive_root,
                                                      task_id=ctx.task_id, source_root=str(ctx.budget_drive_root)))
    other({"role": "response", "status": "retained", "ref": ref, "task_id": ctx.task_id})
    monkeypatch.setattr(git_review_cycle, "_review_custody_pending", lambda c: pending)
    git_review_cycle._release_review_evidence_if_settled(ctx)
    assert path.exists() and path.read_bytes() == letter  # kept for the other reader either way
    release_history_views(history_views(ctx.repo_dir, other.stored, other.token))  # its operation settles
    assert path.exists() is pending  # the last holder gone: the copy leaves (kept while this wave is pending)
    assert read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, ref) == letter


def test_a_holder_mark_is_one_letters_and_the_copies_tree_ignores_itself(evidence_context, monkeypatch):
    """Fable RA6D O1, Astra RA6D D5, both directions: a disk error writing one letter's holder mark makes that letter
    "not readable by this seat" (its copy leaves with it) and never fails the wave — the next letter is read and held;
    in a project whose own rules ignore only ``*.txt``, the copy, its holder mark and the tree's own ignore stay out of
    ``git status`` and ``git add -A``, and the project's ``info/exclude`` is never edited."""
    from ouroboros.review_history_brief import _HISTORY_WORDS
    from ouroboros.tools.review_brief_coupling import BriefInputs, _history_reader

    ctx = evidence_context
    (ctx.repo_dir / ".gitignore").write_text("*.txt\n", encoding="utf-8")
    refs = [store_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, category="context_checkpoints",
                                     source_id=f"review-ledger-{name}", data=f"{name.upper()} LETTER".encode(),
                                     extension="txt") for name in ("first", "second")]
    touch, failed = pathlib.Path.touch, []

    def flaky_touch(self, *args, **kwargs):  # the first holder mark meets a full disk
        if self.parent.name.endswith(".holders") and not failed:
            failed.append(self)
            raise OSError(28, "No space left on device")
        return touch(self, *args, **kwargs)
    monkeypatch.setattr(pathlib.Path, "touch", flaky_touch)
    reader = _history_reader(ctx.repo_dir, BriefInputs(delegated=True, drive_root=ctx.budget_drive_root,
                                                       task_id=ctx.task_id, source_root=str(ctx.budget_drive_root)))
    first, second = (reader({"role": "response", "status": "retained", "ref": ref, "task_id": ctx.task_id}) for ref in refs)
    assert first == _HISTORY_WORDS["not_readable"] and failed and not failed[0].parent.parent.joinpath(
        failed[0].parent.name.removesuffix(".holders")).exists()
    copy = ctx.repo_dir / second["path"]
    assert copy.read_bytes() == b"SECOND LETTER" and (copy.parent / (copy.name + ".holders") / reader.token).is_file()
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--ignored=no"], cwd=ctx.repo_dir,
                            check=True, capture_output=True, text=True).stdout
    staged = subprocess.run(["git", "add", "-A", "--dry-run"], cwd=ctx.repo_dir, check=True, capture_output=True,
                            text=True).stdout
    assert ".review-drive" not in status + staged, status + staged
    exclude = pathlib.Path(subprocess.run(["git", "rev-parse", "--git-path", "info/exclude"], cwd=ctx.repo_dir,
                                          check=True, capture_output=True, text=True).stdout.strip())
    assert ".review-drive" not in ((ctx.repo_dir / exclude).read_text(encoding="utf-8") if (ctx.repo_dir / exclude).exists() else "")


def test_a_non_git_workspace_gets_its_history_page_from_the_bytes_its_caller_holds(evidence_context, tmp_path, monkeypatch):
    """The page was stored and cannot be read back (a pack the host cannot open): in an ordinary non-Git workspace
    the delegated seat's copy is placed from the caller's own bytes of that source, exact. A Git project keeps the
    read-back mandatory, as before, and so does a caller that holds only the ref."""
    from ouroboros import artifacts
    from ouroboros.tools.review_brief_coupling import BriefInputs, _store_review_source

    ctx, page = evidence_context, b"A PAGE OF A LONG BRIEF"
    brief = BriefInputs(delegated=True, drive_root=ctx.budget_drive_root, task_id=ctx.task_id,
                        source_root=str(ctx.budget_drive_root))
    plain, other = tmp_path / "plain", tmp_path / "other"
    plain.mkdir()
    other.mkdir()

    def unreadable(*_args, **_kwargs):
        raise PermissionError(13, "Permission denied")
    monkeypatch.setattr(artifacts, "read_actor_source_bytes", unreadable)
    stored = _store_review_source(plain, brief, page, "page")
    assert not stored.get("error") and (plain / stored["session_relative_path"]).read_bytes() == page, stored
    assert _store_review_source(ctx.repo_dir, brief, page, "page") == {"error": "PermissionError"}
    only_ref = materialize_commit_review_session_view(
        {"source_ref": {key: stored[key] for key in ("kind", "root", "path", "size", "sha256")},
         "task_id": ctx.task_id, "data_root": str(ctx.budget_drive_root)}, other, project=True)
    assert only_ref["session_source_status"] == "unavailable" and not (other / ".review-drive" / ctx.task_id).exists()
    wrong = materialize_commit_review_session_view(  # bytes that are not that source's stand in for nothing
        {"source_ref": only_ref["source_ref"], "task_id": ctx.task_id, "data_root": str(ctx.budget_drive_root)},
        other, project=True, held=b"OTHER BYTES")
    assert wrong["session_source_status"] == "unavailable"


def test_a_brief_that_fails_to_build_lets_go_of_its_readers_copies(evidence_context, monkeypatch):
    """Astra RA6D D10, both directions: the copy a delegated seat's reader took while its brief was being built leaves
    with that reader when the brief fails (nothing names it in any manifest); a brief that builds names it."""
    from ouroboros import review_history_brief
    from ouroboros.tools import review_brief_coupling as brief_mod

    ctx, letter = evidence_context, b"AN EARLIER CRITIC'S LETTER"
    ref = store_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, category="context_checkpoints",
                                   source_id="review-ledger-earlier", data=letter, extension="txt")
    taken = []

    def choice(_history, *, reader, **_kwargs):  # the seat's history reading takes the letter
        taken.append(ctx.repo_dir / reader({"role": "response", "status": "retained", "ref": ref,
                                            "task_id": ctx.task_id})["path"])
        return {"whole": "", "choice": None}
    monkeypatch.setattr(review_history_brief, "history_choice", choice)
    inputs = brief_mod.BriefInputs(delegated=True, drive_root=ctx.budget_drive_root, task_id=ctx.task_id,
                                   source_root=str(ctx.budget_drive_root), model="fake/model", parts=("change",))
    bound = brief_mod.first_send_bound
    monkeypatch.setattr(brief_mod, "first_send_bound", lambda brief: (_ for _ in ()).throw(OSError(28, "disk full")))
    with pytest.raises(OSError):
        brief_mod.build_retrieving_brief(ctx.repo_dir, inputs)
    assert taken and not taken[0].exists() and not taken[0].with_name(taken[0].name + ".holders").exists()
    monkeypatch.setattr(brief_mod, "first_send_bound", bound)
    _text, manifest = brief_mod.build_retrieving_brief(ctx.repo_dir, inputs)
    assert taken[1].read_bytes() == letter and [view["session_path"] for view in manifest["history_views"]] == [str(taken[1])]


@pytest.mark.parametrize("delivery", ["native", "session"])
def test_retrieving_seat_request_preserves_selected_source(evidence_context, monkeypatch, delivery):
    """A retrieving seat of the one wave (native episode or hosted session)
    carries the frozen task-execution evidence in its request; only the native
    episode gets the data root to page it from."""
    import asyncio

    from ouroboros.review_records import ReviewRouteKind
    from ouroboros.tools.review_multi_model import _query_model
    import ouroboros.review_substrate as substrate

    ctx = evidence_context
    model_response(ctx, "before", "Before")
    tool_response(ctx, "one", "before")
    model_response(ctx, "after", "Assessment")
    evidence = capture_commit_review_evidence(ctx)
    captured = []
    def receive(request, **kwargs):
        captured.append(request)
        return SimpleNamespace(actors=[{"status": "ok", "raw_text": "[]", "usage": {}}])
    monkeypatch.setattr(substrate, "run_review_request", receive)
    asyncio.run(_query_model(
        None, "fixture", [], asyncio.Semaphore(1), ctx, slot_id="seat",
        route=ReviewRouteKind.AGENT_SESSION if delivery == "session" else ReviewRouteKind.API_CHAT,
        session_root=str(ctx.repo_dir), session_task="two-part brief",
        native_retrieval=delivery == "native", task_evidence=evidence, use_local=False))
    request = captured[0]
    assert request.evidence["task_execution"] == evidence
    assert evidence["source_ref"] in request.evidence_refs
    assert (request.policy.get("native_data_root") == ctx.budget_drive_root) is (delivery == "native")


@pytest.mark.parametrize(("skill", "image_state"), [
    ("unix_computer_use", "attached"),
    ("another_image_producer", "missing"),
    ("another_image_producer", "reported_failure"),
])
def test_autoattached_image_process_trace_reaches_commit_evidence(evidence_context, image_state, skill):
    from ouroboros.extension_surface_names import extension_surface_name
    from ouroboros.loop_tool_execution import process_tool_results
    from ouroboros.tools.tool_result import ToolResult

    ctx = evidence_context
    image = ctx.repo_dir / "captured.png"
    if image_state != "missing":
        image.write_bytes(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+j8eUAAAAASUVORK5CYII="))
    model_response(ctx, "before", "Inspect the application screenshot")
    name = extension_surface_name(skill, "screenshot")
    raw = json.dumps({"ok": image_state != "reported_failure", "path": str(image), "auto_attach_image": str(image)})
    call = tool_response(ctx, "screen", "before", tool=name, result=raw)
    ctx._execution_trace["tool_calls"].clear()
    ctx.messages = [{"role": "assistant", "content": "", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": fn, "arguments": "{}"}}
        for call_id, fn in [("screen", name), ("read", "read_file")]]}]
    rows = [{"fn_name": name, "tool_call_id": "screen", "result": raw, "trace_ref": call["trace_ref"],
             "is_error": False, "tool_args": call["args"], "args_for_log": call["args"], "result_meta": {}},
            {"fn_name": "read_file", "tool_call_id": "read", "result": "ordinary result",
             "is_error": False, "tool_args": {}, "args_for_log": {}, "result_meta": {}}]
    if image_state == "reported_failure":
        rows[0]["tool_result"] = ToolResult(status="error", code="TOOL_REPORTED_FAILURE", text=raw)
    assert process_tool_results(rows, ctx.messages, ctx._execution_trace, lambda _: None,
                                tools=SimpleNamespace(_ctx=ctx)) == 0
    assert [m["role"] for m in ctx.messages[:3]] == ["assistant", "tool", "tool"]
    pictures = [b for m in ctx.messages if isinstance(m.get("content"), list)
                for b in m["content"] if b.get("type") == "image_url"]
    assert bool(pictures) is (image_state == "attached")
    assert ctx._execution_trace["tool_calls"][1].get("image_attachment") is None
    if pictures:
        assert pathlib.Path(pictures[0]["_source_path"]).read_bytes() == image.read_bytes()
    model_response(ctx, "after", [{"type": "thinking", "text": "PRIVATE_THINKING"},
                                  {"type": "text", "text": "IMMEDIATE_VISIBLE_ASSESSMENT"}])
    evidence = capture_commit_review_evidence(ctx)
    if image_state == "reported_failure":
        assert evidence == {}
        assert "image_attachment" not in ctx._execution_trace["tool_calls"][0]
    else:
        assert evidence["selected_count"] == 1 and evidence["unselected_count"] == 1
        exact = read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, evidence["source_ref"]).decode()
        assert name in exact and raw in json.loads(exact.split("\n\n", 2)[2])["result"]
        assert '"image_attachment"' in exact and "IMMEDIATE_VISIBLE_ASSESSMENT" in exact
        assert "PRIVATE_THINKING" not in exact
        assert evidence["source_complete"] is (image_state == "attached")
        assert "proof of visual inspection" in exact


def test_fresh_stage_captures_current_evidence_over_a_stale_selection(evidence_context, monkeypatch):
    """No preflight rejoin carries a frozen selection any more (3A): every stage reads
    the current trace, so a stale selection left on the context never reaches the panel."""
    from ouroboros.tools import git

    ctx = evidence_context
    (ctx.repo_dir / "README.md").write_text("fresh candidate\n")
    ctx._commit_review_evidence = {"preview": "OLD_REJOIN"}
    model_response(ctx, "before", "Before")
    tool_response(ctx, "new", "before")
    model_response(ctx, "after", "NEW_ASSESSMENT")
    monkeypatch.setattr(git, "_free_cycle_gate", lambda *a, **kw: None)
    monkeypatch.setattr(git, "_preflight_and_tests_gate", lambda *a, **kw: None)
    monkeypatch.setattr(git, "_install_paid_dispatch_stamp", lambda *a: None)
    observed = []
    monkeypatch.setattr(git, "_run_parallel_review", lambda *a, **kw: (observed.append(ctx._commit_review_evidence) or None, None, "", []))
    result = git._run_reviewed_stage_cycle(ctx, "fresh", time.time(), paths=["README.md"], require_release_tag=False)
    # Every outcome, a clean one included, returns before Git (#1741).
    assert result["status"] == "reviewed"
    assert len(observed) == 1 and "NEW_ASSESSMENT" in observed[0]["preview"]


def test_real_packet_assembly_omits_optional_excerpt_before_required_material(evidence_context, monkeypatch):
    """The triad packet drops the optional evidence excerpt before it degrades
    required material, and before it spends a paid density probe."""
    from ouroboros.review_records import ReviewRouteKind
    from ouroboros.tools import review, review_admission

    ctx = evidence_context
    for path in ("BIBLE.md", "docs/DEVELOPMENT.md", "docs/DESIGN.md", "docs/ARCHITECTURE.md", "docs/CHECKLISTS.md"):
        target = ctx.repo_dir / path
        target.parent.mkdir(exist_ok=True)
        target.write_text("GOVERNANCE_MARKER " + path)
    (ctx.repo_dir / "README.md").write_text("MANDATORY_SNAPSHOT\n")
    subprocess.run(["git", "add", "README.md"], cwd=ctx.repo_dir, check=True)
    model_response(ctx, "before", "Before")
    tool_response(ctx, "one", "before")
    model_response(ctx, "after", "OPTIONAL_IMAGE_EXCERPT\n" * 400)
    evidence = capture_commit_review_evidence(ctx)
    ctx._commit_review_evidence = evidence
    cap = [10**9]
    monkeypatch.setattr(review_admission, "density_probe_before_size_refusal", lambda *a, **kw: pytest.fail("optional excerpt should fit before paid density probe"))
    monkeypatch.setattr(review, "_preflight_check", lambda *a: None)
    monkeypatch.setattr(review, "_load_checklist_section", lambda *_a, **_k: "CHECKLIST_MARKER")
    monkeypatch.setattr("ouroboros.reviewer_slot_config.commit_triad_delivery", lambda: {
        "models": ["fixture"], "routes": [ReviewRouteKind.API_CHAT], "slot_ids": ["triad-one"],
        "session_profiles": [""], "subagent_ids": [""], "use_local": [False]})
    monkeypatch.setattr(review, "reviewer_context_window", lambda *a, **kw: 1000000)
    monkeypatch.setattr(review, "calibrated_input_token_limit", lambda *a, **kw: cap[0])
    monkeypatch.setattr(review, "estimate_tokens", len)

    def build():
        prepared, early, exited = review._prepare_unified_review(ctx, "candidate", goal="INTENT_MARKER", review_rebuttal="REBUTTAL_MARKER")
        assert not exited and early is None
        return prepared["prompt"], prepared["stable_prefix_len"]

    full, prefix = build()
    long_exhibit = commit_review_evidence_section(evidence, delivery="packet")
    short_exhibit = commit_review_evidence_section(evidence, delivery="packet", compact=True)
    assert long_exhibit in full
    expected = full.replace(long_exhibit, short_exhibit)
    cap[0] = len(expected) + 1
    assert len(full) > cap[0]
    fitted, next_prefix = build()
    assert fitted == expected and next_prefix == prefix
    assert full[:prefix] == fitted[:prefix]
    for marker in ("CHECKLIST_MARKER", "INTENT_MARKER", "REBUTTAL_MARKER", "MANDATORY_SNAPSHOT", "+MANDATORY_SNAPSHOT"):
        assert marker in fitted
    # The triad packet no longer pastes the reference books in full: the
    # governance tiers deliver them as navigation, BIBLE.md rides every api
    # row's constitutional head (outside this prompt) and the standing
    # disclosures ride the checklist section. Nothing is dropped silently —
    # every document is named here and dispositioned in the manifest.
    assert "Governance navigation (index of sources not inlined)" in fitted
    assert "docs/ARCHITECTURE.md" in fitted and "docs/DEVELOPMENT.md" in fitted
    assert "OPTIONAL_IMAGE_EXCERPT" not in fitted and "excerpt omitted to fit" in fitted
    assert ctx._commit_review_evidence == evidence


_RUN = {"source": "host_test_run", "runner": "scripts/safe_test.py", "outcome": "exited", "exit": 0, "seconds": 2.5,
        "containment": "clean", "relation": "same_bytes", "command": "python '<repository>/scripts/run_tests.py'",
        "evidence": "task_results/artifacts/evidence-task/source_handles/test-evidence/run-a",
        "tested": {"head": "1" * 40, "tree": "2" * 40, "index_tree": "2" * 40}}
_SKIPPED = {"status": "not_run", "reason": "skipped by the author (skip_tests)",
            "author_request": {"skip_tests": True, "extra_tests": [], "full_tests": False, "test_reason": ""}}
_TWO_RUNS = {**_SKIPPED, "observed": [_RUN, {**_RUN, "exit": 1, "evidence": _RUN["evidence"][:-1] + "b"}]}


def _packet_gate(ctx, monkeypatch, exhibit, probe=None):
    """The gate's packet for one tool-less seat whose input limit is ``cap[0]`` (the estimator counts characters):
    ``(cap, build, renderings)``. ``build()`` prepares the wave (never ``fixed_overflow``) and returns its prompt;
    ``renderings`` lists ``(goal_section, prompt)`` of every packet the real ladder assembles, in order."""
    import copy

    from ouroboros.review_records import ReviewRouteKind
    from ouroboros.tools import review, review_admission

    ctx._preflight_execution = copy.deepcopy(exhibit)
    cap, renderings, assemble = [10**9], [], review_admission.assemble_packet_prompt

    def recorded(**parts):  # the real assembler, its goal and prompt kept
        packet = assemble(**parts)
        renderings.append((parts["goal_section"], packet[0]))
        return packet
    monkeypatch.setattr(review_admission, "assemble_packet_prompt", recorded)
    monkeypatch.setattr(review_admission, "density_probe_before_size_refusal",
                        probe or (lambda *a, **kw: pytest.fail("no probe")))
    monkeypatch.setattr(review, "_preflight_check", lambda *a: None)
    monkeypatch.setattr(review, "_load_checklist_section", lambda *_a, **_k: "CHECKLIST_MARKER")
    monkeypatch.setattr("ouroboros.reviewer_slot_config.commit_triad_delivery", lambda: {
        "models": ["fixture"], "routes": [ReviewRouteKind.API_CHAT], "slot_ids": ["triad-one"],
        "session_profiles": [""], "subagent_ids": [""], "use_local": [False]})
    monkeypatch.setattr(review, "reviewer_context_window", lambda *a, **kw: 1000000)
    monkeypatch.setattr(review, "calibrated_input_token_limit", lambda *a, **kw: cap[0])
    monkeypatch.setattr(review, "estimate_tokens", len)

    def build():
        prepared, early, exited = review._prepare_unified_review(ctx, "candidate", goal="INTENT_MARKER")
        assert not exited and early is None, early
        assert ctx._preflight_execution == exhibit  # what the wave's record freezes keeps every run whole
        return prepared["prompt"]
    return cap, build, renderings


def test_a_packet_that_cannot_hold_the_recorded_runs_counts_them_and_cuts_nothing_else(evidence_context, monkeypatch):
    """A packet seat whose limit the tests exhibit's full form overflows gets its compact form at the ladder's first
    step, with nothing else cut; one that holds the full form gets it whole. The frozen exhibit keeps every run. The
    pure brief builder takes the same step."""
    from ouroboros.preflight_receipts import execution_section
    from ouroboros.tools import review_admission
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject

    ctx = evidence_context
    (ctx.repo_dir / "README.md").write_text("MANDATORY_SNAPSHOT\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=ctx.repo_dir, check=True)
    exhibit = _TWO_RUNS
    cap, build, _renderings = _packet_gate(ctx, monkeypatch, exhibit)

    full = build()
    whole, counted = execution_section(exhibit), execution_section(exhibit, compact=True)
    assert whole in full and counted not in full and "FIT NOTE: the scripts" not in full
    expected = full.replace(whole, counted)
    cap[0] = len(expected) + 1
    assert len(full) > cap[0]
    fitted = build()
    assert fitted == expected  # only the exhibit changed: snapshots, governance and diff as they were
    assert "MANDATORY_SNAPSHOT" in fitted and "Full post-change snapshots were omitted" not in fitted
    assert "2 on this candidate's bytes (1 exited 0; 1 with a known non-zero exit" in fitted
    cap[0] = len(full)
    assert build() == full

    frozen = freeze_subject(ctx, ReviewSubjectSpec("system_repo", str(ctx.repo_dir), "index", surface="commit_gate",
                                                   governance_root=str(ctx.repo_dir), layer="body"))
    seat, fitted_prompts = {"slot_id": "packet", "model": "fixture", "route": "api_chat", "retrieves": False}, []
    fit = review_admission.fit_triad_prompt

    def recorded(*args, **kwargs):  # the ladder's own answer, kept to compare the packet it settled on
        fitted_prompts.append(fit(*args, **kwargs))
        return fitted_prompts[-1]
    monkeypatch.setattr(review_admission, "fit_triad_prompt", recorded)

    def brief():
        review_admission.build_two_part_brief(frozen, seat, drive_root=ctx.drive_root, goal="INTENT_MARKER",
                                              preflight_execution=exhibit)
        prompt, _prefix, refusal = fitted_prompts[-1]
        assert not refusal, refusal
        return prompt
    cap[0] = 10**9
    full = brief()
    assert whole in full
    cap[0] = len(full) - len(whole) + len(counted) + 1
    assert brief() == full.replace(whole, counted) and "Full post-change snapshots were omitted" not in full


def test_the_exhibit_is_counted_before_the_excerpt_and_the_words_to_the_owner_are_cut(evidence_context, monkeypatch):
    """The ladder's first step counts a tests exhibit the packet cannot hold whole, before anything is cut: a packet
    over its seat's limit by the exhibit's full form alone keeps the selected evidence excerpt (which a tool-less seat
    cannot open anywhere else) and the words to the owner whole; where even the counted exhibit does not fit, the
    optional-evidence step follows, the exhibit still counted (astra c5 B2)."""
    from ouroboros.preflight_receipts import execution_section
    from ouroboros.review_words import words_for_diff

    ctx = evidence_context
    (ctx.repo_dir / "README.md").write_text("MANDATORY_SNAPSHOT\n", encoding="utf-8")
    (ctx.repo_dir / "notice.py").write_text('NOTICE = "Your backup finished and every file is safe."\n',
                                            encoding="utf-8")
    subprocess.run(["git", "add", "README.md", "notice.py"], cwd=ctx.repo_dir, check=True)
    model_response(ctx, "before", "Before")
    tool_response(ctx, "one", "before")
    model_response(ctx, "after", "OPTIONAL_IMAGE_EXCERPT\n" * 400)
    ctx._commit_review_evidence = evidence = capture_commit_review_evidence(ctx)
    cap, build, _renderings = _packet_gate(ctx, monkeypatch, _TWO_RUNS)
    full = build()
    whole, counted = execution_section(_TWO_RUNS), execution_section(_TWO_RUNS, compact=True)
    excerpt, short = (commit_review_evidence_section(evidence, delivery="packet", compact=compact)
                      for compact in (False, True))
    staged = subprocess.run(["git", "diff", "--cached"], cwd=ctx.repo_dir, check=True, capture_output=True, text=True)
    words = words_for_diff(ctx.repo_dir, staged.stdout)
    assert words.changes and all(part in full for part in (whole, excerpt, words.render(10**9)))

    expected = full.replace(whole, counted)  # over the limit by the exhibit's full form alone
    cap[0] = len(expected) + 1
    assert len(full) > cap[0] and build() == expected  # the excerpt and the words whole: only the runs are counted
    expected = expected.replace(excerpt, short).replace(words.render(10**9), words.omission())
    cap[0] = len(expected) + 1  # the counted exhibit alone no longer saves the packet
    assert len(full.replace(whole, counted)) > cap[0]
    fitted = build()
    assert fitted == expected and counted in fitted and "OPTIONAL_IMAGE_EXCERPT" not in fitted


def test_an_exhibit_whose_count_is_no_shorter_stays_whole_and_its_packet_is_prepared(evidence_context, monkeypatch):
    """An exhibit whose compact form is not the shorter one (its only run, on earlier bytes, is one counted line in
    both forms, and the author's worded request stays in both) takes no exhibit step: the packet carries it whole, and
    at the window where it fits only whole beside the omitted snapshots the wave is prepared (astra c5 B1)."""
    from ouroboros.preflight_receipts import execution_section

    ctx = evidence_context
    (ctx.repo_dir / "README.md").write_text("".join(f"line {n}\n" for n in range(600)), encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=ctx.repo_dir, check=True)
    earlier = {**_SKIPPED, "author_request": {**_SKIPPED["author_request"],
                                              "test_reason": "ran the focused check before the last edit"},
               "observed": [{"source": "host_test_runs", "outcome": "counted", "runs": 1, "nonzero_exit": 0,
                             "no_exit": 0, "unrelated": 0, "unreadable": 0}]}
    whole, counted = execution_section(earlier), execution_section(earlier, compact=True)
    assert len(counted) > len(whole)
    cap, build, renderings = _packet_gate(ctx, monkeypatch, earlier, probe=lambda *a, **kw: "no_sample")
    full = build()
    cap[0] = len(full) - 1  # over the limit: the ladder cuts, and the snapshots go
    fitted = build()
    assert whole in fitted and "Full post-change snapshots were omitted" in fitted
    assert not any(counted in goal for goal, _prompt in renderings)  # no rendering ever took the longer count
    cap[0] = len(fitted)  # the packet fits exactly: the count, 76 characters longer, would not
    assert build() == fitted


@pytest.mark.parametrize(("entry", "step"), [("gate", "fallback"), ("gate", "reset"), ("brief", "fallback")])
def test_a_fallback_or_a_reset_brings_the_whole_exhibit_back(evidence_context, monkeypatch, entry, step):
    """The ladder's fallback (the older governance selection, in both packet builders) and its reset (a measured
    window restarts the gate's ladder from the whole reading) undo the exhibit's count with the rest: the next
    rendering assembles the exhibit whole, and the packet settled on sends it whole where it fits (opus c5 H2)."""
    from ouroboros.preflight_receipts import execution_section
    from ouroboros.tools import review, review_admission
    from ouroboros.tools.governance_context import GovernanceContext
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject

    ctx = evidence_context
    (ctx.repo_dir / "README.md").write_text("MANDATORY_SNAPSHOT\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=ctx.repo_dir, check=True)
    big, small = "Selected fixture governance.\n" + "x" * 10_000, "Fallback fixture governance."
    if step == "fallback":  # a selection that fits no window, and the older one the ladder falls back to
        monkeypatch.setattr(review, "_triad_governance_context", lambda *a, **k: GovernanceContext(
            selected_inline=big, fallback=GovernanceContext(selected_inline=small)))

    def probe(*_a, **_k):  # a reset follows a measured window, here one that holds the whole reading
        if step == "reset":
            cap[0] = 10**9
            return "measured"
        return "no_sample"
    cap, build, renderings = _packet_gate(ctx, monkeypatch, _TWO_RUNS, probe=probe)
    if entry == "brief":
        frozen = freeze_subject(ctx, ReviewSubjectSpec("system_repo", str(ctx.repo_dir), "index", surface="commit_gate",
                                                       governance_root=str(ctx.repo_dir), layer="body"))
        seat = {"slot_id": "packet", "model": "fixture", "route": "api_chat", "retrieves": False}

        def build():  # the packet its ladder settled on is the last rendering (a refusal raises)
            review_admission.build_two_part_brief(frozen, seat, drive_root=ctx.drive_root, goal="INTENT_MARKER",
                                                  preflight_execution=_TWO_RUNS)
            return renderings[-1][1]
    whole, counted = execution_section(_TWO_RUNS), execution_section(_TWO_RUNS, compact=True)
    full = build()
    sent = full.replace(big, small) if step == "fallback" else full  # where the step leads: the exhibit whole
    cap[0] = len(sent) if step == "fallback" else len(full.replace(whole, counted)) - 1
    renderings.clear()
    assert build() == sent and whole in sent
    goals = [goal for goal, _prompt in renderings]
    assert whole in goals[0] and any(counted in goal for goal in goals) and whole in goals[-1]


def test_selected_visual_source_adds_no_mask_of_its_own(evidence_context):
    """The selected trace rows reach reviewers as the trace holds them (owner, 2026-10-29);
    a response stored masked in observability stays as stored — never claimed restored."""
    ctx = evidence_context
    keyed = 'OPENAI_API_KEY=sk-' + 'b' * 40 + ' in {"token": "abcd1234"}'
    model_response(ctx, "before", "Inspect the screenshot")
    tool_response(ctx, "image", "before", tool="vlm_query", result=keyed,
                  args={"path": "/tmp/view.png", "prompt": "read token=abcd1234 from the form"})
    model_response(ctx, "after", "The page shows " + keyed)
    source = capture_commit_review_evidence(ctx)
    exact = read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, source["source_ref"]).decode()
    [row] = [json.loads(block) for block in exact.split("\n\n")[2:]]
    assert row["result"] == keyed
    assert row["args"]["prompt"] == "read token=abcd1234 from the form"
    # The response comes from its observability record, written under that store's own
    # redaction: the view carries those stored bytes, neither re-masked nor restored.
    from ouroboros.observability import redact_projection
    assert row["following_visible_text"] == redact_projection("The page shows " + keyed).value


@pytest.mark.parametrize("catalog", ["free", "held"])
def test_a_packed_task_reads_its_selected_sources_from_its_own_packs(evidence_context, catalog):
    """A task's selected sources may lie only in its own evidence pack (a task resumed after packing). Their reads
    name the task, so its own sidecars answer them whether or not the shared packs catalog can: the exhibit stays
    complete, a partial result still recovers from its call's projection, and no read waits for the catalog."""
    import threading

    from ouroboros import artifacts, evidence_packs, store
    from tests import _legacy_packs as legacy

    ctx = evidence_context
    full = "Full observed result\n" + "x" * 20000 + "\nDECISIVE_END"
    model_response(ctx, "before", "Inspect the screen")
    call = tool_response(ctx, "visual", "before", result=full)
    _, primary_ref, issue = artifacts.persist_exact_text_source(ctx.drive_root, ctx.task_id, source_id="visual", text=full)
    assert not issue
    call.update(result=full[:100], result_partial=True, result_source_ref=primary_ref)
    (artifacts.task_artifact_dir_path(ctx.drive_root, ctx.task_id) / primary_ref["path"]).unlink()
    model_response(ctx, "after", "Recorded visible assessment")
    members = legacy.task_members(ctx.drive_root, ctx.task_id)
    pack, sidecar = legacy.write_pack(ctx.drive_root, ctx.task_id, 1, members)
    legacy.index(ctx.drive_root, pack, sidecar)
    for member in members:
        member["loose"][0].unlink()  # the copy the old writer read: the gzip, else the placement
    assert not any((ctx.drive_root / "observability" / "blobs").glob("*.gz"))
    held, release = threading.Event(), threading.Event()

    def hold():
        with store.name_lock(ctx.drive_root, evidence_packs.INDEX_LOCK_NAME, timeout_sec=5):
            held.set()
            release.wait(600)

    holder = threading.Thread(target=hold, name="packer-holds-index")
    if catalog == "held":
        holder.start()
        assert held.wait(5)
    try:
        with store.acquisition_budget(0):
            packet = capture_commit_review_evidence(ctx)
    finally:
        release.set()
        if catalog == "held":
            holder.join(10)
    raw = read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, packet["source_ref"]).decode("utf-8")
    selected = json.loads(raw.split("\n\n", 2)[2])
    assert packet["source_complete"] is True and packet["gap_count"] == 0, raw
    assert selected["result_complete"] is True and selected["result"] == full
    assert selected["following_visible_text"] == "Recorded visible assessment"


# --- The author's frames (review_frames): frozen once with the subject, delivered by each seat's own road. ---

def _png(color, size=(6, 4)):
    import io
    from PIL import Image

    raw = io.BytesIO()
    Image.new("RGB", size, color).save(raw, format="PNG")
    return raw.getvalue()


def _frames_manifest(folder, frames=None, not_taken=None, **extra):
    """A manifest beside its frames: ``frames`` maps a file name to its bytes (``None``: named, never written)."""
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, (name, raw) in enumerate((frames if frames is not None else {"after.png": _png("red")}).items()):
        if raw is not None:
            (folder / name).write_bytes(raw)
        rows.append({"id": f"f{index + 1}", "path": name, "screen": "Settings", "state": "loaded",
                     "size": "390x844 portrait", "theme": "dark", "engine": "Chromium", "surface": "plain browser",
                     "phase": "after", "caption": "the row opens in place", **extra.get(name, {})})
    document = {"frames": rows, "not_taken": not_taken if not_taken is not None else [
        {"what": "WebKit", "reason": "no WebKit engine on this install"}]}
    (folder / "frames.json").write_text(json.dumps(document), encoding="utf-8")
    return folder / "frames.json"


def _frozen(ctx, manifest):
    from ouroboros.review_frames import freeze_frames_manifest
    return freeze_frames_manifest(manifest, data_root=ctx.budget_drive_root, task_id=ctx.task_id)


def test_authored_frames_are_frozen_once_and_a_later_edit_changes_nothing_sent(evidence_context, tmp_path):
    ctx, original = evidence_context, _png("red")
    manifest = _frames_manifest(tmp_path / "shots", {"after.png": original})
    exhibit = _frozen(ctx, manifest)
    frame = exhibit["frames"][0]
    assert frame["status"] == "frozen" and frame["sha256"] == hashlib.sha256(original).hexdigest()
    assert frame["media_type"] == "image/png" and frame["bytes"] == len(original)
    assert {key: frame[key] for key in ("screen", "size", "theme", "engine", "surface", "phase")} == {
        "screen": "Settings", "size": "390x844 portrait", "theme": "dark", "engine": "Chromium",
        "surface": "plain browser", "phase": "after"}
    assert exhibit["not_taken"] == [{"what": "WebKit", "reason": "no WebKit engine on this install"}]
    assert str(tmp_path / "shots") not in json.dumps(exhibit)  # labels, digests and store refs; never the author's paths
    (tmp_path / "shots" / "after.png").write_bytes(_png("blue"))  # the author edits the file after the freeze
    assert read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, frame["ref"]) == original
    assert _frozen(ctx, manifest)["manifest_sha256"] != exhibit["manifest_sha256"]  # a new call freezes the new bytes


@pytest.mark.parametrize("problem", ["missing", "not_an_image", "digest", "outside", "link"])
def test_a_frame_that_cannot_be_frozen_stays_a_named_unavailable_frame(evidence_context, tmp_path, problem):
    ctx = evidence_context
    frames, extra = {"good.png": _png("green"), "bad.png": _png("red")}, {}
    if problem == "missing":
        frames["bad.png"] = None
    elif problem == "not_an_image":
        frames["bad.png"] = b"plain text, despite the suffix"
    elif problem == "digest":
        extra = {"bad.png": {"sha256": "0" * 64}}
    elif problem == "outside":
        (tmp_path / "elsewhere.png").write_bytes(_png("red"))
        frames.pop("bad.png")
        frames["../elsewhere.png"] = None
    elif problem == "link":
        (tmp_path / "elsewhere.png").write_bytes(_png("red"))
        frames["bad.png"] = None
        (tmp_path / "shots").mkdir()
        (tmp_path / "shots" / "bad.png").symlink_to(tmp_path / "elsewhere.png")
    exhibit = _frozen(ctx, _frames_manifest(tmp_path / "shots", frames, **extra))
    good, bad = exhibit["frames"]
    assert good["status"] == "frozen" and bad["status"] == "unavailable" and bad["reason"]
    assert "ref" not in bad  # nothing of an unavailable frame is stored or sent


@pytest.mark.parametrize("document", [
    {"frames": [{"id": "x"}]},  # no path
    {"frames": [{"path": "a.png", "phase": "during"}]},
    {"frames": [], "not_taken": [{"what": "WebKit"}]},  # no reason
    {"frames": [{"path": "a.png", "id": "x"}, {"path": "b.png", "id": "x"}]},
    {"pictures": []},
])
def test_a_malformed_manifest_is_refused_before_anything_is_frozen(evidence_context, tmp_path, document):
    from ouroboros.review_frames import freeze_frames_manifest

    (tmp_path / "frames.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError, match="frames manifest"):
        freeze_frames_manifest(tmp_path / "frames.json", data_root=evidence_context.budget_drive_root,
                               task_id=evidence_context.task_id)
    assert not (pathlib.Path(evidence_context.budget_drive_root) / "task_results").exists()
    assert freeze_frames_manifest("", data_root=evidence_context.budget_drive_root, task_id="t") == {}


def test_a_manifest_of_the_wrong_shape_is_refused_and_one_that_names_nothing_is_no_exhibit(
        evidence_context, tmp_path, monkeypatch):
    """Only a MISSING ``frames``/``not_taken`` is empty: a present one of another type, a key no row knows and a
    file past the image path's read bound are refused before anything is staged; no frame and no gap is no exhibit."""
    from ouroboros.review_frames import freeze_frames_manifest
    from ouroboros.tools import vision

    ctx, manifest = evidence_context, tmp_path / "frames.json"

    def freeze(document):
        manifest.write_text(document if isinstance(document, str) else json.dumps(document), encoding="utf-8")
        return freeze_frames_manifest(manifest, data_root=ctx.budget_drive_root, task_id=ctx.task_id)
    gap = {"what": "WebKit", "reason": "no WebKit engine on this install"}
    for wrong in ({"frames": False}, {"frames": None}, {"not_taken": {}}, {"not_taken": ""},
                  {"frames": [{"path": "a.png", "screens": "Settings"}]}, {"not_taken": [{**gap, "whats": "WebKit"}]}):
        with pytest.raises(ValueError, match="frames manifest"):
            freeze(wrong)
    monkeypatch.setattr(vision, "_VLM_MAX_FILE_BYTES", 4096)  # the read bound the image path already has
    with pytest.raises(ValueError, match="frames manifest .* larger than 4096 bytes"):
        freeze(json.dumps({"not_taken": [gap]}) + " " * 4096)
    assert not (pathlib.Path(ctx.budget_drive_root) / "task_results").exists()
    assert freeze({}) == {} and freeze({"frames": [], "not_taken": []}) == {}  # nothing named: no digest, no exhibit
    gaps_only = freeze({"not_taken": [gap]})  # a missing ``frames`` is an empty list, and the gap still travels
    assert gaps_only["frames"] == [] and gaps_only["not_taken"] == [gap] and gaps_only["manifest_sha256"]


def test_a_damaged_image_costs_its_own_frame_and_a_missing_decoder_is_not_damage(evidence_context, tmp_path, monkeypatch):
    import sys

    ctx, good = evidence_context, _png("green")
    whole = _png("red", size=(64, 64))
    damaged = whole[:len(whole) - 24]  # an interrupted write: the signature and header stand, the body is cut
    exhibit = _frozen(ctx, _frames_manifest(tmp_path / "shots", {"good.png": good, "cut.png": damaged}))
    kept, cut = exhibit["frames"]
    assert kept["status"] == "frozen" and kept["sha256"] == hashlib.sha256(good).hexdigest()
    assert read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, kept["ref"]) == good  # the original bytes
    assert cut["status"] == "unavailable" and "damaged" in cut["reason"] and "ref" not in cut
    # Without a decoder nothing is known to be damaged: the same bytes stay a usable frame, as for view_image.
    monkeypatch.setitem(sys.modules, "PIL", None)
    undecoded = _frozen(ctx, _frames_manifest(tmp_path / "shots", {"good.png": good, "cut.png": damaged}))
    assert [frame["status"] for frame in undecoded["frames"]] == ["frozen", "frozen"]
    assert undecoded["frames"][1]["sha256"] == hashlib.sha256(damaged).hexdigest()


def test_a_read_that_fails_after_the_checks_costs_its_frame_and_names_no_author_path(evidence_context, tmp_path, monkeypatch):
    from ouroboros.review_frames import frames_section

    ctx = evidence_context
    manifest = _frames_manifest(tmp_path / "shots", {"good.png": _png("green"), "bad.png": _png("red")})
    real_open = pathlib.Path.open

    def unreadable(self, *args, **kwargs):  # the file is there for ``is_file`` and refuses the read itself
        if self.name == "bad.png":
            raise PermissionError(13, "Permission denied", str(self))
        return real_open(self, *args, **kwargs)
    monkeypatch.setattr(pathlib.Path, "open", unreadable)
    exhibit = _frozen(ctx, manifest)
    good, bad = exhibit["frames"]
    assert good["status"] == "frozen" and bad["status"] == "unavailable" and "PermissionError" in bad["reason"]
    told = json.dumps(exhibit) + "".join(frames_section(exhibit, delivery=d) for d in ("packet", "native", "session"))
    assert str(tmp_path / "shots") not in told and "bad.png" not in told  # a category; the frame's id says which
    assert "frame f2" in frames_section(exhibit, delivery="packet")


def test_the_manifest_digest_follows_pixels_and_words_not_the_files_location(evidence_context, tmp_path):
    ctx = evidence_context
    base = _frozen(ctx, _frames_manifest(tmp_path / "one", {"a.png": _png("red")}))
    assert _frozen(ctx, _frames_manifest(tmp_path / "two", {"a.png": _png("red")}))["manifest_sha256"] == base["manifest_sha256"]
    recaptioned = _frozen(ctx, _frames_manifest(tmp_path / "three", {"a.png": _png("red")}, **{"a.png": {"caption": "other"}}))
    repainted = _frozen(ctx, _frames_manifest(tmp_path / "four", {"a.png": _png("blue")}))
    assert len({base["manifest_sha256"], recaptioned["manifest_sha256"], repainted["manifest_sha256"]}) == 3


def test_the_round_identity_changes_with_the_frames_and_never_without_them(evidence_context, tmp_path):
    from ouroboros.review_frames import frames_digest
    from ouroboros.review_ledger import round_sha_of
    from ouroboros.tools.parallel_review import _commit_review_retry_key

    fields = {"rebuttal_sha": "r", "questions": ["q"], "goal": "g", "scope": "s", "base": "b", "head": "h"}
    historical = hashlib.sha256(json.dumps(fields, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    plain = round_sha_of(rebuttal_sha="r", questions=["q"], goal="g", scope="s", base="b", head="h")
    assert plain == historical == round_sha_of(rebuttal_sha="r", questions=["q"], goal="g", scope="s", base="b",
                                               head="h", frames="")
    exhibit = _frozen(evidence_context, _frames_manifest(tmp_path / "shots"))
    framed = round_sha_of(rebuttal_sha="r", questions=["q"], goal="g", scope="s", base="b", head="h",
                          frames=frames_digest(exhibit))
    assert framed != plain
    ctx = evidence_context

    def key(frames):
        ctx._commit_review_frames = frames
        return _commit_review_retry_key(ctx, "msg", goal="g", scope="s", review_rebuttal="", binding_fingerprint="fp")
    assert key({}) == key(None) and key(exhibit) != key({})
    assert key(dict(exhibit)) == key(exhibit)  # a retry with untouched frames is the same round


def test_a_framed_rounds_identity_covers_the_words_the_host_writes_around_the_frames(evidence_context, tmp_path, monkeypatch):
    from ouroboros import review_frames
    from ouroboros.review_ledger import round_sha_of
    from ouroboros.tools.commit_gate import commit_review_contract_fingerprint

    exhibit = _frozen(evidence_context, _frames_manifest(tmp_path / "shots"))
    fields = {"rebuttal_sha": "r", "goal": "g", "base": "b", "head": "h"}
    digest, section = review_frames.frames_digest(exhibit), review_frames.frames_section(exhibit, delivery="native")
    plain, contract = round_sha_of(**fields), commit_review_contract_fingerprint()
    assert digest and digest != exhibit["manifest_sha256"]
    monkeypatch.setitem(review_frames.WORDING, "native", "read it with view_image(path=\"{path}\") before you answer")
    assert review_frames.frames_section(exhibit, delivery="native") != section  # the instruction a seat reads changed
    assert review_frames.frames_digest(exhibit) != digest  # ... so an answer given under the old one is not this round's
    assert round_sha_of(**fields, frames=review_frames.frames_digest(exhibit)) != round_sha_of(**fields, frames=digest)
    # A request without frames has no such part: its round and the review contract are what they were.
    assert review_frames.frames_digest({}) == review_frames.frames_digest(None) == ""
    assert round_sha_of(**fields, frames=review_frames.frames_digest({})) == plain
    assert commit_review_contract_fingerprint() == contract


def test_a_manifest_of_gaps_alone_opens_no_data_root_for_a_tool_round_seat(evidence_context, tmp_path, monkeypatch):
    from ouroboros.tools.review_multi_model import _query_model
    import ouroboros.review_substrate as substrate

    ctx, captured = evidence_context, []
    monkeypatch.setattr(substrate, "run_review_request", lambda request, **kw: captured.append(request) or SimpleNamespace(
        actors=[{"status": "ok", "raw_text": "[]"}]))

    def send(authored):
        asyncio.run(_query_model(None, "model", [{"role": "user", "content": "packet"}], asyncio.Semaphore(1), ctx,
                                 session_task="Review", session_root=str(ctx.repo_dir), native_retrieval=True,
                                 subagent_id="native", use_local=False, authored_frames=authored))
        return captured.pop()
    gaps = send(_frozen(ctx, _frames_manifest(tmp_path / "gaps", {}, not_taken=[{"what": "WebKit", "reason": "none here"}])))
    assert "none here" in gaps.session_task and "native_data_root" not in gaps.policy  # a gap is a sentence
    framed = send(_frozen(ctx, _frames_manifest(tmp_path / "shots")))
    assert framed.policy["native_data_root"] == ctx.budget_drive_root  # a stored frame is a file to open


@pytest.mark.parametrize("trace", [True, False])
@pytest.mark.parametrize("delivery", ["packet", "native", "session"])
def test_each_seat_receives_the_authors_frames_by_its_own_road(evidence_context, tmp_path, monkeypatch, delivery, trace):
    from ouroboros.review_frames import FRAMES_KEY, materialize_frames_session_view
    from ouroboros.review_records import ReviewRouteKind
    from ouroboros.tools.review_multi_model import _query_model
    import ouroboros.review_substrate as substrate

    ctx, raw = evidence_context, _png("red")
    evidence = {}
    if trace:
        model_response(ctx, "before", "Before")
        tool_response(ctx, "one", "before")
        model_response(ctx, "after", "Assessment")
        evidence = capture_commit_review_evidence(ctx)
    frames = _frozen(ctx, _frames_manifest(tmp_path / "shots", {"after.png": raw}))
    if delivery == "session":
        frames = materialize_frames_session_view(frames, ctx.repo_dir)
    captured = []
    monkeypatch.setattr(substrate, "run_review_request", lambda request, **kw: captured.append(request) or SimpleNamespace(
        actors=[{"status": "ok", "raw_text": "[]"}]))
    route = ReviewRouteKind.AGENT_SESSION if delivery == "session" else ReviewRouteKind.API_CHAT
    messages = [{"role": "user", "content": "packet"}]

    def send(authored):
        asyncio.run(_query_model(None, "model", messages, asyncio.Semaphore(1), ctx, route=route, session_task="Review",
                                 session_root=str(ctx.repo_dir), task_evidence=evidence, native_retrieval=delivery == "native",
                                 subagent_id="native" if delivery == "native" else "", use_local=False,
                                 **({"authored_frames": authored} if authored is not None else {})))
        return captured.pop()
    without, request = send(None), send(frames)
    # A request without frames is today's request; the frames add only their own key and section.
    assert FRAMES_KEY not in without.evidence and send({}).session_task == without.session_task
    assert request.evidence[FRAMES_KEY] == frames
    assert {k: v for k, v in request.evidence.items() if k != FRAMES_KEY} == without.evidence
    digest = frames["frames"][0]["sha256"]
    if delivery == "packet":
        assert request.messages == messages == without.messages and request.session_task == ""
        return
    assert request.session_task.startswith(without.session_task) and digest in request.session_task
    assert "no WebKit engine on this install" in request.session_task  # "not taken" reaches every seat
    if delivery == "native":
        path = request.session_task.split('view_image(path="', 1)[1].split('"', 1)[0]
        assert hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest() == digest
        assert request.policy["native_data_root"] == ctx.budget_drive_root
    else:
        relative = frames["session_views"][0]["relative"]
        assert relative in request.session_task and not relative.startswith("/")
        assert hashlib.sha256((ctx.repo_dir / relative).read_bytes()).hexdigest() == digest
        assert "native_data_root" not in request.policy


def test_real_packet_assembly_carries_the_frames_section_and_nothing_else_changes(evidence_context, tmp_path, monkeypatch):
    from ouroboros.review_frames import frames_section
    from ouroboros.review_records import ReviewRouteKind
    from ouroboros.tools import review

    ctx = evidence_context
    monkeypatch.setattr(review, "_gate_governance_root", lambda _ctx: ctx.repo_dir)
    assert not (ctx.repo_dir / "docs/DESIGN.md").exists()
    (ctx.repo_dir / "README.md").write_text("SNAPSHOT\n")
    subprocess.run(["git", "add", "README.md"], cwd=ctx.repo_dir, check=True)
    monkeypatch.setattr(review, "_preflight_check", lambda *a: None)
    monkeypatch.setattr(review, "_load_checklist_section", lambda *_a, **_k: "CHECKLIST_MARKER")
    monkeypatch.setattr("ouroboros.reviewer_slot_config.commit_triad_delivery", lambda: {
        "models": ["fixture"], "routes": [ReviewRouteKind.API_CHAT], "slot_ids": ["triad-one"],
        "session_profiles": [""], "subagent_ids": [""], "use_local": [False]})
    monkeypatch.setattr(review, "reviewer_context_window", lambda *a, **kw: 1000000)
    monkeypatch.setattr(review, "calibrated_input_token_limit", lambda *a, **kw: 10**9)
    monkeypatch.setattr(review, "estimate_tokens", len)

    def build(frames):
        ctx._commit_review_frames = frames
        prepared, early, exited = review._prepare_unified_review(ctx, "candidate", goal="INTENT_MARKER")
        assert not exited and early is None
        return prepared
    plain = build({})
    frames = _frozen(ctx, _frames_manifest(tmp_path / "shots"))
    framed = build(frames)
    section = frames_section(frames, delivery="packet")
    assert "Frames the author attached" not in plain["prompt"] and plain["authored_frames"] == {}
    gap = "\n`docs/DESIGN.md#How to build a screen` is unavailable; leave judgments requiring it open."
    assert section in framed["prompt"] and gap not in plain["prompt"] and framed["prompt"].count(gap) == 1
    assert framed["prompt"].replace(section, "", 1).replace(gap, "", 1) == plain["prompt"]
    assert "base64" not in framed["prompt"] and frames["frames"][0]["sha256"] in framed["prompt"]
    assert framed["authored_frames"] == frames


def test_a_wave_its_packet_seats_cannot_take_lets_go_of_the_frame_copies_it_made(evidence_context, tmp_path, monkeypatch):
    """The preparation makes the session seat's copies before the packet is fitted. When that fit ends the wave with
    nothing sent, the copies go with it; a wave that goes on to its seats keeps them for the seats to read."""
    from ouroboros.review_frames import release_frames_session_view
    from ouroboros.review_records import ReviewRouteKind
    from ouroboros.tools import review, review_admission

    ctx = evidence_context
    (ctx.repo_dir / "README.md").write_text("SNAPSHOT\n")
    subprocess.run(["git", "add", "README.md"], cwd=ctx.repo_dir, check=True)
    monkeypatch.setattr(review, "_preflight_check", lambda *a: None)
    monkeypatch.setattr(review, "_load_checklist_section", lambda *_a, **_k: "CHECKLIST_MARKER")
    monkeypatch.setattr("ouroboros.reviewer_slot_config.commit_triad_delivery", lambda: {
        "models": ["fixture", "harness=model"], "routes": [ReviewRouteKind.API_CHAT, ReviewRouteKind.AGENT_SESSION],
        "slot_ids": ["triad-one", "triad-two"], "session_profiles": ["", ""], "subagent_ids": ["", ""],
        "use_local": [False, False]})
    monkeypatch.setattr(review_admission, "prepare_retrieving_seats", lambda ctx, row_plan, *a, **k: (row_plan, [], {}, None))
    frames = _frozen(ctx, _frames_manifest(tmp_path / "shots"))

    def prepare(fit_error):
        monkeypatch.setattr(review, "_fit_triad_prompt", lambda *a, **k: ("PACKET", 0, fit_error))
        ctx._commit_review_frames = dict(frames)
        prepared, _early, exited = review._prepare_unified_review(ctx, "candidate", goal="INTENT_MARKER")
        [view] = ctx._commit_review_frames["session_views"]
        return prepared, exited, pathlib.Path(view["session_path"])
    prepared, exited, copy = prepare("")
    assert not exited and prepared["authored_frames"]["session_views"] and copy.is_file()
    release_frames_session_view(prepared["authored_frames"])  # that wave's own settlement
    prepared, exited, copy = prepare("⚠️ REVIEW_BLOCKED: the packet cannot be reduced to this seat's window")
    assert exited and prepared is None and ctx._last_review_block_reason == "fixed_overflow"
    assert not copy.exists()


def test_two_reviews_hold_their_own_frame_copies_and_settling_one_leaves_the_other_readable(evidence_context, tmp_path):
    from ouroboros.review_frames import materialize_frames_session_view, release_frames_session_view

    ctx, raw = evidence_context, _png("red")
    frames = _frozen(ctx, _frames_manifest(tmp_path / "shots", {"after.png": raw}))
    first, second = (materialize_frames_session_view(frames, ctx.repo_dir) for _ in range(2))
    path = pathlib.Path(first["session_views"][0]["session_path"])
    assert path == pathlib.Path(second["session_views"][0]["session_path"])
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ctx.repo_dir,
                            check=True, capture_output=True, text=True)
    assert ".review-drive" not in status.stdout
    release_frames_session_view(first)
    assert path.read_bytes() == raw  # the other review still reads it
    release_frames_session_view(second)
    assert not path.exists()
    assert read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, frames["frames"][0]["ref"]) == raw


def test_the_first_framed_review_of_any_project_gets_its_project_copies(evidence_context, tmp_path):
    """A project that ignores nothing of ours and an ordinary non-Git folder: the view's own ignore file comes first
    (the history copies' setup), so the session reads the bytes and the project's status stays clean; a linked
    ``.review-drive`` is never written through."""
    from ouroboros.review_frames import frames_section, materialize_frames_session_view

    ctx, raw = evidence_context, _png("red")
    frames = _frozen(ctx, _frames_manifest(tmp_path / "shots", {"after.png": raw}))
    fresh, plain = tmp_path / "fresh", tmp_path / "plain"
    subprocess.run(["git", "init", "-q", str(fresh)], check=True)  # no ignore rule anywhere
    plain.mkdir()
    for project in (fresh, plain):
        viewed = materialize_frames_session_view(frames, project)
        [view] = viewed["session_views"]
        assert (project / view["relative"]).read_bytes() == raw
        assert f"project file {view['relative']}" in frames_section(viewed, delivery="session")
    status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=fresh, check=True,
                            capture_output=True, text=True)
    assert status.stdout == ""
    linked, elsewhere = tmp_path / "linked", tmp_path / "elsewhere"
    linked.mkdir()
    elsewhere.mkdir()
    (linked / ".review-drive").symlink_to(elsewhere, target_is_directory=True)
    refused = materialize_frames_session_view(frames, linked)
    assert refused["session_views"] == [] and not list(elsewhere.iterdir())
    assert "no project copy could be made" in frames_section(refused, delivery="session")


def test_a_review_prepared_again_keeps_its_one_holder_mark(evidence_context, tmp_path):
    from ouroboros.review_frames import materialize_frames_session_view, release_frames_session_view

    ctx = evidence_context
    frames = _frozen(ctx, _frames_manifest(tmp_path / "shots"))
    first = materialize_frames_session_view(frames, ctx.repo_dir)
    again = materialize_frames_session_view(first, ctx.repo_dir)  # a rejoin prepares its recorded exhibit again
    path = pathlib.Path(again["session_views"][0]["session_path"])
    assert [mark.name for mark in pathlib.Path(f"{path}.holders").iterdir()] == [first["session_views"][0]["holder"]]
    release_frames_session_view(again)  # its one mark goes, and the copy with it: no earlier mark is left to hold it
    assert not path.exists()
    other = materialize_frames_session_view(frames, ctx.repo_dir)  # another review of the same frames holds its own
    assert other["session_views"][0]["holder"] != first["session_views"][0]["holder"]
    release_frames_session_view(other)


def test_the_last_frame_copy_takes_the_folders_it_emptied_and_never_one_that_holds_anything(evidence_context, tmp_path):
    from ouroboros.review_frames import materialize_frames_session_view, release_frames_session_view

    ctx = evidence_context
    frames = _frozen(ctx, _frames_manifest(tmp_path / "shots"))
    viewed = materialize_frames_session_view(frames, ctx.repo_dir)
    path = pathlib.Path(viewed["session_views"][0]["session_path"])
    task_folder = path.parent.parent
    neighbour = task_folder / ("0" * 64 + ".txt")  # another retained source of the same task lives beside ``frames``
    neighbour.write_text("a paged source", encoding="utf-8")
    release_frames_session_view(viewed)
    assert not path.parent.exists() and neighbour.is_file()  # the emptied ``frames`` goes; the task folder holds a source
    neighbour.unlink()
    release_frames_session_view(materialize_frames_session_view(frames, ctx.repo_dir))
    assert not task_folder.exists(), "the last copy takes the task folder it emptied"
    assert (ctx.repo_dir / ".review-drive" / ".gitignore").is_file()  # the view's own ignore file stays


def test_a_collection_reads_recorded_frames_only_for_a_settled_wave_whose_record_names_them(evidence_context, monkeypatch):
    """The seam the collection calls: a wave without frames costs no read of its seats' recorded requests, and a
    framed wave's copies are looked up only once it is settled with no seat open or still owed."""
    from ouroboros import review_evidence, review_frames

    read = []
    monkeypatch.setattr(review_evidence, "pending_commit_review_evidence", lambda ctx, key="": read.append(key) or {})
    attempt, framed = SimpleNamespace(review_retry_key="round"), {"brief": {"frames": "digest"}}
    closed = [{"status": "responded", "operation_state": "settled"}]
    for record, seats in (({"state": "settled", "rows": closed, "brief": {}}, ()),
                          ({"state": "pending", "rows": closed, **framed}, ()),
                          ({"state": "settled", "rows": [{"operation_state": "in_flight"}], **framed}, ()),
                          ({"state": "settled", "rows": closed, **framed}, [{"late_result_pending": True}])):
        review_frames.release_recorded_frames(evidence_context, attempt, record, seats)
    assert read == []
    review_frames.release_recorded_frames(evidence_context, attempt, {"state": "settled", "rows": closed, **framed}, closed)
    assert read == [review_frames.FRAMES_KEY]


@pytest.mark.parametrize("pending", [False, True])
def test_a_failed_or_settled_commit_review_lets_go_of_its_frame_copies(evidence_context, tmp_path, monkeypatch, pending):
    from ouroboros.review_frames import materialize_frames_session_view
    from ouroboros.tools import git_review_cycle

    ctx, raw = evidence_context, _png("red")
    frames = _frozen(ctx, _frames_manifest(tmp_path / "shots", {"after.png": raw}))
    ctx._commit_review_frames = materialize_frames_session_view(frames, ctx.repo_dir)
    path = pathlib.Path(ctx._commit_review_frames["session_views"][0]["session_path"])
    monkeypatch.setattr(git_review_cycle, "_review_custody_pending", lambda c: pending)
    git_review_cycle._release_review_evidence_if_settled(ctx)  # what every exit of the cycle, a failed one too, calls
    assert path.exists() is pending
    assert read_actor_source_bytes(ctx.budget_drive_root, ctx.task_id, frames["frames"][0]["ref"]) == raw


def test_nothing_on_the_frames_path_starts_a_renderer_or_a_browser(evidence_context, tmp_path, monkeypatch):
    import sys
    import types
    from ouroboros.review_frames import (
        frames_for_send, frames_section, materialize_frames_session_view, release_frames_session_view,
    )
    from ouroboros.review_records import ReviewRequest, ReviewSlot

    real_popen = subprocess.Popen

    class Trap(real_popen):
        def __init__(self, args, *rest, **kwargs):
            program = pathlib.Path(str(args[0] if isinstance(args, (list, tuple)) else str(args).split()[0])).name
            if program != "git":
                raise AssertionError(f"the frames path started {program}")
            super().__init__(args, *rest, **kwargs)
    monkeypatch.setattr(subprocess, "Popen", Trap)
    poisoned = types.ModuleType("playwright")
    poisoned.__getattr__ = lambda name: pytest.fail(f"the frames path reached playwright.{name}")
    monkeypatch.setitem(sys.modules, "playwright", poisoned)
    with pytest.raises(AssertionError, match="started node"):  # the trap fires on a launch attempt
        subprocess.Popen(["node", "--version"])
    ctx = evidence_context
    frames = _frozen(ctx, _frames_manifest(tmp_path / "shots"))
    viewed = materialize_frames_session_view(frames, ctx.repo_dir)
    for delivery in ("packet", "native", "session"):
        assert frames_section(viewed, delivery=delivery)
    executor = SimpleNamespace(messages=[{"role": "user", "content": "packet"}], assignment=SimpleNamespace(
        request=ReviewRequest(surface="multi_model_review", goal="g", evidence={"authored_frames": frames}),
        slot=ReviewSlot(slot_id="s", model="openai/vision-fixture")))
    monkeypatch.setattr("ouroboros.vision_routing.supports_vision", lambda *a, **kw: True)
    assert frames_for_send(executor) and executor._frames_sent
    release_frames_session_view(viewed)


def test_commit_reviewed_freezes_the_named_frames_before_anything_is_staged(evidence_context, tmp_path, monkeypatch):
    from ouroboros.tools import git as git_module
    from supervisor import update_merge

    ctx, raw = evidence_context, _png("red")
    manifest = _frames_manifest(ctx.repo_dir / "shots", {"after.png": raw})
    seen = []
    monkeypatch.setattr(update_merge, "managed_assisted_tx_for", lambda *_a: (None, ""))
    monkeypatch.setattr(git_module, "prepare_author_commit_request", lambda c, *a, **k: seen.append(
        dict(c._commit_review_frames)) or "STOPPED BEFORE STAGING")
    ctx._commit_review_frames = {"stale": "a previous call's"}
    assert "STOPPED BEFORE STAGING" in git_module._commit_reviewed(ctx, "msg", frames_manifest="shots/frames.json")
    assert seen[0]["frames"][0]["sha256"] == hashlib.sha256(raw).hexdigest()
    assert seen[0]["not_taken"] == [{"what": "WebKit", "reason": "no WebKit engine on this install"}]
    git_module._commit_reviewed(ctx, "msg")
    assert seen[1] == {}  # a call without frames never inherits a previous call's
    (ctx.repo_dir / "shots" / "frames.json").write_text('{"frames": "not a list"}', encoding="utf-8")
    refused = git_module._commit_reviewed(ctx, "msg", frames_manifest=str(manifest))
    assert "TOOL_ARG_ERROR" in refused and "frames manifest" in refused and len(seen) == 2


def test_frames_named_on_a_collection_or_an_author_continuation_are_refused_before_anything_is_frozen(
        evidence_context, monkeypatch):
    from ouroboros.tools import git as git_module

    ctx = evidence_context
    _frames_manifest(ctx.repo_dir / "shots")
    reached = []
    monkeypatch.setattr(git_module, "_repo_commit_push", lambda c, message, *a, **k: reached.append(k) or "REACHED THE CYCLE")
    reference = {"surface": "commit", "attempt": 1}
    for named in ({"review_reference": reference}, {"review_reference": reference, "continue_seats": [{"seat_id": "s"}]},
                  {"review_reference": reference, "author_disposition": {"decision": "accept"}}):
        refused = git_module._commit_reviewed(ctx, "msg", frames_manifest="shots/frames.json", **named)
        assert "TOOL_ARG_ERROR" in refused and "review wave" in refused, refused
    assert not reached and not (pathlib.Path(ctx.budget_drive_root) / "task_results").exists()  # nothing written
    # The working case: a call that asks for a review wave freezes its frames and carries them into the cycle.
    assert "REACHED THE CYCLE" in git_module._commit_reviewed(ctx, "msg", frames_manifest="shots/frames.json")
    assert reached[0]["frames"]["frames"][0]["status"] == "frozen"
    assert "REACHED THE CYCLE" in git_module._commit_reviewed(ctx, "msg", review_reference=reference)  # and a plain collection
