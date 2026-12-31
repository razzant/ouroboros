"""The update description as the mind's own work (Ouroboros#2389).

The one writer (``record_update_description`` -> ``update_letter.save_description``), the owner's
request from the Updates panel (``POST /api/update/description`` -> one ordinary Main task through
the queue's receipt-bearing admission) and the worker-to-window refresh, each through its real
consumer: the tool registry with its existing gates, the gateway routes with the real queue door,
the supervisor dispatch table, real Git and real processes for the lock. Both directions for each
rule: what a call writes AND what it leaves alone.
"""
from __future__ import annotations

import asyncio
import json
import queue as queue_module
import subprocess
import sys
import types
from contextlib import asynccontextmanager
from pathlib import Path

import pytest
from unittest import mock

from ouroboros import update_letter as ul
from ouroboros.contracts.task_constraint import TaskConstraint
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests.test_update_letter import _capture_for, history_repo  # noqa: F401

BASE, TARGET, NEWER = "a" * 40, "b" * 40, "c" * 40
REPO_ROOT = Path(__file__).resolve().parents[1]


def _key(base=BASE, target=TARGET):
    return {"base_sha": base, "target_sha": target, "update_channel": "stable", "target_ref": "managed/main"}


def _offer(drive, base=BASE, target=TARGET, **over):
    """What a fetching check leaves: the range on offer with its material, nothing written yet."""
    record = {"schema": 1, "state": "none", "text": "", "last_good": None, "key": _key(base, target),
              "checked_key": _key(base, target), "checked_target_version": "6.114.0",
              "material": {"key": _key(base, target), "text_bytes": 4321}, **over}
    (drive / "state").mkdir(parents=True, exist_ok=True)
    ul.atomic_write_json(ul.record_path(drive), record)
    return record


def _versions(argv):
    return (0, "6.114.0", "") if argv[:2] == ["git", "show"] else (1, "", "")


@pytest.fixture(autouse=True)
def _no_git_for_versions(monkeypatch):
    real = ul._default_git
    monkeypatch.setattr(ul, "_default_git", lambda *_: _versions)
    return real


def _registry(repo, drive, **fields):
    repo.mkdir(parents=True, exist_ok=True)
    reg = ToolRegistry(repo_dir=repo, drive_root=drive)
    fields.setdefault("task_id", "turn-1")
    reg.set_context(ToolContext(repo_dir=repo, drive_root=drive, **fields))
    return reg


def _save(reg, text, *, base=BASE, target=TARGET, expected=0):
    return reg.execute_result("record_update_description", {
        "text": text, "base_sha": base, "target_sha": target, "expected_revision": expected})


def _ok(result):
    assert result.status == "ok", result.text
    return json.loads(result.text)


# --- the tool: registration and the existing gates ---------------------------------------


def test_the_writer_is_one_tool_outside_core_children_and_observe():
    from ouroboros import consciousness_authority as ca
    from ouroboros.tool_capabilities import (
        ACTING_SUBAGENT_TOOL_NAMES,
        CORE_TOOL_NAMES,
        LOCAL_READONLY_SUBAGENT_TOOL_NAMES,
        OBSERVE_WORLD_MUTATION_TOOLS,
    )
    from ouroboros.tools.control import get_tools

    entries = [entry for entry in get_tools() if entry.name == "record_update_description"]
    assert len(entries) == 1
    schema = entries[0].schema["parameters"]
    assert set(schema["required"]) == {"base_sha", "target_sha", "expected_revision"}
    assert {"text", "text_file"} <= set(schema["properties"]) and schema["properties"]["text_file"]["required"] == ["path"]
    assert "record_update_description" in OBSERVE_WORLD_MUTATION_TOOLS
    assert "record_update_description" in ca.disabled_tools_for("observe")
    assert "record_update_description" not in ca.disabled_tools_for("act")
    assert "record_update_description" not in CORE_TOOL_NAMES | LOCAL_READONLY_SUBAGENT_TOOL_NAMES | ACTING_SUBAGENT_TOOL_NAMES


def test_children_and_an_observe_wake_cannot_write_it(tmp_path, monkeypatch):
    from ouroboros import consciousness_authority as ca

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    drive = tmp_path / "data"
    _offer(drive)
    before = ul.record_path(drive).read_bytes()
    worktree = tmp_path / "wt"
    worktree.mkdir()
    readonly = _registry(tmp_path / "repo", drive, task_constraint=TaskConstraint(mode="local_readonly_subagent"))
    acting = _registry(tmp_path / "repo", drive, workspace_root=str(worktree), workspace_mode="self_worktree",
                       task_constraint=TaskConstraint(mode="acting_subagent", surface="self_worktree",
                                                      write_root=str(worktree)))
    for reg, why in ((readonly, "read-only subagent"), (acting, "acting subagent")):
        assert why in reg.policy_hidden_reason("record_update_description")
        assert _save(reg, "a child's text").status != "ok"
    wake = {"id": "wake-1", "type": "task", "text": "wake", "_is_direct_chat": True, "chat_id": 1, "metadata": {
        "initiator": "consciousness", "usage_category": "consciousness", "wake_reason": "heartbeat",
        "consciousness_autonomy": "observe", "model_role": "consciousness"}}
    observe = _registry(tmp_path / "repo", drive, is_direct_chat=True,
                        task_metadata=ca.apply_consciousness_authority(wake)["metadata"])
    assert "RESOURCE_CONSTRAINT_BLOCKED" in observe.execute("record_update_description", {
        "text": "observe's text", "base_sha": BASE, "target_sha": TARGET, "expected_revision": 0})
    assert ul.record_path(drive).read_bytes() == before


# --- the tool: what a save writes and what it leaves alone -------------------------------


def test_a_save_lands_at_the_canonical_root_with_host_derived_authorship(tmp_path):
    canonical = tmp_path / "data"
    _offer(canonical)
    fork = canonical / "state" / "headless_tasks" / "turn-1" / "data"
    fork.mkdir(parents=True)
    events = queue_module.Queue()
    reg = _registry(tmp_path / "repo", fork, budget_drive_root=str(canonical), event_queue=events)
    reg._ctx.active_model = "anthropic/claude-opus-5.5"
    receipt = _ok(_save(reg, "## What changes\n\n- The Check button reads the channel."))
    assert receipt["revision"] == 1 and receipt["key"]["target_sha"] == TARGET and receipt["replaced"] is None
    assert receipt["window_refresh"] == "queued_for_host" and events.get_nowait() == {"type": "update_progress_changed"}
    record = ul.read_record(canonical)
    assert record["state"] == "ready" and record["text"].startswith("## What changes") and record["revision"] == 1
    assert record["author"] == {"task_id": "turn-1", "model": "anthropic/claude-opus-5.5", "requested": False}
    assert record["target_version"] == "6.114.0" and record["checked_key"] == _key()
    assert not ul.record_path(fork).exists(), "a forked drive never holds the installation's description"
    view = ul.project_letter(record, head_sha=BASE, latest_sha=TARGET)
    assert view["description_current"] is True and view["relation"] == "pending" and view["author"]["task_id"] == "turn-1"


def test_a_stale_author_cannot_erase_a_newer_description_and_the_replaced_one_returns_whole(tmp_path):
    drive = tmp_path / "data"
    _offer(drive)
    first = _registry(tmp_path / "repo", drive, task_id="wake-7")
    second = _registry(tmp_path / "repo", drive, task_id="request-task")
    assert _ok(_save(first, "the wake's text"))["revision"] == 1
    late = _save(second, "the request task's text, written against revision 0", expected=0)
    assert late.status == "blocked" and "revision conflict" in late.text and '"revision": 1' in late.text
    assert "the wake's text" in late.text, "the refusal shows what is saved instead"
    assert ul.read_record(drive)["text"] == "the wake's text"
    replaced = _ok(_save(second, "a rewrite that read revision 1", expected=1))
    assert replaced["revision"] == 2 and replaced["replaced"]["text"] == "the wake's text"
    assert replaced["replaced"]["author"]["task_id"] == "wake-7"


def test_a_file_the_writer_wrote_is_saved_as_its_text_trimmed_like_text(tmp_path):
    """Already-written prose is saved from its file instead of being emitted again: written by the real
    write_file into the task's own drive and addressed as write_file named it, or by the absolute path
    the receipt gives back. The bytes arrive as written (CRLF, a tab, non-ASCII, inner blank lines)
    under the same strip, range, revision and authorship as text=; the receipt names what was read."""
    import hashlib

    drive = tmp_path / "data"
    _offer(drive)
    reg = _registry(tmp_path / "repo", drive, task_id="request-task")
    wrote = reg.execute_result("write_file", {"root": "task_drive", "path": "letter.md", "content": "a draft"})
    assert wrote.status == "ok" and "task_drive:letter.md" in wrote.text, wrote.text
    draft = drive / "task_drives" / "request-task" / "letter.md"
    raw = "\n\n## Что изменится\r\n\r\n- Первое\t«кавычки» ✓\r\n\r\n\r\n- Второе\n\n".encode("utf-8")
    draft.write_bytes(raw)
    receipt = _ok(reg.execute_result("record_update_description", {
        "text_file": {"root": "task_drive", "path": "letter.md"}, "base_sha": BASE, "target_sha": TARGET,
        "expected_revision": 0}))
    record = ul.read_record(drive)
    assert record["text"] == raw.decode("utf-8").strip() and "\r\n\r\n\r\n- Второе" in record["text"]
    assert record["revision"] == receipt["revision"] == 1 and record["author"]["task_id"] == "request-task"
    assert receipt["text_file"] == {"root": "task_drive", "path": str(draft.resolve()), "bytes": len(raw),
                                    "sha256": hashlib.sha256(raw).hexdigest()}
    assert draft.read_bytes() == raw, "the source file is read, never moved or rewritten"
    again = _ok(reg.execute_result("record_update_description", {
        "text_file": {"path": receipt["text_file"]["path"]}, "base_sha": BASE, "target_sha": TARGET,
        "expected_revision": 1}))
    assert again["text_file"]["root"] == "task_drive" and again["replaced"]["text"] == record["text"]
    assert ul.read_record(drive)["revision"] == 2


def test_text_file_is_refused_where_read_file_is_and_never_beside_text(tmp_path):
    drive = tmp_path / "data"
    _offer(drive)
    before = ul.record_path(drive).read_bytes()
    reg = _registry(tmp_path / "repo", drive)
    store = drive / "projects" / "p1"
    store.mkdir(parents=True)
    (store / "facts.md").write_text("another room's facts", encoding="utf-8")
    address = {"root": "runtime_data", "path": "projects/p1/facts.md"}
    assert "ACCESS_DENIED" in reg.execute_result("read_file", address).text
    refused = reg.execute_result("record_update_description", {
        "text_file": address, "base_sha": BASE, "target_sha": TARGET, "expected_revision": 0})
    assert refused.status == "blocked" and "ACCESS_DENIED" in refused.text and "nothing was saved" in refused.text
    scratch = drive / "task_drives" / "turn-1"
    scratch.mkdir(parents=True)
    (scratch / "latin1.md").write_bytes("caf\xe9".encode("latin-1"))
    (scratch / "blank.md").write_text(" \n\n", encoding="utf-8")
    (scratch / "real.md").write_text("the file's text", encoding="utf-8")
    for args, words in (({"text": "inline", "text_file": {"root": "task_drive", "path": "real.md"}}, "not both"),
                        ({"text_file": {"root": "task_drive", "path": "absent.md"}}, "absent.md"),
                        ({"text_file": {"root": "task_drive", "path": "latin1.md"}}, "not UTF-8"),
                        ({"text_file": {"root": "task_drive", "path": "blank.md"}}, "text is empty"),
                        ({"text_file": {"root": "nowhere", "path": "real.md"}}, "nowhere")):
        result = reg.execute_result("record_update_description", {
            **args, "base_sha": BASE, "target_sha": TARGET, "expected_revision": 0})
        assert result.status == "error" and words in result.text, (args, result.text)
    assert ul.record_path(drive).read_bytes() == before


def test_text_file_takes_each_spelling_read_file_takes_in_a_bound_body_candidate(tmp_path):
    """A bound candidate keeps the serving spelling of a body path (``serving/x``, the absolute serving
    path) naming the candidate's own file. text_file is read through read_file's dispatch normalization,
    so every spelling read_file reads saves that same file, and a file read_file cannot read stays unread."""
    drive, serving, candidate = (tmp_path / name for name in ("data", "serving", "candidate"))
    serving.mkdir()
    candidate.mkdir()
    _offer(drive)
    reg = ToolRegistry(repo_dir=candidate, drive_root=drive)
    reg.set_context(ToolContext(repo_dir=candidate, system_repo_dir=candidate, serving_repo_dir=serving, drive_root=drive,
                                task_id="request-task", task_metadata={
                                    "body_candidate": {"path": str(candidate), "repo_dir": str(serving)}}))
    letter = candidate / "letter.md"
    spellings = ("letter.md", "serving/letter.md", str(serving / "letter.md"), str(letter))
    for revision, path in enumerate(spellings):
        letter.write_text(f"The candidate's description, read as {path}\n", encoding="utf-8")
        address = {"root": "active_workspace", "path": path}
        assert reg.execute_result("read_file", address).status == "ok", path
        receipt = _ok(reg.execute_result("record_update_description", {
            "text_file": address, "base_sha": BASE, "target_sha": TARGET, "expected_revision": revision}))
        assert receipt["text_file"]["path"] == str(letter.resolve()), path
        assert ul.read_record(drive)["text"] == f"The candidate's description, read as {path}"
    (serving / "only-serving.md").write_text("the serving checkout's own file", encoding="utf-8")
    address = {"root": "active_workspace", "path": str(serving / "only-serving.md")}
    assert "NOT_FOUND" in reg.execute_result("read_file", address).text, "the serving spelling names the candidate's file"
    unread = reg.execute_result("record_update_description", {
        "text_file": address, "base_sha": BASE, "target_sha": TARGET, "expected_revision": len(spellings)})
    assert unread.status == "error" and "nothing was saved" in unread.text, unread.text
    assert ul.read_record(drive)["revision"] == len(spellings)


def test_only_ranges_someone_offered_can_be_named(tmp_path):
    drive = tmp_path / "data"
    _offer(drive)
    reg = _registry(tmp_path / "repo", drive)
    other = _save(reg, "text about a range nobody offered", target=NEWER)
    assert other.status == "blocked" and "range not offered" in other.text and TARGET in other.text
    assert _save(reg, "short sha", target="b" * 12).status == "error"
    assert _save(reg, "   ").status == "error"
    assert reg.execute_result("record_update_description", {
        "text": "x", "base_sha": BASE, "target_sha": TARGET, "expected_revision": -1}).status == "error"
    assert ul.read_record(drive)["state"] == "none" and "revision" not in ul.read_record(drive)


def test_an_applied_description_can_be_rephrased_for_its_own_range_only(tmp_path):
    # After the update landed the check offers nothing (base == target); the text that described
    # it stays and may be rewritten, but never relabelled onto a range nobody offered.
    drive = tmp_path / "data"
    _offer(drive, state="ready", text="about b", revision=3, author={"task_id": "t", "model": "m", "requested": True},
           checked_key=_key(TARGET, TARGET), target_in_running=True, target_in_for=TARGET)
    reg = _registry(tmp_path / "repo", drive)
    assert ul.legal_ranges(ul.read_record(drive)) == [_key()]
    assert _ok(_save(reg, "about b, said better", expected=3))["revision"] == 4
    assert _save(reg, "about c", base=TARGET, target=NEWER, expected=4).status == "blocked"
    view = ul.project_letter(ul.read_record(drive), head_sha=TARGET, latest_sha=TARGET)
    assert view["relation"] == "applied" and view["text"] == "about b, said better"


_RACER = """
import json, sys
from pathlib import Path
from ouroboros import update_letter as ul
ul._default_git = lambda: (lambda argv: (1, "", ""))
drive, name = Path(sys.argv[1]), sys.argv[2]
out = ul.save_description("text of " + name, sys.argv[3], sys.argv[4], 0, author={"task_id": name, "model": "m"},
                          drive_root=drive)
print(json.dumps({"name": name, "outcome": out["outcome"]}))
"""


def test_concurrent_processes_save_once_per_revision(tmp_path):
    """The lock is a file every process takes: four writers that all read revision 0 race, one wins,
    the rest are refused with the winner's text kept — never a silent overwrite."""
    drive = tmp_path / "data"
    _offer(drive)
    procs = [subprocess.Popen([sys.executable, "-c", _RACER, str(drive), f"writer-{n}", BASE, TARGET],
                              cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
             for n in range(4)]
    results = []
    for proc in procs:
        out, err = proc.communicate(timeout=120)
        assert proc.returncode == 0, err
        results.append(json.loads(out.strip().splitlines()[-1]))
    outcomes = sorted(r["outcome"] for r in results)
    assert outcomes == ["revision_conflict"] * 3 + ["saved"], results
    winner = next(r["name"] for r in results if r["outcome"] == "saved")
    record = ul.read_record(drive)
    assert record["revision"] == 1 and record["text"] == f"text of {winner}" and record["author"]["task_id"] == winner


# --- the owner's request: one ordinary Main task through the real queue door -------------


@pytest.fixture()
def door(tmp_path, monkeypatch):
    from supervisor import queue, state

    root = tmp_path / "data"
    root.mkdir()
    state.init(root)
    state.save_state({})
    queue.init(root)
    pending: list = []
    monkeypatch.setattr(queue, "PENDING", pending)
    monkeypatch.setattr(queue, "RUNNING", {})
    monkeypatch.setattr(queue, "QUEUE_SEQ_COUNTER_REF", {"value": 0})
    state.update_state(lambda live: live.update(owner_chat_id=1))
    monkeypatch.setenv("TOTAL_BUDGET", "0")  # no global limit
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda reason="": None)
    pool = {"available": True, "disabled_reason": ""}
    monkeypatch.setattr("supervisor.workers._worker_pool_execution_state", lambda: dict(pool))
    monkeypatch.setattr("ouroboros.config.DATA_DIR", root)
    frames: list = []
    monkeypatch.setattr("ouroboros.gateway.update_progress.notify_changed", lambda: frames.append("update_progress_changed"))
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    from ouroboros.gateway.router import collect_routes

    app = Starlette(routes=collect_routes(data_dir=root))
    app.state.drive_root = root
    with TestClient(app) as client:
        yield types.SimpleNamespace(root=root, pending=pending, client=client, pool=pool, frames=frames)


def _request(door, mode="write", base=BASE, target=TARGET):
    return door.client.post("/api/update/description", json={"mode": mode, "base_sha": base, "target_sha": target})


def _checked(monkeypatch, base=BASE, target=TARGET, *, check_ok=True, available=True, running=None,
             channel="stable", ref="managed/main"):
    """What the press's own fetching check reports: the supervisor's status and the server's captured source.
    The real gateway payload, fact recording and projection run on it; no network or repository is read."""
    import supervisor.git_ops as git_ops

    status = {"managed": True, "check_ok": check_ok, "available": available, "safe_to_apply": available,
              "current_sha": base, "latest_sha": target, "update_channel": channel, "target_ref": ref,
              "official_repo_url": "", "warnings": [] if check_ok else ["fetch_error:offline"],
              **({"checked_target_sha": target} if check_ok else {})}
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda fetch, **_: dict(status))
    monkeypatch.setattr(git_ops, "git_capture", lambda *a, **k: (1, "", ""))
    monkeypatch.setattr(git_ops, "list_official_update_tags", lambda *a, **k: [])
    monkeypatch.setattr("ouroboros.server_process.server_source_baseline", lambda: base if running is None else running)
    return status


def _describe(door):
    """Check and describe: no range, the server's check names it."""
    return door.client.post("/api/update/description", json={"mode": "latest"})


@pytest.mark.parametrize("target", [TARGET, NEWER], ids=["same-target", "different-target"])
@pytest.mark.parametrize("stored", ["absent", "empty", "unreadable", "letter"])
def test_preflight_distinguishes_saved_prose_absence_and_failed_read(door, monkeypatch, target, stored):
    from ouroboros import update_impact
    from supervisor import update_merge

    plan = _key(BASE, target)
    monkeypatch.setattr(update_merge, "plan_managed_update_merge", lambda *, fetch: plan)
    monkeypatch.setattr(update_impact, "update_effects", lambda p: {"target_sha": p["target_sha"]})
    path = ul.record_path(door.root)
    facts = {**plan, "commits": []}
    if stored == "empty":
        # A valid record can have qualification but no panel action or text.
        ul.atomic_write_json(path, {"key": plan, "state": "none", "qualification": facts})
    elif stored == "unreadable":
        path.write_text("{invalid JSON", encoding="utf-8")
    elif stored == "letter":
        ul.atomic_write_json(path, {"key": plan, "text": "Exact saved prose.", "state": "ready", "qualification": facts})
    before = path.read_bytes() if path.exists() else None
    response = door.client.post("/api/update/preflight", json={})
    assert response.status_code == 200
    payload = response.json()
    assert payload["merge_plan"] == plan and payload["effects"]["target_sha"] == target
    if stored == "unreadable":
        assert payload["letter"] is None
    elif stored == "letter":
        assert payload["letter"]["description_current"] is True
        assert payload["letter"]["text"] == "Exact saved prose." and payload["letter"]["key"] == plan
    else:
        assert payload["letter"]["state"] == "none" and not payload["letter"].get("text")
    assert payload["qualification"] == (facts if stored in {"empty", "letter"} else None)
    assert (path.read_bytes() if path.exists() else None) == before and not door.pending


def _finish(root, task_id, status):
    from ouroboros.task_results import write_task_result

    write_task_result(root, task_id, status, result="the task's own end")


@pytest.mark.parametrize("includes_earlier", [False, True], ids=["rewritten", "grown"])
def test_latest_admission_binds_only_the_partial_letter_in_its_own_offer(
        door, monkeypatch, history_repo, includes_earlier):  # noqa: F811
    repo, base = history_repo["repo"], history_repo["c4"]
    git = _capture_for(repo)
    monkeypatch.setattr(ul, "_default_git", lambda *_: git)
    feed = {"channel": "development", "ref": "managed/ouroboros"}

    def commit(name):
        (repo / f"{name}.txt").write_text(f"{name}\n", encoding="utf-8")
        _git(repo, "add", f"{name}.txt")
        _git(repo, "commit", "-qm", name)
        return _git(repo, "rev-parse", "HEAD")

    def checked(target):
        return {**_checked(monkeypatch, base, target, **feed), "running_sha": base}

    _git(repo, "checkout", "-qb", "earlier-letter", base)
    earlier = commit("earlier")
    ul.refresh_after_check(checked(earlier), drive_root=door.root)
    assert ul.save_description("An earlier part.", base, earlier, 0, author={"task_id": "author"},
                               drive_root=door.root)["outcome"] == "saved"
    if not includes_earlier:
        _git(repo, "checkout", "-qb", "rewritten-offer", base)
    asked = commit("requested")
    checked(asked)
    response = _describe(door)
    assert response.status_code == 200, response.text
    receipt = response.json()
    expected = 1 if includes_earlier else None
    assert (receipt["status"], receipt["key"]["target_sha"], receipt.get("replaces_revision")) == ("queued", asked, expected)
    [task] = door.pending
    request = ul.read_record(door.root)["request"]
    assert task["metadata"]["update_description"] == request
    assert request["revision_at_request"] == 1 and request.get("replaces_revision") == expected

    if not includes_earlier:
        _git(repo, "checkout", "-q", "earlier-letter")   # the next offer contains C, but not the requested X
    latest = commit("latest")
    ul.refresh_after_check(checked(latest), drive_root=door.root)
    projected = door.client.get("/api/update/status").json()["letter"]
    assert projected["target_in_offer"] and projected["text"] == "An earlier part."
    assert projected["request"]["key"]["target_sha"] == asked
    assert projected["request"].get("replaces_revision") == expected
    again = _describe(door).json()
    assert (again["status"], again["task_id"], again.get("replaces_revision")) == ("writing", receipt["task_id"], expected)
    assert len(door.pending) == 1, "neither a new offer nor another press displaces the still-held writer"


def test_description_stop_is_observed_beside_its_task_status(door, monkeypatch):
    from ouroboros.task_results import write_task_result

    _offer(door.root)
    admitted = _request(door)
    assert admitted.status_code == 200
    task_id = admitted.json()["task_id"]
    write_task_result(door.root, task_id, "scheduled", result="")
    effective = {"task_id": task_id, "status": "scheduled", "current_stop": {"state": "held"}}
    monkeypatch.setattr("ouroboros.task_status.effective_task_result", lambda *_a, **_k: effective)
    status = {"running_sha": BASE, "checked_target_sha": TARGET}
    request = ul.project_letter_for_panel(status, drive_root=door.root)["request"]
    assert request["status"] == "scheduled" and request["stop_state"] == "held"
    effective["current_stop"]["queue_freshness"] = "stale"
    assert ul.project_letter_for_panel(status, drive_root=door.root)["request"]["stop_state"] == "unknown"
    effective.update(status="running", current_stop={}, execution_observation={"state": "unknown"})
    unobserved = ul.project_letter_for_panel(status, drive_root=door.root)["request"]
    assert (unobserved["current_task_id"], unobserved["status"], unobserved["execution_observation"]) == (
        task_id, "running", "unknown")
    assert _request(door).status_code == 409 and len(door.pending) == 1
    effective["execution_observation"] = {"state": "active"}
    assert "execution_observation" not in ul.project_letter_for_panel(status, drive_root=door.root)["request"]


def test_write_admits_one_ordinary_main_task_and_records_the_request(door, tmp_path):
    from ouroboros.task_results import load_task_result

    _offer(door.root)
    response = _request(door)
    assert response.status_code == 200, response.text
    body = response.json()
    task_id = body["task_id"]
    assert body["status"] == "queued" and body["key"] == _key() and len(task_id) == 16
    [task] = door.pending
    assert (task["id"], task["type"], task["chat_id"]) == (task_id, "task", 1)
    assert (task["root_task_id"], task["delegation_role"]) == (task_id, "root"), "a typed root, like any host start"
    assert task["metadata"]["update_description"]["key"] == _key()
    assert task["metadata"]["update_description"]["revision_at_request"] == 0
    for part in (f"{BASE}..{TARGET}", 'kind="update_material"', "record_update_description",
                 "expected_revision=0", "text_file=", 'vcs_read(root="system_repo"', "max_bytes=4321)",
                 "No check facts for this range are recorded.", f'save_as="update-material-{BASE[:8]}-{TARGET[:8]}.txt"',
                 "input_files", f"full range is {BASE}..{TARGET} before using it or giving it to a helper",
                 "if it moved, or the read comes back cut", "never substitute the newer range or a partial read",
                 f"git log --format='%H %s%n%n%b' {BASE}..{TARGET}"):
        assert part in task["text"], part
    for template in ("120 words", "ONE short paragraph", "Name the commits or PRs", "no headings"):
        assert template not in task["text"]
    assert load_task_result(door.root, task_id, strict=True)["status"] == "scheduled"
    assert ul.read_record(door.root)["request"]["task_id"] == task_id and door.frames == ["update_progress_changed"]
    # A second press while the task can still save answers with that task, admitting nothing.
    again = _request(door, mode="rewrite")
    assert again.status_code == 409 and again.json()["task_id"] == task_id and len(door.pending) == 1
    # The requested task's own save is marked as the owner's request.
    reg = _registry(tmp_path / "repo", door.root, task_id=task_id)
    _ok(_save(reg, "what the requested task found"))
    assert ul.read_record(door.root)["author"]["requested"] is True
    _finish(door.root, task_id, "completed")
    view = ul.project_letter_for_panel({"running_sha": BASE, "checked_target_sha": TARGET}, drive_root=door.root)
    assert view["request"] == {"task_id": task_id, "current_task_id": task_id, "mode": "write", "key": _key(),
                               "requested_at": view["request"]["requested_at"], "status": "completed", "saved": True,
                               "revision_at_request": 0}
    assert view["description_current"] is True
    # Once it ended, the owner may ask again: a new host-minted id, never derived from content.
    later = _request(door, mode="rewrite")
    assert later.status_code == 200 and later.json()["task_id"] != task_id and len(door.pending) == 2
    assert door.pending[1]["metadata"]["update_description"]["revision_at_request"] == 1


@pytest.mark.parametrize("mode", ["latest", "write", "rewrite"])
@pytest.mark.parametrize("terminal", ["completed", "failed", "cancelled"])
def test_unknown_writer_status_refuses_another_author_until_readable(door, monkeypatch, mode, terminal):
    from ouroboros import task_results

    _offer(door.root, state="ready", text="Older text stays readable.", revision=1, key=_key(TARGET, NEWER))
    _checked(monkeypatch)
    handle = _request(door).json()["task_id"]
    original = ul.read_record(door.root)["request"]
    load = task_results.load_task_result

    def unreadable(root, task_id, **kwargs):
        if task_id == handle:
            raise OSError("temporary task-store read failure")
        return load(root, task_id, **kwargs)

    def press():
        return _describe(door) if mode == "latest" else _request(door, mode=mode)

    with monkeypatch.context() as failure:
        failure.setattr(task_results, "load_task_result", unreadable)
        for _ in range(2):
            response = press()
            assert response.status_code == 503, response.text
            assert response.json()["reason"] == "task_status_unknown"
            assert response.json()["task_id"] == handle and response.json()["task_status"] == "unknown"
            assert len(door.pending) == 1 and ul.read_record(door.root)["request"] == original
            view = ul.project_letter_for_panel({"running_sha": BASE, "checked_target_sha": TARGET}, drive_root=door.root)
            assert view["text"] == "Older text stays readable."
            assert (view["request"]["task_id"], view["request"]["current_task_id"], view["request"]["status"]) == (
                handle, handle, "unknown")
    _finish(door.root, handle, terminal)
    response = press()
    assert response.status_code == 200 and response.json()["status"] == "queued"
    assert response.json()["task_id"] != handle and len(door.pending) == 2


def test_a_stop_in_flight_rides_the_request_beside_its_honest_status(door):
    """A Stop recorded for the running writer is the host's pending cancel, never a status of its own: the request
    keeps ``running`` and gains ``cancel_state``. No intent, another task's intent or a settled end adds nothing."""
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.task_results import write_task_result

    _offer(door.root)
    task_id = _request(door).json()["task_id"]

    def request():
        return ul.project_letter_for_panel({"running_sha": BASE, "checked_target_sha": TARGET}, drive_root=door.root)["request"]

    write_task_result(door.root, task_id, "running")
    assert request()["status"] == "running" and "cancel_state" not in request()
    write_task_result(door.root, "another", "running")
    request_cancel(door.root, "another", source="owner", reason="a Stop of other work")
    assert "cancel_state" not in request()
    request_cancel(door.root, task_id, source="owner", reason="the owner pressed Stop")
    assert (request()["status"], request()["cancel_state"]) == ("running", "pending")
    _finish(door.root, task_id, "cancelled")
    assert request()["status"] == "cancelled" and "cancel_state" not in request()


@pytest.mark.parametrize(("binding", "chat"), [("known_empty", 1), ("external", 77), ("unconfirmed", 0)])
def test_write_is_main_work_until_an_owner_message_binds_a_chat(door, binding, chat):
    """Write before any owner message (the binding known empty) is Main's work, where the panel's door
    opens it. A bound chat keeps it (a transport's own chat too); a binding the state cannot vouch for
    is used as read, never taken for empty, so that work stays in the hidden partition as before."""
    from supervisor import state

    def bind(live):
        live["owner_chat_id"] = {"known_empty": None, "web": 1, "external": 77, "unconfirmed": None}[binding]
        if binding == "unconfirmed":
            state.mark_unconfirmed(live, "owner_chat_id")

    state.update_state(bind)
    _offer(door.root)
    assert _request(door).status_code == 200
    [task] = door.pending
    assert task["chat_id"] == chat


def test_a_refused_admission_and_a_range_nobody_offered_record_nothing(door):
    _offer(door.root)
    before = ul.record_path(door.root).read_bytes()
    door.pool.update(available=False, disabled_reason="worker_readiness_exhausted")
    refused = _request(door)
    assert refused.status_code == 503 and refused.json()["reason"] == "worker_readiness_exhausted"
    assert door.pending == [] and ul.record_path(door.root).read_bytes() == before
    door.pool.update(available=True, disabled_reason="")
    stranger = _request(door, target=NEWER)
    assert stranger.status_code == 409 and stranger.json()["legal_ranges"] == [_key()] and door.pending == []
    assert _request(door, mode="publish").status_code == 400 and door.frames == []


def test_an_unconfirmed_admission_keeps_its_request_and_its_outcome_is_unknown(door, monkeypatch):
    """#2799: an admission neither confirmed nor refused is no refusal: the request keeps its task id, range and
    revision, and the answer is the page's unknown-status 503 for that task (its reason and task id) marked as this
    press's own (``admission_outcome: unconfirmed``, which a second press refused over an earlier unknown never has),
    so the page keeps that id and shows these words: nothing refused, and no advice to ask again. Its ordinary mark
    goes with the admission, never after."""
    from supervisor import queue

    _offer(door.root)
    asked = []
    monkeypatch.setattr(queue, "enqueue_with_admission_receipt", lambda task, **kw: asked.append((task, kw)) or {
        **task, "_admission_uncertain": "its removal from the saved queue was not confirmed"})
    answer = _request(door)
    [(task, kwargs)] = asked
    assert kwargs.get("mark") == "update_description_requested"
    body = answer.json()
    assert answer.status_code == 503 and body == {"error": body["error"], "reason": "task_status_unknown",
                                                  "task_id": task["id"], "task_status": "unknown",
                                                  "admission_outcome": "unconfirmed"}
    assert task["id"] in body["error"] and "nothing" not in body["error"] and "again" not in body["error"]
    request = json.loads(ul.record_path(door.root).read_text())["request"]
    assert (request["task_id"], request["key"], request["revision_at_request"]) == (task["id"], _key(), 0)
    assert door.frames == []


def test_a_failed_request_keeps_the_saved_text_and_nothing_repeats(door, tmp_path):
    _offer(door.root, state="ready", text="the saved description", revision=2,
           author={"task_id": "earlier", "model": "m", "requested": False})
    task_id = _request(door, mode="rewrite").json()["task_id"]
    assert "my human asked for a new one" in door.pending[0]["text"]
    _finish(door.root, task_id, "failed")
    status = {"running_sha": BASE, "checked_target_sha": TARGET, "check_ok": None}
    view = ul.project_letter_for_panel(status, drive_root=door.root)
    assert view["text"] == "the saved description" and view["revision"] == 2 and view["description_current"]
    assert view["request"]["status"] == "failed" and view["request"]["saved"] is False
    # Reads and a failed check admit nothing on their own.
    ul.refresh_after_check({**status, "check_ok": False}, drive_root=door.root)
    ul.official_update_projection(BASE, drive_root=door.root, state={})
    assert len(door.pending) == 1


def test_a_stored_host_retry_is_the_request_s_own_work_and_its_end_ends_the_request(door, tmp_path):
    """Read the reciprocal rows older reapers published, without recreating their retired admission.
    The retry's save belongs to the request; later initiative leaves that fact intact."""
    from ouroboros.task_results import load_task_result, write_task_result

    _offer(door.root)
    handle = _request(door).json()["task_id"]
    task = door.pending.pop(0)
    write_task_result(door.root, handle, "running")
    retry_id = f"{handle}-retry"
    retried = {**task, "id": retry_id, "original_task_id": handle, "timeout_retry_from": handle, "_attempt": 2}
    write_task_result(door.root, retry_id, "scheduled", supersedes_task_id=handle,
                      original_task_id=handle, root_task_id=task.get("root_task_id") or handle,
                      parent_task_id=task.get("parent_task_id"), delegation_role=task.get("delegation_role"),
                      timeout_retry_from=handle, metadata=task.get("metadata", {}))
    write_task_result(door.root, handle, "interrupted", reason_code="idle_timeout_retry",
                      superseded_by=retry_id, retry_task_id=retry_id)
    door.pending.append(retried)
    status = {"running_sha": BASE, "checked_target_sha": TARGET}
    assert ul.project_letter_for_panel(status, drive_root=door.root)["request"]["status"] == "scheduled"
    assert _request(door, mode="rewrite").status_code == 409 and [t["id"] for t in door.pending] == [retry_id]
    _assert_bound_writer(door, retry_id)
    _ok(_save(_registry(tmp_path / "repo", door.root, task_id=retry_id), "the retry's description"))
    record = ul.read_record(door.root)
    assert (record["author"]["task_id"], record["author"]["requested"], record["request_saved"]) == (retry_id, True, handle)
    _finish(door.root, retry_id, "completed")
    assert load_task_result(door.root, handle, strict=True)["status"] == "interrupted", "the original row stays as written"
    view = ul.project_letter_for_panel(status, drive_root=door.root)
    assert (view["request"]["task_id"], view["request"]["status"], view["request"]["saved"]) == (handle, "completed", True)
    _ok(_save(_registry(tmp_path / "repo", door.root, task_id="chat-turn"), "Main's shorter rewrite", expected=1))
    view = ul.project_letter_for_panel(status, drive_root=door.root)
    assert view["author"] == {"task_id": "chat-turn", "model": "", "requested": False} and view["request"]["saved"] is True
    again = _request(door, mode="rewrite")
    assert again.status_code == 200 and again.json()["task_id"] not in (handle, retry_id)
    assert ul.project_letter_for_panel(status, drive_root=door.root)["request"]["saved"] is False, "a new request starts unsaved"


def test_a_recorded_continue_of_the_request_saves_as_the_request(door, tmp_path):
    """The owner's Continue after a technical interruption is a new root bound to the request's own
    result; its save is the request's, while an unrelated focus's save before it is not."""
    from ouroboros.owner_continue import claim_on_predecessor, successor_id
    from ouroboros.task_results import write_task_result

    _offer(door.root)
    handle = _request(door).json()["task_id"]
    write_task_result(door.root, handle, "running")
    write_task_result(door.root, handle, "cancelled", cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
    successor = successor_id(handle, "continue-nonce-1")
    claim_on_predecessor(door.root, handle, "continue-nonce-1", {
        "verb": "continue", "binding_version": 1, "predecessor_task_id": handle,
        "action_nonce": "continue-nonce-1", "successor_task_id": successor, "cause": "snapshot_restore"})
    status = {"running_sha": BASE, "checked_target_sha": TARGET}
    _ok(_save(_registry(tmp_path / "repo", door.root, task_id="wake-3"), "an unrelated focus's text"))
    assert ul.read_record(door.root)["author"]["requested"] is False
    assert ul.project_letter_for_panel(status, drive_root=door.root)["request"]["saved"] is False
    _assert_bound_writer(door, successor)
    refusal = _request(door)
    assert refusal.status_code == 503 and refusal.json()["reason"] == "task_status_unknown"
    _ok(_save(_registry(tmp_path / "repo", door.root, task_id=successor), "the continued description", expected=1))
    assert ul.read_record(door.root)["author"] == {"task_id": successor, "model": "", "requested": True}
    request = ul.project_letter_for_panel(status, drive_root=door.root)["request"]
    assert (request["task_id"], request["status"], request["saved"]) == (handle, "unknown", True)
    assert len(door.pending) == 1


@pytest.mark.parametrize("terminal", ["completed", "cancelled"])
def test_an_admitted_continue_holds_write_and_its_end_releases_it(door, tmp_path, terminal):
    """Both recorded ends of Continue identify the current author; old physical history stays intact."""
    from ouroboros.owner_continue import binding_sha, claim_on_predecessor, mark_claim_admitted, successor_id
    from ouroboros.task_results import load_task_result, write_task_result

    _offer(door.root)
    handle = _request(door).json()["task_id"]
    door.pending.clear()
    write_task_result(door.root, handle, "cancelled", cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
    successor = successor_id(handle, "continue-live")
    binding = {"verb": "continue", "binding_version": 1, "predecessor_task_id": handle,
               "action_nonce": "continue-live", "successor_task_id": successor, "cause": "snapshot_restore"}
    claim_on_predecessor(door.root, handle, "continue-live", binding)
    write_task_result(door.root, successor, "running", root_task_id=successor, delegation_role="root",
                      continuation_admission={"binding": binding, "binding_sha256": binding_sha(binding)})
    mark_claim_admitted(door.root, handle, "continue-live")
    status = {"running_sha": BASE, "checked_target_sha": TARGET}
    request = ul.project_letter_for_panel(status, drive_root=door.root)["request"]
    assert _request(door).status_code == 409 and not door.pending
    assert (request["task_id"], request["current_task_id"], request["status"]) == (handle, successor, "running")
    # Both persistent read failure in the shared Continue owner and failure after it confirmed the link
    # retain the known task identity and must not authorize a second author over the predecessor's end.
    from unittest.mock import patch

    for fail_after_admission in (False, True):
        reads = 0

        def unreadable_successor(root, task_id, **kwargs):
            nonlocal reads
            if task_id == successor:
                reads += 1
                if not fail_after_admission or reads % 2 == 0:
                    raise OSError("temporary successor read failure")
            return load_task_result(root, task_id, **kwargs)

        with patch("ouroboros.task_results.load_task_result", unreadable_successor):
            request = ul.project_letter_for_panel(status, drive_root=door.root)["request"]
            known_id = successor if fail_after_admission else handle
            assert (request["task_id"], request["current_task_id"], request["status"]) == (handle, known_id, "unknown")
            refusal = _request(door)
            assert refusal.status_code == 503 and refusal.json()["task_id"] == known_id and not door.pending
    _ok(_save(_registry(tmp_path / "repo", door.root, task_id=successor), "continued prose"))
    _finish(door.root, successor, terminal)
    request = ul.project_letter_for_panel(status, drive_root=door.root)["request"]
    assert (request["status"], request["saved"]) == (terminal, True)
    assert load_task_result(door.root, handle, strict=True)["status"] == "cancelled"
    assert _request(door, mode="rewrite").status_code == 200


def test_a_retained_range_rewrite_is_told_whose_material_and_facts_are_stored(door):
    """A..B was described, then a check replaced the one stored material and check facts with B..C.
    Rewriting A..B names neither as its own and gives A..B's repository recipe; a request for B..C
    gets both, with the reader's own budget."""
    _offer(door.root, base=TARGET, target=NEWER, state="ready", text="about a..b", revision=1, key=_key(),
           author={"task_id": "t", "model": "m", "requested": False},
           qualification={"base_sha": TARGET, "target_sha": NEWER, "commits": []})
    handle = _request(door, mode="rewrite").json()["task_id"]
    text = door.pending[0]["text"]
    for part in (f"The stored update material covers {TARGET}..{NEWER}, not this range",
                 f"git log --format='%H %s%n%n%b' {BASE}..{TARGET}", f'base="{BASE}", head="{TARGET}"',
                 f"No check facts for this range are recorded (the recorded ones cover {TARGET}..{NEWER})."):
        assert part in text, part
    assert 'kind="update_material"' not in text and 'select="qualification"' not in text
    _finish(door.root, handle, "completed")
    _request(door, mode="write", base=TARGET, target=NEWER)
    newer = door.pending[1]["text"]
    assert 'kind="update_material", select="text", max_bytes=4321)' in newer and ul.CHECK_FACTS in newer
    assert "not this range" not in newer and "No check facts" not in newer


@pytest.mark.parametrize("overlap", ["check_during_save", "save_during_check"])
def test_late_continue_finishes_its_replaced_request_and_cannot_save_for_the_next_one(
        door, history_repo, monkeypatch, overlap):  # noqa: F811
    from ouroboros import task_results
    from ouroboros.owner_continue import binding_sha, claim_on_predecessor, mark_claim_admitted, successor_id
    from tests.test_update_letter_refresh import _earlier_and_offered

    repo, base = history_repo["repo"], history_repo["c4"]
    earlier, merged = _earlier_and_offered(repo, base, "merged_side")
    middle = _git(repo, "rev-parse", f"{merged}^1")
    git = _capture_for(repo)
    _offer(door.root, base, earlier, material=None)
    first = _request(door, base=base, target=earlier).json()["task_id"]
    door.pending.pop()
    task_results.write_task_result(door.root, first, "cancelled",
                                   cancel_origin={"source": "snapshot_restore", "reason": "server_shutdown"})
    status = _checked(monkeypatch, base=base, target=middle, channel="development", ref="managed/ouroboros")
    monkeypatch.setattr(ul, "_default_git", lambda *_: git)
    second = _describe(door).json()
    assert second["status"] == "queued" and second["task_id"] != first
    assert ul.legal_ranges(ul.read_record(door.root)) == [second["key"]]
    again = ul.refresh_after_check(status, drive_root=door.root, git=git)
    assert earlier not in again["range_witness"]["inside"]

    nonce = "continue-after-another-check"
    actor = successor_id(first, nonce)
    binding = {"verb": "continue", "binding_version": 1, "predecessor_task_id": first,
               "action_nonce": nonce, "successor_task_id": actor, "cause": "snapshot_restore"}
    claim_on_predecessor(door.root, first, nonce, binding)
    task_results.write_task_result(door.root, actor, "running", root_task_id=actor,
                                   continuation_admission={"binding": binding, "binding_sha256": binding_sha(binding)})
    mark_claim_admitted(door.root, first, nonce)
    writer = _registry(repo, door.root, task_id=actor)
    path = ul.record_path(door.root)
    before = path.read_bytes()
    assert _save(writer, "the other package", base=base, target=middle).status == "blocked"
    assert path.read_bytes() == before

    read = task_results.load_task_result
    for unreadable in (actor, first):
        def fail_one(root, tid, **kwargs):
            if tid == unreadable:
                raise OSError("temporary read failure")
            return read(root, tid, **kwargs)

        with monkeypatch.context() as failure:
            failure.setattr(task_results, "load_task_result", fail_one)
            refused = _save(writer, "identity unknown", base=base, target=middle)
            assert refused.status == "error" and "original request" in refused.text
            assert path.read_bytes() == before

    latest = {**status, "running_sha": base, "latest_sha": merged, "checked_target_sha": merged,
              "update_channel": "stable", "target_ref": "managed/main"}

    def save_original():
        return _ok(_save(writer, "the original package", base=base, target=earlier))["key"]

    if overlap == "check_during_save":
        # Middle excludes the earlier tip. While the writer reads Git, Check records a merge that includes it.
        probes = []

        def advance_during_git(cmd):
            if cmd[:4] == ["git", "merge-base", "--is-ancestor", earlier]:
                probes.append(cmd[-1])
                if probes == [middle]:
                    ul.refresh_after_check(latest, drive_root=door.root, git=git)
            return git(cmd)

        monkeypatch.setattr(ul, "_default_git", lambda *_: advance_during_git)
        assert save_original() == _key(base, earlier)
        assert probes == [middle, merged, base]
    else:
        # The writer saves after Check has collected its material but before it publishes its facts.
        from ouroboros import update_qualification

        read_reds = update_qualification.post_merge_reds
        writes = []

        def save_before_check_write(url):
            writes.append(save_original())
            return read_reds(url)

        monkeypatch.setattr(update_qualification, "post_merge_reds", save_before_check_write)
        ul.refresh_after_check(latest, drive_root=door.root, git=git)
        assert writes == [_key(base, earlier)]
    record = ul.read_record(door.root)
    assert record["author"]["requested"] and record["request"]["task_id"] == second["task_id"]
    assert record.get("request_saved") != second["task_id"]
    assert record["checked_key"] == _key(base, merged) and record["range_witness"]["inside"][earlier] is True
    assert earlier not in {commit["sha"] for commit in record["qualification"]["commits"]}
    letter = ul.project_letter_for_panel(latest, drive_root=door.root)
    assert (letter["key"], letter["target_in_offer"], letter["description_current"]) == (_key(base, earlier), True, False)
    next_writer = _registry(repo, door.root, task_id=second["task_id"])
    assert "revision conflict" in _save(next_writer, "the second package", base=base, target=middle).text
    assert _ok(_save(next_writer, "the second package", base=base, target=middle, expected=1))["key"] == second["key"]
    assert ul.read_record(door.root)["request_saved"] == second["task_id"]


def test_api_task_metadata_cannot_create_an_extra_writable_range(door, tmp_path):
    from ouroboros.task_results import write_task_result

    _offer(door.root)
    task_id = "manual-writer"
    meta = {"update_description": {"task_id": task_id, "key": _key(BASE, NEWER)}}
    write_task_result(door.root, task_id, "running", metadata=meta, api_admission={"status": "accepted", "token": "t"})
    writer = _registry(tmp_path / "repo", door.root, task_id=task_id, task_metadata=meta)
    assert _save(writer, "unoffered", target=NEWER).status == "blocked"
    assert _ok(_save(writer, "independent description"))["key"] == _key()
    assert ul.read_record(door.root)["author"]["requested"] is False


# --- Check and describe: one press, the server's own check, at most one task ---------------


def test_empty_store_failed_facts_refuses_until_a_check_can_record_the_request(door, tmp_path, monkeypatch):
    """No _offer: a clean install must not admit an invisible, unsaveable writer after a failed fact write.
    Repeating while facts still fail admits nothing; a successful explicit check then permits one save."""
    _checked(monkeypatch)
    assert ul.read_record(door.root) is None

    def unrecorded(*_args, **_kwargs):
        raise RuntimeError("the check's facts were not written")

    with monkeypatch.context() as failure:
        failure.setattr(ul, "_record_check", unrecorded)
        for _ in range(2):
            response = _describe(door)
            assert response.status_code == 503 and response.json()["reason"] == "request_not_recorded"
            assert "Check and describe again" in response.json()["error"]
            assert door.pending == [] and ul.read_record(door.root) is None
    response = _describe(door)
    assert response.status_code == 200, response.text
    task_id = response.json()["task_id"]
    assert response.json()["status"] == "queued"
    assert ul.read_record(door.root)["request"]["task_id"] == task_id
    assert _describe(door).json()["status"] == "writing" and len(door.pending) == 1
    saved = _ok(_save(_registry(tmp_path / "repo", door.root, task_id=task_id), "The first update description."))
    assert saved["revision"] == 1 and ul.read_record(door.root)["author"]["requested"] is True
    assert _describe(door).json()["status"] == "current" and len(door.pending) == 1


@pytest.mark.parametrize("broken", [b'{"text":"kept"', b'[]', b'{"text":"kept"}', b'{"key":{}}',
                                    json.dumps({"key": _key(), "revision": "unknown"}).encode()])
def test_malformed_existing_letter_is_never_replaced_by_a_check_or_request(door, monkeypatch, broken):
    _checked(monkeypatch)
    path = ul.record_path(door.root)
    absent = door.client.get("/api/update/status").json()
    assert absent["letter"] is None and not absent.get("letter_unavailable")
    path.write_bytes(broken)
    for response in (door.client.get("/api/update/status"), door.client.post("/api/update/check")):
        assert response.status_code == 200
        status = response.json()
        assert status["letter"] is None and status["letter_unavailable"] is True
        assert status["safe_to_apply"] and status["checked_target_sha"] == TARGET
    assert path.read_bytes() == broken
    for press in (_request, _describe):
        response = press(door)
        assert response.status_code == 503 and response.json()["reason"] == "request_not_recorded"
        assert path.read_bytes() == broken and not door.pending


@pytest.mark.parametrize("baseline_fails", [False, True])
def test_latest_pins_the_executing_source_independently_of_after_update(door, monkeypatch, baseline_fails):
    _checked(monkeypatch, base=NEWER, running=BASE)

    def unavailable():
        raise OSError("unreadable generation facts")

    monkeypatch.setattr("ouroboros.update_generation_facts.projection", unavailable)
    if baseline_fails:
        monkeypatch.setattr("ouroboros.server_process.server_source_baseline", unavailable)
    status = door.client.get("/api/update/status").json()
    assert status["running_sha"] == ("" if baseline_fails else BASE)
    assert status["current_sha"] == NEWER and status["after_update"] is None
    response = _describe(door)
    if baseline_fails:
        assert response.status_code == 409 and response.json()["reason"] == "range_unavailable"
        assert not door.pending
    else:
        assert response.json()["status"] == "queued"
        assert door.pending[0]["metadata"]["update_description"]["key"] == _key(BASE, TARGET)


def test_a_locked_reread_failure_leaves_the_letter_and_its_request_whole(door, monkeypatch):
    _offer(door.root, state="ready", text="previous description", revision=3)
    handle = _request(door, mode="rewrite").json()["task_id"]
    path = ul.record_path(door.root)
    before = path.read_bytes()
    read = Path.read_text
    reads = 0

    def fail_second(target, *args, **kwargs):
        nonlocal reads
        if target == path:
            reads += 1
            if reads == 2:
                raise PermissionError("temporarily unreadable")
        return read(target, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", fail_second)
    status = _checked(monkeypatch, available=False)
    assert ul.refresh_after_check(status, drive_root=door.root)["text"] == "previous description"
    assert reads >= 2 and path.read_bytes() == before
    reads = 0
    with pytest.raises(ul.RecordUnreadable):
        ul.save_description("new description", BASE, TARGET, 3, author={"task_id": handle},
                            drive_root=door.root, git=_versions)
    assert path.read_bytes() == before


def test_missing_receipt_checks_the_admitted_queue_row_before_allowing_another_writer(door, monkeypatch):
    from supervisor import queue, task_admission

    def unavailable(*args, **kwargs):
        raise OSError("receipt store unavailable during admission")

    _offer(door.root)
    status = _checked(monkeypatch)
    with monkeypatch.context() as failure:
        failure.setattr(task_admission, "write_task_result", unavailable)
        failure.setattr(task_admission, "load_task_result", unavailable)
        unconfirmed = _request(door)
    handle = unconfirmed.json()["task_id"]  # this press's own writer, neither accepted nor refused: its id is kept
    assert unconfirmed.status_code == 503 and unconfirmed.json()["admission_outcome"] == "unconfirmed"
    assert unconfirmed.json()["reason"] == "task_status_unknown"
    # A queued row without its receipt reads unknown, never scheduled by its presence alone; GET and the next press
    # keep its id, and the next press is refused over it without a new task.
    view = ul.project_letter_for_panel(status, drive_root=door.root)["request"]
    assert (view["task_id"], view["status"]) == (handle, "unknown")
    assert door.client.get("/api/update/status").json()["letter"]["request"]["status"] == "unknown"
    refused = _describe(door)
    assert refused.status_code == 503 and refused.json()["reason"] == "task_status_unknown"
    assert refused.json()["task_id"] == handle and "admission_outcome" not in refused.json() and len(door.pending) == 1
    queue.RUNNING[handle] = {"task": door.pending.pop()}
    assert _request(door).json()["task_status"] == "running" and not door.pending
    del queue.RUNNING[handle]
    with monkeypatch.context() as failure:
        failure.setattr(queue, "owns_live_queue", lambda root: False)
        assert _request(door).json()["reason"] == "task_status_unknown"
    assert ul.project_letter_for_panel(status, drive_root=door.root)["request"]["status"] == "missing"
    assert _request(door).json()["status"] == "queued" and len(door.pending) == 1


def test_a_control_s_pending_seed_of_the_writer_reads_unknown_and_keeps_its_id(door, monkeypatch):
    """#2799: a control's ``pending`` seed of the writer (made while its durable admission still wrote) is never its
    receipt: GET reads that writer's id as unknown, never ``scheduled``, and the next press is refused over it with
    that id kept and no new task."""
    from ouroboros.task_results import write_task_result

    original = {"task_id": "seeded", "key": _key(), "mode": "write"}
    _offer(door.root, request=original)
    _checked(monkeypatch)
    write_task_result(door.root, "seeded", "scheduled", chat_id=1, host_admission={"token": "t", "status": "pending"})
    projected = door.client.get("/api/update/status").json()["letter"]["request"]
    assert (projected["task_id"], projected["status"]) == ("seeded", "unknown")
    response = _describe(door)
    assert response.status_code == 503 and response.json()["reason"] == "task_status_unknown"
    assert response.json()["task_id"] == "seeded" and "admission_outcome" not in response.json() and not door.pending
    assert ul.read_record(door.root)["request"] == original


def test_a_writer_row_still_held_for_its_receipt_reads_unknown_until_that_hold_ends(door, monkeypatch):
    """#2799: the writer's scheduled card can carry its admission's own accepted receipt while this queue still holds
    the writer's row for that receipt (read back unknown, or held past a returning stop's list): GET reads that id as
    unknown, never scheduled, and the next press is refused over it with that id kept and no new task. Once the hold
    ends the same card reads scheduled and the press finds that writer at work."""
    from ouroboros.task_results import write_task_result
    from supervisor import queue
    from supervisor.task_admission import ADMISSION_RECEIPT_HOLD

    original = {"task_id": "held", "key": _key(), "mode": "write"}
    _offer(door.root, request=original)
    status = _checked(monkeypatch)
    write_task_result(door.root, "held", "scheduled", chat_id=1, host_admission={"token": "t", "status": "accepted"})
    row = {"id": "held", "type": "task", "chat_id": 1, "text": "describe", ADMISSION_RECEIPT_HOLD: "t"}
    door.pending.append(row)
    projected = door.client.get("/api/update/status").json()["letter"]["request"]
    assert (projected["task_id"], projected["status"]) == ("held", "unknown")
    response = _describe(door)
    assert response.status_code == 503 and response.json()["reason"] == "task_status_unknown"
    assert response.json()["task_id"] == "held" and door.pending == [row]
    with queue._queue_lock:
        row.pop(ADMISSION_RECEIPT_HOLD)  # its own receipt read accepted (``queue.release_read_receipts``)
    assert ul.project_letter_for_panel(status, drive_root=door.root)["request"]["status"] == "scheduled"
    assert _describe(door).json()["status"] == "writing" and door.pending == [row]
    assert ul.read_record(door.root)["request"] == original


@pytest.mark.parametrize("custody", ["withdrawing", "stop_intent", "intents_unreadable", "card_meanwhile"])
def test_a_cardless_writer_out_of_the_queue_is_missing_only_once_nothing_decides_it(door, monkeypatch, custody):
    """#2799: a writer id in no queue row and without a card is ``missing`` only once nothing still decides it: not
    while its admission's withdrawal is being saved (``queue.WITHDRAWING``), nor while a Stop that took its row holds
    its active intent (claimed before that removal, settled only after its terminal card) or that projection cannot be
    read; a card that landed before an intent's settlement is read after the intent. Each reads unknown and refuses the
    press with that id kept; once settled, the writer reads as it is and a later explicit request is admitted."""
    from ouroboros import cancel_intents
    from supervisor import queue

    original = {"task_id": "gone", "key": _key(), "mode": "write"}
    _offer(door.root, request=original)
    status = _checked(monkeypatch)
    real = cancel_intents.active_intents

    def intents(root, **kwargs):  # what a Stop of the writer's row leaves for the next strict read
        if custody == "intents_unreadable" and kwargs.get("strict"):
            raise OSError("cancel-intent projection unreadable")
        if custody == "card_meanwhile":  # the Stop wrote its terminal card, then settled, just before this read
            _finish(door.root, "gone", "cancelled")
        found = real(root, **kwargs)
        return {**found, "gone": {"state": "claimed"}} if custody == "stop_intent" else found

    with monkeypatch.context() as deciding:
        if custody == "withdrawing":
            deciding.setitem(queue.WITHDRAWING, "gone", "its-admission")
        else:
            deciding.setattr(cancel_intents, "active_intents", intents)
        assert ul.project_letter_for_panel(status, drive_root=door.root)["request"]["status"] == "unknown"
        if custody != "card_meanwhile":  # its card stays absent: the press is refused over the same id
            refused = _describe(door)
            assert refused.status_code == 503 and refused.json()["reason"] == "task_status_unknown"
            assert refused.json()["task_id"] == "gone" and not door.pending
    expected = "cancelled" if custody == "card_meanwhile" else "missing"
    assert ul.project_letter_for_panel(status, drive_root=door.root)["request"]["status"] == expected
    assert _request(door).json()["status"] == "queued" and len(door.pending) == 1


@pytest.mark.parametrize("snapshot", [b"{", b"[]", b"{}", b'{"pending":null,"running":[]}',
                                      b'{"pending":[{"task":{"id":"retained"}}],"running":[]}', "io_error"])
def test_pre_restore_queue_uncertainty_keeps_the_description_writer(door, monkeypatch, snapshot):
    from supervisor import queue

    original = {"task_id": "retained", "key": _key(), "mode": "write"}
    _offer(door.root, request=original)
    _checked(monkeypatch)
    path = queue.QUEUE_SNAPSHOT_PATH
    path.write_bytes(snapshot if isinstance(snapshot, bytes) else b'{"pending":[],"running":[]}')
    read = Path.read_text

    def read_snapshot(target, *args, **kwargs):
        if snapshot == "io_error" and target == path:
            raise PermissionError("snapshot temporarily unreadable")
        return read(target, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(Path, "read_text", read_snapshot)
        projected = door.client.get("/api/update/status").json()["letter"]["request"]
        assert (projected["task_id"], projected["status"]) == ("retained", "unknown")
        response = _describe(door)
        assert response.status_code == 503 and response.json()["reason"] == "task_status_unknown"
        assert not door.pending and ul.read_record(door.root)["request"] == original
    path.write_bytes(b'{"pending":[],"running":[]}')
    assert door.client.get("/api/update/status").json()["letter"]["request"]["status"] == "missing"
    assert _describe(door).json()["status"] == "queued" and len(door.pending) == 1


def test_request_compare_failure_never_admits_or_erases_the_newer_record(door, monkeypatch):
    _offer(door.root, state="ready", text="kept description", revision=2)
    _checked(monkeypatch)
    lock = ul._record_lock
    newer = {"task_id": "another-request", "key": _key(), "mode": "rewrite", "revision_at_request": 2}

    def changed(drive_root):
        record = ul.read_record(drive_root)
        ul.atomic_write_json(ul.record_path(drive_root), {**record, "request": newer})
        return lock(drive_root)

    monkeypatch.setattr(ul, "_record_lock", changed)
    response = _request(door, mode="rewrite")
    assert response.status_code == 503 and response.json()["reason"] == "request_not_recorded"
    record = ul.read_record(door.root)
    assert record["request"] == newer and record["text"] == "kept description" and record["revision"] == 2
    assert door.pending == []


def test_check_and_describe_asks_once_for_the_range_its_own_check_found(door, tmp_path, monkeypatch):
    """The press's check owns the range, all four fields, even when its facts were not recorded and the record still
    names an earlier range (a failed fact write returns the old record); the request then reads the range in the
    repository and the saved text of the same base as a possible start. A press while that task can save, a passive
    read and a boot-like check admit nothing; its save lands, and once saved its text is the answer although the
    task is still finishing."""
    _offer(door.root, state="ready", text="about a..b", revision=1, author={"task_id": "t", "model": "m", "requested": False})
    stale = ul.read_record(door.root)["checked_key"]
    found = {**_key(BASE, NEWER), "update_channel": "development", "target_ref": "managed/ouroboros"}
    _checked(monkeypatch, BASE, NEWER, channel="development", ref="managed/ouroboros")

    def unrecorded(*_args, **_kwargs):
        raise RuntimeError("the check's facts were not written")

    monkeypatch.setattr(ul, "_record_check", unrecorded)
    first = _describe(door)
    assert first.status_code == 200, first.text
    body = first.json()
    assert (body["status"], body["key"], body["checked_key"]) == ("queued", found, found)
    assert body["update"]["check_ok"] is True and body["update"]["checked_target_sha"] == NEWER
    [task] = door.pending
    assert task["id"] == body["task_id"] and task["metadata"]["update_description"]["key"] == found
    assert ul.read_record(door.root)["checked_key"] == stale, "the record never named the range it was asked for"
    for part in (f"{BASE}..{NEWER}", f"The saved description covers another range ({BASE}..{TARGET})",
                 f"If {TARGET} is an ancestor of {NEWER}, that text plus the commits {TARGET}..{NEWER}",
                 f"The stored update material covers {BASE}..{TARGET}, not this range",
                 f'base="{BASE}", head="{NEWER}"', "expected_revision=1"):
        assert part in task["text"], part
    assert door.frames == ["update_progress_changed"] * 2, "the check and the admission each tell every window"
    again = _describe(door).json()
    assert (again["status"], again["task_id"], again["key"]) == ("writing", body["task_id"], found)
    assert len(door.pending) == 1
    assert door.client.get("/api/update/status").status_code == 200
    ul.refresh_after_check({"check_ok": True, "available": True, "running_sha": BASE, "current_sha": BASE,
                            "latest_sha": NEWER, "update_channel": "development", "target_ref": "managed/ouroboros"},
                           drive_root=door.root)
    assert len(door.pending) == 1, "reads and automatic checks never ask for prose"
    _ok(_save(_registry(tmp_path / "repo", door.root, task_id=body["task_id"]), "what a..c brings", target=NEWER,
              expected=1))
    assert ul.read_record(door.root)["author"]["requested"] is True
    saved = _describe(door).json()
    assert (saved["status"], saved["key"], len(door.pending)) == ("current", found, 1)
    letter = saved["update"]["letter"]
    assert letter["request"]["saved"] is True and letter["checked_key"] == stale
    assert (letter["key"], letter["description_current"], letter["text"]) == (found, True, "what a..c brings")


@pytest.mark.parametrize(("mode", "save_by", "found"), [
    ("latest", "previous", TARGET), ("latest", "independent", TARGET),
    ("latest", "previous", NEWER), ("rewrite", "previous", TARGET)])
def test_save_during_writer_observation_decides_admission_and_revision(door, monkeypatch, mode, save_by, found):
    _offer(door.root)
    previous = _request(door).json()["task_id"]
    _checked(monkeypatch, target=found)
    observe = ul._request_view
    saved = []

    def finish_then_observe(record, drive_root, *, with_status):
        if ul._REQUEST_FLIGHT.locked() and not saved:
            author = previous if save_by == "previous" else "independent"
            saved.append(ul.save_description("Written while checking.", BASE, TARGET, 0,
                author={"task_id": author}, drive_root=door.root, git=_versions))
            _finish(door.root, previous, "completed")
        return observe(record, drive_root, with_status=with_status)

    monkeypatch.setattr(ul, "_request_view", finish_then_observe)
    response = _describe(door) if mode == "latest" else _request(door, mode)
    assert response.status_code == 200, response.text
    assert [row["outcome"] for row in saved] == ["saved"]
    if mode == "latest" and found == TARGET:
        assert response.json()["status"] == "current"
        assert [task["id"] for task in door.pending] == [previous]
        assert ul.read_record(door.root)["request"]["task_id"] == previous
    else:
        assert response.json()["status"] == "queued"
        _, task = door.pending
        request = task["metadata"]["update_description"]
        assert request == ul.read_record(door.root)["request"]
        assert request["revision_at_request"] == 1 and request["key"] == _key(BASE, found)
        assert "expected_revision=1" in task["text"]
        assert ul.save_description("The newly requested text.", BASE, found, request["revision_at_request"],
            author={"task_id": task["id"]}, drive_root=door.root, git=_versions)["outcome"] == "saved"


def test_check_and_describe_finishes_the_package_it_found_before_asking_for_a_newer_one(door, monkeypatch):
    """B is being written when a check finds C: the press answers with B's task and range beside C, neither cancels
    nor replaces B nor queues a catch-up; B's own save still lands; only a press after B's task ends asks for C."""
    _offer(door.root)
    _checked(monkeypatch, BASE, TARGET)
    older = _describe(door).json()
    assert older["status"] == "queued" and older["key"]["target_sha"] == TARGET
    _checked(monkeypatch, BASE, NEWER)
    found = _describe(door).json()
    assert (found["status"], found["task_id"], found["key"]["target_sha"], found["checked_key"]["target_sha"]) == (
        "writing", older["task_id"], TARGET, NEWER)
    assert [t["id"] for t in door.pending] == [older["task_id"]]
    assert ul.read_record(door.root)["request"]["task_id"] == older["task_id"]
    _assert_bound_writer(door, older["task_id"])
    assert ul.save_description("what a..b brings", BASE, TARGET, 0, author={"task_id": older["task_id"], "model": "m"},
                               drive_root=door.root)["outcome"] == "saved"
    assert _describe(door).json()["status"] == "writing", "its task still holds the door after its save"
    _finish(door.root, older["task_id"], "completed")
    newer = _describe(door).json()
    assert newer["status"] == "queued" and newer["task_id"] != older["task_id"] and newer["key"] == _key(BASE, NEWER)
    assert len(door.pending) == 2 and f"{BASE}..{NEWER}" in door.pending[1]["text"]


def _assert_bound_writer(door, actor):
    """Another offered SHA pair is legal for independent work but cannot fulfill this request."""
    record = ul.read_record(door.root)
    path = ul.record_path(door.root)
    ul.atomic_write_json(path, {**record, "checked_key": _key(BASE, NEWER)})
    before = path.read_bytes()
    wrong = ul.save_description("wrong package", BASE, NEWER, record.get("revision", 0),
                                author={"task_id": actor}, drive_root=door.root, git=_versions)
    assert wrong["outcome"] == "range_not_offered" and wrong["legal_ranges"] == [record["request"]["key"]]
    assert path.read_bytes() == before


def test_requested_save_keeps_its_channel_and_ref_when_the_same_pair_is_offered_elsewhere(door, monkeypatch):
    _offer(door.root)
    _checked(monkeypatch)
    asked = _describe(door).json()
    _checked(monkeypatch, channel="development", ref="managed/ouroboros")
    assert _describe(door).json()["checked_key"]["target_ref"] == "managed/ouroboros"
    saved = ul.save_description("the requested package", BASE, TARGET, 0, author={"task_id": asked["task_id"]},
                                drive_root=door.root, git=_versions)
    assert saved["key"] == asked["key"] == _key()
    manual = ul.save_description("independent account", BASE, TARGET, 1, author={"task_id": "other"},
                                 drive_root=door.root, git=_versions)
    assert manual["key"] == {**_key(), "update_channel": "development", "target_ref": "managed/ouroboros"}


def test_text_of_the_found_range_is_reused_and_never_hides_another_live_writer(door, monkeypatch):
    """Saved text of the range found is the answer, with no task. When it was saved by other work while the owner's
    request for an earlier range still runs, the answer stays current and the status the press returns still shows
    that writer; its late save is refused by the revision every writer compares."""
    _offer(door.root, state="ready", text="about a..b", revision=1, author={"task_id": "t", "model": "m", "requested": False})
    _checked(monkeypatch, BASE, TARGET)
    reused = _describe(door).json()
    assert (reused["status"], reused["key"], door.pending) == ("current", _key(), [])
    writer = _request(door, mode="rewrite").json()["task_id"]
    _checked(monkeypatch, BASE, NEWER)
    assert _describe(door).json()["status"] == "writing", "its check records a..c; the rewrite still holds the door"
    assert ul.save_description("about a..c", BASE, NEWER, 1, author={"task_id": "wake-1", "model": "m"},
                               drive_root=door.root)["outcome"] == "saved"
    shown = _describe(door).json()
    assert (shown["status"], shown["key"]) == ("current", _key(BASE, NEWER))
    assert [t["id"] for t in door.pending] == [writer]
    assert (shown["update"]["letter"]["request"]["task_id"], shown["update"]["letter"]["request"]["status"]) == (
        writer, "scheduled")
    late = ul.save_description("about a..b, again", BASE, TARGET, 1, author={"task_id": writer, "model": "m"},
                               drive_root=door.root)
    assert late["outcome"] == "revision_conflict" and ul.read_record(door.root)["text"] == "about a..c"


def test_check_and_describe_admits_nothing_without_a_completed_check_or_an_exact_update(door, monkeypatch):
    """A failed check, a level one and an update whose exact range cannot be named ask for nothing; a malformed
    body is refused before any check; a refused admission leaves the record as it was."""
    _offer(door.root)
    before = ul.record_path(door.root).read_bytes()
    _checked(monkeypatch, check_ok=False)
    failed = _describe(door)
    assert failed.status_code == 200 and failed.json()["status"] == "check_failed"
    assert failed.json()["update"]["check_ok"] is False and failed.json()["checked_key"] is None
    assert door.frames == [] and ul.record_path(door.root).read_bytes() == before
    _checked(monkeypatch, available=False)
    assert _describe(door).json()["status"] == "no_update"
    _checked(monkeypatch, running="")
    unknown = _describe(door)
    assert unknown.status_code == 409 and unknown.json()["reason"] == "range_unavailable"
    assert door.client.post("/api/update/description", json={"mode": "latest", "base_sha": BASE}).status_code == 400
    _checked(monkeypatch)
    door.pool.update(available=False, disabled_reason="worker_readiness_exhausted")
    refused = _describe(door)
    assert refused.status_code == 503 and refused.json()["reason"] == "worker_readiness_exhausted"
    assert door.pending == [] and "request" not in ul.read_record(door.root)
    # A record that stays locked refuses before any admission, and says so with its own reason.
    door.pool.update(available=True, disabled_reason="")

    def locked(*_args, **_kwargs):
        raise ul.RecordBusy("the update description record stayed locked")

    monkeypatch.setattr(ul, "_record_lock", locked)
    busy = _describe(door)
    assert busy.status_code == 503 and busy.json()["reason"] == "record_busy" and door.pending == []


def test_a_page_closed_during_check_and_describe_cancels_only_its_wait(door, monkeypatch):
    """The window leaves while the check runs: its request's await is cancelled, and the server's one worker thread
    still finishes the admission and tells every client, so a reopened window finds the writer."""
    import threading

    import supervisor.git_ops as git_ops
    from starlette.requests import Request

    from ouroboros.gateway import control

    _offer(door.root)
    status = _checked(monkeypatch)
    entered, release = threading.Event(), threading.Event()

    def slow_check(fetch, **_):
        entered.set()
        assert release.wait(30), "the check was never released"
        return dict(status)

    monkeypatch.setattr(git_ops, "compute_managed_update_status", slow_check)

    async def press_then_leave():
        body = json.dumps({"mode": "latest"}).encode()

        async def receive():
            return {"type": "http.request", "body": body, "more_body": False}

        scope = {"type": "http", "method": "POST", "path": "/api/update/description", "headers": [], "query_string": b""}
        waiting = asyncio.ensure_future(control.api_update_description(Request(scope, receive)))
        assert await asyncio.to_thread(entered.wait, 30)
        waiting.cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiting
        release.set()  # the check returns after the window left; closing the loop waits for its thread

    asyncio.run(press_then_leave())
    [task] = door.pending
    assert ul.read_record(door.root)["request"]["task_id"] == task["id"]
    assert door.frames == ["update_progress_changed"] * 2


def test_two_windows_pressing_check_and_describe_at_once_admit_one_task(door, monkeypatch):
    """Both checks finish before either press asks; the request flight serializes the rest: one task, and the other
    press answers with that task (two windows, or a double press)."""
    import threading

    import supervisor.git_ops as git_ops

    from ouroboros.gateway import control

    _offer(door.root)
    status = _checked(monkeypatch)
    both_checked = threading.Barrier(2, timeout=30)

    def together(fetch, **_):
        both_checked.wait()
        return dict(status)

    monkeypatch.setattr(git_ops, "compute_managed_update_status", together)
    outcomes = []
    windows = [threading.Thread(target=lambda: outcomes.append(control._describe_latest()[1])) for _ in range(2)]
    for window in windows:
        window.start()
    for window in windows:
        window.join(60)
    assert sorted(outcome["outcome"] for outcome in outcomes) == ["queued", "writing"]
    [task] = door.pending
    assert {outcome["task_id"] for outcome in outcomes} == {task["id"]}


def _describe_offer(door, key=None):
    """Describe this update: the four fields of the offer the panel shows."""
    return door.client.post("/api/update/description", json={"mode": "offer", **(key or _key())})


def _read_only(monkeypatch, status):
    """The server after a successful check with no network: a passive read answers, a fetch would fail the test."""
    import supervisor.git_ops as git_ops

    reads = []

    def passive(fetch, **_):
        reads.append(fetch)
        assert not fetch, "Describe this update fetched"
        return dict(status)

    monkeypatch.setattr(git_ops, "compute_managed_update_status", passive)
    return reads


def _save_check_cache(root, status):
    from supervisor import state

    state.update_state_for(root, lambda live: live.update(managed_update_cache={
        **status, "checked_head_sha": status["current_sha"],
    }))


@pytest.mark.parametrize("unread", ["cached_tip", "running_sha", "recorded_offer"])
def test_describe_offer_distinguishes_unread_from_changed(door, monkeypatch, unread):
    _offer(door.root, state="ready", text="Previous description", revision=1,
           **({"checked_key": None} if unread == "recorded_offer" else {}))
    status = _checked(monkeypatch)
    if unread == "cached_tip":
        status.update(check_ok=None, available=False, latest_sha="", checked_target_sha="",
                      warnings=["status_error:The last checked update could not be read from local Git."])
    if unread == "running_sha":
        monkeypatch.setattr("ouroboros.server_process.server_source_baseline", lambda: "")
    _read_only(monkeypatch, status)
    before = ul.record_path(door.root).read_bytes()
    response = _describe_offer(door)
    assert response.status_code == 503 and response.json()["reason"] == "offer_unavailable", response.text
    assert door.pending == door.frames == [] and ul.record_path(door.root).read_bytes() == before


@pytest.mark.parametrize("target", [TARGET, NEWER])
def test_describe_offer_rechecks_the_cached_key_not_its_time(door, monkeypatch, target):
    _offer(door.root)
    shown = {**_checked(monkeypatch), "checked_at": "t1", "check_ok": None}
    _read_only(monkeypatch, shown)
    _save_check_cache(door.root, {**shown, "checked_at": "t2", "latest_sha": target})
    reply = _describe_offer(door)
    if target == TARGET:
        assert reply.status_code == 200 and reply.json()["status"] == "queued", reply.text
        assert len(door.pending) == 1
    else:
        assert reply.status_code == 409 and reply.json()["reason"] == "offer_changed", reply.text
        assert door.pending == []


def test_passive_status_and_describe_do_not_lazy_fetch_version(door, history_repo, tmp_path, monkeypatch):  # noqa: F811
    import supervisor.git_ops as git_ops
    from tests.test_update_letter import _git

    repo, base, target = (history_repo[k] for k in ("repo", "base", "c4"))
    _git(repo, "config", "uploadpack.allowFilter", "true")
    _git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    clone = tmp_path / "promisor"
    monkeypatch.delenv("GIT_NO_LAZY_FETCH", raising=False)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    _git(tmp_path, "clone", "--no-checkout", "--filter=blob:none", repo.as_uri(), str(clone))
    _git(clone, "checkout", "-b", "ouroboros", base)
    trace = tmp_path / "trace.jsonl"
    monkeypatch.setenv("GIT_TRACE2_EVENT", str(trace))
    version_blob = _git(repo, "rev-parse", f"{target}:VERSION")

    def missing_version():
        return f"?{version_blob}" in _git(clone, "rev-list", "--objects", "--all", "--missing=print").splitlines()

    assert missing_version(), "the clone must not already have the incoming VERSION blob"
    monkeypatch.setattr(git_ops, "current_repo_dir", lambda: clone)
    monkeypatch.setattr(git_ops, "current_drive_root", lambda: door.root)
    monkeypatch.setattr(git_ops, "_read_managed_repo_meta", lambda: {"managed_remote_name": "origin"})
    monkeypatch.setattr(git_ops, "managed_branch_defaults", lambda: ("ouroboros", "ouroboros-stable"))
    monkeypatch.setattr(git_ops, "_managed_update_target", lambda _: ("origin", "main", "origin/main"))
    monkeypatch.setattr("supervisor.git_ops_reset._foreign", lambda *_: "")
    monkeypatch.setattr("ouroboros.update_channels.get_update_channel", lambda: "development")
    monkeypatch.setattr("ouroboros.server_process.server_source_baseline", lambda: base)
    key = {**_key(base, target), "update_channel": "development", "target_ref": "origin/main"}
    _offer(door.root, base, target, key=key, checked_key=key)
    _save_check_cache(door.root, {**key, "latest_sha": target, "remote": "origin", "remote_branch": "main",
                                "current_sha": base, "checked_at": "2026-12-10T12:00:00+00:00"})
    trace.write_text("")
    before = _git(clone, "count-objects", "-v")
    read = door.client.get("/api/update/status")
    assert read.status_code == 200 and read.json()["available"] is True, read.text
    assert read.json()["latest_sha"] == target and read.json()["latest_version"] == ""
    assert door.client.get("/api/git/log").status_code == 200  # the adjacent Recovery list is also local
    published = _describe_offer(door, key)
    assert published.status_code == 200 and published.json()["status"] == "queued", published.text
    assert published.json()["update"]["latest_version"] == "" and len(door.pending) == 1
    assert _git(clone, "count-objects", "-v") == before and missing_version()

    def lazy_fetches():
        return [row for line in trace.read_text().splitlines() if (row := json.loads(line)).get("event") == "start"
                and "fetch" in row.get("argv", [])]

    assert not lazy_fetches()
    # Positive control: the same request outside the passive scope really hydrates the missing blob.
    assert git_ops.git_capture(["git", "show", f"{target}:VERSION"])[1] == "1.4.0"
    assert not missing_version() and lazy_fetches()


@pytest.mark.parametrize("describe", [False, True], ids=["check", "check-and-describe"])
@pytest.mark.parametrize(("expires", "remaining"), [("before-tag-index", 0), ("after-fetch", 0), ("after-fetch", 1),
                                                    ("after-fetch", 28)],
                         ids=["tag-index-unreconciled", "spent", "slow-read", "healthy"])
def test_manual_check_uses_only_its_remaining_git_time_for_promised_blobs(
        door, history_repo, tmp_path, monkeypatch, describe, expires, remaining, _no_git_for_versions):  # noqa: F811
    """The check's one Git ceiling, spent at two different places. Time that ends between the network fetch and the
    reconciliation of the managed tag index leaves the freshness of the feed unproven: the check does not succeed
    and no writer is admitted. Time that ends only after the whole fetch (tag index included) leaves a successful
    offer whose material could not be read; 1 s is spent by a slow promisor read, 28 s reads the promised blobs."""
    from supervisor import git_ops, git_ops_updates, update_source
    from tests.test_update_letter import _git

    repo, base, target = (history_repo[k] for k in ("repo", "base", "c4"))
    _git(repo, "config", "uploadpack.allowFilter", "true")
    _git(repo, "config", "uploadpack.allowAnySHA1InWant", "true")
    _git(repo, "branch", "seed", base)
    _git(repo, "branch", "ouroboros", target)
    clone = tmp_path / "promisor"
    monkeypatch.delenv("GIT_NO_LAZY_FETCH", raising=False)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    _git(tmp_path, "clone", "--single-branch", "--branch", "seed", "--filter=blob:none", repo.as_uri(), str(clone))
    _git(clone, "switch", "-c", "ouroboros")
    version, readme = (_git(repo, "rev-parse", f"{target}:{name}") for name in ("VERSION", "README.md"))
    monkeypatch.setattr(git_ops, "REPO_DIR", clone)
    monkeypatch.setattr(git_ops, "current_repo_dir", lambda: clone)
    monkeypatch.setattr(git_ops, "current_drive_root", lambda: door.root)
    monkeypatch.setattr(git_ops, "_read_managed_repo_meta", lambda: {
        "managed_remote_name": "origin", "managed_remote_url": repo.as_uri()})
    monkeypatch.setattr(git_ops, "managed_branch_defaults", lambda: ("ouroboros", "ouroboros-stable"))
    monkeypatch.setattr("supervisor.git_ops_reset._foreign", lambda *_: "")
    monkeypatch.setenv("OUROBOROS_UPDATE_CHANNEL", "development")
    monkeypatch.setattr("ouroboros.server_process.server_source_baseline", lambda: base)

    # Real file:// Check and a real promisor repository. Advance a private clock at the remote setup, and either
    # inside the fetch (before the tag index is reconciled) or when the whole real git_fetch_bounded has returned;
    # model slow README hydration at the tracked runner seam.
    clock = types.SimpleNamespace(now=0.0, monotonic=lambda: clock.now)
    monkeypatch.setattr(update_source, "time", clock)
    monkeypatch.setattr("ouroboros.gateway.control.time", clock)
    monkeypatch.setattr(git_ops_updates, "monotonic", clock.monotonic)
    monkeypatch.setattr(ul, "monotonic", clock.monotonic)
    monkeypatch.setattr(ul, "_default_git", _no_git_for_versions)
    monkeypatch.setattr("ouroboros.update_channels.get_managed_update_fetch_timeout_sec", lambda: 30)
    real_run = git_ops._run_git_process_bounded
    material_runs = []
    fetches = []

    def tracked(cmd, *, timeout, env, **kwargs):
        if cmd[1:2] == ["log"] and cmd[-1] == "README.md":
            material_runs.append(timeout)
            if remaining == 1:
                clock.now += timeout
                return git_ops.FETCH_TIMEOUT_RC, "", "simulated slow promisor transport"
        if cmd[1:2] == ["show"] and env.get("GIT_NO_LAZY_FETCH") != "1":
            material_runs.append(timeout)
        result = real_run(cmd, timeout=timeout, env=env, **kwargs)
        if cmd[1:3] == ["remote", "set-url"]:
            clock.now = 2.0
        if "fetch" in cmd and "--refmap=" in cmd:
            assert result[0] == 0, result
            missing = _git(clone, "rev-list", "--objects", "--all", "--missing=print").splitlines()
            assert all(f"?{blob}" in missing for blob in (version, readme))
            fetches.append(timeout)
            if expires == "before-tag-index":
                clock.now = 30 - remaining  # the network fetch is done; the managed tag index is not
        return result

    real_fetch = git_ops.git_fetch_bounded
    completed = []

    def bounded_fetch(*args, **kwargs):
        outcome = real_fetch(*args, **kwargs)
        completed.append(outcome)
        if expires == "after-fetch":
            assert outcome[0] == 0, outcome  # the real, whole fetch and its tag reconciliation finished
            clock.now = 30 - remaining
        return outcome

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", tracked)
    monkeypatch.setattr(git_ops, "git_fetch_bounded", bounded_fetch)
    response = _describe(door) if describe else door.client.post("/api/update/check")
    assert response.status_code == 200, response.text
    payload = response.json()["update"] if describe else response.json()
    assert fetches == [28] and len(completed) == 1
    if expires == "before-tag-index":
        rc, _out, error = completed[0]
        assert rc == git_ops.FETCH_TIMEOUT_RC and "the managed tag index was not reconciled" in error
        assert payload["check_ok"] is False and payload["latest_sha"] == "" and not payload["available"]
        assert any("the managed tag index was not reconciled" in warning for warning in payload["warnings"]), payload
        if describe:
            assert response.json()["status"] == "check_failed" and response.json()["checked_key"] is None
        assert door.pending == [] and door.frames == [] and material_runs == []
        assert not ul.material_path(door.root).exists()
        return
    assert payload["check_ok"] is True and payload["latest_sha"] == target
    assert len(door.pending) == int(describe)
    if describe:
        assert response.json()["key"] == payload["letter"]["checked_key"]
    if remaining == 28:
        assert payload["letter"]["material"]["commits"] == 4
        assert payload["latest_version"] == "1.4.0" and material_runs
        saved = json.loads(ul.material_path(door.root).read_text(encoding="utf-8"))
        assert "second with an escaped" in saved["text"]
    else:
        assert material_runs == ([1] if remaining else [])
        assert payload["latest_version"] == "" and payload["letter"]["error_kind"] == "material_unavailable"
        assert not ul.material_path(door.root).exists()


@pytest.mark.parametrize("field", tuple(_key()))
@pytest.mark.parametrize("value", [None, "  ", 123], ids=["missing", "blank", "wrong-type"])
def test_malformed_offer_is_rejected_before_any_read_or_admission(door, monkeypatch, field, value):
    _offer(door.root)
    reads = _read_only(monkeypatch, _checked(monkeypatch))
    before = ul.record_path(door.root).read_bytes()
    key = _key()
    if value is None:
        del key[field]
    else:
        key[field] = value
    response = _describe_offer(door, key)
    assert response.status_code == 400, response.text
    assert reads == door.pending == door.frames == [] and ul.record_path(door.root).read_bytes() == before


@pytest.mark.parametrize("target", ["b" * 12, "z" * 40, BASE], ids=["short", "not-hex", "same-revision"])
def test_offer_needs_two_distinct_full_git_object_ids(door, monkeypatch, target):
    reads = _read_only(monkeypatch, _checked(monkeypatch))
    response = _describe_offer(door, _key(target=target))
    assert response.status_code == 400 and not reads and not door.pending, response.text


def test_describe_this_update_asks_for_the_offer_shown_without_a_fetch(door, tmp_path, monkeypatch):
    """Offline after a successful check: the press only reads and admits one writer for the offer shown and last
    checked; another window's press answers with that writer, and once it saves, the press answers current with
    the text for that range. An automatic read never asks."""
    _offer(door.root)
    reads = _read_only(monkeypatch, _checked(monkeypatch))
    first = _describe_offer(door)
    assert first.status_code == 200, first.text
    body = first.json()
    assert (body["status"], body["key"], body["checked_key"]) == ("queued", _key(), _key())
    assert body["update"]["available"] is True and body["update"]["checked_target_sha"] == TARGET
    [task] = door.pending
    assert task["id"] == body["task_id"] and task["metadata"]["update_description"]["key"] == _key()
    assert door.frames == ["update_progress_changed"], "the admission tells every window; no check ran"
    again = _describe_offer(door).json()
    assert (again["status"], again["task_id"], again["key"]) == ("writing", body["task_id"], _key())
    assert door.client.get("/api/update/status").status_code == 200 and len(door.pending) == 1
    _ok(_save(_registry(tmp_path / "repo", door.root, task_id=body["task_id"]), "what a..b brings"))
    saved = _describe_offer(door).json()
    assert (saved["status"], saved["key"], len(door.pending)) == ("current", _key(), 1)
    assert saved["update"]["letter"]["text"] == "what a..b brings"
    assert reads and not any(reads)


@pytest.mark.parametrize("change", ["feed", "newer-check", "restart", "no-update", "record-behind"])
def test_describe_this_update_admits_nothing_for_an_offer_no_longer_shown(door, monkeypatch, change):
    """A stale window (a feed switch, a newer check, a restart onto another base, a level check) or a record whose
    last check named another range: 409 offer_changed, no task, the record untouched."""
    shown = _key()
    if change == "record-behind":
        _offer(door.root, BASE, NEWER)  # the read says a..b, the last check recorded a..c
    else:
        _offer(door.root)
    status = {"feed": lambda: _checked(monkeypatch, channel="development", ref="managed/ouroboros"),
              "newer-check": lambda: _checked(monkeypatch, BASE, NEWER),
              "restart": lambda: _checked(monkeypatch, running=NEWER),
              "no-update": lambda: _checked(monkeypatch, available=False),
              "record-behind": lambda: _checked(monkeypatch)}[change]()
    _read_only(monkeypatch, status)
    before = ul.record_path(door.root).read_bytes()
    refused = _describe_offer(door, shown)
    assert refused.status_code == 409 and refused.json()["reason"] == "offer_changed", refused.text
    assert door.pending == [] and door.frames == [] and ul.record_path(door.root).read_bytes() == before
    assert door.client.post("/api/update/description", json={"mode": "offer", "base_sha": BASE}).status_code == 400


@pytest.mark.parametrize("moved", ["later-target", "other-feed", "during-admission"])
def test_an_older_offer_is_never_current_after_a_check_found_another(door, moved):
    """B has a saved text and was shown; the record's last successful check names C (another target, another feed, or
    a check landing between the unlocked read and the lock). All four fields of that check are compared under the lock
    before ``current``: the press admits nothing, creates no second author, and answers ``offer_changed``."""
    held = {"state": "ready", "text": "about b", "revision": 1,
            "author": {"task_id": "t", "model": "m", "requested": False}}
    shown = {"available": True, "running_sha": BASE, "checked_target_sha": TARGET,
             "update_channel": "stable", "target_ref": "managed/main"}
    checked = {"later-target": _key(BASE, NEWER), "other-feed": {**_key(), "update_channel": "development"},
               "during-admission": _key(BASE, NEWER)}[moved]
    _offer(door.root, **held, **({"checked_key": checked} if moved != "during-admission" else {}))
    admitted = []
    if moved == "during-admission":  # the record moves after the first read, before the lock is taken
        real = ul._request_view

        def moving(record, *args, **kwargs):
            view = real(record, *args, **kwargs)
            ul.atomic_write_json(ul.record_path(door.root), {**ul.read_record(door.root), "checked_key": checked})
            return view

        with mock.patch.object(ul, "_request_view", moving):
            outcome = ul.request_offer(shown, _key(), admit=lambda *a: admitted.append(a) or "", drive_root=door.root)
    else:
        outcome = ul.request_offer(shown, _key(), admit=lambda *a: admitted.append(a) or "", drive_root=door.root)
    assert outcome["outcome"] == "offer_changed", outcome
    assert admitted == [] and door.pending == []
    assert ul.read_record(door.root).get("request") is None


@pytest.mark.parametrize("inside", [True, False])
def test_describe_this_update_replaces_only_a_partial_text_the_check_judged_inside(door, monkeypatch, inside):
    """The press reuses the last check's own judgement: a saved a..b text inside the offered a..c is the revision the
    writer replaces; a text the check judged outside it is not."""
    _offer(door.root, BASE, NEWER, key=_key(), state="ready", text="about a..b", revision=1,
           author={"task_id": "t", "model": "m", "requested": False},
           range_witness={"base_sha": BASE, "target_sha": NEWER, "inside": {TARGET: inside}})
    _read_only(monkeypatch, _checked(monkeypatch, BASE, NEWER))
    body = _describe_offer(door, _key(BASE, NEWER)).json()
    assert (body["status"], body["key"], body.get("replaces_revision")) == ("queued", _key(BASE, NEWER),
                                                                           1 if inside else None)
    assert ul.read_record(door.root)["request"].get("replaces_revision") == (1 if inside else None)


def test_two_windows_pressing_describe_this_update_at_once_admit_one_task(door, monkeypatch):
    import threading

    import supervisor.git_ops as git_ops

    from ouroboros.gateway import control

    _offer(door.root)
    status = _checked(monkeypatch)
    both_read = threading.Barrier(2, timeout=30)

    def together(fetch, **_):
        assert not fetch
        both_read.wait()
        return dict(status)

    monkeypatch.setattr(git_ops, "compute_managed_update_status", together)
    outcomes = []
    windows = [threading.Thread(target=lambda: outcomes.append(control._describe_latest(_key())[1])) for _ in range(2)]
    for window in windows:
        window.start()
    for window in windows:
        window.join(60)
    assert sorted(outcome["outcome"] for outcome in outcomes) == ["queued", "writing"]
    [task] = door.pending
    assert {outcome["task_id"] for outcome in outcomes} == {task["id"]}


@pytest.mark.parametrize("delay", ["before_letter", "during_letter"])
def test_manual_checks_publish_letter_facts_only_for_the_current_cache(door, monkeypatch, history_repo, delay):  # noqa: F811
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from ouroboros import update_qualification
    from supervisor import git_ops

    base, earlier, newer = (history_repo[k] for k in ("base", "c2", "c4"))
    prior = history_repo["c1"]
    _offer(door.root, base, prior, state="ready", text="Previous description", revision=1)
    status = _checked(monkeypatch, base, earlier)
    b = {**status, "checked_at": "2026-12-10T12:00:00+00:00"}
    c = {**b, "latest_sha": newer, "checked_target_sha": newer, "checked_at": "2026-12-10T12:00:01+00:00"}
    latest = dict(b)
    paused, resume, saved_c = Event(), Event(), Event()

    def hold():
        paused.set()
        assert resume.wait(10)

    def calculate(fetch, **_):
        own = dict(latest)
        if not fetch:
            return {**own, "check_ok": None}
        _save_check_cache(door.root, own)
        if own == c:
            saved_c.set()
        elif delay == "before_letter":
            hold()
        return own

    def read_reds(_):
        if delay == "during_letter" and not paused.is_set():
            hold()
        return {"read": "unavailable"}

    monkeypatch.setattr(git_ops, "compute_managed_update_status", calculate)
    monkeypatch.setattr(ul, "_default_git", lambda *_: _capture_for(history_repo["repo"]))
    monkeypatch.setattr(update_qualification, "post_merge_reds", read_reds)
    with ThreadPoolExecutor(max_workers=2) as workers:
        describing = workers.submit(_describe, door)
        try:
            assert paused.wait(10)
            latest.update(c)
            second = workers.submit(door.client.post, "/api/update/check")
            assert saved_c.wait(10)
            if delay == "before_letter":
                assert second.result(timeout=10).json()["letter"]["checked_key"] == _key(base, newer)
            # C's check has cached its target. Even with B held (possibly inside _CHECK_FLIGHT), both passive routes answer.
            fresh = door.client.get("/api/update/status")
            assert fresh.status_code == 200 and fresh.json()["checked_target_sha"] == newer
            assert _describe_offer(door, _key(base, earlier)).json()["reason"] == "offer_changed"
        finally:
            resume.set()
        assert second.result(timeout=10).json()["letter"]["checked_key"] == _key(base, newer)
        reply = describing.result(timeout=10)

    assert reply.status_code == 200 and reply.json()["key"] == _key(base, earlier), reply.text
    assert "replaces_revision" not in reply.json(), "B cannot borrow C's positive replacement witness"
    record = ul.read_record(door.root)
    assert record["checked_key"] == record["material"]["key"] == _key(base, newer)
    assert record["text"] == "Previous description" and record["revision"] == 1
    assert record["request"]["key"] == _key(base, earlier) and "replaces_revision" not in record["request"]
    assert len(door.pending) == 1


@pytest.mark.parametrize("fault", ["write_failed", "read_failed"])
def test_unconfirmed_cache_keeps_other_check_facts_and_lends_no_witness(door, monkeypatch, fault):
    status = _checked(monkeypatch, BASE, NEWER)
    retained = {**status, "latest_sha": TARGET, "checked_target_sha": TARGET, "checked_at": "old"}
    _save_check_cache(door.root, retained)
    status["checked_at"] = "new"
    if fault == "read_failed":
        _save_check_cache(door.root, status)
        monkeypatch.setattr(ul, "read_json_dict", lambda *_: None)
    _offer(door.root, key=_key(BASE, "d" * 40), state="ready", text="Previous description", revision=3,
           range_witness={"base_sha": BASE, "target_sha": TARGET, "inside": {"d" * 40: True}})
    before = ul.read_record(door.root)
    reply = _describe(door).json()
    assert reply["status"] == "queued" and reply["key"] == _key(BASE, NEWER)
    assert "replaces_revision" not in reply
    record = ul.read_record(door.root)
    assert {k: v for k, v in record.items() if k != "request"} == before
    assert len(door.pending) == 1


@pytest.mark.parametrize("case", ["same-revision", "new-revision", "only-later-offer"])
def test_check_and_describe_keeps_its_own_replacement_witness_through_another_check(
        door, monkeypatch, history_repo, case):  # noqa: F811
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import supervisor.git_ops as git_ops

    monkeypatch.setattr(ul, "_default_git", lambda *_: _capture_for(history_repo["repo"]))
    base, earlier, asked, latest = (history_repo[name] for name in ("base", "c2", "c3", "c4"))
    if case == "only-later-offer":
        asked = history_repo["c1"]  # E includes C, but D does not.
    feed = {"update_channel": "development", "target_ref": "managed/ouroboros"}

    def select(target):
        return _checked(monkeypatch, base, target, channel=feed["update_channel"], ref=feed["target_ref"])

    def save(text, revision):
        outcome = ul.save_description(text, base, earlier, revision, author={"task_id": "independent"},
                                      drive_root=door.root)
        assert outcome["outcome"] == "saved", outcome

    ul.refresh_after_check(select(earlier), drive_root=door.root)
    original = "An earlier part."
    save(original, 0)
    select(asked)
    entered, release = threading.Event(), threading.Event()

    def read_tags():
        if not entered.is_set():
            entered.set()
            assert release.wait(30), "the second window never released the first check"
        return []

    monkeypatch.setattr(git_ops, "list_official_update_tags", read_tags)
    asked_key, latest_key = ({**_key(base, target), **feed} for target in (asked, latest))
    text, revision = original, 1
    with ThreadPoolExecutor(max_workers=1) as worker:
        describing = worker.submit(_describe, door)
        try:
            assert entered.wait(30), "the first check never reached its tag read"
            assert ul.read_record(door.root)["checked_key"] == asked_key
            assert door.pending == []
            select(latest)
            checked = door.client.post("/api/update/check")
            assert checked.status_code == 200, checked.text
            assert checked.json()["letter"]["checked_key"] == latest_key
            assert checked.json()["letter"]["target_in_offer"]
            assert door.pending == [], "an ordinary Check did not admit a writer"
            if case == "new-revision":
                text = "A fresh save of the same earlier range."
                save(text, revision)
                revision += 1
        finally:
            release.set()
        response = describing.result(timeout=30)

    assert response.status_code == 200, response.text
    reply = response.json()
    replaces_revision = 1 if case == "same-revision" else None
    assert (reply["status"], reply["key"], reply["checked_key"]) == ("queued", asked_key, asked_key)
    assert reply.get("replaces_revision") == replaces_revision
    [task] = door.pending
    record = ul.read_record(door.root)
    request = record["request"]
    assert record["checked_key"] == latest_key and record["text"] == text
    assert request["key"] == asked_key and request["revision_at_request"] == revision
    assert request.get("replaces_revision") == replaces_revision
    assert task["metadata"]["update_description"] == request
    projected = door.client.get("/api/update/status").json()["letter"]
    assert (projected["text"], projected["revision"]) == (text, revision)
    assert projected["request"].get("replaces_revision") == replaces_revision


# --- the worker's save reaches an open window through the host --------------------------


def test_a_worker_save_reaches_an_open_window_through_the_supervisor(tmp_path, monkeypatch):
    """A worker has no server loop: the tool queues the existing frame, the supervisor's dispatch
    table answers it by broadcasting, the window's socket hears it and its status read shows the
    saved text as current."""
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    import supervisor.git_ops as git_ops
    from ouroboros.gateway import ws
    from ouroboros.gateway.router import collect_routes
    from supervisor.events import dispatch_event

    drive = tmp_path / "data"
    _offer(drive)
    monkeypatch.setattr("ouroboros.config.DATA_DIR", drive)
    monkeypatch.setattr(ws, "_ws_clients", [])
    monkeypatch.setattr(ws, "_event_loop", None)
    monkeypatch.setattr(git_ops, "compute_managed_update_status", lambda fetch, **_: {
        "managed": True, "available": True, "current_sha": BASE, "latest_sha": TARGET, "checked_target_sha": TARGET,
        "update_channel": "stable", "target_ref": "managed/main", "check_ok": None})
    monkeypatch.setattr("ouroboros.server_process.server_source_baseline", lambda: BASE)
    monkeypatch.setattr(git_ops, "git_capture", lambda *a, **k: (1, "", ""))

    @asynccontextmanager
    async def lifespan(_app):
        ws.set_event_loop(asyncio.get_running_loop())
        yield

    app = Starlette(routes=collect_routes(data_dir=drive), lifespan=lifespan)
    app.state.drive_root = drive
    events = queue_module.Queue()
    host = types.SimpleNamespace(bridge=types.SimpleNamespace(broadcast=ws.broadcast_ws_sync), DRIVE_ROOT=drive,
                                 append_jsonl=lambda *_a: None)
    with TestClient(app) as client, client.websocket_connect("/ws") as socket:
        assert client.get("/api/update/status").json()["letter"]["state"] == "none"
        receipt = _ok(_save(_registry(tmp_path / "repo", drive, event_queue=events), "seen by the window"))
        assert receipt["window_refresh"] == "queued_for_host"
        dispatch_event(events.get_nowait(), host)
        assert socket.receive_json() == {"type": "update_progress_changed"}
        letter = client.get("/api/update/status").json()["letter"]
    assert letter["text"] == "seen by the window" and letter["description_current"] is True and letter["revision"] == 1


# --- the material's advertised budget is the reader's own ------------------------------


def _range_git(commits):
    """Git answers for one range of ``(sha, subject, body)``, served to the real collector."""
    def capture(argv):
        if argv[:2] == ["git", "rev-list"]:
            return 0, "\n".join(sha for sha, _subject, _body in commits), ""
        if argv[:2] == ["git", "show"]:
            return 0, "7.9.0", ""
        if argv[:2] != ["git", "log"]:
            return 1, "", ""
        if argv[-1] != f"{BASE}..{TARGET}":  # README rows and local history: none
            return 0, "", ""
        if "-n" in argv:  # the bodies
            return 0, "".join(f"{sha}\x1f{body}\x1e" for sha, _subject, body in commits), ""
        return 0, "".join(f"{sha}\x1f2026-10-28T08:00:00+00:00\x1f{subject}\x1e" for sha, subject, _body in commits), ""
    return capture


def test_the_advertised_material_budget_is_exactly_what_the_reader_admits(tmp_path, monkeypatch):
    """A long range whose bodies carry newlines, quotes and backslashes: its canonical JSON exceeds its
    raw bytes by more than the former +4096 allowance. The check records the reader's own count; the
    Runtime pointer and the request advertise it; the real query_data returns the whole text at exactly
    that budget and, at one byte less, its beginning beside the budget that returns the whole."""
    import re

    monkeypatch.setattr("ouroboros.update_qualification.post_merge_checks",
                        lambda commits, url: {"status": "unavailable", "reason": "offline", "runs": [], "missing_shas": []})
    commits = [(f"{n:040x}", f"Change {n}", 'A "quoted" step in C:\\path\nand its next line\n' * 30 + "ünïcode")
               for n in range(1, 161)]
    drive = tmp_path / "data"
    record = ul.refresh_after_check({"check_ok": True, "available": True, "running_sha": BASE, "current_sha": BASE,
                                     "latest_sha": TARGET, "update_channel": "stable", "target_ref": "managed/main"},
                                    drive_root=drive, git=_range_git(commits))
    document = json.loads(ul.material_path(drive).read_text(encoding="utf-8"))
    budget, raw = record["material"]["text_bytes"], len(document["text"].encode("utf-8"))
    assert document["text_bytes"] == budget and document["commits"] == 160 and budget > raw + 4096
    assert ul.project_letter(record, head_sha=BASE, latest_sha=TARGET)["material"]["text_bytes"] == budget
    assert "max_bytes=<letter.material.text_bytes>" in ul.DESCRIPTION_SOURCES
    request = ul.author_request_text(record, {"mode": "write", "key": record["checked_key"], "revision_at_request": 0})
    for source in (document["text"], request):
        assert "compare its returned base_sha and target_sha" in source
        assert "before citing receipts" in source and "Read its code using the exact Git range above" in source
    assert re.search(r'kind="update_material", select="text", max_bytes=(\d+)\)', request).group(1) == str(budget)
    reg = _registry(tmp_path / "repo", drive, task_id="main-turn")

    def read(max_bytes):
        return reg.execute_result("query_data", {"op": "json", "kind": "update_material", "select": "text",
                                                 "max_bytes": max_bytes})

    whole = read(budget)
    assert whole.status == "ok", whole.text[:300]
    assert json.loads(whole.text)["data"] == document["text"]
    for short in (budget - 1, raw, raw + 4096):  # the reader's floor, and both former recipes
        part = json.loads(read(short).text)
        assert part["cut"]["complete"] is False and f"at least {budget} " in part["cut"]["rest"], short
        assert document["text"].startswith(part["data"]) and len(part["data"]) < len(document["text"]), short
    # The request's own save_as keeps those exact bytes as a file that a read-only helper can be handed (input_files).
    import hashlib

    from ouroboros.delegate_readonly_inputs import resolve_selection

    name = re.search(r'format="text", save_as="([^"]+)"', request).group(1)
    kept = reg.execute_result("query_data", {"op": "json", "kind": "update_material", "select": "text",
                                             "format": "text", "save_as": name, "max_bytes": budget})
    assert kept.status == "ok", kept.text[:300]
    exact = document["text"].encode("utf-8")
    assert json.loads(kept.text)["saved"]["sha256"] == hashlib.sha256(exact).hexdigest()
    [selected] = resolve_selection(reg._ctx, [{"root": "artifact_store", "path": name}])
    assert Path(selected["source"]).read_bytes() == exact


# --- real Git: an ambiguous change that exists only in the official target --------------


def _git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()


def test_main_can_read_an_ambiguous_target_only_patch_and_save_what_it_found(tmp_path, monkeypatch):
    """The commit message says only "tweak"; the patch says what changed. The check collects the
    range, query_data serves it with its read recipe, vcs_read on the system repository shows the
    patch of a commit the running checkout does not contain, and the description is saved for
    exactly that range."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q", "-b", "ouroboros")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "t")
    (repo / "VERSION").write_text("7.8.1\n")
    (repo / "panel.txt").write_text("label: Refresh\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "base")
    base = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "official")
    (repo / "panel.txt").write_text("label: Check\nwrite: Write description\n")
    _git(repo, "commit", "-q", "-am", "tweak")
    target = _git(repo, "rev-parse", "HEAD")
    _git(repo, "update-ref", "refs/remotes/managed/ouroboros", target)
    _git(repo, "checkout", "-q", "ouroboros")
    _git(repo, "branch", "-D", "official")
    assert _git(repo, "rev-parse", "HEAD") == base and _git(repo, "branch", "--contains", target) == ""

    def capture(cmd):
        proc = subprocess.run(cmd, cwd=repo, capture_output=True, text=True)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()

    drive = tmp_path / "data"
    monkeypatch.setattr(ul, "_default_git", lambda *_: capture)
    monkeypatch.setattr("ouroboros.update_qualification.post_merge_checks",
                        lambda commits, url: {"status": "unavailable", "reason": "offline", "runs": [], "missing_shas": []})
    status = {"check_ok": True, "available": True, "running_sha": base, "current_sha": base, "latest_sha": target,
              "update_channel": "development", "target_ref": "managed/ouroboros"}
    record = ul.refresh_after_check(status, drive_root=drive)
    assert record["checked_key"]["target_sha"] == target and record["state"] == "none"
    reg = _registry(repo, drive, system_repo_dir=repo, task_id="main-turn")
    material = reg.execute_result("query_data", {"op": "json", "kind": "update_material", "select": "text",
                                                 "format": "text"})
    assert material.status == "ok", material.text
    text = json.loads(material.text)["data"]
    assert f"- {target} " in text and "tweak" in text and 'vcs_read(root="system_repo", action="show"' in text
    patch = reg.execute_result("vcs_read", {"action": "show", "root": "system_repo", "ref": target})
    assert patch.status == "ok", patch.text
    assert "-label: Refresh" in patch.text and "+label: Check" in patch.text and "+write: Write description" in patch.text
    receipt = _ok(_save(reg, "The panel's Refresh is now **Check**, and a separate **Write description** button "
                             "asks me to describe the update.", base=base, target=target))
    assert receipt["key"]["target_sha"] == target and receipt["revision"] == 1
    view = ul.project_letter(ul.read_record(drive), head_sha=base, latest_sha=target)
    assert view["description_current"] is True and view["target_version"] == "7.8.1"
    # Once a later check stores another range's material, a rewrite of this retained range is sent to the
    # repository, and that recipe reads exactly this range through the real tool.
    retained = {**ul.read_record(drive), "material": {"key": _key(target, NEWER), "text_bytes": 1}}
    request = ul.author_request_text(retained, {"mode": "rewrite", "key": record["checked_key"], "revision_at_request": 1})
    assert f'vcs_read(root="system_repo", action="diff", base="{base}", head="{target}", stat=true)' in request
    diff = reg.execute_result("vcs_read", {"action": "diff", "root": "system_repo", "base": base, "head": target,
                                           "stat": True})
    assert diff.status == "ok" and "panel.txt" in diff.text, diff.text[:300]


@pytest.mark.parametrize("channel", ["stable", "qa", "development"])
@pytest.mark.parametrize("text", ["older description", ""])
def test_consumed_material_remains_requestable_after_level_check(door, tmp_path, channel, text):
    recent = {**_key(base=TARGET, target=NEWER), "update_channel": channel}
    _offer(door.root, state="ready" if text else "none", text=text, revision=2,
           checked_key={**recent, "base_sha": NEWER}, material={"key": recent, "text_bytes": 123})
    before = ul.read_record(door.root)
    # A passive read after apply retains prose and never starts another author.
    view = ul.project_letter_for_panel({"running_sha": NEWER, "checked_target_sha": NEWER}, drive_root=door.root)
    assert view is not None, "retained material still offers Write when no description was ever requested"
    assert view["text"] == text and view["material"]["key"] == recent
    assert door.pending == []
    response = _request(door, base=TARGET, target=NEWER)
    assert response.status_code == 200, response.text
    task_id = response.json()["task_id"]
    assert response.json()["key"] == recent
    assert f"{TARGET}..{NEWER}" in door.pending[-1]["text"]
    assert ul.read_record(door.root)["text"] == before["text"]
    saved = ul.save_description("latest changes", TARGET, NEWER, 2,
        author={"task_id": task_id, "model": "test"}, drive_root=door.root)
    assert saved["outcome"] == "saved" and saved["key"] == recent
    _finish(door.root, task_id, "completed")
    # Another retained-material write never prevents explicitly rewriting the saved text.
    historical = _request(door, mode="rewrite", base=TARGET, target=NEWER)
    assert historical.status_code == 200


def test_a_text_saved_for_retained_material_keeps_the_old_ancestry_until_a_check(tmp_path):
    """A merged install: the serving merge M holds the official target, and the level check proved that only for the
    text it showed. The text saved for the retained material is not called applied before a check proves it; the
    panel words that state neutrally (web/tests/update_letter.test.js)."""
    drive, merge = tmp_path / "data", "d" * 40
    _offer(drive, state="ready", text="older description", revision=2, checked_key=_key(merge, NEWER),
           material={"key": _key(TARGET, NEWER), "text_bytes": 123}, checked_running_sha=merge,
           target_in_running=True, target_in_for=TARGET)
    status = {"running_sha": merge, "checked_target_sha": NEWER}
    assert ul.project_letter_for_panel(status, drive_root=drive)["relation"] == "applied"
    saved = ul.save_description("what that update brought", TARGET, NEWER, 2, author={"task_id": "t", "model": "m"},
                                drive_root=drive)
    assert saved["outcome"] == "saved"
    view = ul.project_letter_for_panel(status, drive_root=drive)
    assert (view["relation"], view["description_current"], view["key"]) == ("other", False, _key(TARGET, NEWER))
    assert view["material"]["key"] == view["key"]


def test_a_retained_material_request_keeps_its_range_through_a_newer_check(door, monkeypatch):
    """After apply the owner asks for the retained range; a check then finds the next update and replaces the stored
    material and check facts. A second press while the task can save admits nothing, a press naming the range only
    the old request names is refused, the requested task's own save still lands and a stale revision is refused."""
    newest = "d" * 40
    _offer(door.root, state="ready", text="older description", revision=2, checked_key=_key(NEWER, NEWER),
           material={"key": _key(TARGET, NEWER), "text_bytes": 123})
    first = _request(door, base=TARGET, target=NEWER)
    assert first.status_code == 200, first.text
    handle = first.json()["task_id"]
    task_text = door.pending[0]["text"]
    assert "what this update changes for them and for me" in task_text and "once this update is applied" not in task_text
    again = _request(door, mode="rewrite", base=TARGET, target=NEWER)
    assert again.status_code == 409 and again.json()["task_id"] == handle and len(door.pending) == 1
    monkeypatch.setattr(ul, "collect_range_material", lambda base, target, **_k: {
        "base_sha": base, "target_sha": target, "releases": [], "bodies_omitted": 0, "omitted_rows": 0, "versions": {},
        "commits": [{"sha": newest, "date": "2026-11-17", "subject": "the next update", "body": ""}]})
    ul.refresh_after_check({"check_ok": True, "available": True, "running_sha": NEWER, "current_sha": NEWER,
                            "latest_sha": newest, "update_channel": "stable", "target_ref": "managed/main"},
                           drive_root=door.root)
    record = ul.read_record(door.root)
    assert record["material"]["key"] == _key(NEWER, newest) and record["request"]["key"] == _key(TARGET, NEWER)
    stale = _request(door, base=TARGET, target=NEWER)
    assert stale.status_code == 409 and _key(TARGET, NEWER) not in stale.json()["legal_ranges"]
    assert len(door.pending) == 1
    saved = ul.save_description("what that update brought", TARGET, NEWER, 2, author={"task_id": handle, "model": "m"},
                                drive_root=door.root)
    assert saved["outcome"] == "saved" and saved["key"] == _key(TARGET, NEWER)
    assert ul.read_record(door.root)["author"]["requested"] is True
    late = ul.save_description("a stale rewrite", TARGET, NEWER, 2, author={"task_id": "other", "model": "m"},
                               drive_root=door.root)
    assert late["outcome"] == "revision_conflict" and ul.read_record(door.root)["text"] == "what that update brought"
