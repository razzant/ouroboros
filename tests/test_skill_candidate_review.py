"""Detached skill review consumes isolated files and the standard offline panel seam."""

from __future__ import annotations

import json
import os
import re
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import review_ledger, review_substrate, safety, skill_candidate
from ouroboros.skill_loader import find_skill
from ouroboros.skill_review_history import ledger_history_rows, review_history_detail
from ouroboros.skill_source_install import SkillInstallError
from ouroboros.tools.registry import ToolContext, ToolRegistry
from ouroboros.tools.review_skill import change_since, earlier_verdict, skill_subject
from tests import _contributor_packet_shared as shared
from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool


def _payload(path: Path, version: str):
    path.mkdir(parents=True, exist_ok=True)
    (path / "SKILL.md").write_text(f"---\nname: Display name\ndescription: Fixture\nversion: '{version}'\n"
                                  "type: instruction\n---\n\nFollow the fixture.\n", encoding="utf-8")
    (path / "meaning.txt").write_text(f"Payload {version}", encoding="utf-8")
    return path


@pytest.fixture
def setup(tmp_path, monkeypatch):
    drive, project = (tmp_path / "data").resolve(), (tmp_path / "project").resolve()
    for leaf in ("logs", "locks", "state"):
        (drive / leaf).mkdir(parents=True)
    project.mkdir()
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path.resolve()))
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", "")
    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "cyber_pro")
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture-review-key")
    monkeypatch.setattr(safety, "check_safety", lambda *a, **k: (True, ""))
    set_review_pool(monkeypatch, shared.golden_pool())
    governance = Path(__file__).resolve().parents[1]
    ctx = ToolContext(repo_dir=governance, system_repo_dir=governance, drive_root=drive, task_id="candidate-author",
                      workspace_root=project, workspace_mode="external_workspace")
    candidate = _payload(project / "replacement", "2.0")
    installed = _payload(drive / "skills" / "external" / "weather", "1.0")
    run_slot = review_substrate.ReviewCoordinator._run_slot
    sent = []

    def answer(request, slot, actor, *, retry_state, pending_invocation_checkpoint):
        actor.raw_text = "[]\nNO_FINDINGS"
        return actor

    monkeypatch.setattr(review_substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(sent, answer=answer))
    return SimpleNamespace(ctx=ctx, candidate=candidate, installed=installed, sent=sent, drive=drive, project=project,
                           run_slot=run_slot,
                           selector={"root": "active_workspace", "path": "replacement"})


@pytest.mark.parametrize("case", ["installed", "candidate", "other_author"])
def test_a_refused_skill_review_or_another_authors_job_keeps_the_live_wait(setup, monkeypatch, case):
    from ouroboros import review_waiting as waiting, skill_review_runner
    from ouroboros.skill_loader import compute_content_hash
    from ouroboros.tools.skill_exec import _handle_review_skill

    skill, ctx = setup, setup.ctx
    left, selected, detached = {"record_id": "awaited"}, {"selection": {}}, [{"retry_key": "awaited"}]
    waiting.take_review_wait(ctx, (left, selected, detached))
    if case == "other_author":
        job = {"job_id": "other-job", "status": "running", "task_id": "other", "record_id": "rl-other-review",
               "content_hash": compute_content_hash(skill.installed), "progress": {"rounds": 1}}
        monkeypatch.setattr(skill_review_runner, "read_review_job", lambda *_a, **_k: job)
        text = _handle_review_skill(ctx, skill="weather")
        assert job["record_id"] in text and job["job_id"] not in text  # reported without issuing its reference
    else:
        ctx._active_builtin_tool_result = None
        text = _handle_review_skill(ctx, skill="weather", reviewers=["unknown-reviewer"],
                                    candidate=skill.selector if case == "candidate" else None)
        assert ctx._active_builtin_tool_result.code == "TOOL_ARG_ERROR" and "REVIEWER_UNKNOWN" in text
    assert not skill.sent and ctx._left_review_wait is left
    assert ctx._review_wait_selection is selected and ctx._review_detached_operations is detached


def _call(h, **kwargs):
    registry = ToolRegistry(repo_dir=h.ctx.repo_dir, drive_root=h.drive)
    registry._ctx = h.ctx
    return registry.execute("skill_review", {"skill": "weather", **kwargs})


def _activate(h, reference):
    registry = ToolRegistry(repo_dir=h.ctx.repo_dir, drive_root=h.drive)
    registry._ctx = h.ctx
    return registry.execute_result("skill_update", {"name": "weather", "mode": "activate", "candidate": h.selector,
                                                     "review_reference": reference})


def _receipt(text):
    assert "\n\nReview reference: " in text, text
    return json.loads(text.split("\n\nReview reference: ", 1)[1].splitlines()[0])


def _layout_fixture(h):
    from ouroboros.skill_loader import compute_content_hash

    _payload(h.candidate, "1.0")
    (h.candidate / "resources" / "empty").mkdir(parents=True)
    (h.candidate / "meaning.txt").chmod(0o755)
    assert compute_content_hash(h.candidate) == compute_content_hash(h.installed)
    return {"owner_executable_files": [] if os.name == "nt" else ["meaning.txt"],
            "empty_directories": ["resources/empty"]}


def _brief_layout(text):
    match = re.search(r"^## Candidate layout\n.*?\n```json\n([^\n]+)\n```", text, re.MULTILINE | re.DOTALL)
    assert match is not None, "review brief did not deliver the candidate layout"
    return json.loads(match.group(1))


def test_packet_carries_layout_and_only_the_actual_main_fallback_is_refused(setup, monkeypatch):
    from ouroboros import utils
    from ouroboros.llm import LLMClient
    from ouroboros.review_dispatch import invoke_bound_api_review_paid_stamp
    from ouroboros.reviewer_slot_config import compose_review_panel
    from ouroboros.skill_review import candidate_review_gap

    h = setup
    expected = _layout_fixture(h)
    measured, packets = [], []
    estimate_tokens = utils.estimate_tokens

    def estimate(text, *args, **kwargs):
        if "## Skill payload — exact frozen copy" in str(text):
            measured.append(text)
        return estimate_tokens(text, *args, **kwargs)

    def answer(_llm, *, messages, **_kwargs):
        invoke_bound_api_review_paid_stamp()
        blocks = [message.get("content") for message in messages]
        packets.append("\n".join(block if isinstance(block, str) else "\n".join(
            item.get("text", "") for item in block or []) for block in blocks))
        return {"content": "[]\nNO_FINDINGS"}, {"cost": 0.0, "prompt_tokens": 4, "completion_tokens": 2}

    monkeypatch.setattr(utils, "estimate_tokens", estimate)
    monkeypatch.setattr(LLMClient, "chat", answer)
    monkeypatch.setattr(review_substrate.ReviewCoordinator, "_run_slot", h.run_slot)
    set_review_pool(monkeypatch, pool_roster())
    fallback = compose_review_panel(surface="skill").facts
    assert fallback["main_self_review"] is True
    assert "needs an independent reviewer" in _call(h, candidate=h.selector)
    assert not packets

    named = "main-self-review"  # the catalog id is chosen independently of its role
    set_review_pool(monkeypatch, pool_roster(pool_seat(named, "openai/gpt-5.6-sol")))
    ref = _receipt(_call(h, candidate=h.selector))
    record = review_ledger.load_record(h.drive, ref["record_id"])
    assert record["panel"]["main_self_review"] is False
    assert record["rows"][0]["subagent_id"] == named
    assert record["brief"]["skill"]["delivery"]["seats"][named]["form"] == "inline"
    for panel in (fallback, {}):
        assert candidate_review_gap({**record, "panel": panel})[0] == "candidate_review_unavailable"
    assert measured and all(_brief_layout(text) == expected for text in measured)
    assert len(packets) == 1 and _brief_layout(packets[0]) == expected
    assert _activate(h, ref).status == "ok"


def test_new_candidate_delivery_version_never_reuses_old_activation_proof(setup, monkeypatch):
    h = setup
    _layout_fixture(h)
    args = {"candidate": h.selector, "reviewers": ["t1"], "reason": "fixture"}
    with monkeypatch.context() as old:
        old.setattr(skill_candidate, "CANDIDATE_CONTRACT", "skill_candidate/1")
        obsolete = _receipt(_call(h, **args))
    read = json.loads(_call(h, review_reference=obsolete).split("\n", 1)[1])
    assert read["aggregate"] == "PASS" and read["candidate_review_evidence"]["code"] == "candidate_review_mismatch"
    assert "candidate_review_mismatch" in _activate(h, obsolete).text
    assert not (h.installed / "resources").exists() and len(h.sent) == 1
    current = _receipt(_call(h, **args))
    assert current["content_hash"] == obsolete["content_hash"] and current["record_id"] != obsolete["record_id"]
    assert len(h.sent) == 2 and len({row["retry_key"] for row in h.sent}) == 2
    assert _receipt(_call(h, **args)) == current and len(h.sent) == 2
    assert _activate(h, current).status == "ok" and (h.installed / "resources" / "empty").is_dir()


def test_activation_checks_layout_and_release_at_both_checkpoints_without_a_second_data_read(setup, monkeypatch):
    from ouroboros import skill_candidate_activation, skill_source_catalog
    from ouroboros.confined_files import ConfinedDirectory

    h = setup
    ref = _receipt(_call(h, candidate=h.selector, reviewers=["t1"], reason="fixture"))
    check_stage = skill_candidate_activation._check_stage
    open_for_read = ConfinedDirectory.open_for_read
    release = skill_source_catalog.tree_release_digest
    checks, opened, digests = [], [], []

    def check(prepared, stage, journal):
        checks.append(h.installed.is_dir())
        with monkeypatch.context() as here:
            def observed(directory, name):
                handle, info = open_for_read(directory, name)
                if name == "meaning.txt":
                    opened.append(stage)
                    here.setattr(handle, "read", lambda *_: pytest.fail("layout reread the file body"))
                return handle, info

            def digest(path, *args, **kwargs):
                digests.append(path)
                return release(path, *args, **kwargs)

            here.setattr(ConfinedDirectory, "open_for_read", observed)
            here.setattr(skill_source_catalog, "tree_release_digest", digest)
            return check_stage(prepared, stage, journal)

    monkeypatch.setattr(skill_candidate_activation, "_check_stage", check)
    assert _activate(h, ref).status == "ok"
    assert checks == [True, False] and len(opened) == 2 and digests == opened


@pytest.mark.parametrize("form", ["inline", "sources"])
def test_native_candidate_brief_includes_layout_in_both_forms(setup, monkeypatch, form):
    from ouroboros.tools import review_skill

    h = setup
    expected = _layout_fixture(h)
    briefs, measured = [], []

    def size(_kind, *, task, **_kwargs):
        measured.append(task)
        return (2, 1) if form == "sources" else (1, 2)

    def answer(request, slot, actor, **_kwargs):
        briefs.append(request.slot_session_tasks.get(slot.slot_id) or request.session_task)
        actor.raw_text = "[]\nNO_FINDINGS"
        return actor

    monkeypatch.setattr(review_skill, "_seat_first_send", size)
    monkeypatch.setattr(review_substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(h.sent, answer=answer))
    ref = _receipt(_call(h, candidate=h.selector, reviewers=["s1"], reason="fixture"))
    record = review_ledger.load_record(h.drive, ref["record_id"])
    assert record["brief"]["skill"]["delivery"]["seats"]["s1"]["form"] == form
    assert len(briefs) == len(measured) == 1
    assert _brief_layout(measured[0]) == _brief_layout(briefs[0]) == expected


def test_review_exact_candidate_and_keep_installed_history_independent(setup):
    h = setup
    before = {file.name: file.read_bytes() for file in h.installed.iterdir()}
    text = _call(h, candidate=h.selector, reviewers=["t1"], reason="fixture")
    reference = _receipt(text)
    record = review_ledger.load_record(h.drive, reference["record_id"])
    assert record["state"] == "settled" and record["verdict"]["aggregate"] == "PASS", text
    assert record["subject"]["root_kind"] == "skill_candidate" and record["subject"]["kind"] == "skill"
    assert record["root_task_id"] == h.ctx.task_id and record["brief"]["skill"]["source"] == "candidate"
    assert record["subject"]["files"].keys() == before.keys()
    kept = Path(record["subject"]["checkout"]) / "meaning.txt"
    assert kept.read_text() == "Payload 2.0"
    assert len(h.sent) == 1 and "Replacement preview:" in text
    assert {file.name: file.read_bytes() for file in h.installed.iterdir()} == before
    assert not (h.drive / "state" / "skills" / "weather").exists()
    assert ledger_history_rows(h.drive, "weather") == []
    assert not review_history_detail(h.drive, "weather", record["record_id"]).get("record_found")
    with skill_candidate.prepare_candidate(h.ctx, "weather", h.selector, activating=True) as prepared:
        assert earlier_verdict(h.drive, prepared.installed) is None
        assert skill_candidate.reviewed_candidate(h.ctx, prepared, reference) == record

    kept.write_text("Disturbed copy", encoding="utf-8")
    unchanged = _call(h, candidate=h.selector, reviewers=["t1"], reason="fixture")
    assert _receipt(unchanged) == reference and "reused, $0" in unchanged
    assert kept.read_text() == "Payload 2.0"
    assert len(h.sent) == 1
    (h.candidate / "meaning.txt").write_text("Further edit", encoding="utf-8")
    assert "Candidate review only" in _call(h, review_reference=reference)
    assert "Candidate review only" not in _call(h, review_reference=reference, candidate=h.selector)
    assert "candidate reference only supports" in _call(h, review_reference=reference, author_disposition="accepted", author_rationale="fixture")
    assert "candidate reference only supports" in _call(h, review_reference=reference, continue_seats=[
        {"seat_id": "t1", "operation_id": record["rows"][0]["operation_id"]}])
    unrelated = SimpleNamespace(**vars(h))
    unrelated.ctx = copy(h.ctx)
    unrelated.ctx.task_id = "other-task"
    assert "does not identify a readable review" in _call(unrelated, review_reference=reference)
    with skill_candidate.prepare_candidate(h.ctx, "weather", h.selector, activating=True) as prepared:
        with pytest.raises(SkillInstallError) as exc:
            skill_candidate.reviewed_candidate(h.ctx, prepared, reference)
    assert exc.value.code == "candidate_changed"
    (h.candidate / "meaning.txt").write_text("Payload 2.0", encoding="utf-8")
    (h.installed / "meaning.txt").write_text("Edited installed version", encoding="utf-8")
    with skill_candidate.prepare_candidate(h.ctx, "weather", h.selector, activating=True) as prepared:
        with pytest.raises(SkillInstallError) as exc:
            skill_candidate.reviewed_candidate(h.ctx, prepared, reference)
    assert exc.value.code == "candidate_installed_changed"
    assert len(h.sent) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_name_only_still_reviews_installed_bytes_when_the_candidate_is_identical(setup, enabled):
    from ouroboros.skill_loader import save_enabled

    h = setup
    save_enabled(h.drive, "weather", enabled, actor="owner_ui")
    _payload(h.candidate, "1.0")
    text = _call(h, candidate=h.selector, reviewers=["t1"], reason="fixture")
    candidate = _receipt(text)
    preview = json.loads(text.split("Replacement preview: ", 1)[1].splitlines()[0])
    assert preview["possible_grant_or_dependency_downtime"] is enabled
    ordinary = _receipt(_call(h, reviewers=["t1"], reason="fixture"))
    assert candidate["content_hash"] == ordinary["content_hash"] and candidate["record_id"] != ordinary["record_id"]
    assert len(h.sent) == 2 and [row["record_id"] for row in ledger_history_rows(h.drive, "weather")] == [ordinary["record_id"]]


@pytest.mark.parametrize("author_finish", [False, True])
def test_installed_review_refuses_provisional_bytes_after_entering_lane(setup, monkeypatch, author_finish):
    from contextlib import asynccontextmanager

    from ouroboros import skill_lifecycle_queue
    from ouroboros.skill_install_record import ACTIVATION_UNSETTLED, activation_journal_path

    h = setup
    earlier = _receipt(_call(h, reviewers=["t1"], reason="fixture"))
    state = h.drive / "state" / "skills" / "weather"
    before = {name: (state / name).read_bytes() for name in ("review.json", "review_job.json")}
    journal = activation_journal_path(h.drive, "weather")
    lock = skill_lifecycle_queue.async_skill_lifecycle_file_lock

    @asynccontextmanager
    async def after_entry(drive):
        async with lock(drive) as held:
            # The previous lane owner left its provisional replacement on disk before it died.
            journal.parent.mkdir(parents=True, exist_ok=True)
            journal.write_text('{"phase":"landing"}')
            _payload(h.installed, "2.0")
            yield held

    options = ({"author_disposition": "accepted", "author_rationale": "fixture"} if author_finish else
               {"reviewers": ["t1"], "reason": "fixture"})
    with monkeypatch.context() as patch:
        patch.setattr(skill_lifecycle_queue, "async_skill_lifecycle_file_lock", after_entry)
        assert ACTIVATION_UNSETTLED in _call(h, **options)

    assert len(h.sent) == 1 and all((state / name).read_bytes() == raw for name, raw in before.items())
    assert "Recorded skill review read at $0" in _call(h, review_reference=earlier)
    detached = _receipt(_call(h, candidate=h.selector, reviewers=["t1"], reason="fixture"))
    assert detached["record_id"] != earlier["record_id"] and len(h.sent) == 2
    assert all((state / name).read_bytes() == raw for name, raw in before.items())


def test_unsettled_activation_cannot_receive_projection_after_review_lends_lane(setup, monkeypatch):
    from ouroboros.skill_install_record import activation_journal_path
    from ouroboros.skill_loader import save_review_state, SkillReviewState

    h = setup
    _layout_fixture(h)
    installed = find_skill(h.drive, "weather")
    save_review_state(h.drive, "weather", SkillReviewState(status="clean", content_hash=installed.content_hash))
    review_file = h.drive / "state" / "skills" / "weather" / "review.json"
    before = review_file.read_bytes()
    journal = activation_journal_path(h.drive, "weather")

    def answer(request, slot, actor, **_kw):
        # A same-content replacement became provisional while the old wave was reading its frozen input.
        (h.installed / "resources" / "empty").mkdir(parents=True)
        journal.parent.mkdir(parents=True, exist_ok=True)
        journal.write_text('{"phase":"landing"}')
        actor.raw_text = "[]\nNO_FINDINGS"
        return actor

    monkeypatch.setattr(review_substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(h.sent, answer=answer))
    ref = _receipt(_call(h, reviewers=["t1"], reason="fixture"))
    assert review_file.read_bytes() == before
    assert review_ledger.load_record(h.drive, ref["record_id"])["verdict"]["aggregate"] == "PASS"


@pytest.mark.parametrize("renews", [False, True])
def test_same_hash_activation_checks_that_stale_review_cannot_project_later(setup, monkeypatch, renews):
    from ouroboros import skill_review_runner
    from ouroboros.utils import utc_now_iso

    h = setup
    earlier = _receipt(_call(h, reviewers=["t1"], reason="fixture"))
    _layout_fixture(h)
    replacement = _receipt(_call(h, candidate=h.selector, reviewers=["t1"], reason="fixture"))
    assert replacement["content_hash"] == earlier["content_hash"]
    name = "weather"
    job_path = skill_review_runner.review_job_state_path(h.drive, name)
    running = {**skill_review_runner.read_review_job(h.drive, name), "status": "running", "pid": os.getpid(),
               "heartbeat_monotonic": 0, "last_heartbeat_at": "2000-01-01T00:00:00+00:00", "finished_at": ""}
    skill_review_runner._write_review_job(job_path, running)
    assert skill_review_runner._running_job_interrupt_reason(running) == "heartbeat_stale"
    if renews:
        mark = skill_review_runner.mark_stale_review_job_interrupted

        def renew(*args, **kwargs):
            skill_review_runner._write_review_job(job_path, {**running, "last_heartbeat_at": utc_now_iso()})
            return mark(*args, **kwargs)

        monkeypatch.setattr(skill_review_runner, "mark_stale_review_job_interrupted", renew)

    activated = _activate(h, replacement)
    if renews:
        assert "review_running" in activated.text and not (h.installed / "resources").exists()
        return
    assert activated.status == "ok" and (h.installed / "resources" / "empty").is_dir()
    assert skill_review_runner.read_review_job(h.drive, name)["status"] == "interrupted"
    assert not skill_review_runner._can_persist_review_outcome(h.drive, name, earlier["content_hash"],
                                                              expected_job_id=earlier["job_id"])
    assert "Recorded skill review read at $0" in _call(h, review_reference=earlier)
    assert find_skill(h.drive, name).review.record_id == replacement["record_id"]


def test_activation_only_completion_records_installed_replacement_waiting_for_grants(setup, monkeypatch):
    from ouroboros.loop_tool_execution import _execute_single_tool, process_tool_results
    from ouroboros.skill_loader import save_enabled
    from ouroboros.task_finalization import build_completion_observations
    from ouroboros.tools.tool_discovery import resolve_gateway_call

    h = setup
    (h.candidate / "SKILL.md").write_text("---\nname: weather\ndescription: Fixture\nversion: 2.0\n"
        "type: extension\nentry: plugin.py\nplugin_api: '2.7'\npermissions: [tool, inject_chat]\n---\nFixture.\n")
    (h.candidate / "plugin.py").write_text("def register(api):\n    pass\n")
    monkeypatch.setenv("OUROBOROS_AUTO_GRANT_REVIEWED_SKILLS", "false")
    save_enabled(h.drive, "weather", True, actor="owner_ui")
    ref = _receipt(_call(h, candidate=h.selector, reviewers=["t1"], reason="fixture"))
    task_id = "activation-only"
    h.ctx.task_id = task_id
    tools = ToolRegistry(repo_dir=h.ctx.repo_dir, drive_root=h.drive)
    tools._ctx = h.ctx
    args = {"mode": "activate", "name": "weather", "candidate": h.selector, "review_reference": ref}
    call = resolve_gateway_call({"id": "activate", "function": {"name": "call_tool", "arguments": json.dumps({
        "name": "skill_update", "arguments": args})}}, tools=tools)
    assert call["function"]["name"] == "skill_update"
    result = _execute_single_tool(tools, call, h.drive / "logs", task_id)
    assert not result["is_error"], result["result"]
    assert json.loads(result["result"])["activation"] == "installed_awaiting_grants"
    trace = {"tool_calls": []}
    process_tool_results([result], [], trace, lambda _: None, tools=tools)
    row, = trace["tool_calls"]
    assert row["tool"] == "skill_update" and row["args"]["name"] == "weather" and row["args"]["mode"] == "activate"
    observation, = build_completion_observations(h.drive, {"id": task_id}, trace)["skill_state"]
    assert observation["content_hash"] == ref["content_hash"] and observation["review_status"] == "clean"
    assert observation["enabled"] and not observation["ready"] and observation["grants"]["blocked"]


def test_fresh_candidate_review_does_not_reuse_the_record_for_an_older_installed_layout(setup):
    from ouroboros.skill_grant_follow import installation_token
    from ouroboros.skill_loader import compute_content_hash

    h = setup
    args = {"candidate": h.selector, "reviewers": ["t1"], "reason": "fixture"}
    old = _receipt(_call(h, **args))
    base, token = compute_content_hash(h.installed), installation_token(h.drive, "weather", h.installed)
    (h.installed / "resources" / "empty").mkdir(parents=True)
    assert compute_content_hash(h.installed) == base and installation_token(h.drive, "weather", h.installed) == token

    fresh = _receipt(_call(h, **args))
    assert fresh["content_hash"] == old["content_hash"] and fresh["record_id"] != old["record_id"]
    assert len(h.sent) == 2 and len({row["retry_key"] for row in h.sent}) == 2
    assert _receipt(_call(h, **args)) == fresh and len(h.sent) == 2
    assert _activate(h, fresh).status == "ok"


def test_late_candidate_collection_keeps_installed_review_untouched(setup, monkeypatch):
    import queue
    import threading

    from ouroboros import model_wait, owner_mailbox, review_pause, skill_review_runner
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.review_collection import collect_change

    h = setup
    _payload(h.candidate, "1.0")  # The installed digest alone cannot distinguish the wave's authority.
    ordinary = _receipt(_call(h, reviewers=["t1"], reason="installed control"))
    job = skill_review_runner.review_job_state_path(h.drive, "weather")
    projection = job.with_name("review.json")
    before = (job.read_bytes(), projection.read_bytes())
    assert json.loads(before[1])["record_id"] == ordinary["record_id"]

    write_task_result(h.drive, h.ctx.task_id, "running", chat_id=7)
    h.ctx.owner_wait_callback = lambda *_a, **_k: "parked"
    h.ctx.task_attempt, h.ctx.current_task_type, h.ctx._loop_mailbox_seen_ids = 1, "task", set()
    h.ctx.task_lifecycle_bound = True
    release, ready = threading.Event(), threading.Event()
    callbacks, setup_calls = [], []
    notify_when_settled = review_pause.notify_when_settled

    def hold_notice(rows, notify, **kwargs):
        # Run the real local notice after the explicit collector reads the retained late answer.
        def capture(unknown):
            callbacks.append((notify, unknown))
            ready.set()

        return notify_when_settled(rows, capture, **kwargs)

    def answer(request, slot, actor, **kwargs):
        owner_mailbox.write_owner_message(h.drive, "Check the review later", h.ctx.task_id)
        assert release.wait(20), "the author did not leave the candidate wait"
        actor.raw_text = "[]\nNO_FINDINGS"
        return actor

    monkeypatch.setattr(review_pause, "notify_when_settled", hold_notice)
    monkeypatch.setattr(skill_review_runner, "_finish_review_setup", lambda *args: setup_calls.append(args[1]))
    monkeypatch.setattr(review_substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(h.sent, answer=answer))
    try:
        task = {"id": h.ctx.task_id, "chat_id": 7, "_attempt": 1}
        with model_wait.task_model_wait_scope(task=task, drive_root=h.drive, event_queue=queue.Queue(), worker_slot_held=False):
            ref = _receipt(_call(h, candidate=h.selector, reviewers=["t1"], reason="replacement"))
        pending = review_ledger.load_record(h.drive, ref["record_id"])
        wait = h.ctx._left_review_wait
        assert pending["state"] == "pending" and wait["record_id"] == ref["record_id"]
        assert ref["record_id"] != ordinary["record_id"] and ref["content_hash"] == ordinary["content_hash"]
        wave = {"record_id": ref["record_id"], "surface": "skill", "task_id": h.ctx.task_id}
        with pytest.raises(ValueError, match="nothing was decided or sent"):
            collect_change(h.ctx, wave, [{"seat_id": "t1", "operation_id": pending["rows"][0]["operation_id"]}])
    finally:
        release.set()

    assert ready.wait(20), "the candidate's late outcome did not reach its notice listener"
    assert review_ledger.load_record(h.drive, ref["record_id"])["state"] == "pending"
    result = collect_change(h.ctx, wave)
    assert (result["state"], result["aggregate"], result["cost"]["usd"]) == ("settled", "PASS", 0)
    [(notify, unknown)] = callbacks
    assert unknown == 0
    notify(unknown)
    assert wait["done"] and wait["noticed"] and wait["notice"].startswith("[Review settled]")
    settled = review_ledger.load_record(h.drive, ref["record_id"])
    mark = review_pause._left_review_mark({**wait, "drive_root": str(h.drive)}, None, [], "", settled)
    for message in (wait["notice"], mark["lines"][0]):
        assert 'skill_review(skill="weather", review_reference=' in message
        assert ref["record_id"] in message and ref["content_hash"] in message
        assert "setup automatically" not in message
    assert not setup_calls and (job.read_bytes(), projection.read_bytes()) == before and len(h.sent) == 2


def test_a_replacement_too_large_for_its_packet_reviewer_needs_one_who_reads_the_files(setup, monkeypatch):
    from ouroboros.tools import review_helpers, review_skill

    h = setup
    monkeypatch.setattr(review_helpers, "REVIEW_PROMPT_TOKEN_BUDGET", 1)
    monkeypatch.setattr(review_skill, "_seat_first_send", lambda *_a, **_kw: (2, 1))
    before = (h.installed / "meaning.txt").read_bytes()
    text = _call(h, candidate=h.selector, reviewers=["t1"], reason="small packet")
    ref = _receipt(text)
    record = review_ledger.load_record(h.drive, ref["record_id"])
    assert record["verdict"]["aggregate"] == "NOT_DISPATCHED" and not h.sent and "Settings › Agents" in text
    activation = _activate(h, ref)
    assert activation.status == "error" and "candidate_review_unavailable" in activation.text
    assert (h.installed / "meaning.txt").read_bytes() == before

    ref = _receipt(_call(h, candidate=h.selector, reviewers=["s1"], reason="native frozen folder"))
    record = review_ledger.load_record(h.drive, ref["record_id"])
    delivery = record["brief"]["skill"]["delivery"]["seats"]["s1"]
    assert delivery["form"] == "sources" and h.sent[-1]["session_root"] == record["subject"]["checkout"]
    assert record["rows"][0]["coverage"] != "complete", "no reader receipts are needed"
    assert _activate(h, ref).status == "ok"
    assert (h.installed / "meaning.txt").read_text() == "Payload 2.0" and len(h.sent) == 1


def test_detached_cross_task_reuse_issues_one_roundtrippable_reference(setup, monkeypatch):
    from ouroboros.owner_continue import binding_sha
    from ouroboros.skill_review_history import job_receipt_path
    from ouroboros.skill_review_runner import review_job_recorded
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import patch_document

    h = setup
    args = {"candidate": h.selector, "reviewers": ["t1"], "reason": "fixture"}
    first = _receipt(_call(h, **args))
    for relative in ("__pycache__/normal.pyc", ".ouroboros_env/node/node_modules/dep/package.json",
                     ".pytest_cache/v/cache/lastfailed"):
        cache_file = h.installed / relative
        cache_file.parent.mkdir(parents=True)
        cache_file.write_text("{}", encoding="utf-8")
    h.ctx = copy(h.ctx)
    h.ctx.task_id = "recipient"
    second = _receipt(_call(h, **args))
    assert second == {**first, "job_id": second["job_id"]} and len(h.sent) == 1
    assert job_receipt_path(h.drive, second["job_id"]).is_file()
    assert not review_job_recorded(h.drive, "weather", second["content_hash"])
    assert ledger_history_rows(h.drive, "weather") == [] and not (h.drive / "state" / "skills" / "weather").exists()

    def read_at_zero():
        header, body = _call(h, review_reference=second).split("\n", 1)
        read = json.loads(body)
        assert "$0" in header and read["aggregate"] == "PASS"
        assert read["cost"]["usd"] == 0.0 and read["skill_review_reference"] == second

    read_at_zero()
    write_task_result(h.drive, "recipient", "completed", chat_id=7)
    write_task_result(h.drive, "recipient-next", "running", chat_id=7)
    binding = {"successor_task_id": "recipient-next"}
    patch_document(h.drive, "recipient", lambda current: {**current, "continued_by": {
        "successor_task_id": "recipient-next", "binding": binding, "binding_sha256": binding_sha(binding), "state": "admitted"}})
    h.ctx.task_id = "recipient-next"
    read_at_zero()
    h.ctx.task_id = "stranger"
    refused = _call(h, review_reference=second)
    assert "does not identify a readable review" in refused and '"rows"' not in refused
    h.ctx.task_id = "recipient-next"
    assert _activate(h, second).status == "ok" and len(h.sent) == 1


def test_installed_comparison_uses_the_activated_record_and_exact_preserved_bytes(setup, monkeypatch):
    h = setup

    def answer(request, slot, actor, **kwargs):
        actor.raw_text = json.dumps([{"item": "bug_hunting", "verdict": "FAIL",
                                      "severity": "advisory", "reason": "advice for the replacement"}])
        return actor

    monkeypatch.setattr(review_substrate.ReviewCoordinator, "_run_slot", shared.golden_physical_seam(h.sent, answer=answer))
    ref = _receipt(_call(h, candidate=h.selector, reviewers=["t1"], reason="fixture"))
    record = review_ledger.load_record(h.drive, ref["record_id"])
    assert _activate(h, ref).status == "ok"
    installed = find_skill(h.drive, "weather", repo_path="")
    assert installed.review.record_id == ref["record_id"] and ledger_history_rows(h.drive, "weather") == []
    earlier = earlier_verdict(h.drive, installed)
    assert earlier["record_id"] == ref["record_id"] and earlier["files"] == record["subject"]["files"]
    assert earlier["findings"][0]["reason"] == "advice for the replacement"
    (h.installed / "meaning.txt").write_text("Later installed edit", encoding="utf-8")
    installed = find_skill(h.drive, "weather", repo_path="")
    subject = skill_subject(h.ctx, installed, installed.content_hash, drive_root=h.drive, governance_root=h.ctx.repo_dir)
    change = change_since(h.drive, installed, subject)
    assert change["record_id"] == ref["record_id"] and change["modified"] == ["meaning.txt"]
    assert "-Payload 2.0\n+Later installed edit" in change["diffs"]["meaning.txt"]
    retained = Path(record["subject"]["checkout"]) / "meaning.txt"
    retained.write_text("Unreviewed bytes", encoding="utf-8")
    assert change_since(h.drive, installed, subject)["diffs"]["meaning.txt"] is None


@pytest.mark.parametrize("root", ["task_drive", "artifact_store"])
def test_capture_in_task_roots_verifies_binary_and_modes(setup, root):
    from ouroboros.tool_access import resource_root_path

    h = setup
    candidate = _payload(resource_root_path(h.ctx, root) / "staged", "2.0")
    file = candidate / "binary.dat"
    file.write_bytes(b"\xfffixture\x00\r\n")
    file.chmod(0o755)
    with skill_candidate.prepare_candidate(h.ctx, "weather", {"root": root, "path": "staged"}) as p:
        snapshot = p.skill.skill_dir / "binary.dat"
        assert p.skill.name == "weather" and p.skill.manifest.name == "Display name"
        assert snapshot.read_bytes() == file.read_bytes()
        if os.name != "nt":
            assert snapshot.stat().st_mode & 0o777 == 0o755


def test_candidate_binding_is_required_before_source_capture(setup):
    h = setup
    for selector in (
        {"root": "runtime_data", "path": "skills/external/weather"},
        {"root": "user_files", "path": "data/skills/external/weather"},
        {"root": "active_workspace", "path": "../data/skills/external/weather"},
        {"root": "active_workspace", "path": str(h.candidate)},
        {"path": "replacement"},
        {**h.selector, "hidden": True},
    ):
        with pytest.raises(SkillInstallError):
            with skill_candidate.prepare_candidate(h.ctx, "weather", selector):
                pytest.fail("refused source was captured")
    assert h.sent == [] and "Review reference:" not in _call(h, candidate=None)


@pytest.mark.parametrize("name", [".clawhub.json", ".git", "__pycache__", "GRANTS.JSON", "skill.json"])
def test_candidate_refuses_hidden_control_or_ambiguous_manifest(setup, name):
    h = setup
    (h.candidate / name).write_text("{}", encoding="utf-8")
    with pytest.raises(SkillInstallError) as exc:
        with skill_candidate.prepare_candidate(h.ctx, "weather", h.selector):
            pytest.fail("refused file was captured")
    assert exc.value.code == "candidate_invalid"


def test_activation_preparation_refuses_late_git_inside_installed_target(setup, monkeypatch):
    h = setup
    load = skill_candidate._load_snapshot

    def add_git(*args):
        (h.installed / "child").mkdir()
        (h.installed / "child" / ".git").write_text("gitdir: fixture", encoding="utf-8")
        return load(*args)

    monkeypatch.setattr(skill_candidate, "_load_snapshot", add_git)
    with pytest.raises(SkillInstallError) as exc:
        with skill_candidate.prepare_candidate(h.ctx, "weather", h.selector, activating=True):
            pytest.fail("worktree was considered replaceable")
    assert exc.value.code == "candidate_target_git"


def test_confined_capture_limit_and_no_follow(setup, monkeypatch):
    h = setup
    monkeypatch.setattr(skill_candidate, "_MAX_ENTRIES", 2)
    with skill_candidate.prepare_candidate(h.ctx, "weather", h.selector):
        pass  # the exact limit is accepted
    extra = h.candidate / "third.txt"
    extra.write_text("already one too many", encoding="utf-8")
    with pytest.raises(SkillInstallError) as exc:
        with skill_candidate.prepare_candidate(h.ctx, "weather", h.selector):
            pytest.fail("truncated review was admitted")
    assert exc.value.code == "candidate_too_large"
    extra.unlink()
    monkeypatch.setattr(skill_candidate, "_MAX_ENTRIES", 3)
    try:
        extra.symlink_to(h.installed / "meaning.txt")
    except OSError:
        pytest.skip("creating symlinks is unavailable on the test host")
    with pytest.raises(SkillInstallError):
        with skill_candidate.prepare_candidate(h.ctx, "weather", h.selector):
            pytest.fail("symlink was followed or silently omitted")


def test_bad_candidate_syntax_does_not_spend_a_review(setup):
    h = setup
    (h.candidate / "bad.py").write_text("def broken\n", encoding="utf-8")
    text = _call(h, candidate=h.selector, reviewers=["t1"], reason="fixture")
    assert "deterministic skill_preflight failed" in text and not h.sent
    assert "Review reference:" not in text and not (h.drive / "state" / "skills" / "weather").exists()
