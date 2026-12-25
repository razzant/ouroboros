"""The operator script drives the SAME planning organ ``plan_task`` uses — one revision
(goal, plan prose, done_when, affected paths) and one ask to the configured council — in an
isolated drive root; ``--dry-run`` assembles the deliveries and dispatches and places nothing. A real
run releases its managed session copies through the drive's existing custody once its seats settle."""
from __future__ import annotations

import importlib.util
import json
import pathlib
import subprocess
import types

import pytest

from tests._store_shared import result_exists


def _load_script_module(repo_root):
    path = repo_root / "scripts" / "run_plan_review.py"
    spec = importlib.util.spec_from_file_location("run_plan_review_script", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _slots():
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_substrate import ReviewSlot
    from ouroboros.tools.plan_review_runtime import PLAN_REVIEW_MAX_TOKENS

    return [ReviewSlot(slot_id="slot_1", model="fake/reviewer", effort="high", role_hint="plan reviewer",
                       route=ReviewRouteKind.API_CHAT, max_tokens=PLAN_REVIEW_MAX_TOKENS, default_temperature=0.2,
                       native_retrieval_override=False)]


def _args(tmp_path, workspace, plan_path, done_when_path, evidence_file, **over):
    base = dict(plan=str(plan_path), goal="Test the planning organ script", done_when_json=str(done_when_path),
                affected_path=[], attach=[str(evidence_file), "https://example.com/spec"], ask=[], message="First look.",
                subject_root=str(workspace), drive_root=str(tmp_path / "drive"), task_id="", dry_run=False, output="")
    base.update(over)
    return types.SimpleNamespace(**base)


def _fixture(tmp_path, monkeypatch):
    import pathlib

    from ouroboros.tools import plan_ask

    repo = pathlib.Path(__file__).resolve().parents[1]
    script = _load_script_module(repo)
    monkeypatch.setattr(plan_ask, "plan_review_slots", lambda default_effort="": _slots())
    monkeypatch.setattr("ouroboros.tools.plan_dialogue.session_input_limits", lambda _slots: {})
    workspace = tmp_path / "ws"
    workspace.mkdir()
    plan_path = tmp_path / "plan.md"
    plan_path.write_text("# Plan\n\nImplement the accepted phase.\n", encoding="utf-8")
    done_when_path = tmp_path / "done_when.json"
    done_when_path.write_text(json.dumps([{"id": "c1", "claim": "tests green", "support": "run the suite"}]), encoding="utf-8")
    evidence_file = workspace / "notes.txt"
    evidence_file.write_text("inspect the existing SSOT", encoding="utf-8")
    return script, workspace, plan_path, done_when_path, evidence_file


def test_run_plan_review_script_writes_a_revision_and_asks_the_council(monkeypatch, tmp_path):
    from ouroboros import plan_record

    script, workspace, plan_path, done_when_path, evidence_file = _fixture(tmp_path, monkeypatch)
    captured = {}

    async def fake_run_slots(ctx, slots, *, system_prompt, user_content, session_task="", session_root="", output_contract="",
                             slot_messages=None, slot_session_tasks=None, request_policy=None, session_threads=None,
                             retry_key="", reconciliation_identity=None, release_at_dispatch=False, reserved_operations=None):
        captured.update(task_id=ctx.task_id, slots=[s.slot_id for s in slots], system_prompt=system_prompt,
                        user_content=user_content, retry_key=retry_key,
                        reconciliation_identity=reconciliation_identity, release_at_dispatch=release_at_dispatch,
                        reserved_operations=reserved_operations)
        return [{"slot_id": s.slot_id, "model": s.model, "request_model": s.model, "route": "api_chat",
                 "host_file_read_attestation": "host_assembled_packet",
                 "text": json.dumps({"prose": "Sound.", "objections": [], "withdrawn": []}), "error": None,
                 "prompt_ref": {}, "response_ref": {}, "tokens_in": 1, "tokens_out": 1, "cost": 0.0,
                 "operation_id": reserved_operations[s.slot_id], "operation_state": "settled"} for s in slots]

    monkeypatch.setattr("ouroboros.tools.plan_ask.run_plan_review_slots", fake_run_slots)

    output = script._run(_args(tmp_path, workspace, plan_path, done_when_path, evidence_file))

    assert "RESOLVED PLAN CONFIG" in output and "PLAN RECORD" in output and "PLAN TASK OUTPUT" in output
    assert captured["task_id"] == "plan-review-cli" and captured["slots"] == ["slot_1"]
    record_id = captured["reconciliation_identity"]["plan_record_id"]  # the ask's ledger record, minted before the send
    assert record_id.startswith("rl-")
    assert captured["retry_key"] == f"plan_ask:plan-review-cli:a1:{record_id}"  # an ask is a send: the runtime has no $0 collection
    assert captured["release_at_dispatch"] is True
    assert captured["reconciliation_identity"]["plan_ask_id"] == "a1"
    [seat] = plan_record.load_plan_record(tmp_path / "drive", "plan-review-cli")["asks"][0]["participants"]
    assert seat["operation_id"] == captured["reserved_operations"]["slot_1"]
    assert "Implement the accepted phase." in captured["user_content"] and "tests green" in captured["user_content"]
    assert "inspect the existing SSOT" in captured["user_content"]
    assert "| https://example.com/spec | url_not_fetched |" in captured["user_content"]
    assert "weighs an INTENTION" in captured["system_prompt"]
    assert '"status": "answered"' in output and "Revision 1 recorded" in output
    assert result_exists(tmp_path / "drive", "plan-review-cli")
    assert "MANAGED SESSION COPIES" not in output  # no seat read a managed copy: nothing to release


def test_run_plan_review_script_dry_run_assembles_and_dispatches_nothing(monkeypatch, tmp_path):
    from ouroboros.tools import plan_ask

    script, workspace, plan_path, done_when_path, evidence_file = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.tools.plan_ask.run_plan_review_slots",
                        lambda *_a, **_k: pytest.fail("a dry run dispatches nobody"))
    # Nor does it place a copy where a managed work engine reads: no run would ever release it.
    monkeypatch.setattr("ouroboros.tools.plan_dialogue.session_copies",
                        lambda *_a, **_k: pytest.fail("a dry run places no managed session copy"))
    asked, real = [], plan_ask.prepare_ask
    monkeypatch.setattr(plan_ask, "prepare_ask", lambda *a, **k: asked.append(k) or real(*a, **k))

    output = script._run(_args(tmp_path, workspace, plan_path, done_when_path, evidence_file, dry_run=True))

    assert "PLAN ASK DRY RUN" in output and '"seat_id": "slot_1"' in output
    assert "Implement the accepted phase." in output and "tests green" in output
    # The preview uses the seat's fitted packet, not the common input before conversation layout.
    assert '"estimated_send_chars_per_participant"' in output and '"room_delivery_per_participant"' in output
    assert "the room kept for its instructions" in output  # an estimate says what it counts
    assert "no managed copies placed or review requests dispatched" in output
    assert "precede source placement, with body-plan books inline and file copies pending" in output
    assert "## YOUR PANEL SEAT\n\n`slot_1`" in output and "weighs an INTENTION" in output
    assert not result_exists(tmp_path / "drive", "plan-review-cli")
    assert [call["place_copies"] for call in asked] == [False]
    assert not (tmp_path / "drive" / "task_drives" / "plan-review-cli" / "session_scratch_owners").exists()


def _recorded_copies(drive, task_id="plan-review-cli"):
    """What a managed run's ``plan_work_copy`` leaves in its drive: the copies' record and their open-scratch note."""
    from ouroboros.review_session_preparation import PLAN_SOURCES_KEY
    from ouroboros.workspace_preflight import OPEN_SCRATCH_DIR, SESSION_SCRATCH_DIRNAME

    owner = drive / "task_drives" / task_id / SESSION_SCRATCH_DIRNAME / PLAN_SOURCES_KEY
    owner.mkdir(parents=True)
    (owner / "scratch.json").write_text(json.dumps({"path": "/staging/scratch/obs-1/w"}), encoding="utf-8")
    note = drive / OPEN_SCRATCH_DIR / task_id / f"{PLAN_SOURCES_KEY}.json"
    note.parent.mkdir(parents=True)
    note.write_text(json.dumps({"owner": str(owner)}), encoding="utf-8")
    return owner, note


def _release_doubles(monkeypatch, hold, *, drained=True):
    """Use a real handoff; observe the single entry given to the remover without deleting any scratch."""
    calls = []
    monkeypatch.setattr("ouroboros.review_operation.drain_local_review_attempts",
                        lambda task_id, *, timeout_sec, spare_detached=False:
                        calls.append(("drain", task_id, timeout_sec)) or {"drained": drained})
    monkeypatch.setattr("ouroboros.plan_record.load_plan_record", lambda *_: {"asks": []})
    monkeypatch.setattr("ouroboros.session_scratch._run_hold", lambda root, task_id, wait=True: hold)
    monkeypatch.setattr("ouroboros.session_scratch.release_trash_entry",
                        lambda root, entry: calls.append(("release", entry)) or (False, []))
    monkeypatch.setattr("ouroboros.maintenance_retirement._remove_entry", lambda entry: calls.append(("remove", entry)))
    return calls


def test_run_plan_review_script_releases_its_managed_copies_once_its_seats_settle(monkeypatch, tmp_path):
    from ouroboros.task_custody import _TRASH_DIR  # where ``_retire_record`` publishes a released record

    script = _load_script_module(pathlib.Path(__file__).resolve().parents[1])
    drive = tmp_path / "drive"
    calls = _release_doubles(monkeypatch, "")
    assert script._release_managed_copies(drive, "plan-review-cli") == {} and calls == []  # none recorded: no wait
    owner, note = _recorded_copies(drive)
    neighbor = drive / _TRASH_DIR / "other"
    neighbor.mkdir(parents=True)
    assert script._release_managed_copies(drive, "plan-review-cli") == {"released": str(owner)}
    # The record went to the drive's custody trash, bound to its task, where the trash's remover finds it.
    [entry] = set((drive / _TRASH_DIR).iterdir()) - {neighbor}
    assert calls == [("drain", "plan-review-cli", 0), ("release", entry), ("remove", entry)]
    moved = entry / "session_scratch_owners" / "plan-sources"
    assert entry.name.startswith("plan-review-cli+scratch-")
    assert json.loads((moved / "scratch.json").read_text("utf-8")) == {"path": "/staging/scratch/obs-1/w"}
    assert json.loads((moved / "handoff.json").read_text("utf-8")) == {"task_id": "plan-review-cli"}
    assert not owner.exists() and not note.exists()


def test_run_plan_review_script_keeps_managed_copies_a_run_still_holds(monkeypatch, tmp_path):
    script = _load_script_module(pathlib.Path(__file__).resolve().parents[1])
    drive = tmp_path / "drive"
    owner, note = _recorded_copies(drive)
    _release_doubles(monkeypatch, "", drained=False)
    assert script._release_managed_copies(drive, "plan-review-cli")["held"] == "review_pending"
    calls = _release_doubles(monkeypatch, "run_open")
    assert script._release_managed_copies(drive, "plan-review-cli") == {"record": str(owner), "held": "run_open"}
    assert calls == [("drain", "plan-review-cli", 0)]
    assert (owner / "scratch.json").is_file() and note.is_file()


@pytest.mark.parametrize("failure_kind", ["publish", "timeout", "executor_refusal", "admission_closed", "interrupt", "unexpected"])
def test_run_plan_review_script_reports_cleanup_failure_without_losing_the_answer(
    monkeypatch, tmp_path, capsys, failure_kind,
):
    from ouroboros.tools.shell_process import CommandAdmissionClosed

    refused = RuntimeError("the executor network could not be checked; nothing was started")
    refused.process_not_started = True
    failure = {
        "publish": OSError("fixture could not publish to custody trash"),
        "timeout": subprocess.TimeoutExpired(["fixture-cleanup"], 1),
        "executor_refusal": refused,
        "admission_closed": CommandAdmissionClosed("Stop closed admission"),
        "interrupt": KeyboardInterrupt(),
        "unexpected": RuntimeError("unexpected release defect"),
    }[failure_kind]
    script = _load_script_module(pathlib.Path(__file__).resolve().parents[1])
    drive, output_path, plan_path = tmp_path / "drive", tmp_path / "out.txt", tmp_path / "plan.md"
    plan_path.write_text("Plan for the fixture.", encoding="utf-8")
    owner, note = _recorded_copies(drive)
    original = (owner / "scratch.json").read_bytes()
    calls = _release_doubles(monkeypatch, "")

    def fail_release(root, entry):
        assert root == drive
        calls.append(("release", entry))
        raise failure

    def fail_publish(root, staged):
        from ouroboros.task_custody import _STAGING_DIR

        assert root == drive and staged.parent == drive / _STAGING_DIR
        calls.append(("publish", staged))
        raise failure

    monkeypatch.setattr(script, "_load_settings_into_env", lambda: None)
    monkeypatch.setattr("ouroboros.tools.plan_ask.plan_review_slots", _slots)
    monkeypatch.setattr("ouroboros.tools.plan_review._handle_plan_task", lambda *_a, **_k: "Settled council answer.")
    monkeypatch.setattr("ouroboros.plan_record.load_plan_record", lambda *_: {"asks": [], "goal": "Recorded goal"})
    monkeypatch.setattr("ouroboros.task_results.write_task_result", lambda *_a, **_k: None)
    monkeypatch.setattr("ouroboros.work_domain.managed", lambda: True)
    monkeypatch.setattr("ouroboros.force_remove.force_rmtree", lambda _path: None)
    if failure_kind == "publish":
        monkeypatch.setattr("ouroboros.workspace_preflight._publish_released", fail_publish)
    else:
        monkeypatch.setattr("ouroboros.session_scratch.release_trash_entry", fail_release)
    monkeypatch.setattr("sys.argv", ["run_plan_review.py", "--plan", str(plan_path), "--drive-root", str(drive),
                                    "--output", str(output_path)])

    if failure_kind in {"publish", "timeout", "executor_refusal"}:
        assert script.main() == 0
        output = capsys.readouterr().out
        assert output_path.read_text(encoding="utf-8") == output
        assert '"goal": "Recorded goal"' in output and "Settled council answer." in output
        copies = json.loads(output.split("MANAGED SESSION COPIES\n", 1)[1].split("\n", 1)[1])
        assert copies == {"record": str(calls[-1][1]), "held": f"{type(failure).__name__}: {failure}"}
    else:
        with pytest.raises(type(failure)) as raised:
            script.main()
        assert raised.value is failure
        assert capsys.readouterr().out == "" and not output_path.exists()

    [drain, stopped_at] = calls  # all paths preserve the record at its last location; no removal or retry
    assert drain == ("drain", "plan-review-cli", 0)
    assert stopped_at[0] == ("publish" if failure_kind == "publish" else "release")
    assert note.exists() is (failure_kind == "publish")
    assert not (owner / "scratch.json").exists()
    assert (stopped_at[1] / "session_scratch_owners" / "plan-sources" / "scratch.json").read_bytes() == original


def test_run_plan_review_script_refuses_a_task_id_no_folder_may_carry(tmp_path):
    script = _load_script_module(pathlib.Path(__file__).resolve().parents[1])
    with pytest.raises(SystemExit, match="--task-id"):
        script._context(types.SimpleNamespace(task_id="../elsewhere", drive_root=str(tmp_path / "drive"),
                                              subject_root=""))
    assert not (tmp_path / "drive").exists()


def test_run_plan_review_script_has_no_personal_key_fallback():
    import pathlib

    repo = pathlib.Path(__file__).resolve().parents[1]
    text = (repo / "scripts" / "run_plan_review.py").read_text(encoding="utf-8")
    assert "file1.txt" not in text


def test_run_plan_review_script_has_only_the_new_form_flags(monkeypatch, capsys):
    import pathlib
    import sys

    repo = pathlib.Path(__file__).resolve().parents[1]
    script = _load_script_module(repo)
    received = []
    monkeypatch.setattr(script, "_load_settings_into_env", lambda: None)
    monkeypatch.setattr(script, "_run", lambda args: received.append(vars(args)) or "parsed")
    monkeypatch.setattr(sys, "argv", [
        "run_plan_review.py", "--goal", "goal", "--plan", "plan.md",
        "--done-when-json", "outcomes.json", "--affected-path", "a.py", "--affected-path", "b.py",
        "--attach", "notes.txt", "--attach", "task:evidence", "--ask", "council",
        "--message", "review this", "--dry-run",
    ])

    assert script.main() == 0
    assert capsys.readouterr().out == "parsed\n"
    [args] = received
    assert {key: args[key] for key in (
        "goal", "plan", "done_when_json", "affected_path", "attach", "ask", "message", "dry_run",
    )} == {
        "goal": "goal", "plan": "plan.md", "done_when_json": "outcomes.json",
        "affected_path": ["a.py", "b.py"], "attach": ["notes.txt", "task:evidence"],
        "ask": ["council"], "message": "review this", "dry_run": True,
    }

    for retired in ("--spec-json", "--evidence", "--context-level", "--plan-class", "--files-to-touch", "--include-tests", "--scout-handoff"):
        monkeypatch.setattr(sys, "argv", ["run_plan_review.py", "--plan", "plan.md", retired, "fixture"])
        with pytest.raises(SystemExit) as exc:
            script.main()
        assert exc.value.code == 2
        assert f"unrecognized arguments: {retired}" in capsys.readouterr().err
    assert len(received) == 1, "invalid CLI arguments must not dispatch a review"
