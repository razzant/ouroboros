"""Main control during a self-update (#283).

Conversation admission is separate from repo-writing permission: while the ONE
authorized assisted resolver holds the repository the owner keeps talking to
Main, steering reaches the resolver through the ordinary mailbox, the registry
guard still refuses repo tools to that conversation, and the server's own
owner-control path is resident BEFORE conflict markers land in the live tree.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

import supervisor.git_ops as git_ops
import supervisor.update_merge as update_merge
import supervisor.worker_chat_lane as lane
import supervisor.workers as workers
from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY
from tests.conversation_carrier_support import dispatched_tasks, isolate_lane_pool, lane_rows

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
RESOLVER_ID = "update_assisted_merge_abc12345"
_TX = {
    "task_id": RESOLVER_ID,
    "pre_update_sha": "a" * 40,
    "target_sha": "b" * 40,
    "local_snapshot": "a" * 40,
    "pre_update_branch": "ouroboros",
    "owner_chat_id": 1,
}
SAVED_NOTICE = ("Your message is saved. It starts by itself when the update ends or after a Restart. "
                "If its card shows Resume, press it.")


@pytest.fixture(autouse=True)
def _reset_writer_admission():
    workers.open_repo_writer_admission()
    yield
    workers.open_repo_writer_admission()


@pytest.fixture
def tx_repo(tmp_path, monkeypatch):
    """A checkout whose ``.git`` holds the durable update marker."""
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    return repo


def _write_tx(phase: str) -> dict:
    tx = dict(_TX, phase=phase)
    update_merge.write_update_tx(tx)
    return tx


# --- admission predicate -----------------------------------------------------


@pytest.mark.parametrize("phase", ["assisted_resolution", "committing_assisted"])
def test_resolver_held_update_admits_conversation(tx_repo, phase):
    tx = _write_tx(phase)
    # A post-restart resume: only the durable marker closes the gate.
    assert lane.conversation_admitted_during_update(f"managed_update_tx:{phase}")
    # The same process: the assisted latch of this very transaction.
    assert lane.conversation_admitted_during_update(update_merge.assisted_writer_gate_reason(tx))
    # A destructive window latched over the same marker still refuses.
    for destructive in ("managed_update:rollback", "managed_update:smart",
                        "managed_update:replace_recovery", "managed_update:manual_rollback"):
        assert not lane.conversation_admitted_during_update(destructive), destructive
    # A latch of a DIFFERENT assisted transaction is not this one.
    assert not lane.conversation_admitted_during_update("managed_update:assisted:other")


@pytest.mark.parametrize("phase", [
    "materializing_assisted", "committing", "gate_blocked",
])
def test_destructive_and_unproven_phases_keep_refusing(tx_repo, phase):
    _write_tx(phase)
    assert not lane.conversation_admitted_during_update(f"managed_update_tx:{phase}")


def test_open_gate_admits_and_unreadable_markers_fail_closed(tx_repo):
    assert lane.conversation_admitted_during_update("")
    # Destructive prologue before any marker exists.
    assert not lane.conversation_admitted_during_update("managed_update:smart")
    marker = tx_repo / ".git" / update_merge.UPDATE_TX_MARKER_NAME
    marker.write_text("{not json", encoding="utf-8")
    assert not lane.conversation_admitted_during_update("managed_update_tx:corrupt")
    marker.write_text(json.dumps({**_TX, "phase": "assisted_resolution",
                                  SCHEMA_VERSION_KEY: update_merge.UPDATE_TX_SCHEMA_VERSION + 1}),
                      encoding="utf-8")
    assert not lane.conversation_admitted_during_update("managed_update_tx:assisted_resolution")


# --- chat lanes ----------------------------------------------------------------


def _wire_gate(monkeypatch, reason: str, notices: list):
    # Admission and handoff must see the same local latch over the marker written by _write_tx.
    if not reason.startswith("managed_update_tx:"):
        workers.close_repo_writer_admission(reason)
    assert workers.repo_writer_admission_closed() == reason
    monkeypatch.setattr(workers, "send_with_budget", lambda _chat_id, text, **_k: notices.append(text))


def _lane_carrier(monkeypatch, tmp_path):
    """The real lane admission over a fresh pool table with one ready carrier (owner decision 1A)."""
    from supervisor import message_bus

    monkeypatch.setattr(message_bus, "get_bridge", lambda: SimpleNamespace(send_chat_action=lambda *a, **k: None))
    [spare] = isolate_lane_pool(monkeypatch, tmp_path / "data")
    return spare


def test_direct_lane_runs_the_turn_while_the_resolver_holds_the_repo(tx_repo, tmp_path, monkeypatch):
    tx = _write_tx("assisted_resolution")
    notices = []
    _wire_gate(monkeypatch, update_merge.assisted_writer_gate_reason(tx), notices)
    spare = _lane_carrier(monkeypatch, tmp_path)

    lane.handle_chat_direct(1, "how is the update going?")

    # Admitted to the lane and handed to its carrier: the body runs there, never in this process.
    [row] = lane_rows(workers).values()
    assert row["task"]["text"] == "how is the update going?" and row["worker_id"] == spare.wid
    assert [task["text"] for task in dispatched_tasks(spare)] == ["how is the update going?"]
    assert notices == []


def _saved_words(text):
    """The one queued row of words the closed door saved, with the first step its carrier owes."""
    [row] = [task for task in workers.PENDING if task["text"] == text]
    assert row["_execution_owner"]["lane"] == "conversation" and row["_conversation_prepare"]
    return row


@pytest.mark.parametrize("phase, reason", [("materializing_assisted", "managed_update_tx:materializing_assisted"),
                                           ("assisted_resolution", "managed_update:rollback")])
def test_words_written_while_the_tree_changes_are_saved_and_start_by_themselves(tx_repo, tmp_path, monkeypatch, phase, reason):
    """21 December, 16:11: words typed in Main during an update were thrown back with "Try this message again when it
    finishes". No body may run over a changing tree; the words wait in the durable queue and start once it opens."""
    from supervisor import queue, worker_assignment

    _write_tx(phase)
    notices = []
    _wire_gate(monkeypatch, reason, notices)
    spare = _lane_carrier(monkeypatch, tmp_path)

    lane.handle_chat_direct(1, "hello?", task_metadata={"origin_message_ref": {"chat_id": 1, "client_message_id": "typed"}})

    assert lane_rows(workers) == {} and dispatched_tasks(spare) == []
    assert notices == [SAVED_NOTICE]
    row = _saved_words("hello?")
    assert update_merge.clear_update_tx()
    workers.open_repo_writer_admission()
    assert worker_assignment._assign_returned_turns(queue, 10.0, set())
    assert [task["id"] for task in dispatched_tasks(spare)] == [row["id"]] and not workers.PENDING


def test_a_live_call_cannot_wait_and_is_refused_while_the_tree_changes(tx_repo, tmp_path, monkeypatch):
    from ouroboros.live_conversation import LiveConversationTurn

    _write_tx("materializing_assisted")
    notices = []
    _wire_gate(monkeypatch, "managed_update_tx:materializing_assisted", notices)
    _lane_carrier(monkeypatch, tmp_path)
    call = object.__new__(LiveConversationTurn)
    object.__setattr__(call, "model", "fixture/voice")

    lane.handle_chat_direct(1, "hello?", realtime_turn=call)

    assert lane_rows(workers) == {} and not workers.PENDING
    assert len(notices) == 1 and notices[0].startswith("🔒")


def test_saved_words_start_beside_a_resolver_that_holds_the_tree(tx_repo, tmp_path, monkeypatch):
    """The files stopped changing and a resolver works on the conflicts, maybe for an hour: a new message is answered
    then, so the saved one may not wait behind it for the update's end. Other queued work still waits."""
    from supervisor import queue, worker_assignment

    _write_tx("materializing_assisted")
    _wire_gate(monkeypatch, "managed_update_tx:materializing_assisted", [])
    spare = _lane_carrier(monkeypatch, tmp_path)
    lane.handle_chat_direct(1, "hello?", task_metadata={"origin_message_ref": {"chat_id": 1, "client_message_id": "typed"}})
    row = _saved_words("hello?")
    assert worker_assignment._assign_returned_turns(queue, 10.0, set()) and dispatched_tasks(spare) == []
    workers.close_repo_writer_admission(update_merge.assisted_writer_gate_reason(_write_tx("assisted_resolution")))
    assert not workers.repo_writer_task_allowed({"id": "work", "type": "task", "metadata": {}})
    assert worker_assignment._assign_returned_turns(queue, 10.0, set())
    assert [task["id"] for task in dispatched_tasks(spare)] == [row["id"]] and not workers.PENDING


def test_the_next_words_join_the_ones_the_closed_door_saved(tx_repo, tmp_path, monkeypatch):
    """"Do it on Monday", "no, on Tuesday": two authors would act on them side by side once the door opens. As beside a
    turn that awaits its carrier, one turn reads both; words sent as new work still start their own."""
    from ouroboros import owner_mailbox, server_owner_routing
    from ouroboros.conversation_lease import follow_loop_admission
    from ouroboros.server_routing_context import addressable_roots
    from supervisor import queue, worker_assignment
    from tests.test_new_work_choice import ASSIGNED

    _write_tx("materializing_assisted")
    _wire_gate(monkeypatch, "managed_update_tx:materializing_assisted", [])
    spare = _lane_carrier(monkeypatch, tmp_path)
    origin = {"origin_message_ref": {"chat_id": 1, "client_message_id": "first"}}
    lane.handle_chat_direct(1, "Do it on Monday", task_metadata=origin)
    row = _saved_words("Do it on Monday")
    # The author this update cut stands in RUNNING until the next start, and reads nothing before it.
    workers.RUNNING["cut-author"] = {"task": {**row, "id": "cut-author"}, "attempt": 1, "lane": "conversation",
                                     "worker_id": 7, "retained_for_boot": True}
    ctx = SimpleNamespace(DRIVE_ROOT=workers.DRIVE_ROOT, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                          BUDGET_ROOT_FENCES=queue.BUDGET_ROOT_FENCES)

    def next_words(text, message_id, **metadata):
        return server_owner_routing._route_main_followup(ctx, 1, text, message_id, task_metadata=metadata)

    assert next_words("No, on Tuesday", "second") == row["id"]
    assert next_words("And a separate thing", "third", new_work=ASSIGNED) == ""
    assert [entry["text"] for entry in owner_mailbox.drain_owner_entries(workers.DRIVE_ROOT, row["id"], set())] == ["No, on Tuesday"]
    assert [task["id"] for task in workers.PENDING] == [row["id"]]
    chosen = addressable_roots(ctx)
    waiting = list(workers.PENDING)
    workers.PENDING.clear()  # my human stops it while the next message is on its way: the words start a turn of their own
    assert server_owner_routing._route_main_followup(ctx, 1, "Are you there?", "fourth", task_metadata={}, roots=chosen) == ""
    workers.PENDING.extend(waiting)  # or it starts meanwhile and has read its last words, its answer not stored yet
    assert update_merge.clear_update_tx()
    assert worker_assignment._assign_returned_turns(queue, 10.0, set())
    [started] = dispatched_tasks(spare)
    assert started["id"] == row["id"] and lane.open_owner_intake(started, workers.DRIVE_ROOT)
    follow_loop_admission(SimpleNamespace(drive_root=workers.DRIVE_ROOT, task_id=row["id"], task_attempt=1,
                                          task_metadata=started["metadata"]), False)  # its final drain
    assert server_owner_routing._route_main_followup(ctx, 1, "Still there?", "fifth", task_metadata={}, roots=chosen) == ""
    assert [entry["text"] for entry in owner_mailbox.drain_owner_entries(workers.DRIVE_ROOT, row["id"], set())] == ["No, on Tuesday"]


def test_words_written_after_the_updates_list_was_taken_return_with_it(tx_repo, tmp_path, monkeypatch):
    """The list an update restarts by is taken before its long part. The same receipt names each row saved after it, so
    the next process starts the words; a receipt that cannot be extended never turns saved words into a reported error."""
    from ouroboros import delegate_recovery
    from supervisor import restart_retention

    notices = []
    monkeypatch.setattr(workers, "send_with_budget", lambda _chat_id, text, **_k: notices.append(text))
    _lane_carrier(monkeypatch, tmp_path)
    root = workers.DRIVE_ROOT
    workers.close_repo_writer_admission("managed_update:smart", "tx-update")
    restart_retention.prepare_restart_returns(root, {}, [], transaction_id="tx-update", quiz_reader=False)
    lane.handle_chat_direct(1, "after the list")
    assert _saved_words("after the list")["id"] in delegate_recovery._read_restart_transaction(root, "tx-update")["queue_ids"]
    with monkeypatch.context() as fault:
        fault.setattr(restart_retention, "prepare_restart_returns", lambda *_a, **_k: (_ for _ in ()).throw(OSError("receipt")))
        lane.handle_chat_direct(1, "the receipt cannot be written")
    _saved_words("the receipt cannot be written")
    assert notices == [SAVED_NOTICE] * 2


def test_words_saved_behind_the_door_a_refused_update_left_closed_start_after_a_restart(tx_repo, tmp_path, monkeypatch):
    """22 December (#5858): the update was over and its door stayed closed. Nothing in this server starts the saved words
    and their card shows no Resume, so the notice names the Restart; that Restart's own list has them."""
    from ouroboros import delegate_recovery
    from ouroboros.work_stop import queue_control
    from supervisor import queue, restart_retention, worker_assignment

    notices = []
    monkeypatch.setattr(workers, "send_with_budget", lambda _chat_id, text, **_k: notices.append(text))
    spare = _lane_carrier(monkeypatch, tmp_path)
    workers.close_repo_writer_admission("managed_update:smart", "tx-refused")
    lane.handle_chat_direct(1, "why did the update not work?")
    row = _saved_words("why did the update not work?")
    assert notices == [SAVED_NOTICE]
    assert worker_assignment._assign_returned_turns(queue, 10.0, set()) and dispatched_tasks(spare) == []
    assert queue_control(workers.DRIVE_ROOT, row, {})["phase"] == "queued"  # a card shows Resume only for a held work
    restart_retention.prepare_restart_returns(workers.DRIVE_ROOT, {}, workers.PENDING, transaction_id="tx-restart")
    assert row["id"] in delegate_recovery._read_restart_transaction(workers.DRIVE_ROOT, "tx-restart")["queue_ids"]


@pytest.mark.parametrize('live', [False, True])
def test_native_turn_reaches_execution_while_the_resolver_holds_the_repo(tx_repo, tmp_path, monkeypatch, live):
    from ouroboros.task_carrier import EXECUTOR_INLINE_CALL
    from supervisor import inline_carrier

    tx = _write_tx("assisted_resolution")
    notices, calls = [], []
    _wire_gate(monkeypatch, update_merge.assisted_writer_gate_reason(tx), notices)
    spare = _lane_carrier(monkeypatch, tmp_path)
    monkeypatch.setattr(inline_carrier, "run_inline_turn", lambda *a, **kw: calls.append((a, kw)))

    turn = object() if live else None
    lane.handle_chat_direct(1, "why did the merge conflict?", realtime_turn=turn)

    if live:
        # A live call keeps a thread of this process (``executor=inline_call``, owner decision 3A).
        [(args, kwargs)] = calls
        assert args[:2] == (1, "why did the merge conflict?") and kwargs["realtime_turn"] is turn
        assert kwargs["executor"] == EXECUTOR_INLINE_CALL and kwargs["execution"] is not None
        assert lane_rows(workers) == {}
    else:
        assert calls == []
        assert [task["text"] for task in dispatched_tasks(spare)] == ["why did the merge conflict?"]
    assert notices == []


# --- conversation admission is not repo-writing permission ----------------------


def test_admitted_conversation_turn_still_cannot_write_the_repo(tx_repo):
    from ouroboros.tools.registry_guards import _managed_update_code_tool_block_result

    tx = _write_tx("assisted_resolution")
    assert lane.conversation_admitted_during_update("managed_update_tx:assisted_resolution")

    direct_turn = SimpleNamespace(task_id="chat_direct_1", task_metadata={"source": "owner_chat"})
    blocked = _managed_update_code_tool_block_result(direct_turn, "write_file")
    assert blocked is not None and blocked.status == "blocked"
    assert "MANAGED_UPDATE_IN_PROGRESS" in blocked.text

    resolver = SimpleNamespace(
        task_id=RESOLVER_ID,
        task_metadata={"managed_update": {
            "authority_fingerprint": update_merge.assisted_authority_fingerprint(tx),
        }},
    )
    assert _managed_update_code_tool_block_result(resolver, "write_file") is None


def test_main_steers_the_resolver_through_the_mailbox_while_the_gate_is_closed(
    tx_repo, tmp_path, monkeypatch,
):
    import supervisor.queue as supervisor_queue
    from ouroboros.owner_mailbox import drain_owner_entries
    from supervisor.steering import _handle_steer_task

    tx = _write_tx("assisted_resolution")
    monkeypatch.setattr(supervisor_queue, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(
        workers, "repo_writer_admission_closed",
        lambda: update_merge.assisted_writer_gate_reason(tx),
    )
    assert lane.conversation_admitted_during_update(workers.repo_writer_admission_closed())
    running = {RESOLVER_ID: {"task": {
        "id": RESOLVER_ID, "chat_id": 1, "type": "update_assisted_merge",
        "title": "Resolve the update merge",
    }}}
    handler_ctx = SimpleNamespace(
        DRIVE_ROOT=tmp_path, RUNNING=running, PENDING=[], bridge=None,
        get_chat_agent=lambda: None, persist_queue_snapshot=lambda **_k: True,
    )

    _handle_steer_task({
        "type": "steer_task", "target_task_id": RESOLVER_ID, "chat_id": 1,
        "message": "Keep our local config.py changes; take upstream for loop.py.",
        "client_message_id": "steer-owner-1",
    }, handler_ctx)

    assert [e["text"] for e in drain_owner_entries(tmp_path, RESOLVER_ID)] == [
        "Keep our local config.py changes; take upstream for loop.py.",
    ]


# --- the control path is resident before conflict markers land -----------------

@pytest.fixture
def package_repo(tmp_path):
    """The materialized source layout used by the packaged server as well as source installs."""
    repo = tmp_path / "repo"
    repo.mkdir()
    for package in ("ouroboros", "supervisor"):
        shutil.copytree(
            REPO_ROOT / package, repo / package,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    shutil.copyfile(REPO_ROOT / "VERSION", repo / "VERSION")
    return repo


def _run_package_code(repo: pathlib.Path, code: str) -> dict:
    env = dict(os.environ, OUROBOROS_REPO_DIR=str(repo))
    # The copied package wins over this test process and any editable install;
    # imports never depend on cwd being the repository.
    script = "import sys; sys.path.insert(0, " + repr(str(repo)) + ")\n" + textwrap.dedent(code)
    proc = subprocess.run(
        [sys.executable, "-c", script], cwd=repo.parent, capture_output=True,
        text=True, timeout=240, env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return json.loads(proc.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize("frozen", [False, True])
def test_preload_discovers_nested_packages_and_preserves_tool_catalog(package_repo, frozen):
    # The shipped server is a standalone-Python subprocess of the frozen
    # launcher, with both first-party packages on disk. A frozen caller with
    # those same bundled paths also retains the registry's frozen inventory.
    nested = package_repo / "ouroboros" / "_discovery_fixture"
    nested.mkdir()
    (nested / "__init__.py").write_text("", encoding="utf-8")
    (nested / "late.py").write_text("value = 42\n", encoding="utf-8")
    expected = {
        ".".join(path.relative_to(package_repo).with_suffix("").parts).removesuffix(".__init__")
        for package in ("ouroboros", "supervisor")
        for path in (package_repo / package).rglob("*.py")
    }
    out = _run_package_code(package_repo, f"""
        import json, pathlib, sys
        import supervisor.worker_chat_lane as lane
        from ouroboros.tools.registry import ToolRegistry
        from ouroboros.config import DATA_DIR, REPO_DIR
        sys.frozen = {frozen!r}
        before = ToolRegistry(REPO_DIR, DATA_DIR).available_tools()
        failed = lane.preload_owner_control_path()
        after = ToolRegistry(REPO_DIR, DATA_DIR).available_tools()
        print(json.dumps({{"failed": failed, "resident": sorted(sys.modules),
                          "same_catalog": before == after}}))
    """)
    assert out["failed"] == []
    assert expected <= set(out["resident"]), sorted(expected - set(out["resident"]))
    assert out["same_catalog"], "preloading code must not change tool admission"


def test_preload_reports_failed_optional_modules_and_continues(package_repo):
    nested = package_repo / "ouroboros" / "_discovery_fixture"
    nested.mkdir()
    (nested / "__init__.py").write_text("", encoding="utf-8")
    (nested / "broken.py").write_text("raise ImportError('optional dependency unavailable')\n", encoding="utf-8")
    (nested / "valid.py").write_text("value = 42\n", encoding="utf-8")
    out = _run_package_code(package_repo, """
        import io, json, logging, sys
        from supervisor.worker_chat_lane import preload_owner_control_path
        log = io.StringIO()
        logging.getLogger('supervisor.worker_chat_lane').addHandler(logging.StreamHandler(log))
        failed = preload_owner_control_path()
        print(json.dumps({"failed": failed, "valid": 'ouroboros._discovery_fixture.valid' in sys.modules,
                          "diagnostic": log.getvalue()}))
    """)
    assert out["failed"] == ["ouroboros._discovery_fixture.broken"]
    assert out["valid"]
    assert "optional dependency unavailable" in out["diagnostic"]


def _git(repo: pathlib.Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    if check:
        assert proc.returncode == 0, proc.stdout + proc.stderr
    return proc


@pytest.mark.parametrize("preload", [False, True])
def test_update_recovery_uses_preloaded_policy_after_real_git_conflict(package_repo, preload):
    """Exercise the real late import that the old manual closure missed."""
    policy = package_repo / "supervisor" / "update_merge_policy.py"
    source = policy.read_text(encoding="utf-8")
    policy.write_text(source + "\nCONFLICT_FIXTURE = 0\n", encoding="utf-8")
    _git(package_repo, "init", "-q", "-b", "main")
    for key, value in (("user.email", "test@example.invalid"), ("user.name", "Fixture"),
                       ("commit.gpgsign", "false")):
        _git(package_repo, "config", key, value)
    _git(package_repo, "add", "supervisor/update_merge_policy.py")
    _git(package_repo, "commit", "-qm", "base")
    _git(package_repo, "checkout", "-qb", "release")
    policy.write_text(source + "\nCONFLICT_FIXTURE = 1\n", encoding="utf-8")
    _git(package_repo, "commit", "-qam", "upstream")
    _git(package_repo, "checkout", "-q", "main")
    policy.write_text(source + "\nCONFLICT_FIXTURE = 2\n", encoding="utf-8")
    _git(package_repo, "commit", "-qam", "local")

    out = _run_package_code(package_repo, f"""
        import json, pathlib, subprocess, sys
        import supervisor.worker_chat_lane as lane
        if {preload!r}:
            assert lane.preload_owner_control_path() == []
        resident = 'supervisor.update_merge_policy' in sys.modules
        repo = pathlib.Path({str(package_repo)!r})
        merged = subprocess.run(['git', 'merge', '--no-commit', '--no-ff', 'release'],
                                cwd=repo, capture_output=True, text=True)
        assert merged.returncode == 1, merged.stdout + merged.stderr
        text = (repo / 'supervisor/update_merge_policy.py').read_text()
        assert '<<<<<<<' in text and '>>>>>>>' in text
        from supervisor import workers, update_merge
        # Reach the real objective/metadata path without starting any work.
        workers.RUNNING = {{'probe': {{}}}}
        workers.PENDING = []
        workers.ensure_worker_pool_started = lambda **_: True
        result = {{'resident': resident}}
        try:
            result['task'] = update_merge.enqueue_assisted_resolution_task({{
                'task_id': 'probe', 'owner_chat_id': 1, 'target_sha': '1' * 40,
                'conflict_paths': ['supervisor/update_merge_policy.py'],
            }})
        except SyntaxError as exc:
            result['syntax_error'] = pathlib.Path(exc.filename).name
        print(json.dumps(result))
    """)
    if preload:
        assert out == {"resident": True, "task": "probe"}
    else:
        assert out == {"resident": False, "syntax_error": "update_merge_policy.py"}


@pytest.mark.parametrize("boot", ["legacy-order", "assisted-warm", "view-job-entry"])
def test_fix_map_import_after_live_merge_reaches_resolvers_first_request(package_repo, monkeypatch, boot):
    """Synthetic old import ordering vs today's warm-up and memory-job entry; not a replay of 7.9.0."""
    names = ("ouroboros/memory_view.py", "ouroboros/memory_view_account.py")
    sources = {name: (package_repo / name).read_text(encoding="utf-8") for name in names}
    for name, body in sources.items():
        assert "fix_map" in body
        (package_repo / name).write_text(body.replace("fix_map", "legacy_fix_map"), encoding="utf-8")
    _git(package_repo, "init", "-q", "-b", "ouroboros")
    for key, value in (("user.email", "test@example.invalid"), ("user.name", "Fixture"), ("commit.gpgsign", "false")):
        _git(package_repo, "config", key, value)
    (package_repo / ".git/info/exclude").write_text("*\n", encoding="utf-8")  # only the changed modules are tracked
    conflict = package_repo / "conflict.txt"
    conflict.write_text("base\n", encoding="utf-8")
    _git(package_repo, "add", "-f", *names, conflict.name)
    _git(package_repo, "commit", "-qm", "old coherent code")
    _git(package_repo, "checkout", "-qb", "official")
    for name, body in sources.items():
        (package_repo / name).write_text(body, encoding="utf-8")
    conflict.write_text("official\n", encoding="utf-8")
    _git(package_repo, "commit", "-qam", "new coherent code")
    target = _git(package_repo, "rev-parse", "HEAD").stdout.strip()
    _git(package_repo, "checkout", "-q", "ouroboros")
    conflict.write_text("our version\n", encoding="utf-8")
    _git(package_repo, "commit", "-qam", "local conflict")
    base = _git(package_repo, "rev-parse", "HEAD").stdout.strip()
    for name in ("BIBLE.md", "README.md", "pyproject.toml", "prompts/SYSTEM.md", "docs/ARCHITECTURE.md"):
        dst = package_repo / name
        dst.parent.mkdir(exist_ok=True)
        shutil.copyfile(REPO_ROOT / name, dst)
    drive = package_repo.parent / "isolated-data"
    for directory in ("memory", "logs", "state"):
        (drive / directory).mkdir(parents=True, exist_ok=True)
    (drive / "memory/identity.md").write_text("A test resolver\n", encoding="utf-8")
    (drive / "memory/scratchpad.md").write_text("The local choice remains ours\n", encoding="utf-8")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(drive))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(drive / "settings.json"))
    monkeypatch.setenv("PYTHONDONTWRITEBYTECODE", "1")

    result = _run_package_code(package_repo, f"""
        import json, os, pathlib, subprocess, sys, time
        from types import SimpleNamespace
        from ouroboros import memory_view_account as account
        repo, drive = pathlib.Path({str(package_repo)!r}), pathlib.Path({str(drive)!r})
        boot = {boot!r}
        assert pathlib.Path(account.__file__).parent == repo / 'ouroboros'
        assert hasattr(account, 'legacy_fix_map') and not hasattr(account, 'fix_map')
        assert 'ouroboros.memory_view' not in sys.modules, 'unintended early import masks the negative control'
        if boot == 'assisted-warm':
            from supervisor import worker_process
            worker_process._bind_worker_repo_root(str(repo), str(drive))
            assert 'ouroboros.memory_view' not in sys.modules
            ready = worker_process._warm_own_code(1, {base!r})
            assert ready.get('preload') and 'ouroboros.memory_view' not in ready['preload_failed'], ready
        if boot != 'legacy-order':
            from ouroboros import memory_view_job as view_job
            view_job.JOBS_SINCE = time.time()
            def unexpected_job(*args, **kwargs):
                raise AssertionError('changed import graph must keep this view in the worker')
            view_job._from_job = unexpected_job
        resident = 'ouroboros.memory_view' in sys.modules
        merged = subprocess.run(['git', '-c', 'rerere.enabled=false', 'merge', '--no-commit', '--no-ff', 'official'],
                                cwd=repo, capture_output=True, text=True)
        assert merged.returncode == 1 and '<<<<<<<' in (repo / 'conflict.txt').read_text(), merged.stderr
        assert 'def fix_map(' in (repo / 'ouroboros/memory_view_account.py').read_text()
        if boot != 'legacy-order':  # no sleep or dependency on filesystem timestamp resolution
            mtime = view_job.JOBS_SINCE + 2
            os.utime(account.__file__, (mtime, mtime))
        from supervisor import update_merge, update_merge_policy
        tx = {{'task_id': {RESOLVER_ID!r}, 'phase': 'assisted_resolution', 'pre_update_sha': {base!r},
              'pre_update_branch': 'ouroboros', 'target_sha': {target!r}, 'local_snapshot': {base!r},
              'conflict_paths': ['conflict.txt']}}
        update_merge.write_update_tx(tx)
        meta = {{'managed_update': {{'authority_fingerprint': update_merge.assisted_authority_fingerprint(tx)}}}}
        assert update_merge.authorized_assisted_task(tx['task_id'], meta)
        task = {{'id': tx['task_id'], 'type': 'task', 'text': update_merge_policy.assisted_objective(tx), 'metadata': meta}}
        observed = {{'resident': resident}}
        try:
            from ouroboros.capability_evidence import CapabilityEvidence
            from ouroboros.context import build_llm_messages
            from ouroboros.memory import Memory
            env = SimpleNamespace(repo_dir=repo, drive_root=drive, repo_path=lambda p: repo / p,
                                  drive_path=lambda p: drive / p)
            def route(*_args, **_kwargs):
                return {{'provider': 'test', 'model': 'synthetic'}}, CapabilityEvidence(800_000, 'confirmed', 'metadata', 'fixture')
            messages, hints = build_llm_messages(env, Memory(drive, repo_dir=repo), task, route_resolver=route)
        except ImportError as exc:
            observed['missing_fix_map'] = exc.name == 'ouroboros.memory_view_account' and "'fix_map'" in str(exc)
        else:
            from ouroboros import memory_view
            assert memory_view.legacy_fix_map is account.legacy_fix_map
            assert not hints.get('authority_source_unavailable'), hints
            rows = (drive / 'logs/events.jsonl').read_text().splitlines()
            view = next(item['view_job'] for row in rows if (item := json.loads(row)).get('type') == 'context_memory_view')
            observed['captured_in_worker'] = 'changed on disk' in view['captured_here']
            observed['request'] = any(row['role'] == 'system' for row in messages) and 'conflict.txt' in json.dumps(messages)
        print(json.dumps(observed))
    """)
    if boot == "legacy-order":
        assert result == {"resident": False, "missing_fix_map": True}
    else:
        assert result == {"resident": True, "captured_in_worker": True, "request": True}
