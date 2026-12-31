"""A power loss in one task's custody must not keep an installation unusable.

Exercise the normal strict readers, not the repair report. No process, daemon,
external request or repository operation is started by these fixtures.
"""
import sys
from unittest.mock import Mock

import pytest

from ouroboros import custody_recovery as recovery, platform_layer as platform, process_custody as custody

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows ledger recovery")


@pytest.fixture
def damaged(tmp_path, monkeypatch):
    from ouroboros import config, install_identity, owned_shutdown, process_custody as pc
    from ouroboros.utils import utc_now_iso

    monkeypatch.setattr(platform, 'windows_boot_id', lambda: 72)
    monkeypatch.setattr(platform, 'windows_recovery_host', lambda: 'fixture')
    root = tmp_path.resolve()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setattr(config, "DATA_DIR", root)
    assert install_identity.initialize_install()["root"] == str(root)

    # Real publications around one lost line. Neither surviving row is a service to stop.
    monkeypatch.setattr(pc, "process_group_id", lambda pid: 0)
    monkeypatch.setattr(pc, "process_fingerprint", lambda pid, cmd: {"start_time": f"birth-{pid}"})
    monkeypatch.setattr(pc, "_fingerprint_matches", lambda *_a, **_kw: False)
    for pid, scope, purpose in [(41001, "daemon", "claudexor_daemon"), (41002, "session", "worker")]:
        pc.record_process(root, pid=pid, cmd=["synthetic"], scope=scope, purpose=purpose)
    ledger = pc.ledger_path(root)
    first, last = ledger.read_bytes().splitlines(keepends=True)
    ledger.write_bytes(first + b"\0" * 512 + b"\n" + last)

    folder = root / "state" / "workspace_executor_processes"
    folder.mkdir()
    path = folder / f"foreground-{'a' * 32}.json"
    path.write_bytes(b"\0" * 768)
    assert owned_shutdown.record_executor_process(path, {
        "id": path.stem, "record_type": "foreground", "executor_type": "local", "host_pid": 41003,
        "created_at": utc_now_iso(), "task_id": "other-work", "root_task_id": "other-work",
    })
    assert not (root / "state" / owned_shutdown.PENDING_DIRNAME).exists()
    return root


def _recover(root, monkeypatch):
    from ouroboros import custody_recovery, platform_layer, process_custody as pc

    ledger = pc.ledger_path(root)
    original = ledger.read_bytes()
    first, _, last = original.splitlines(keepends=True)
    receipt = custody_recovery.recover_at_start(root)
    assert receipt['lost_lines'] == [2]
    backup = root / 'state' / 'custody-recovery' / receipt['backup']
    assert (backup / ledger.name).read_bytes() == original
    assert ledger.read_bytes().split(b'\n', 1)[1] == first + last
    assert pc._read_ledger_strict(root)[0] is False
    assert custody_recovery.recover_at_start(root) is None
    monkeypatch.setattr(platform_layer, 'windows_boot_id', lambda: 73)
    assert custody_recovery.recover_at_start(root)['state'] == 'prior_local_writers_excluded'
    assert ledger.read_bytes() == first + last


@pytest.mark.parametrize("door", ["auto_merge", "manual_rollback"])
def test_update_and_restore_writer_fence(damaged, monkeypatch, door):
    from ouroboros import delegate_recovery, maintenance, owner_wait
    from ouroboros.gateway import control
    from ouroboros.tools import services
    from supervisor import conversation_lane, git_ops, queue, restart_retention, workers

    # Empty pool: reach the real custody sweep at the end of both stop paths.
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", damaged)
    monkeypatch.setattr(workers, "RUNNING", {})
    monkeypatch.setattr(workers, "WORKERS", {})
    monkeypatch.setattr(workers, "PENDING", [])
    monkeypatch.setattr(workers, "begin_repo_writer_drain", Mock())
    monkeypatch.setattr(workers, "drain_repo_writers", lambda: [])
    monkeypatch.setattr(maintenance.child, "settle", lambda *_: [])
    monkeypatch.setattr(conversation_lane, "awaiting_turns", lambda **kw: [])
    monkeypatch.setattr(restart_retention, "_update_returns", {})
    monkeypatch.setattr(owner_wait, "prepare_owner_wait_handoffs", Mock(return_value=set()))
    monkeypatch.setattr(delegate_recovery, "prepare_planned_restart_handoffs", Mock(return_value=set()))
    monkeypatch.setattr(queue, "name_queue_returns", Mock(return_value=[]))
    monkeypatch.setattr(workers, "direct_chat_turns", lambda: [])
    monkeypatch.setattr(restart_retention, "prepare_restart_returns", Mock(return_value=set()))
    monkeypatch.setattr(restart_retention, "name_late_returns", Mock())
    monkeypatch.setattr(workers, "kill_workers_for_update", lambda **kw: [])
    monkeypatch.setattr(services, "kill_all_services", lambda *a, **kw: [])
    monkeypatch.setattr(control.update_progress, "advance", Mock())
    assert control._stop_repo_writers(door) == ["custody_ledger:unreadable"]
    workers.begin_repo_writer_drain.reset_mock()
    assert recovery.recover_at_start(damaged)['lost_lines'] == [2]
    blocked = control._stop_repo_writers(door)
    assert 'restart Windows' in blocked[0]
    response = control._fence_failure(blocked)
    assert response.status_code == 409 and b'No work was stopped. Restart Windows' in response.body
    workers.begin_repo_writer_drain.assert_not_called()
    monkeypatch.setattr(platform, 'windows_boot_id', lambda: 73)
    recovery.recover_at_start(damaged)
    assert control._stop_repo_writers(door) == []


@pytest.mark.parametrize("external", [False, True], ids=["unrelated-work", "unknown-MCP-effect"])
def test_continue_releases_only_the_local_custody_hold(damaged, monkeypatch, external):
    from ouroboros.task_results import load_task_result
    from ouroboros.task_store import patch_document
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations
    from supervisor.events_budget import budget_hold_fact
    from tests._budget_pause_exact_helpers import _install_queue
    from tests._owner_continue_helpers import NONCE, _interrupted

    queue, _, workers = _install_queue(damaged, monkeypatch)
    predecessor = "unrelated"
    _interrupted(damaged, predecessor)
    if external:
        claim = {"task_id": predecessor, "root_task_id": predecessor, "tool": "call_mcp_tool",
                 "state": "owner_dead", "external_pending": {"token": "mcp_transport"},
                 "effect_outcome": "unknown", "replay_authorized": False}
        patch_document(damaged, predecessor, lambda row: {**row, "launch_handoffs": {"lost": claim}})

    ack = admit_continuation(predecessor, action_nonce=NONCE)
    assert ack["ok"] and ack["held"], ack
    assert any(blocker["kind"] == "process_custody_unreadable" for blocker in ack["blockers"])
    successor = ack["successor_task_id"]
    [pending] = workers.PENDING
    assert pending["id"] == successor and budget_hold_fact(pending)
    _recover(damaged, monkeypatch)
    assert budget_hold_fact(pending), "startup repair cannot grant a Continue"
    if not external:
        assert recheck_held_continuations() == [successor]
        assert budget_hold_fact(pending) is None
        return

    assert recheck_held_continuations() == []
    refusal = queue.resume_budget_paused_task(successor)
    assert refusal["error"] == "predecessor_writers_unsettled", refusal
    [blocker] = refusal["blockers"]
    assert (blocker["kind"], blocker["reason"], blocker["operation_id"]) == (
        "tool_handoff", "owner_ended_effect_unknown", "lost")
    assert load_task_result(damaged, predecessor, strict=True)["launch_handoffs"] == {"lost": claim}
    assert budget_hold_fact(pending)

@pytest.mark.parametrize('point', ['before', 'after', 'concurrent'])
def test_interrupted_publication_and_retry(damaged, monkeypatch, point):
    path = custody.ledger_path(damaged)
    original = path.read_bytes()
    replace = platform.windows_replace_unchanged
    extra = b'{"pid":42003,"scope":"session","purpose":"another"}\n'

    def interrupt(stage, target, expected):
        if point == 'concurrent':
            with target.open('ab') as stream:
                stream.write(extra)
        if point != 'before':
            replace(stage, target, expected)
        raise OSError('interrupted')

    with monkeypatch.context() as m:
        m.setattr(platform, 'windows_replace_unchanged', interrupt)
        assert recovery.recover_at_start(damaged)['state'] == 'unconfirmed'
    [backup] = (path.parent / 'custody-recovery').iterdir()
    assert (backup / path.name).read_bytes() == original
    if point == 'after':
        assert recovery.recover_at_start(damaged) is None
    else:
        assert path.read_bytes() == original + (extra if point == 'concurrent' else b'')
        assert recovery.recover_at_start(damaged)['lost_lines'] == [2]
    assert bool(path.read_bytes().endswith(extra)) == (point == 'concurrent')
    custody._rewrite_ledger(damaged, [], previous=path.read_bytes())
    assert custody.WINDOWS_GAP.fullmatch(path.read_bytes())
    assert not custody._read_ledger_strict(damaged)[0]


def test_copied_install_is_not_permanently_barred_but_gap_cannot_travel(damaged, monkeypatch):
    from ouroboros import install_identity

    path = custody.ledger_path(damaged)
    with monkeypatch.context() as m:
        m.setattr(recovery, 'canonical_root', lambda: damaged.parent)
        assert recovery.recover_at_start(damaged)['state'] == 'unconfirmed'
    identity = damaged / install_identity.IDENTITY_PATH
    import json
    doc = json.loads(identity.read_bytes())
    identity.write_text(json.dumps({**doc, 'copied_from': [str(damaged.parent / 'original')]}))
    path.write_bytes(b'\0' * 311 + b'\n')
    assert recovery.recover_at_start(damaged)['lost_lines'] == [1]
    original = path.read_bytes()
    monkeypatch.setattr(platform, 'windows_boot_id', lambda: 101)
    monkeypatch.setattr(platform, 'windows_recovery_host', lambda: 'other')
    assert recovery.recover_at_start(damaged)['state'] == 'unconfirmed'
    assert path.read_bytes() == original


@pytest.mark.parametrize('bad', [b'{"pid":', b'\0partial\n', b'\xff\n', b'{}\n'])
def test_uncertain_damage_stays_intact(damaged, bad):
    path = custody.ledger_path(damaged)
    original = path.read_bytes() + bad
    path.write_bytes(original)
    assert recovery.recover_at_start(damaged)['state'] == 'unconfirmed'
    assert path.read_bytes() == original


def test_no_repair_on_panic_or_clean_start(damaged, monkeypatch):
    from ouroboros import installation_stop, process_scope, remote_stops, server_boot

    path = custody.ledger_path(damaged)
    raw = path.read_bytes()
    monkeypatch.setattr(process_scope, 'initialize_installation_scope', Mock())
    monkeypatch.setattr(remote_stops, 'close_forwards', Mock(return_value={}))
    monkeypatch.setattr(server_boot, 'restart_proof_refusal', lambda _: '')
    monkeypatch.setattr(installation_stop, 'installation_panic', lambda *a, **k: True)
    server_boot._prepare_admitted_process(damaged)
    assert path.read_bytes() == raw
    monkeypatch.setattr(installation_stop, 'installation_panic', lambda *a, **k: False)
    server_boot._prepare_admitted_process(damaged)
    assert custody.WINDOWS_GAP.match(path.read_bytes())
    path.write_bytes(raw.splitlines(keepends=True)[0])
    before = path.stat()
    assert recovery.recover_at_start(damaged) is None
    assert path.stat().st_mtime_ns == before.st_mtime_ns


def test_never_adopt_foreign_reused_or_conflicting_survivor(damaged, monkeypatch):
    from ouroboros import owned_shutdown

    entry = next(r for r in owned_shutdown.owned_records(damaged) if r.get('host_pid') == 41001)
    monkeypatch.setattr(recovery, 'observe_process', lambda _: (entry['birth'], True))
    assert list(recovery._survivors(damaged, [])) == [entry['ledger_entry']]
    old_launch = {'pid': 41001, 'instance': 'old', 'exit_unmeasured': {'boot': 72}}
    assert list(recovery._survivors(damaged, [old_launch])) == [entry['ledger_entry']]
    assert not list(recovery._survivors(damaged, [{'pid': 41001}]))
    monkeypatch.setattr(recovery, 'observe_process', lambda _: ('other', True))
    assert not list(recovery._survivors(damaged, []))
    monkeypatch.setattr(recovery, 'observe_process', lambda _: (entry['birth'], True))
    monkeypatch.setattr(recovery, 'owned_records', lambda *a, **k: [{**entry, 'drive_root': str(damaged.parent)}])
    assert not list(recovery._survivors(damaged, []))

    def conflict(*a, pid_versions, **kw):
        pid_versions.append({**entry, 'ledger_entry': {'pid': 41001}})
        return [entry]

    monkeypatch.setattr(recovery, 'owned_records', conflict)
    assert not list(recovery._survivors(damaged, []))


def test_second_loss_names_physical_line_in_second_backup(damaged):
    path = custody.ledger_path(damaged)
    assert recovery.recover_at_start(damaged)['lost_lines'] == [2]
    with path.open('ab') as stream:
        stream.write(b'\0' * 312 + b'\n')
    facts = recovery.recover_at_start(damaged)
    assert facts['lost_lines'] == [4]
    saved = path.parent / 'custody-recovery' / facts['backup'] / path.name
    assert saved.read_bytes().splitlines()[3] == b'\0' * 312
    assert custody.WINDOWS_GAP.match(path.read_bytes())
