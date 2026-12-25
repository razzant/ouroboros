import json
import pathlib
import subprocess
import types

import pytest

import ouroboros.agent_startup_checks as startup_mod
import ouroboros.world_profiler as world_profiler
from ouroboros.memory import Memory
from ouroboros import usage_store


def test_check_version_sync_ignores_non_release_tag(tmp_path, monkeypatch):
    (tmp_path / "VERSION").write_text("4.7.0\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('version = "4.7.0"\n', encoding="utf-8")
    (tmp_path / "README.md").write_text("**Version:** 4.7.0\n", encoding="utf-8")
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "ARCHITECTURE.md").write_text("# Ouroboros v4.7.0\n", encoding="utf-8")

    env = types.SimpleNamespace(
        repo_dir=tmp_path,
        repo_path=lambda rel: tmp_path / rel,
    )

    monkeypatch.setattr(
        startup_mod.subprocess,
        "run",
        lambda *args, **kwargs: types.SimpleNamespace(returncode=0, stdout="v4.6.0-test1\n"),
    )

    result, issues = startup_mod.check_version_sync(env)

    assert issues == 0
    assert result["status"] == "ok"
    assert result["latest_tag"] == "4.6.0-test1"
    assert result["tag_sync"] == "ignored_non_release_tag"


def test_check_version_sync_accepts_rc_release_tag(tmp_path, monkeypatch):
    (tmp_path / "VERSION").write_text("4.50.0-rc.2\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('version = "4.50.0rc2"\n', encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "[![Version 4.50.0-rc.2](https://img.shields.io/badge/version-4.50.0--rc.2-green.svg)](VERSION)\n",
        encoding="utf-8",
    )
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "ARCHITECTURE.md").write_text("# Ouroboros v4.50.0-rc.2\n", encoding="utf-8")

    env = types.SimpleNamespace(
        repo_dir=tmp_path,
        repo_path=lambda rel: tmp_path / rel,
    )

    monkeypatch.setattr(
        startup_mod.subprocess,
        "run",
        lambda *args, **kwargs: types.SimpleNamespace(returncode=0, stdout="v4.50.0-rc.2\n"),
    )

    result, issues = startup_mod.check_version_sync(env)

    assert issues == 0
    assert result["status"] == "ok"
    assert result["latest_tag"] == "4.50.0-rc.2"
    assert result["pyproject_version"] == "4.50.0rc2"


def test_check_version_sync_flags_malformed_rc_badge_url(tmp_path, monkeypatch):
    (tmp_path / "VERSION").write_text("4.50.0-rc.2\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('version = "4.50.0rc2"\n', encoding="utf-8")
    (tmp_path / "README.md").write_text(
        "[![Version 4.50.0-rc.2](https://img.shields.io/badge/version-4.50.0-rc.2-green.svg)](VERSION)\n",
        encoding="utf-8",
    )
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()
    (docs_dir / "ARCHITECTURE.md").write_text("# Ouroboros v4.50.0-rc.2\n", encoding="utf-8")

    env = types.SimpleNamespace(
        repo_dir=tmp_path,
        repo_path=lambda rel: tmp_path / rel,
    )

    monkeypatch.setattr(
        startup_mod.subprocess,
        "run",
        lambda *args, **kwargs: types.SimpleNamespace(returncode=0, stdout="v4.50.0-rc.2\n"),
    )

    result, issues = startup_mod.check_version_sync(env)

    assert issues == 1
    assert result["status"] == "warning"
    assert result["readme_badge_url_valid"] is False


def test_memory_ensure_files_generates_world_profile(tmp_path, monkeypatch):
    calls = []

    def fake_generate(output_path: str, repo_dir: str = "", data_dir: str = ""):
        calls.append((output_path, repo_dir, data_dir))
        pathlib.Path(output_path).write_text("# WORLD\n", encoding="utf-8")

    monkeypatch.setattr(world_profiler, "generate_world_profile", fake_generate)

    memory = Memory(drive_root=tmp_path, repo_dir=tmp_path)
    memory.ensure_files()
    memory.ensure_files()

    assert calls == [(str(memory.world_path()), str(tmp_path), str(tmp_path))]  # the roots in use
    assert memory.world_path().read_text(encoding="utf-8") == "# WORLD\n"


@pytest.mark.parametrize("incomplete", [False, True], ids=["complete", "unreadable_rules"])
def test_check_uncommitted_changes_never_commits_outside_launcher(monkeypatch, tmp_path, incomplete):
    """Worker-side check_uncommitted_changes is warning-only; never commits."""
    env = types.SimpleNamespace(
        repo_dir=tmp_path,
        repo_path=lambda rel: tmp_path / rel,
    )
    calls = []
    warning = "warning: unable to read '.gitignore': Permission denied"

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd == ["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal"]:
            assert kwargs["env"]["LANGUAGE"] == kwargs["env"]["LC_ALL"] == "C"
            assert kwargs["env"]["GIT_OPTIONAL_LOCKS"] == "0" and kwargs["timeout"] == 10
            return types.SimpleNamespace(returncode=0, stdout=b"?? note-\xff\n",
                                         stderr=(warning + "\n").encode() if incomplete else b"")
        raise AssertionError(f"Unexpected subprocess call: {cmd}")

    monkeypatch.delenv("OUROBOROS_MANAGED_BY_LAUNCHER", raising=False)
    monkeypatch.setenv("LANGUAGE", "fr")
    monkeypatch.setattr(startup_mod.subprocess, "run", fake_run)

    result, issues = startup_mod.check_uncommitted_changes(env)

    if incomplete:
        assert (result, issues) == ({"status": "unchecked", "error": warning}, 0)
    else:
        assert issues == 1
        assert result["status"] == "warning" and result["files"] == [r"?? note-\xff"]
        assert result["auto_committed"] is False
        assert result["auto_rescue_skipped"] == "supervisor_side_rescue_owns_this"
    assert calls == [["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal"]]


def test_a_check_that_could_not_look_says_so_and_counts_no_issue(tmp_path, monkeypatch):
    """Git that does not answer, a version file or an extension record that cannot be read: neither a problem found nor
    a clean start. What this system does not have, a history or a tool, is a skip with its reason at every start."""
    env = types.SimpleNamespace(repo_dir=tmp_path, drive_root=tmp_path, repo_path=lambda rel: tmp_path / rel)
    no_history = ({"status": "skipped", "reason": "no Git checkout"}, 0)
    assert startup_mod.check_uncommitted_changes(env) == no_history
    (tmp_path / ".git").mkdir()  # a checkout that Git refuses
    unread, issues = startup_mod.check_uncommitted_changes(env)
    assert (unread["status"], issues) == ("unchecked", 0) and "not a git repository" in unread["error"], unread

    def silent(*args, **kwargs):
        raise subprocess.TimeoutExpired("git", 10)

    def missing(*args, **kwargs):
        raise FileNotFoundError("pgrep")

    monkeypatch.setattr(startup_mod.subprocess, "run", silent)
    monkeypatch.setattr("ouroboros.extension_health.regressed_extensions", silent)
    monkeypatch.setattr("ouroboros.platform_layer.IS_WINDOWS", False)
    monkeypatch.setattr("os.getuid", lambda: 0, raising=False)
    for check in (startup_mod.check_uncommitted_changes, startup_mod.check_version_sync,
                  startup_mod.check_extension_health, startup_mod.check_stray_server_processes):
        result, issues = check(env)
        assert (result["status"], issues) == ("unchecked", 0) and result["error"], check.__name__
    (tmp_path / "VERSION").write_text("4.7.0\n", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text('version = "4.6.0"\n', encoding="utf-8")
    halfway, issues = startup_mod.check_version_sync(env)  # Git is asked last: the mismatch already found stays one
    assert (halfway["status"], halfway["pyproject_version"], issues) == ("warning", "4.6.0", 1) and "timed out" in halfway["error"]
    (tmp_path / "pyproject.toml").write_text('version = "4.7.0"\n', encoding="utf-8")
    assert startup_mod.check_version_sync(env)[0]["status"] == "unchecked"
    monkeypatch.setattr(startup_mod.subprocess, "run", missing)
    assert startup_mod.check_stray_server_processes(env) == ({"status": "skipped", "reason": "no pgrep"}, 0)
    (tmp_path / ".git").rmdir()
    assert startup_mod.check_uncommitted_changes(env) == no_history
    assert startup_mod.check_version_sync(env)[0]["status"] == "skipped"


def test_check_uncommitted_changes_sees_new_files_hidden_by_display_settings(tmp_path, monkeypatch):
    """A repo's status.showUntrackedFiles=no must not hide new files from worker boot."""
    from tests._git_ops_recovery_shared import _git

    _git(tmp_path, "init", "-q")
    _git(tmp_path, "config", "user.name", "Test")
    _git(tmp_path, "config", "user.email", "test@ouroboros")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "base")
    _git(tmp_path, "config", "status.showUntrackedFiles", "no")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "draft.txt").write_text("draft\n", encoding="utf-8")
    env = types.SimpleNamespace(
        repo_dir=tmp_path,
        repo_path=lambda rel: tmp_path / rel,
    )
    monkeypatch.delenv("OUROBOROS_MANAGED_BY_LAUNCHER", raising=False)

    result, issues = startup_mod.check_uncommitted_changes(env)

    assert issues == 1
    assert result["status"] == "warning"
    # Collapsed directory counter: one row, still visible despite the display setting.
    assert result["files"] == ["?? notes/"]


def test_check_budget_reports_corrupt_state_json(tmp_path, monkeypatch):
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "state" / "state.json").write_text("{not-json", encoding="utf-8")
    env = types.SimpleNamespace(drive_path=lambda rel: tmp_path / rel)

    monkeypatch.setenv("TOTAL_BUDGET", "10")
    result, issues = startup_mod.check_budget(env)

    assert issues == 1
    assert result["status"] == "error"
    assert "state.json" in result["error"]


def test_check_budget_absence_uses_shipped_default(tmp_path, monkeypatch):
    from ouroboros.config import SETTINGS_DEFAULTS

    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "state" / "state.json").write_text("{}\n", encoding="utf-8")
    env = types.SimpleNamespace(drive_path=lambda rel: tmp_path / rel)
    monkeypatch.delenv("TOTAL_BUDGET", raising=False)

    result, issues = startup_mod.check_budget(env)

    assert issues == 0
    assert result["total_usd"] == float(SETTINGS_DEFAULTS["TOTAL_BUDGET"])


def test_check_budget_explicit_zero_remains_unconfigured(tmp_path, monkeypatch):
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "state" / "state.json").write_text("{}\n", encoding="utf-8")
    env = types.SimpleNamespace(drive_path=lambda rel: tmp_path / rel)
    monkeypatch.setenv("TOTAL_BUDGET", "0")

    assert startup_mod.check_budget(env) == ({"status": "unconfigured"}, 0)


def test_check_budget_decides_on_known_spend_and_discloses_the_unresolved_bound(tmp_path, monkeypatch):
    """#1487: the startup budget health is the admission rule's own number (room above
    known spend); the $1 unresolved upper bound is disclosed beside it, not spent."""
    from ouroboros import usage_accounting as ua

    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    (tmp_path / "state" / "state.json").write_text(
        '{"spent_usd":0,"spent_calls":0}\n', encoding="utf-8",
    )
    (tmp_path / "settings.json").write_text("{}\n", encoding="utf-8")
    (tmp_path / "logs" / "events.jsonl").write_text("", encoding="utf-8")
    usage_store.migrate_from_journal(tmp_path)
    reservation = ua.reserve_attempt(ua.AttemptRequest(
        model="openai/gpt-5.5",
        provider="openrouter",
        reservation_usd=1.0,
        drive_root=tmp_path,
        global_limit_usd=1.25,
    ))
    ua.mark_dispatched(reservation)
    ua.mark_unresolved(reservation, "timeout")
    env = types.SimpleNamespace(drive_path=lambda rel: tmp_path / rel)

    monkeypatch.setenv("TOTAL_BUDGET", "1.25")
    result, issues = startup_mod.check_budget(env)

    assert issues == 1
    assert result["status"] == "critical"  # $1.25 of known room: below $2, above the $0.50 emergency
    assert result["spent_usd"] == 0.0
    assert result["remaining_usd"] == 1.25
    assert result["unresolved_upper_bound_usd"] == 1.0
    assert result["accounting_authority"] == "physical_attempt_ledger"
    assert result["cost_final"] is False


def test_check_budget_uses_canonical_root_for_split_worker(tmp_path, monkeypatch):
    from ouroboros import usage_accounting as ua

    canonical = tmp_path / "canonical"
    child = tmp_path / "child"
    for root in (canonical, child):
        (root / "state").mkdir(parents=True)
        (root / "logs").mkdir()
        (root / "state" / "state.json").write_text("{}\n", encoding="utf-8")
        (root / "settings.json").write_text("{}\n", encoding="utf-8")
        (root / "logs" / "events.jsonl").write_text("", encoding="utf-8")
    usage_store.migrate_from_journal(canonical)
    reservation = ua.reserve_attempt(ua.AttemptRequest(
        model="openai/gpt-5.5", provider="openrouter", reservation_usd=4.0,
        drive_root=canonical, global_limit_usd=10.0,
    ))
    ua.mark_dispatched(reservation)
    ua.settle_attempt(reservation, {}, cost_usd=4.0, cost_final=True)
    env = types.SimpleNamespace(
        drive_path=lambda rel: child / rel,
        budget_drive_root=canonical,
    )

    monkeypatch.setenv("TOTAL_BUDGET", "10")
    result, issues = startup_mod.check_budget(env)

    assert issues == 0
    assert result["status"] == "ok"
    assert result["spent_usd"] == 4.0
    assert result["remaining_usd"] == 6.0
    assert result["cost_final"] is True


def test_verify_restart_reports_corrupt_claim_json(tmp_path):
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "logs").mkdir(parents=True)
    (tmp_path / "state" / "pending_restart_verify.json").write_text("{bad", encoding="utf-8")
    env = types.SimpleNamespace(drive_path=lambda rel: tmp_path / rel)

    startup_mod.verify_restart(env, "abc123")

    events = [
        json.loads(line)
        for line in (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert events[-1]["type"] == "restart_verify"
    assert events[-1]["ok"] is False
    assert events[-1]["error"] == "pending_restart_verify_invalid"


def _known_evolution_controls(tmp_path):
    """Seed a positively initialized, owner-authorized campaign fixture.

    Missing state after #1307 is unknown, not proof the owner did not Stop.
    Call this before any transaction/claim history is written.
    """
    from supervisor import state

    state.init(tmp_path)
    state.save_state({"owner_chat_id": 1, "evolution_mode_enabled": True,
                      "evolution_owner_stopped": False})


@pytest.mark.parametrize("path", ["restart_verified", "boot_reconcile"])
def test_verify_restart_absorb_keeps_the_authored_backlog_and_its_ledger_link(tmp_path, monkeypatch, path):
    """Absorption closes nothing in the authored backlog note on either absorbing boot
    path; the chooser's named entry rides into the cycle-outcome ledger row as evidence."""
    from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note

    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "logs").mkdir(parents=True)
    _known_evolution_controls(tmp_path)
    backlog = resolve_knowledge_address(tmp_path, "improvement-backlog", "global")
    assert write_knowledge_note(backlog, "## promoted fix\nStill its author's to revise or keep.").ok
    before = backlog.path.read_bytes()
    tx = {"transaction_id": "tx1", "task_id": "t1", "commit_sha": "goodsha"}
    if path == "restart_verified":
        (tmp_path / "state" / "pending_restart_verify.json").write_text(
            json.dumps({"expected_sha": "goodsha"}), encoding="utf-8")
        observed = "goodsha"
    else:
        tx.update(restart_required=True, restart_verified=False)
        monkeypatch.setattr(startup_mod.subprocess, "run",
                            lambda *_a, **_k: types.SimpleNamespace(returncode=0, stdout="", stderr=""))
        observed = "headsha"
    (tmp_path / "state" / "evolution_campaign.json").write_text(json.dumps({
        "status": "active", "post_task_backlog_id": "ibl-x", "active_transaction": tx,
    }), encoding="utf-8")
    env = types.SimpleNamespace(drive_path=lambda rel: tmp_path / rel, drive_root=tmp_path, repo_dir=tmp_path)

    startup_mod.verify_restart(env, observed)

    assert backlog.path.read_bytes() == before
    camp = json.loads((tmp_path / "state" / "evolution_campaign.json").read_text(encoding="utf-8"))
    assert "post_task_backlog_id" not in camp
    assert int(camp.get("absorbed_cycles_done") or 0) == 1
    checkpoints = [json.loads(line) for line in
                   (tmp_path / "state" / "evolution_checkpoints.jsonl").read_text(encoding="utf-8").splitlines()]
    [tag] = [row for row in checkpoints if row.get("kind") == "cycle_outcome"]
    assert (tag["source"], tag["cycle_outcome"], tag["backlog_id"]) == (path, "absorbed", "ibl-x")


def test_verify_restart_absorb_persists_cycle_outcome_and_owner_report(tmp_path):
    """The _mark (pending-claim) absorb path must record cycle_outcome='absorbed'
    into the DURABLE transaction_history entry and stage a pending_owner_report.

    transaction_history is appended as ``dict(tx)`` (a copy), so cycle_outcome has
    to be set BEFORE the append — otherwise the durable record loses the outcome.
    This pins that ordering and the staged owner-report the server later delivers.
    """
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "logs").mkdir(parents=True)
    _known_evolution_controls(tmp_path)
    (tmp_path / "state" / "pending_restart_verify.json").write_text(
        json.dumps({"expected_sha": "goodsha"}), encoding="utf-8")
    (tmp_path / "state" / "evolution_campaign.json").write_text(json.dumps({
        "status": "active",
        "active_transaction": {"transaction_id": "tx1", "task_id": "t1", "commit_sha": "goodsha"},
    }), encoding="utf-8")
    env = types.SimpleNamespace(drive_path=lambda rel: tmp_path / rel, drive_root=tmp_path)

    startup_mod.verify_restart(env, "goodsha")  # expected == observed -> absorbed via _mark

    camp = json.loads((tmp_path / "state" / "evolution_campaign.json").read_text(encoding="utf-8"))
    assert "active_transaction" not in camp
    assert int(camp.get("absorbed_cycles_done") or 0) == 1
    history = camp.get("transaction_history") or []
    assert history, "absorbed transaction must be appended to durable history"
    absorbed = history[-1]
    assert absorbed["transaction_id"] == "tx1"
    assert absorbed["cycle_outcome"] == "absorbed"  # set before the dict(tx) append
    report = camp.get("pending_owner_report") or {}
    assert report.get("cycle_outcome") == "absorbed"
    assert report.get("commit_sha") == "goodsha"


def test_verify_restart_rejects_stale_claim_against_active_evolution_transaction(tmp_path):
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "logs").mkdir(parents=True)
    _known_evolution_controls(tmp_path)
    (tmp_path / "state" / "pending_restart_verify.json").write_text(
        json.dumps({"expected_sha": "oldsha"}),
        encoding="utf-8",
    )
    (tmp_path / "state" / "evolution_campaign.json").write_text(
        json.dumps({
            "status": "active",
            "active_transaction": {
                "transaction_id": "tx1",
                "task_id": "task1",
                "commit_sha": "newsha",
                "restart_required": True,
            },
        }),
        encoding="utf-8",
    )
    env = types.SimpleNamespace(drive_path=lambda rel: tmp_path / rel)

    startup_mod.verify_restart(env, "oldsha")

    events = [
        json.loads(line)
        for line in (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    campaign = json.loads((tmp_path / "state" / "evolution_campaign.json").read_text(encoding="utf-8"))
    assert events[-1]["type"] == "restart_verify"
    assert events[-1]["ok"] is False
    assert campaign["active_transaction"]["restart_required"] is True
    assert campaign["active_transaction"]["restart_verified"] is False
    assert campaign["active_transaction"]["restart_mismatch"]["active_commit_sha"] == "newsha"


def test_verify_restart_reconciles_reachable_dangling_evolution_transaction(tmp_path, monkeypatch):
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "logs").mkdir(parents=True)
    _known_evolution_controls(tmp_path)
    (tmp_path / "state" / "evolution_campaign.json").write_text(
        json.dumps({
            "status": "active",
            "active_transaction": {
                "transaction_id": "tx1",
                "task_id": "task1",
                "commit_sha": "goodsha",
                "restart_required": True,
                "restart_verified": False,
            },
        }),
        encoding="utf-8",
    )

    def fake_run(*_args, **_kwargs):
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(startup_mod.subprocess, "run", fake_run)
    env = types.SimpleNamespace(drive_path=lambda rel: tmp_path / rel, repo_dir=tmp_path, drive_root=tmp_path)

    startup_mod.verify_restart(env, "headsha")

    campaign = json.loads((tmp_path / "state" / "evolution_campaign.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "active_transaction" not in campaign
    assert campaign["absorbed_cycles_done"] == 1
    assert campaign["transaction_history"][0]["verified_by"] == "boot_reconciliation"
    assert campaign["transaction_history"][0]["cycle_outcome"] == "absorbed"
    assert events[-1]["type"] == "evolution_tx_reconciled"
    # Block 5C: the post-restart resolution must reach the solve-capability ledger.
    checkpoints = [
        json.loads(line)
        for line in (tmp_path / "state" / "evolution_checkpoints.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    tags = [c for c in checkpoints if c.get("kind") == "cycle_outcome"]
    assert tags and tags[-1]["cycle_outcome"] == "absorbed"
    assert tags[-1]["task_id"] == "task1"
    assert tags[-1]["source"] == "boot_reconcile"


def test_verify_restart_abandons_unreachable_dangling_evolution_transaction(tmp_path, monkeypatch):
    (tmp_path / "state").mkdir(parents=True)
    (tmp_path / "logs").mkdir(parents=True)
    _known_evolution_controls(tmp_path)
    (tmp_path / "state" / "evolution_campaign.json").write_text(
        json.dumps({
            "status": "active",
            "active_transaction": {
                "transaction_id": "tx1",
                "task_id": "task1",
                "commit_sha": "lostsha",
                "restart_required": True,
                "restart_verified": False,
            },
        }),
        encoding="utf-8",
    )

    def fake_run(*_args, **_kwargs):
        return types.SimpleNamespace(returncode=1, stdout="", stderr="")

    monkeypatch.setattr(startup_mod.subprocess, "run", fake_run)
    env = types.SimpleNamespace(drive_path=lambda rel: tmp_path / rel, repo_dir=tmp_path, drive_root=tmp_path)

    startup_mod.verify_restart(env, "headsha")

    campaign = json.loads((tmp_path / "state" / "evolution_campaign.json").read_text(encoding="utf-8"))
    events = [json.loads(line) for line in (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert "active_transaction" not in campaign
    assert campaign["transaction_history"][0]["cycle_outcome"] == "abandoned"
    assert campaign["transaction_history"][0]["abandoned_reason"] == "commit_not_reachable_at_boot"
    assert events[-1]["type"] == "evolution_tx_abandoned"


def test_lifespan_calls_apply_settings_to_env_before_supervisor(monkeypatch):
    """apply_settings_to_env must be called in server lifespan before _start_supervisor_if_needed.

    Regression test for: ANTHROPIC_API_KEY from settings.json not visible to
    resolve_claude_runtime at server startup because apply_settings_to_env was
    only called inside the _run_supervisor background thread.
    """
    import ast
    import pathlib

    server_src = (pathlib.Path(__file__).parent.parent / "server.py").read_text(encoding="utf-8")
    tree = ast.parse(server_src)

    # Find the async lifespan function
    lifespan_fn = None
    for node in ast.walk(tree):
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "lifespan":
            lifespan_fn = node
            break
    assert lifespan_fn is not None, "lifespan async function not found in server.py"

    # Collect (lineno, name) for every Call node anywhere inside the lifespan,
    # sorted by source line so the ordering check is meaningful.
    calls_by_line = []
    for node in ast.walk(lifespan_fn):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name):
                calls_by_line.append((node.lineno, fn.id))
            elif isinstance(fn, ast.Attribute):
                calls_by_line.append((node.lineno, fn.attr))
    calls_by_line.sort()
    call_names = [name for _, name in calls_by_line]

    assert "_apply_settings_to_env" in call_names, (
        "_apply_settings_to_env must be called inside lifespan"
    )
    assert "_start_supervisor_if_needed" in call_names, (
        "_start_supervisor_if_needed must be called inside lifespan"
    )

    env_line = next(ln for ln, name in calls_by_line if name == "_apply_settings_to_env")
    supervisor_line = next(ln for ln, name in calls_by_line if name == "_start_supervisor_if_needed")
    assert env_line < supervisor_line, (
        f"_apply_settings_to_env (line {env_line}) must appear before "
        f"_start_supervisor_if_needed (line {supervisor_line}) in lifespan"
    )


def test_check_uncommitted_changes_never_commits_even_when_launcher_managed(monkeypatch, tmp_path):
    """Regression for v4.36.1: worker-side startup check must never run git
    add/commit, even under OUROBOROS_MANAGED_BY_LAUNCHER=1. Rescue is owned by
    supervisor-side safe_restart(rescue_and_reset) in _bootstrap_supervisor_repo.
    """
    env = types.SimpleNamespace(
        repo_dir=tmp_path,
        repo_path=lambda rel: tmp_path / rel,
        branch_dev="ouroboros",
        launcher_managed=True,
    )
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        if cmd == ["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal"]:
            return types.SimpleNamespace(returncode=0, stdout=b" M server.py\n", stderr=b"")
        raise AssertionError(
            f"Unexpected subprocess call {cmd}: worker-side check_uncommitted_changes "
            "must not mutate git state (no add/commit)"
        )

    monkeypatch.setenv("OUROBOROS_MANAGED_BY_LAUNCHER", "1")
    monkeypatch.setattr(startup_mod.subprocess, "run", fake_run)

    result, issues = startup_mod.check_uncommitted_changes(env)

    assert issues == 1
    assert result["status"] == "warning"
    assert result["auto_committed"] is False
    assert result["auto_rescue_skipped"] == "supervisor_side_rescue_owns_this"
    assert calls == [["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal"]]
