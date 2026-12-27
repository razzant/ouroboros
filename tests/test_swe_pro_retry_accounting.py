"""Offline fixtures for the sequential Pro driver's volume and retry contracts."""

import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from devtools.benchmarks.common.manifests import read_json
from devtools.benchmarks.swe_bench_pro import run_records as records
from devtools.benchmarks.swe_bench_pro.e1v2 import auto_run, run_pro
from ouroboros import usage_accounting, usage_store
from tests._swe_pro_fixtures import record_answer


def charge(data, amount):
    request = usage_accounting.AttemptRequest("synthetic", "openrouter", drive_root=data)
    receipt = usage_accounting.record_received_attempt(request, {}, cost_usd=amount)
    usage_store.forget(data)
    return receipt.attempt_id


@pytest.fixture
def volumes(tmp_path, monkeypatch):
    """Run only the adapter's utility shell fragments, on test-owned directories."""
    if sys.platform == "win32" or not shutil.which("sh") or not shutil.which("tar"):
        pytest.skip("requires a POSIX shell and tar")
    # Alpine tar carries no macOS AppleDouble entries for extended attributes.
    monkeypatch.setenv("COPYFILE_DISABLE", "1")
    data, repo = tmp_path / "data", tmp_path / "repo"
    data.mkdir()
    repo.mkdir()
    real_run = subprocess.run

    def mounted(cmd, **kwargs):
        assert cmd[0] == "docker"
        if cmd[1] == "ps":
            assert "volume=obo-data-synthetic" in cmd
            return SimpleNamespace(returncode=0, stdout=b"")
        assert cmd[1] == "run" and "--pull=never" in cmd
        script = cmd[cmd.index("-ec") + 1]
        if "obo-data-synthetic:/d:ro" in cmd:
            return real_run(["sh", "-ec", script.replace("cd /d", 'cd "$1"'), "probe", str(data)], **kwargs)
        dump = next(arg.split(":/dump")[0] for arg in cmd if ":/dump" in arg)
        assert Path(dump).resolve().is_relative_to(tmp_path)
        assert cmd[-3:] == ["/data", "/repo", "/dump"]
        for name in ("data", "repo"):
            assert any(arg.startswith(f"obo-{name}-synthetic:/{name}") for arg in cmd)
        return real_run(["sh", "-ec", script, "checkpoint", str(data), str(repo), dump], cwd=tmp_path, **kwargs)

    monkeypatch.setattr(subprocess, "run", mounted)
    return data, repo


def test_probe_requires_a_readable_store_once_booted(volumes):
    data, _ = volumes
    state = data / "state"
    state.mkdir()
    (data / "settings.json").write_text("{}")
    (data / ".ouroboros_isolated_benchmark").touch()
    assert run_pro.read_spent_usd("obo-data-synthetic") == 0.0
    assert run_pro.read_spent_usd("obo-data-synthetic", require_store=True) is None
    (state / "state.json").write_text('{"spent_usd": 0}')
    assert run_pro.read_spent_usd("obo-data-synthetic") is None
    (state / "usage.sqlite").touch()
    assert run_pro.read_spent_usd("obo-data-synthetic") is None


@pytest.mark.parametrize("value, expected", [(None, None), ("invalid", None), (-1, None), (True, None),
                                               (float("inf"), None), (0, 0.0), (2.5, 2.5)])
def test_budget_read_requires_observed_numeric_spend(volumes, monkeypatch, value, expected):
    data, _ = volumes
    charge(data, 1)
    monkeypatch.setattr(usage_store.Txn, "summary", lambda _: {"settled_usd": value, "accounted_usd": 42})
    assert run_pro.read_spent_usd("obo-data-synthetic") == expected


@pytest.mark.parametrize("cold", [True, False])
def test_rollback_preserves_physical_attempts_and_stale_projection(tmp_path, volumes, cold):
    data, repo = volumes
    snapshot = tmp_path / "_lastgood"
    if not cold:
        charge(data, 1)
        (data / "memory").mkdir()
        (data / "memory/notes").write_text("baseline")
        (repo / ".version").write_text("baseline")
    assert auto_run.snapshot(snapshot, "-synthetic")
    receipt = charge(data, 2.125067)
    (data / "state/state.json").write_text('{"spent_usd":0}')
    (data / "memory").mkdir(exist_ok=True)
    (data / "memory/notes").write_text("transient")
    (repo / ".version").write_text("transient")
    (repo / "untracked").touch()
    original = {p.name: p.read_bytes() for p in (data / "state").iterdir() if p.is_file()}
    assert auto_run.restore(snapshot, "-synthetic")
    assert {p.name: p.read_bytes() for p in (data / "state").iterdir() if p.is_file()} == original
    assert run_pro.read_spent_usd("obo-data-synthetic") == (2.125067 if cold else 3.125067)
    with usage_store.read(data) as view:
        assert view.attempt(receipt)["state"] == "settled"
    usage_store.forget(data)
    assert not (repo / "untracked").exists()
    for path in (data / "memory/notes", repo / ".version"):
        assert not path.exists() if cold else path.read_text() == "baseline"


@pytest.mark.parametrize("fault, code, reason", [
    ("provider_failure", 0, None), ("empty_with_errors", 0, None), ("spent", 75, "budget_exhausted"),
    ("unknown", 2, "budget_unobserved"), ("older", 2, "budget_unobserved"),
    ("partial", 4, "lastgood_restore_failed"), ("skip", 4, "lastgood_restore_failed"),
    ("lost", 4, "usage_changed_during_restore"),
])
def test_auto_retry_keeps_paid_attempts_or_stops_before_replay(tmp_path, monkeypatch, fault, code, reason):
    out = tmp_path / "run"
    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic")
    monkeypatch.setattr(sys, "argv", ["auto_run", "--start", "1", "--end", "1", "--out-dir", str(out),
                                     "--volume-suffix=-synthetic", "--allow-dirty-seed", "--retry-wait", "0",
                                     "--per-task-cost", "5", "--total-budget", "5"])
    monkeypatch.setattr(auto_run, "read_csv_order", lambda _: ["a"])
    monkeypatch.setattr(run_pro, "assert_seed_is_git_directory", lambda _: None)
    monkeypatch.setattr(run_pro, "ensure_util_image", lambda: None)
    monkeypatch.setattr(auto_run, "knowledge_revisions", lambda _: 0)
    monkeypatch.setattr(auto_run, "seed_stamp", lambda _: "synthetic")
    monkeypatch.setattr(auto_run, "snapshot", lambda *_: True)
    attempts, restores = [], []
    spend = 5.0 if fault == "spent" else 2.125067

    def observed(volume, **_):
        assert volume == "obo-data-synthetic"
        if fault == "unknown" or fault == "lost" and restores:
            return None
        return 1 if fault == "older" else spend

    def restore(_folder, suffix):
        restores.append(suffix)
        assert (out / records.RESTORE_PENDING).exists()
        return fault not in ("partial", "skip")

    def solve(_i, folder, args, attempt):
        attempts.append(attempt)
        if attempt:
            assert code == 0 and restores == ["-synthetic"]
            assert not (folder / records.RESTORE_PENDING).exists()
        run = records.RunFolder(folder, read_json(folder / records.CONFIGURATION))
        run.open({})
        patch = "patch" if attempt else ""
        errors = 3 if fault == "empty_with_errors" and not attempt else 0
        record_answer(run, "a", patch, api_errors=errors, provider_failure="" if errors or attempt else "unavailable")
        row = {"spent_after_usd": spend, "n_events": 2}
        return {"iid": "a", "pb": len(patch), "ae": errors, "row": row,
                "permanent_skip": fault == "skip", "degraded": False}

    monkeypatch.setattr(auto_run, "read_spent_usd", observed)
    monkeypatch.setattr(auto_run, "restore", restore)
    monkeypatch.setattr(auto_run, "run_one", solve)
    assert auto_run.main() == code
    extra = read_json(out / "auto_run_manifest.json")["extra"]
    assert extra.get("stop_reason") == reason
    assert attempts == ([0, 1] if code == 0 else [0])
    assert restores == (["-synthetic"] if code in (0, 4) else [])
    if code:
        assert (out / "a/attempt.json").is_file() and not (out / "done_idx/1.json").exists()
    else:
        assert len(list((out / "a").glob("attempt_*/attempt.json"))) == 1
    if code in (2, 4):
        assert auto_run.main() == run_pro.SETTINGS_REFUSED_EXIT
        assert attempts == [0]
        with pytest.raises(records.ResultsFromAnotherRun, match="volume_restore_pending"):
            records.RunFolder(out, {}).open({})
