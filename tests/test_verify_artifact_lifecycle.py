"""C: verify_and_record after-only artifact-lifecycle FLAG (a check that built then deleted a
declared deliverable). Flag-only: status stays pass; the structural fact reaches the ledger and
the verification summary a result review reads."""
from __future__ import annotations

import pathlib
import sys

import pytest

from ouroboros.tools.registry import ToolContext
from ouroboros.tools.verify import _probe_artifact_lifecycle


def _ctx(tmp_path):
    work = tmp_path / "ws"
    work.mkdir()
    drive = tmp_path / "drive"
    drive.mkdir()
    return ToolContext(repo_dir=work, drive_root=drive, task_id="t"), work


def test_observation_reconciles_on_all_paths_before_the_review_display_limit(tmp_path):
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.review_evidence_sections import _accept_verification_summary
    from ouroboros.tools.verify import _verify_and_record

    ctx, work = _ctx(tmp_path)
    prefix = [f"part-{index:02}.txt" for index in range(20)]
    paths = [*prefix, "tail.txt"]
    for name in [*prefix, "sibling.txt"]:
        (work / name).touch()

    def observe(names):
        return _verify_and_record(ctx, contract_kind="artifact_observation", artifact_paths=names)

    assert "FAIL" in observe(paths)
    assert "OBSERVED" in observe(prefix)
    assert "OBSERVED" in observe([*prefix, "sibling.txt"])
    receipts = read_verification_receipts(ctx.drive_root, ctx.task_id)
    assert receipts[0]["paths"] == paths
    summary = _accept_verification_summary(receipts)
    assert summary["unreconciled_red_count"] == 1
    red, sibling = summary["unreconciled_red_identity"], summary["latest_identity"]
    assert red["paths"] == sibling["paths"] == prefix
    assert red["paths_omitted"] == sibling["paths_omitted"] == 1
    assert red["paths_identity_sha256"] != sibling["paths_identity_sha256"]

    (work / "tail.txt").touch()
    assert "OBSERVED" in observe([*reversed(paths), prefix[0]])
    summary = _accept_verification_summary(read_verification_receipts(ctx.drive_root, ctx.task_id))
    assert summary["unreconciled_red_count"] == 0
    assert summary["latest_identity"]["paths_identity_sha256"] == red["paths_identity_sha256"]


def test_observation_prose_delivers_byte_names_and_the_receipt_keeps_them_exact(tmp_path):
    """An artifact name whose POSIX bytes are not UTF-8 enters this call's result text as an exact JSON string
    literal, so the text survives every UTF-8 boundary, while the receipt keeps the declared name itself."""
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.tools.verify import _observe_artifacts, _verify_and_record

    ctx, work = _ctx(tmp_path)
    byte_name = "report_\udcff.txt"  # POSIX `surrogateescape` of the name byte FF, spelled out for every platform
    created = sys.platform == "linux"  # the one platform relied on to store such a name; elsewhere it is missing
    if created:
        (work / byte_name).touch()

    text = _verify_and_record(ctx, contract_kind="artifact_observation", artifact_paths=[byte_name])
    text.encode("utf-8")
    assert ("OBSERVED" if created else "FAIL") in text and '"report_\\udcff.txt"' in text
    [receipt] = read_verification_receipts(ctx.drive_root, ctx.task_id)
    assert receipt["paths"] == [byte_name] and receipt["status"] == ("observed" if created else "fail")

    # Ordinary Unicode and a typed backslash keep their own spelling, unquoted.
    for name in ("отчёт λ.md", "literal \\udcff.md"):
        assert f"missing: {name} (resolved as " in _observe_artifacts(ctx, [name])[1]
    # A policy refusal is prose too; this control-plane path is absolute on every platform.
    status, detail = _observe_artifacts(ctx, [str(ctx.drive_root / "state" / byte_name)])
    detail.encode("utf-8")
    assert status == "refused_out_of_scope" and "report_\\udcff.txt" in detail


@pytest.mark.parametrize("spaced", [
    " report-雪.txt",
    pytest.param("report-雪.txt ", marks=pytest.mark.skipif(sys.platform == "win32", reason="no trailing-space names")),
], ids=["leading-space", "trailing-space"])
def test_observation_looks_up_and_records_the_exact_spelling(tmp_path, spaced):
    """An edge space is a filename byte: lookup, prose and the persisted receipt all attest the exact
    declared spelling, whitespace included. No trimmed sibling ever stands in for the name asked for."""
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.tools.verify import _verify_and_record

    ctx, work = _ctx(tmp_path)
    plain = spaced.strip()

    def observe(name):
        text = _verify_and_record(ctx, contract_kind="artifact_observation", artifact_paths=[name])
        receipt = read_verification_receipts(ctx.drive_root, ctx.task_id)[-1]
        return text, receipt["status"], receipt["paths"]

    # Neither spelling exists: the missing path is the one that was asked for.
    assert observe(spaced)[1:] == ("fail", [spaced])

    # Only the trimmed sibling exists: it satisfies nothing. The receipt keeps naming the requested
    # spelling — the attestation is exactly what was asked for, edge whitespace included.
    (work / plain).touch()
    text, status, paths = observe(spaced)
    assert (status, paths) == ("fail", [spaced]) and f"missing: {spaced} (resolved as " in text
    assert observe(plain)[1:] == ("observed", [plain])

    # Both siblings exist: each request selects its own file, never the other's.
    (work / spaced).touch()
    assert observe(spaced)[1:] == ("observed", [spaced])
    assert observe(plain)[1:] == ("observed", [plain])
    (work / plain).unlink()  # only the padded name remains: the plain request fails, it does not fall back
    assert observe(spaced)[1:] == ("observed", [spaced])
    text, status, paths = observe(plain)
    assert (status, paths) == ("fail", [plain]) and f"missing: {plain} (resolved as " in text


@pytest.mark.skipif(sys.platform == "win32", reason="no spaces-only names")
def test_observation_keeps_a_spaces_only_name_as_one_exact_name(tmp_path):
    """Spaces are filename bytes: a file named by them is observed and recorded exactly beside an ordinary file, in the
    receipt and its reviewer identity. Absent, that exact name is the missing one; the empty string alone names nothing."""
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.review_evidence_sections import _accept_verification_summary
    from ouroboros.tools.verify import _verify_and_record

    ctx, work = _ctx(tmp_path)
    blank = "   "
    (work / blank).touch()
    (work / "plain.txt").touch()

    def observe(names):
        text = _verify_and_record(ctx, contract_kind="artifact_observation", artifact_paths=names)
        return text, read_verification_receipts(ctx.drive_root, ctx.task_id)

    text, receipts = observe([blank, "plain.txt", ""])
    assert (receipts[-1]["status"], receipts[-1]["paths"]) == ("observed", [blank, "plain.txt"])
    assert "observed 2 artifact(s)" in text
    assert _accept_verification_summary(receipts)["latest_identity"]["paths"] == [blank, "plain.txt"]

    (work / blank).unlink()
    text, receipts = observe([blank, "plain.txt"])
    assert (receipts[-1]["status"], receipts[-1]["paths"]) == ("fail", [blank, "plain.txt"])
    assert f"missing: {blank} (resolved as " in text

    assert observe([""])[1][-1]["paths"] == []


@pytest.mark.skipif(sys.platform == "win32", reason="a leading space before a drive letter is no absolute path")
def test_padded_spelling_never_reaches_a_file_outside_the_observable_roots(tmp_path):
    """The leading space belongs to the name: the padded spelling resolves as its own in-workspace path
    and nothing else stands in for it — no existence oracle through a leading space."""
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.tools.verify import _verify_and_record

    ctx, _work = _ctx(tmp_path)
    secret = ctx.drive_root / "state" / "state.json"
    secret.parent.mkdir(parents=True)
    padded = f" {secret}"

    for present in (False, True):  # the same answer whether or not the refused file exists
        if present:
            secret.write_text("{}", encoding="utf-8")
        assert "OBSERVED" not in _verify_and_record(ctx, contract_kind="artifact_observation", artifact_paths=[padded])
        receipt = read_verification_receipts(ctx.drive_root, ctx.task_id)[-1]
        assert (receipt["status"], receipt["paths"]) == ("fail", [padded])


def test_bytes_equal_operands_are_the_exact_declared_names(tmp_path, monkeypatch):
    """bytes_equal gets the two declared operands exactly, on both surfaces: a name's leading space is
    part of it, so a trimmed sibling is never the file that gets compared (the receipt attests the name
    that was asked for)."""
    import ouroboros.workspace_executor as workspace_executor
    from ouroboros.tools.verify import _compare_files_bytes_equal

    ctx, work = _ctx(tmp_path)
    a_name, b_name = " golden.bin", " mirror.bin"
    (work / a_name).write_bytes(b"payload")
    (work / b_name).write_bytes(b"payload")

    equal, detail, cause = _compare_files_bytes_equal(ctx, [a_name, b_name], work, use_executor=False)
    assert equal is True and a_name in detail and b_name in detail and cause is None

    seen: list = []

    def fake_execute(_ctx, cmd, _cwd, _timeout, **_kwargs):
        seen.append(cmd)
        return workspace_executor.ExecutorResult(0 if cmd[-2:] == [a_name, b_name] else 2, operation_outcome="completed")

    monkeypatch.setattr(workspace_executor, "execute", fake_execute)
    equal2, detail2, cause = _compare_files_bytes_equal(ctx, [a_name, b_name], work, use_executor=True)
    assert seen == [["cmp", "--", a_name, b_name]] and equal2 is True and "(executor cmp)" in detail2 and cause is None


@pytest.mark.skipif(sys.platform == "win32", reason="no spaces-only names")
def test_bytes_equal_receipt_uses_both_exact_names(tmp_path):
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.tools.verify import _verify_and_record

    ctx, work = _ctx(tmp_path)
    names = ["   ", " mirror-雪.bin "]
    for name in names:
        (work / name).write_bytes(b"payload")

    text = _verify_and_record(ctx, contract_kind="explicit_command",
                              check=[sys.executable, "-c", "print('ready')"],
                              expected_match="bytes_equal", artifact_paths=[*names, ""])
    assert "recorded: exit=0 (files_equal=true)" in text and "PASS" not in text and "Host-attested" not in text
    assert f"{names[0]} == {names[1]} (7 bytes)" in text
    text.encode("utf-8")
    [receipt] = read_verification_receipts(ctx.drive_root, ctx.task_id)
    assert (receipt["status"], receipt["matched"]) == ("pass", True)
    assert receipt["artifact_lifecycle"] == [
        {"path": name, "exists_after": True, "check_surface": "host"} for name in names]
    assert "artifacts_missing_after" not in receipt


def test_probe_flags_deleted_artifact_host(tmp_path):
    ctx, work = _ctx(tmp_path)
    (work / "kept.txt").write_text("x")  # present after the check
    # "out.so" was built then deleted by the check -> absent now
    lifecycle, missing = _probe_artifact_lifecycle(ctx, ["kept.txt", "out.so"], work, use_executor=False)
    by = {e["path"]: e for e in lifecycle}
    assert by["kept.txt"]["exists_after"] is True
    assert by["out.so"]["exists_after"] is False
    assert missing == ["out.so"]
    assert all(e["check_surface"] == "host" for e in lifecycle)


def test_probe_executor_records_only_confirmed_presence_or_absence(tmp_path, monkeypatch):
    import ouroboros.workspace_executor as workspace_executor

    result = workspace_executor.ExecutorResult
    responses = {
        "kept.txt": result(0, operation_outcome="completed"),
        "out.so": result(1, operation_outcome="completed"),
        "shell-error.txt": result(2, operation_outcome="completed"),
        "cli-zero.txt": result(0, operation_outcome="unknown"),
        "cli-one.txt": result(1, operation_outcome="unknown"),
    }
    probes = []

    def fake_execute(_ctx, cmd, cwd, timeout, *, stop=None):
        assert stop is None  # ordinary pooled work uses process custody, not a turn reader
        probes.append((cmd, cwd, timeout))
        return responses[cmd[-1]]

    ctx, work = _ctx(tmp_path)
    from types import SimpleNamespace

    ctx.model_wait_context = SimpleNamespace(worker_slot_held=True)
    monkeypatch.setattr("supervisor.owner_stop.in_process_stop_now", lambda _ctx: pytest.fail("pooled Stop poll"))
    monkeypatch.setattr(workspace_executor, "execute", fake_execute)
    lifecycle, missing = _probe_artifact_lifecycle(ctx, list(responses), work, use_executor=True)
    assert lifecycle == [
        {"path": "kept.txt", "exists_after": True, "check_surface": "executor"},
        {"path": "out.so", "exists_after": False, "check_surface": "executor"},
        *({"path": path, "exists_after": None, "check_surface": "unavailable"} for path in list(responses)[2:]),
    ]
    assert missing == ["out.so"]
    assert probes == [(["sh", "-c", 'test -e "$1"', "_", path], work, 30) for path in responses]


@pytest.mark.parametrize("comparison,probes,kept", [
    pytest.param("timeout", [], [], id="stop-before-first-after-cmp-timeout"),
    pytest.param("not_started", ["a.bin"], [], id="stop-during-first-after-cmp-refusal"),
    pytest.param("equal", ["a.bin", "b.bin"], ["a.bin"], id="stop-during-second-after-cmp-success"),
])
def test_executor_probe_stop_keeps_primary_and_comparison_receipt(tmp_path, monkeypatch, comparison, probes, kept):
    import subprocess
    from types import SimpleNamespace

    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.tools.shell_process import CommandStopped
    from ouroboros.tools.verify import _verify_and_record
    from ouroboros.workspace_executor import ExecutorResult

    ctx, work = _ctx(tmp_path)
    ctx.model_wait_context = SimpleNamespace(worker_slot_held=False)
    paths, seen = ["a.bin", "b.bin"], []
    stopped = False

    def execute(_ctx, cmd, _cwd, timeout, *, stop=None, **_kwargs):
        nonlocal stopped
        if cmd[0] == "fixture-check":
            return ExecutorResult(0, "primary output", operation_outcome="completed")
        if cmd[0] == "cmp":
            if comparison == "timeout":
                stopped = True
                raise subprocess.TimeoutExpired(cmd, timeout)
            if comparison == "not_started":
                refusal = FileNotFoundError("fixture cmp")
                refusal.process_not_started = True
                raise refusal
            return ExecutorResult(0, operation_outcome="completed")
        seen.append(cmd[-1])
        assert stop is not None and stop() is None
        if cmd[-1] in kept:
            return ExecutorResult(0, operation_outcome="completed")
        stopped = True
        assert stop() is True
        stopped = False  # the reader may no longer show the intent; the observed Stop still ends this probe batch
        raise CommandStopped(cmd, "", "", exit_observed=False)

    monkeypatch.setattr("supervisor.owner_stop.in_process_stop_now", lambda _ctx: True if stopped else None)
    monkeypatch.setattr("ouroboros.tools.shell._executor_can_run_cwd", lambda *_a, **_k: True)
    monkeypatch.setattr("ouroboros.workspace_executor.execute", execute)
    for path in paths:
        (work / path).write_bytes(b"fixture")
    result = _verify_and_record(ctx, contract_kind="explicit_command", check=["fixture-check"],
                                expected_match="bytes_equal", artifact_paths=paths)
    [receipt] = read_verification_receipts(ctx.drive_root, ctx.task_id)
    passed = comparison == "equal"
    assert seen == probes
    assert "primary output" in result and receipt["returncode"] == 0
    assert receipt["status"] == ("pass" if passed else "fail") and receipt["matched"] is (True if passed else None)
    assert receipt.get("comparison_cause") == (None if passed else comparison)
    assert receipt["artifact_lifecycle"] == [
        {"path": path, "exists_after": True if path in kept else None,
         "check_surface": "executor" if path in kept else "unavailable"} for path in paths]
    assert not {"artifacts_missing_after", "check_unconfirmed", "timed_out", "signal"}.intersection(receipt)


def test_probe_traversal_is_unavailable_not_probed(tmp_path):
    ctx, work = _ctx(tmp_path)
    lifecycle, missing = _probe_artifact_lifecycle(ctx, ["../../etc/passwd"], work, use_executor=False)
    assert lifecycle and lifecycle[0]["check_surface"] == "unavailable"
    assert lifecycle[0]["exists_after"] is None
    assert missing == []  # refused path is never reported as "missing" (no arbitrary host probe)


# --- v6.57.0 (1.2): refused_out_of_scope + observation on read-only roots -------


def test_observe_refused_out_of_scope_is_not_failure(tmp_path, monkeypatch):
    """An artifact_observation on a path outside the observable roots is a POLICY
    refusal (refused_out_of_scope), NOT a fail — it must not raise has_failures."""
    from ouroboros.outcomes import build_verification_ledger
    from ouroboros.tools.verify import _observe_artifacts

    ctx, _work = _ctx(tmp_path)
    status, detail = _observe_artifacts(ctx, [str(ctx.drive_root / "settings.json")])
    assert status == "refused_out_of_scope" and "refused" in detail
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(tmp_path / "home"))
    jailed_status, jailed_detail = _observe_artifacts(ctx, ["/etc/shadow"])
    assert jailed_status == "refused_out_of_scope" and "refused" in jailed_detail

    led = build_verification_ledger(
        task={"id": "t", "task_contract": {}},
        loop_outcome={"outcome_axes": {"execution": {"status": "ok"}, "objective": {"status": "not_evaluated"}}},
        llm_trace={"tool_calls": [], "verification_receipts": [{
            "status": "refused_out_of_scope", "contract_kind": "artifact_observation",
            "paths": ["/etc/shadow"], "summary": "path refused",
        }]},
        artifact_bundle={},
    )
    assert led["summary"]["has_failures"] is False


def test_observe_allows_deliverables_root(tmp_path, monkeypatch):
    """A parent, and a helper too, CAN observe a child's deliverable under the read-only deliverables
    root (existence only) — an artifact_observation there is OBSERVED, not refused."""
    from ouroboros.tools.verify import _observe_artifacts

    deliverables = tmp_path / "Deliverables"
    deliverables.mkdir()
    (deliverables / "site.html").write_text("<html></html>")
    monkeypatch.setenv("OUROBOROS_DELIVERABLES_ROOT", str(deliverables))

    ctx, _work = _ctx(tmp_path)
    for constraint in ({"mode": "acting_subagent", "surface": "genesis", "root_task_id": "r"}, None):
        ctx.task_constraint = constraint
        status, detail = _observe_artifacts(ctx, [str(deliverables / "site.html")])
        assert status == "observed", constraint
        assert "1 artifact" in detail

    missing_status, _ = _observe_artifacts(ctx, [str(deliverables / "nope.html")])
    assert missing_status == "fail"  # inside an observable root but genuinely missing


def test_ledger_carries_artifact_lifecycle_flag_only():
    from ouroboros.outcomes import build_verification_ledger

    led = build_verification_ledger(
        task={"id": "t", "task_contract": {}},
        loop_outcome={"outcome_axes": {"execution": {"status": "ok"}, "objective": {"status": "not_evaluated"}}},
        llm_trace={"tool_calls": [], "verification_receipts": [{
            "status": "pass", "contract_kind": "explicit_command", "check": "build.sh",
            "artifact_lifecycle": [{"path": "out.so", "exists_after": False, "check_surface": "host"}],
            "artifacts_missing_after": ["out.so"],
        }]},
        artifact_bundle={},
    )
    entry = next(e for e in led["entries"] if e.get("kind") == "verification_receipt")
    assert entry["status"] == "pass"  # FLAG-ONLY: a missing artifact does NOT flip the status
    assert entry["artifacts_missing_after"] == ["out.so"]
    assert entry["artifact_lifecycle"][0]["exists_after"] is False


def test_ledger_preserves_verification_receipt_criterion_id():
    from ouroboros.outcomes import build_verification_ledger

    led = build_verification_ledger(
        task={"id": "t", "task_contract": {}},
        loop_outcome={"outcome_axes": {"execution": {"status": "ok"}, "objective": {"status": "not_evaluated"}}},
        llm_trace={"tool_calls": [], "verification_receipts": [{
            "status": "pass",
            "contract_kind": "explicit_command",
            "criterion_id": "claim_1",
        }]},
        artifact_bundle={},
    )
    entry = next(e for e in led["entries"] if e.get("kind") == "verification_receipt")
    assert entry["criterion_id"] == "claim_1"


def test_acceptance_summary_surfaces_missing_after():
    from ouroboros.review_evidence_sections import _accept_verification_summary

    summary = _accept_verification_summary([
        {"status": "pass", "check": "a", "artifacts_missing_after": ["/work/out.so"]},
        {"status": "pass", "check": "b"},
    ])
    assert summary["artifacts_missing_after_any"] is True
    assert any("out.so" in p for p in summary["artifacts_missing_after"])
    assert summary["count"] == 2


# --- submarine unwind (2026-08-08): observable roots derive from the _POLICY matrix

def test_observe_artifacts_accepts_artifact_store_path(tmp_path):
    """wave3 r24: the agent registered a screenshot into artifact_store and
    verify_and_record REFUSED the very same path (private root list). The
    observable roots now derive from the Tool API matrix — anything the profile
    can already read_file it can also existence-observe."""
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.tools.verify import _observe_artifacts

    ctx, _work = _ctx(tmp_path)
    art = task_artifact_dir_path(ctx.drive_root, "t", create=True)
    shot = art / "shot.png"
    shot.write_bytes(b"png-bytes")

    status, detail = _observe_artifacts(ctx, [str(shot)])
    assert status == "observed", detail


def test_observe_artifacts_still_refuses_control_plane(tmp_path):
    """The anti-cheat boundary is unchanged: runtime_data/system-repo state files
    outside the sanctioned observation roots stay refused."""
    from ouroboros.tools.verify import _observe_artifacts

    ctx, _work = _ctx(tmp_path)
    secret = ctx.drive_root / "state" / "state.json"
    secret.parent.mkdir(parents=True, exist_ok=True)
    secret.write_text("{}", encoding="utf-8")

    status, detail = _observe_artifacts(ctx, [str(secret)])
    assert status == "refused_out_of_scope", (status, detail)


def test_verify_description_names_the_task_and_the_human_not_a_benchmark():
    """Audit 08.11 item 11: the schema every task of every install sees names what a receipt rests on and
    no benchmark's files; the hidden-grader boundary stays a mechanism (the probe refusal above) and the
    contract rule keeps its home in prompts/SYSTEM.md."""
    from ouroboros.tools.verify import get_tools

    description = next(entry.schema for entry in get_tools() if entry.name == "verify_and_record")["description"]
    assert "the task's own statement and materials, my human's words" in description
    assert "A passing receipt attests only this check, not an outcome the check could have passed without." in description
    for benchmark_word in ("solution.sh", "hidden /tests/", "look up the answer online"):
        assert benchmark_word not in description, benchmark_word

    system = (pathlib.Path(__file__).resolve().parents[1] / "prompts" / "SYSTEM.md").read_text(encoding="utf-8")
    assert (
        "A check that could pass while the asked outcome or mechanism is absent does not establish it: "
        "I verify the exact asked behavior rather than a proxy or adjacent symptom, "
        "and report what remains unverified instead of fitting the criterion to what I already have."
    ) in system


def test_verify_json_equals_distinguishes_bool_from_int_and_keeps_numeric_and_key_order_parity(tmp_path):
    from ouroboros.tools.verify import _expected_matches

    assert _expected_matches('{"a": 1, "b": 2}', '{"b": 2, "a": 1.0}', "json_equals") is True
    assert _expected_matches('{"valid": true}', '{"valid": 1}', "json_equals") is False
    assert _expected_matches('{"valid": false}', '{"valid": 0}', "json_equals") is False
    assert _expected_matches('[true, {"x": 0}]', '[1, {"x": false}]', "json_equals") is False
    assert _expected_matches('{"ok": true, "n": [0, 1]}', '{"n": [0.0, 1], "ok": true}', "json_equals") is True


def test_explicit_metric_requires_expected_before_execution_unless_bytes_equal(tmp_path):
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.tools.verify import _verify_and_record, verify_command_argument_error

    ctx, work = _ctx(tmp_path)
    marker = work / "ran.txt"
    cmd = [sys.executable, "-c", f"import pathlib; pathlib.Path({str(marker)!r}).write_text('ran'); print('123')"]

    pre_err = verify_command_argument_error(ctx, {"contract_kind": "explicit_metric", "check": cmd, "expected": ""})
    assert "TOOL_ARG_ERROR" in pre_err and "explicit_command" in pre_err

    direct_err = _verify_and_record(ctx, contract_kind="explicit_metric", check=cmd, expected="   ")
    assert "TOOL_ARG_ERROR" in direct_err and "explicit_command" in direct_err
    assert not marker.exists(), "command must not execute when explicit_metric lacks expected"
    assert read_verification_receipts(ctx.drive_root, ctx.task_id) == []

    # bytes_equal still works on explicit_metric without expected.
    (work / "a.bin").write_bytes(b"abc")
    (work / "b.bin").write_bytes(b"abc")
    assert verify_command_argument_error(
        ctx, {"contract_kind": "explicit_metric", "check": cmd, "expected": "", "expected_match": "bytes_equal"},
    ) == ""
    ok_bytes = _verify_and_record(
        ctx, contract_kind="explicit_metric", check=cmd, expected="",
        expected_match="bytes_equal", artifact_paths=["a.bin", "b.bin"],
    )
    assert "recorded: exit=0 (files_equal=true)" in ok_bytes and marker.exists()


def test_a_pass_on_something_else_leaves_the_red_check_red(tmp_path):
    """The same command in another folder or over another pair of files is another check; the same check again, with its
    expectation corrected or its pair in the other order, or cut short and rerun, is not. The rows a reviewer reads
    name the folder and the pair, so a red beside a green of one command says why."""
    from ouroboros._outcome_receipts import unreconciled_failed, verification_receipt_ledger_row
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.tools.verify import _verify_and_record

    ctx, work = _ctx(tmp_path)

    def save(name, text):
        (work / name).parent.mkdir(exist_ok=True)
        (work / name).write_text(text, encoding="utf-8")

    away = [f"{tmp_path}/away-{name}" for name in ("one", "two")]  # outside the home, as on another drive
    for name, text in {"a": "1", "b": "2", "c": "3", "d": "3", "one/kind": "red", "two/kind": "green",
                       f"{away[0]}/kind": "red", f"{away[1]}/kind": "green"}.items():
        save(name, text)

    def reds(task_id, *steps):
        """How many reds stand after these steps: a check by the real tool, or a file changed between two of them."""
        ctx.task_id = task_id
        for step in steps:
            save(*step) if isinstance(step, tuple) else _verify_and_record(ctx, contract_kind="explicit_command", **step)
        rows = read_verification_receipts(ctx.drive_root, task_id)
        assert [row["status"] for row in rows] == ["fail", "pass"], rows
        return len(unreconciled_failed(rows)), [verification_receipt_ledger_row(row) for row in rows]

    pair = {"check": [sys.executable, "-c", ""], "expected_match": "bytes_equal"}
    left, rows = reds("pairs", {**pair, "artifact_paths": ["a", "b"]}, {**pair, "artifact_paths": ["c", "d"]})
    assert left == 1 and [row["compared_paths"] for row in rows] == [["a", "b"], ["c", "d"]]
    shows = {"check": [sys.executable, "-c", "print(open('kind').read())"], "expected": "green"}
    left, rows = reds("folders", {**shows, "cwd": "one"}, {**shows, "cwd": "two"})
    assert left == 1 and [row["check_folder"] for row in rows] == ["active_workspace/one", "active_workspace/two"]
    assert reds("corrected-expectation", {**shows, "cwd": "one"}, {**shows, "cwd": "one", "expected": "red"})[0] == 0
    named = {**shows, "criterion_id": "kind"}
    assert reds("one-named-claim", {**named, "cwd": "one"}, {**named, "cwd": "two"})[0] == 0  # the mind's own word joins them
    longer = {**named, "cwd": "one", "criterion_id": "the page " * 20 + "loads"}
    assert reds("two-long-claims", longer, {**longer, "criterion_id": longer["criterion_id"] + " fast", "expected": "red"})[0] == 1
    assert reds("again", {**shows, "cwd": "one"}, ("one/kind", "green"), {**shows, "cwd": "one"})[0] == 0
    assert reds("folders-away", {**shows, "cwd": away[0]}, {**shows, "cwd": away[1]})[0] == 1
    assert reds("again-away", {**shows, "cwd": away[0]}, (f"{away[0]}/kind", "green"), {**shows, "cwd": away[0]})[0] == 0
    assert reds("other-order", {**pair, "artifact_paths": ["a", "b"]}, ("b", "1"), {**pair, "artifact_paths": ["b", "a"]})[0] == 0
    slow = [sys.executable, "-c", "import os, time; time.sleep(0 if os.path.exists('ready') else 30)"]
    cut = {**pair, "check": slow, "artifact_paths": ["c", "d"], "timeout_sec": 1}
    assert reds("cut-short", cut, ("ready", ""), {**cut, "timeout_sec": 60})[0] == 0


def test_a_check_receipt_of_the_earlier_version_keeps_its_retry():
    """An ordinary check saved before the folder joined its key already held it, so its retry clears it; a saved byte
    comparison never said which files it read, so only its like does."""
    from ouroboros._outcome_receipts import unreconciled_failed

    folder = {"root": "active_workspace", "base_path": "/w", "target_path": "/w/app"}
    saved = {"check": "pytest -q", "check_rendering": "shlex_join", "expected": "", "expected_match": "substring",
             "resource_binding": folder}
    moved = {**saved, "resource_binding": {**folder, "base_path": "/elsewhere", "target_path": "/elsewhere/app"}}
    assert unreconciled_failed([{**saved, "status": "fail"}, {**moved, "status": "pass"}]) == []
    compared = {**saved, "check": "true", "expected_match": "bytes_equal"}
    assert unreconciled_failed([{**compared, "status": "fail"}, {**compared, "status": "pass"}]) == []
    assert len(unreconciled_failed([{**compared, "status": "fail"}, {**compared, "status": "pass", "compared_paths": ["a", "b"]}])) == 1


def test_an_empty_expected_text_is_compared_or_refused(tmp_path):
    """``exact`` with no text is a claim, "prints nothing", and is compared; ``exact_line`` and ``json_equals`` with
    nothing to compare are refused before the command runs; the default mode stays the exit-code-only check."""
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.tools.verify import _verify_and_record, verify_command_argument_error

    ctx, work = _ctx(tmp_path)
    prints = [sys.executable, "-c", "open('ran', 'w'); print('finding')"]

    def run(check, **mode):
        return _verify_and_record(ctx, contract_kind="explicit_command", check=check, **mode)

    for mode in ({"expected_match": "exact_line"}, {"expected_match": "json_equals"},
                 {"expected_match": "json_equals", "expected": "not json"}):
        assert "TOOL_ARG_ERROR" in run(prints, **mode)
        assert verify_command_argument_error(ctx, {"contract_kind": "explicit_command", "check": prints, **mode})
    assert not (work / "ran").exists() and read_verification_receipts(ctx.drive_root, ctx.task_id) == []
    assert "FAIL: exit=0 expected no output (exact" in run(prints, expected_match="exact")
    assert "recorded: exit=0 (matched='' (exact))" in run([sys.executable, "-c", ""], expected_match="exact")
    assert "recorded: exit=0 (no output comparison)" in run(prints)
    assert "recorded: exit=0 (matched=" in run([sys.executable, "-c", "print('{}')"], expected="{}", expected_match="json_equals")
    assert [(row["status"], row["matched"]) for row in read_verification_receipts(ctx.drive_root, ctx.task_id)] == [
        ("fail", False), ("pass", True), ("pass", None), ("pass", True)]
    # A kind that runs nothing has nothing to compare: a filled-in mode is no reason to refuse it.
    assert verify_command_argument_error(ctx, {"contract_kind": "artifact_observation", "expected_match": "exact_line"}) == ""


def test_verify_surfaces_missing_artifacts_in_live_reply_and_keeps_neutral_pass_format(tmp_path):
    from ouroboros.outcomes import read_verification_receipts
    from ouroboros.tools.verify import _verify_and_record

    ctx, work = _ctx(tmp_path)
    (work / "present.txt").write_text("ok", encoding="utf-8")
    reply = _verify_and_record(
        ctx,
        contract_kind="explicit_command",
        check=[sys.executable, "-c", "print('hello')"],
        artifact_paths=["present.txt", "vanished.bin"],
    )
    assert "verify_and_record [explicit_command] recorded: exit=0 (no output comparison)" in reply
    assert "PASS" not in reply and "Host-attested" not in reply
    assert "absent after check: vanished.bin" in reply
    assert reply.split("\n\n", 1)[0].endswith(". Receipt recorded.")
    [receipt] = read_verification_receipts(ctx.drive_root, ctx.task_id)
    assert receipt["status"] == "pass" and receipt["artifacts_missing_after"] == ["vanished.bin"]

    # Loud FAIL stays loud on failure.
    fail_reply = _verify_and_record(
        ctx,
        contract_kind="explicit_command",
        check=[sys.executable, "-c", "import sys; sys.exit(2)"],
    )
    assert "FAIL: exit=2" in fail_reply and ". Receipt recorded." in fail_reply
