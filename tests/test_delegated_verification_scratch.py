"""A delegated session that changes and checks code has a lawful place for each kind of write.

Work product stays in the private copy; disposable process state goes outside every Git
working tree, where safe_test's own guard accepts it; named evidence goes to the copy's
``.review-evidence/``, which the host retains whole and keeps out of the product patch (#2070)
before the copy's checkout is released (once the capture is saved). Links and other entries
retention cannot copy are recorded gaps; they never hold the copy. Read-only access is unchanged.
"""
from __future__ import annotations

import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys

import pytest

from ouroboros import delegate_custody as custody
from ouroboros.delegate_start_instructions import (
    ACCESS_INSTRUCTIONS,
    UNOWNED_SCRATCH,
    UNPROVEN_BOUNDARY_INSTRUCTION,
    execution_binding_text,
    scratch_fact,
)
from ouroboros.subagent_worktrees import find_execution_snapshot, provision_execution_snapshot
from ouroboros.workspace_patch_rules import NAMED_EVIDENCE_EXCLUSION
from tests.test_delegated_run_isolation import _git, _isolated_entry, _nanny_ctx, _seed_target

REPO = pathlib.Path(__file__).resolve().parents[1]
_LAUNCHER = [sys.executable, "-I", "-S", str(REPO / "scripts" / "safe_test.py")]


def test_readonly_has_no_write_place_and_writable_lines_name_one_outside_place():
    assert "Make no edits or writes" in ACCESS_INSTRUCTIONS["readonly"]
    assert "Read-only commands are allowed when the effective tools provide them" in ACCESS_INSTRUCTIONS["readonly"]
    assert "Git" not in ACCESS_INSTRUCTIONS["readonly"]  # a read-only session gains no write place
    write = ACCESS_INSTRUCTIONS["workspace_write"]
    assert "must not write outside this root" not in write
    assert "outside it write only disposable process state outside every Git working tree" in write
    assert "never another project or the operator's files" in write
    assert "stay inside this root" not in UNPROVEN_BOUNDARY_INSTRUCTION
    assert "disposable process state outside every Git working tree" in UNPROVEN_BOUNDARY_INSTRUCTION
    # The durable shared download cache is not disposable state: it is allowed by exact host naming only.
    for rule in (write, UNPROVEN_BOUNDARY_INSTRUCTION, execution_binding_text("/copy", "/authority")):
        assert "the shared download cache your host names" in rule
    assert "beyond the paths your host names" in UNPROVEN_BOUNDARY_INSTRUCTION


def test_a_payload_copy_is_told_it_has_no_evidence_folder():
    text = execution_binding_text("/snaps/dlgp_t_x", "/data/skills/external/alpha", evidence_root="")
    assert ".review-evidence" not in text and "safe_test" not in text
    assert "every file you leave in it becomes part of what is captured" in text
    assert "no evidence folder is retained for this run" in text and scratch_fact() in text


@pytest.mark.parametrize("investigation", [False, True])
def test_blocked_checks_return_to_the_integrator_without_widening_access(investigation):
    from ouroboros.delegate_start_instructions import access_instruction

    readonly = access_instruction("readonly", investigation=investigation)
    assert readonly == ACCESS_INSTRUCTIONS["readonly"]
    for access in ("workspace_write", "full"):
        text = access_instruction(access, investigation=investigation)
        assert text.startswith(ACCESS_INSTRUCTIONS[access])
        assert "report it as unverified" in text and "do not widen access or weaken the check" in text
        assert "under its own authority" in text
        assert ("PURPOSE: this is an evidence-only investigation" in text) is investigation


def test_a_folder_investigation_copy_keeps_its_evidence_channel_and_a_folder_product_none():
    """A non-Git copy is captured whole. An evidence-only investigation's copy IS its retained evidence, so its
    binding never denies it; the PURPOSE line names no folder of its own, since each copy's binding says what comes
    back: a copy of a Project's prepared folder also names which files become results (``FOLDER_RESULTS``). A folder
    product's copy still retains none."""
    from ouroboros.delegate_start_instructions import (
        FOLDER_RESULTS,
        INVESTIGATION_INSTRUCTION,
        directory_copy_binding_instruction,
    )

    investigation = directory_copy_binding_instruction("/authority", investigation=True)
    assert "no evidence folder" not in investigation and "every file you leave in it" not in investigation
    assert f"outside this copy goes outside every Git working tree ({scratch_fact()})" in investigation
    assert FOLDER_RESULTS not in investigation
    assert FOLDER_RESULTS in directory_copy_binding_instruction("/authority", investigation=True, results=True)
    assert ".review-evidence" not in INVESTIGATION_INSTRUCTION and "binding names where" in INVESTIGATION_INSTRUCTION
    product = directory_copy_binding_instruction("/authority")
    assert "no evidence folder is retained for this run" in product and "safe_test" not in product


def test_the_named_scratch_parent_is_the_one_safe_test_accepts_and_an_in_git_parent_is_named(
        tmp_path, monkeypatch):
    """The fact and the guard share one predicate: what the binding names, the launcher accepts,
    and the parent it refuses is named as refused instead of offered. Only the body's launcher
    fact names safe_test; any other project hears the same place without a command it lacks."""
    from ouroboros import test_environment

    plain = tmp_path / "plain"
    plain.mkdir()
    chosen = tmp_path / "chosen"
    chosen.mkdir()
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: plain)
    monkeypatch.setattr(test_environment, "bulky_temp_parent", lambda **_: chosen)
    # The fact names the parent the launcher's unselected root starts from, not the former one.
    assert scratch_fact(launcher=True) == f"safe_test's default temp parent on this host is {chosen}"
    assert scratch_fact().startswith(f"{chosen} is only a possible shared parent")
    assert scratch_fact().endswith(UNOWNED_SCRATCH) and "for example" not in scratch_fact()
    probe = [sys.executable, "-c", "print('ran')"]
    accepted = subprocess.run(_LAUNCHER + ["--temp-parent", str(plain), "--evidence-dir", str(tmp_path / "evidence-ok"),
                                           "--"] + probe, cwd=REPO, text=True, capture_output=True, timeout=120)
    assert accepted.returncode == 0 and "ran" in accepted.stdout, accepted.stderr

    checkout = tmp_path / "checkout"
    subprocess.run(["git", "init", str(checkout)], check=True, capture_output=True)
    nested = checkout / "tmp"
    nested.mkdir()
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: nested)
    monkeypatch.setattr(test_environment, "bulky_temp_parent", lambda **_: nested)
    fact, generic = scratch_fact(launcher=True), scratch_fact()
    assert f"inside the Git working tree {checkout.resolve()}" in fact and "--temp-parent" in fact
    assert (f"{nested} is inside the Git working tree {checkout.resolve()}: choose a place outside every "
            "Git working tree") in generic and "safe_test" not in generic
    assert generic.endswith(UNOWNED_SCRATCH) and UNOWNED_SCRATCH not in fact
    refused = subprocess.run(_LAUNCHER + ["--temp-parent", str(nested), "--evidence-dir", str(tmp_path / "evidence-no"),
                                          "--"] + probe, cwd=REPO, text=True, capture_output=True, timeout=120)
    assert refused.returncode == 2 and "must not be inside a Git working tree" in refused.stderr
    assert "ran" not in refused.stdout and list(nested.iterdir()) == []
    assert not (tmp_path / "evidence-no").exists()  # refused before anything was written


def test_scratch_fact_names_the_fallback_parent_when_the_bulky_one_is_inside_git(tmp_path, monkeypatch):
    from ouroboros import test_environment

    plain = tmp_path / "plain"
    plain.mkdir()
    checkout = tmp_path / "checkout"
    subprocess.run(["git", "init", str(checkout)], check=True, capture_output=True)
    nested = checkout / "tmp"
    nested.mkdir()
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: plain)
    monkeypatch.setattr(test_environment, "bulky_temp_parent", lambda **_: nested)
    assert scratch_fact(launcher=True) == f"safe_test's default temp parent on this host is {plain}"
    assert scratch_fact().startswith(f"{plain} is only a possible shared parent")
    assert scratch_fact().endswith(UNOWNED_SCRATCH) and "for example" not in scratch_fact()


@pytest.mark.parametrize("place", ["remote", "unknown"])
def test_a_place_the_host_only_names_is_never_offered_as_the_runs_own(monkeypatch, place):
    """Another task's files may already sit in a temp parent the host names, on a remote engine's host or where it
    cannot tell which (this computer's own parent is judged above): the session hears how to make a folder of its own
    there. A scratch the host made is the run's own and the body's launcher makes its own folder, so neither is told
    that."""
    from ouroboros import test_environment

    def unknown(**_kwargs):
        raise OSError("no temp parent here")

    if place == "unknown":
        monkeypatch.setattr(test_environment, "bulky_temp_parent", unknown)
    remote = place == "remote"
    assert scratch_fact(remote=remote).endswith(UNOWNED_SCRATCH)
    assert UNOWNED_SCRATCH not in scratch_fact(launcher=True, remote=remote)
    assert UNOWNED_SCRATCH not in scratch_fact(granted="/made/for/it/w", remote=remote)


def test_safe_test_writes_named_evidence_into_a_checkout_while_scratch_stays_outside(tmp_path):
    """The evidence destination may sit inside a Git copy; only the disposable root may not."""
    copy = tmp_path / "copy"
    subprocess.run(["git", "init", str(copy)], check=True, capture_output=True)
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    evidence = copy / ".review-evidence"
    result = subprocess.run(_LAUNCHER + ["--temp-parent", str(scratch), "--evidence-dir", str(evidence), "--",
                                         sys.executable, "-c", "print('checked')"],
                            cwd=REPO, text=True, capture_output=True, timeout=120)
    assert result.returncode == 0, result.stderr
    [run] = list(evidence.iterdir())
    record = json.loads((run / "result.json").read_text(encoding="utf-8"))
    assert record["returncode"] == 0 and (run / "OUROBOROS_TEST_EVIDENCE_RUN.txt").is_file()
    assert pathlib.Path(record["scratch"]).parent == scratch.resolve()  # the disposable root stayed outside Git
    final = result.stderr.splitlines()[-1].split(" ", 1)
    assert final[0] in ("SAFE_TEST_RELEASED", "SAFE_TEST_RETAINED") and pathlib.Path(final[1]).parent == scratch.resolve()


def _snapshot(tmp_path, monkeypatch, *, tracked_evidence=False, baseline_link=""):
    target = _seed_target(tmp_path)
    if tracked_evidence:
        (target / ".review-evidence").mkdir()
        (target / ".review-evidence" / "keep.txt").write_text("the project's own file\n", encoding="utf-8")
        if baseline_link:
            _symlink_or_skip(target / ".review-evidence" / "project-link", "../tracked.txt")
            if baseline_link == "root":
                shutil.rmtree(target / ".review-evidence")
                _symlink_or_skip(target / ".review-evidence", "project-logs", directory=True)
                (target / "project-logs").mkdir()
                (target / "project-logs" / "not-evidence.txt").write_text("product\n", encoding="utf-8")
        _git(target, "add", ".review-evidence")
        if baseline_link == "root":
            _git(target, "add", "project-logs")
        _git(target, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", "tracked evidence")
    ctx = _nanny_ctx(tmp_path, target, monkeypatch)
    handle = provision_execution_snapshot(target_root=target, task_id="t-nanny", snapshot_id="snapE")
    custody._CUSTODY.clear()
    return target, ctx, handle, pathlib.Path(handle.path)


def _write_evidence(copy):
    run = copy / ".review-evidence" / "run-1"
    run.mkdir(parents=True)
    # Retention preserves bytes: exercise both LF and CRLF on every host.
    expected = {".review-evidence/run-1/result.json": b'{"returncode": 0}\n',
                ".review-evidence/notes.txt": b"checked with the fixture\r\n"}
    for name, payload in expected.items():
        (copy / name).write_bytes(payload)
    return expected


def _retained(block):
    root = pathlib.Path(block["named_evidence"]["evidence_dir"]) / "files"
    return {path.relative_to(root).as_posix(): path.read_bytes() for path in sorted(root.rglob("*")) if path.is_file()}


@pytest.mark.parametrize("decision", ["apply", "reject"])
def test_candidate_evidence_is_retained_out_of_the_patch_before_either_disposition(tmp_path, monkeypatch, decision):
    from ouroboros.tools.delegate import _capture_terminal_patch
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch

    target, ctx, handle, copy = _snapshot(tmp_path, monkeypatch)
    expected = _write_evidence(copy)
    (copy / "feature.py").write_text("VALUE = 1\n", encoding="utf-8")
    entry = _isolated_entry(ctx, target, handle)
    try:
        capture = _capture_terminal_patch(ctx, entry)
        assert capture["status"] == "ready_with_changes", capture
        manifest = json.loads(pathlib.Path(capture["manifest_artifact"]).read_text(encoding="utf-8"))
        assert {row["path"]: row["reason"] for row in manifest["untracked_excluded"]
                if row["path"] in expected} == dict.fromkeys(expected, NAMED_EVIDENCE_EXCLUSION)
        patch = pathlib.Path(capture["patch_artifact"]).read_text(encoding="utf-8")
        assert "feature.py" in patch and ".review-evidence" not in patch
        assert capture["named_evidence"]["status"] == "retained" and _retained(capture) == expected
        assert not entry.patch_disposed  # a candidate's retention never decides for its owner
        out = _integrate_delegated_patch(ctx, "run-1", decision, "checked")
        assert ("✅ Integrated" if decision == "apply" else "🚫 Rejected") in out, out
        assert "named evidence folder are evidence, not part of this patch" in out
        assert "EXCLUDED from this patch" not in out  # evidence is no lost deliverable
        assert (target / "feature.py").exists() is (decision == "apply")
        assert not (target / ".review-evidence").exists()  # never applied
        assert not copy.exists() and find_execution_snapshot("snapE") is None
        assert _retained(capture) == expected  # survives the released copy
    finally:
        custody._CUSTODY.clear()


def test_check_output_stays_out_only_as_new_files_git_ignores_and_evidence_has_no_filter(tmp_path, monkeypatch):
    """#2642: a root-started copy was told a top-level .venv and any node_modules are never captured, a
    name rule the result-commit capture does not have. Generated build/dependency output is not automatically
    excluded, Git ignore rules keep new untracked files out and tracking overrides them: an environment or
    dependency install the project does not ignore rides the patch and is applied with it, a new file in an
    ignored build folder stays out,
    and an edit to a file the project tracks under a file-pattern rule (``*.local``) is captured and applied.
    Named evidence consults no ignore rule and no file kind: a report, an intended binary and a cache Git
    ignores are kept byte for byte (any size:
    ``test_full_suite_sized_evidence_is_retained_whole_by_streaming``; a link is a recorded gap:
    ``test_unretainable_links_are_recorded_and_never_hold_the_copy``). Each binding says exactly this."""
    from ouroboros.delegate_start_instructions import (
        CHECK_BYPRODUCTS,
        access_instruction,
        directory_copy_binding_instruction,
    )
    from ouroboros.tools.delegate import _capture_terminal_patch
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch
    from ouroboros.workspace_preflight import SNAPSHOT_ENVIRONMENT_NOTE, session_environment_facts

    target = _seed_target(tmp_path)
    (target / ".gitignore").write_text(".build/\n*.local\n", encoding="utf-8")  # one build folder, one file pattern
    (target / "settings.local").write_bytes(b"tracked under an ignore rule\n")
    _git(target, "add", ".gitignore")
    _git(target, "add", "-f", "settings.local")
    _git(target, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", "ignore .build and *.local")
    ctx = _nanny_ctx(tmp_path, target, monkeypatch)
    handle = provision_execution_snapshot(target_root=target, task_id="t-nanny", snapshot_id="snapB")
    custody._CUSTODY.clear()
    copy = pathlib.Path(handle.path)
    carried = (".venv/lib/site.py", "node_modules/dep/index.js", "pkg/node_modules/dep/index.js")
    for rel in (*carried, ".build/debug/app.o"):
        (copy / rel).parent.mkdir(parents=True, exist_ok=True)
        (copy / rel).write_bytes(b"generated by a check\n")
    (copy / "settings.local").write_bytes(b"rewritten by a check\n")
    expected = {".review-evidence/report.md": b"what was checked\n",
                ".review-evidence/intended.bin": bytes(range(256)) * 64,  # an intended binary, NUL bytes included
                ".review-evidence/tools/.build/cache.bin": b"\x00cache Git ignores\n"}
    for rel, payload in expected.items():
        (copy / rel).parent.mkdir(parents=True, exist_ok=True)
        (copy / rel).write_bytes(payload)
    (copy / "feature.py").write_text("VALUE = 1\n", encoding="utf-8")

    def ignored(rel, *flags):
        return _git(copy, "check-ignore", "-q", *flags, rel, check=False).returncode == 0

    assert ignored(".build/debug/app.o") and ignored(".review-evidence/tools/.build/cache.bin")
    assert not ignored("settings.local") and ignored("settings.local", "--no-index")  # matched, yet tracked
    entry = _isolated_entry(ctx, target, handle)
    try:
        capture = _capture_terminal_patch(ctx, entry)
        assert capture["status"] == "ready_with_changes", capture
        patch = pathlib.Path(capture["patch_artifact"]).read_text(encoding="utf-8")
        assert all(f"b/{rel}" in patch for rel in (*carried, "settings.local", "feature.py")), patch
        assert ".build/debug/app.o" not in patch and ".review-evidence" not in patch
        named = capture["named_evidence"]
        assert named["status"] == "retained" and named["gaps"] == [] and _retained(capture) == expected
        out = _integrate_delegated_patch(ctx, "run-1", "apply", "checked")
        assert "✅ Integrated" in out, out
        assert all((target / rel).read_bytes() == b"generated by a check\n" for rel in carried)  # applied as product
        assert (target / "settings.local").read_bytes() == b"rewritten by a check\n"
        assert not (target / ".build").exists() and not (target / ".review-evidence").exists()
        assert not copy.exists() and _retained(capture) == expected  # kept beyond the released copy
    finally:
        custody._CUSTODY.clear()
    # What each session hears is that behaviour, rendered by the functions its start path calls.
    copy_binding = execution_binding_text(str(copy), str(target))
    for text in (copy_binding, access_instruction("full", investigation=True) + copy_binding):
        assert CHECK_BYPRODUCTS in text and "in new files Git ignores here (tracking overrides ignore rules)" in text
        assert "bytes retained" in text and "address, byte size and hash" in text
        assert "link or special entry is recorded as a gap" in text
    assert "receipt names its byte size" in access_instruction("workspace_write", investigation=True)
    facts = session_environment_facts(target, data_root=tmp_path / "data")
    assert SNAPSHOT_ENVIRONMENT_NOTE in facts
    assert "generated build/dependency output is not automatically excluded from the capture; Git ignore rules " \
           "keep new untracked files out, and tracking overrides them" in facts
    assert f"keep {CHECK_BYPRODUCTS} out of it" in directory_copy_binding_instruction(str(target), investigation=True)
    for product in (directory_copy_binding_instruction(str(target)),  # a folder product, then a skill payload
                    execution_binding_text("/snaps/dlgp_t_x", "/skills/alpha", evidence_root="")):
        assert f"keep test scratch, {CHECK_BYPRODUCTS} and evidence outside it" in product


@pytest.mark.parametrize(("decision", "ending"), [("apply", "copy_gone"), ("reject", "retained_later")])
def test_unretained_evidence_of_a_kept_copy_withholds_the_disposition(tmp_path, monkeypatch, decision, ending):
    """A copy that stays (a Git repository inside it cannot be saved in the result) whose named evidence
    failed to retain is the last copy of that evidence: apply and reject refuse, record nothing and apply
    nothing. Once retention works the same call disposes; a copy that is already gone holds nothing."""
    import errno

    from ouroboros import delegate_named_evidence as named
    from ouroboros.tools.delegate import _capture_terminal_patch
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch

    target, ctx, handle, copy = _snapshot(tmp_path, monkeypatch)
    expected = _write_evidence(copy)
    (copy / "feature.py").write_text("VALUE = 3\n", encoding="utf-8")
    (copy / "vendor" / "kept").mkdir(parents=True)
    _git(copy / "vendor" / "kept", "init", "-q")
    entry = _isolated_entry(ctx, target, handle)
    try:
        with monkeypatch.context() as busy:
            busy.setattr(named, "retain_files", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.EBUSY, "in use")))
            capture = _capture_terminal_patch(ctx, entry)
            assert capture["named_evidence"]["status"] == "capture_failed" and copy.is_dir(), capture
            out = _integrate_delegated_patch(ctx, "run-1", decision, "checked")
        assert out.startswith("⚠️ INTEGRATE_DELEGATED_EVIDENCE_UNRETAINED"), out
        assert entry.patch_disposed == "" and not (target / "feature.py").exists() and copy.is_dir()
        if ending == "copy_gone":
            shutil.rmtree(copy)  # lost outside the host: the saved failure is the last copy of nothing
        else:  # the refusal's remedy: the evidence changes (here: rewritten), so it is retained afresh
            notes = copy / ".review-evidence" / "notes.txt"
            os.utime(notes, ns=(notes.stat().st_atime_ns, notes.stat().st_mtime_ns + 1_000_000_000))
        out = _integrate_delegated_patch(ctx, "run-1", decision, "checked")
        assert ("✅ Integrated" if decision == "apply" else "🚫 Rejected") in out, out
        assert (target / "feature.py").exists() is (decision == "apply") and not copy.exists()
        if ending == "retained_later":
            assert _retained(_latest(ctx, entry)) == expected
    finally:
        custody._CUSTODY.clear()


def _saved(capture):
    return json.loads((pathlib.Path(capture["named_evidence"]["evidence_dir"]) / "summary.json").read_text(
        encoding="utf-8"))


def _latest(ctx, entry):
    from ouroboros.delegate_named_evidence import saved_named_evidence

    root = custody.custody_root(ctx)
    return {"named_evidence": saved_named_evidence(root, entry)[1]}


def _symlink_or_skip(link, target, *, directory=False):
    try:
        link.symlink_to(target, target_is_directory=directory)
    except (OSError, NotImplementedError) as exc:  # e.g. Windows without the symlink privilege
        pytest.skip(f"symlinks unavailable here: {exc}")


@pytest.mark.parametrize("decision", ["apply", "reject"])
def test_a_misshaped_evidence_root_is_a_recorded_gap_and_never_product(tmp_path, monkeypatch, decision):
    """A file where the evidence folder belongs is nothing retention can copy: a recorded gap, which
    no longer withholds the disposition or keeps the copy, and the evidence path never rides the
    product patch either (only the product change next to it applies)."""
    from ouroboros.tools.delegate import _capture_terminal_patch
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch

    target, ctx, handle, copy = _snapshot(tmp_path, monkeypatch)
    (copy / ".review-evidence").write_text("a file where the folder belongs\n", encoding="utf-8")
    (copy / "feature.py").write_text("VALUE = 2\n", encoding="utf-8")
    entry = _isolated_entry(ctx, target, handle)
    try:
        capture = _capture_terminal_patch(ctx, entry)
        gaps = [{"path": ".review-evidence", "reason": "evidence_root_not_directory"}]
        assert capture["named_evidence"]["status"] == "retained" and capture["named_evidence"]["gaps"] == gaps
        assert capture["checkout_released"] is True and not copy.exists()
        patch = pathlib.Path(capture["patch_artifact"]).read_text(encoding="utf-8")
        assert "feature.py" in patch and ".review-evidence" not in patch
        out = _integrate_delegated_patch(ctx, "run-1", decision, "checked")
        assert ("✅ Integrated" if decision == "apply" else "🚫 Rejected") in out, out
        assert "INTEGRATE_DELEGATED_EVIDENCE_UNRETAINED" not in out
        assert (target / "feature.py").exists() is (decision == "apply")
        assert not (target / ".review-evidence").exists() and find_execution_snapshot("snapE") is None
        assert _saved(capture) == capture["named_evidence"]
    finally:
        custody._CUSTODY.clear()


@pytest.mark.parametrize("linked", ["entry", "folder"])
def test_unretainable_links_are_recorded_and_never_hold_the_copy(tmp_path, monkeypatch, linked):
    """Retention never follows a link, so a link is a recorded gap; it no longer keeps the copy or
    withholds the disposition. Files retained beside it stay listed, readable and byte-exact (never
    the link's target), and neither the link nor its target reaches the target tree."""
    from ouroboros.tools.delegate import _capture_terminal_patch
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch

    target, ctx, handle, copy = _snapshot(tmp_path, monkeypatch)
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "elsewhere.log").write_text("not this copy's\n", encoding="utf-8")
    if linked == "folder":
        _symlink_or_skip(copy / ".review-evidence", outside, directory=True)
        expected, gap = {}, ".review-evidence"
    else:
        expected, gap = _write_evidence(copy), ".review-evidence/link.log"
        _symlink_or_skip(copy / gap, outside / "elsewhere.log")
    (copy / "feature.py").write_text("VALUE = 6\n", encoding="utf-8")
    entry = _isolated_entry(ctx, target, handle)
    try:
        capture = _capture_terminal_patch(ctx, entry)
        assert capture["named_evidence"]["status"] == "retained", capture
        assert capture["named_evidence"]["gaps"] == [{"path": gap, "reason": "evidence_symlink"}]
        assert _retained(capture) == expected and capture["checkout_released"] is True and not copy.exists()
        assert ".review-evidence" not in pathlib.Path(capture["patch_artifact"]).read_text(encoding="utf-8")
        out = _integrate_delegated_patch(ctx, "run-1", "apply", "checked")
        assert "✅ Integrated" in out and "INTEGRATE_DELEGATED_EVIDENCE_UNRETAINED" not in out, out
        assert (target / "feature.py").exists() and not os.path.lexists(target / ".review-evidence")
        assert _saved(capture) == capture["named_evidence"] and _retained(capture) == expected
        assert (outside / "elsewhere.log").read_text(encoding="utf-8") == "not this copy's\n"
    finally:
        custody._CUSTODY.clear()


def test_full_suite_sized_evidence_is_retained_whole_by_streaming(tmp_path, monkeypatch):
    """Named evidence is retained whole (no size bound anywhere now): past the 64 MiB investigations
    were once bounded by, byte-exact and copied as a stream, so a full verification run never refuses
    its disposition for size, no file is read into memory or into any answer, and none of it is
    hashed into the target's object database (it stays out of the result commit)."""
    import hashlib
    import stat
    import tracemalloc

    from ouroboros.tools.delegate import _capture_terminal_patch
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch

    target, ctx, handle, copy = _snapshot(tmp_path, monkeypatch)
    big = copy / ".review-evidence" / "run-1" / "results.jsonl"
    big.parent.mkdir(parents=True)
    chunk, digest = (b"x" * 1023 + b"\n") * 1024, hashlib.sha256()  # one MiB of result lines
    with big.open("wb") as stream:
        for _ in range(64 + 1):
            stream.write(chunk)
            digest.update(chunk)
    size, mode = big.stat().st_size, stat.S_IMODE(big.stat().st_mode)  # the mode it has: 0o666 on Windows
    assert size > 64 * 1024 * 1024
    big_blob = _git(target, "hash-object", str(big)).stdout.strip()  # computed, never written
    entry = _isolated_entry(ctx, target, handle)
    try:
        tracemalloc.start()
        try:
            capture = _capture_terminal_patch(ctx, entry)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        named = capture["named_evidence"]
        assert named["status"] == "retained" and named["gaps"] == [], named
        assert named["files"] == [{"path": ".review-evidence/run-1/results.jsonl", "size": size,
                                   "sha256": digest.hexdigest(), "mode": mode}]
        assert peak < 16 * 1024 * 1024, peak  # streamed: the file never sat in memory whole
        assert _git(target, "cat-file", "-e", f"{big_blob}^{{blob}}", check=False).returncode != 0
        out = _integrate_delegated_patch(ctx, "run-1", "reject", "checked")
        assert "🚫 Rejected" in out and not copy.exists() and len(out) < 4096, out[:400]
        kept = pathlib.Path(named["evidence_dir"]) / "files" / ".review-evidence" / "run-1" / "results.jsonl"
        assert kept.stat().st_size == size
    finally:
        custody._CUSTODY.clear()


@pytest.mark.parametrize("recorded", ["staged", "committed"])
def test_new_evidence_staged_or_committed_in_the_copy_never_reaches_the_target(tmp_path, monkeypatch, recorded):
    """``git add -A``, or a local commit (disclosed as head_moved), makes new evidence tracked in the copy
    but never in the recorded baseline: it stays out of the result commit and the patch and is retained
    beside it, while the product change next to it applies."""
    from ouroboros.tools.delegate import _capture_terminal_patch
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch

    target, ctx, handle, copy = _snapshot(tmp_path, monkeypatch)
    expected = _write_evidence(copy)
    (copy / "feature.py").write_text("VALUE = 5\n", encoding="utf-8")
    _git(copy, "add", "-A")
    if recorded == "committed":
        _git(copy, "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-m", "local")
    entry = _isolated_entry(ctx, target, handle)
    try:
        capture = _capture_terminal_patch(ctx, entry)
        assert capture["status"] == "ready_with_changes", capture
        manifest = json.loads(pathlib.Path(capture["manifest_artifact"]).read_text(encoding="utf-8"))
        assert {row["path"]: row["reason"] for row in manifest["untracked_excluded"]
                if row["path"] in expected} == dict.fromkeys(expected, NAMED_EVIDENCE_EXCLUSION)
        included = manifest["tracked_changed"] + manifest["untracked_included"]
        assert "feature.py" in manifest["untracked_included"] and not set(expected) & set(included)
        patch = pathlib.Path(capture["patch_artifact"]).read_text(encoding="utf-8")
        assert "feature.py" in patch and ".review-evidence" not in patch
        assert ("head_moved" in capture) is (recorded == "committed")
        assert capture["named_evidence"]["status"] == "retained" and _retained(capture) == expected
        out = _integrate_delegated_patch(ctx, "run-1", "apply", "checked")
        assert "✅ Integrated" in out and "named evidence folder are evidence, not part of this patch" in out, out
        assert (target / "feature.py").read_text(encoding="utf-8") == "VALUE = 5\n"
        assert not (target / ".review-evidence").exists()
        assert ".review-evidence" not in _git(target, "status", "--porcelain", "--untracked-files=all").stdout
    finally:
        custody._CUSTODY.clear()


def test_a_verification_only_run_releases_after_its_evidence_is_retained(tmp_path, monkeypatch):
    """Evidence is not a product change, but a run that retained evidence did something: its empty
    product result does not close itself; the checkout goes at capture and the owner decides."""
    from ouroboros.tools.delegate import _capture_terminal_patch
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch

    target, ctx, handle, copy = _snapshot(tmp_path, monkeypatch)
    expected = _write_evidence(copy)
    entry = _isolated_entry(ctx, target, handle)
    try:
        capture = _capture_terminal_patch(ctx, entry)
        assert capture["status"] == "ready_no_changes", capture  # evidence is not a product change
        assert "disposition" not in capture and not entry.patch_disposed  # retained files: no self-close
        assert capture["checkout_released"] is True and not copy.exists()
        out = _integrate_delegated_patch(ctx, "run-1", "apply", "")
        assert "no captured file changes" in out and "its private copy is released" in out, out
        assert entry.patch_disposed == "applied" and _retained(capture) == expected
    finally:
        custody._CUSTODY.clear()


@pytest.mark.parametrize("staged", [False, True])
def test_tracked_files_under_the_evidence_folder_stay_in_the_product_patch(tmp_path, monkeypatch, staged):
    """A path the recorded baseline holds there is the project's own file: edited, staged or not, it
    stays work product and applies; only a file new since that baseline is evidence."""
    from ouroboros.tools.delegate import _capture_terminal_patch
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch

    target, ctx, handle, copy = _snapshot(tmp_path, monkeypatch, tracked_evidence=True)
    (copy / ".review-evidence" / "keep.txt").write_text("the project's own file, edited\n", encoding="utf-8")
    (copy / ".review-evidence" / "new.log").write_bytes(b"session log\r\n")
    if staged:
        _git(copy, "add", "-A")
    entry = _isolated_entry(ctx, target, handle)
    try:
        capture = _capture_terminal_patch(ctx, entry)
        manifest = json.loads(pathlib.Path(capture["manifest_artifact"]).read_text(encoding="utf-8"))
        assert ".review-evidence/keep.txt" in manifest["tracked_changed"]
        assert ".review-evidence/new.log" not in manifest["tracked_changed"]
        excluded = {"path": ".review-evidence/new.log", "reason": NAMED_EVIDENCE_EXCLUSION}
        assert excluded in manifest["untracked_excluded"]  # staged or not: held out of the result commit
        patch = pathlib.Path(capture["patch_artifact"]).read_text(encoding="utf-8")
        assert "edited" in patch and "session log" not in patch
        assert _retained(capture) == {".review-evidence/new.log": b"session log\r\n"}
        out = _integrate_delegated_patch(ctx, "run-1", "apply", "checked")
        assert "✅ Integrated" in out, out
        assert (target / ".review-evidence" / "keep.txt").read_text(encoding="utf-8") == "the project's own file, edited\n"
        assert not (target / ".review-evidence" / "new.log").exists()
    finally:
        custody._CUSTODY.clear()


@pytest.mark.parametrize("decision", ["apply", "reject"])
@pytest.mark.parametrize("baseline_link", ["entry", "root"])
def test_baseline_evidence_symlinks_are_product_and_do_not_block_unrelated_work(
        tmp_path, monkeypatch, decision, baseline_link):
    from ouroboros.tools.delegate import _capture_terminal_patch
    from ouroboros.tools.subagent_integration import _integrate_delegated_patch

    target, ctx, handle, copy = _snapshot(tmp_path, monkeypatch, tracked_evidence=True, baseline_link=baseline_link)
    (copy / "feature.py").write_text("VALUE = 7\n", encoding="utf-8")
    expected = {}
    if baseline_link == "entry":
        (copy / ".review-evidence" / "check.log").write_bytes(b"new evidence\r\n")
        expected[".review-evidence/check.log"] = b"new evidence\r\n"
        # An edited baseline symlink is still product; retention never reads either target.
        link = copy / ".review-evidence" / "project-link"
        link.unlink()
        _symlink_or_skip(link, "../feature.py")
    entry = _isolated_entry(ctx, target, handle)
    try:
        capture = _capture_terminal_patch(ctx, entry)
        assert capture["status"] == "ready_with_changes", capture
        assert capture["named_evidence"]["status"] == "retained", capture
        assert capture["named_evidence"]["gaps"] == [] and _retained(capture) == expected
        patch = pathlib.Path(capture["patch_artifact"]).read_text(encoding="utf-8")
        assert "feature.py" in patch
        if baseline_link == "entry":
            assert "project-link" in patch and "check.log" not in patch
        out = _integrate_delegated_patch(ctx, "run-1", decision, "checked")
        assert ("✅ Integrated" if decision == "apply" else "🚫 Rejected") in out, out
        assert (target / "feature.py").exists() is (decision == "apply")
        assert not copy.exists() and _retained(capture) == expected
        link = target / ".review-evidence" if baseline_link == "root" else target / ".review-evidence/project-link"
        # With core.symlinks=false (Git for Windows' default on hosted runners) Git writes an
        # applied link edit as a plain file holding its target; the edit is still product.
        plain = (decision == "apply" and baseline_link == "entry" and _git(
            target, "config", "--type=bool", "--get", "core.symlinks", check=False).stdout.strip() == "false")
        assert link.is_symlink() is not plain
        if baseline_link == "entry":
            text = link.read_text(encoding="utf-8") if plain else link.readlink().as_posix()
            assert text == ("../feature.py" if decision == "apply" else "../tracked.txt")
    finally:
        custody._CUSTODY.clear()


def test_a_baseline_root_link_is_never_walked_for_evidence_or_its_witness(tmp_path, monkeypatch):
    from ouroboros import delegate_named_evidence as named

    area, outside = tmp_path / "area", tmp_path / "outside"
    area.mkdir()
    outside.mkdir()
    _symlink_or_skip(area / ".review-evidence", outside, directory=True)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("an evidence root symlink must not be walked")

    monkeypatch.setattr(named.os, "walk", forbidden)
    gaps = []
    assert named.named_evidence_witness(area)
    assert named.retain_named_evidence(area, tmp_path / "kept", gaps, product_paths={".review-evidence"}) == []
    assert gaps == [] and not (tmp_path / "kept").exists()
    # The same root, not the baseline's: a recorded gap, still never walked.
    assert named.retain_named_evidence(area, tmp_path / "kept", gaps) == []
    assert gaps == [{"path": ".review-evidence", "reason": "evidence_symlink"}] and not (tmp_path / "kept").exists()


class _OwnReparsePoint:
    """A junction's own lstat on Windows: a folder carrying FILE_ATTRIBUTE_REPARSE_POINT and its name-surrogate tag,
    whose own times do not move when its target's contents change."""
    st_file_attributes = stat.FILE_ATTRIBUTE_DIRECTORY | stat.FILE_ATTRIBUTE_REPARSE_POINT
    st_reparse_tag = 0xA0000003  # IO_REPARSE_TAG_MOUNT_POINT, which ``stat`` names on Windows only

    def __init__(self, own):
        self._own = own

    def __getattr__(self, name):
        return getattr(self._own, name)


class _Junctions:
    """Junctions made and taken away as on Windows, where they are real ones. Elsewhere a junction is a folder
    holding its target's tree, which ``os.walk`` lists and enters and ``shutil.copytree`` copies as they do a
    junction; its own lstat (pathlib's too) is a reparse point's, frozen at creation, and ``os.readlink`` names its
    target. Both go by the folder's identity, never its path: a folder made again in its place is an ordinary one."""

    def __init__(self, monkeypatch):
        self.made = {}  # (st_dev, st_ino): (its own lstat, its target)
        if os.name == "nt":
            return
        real, real_path, real_readlink = os.lstat, pathlib.Path.lstat, os.readlink

        def own(info):
            return self.made.get((info.st_dev, info.st_ino), (info,))[0]

        def readlink(path, **kwargs):
            info = None if kwargs else real(path)
            made = info and self.made.get((info.st_dev, info.st_ino))
            return made[1] if made else real_readlink(path, **kwargs)

        monkeypatch.setattr(os, "lstat", lambda path, **kwargs: own(real(path, **kwargs)))
        monkeypatch.setattr(pathlib.Path, "lstat", lambda path: own(real_path(path)))
        monkeypatch.setattr(os, "readlink", readlink)

    def make(self, target, link):
        """The junction at ``link`` showing ``target``; returns the folder where the target's contents change."""
        if os.name == "nt":
            import _winapi

            _winapi.CreateJunction(str(target), str(link))
            return pathlib.Path(target)
        shutil.copytree(target, link)
        info = os.stat(link, follow_symlinks=False)
        self.made[info.st_dev, info.st_ino] = (_OwnReparsePoint(info), str(target))
        return pathlib.Path(link)

    def drop(self, link):
        """The junction gone, as a checkout's release takes it; its target stays."""
        if os.name == "nt":
            os.rmdir(link)
            return
        info = os.stat(link, follow_symlinks=False)
        del self.made[info.st_dev, info.st_ino]
        shutil.rmtree(link)


def _junction(monkeypatch, target, link):
    """A junction at ``link`` showing ``target`` (``_Junctions``); returns where the target's contents change."""
    return _Junctions(monkeypatch).make(target, link)


def _listed(monkeypatch):
    """Each folder listed by its path (``os.scandir``, which ``os.walk`` and ``shutil.copytree`` list through, and
    ``os.listdir``): a junction's target listed through it is a path at or below the junction, here and on Windows."""
    listed = []
    for name in ("scandir", "listdir"):
        def record(*args, _real=getattr(os, name)):
            if args and isinstance(args[0], (str, bytes, os.PathLike)):
                listed.append(pathlib.Path(os.path.abspath(os.fsdecode(args[0]))))
            return _real(*args)

        monkeypatch.setattr(os, name, record)
    return listed


def _through(listed, link):
    """The listings that entered ``link``."""
    return [path for path in listed if path == link or link in path.parents]


@pytest.mark.parametrize("where", ["root", "entry"])
def test_a_junction_is_a_recorded_link_never_walked_copied_or_witnessed_through(tmp_path, monkeypatch, where):
    """Windows lists a junction as a folder: ``Path.is_symlink`` and ``os.walk(followlinks=False)`` miss it on
    every Python, and ``os.path.isjunction`` exists only from 3.12. Its own name-surrogate reparse point makes it
    a link (``_linked_stat``): an ``evidence_symlink`` gap, never walked or copied, the witness blind to its target,
    while a folder beside it is still retained and a baseline's root junction stays product."""
    from ouroboros import delegate_named_evidence as named

    area, outside, kept = tmp_path / "area", tmp_path / "outside", tmp_path / "kept"
    evidence = area / ".review-evidence"
    (outside / "nested").mkdir(parents=True)
    (outside / "nested" / "marker.log").write_text("not this copy's\n", encoding="utf-8")
    if where == "root":
        area.mkdir()
        link, gap, expected = evidence, ".review-evidence", {}
    else:
        (evidence / "run-1").mkdir(parents=True)
        (evidence / "run-1" / "check.log").write_bytes(b"ran the checks\r\n")
        link, gap = evidence / "linked-dir", ".review-evidence/linked-dir"
        expected = {".review-evidence/run-1/check.log": b"ran the checks\r\n"}
    changes = _junction(monkeypatch, outside, link)
    witness, gaps = named.named_evidence_witness(area), []
    files = named.retain_named_evidence(area, kept, gaps)
    copied = {path.relative_to(kept).as_posix(): path.read_bytes()
              for path in (kept.rglob("*") if kept.exists() else ()) if path.is_file()}
    assert gaps == [{"path": gap, "reason": "evidence_symlink"}] and copied == expected
    assert [row["path"] for row in files] == sorted(expected)
    (changes / "nested" / "marker.log").write_text("changed outside\n", encoding="utf-8")
    (changes / "added.log").write_text("new outside\n", encoding="utf-8")
    assert witness and named.named_evidence_witness(area) == witness, "the target is no part of the witness"
    if where == "root":
        product = []
        assert named.retain_named_evidence(area, tmp_path / "kept-product", product, product_paths={gap}) == []
        assert product == [] and not (tmp_path / "kept-product").exists()
    else:
        (evidence / "run-1" / "check.log").write_bytes(b"ran again\n")
        assert named.named_evidence_witness(area) != witness, "an ordinary file beside it is"


@pytest.mark.parametrize("where", ["root", "entry"])
def test_a_summary_retained_while_a_junction_was_walked_never_stands_for_its_gap(tmp_path, monkeypatch, where):
    """Before #4923 a junction was walked as the folder its mode says it is. An empty one listed nothing, so its stat
    rows were today's: its own link mark keeps that summary, retained without the gap, from being reused for the
    folder that now records it, while a folder of ordinary files keeps its witness and its summary still stands."""
    from ouroboros import delegate_named_evidence as named

    area, plain, empty = tmp_path / "area", tmp_path / "plain", tmp_path / "empty"
    empty.mkdir()
    for folder in (area, plain):
        (folder / ".review-evidence" / "run-1").mkdir(parents=True)
        (folder / ".review-evidence" / "run-1" / "check.log").write_bytes(b"ran the checks\r\n")
    if where == "root":
        shutil.rmtree(area / ".review-evidence")
        link, files = area / ".review-evidence", []
    else:
        link, files = area / ".review-evidence" / "linked-empty", [".review-evidence/run-1/check.log"]
    _junction(monkeypatch, empty, link)
    with monkeypatch.context() as walked:  # the rule before #4923: only a symlink is a link
        walked.setattr(named, "_linked_stat", lambda info: stat.S_ISLNK(info.st_mode))
        old = named.retain_workspace_evidence(area, tmp_path / "old")
        ordinary = named.retain_workspace_evidence(plain, tmp_path / "ordinary")
    assert (old["status"], old["gaps"], [row["path"] for row in old["files"]]) == ("retained", [], files)
    new = named.retain_workspace_evidence(area, tmp_path / "new", previous=old)
    assert new["evidence_dir"] == str(tmp_path / "new") and new["witness"] != old["witness"]
    gap = {"path": link.relative_to(area).as_posix(), "reason": "evidence_symlink"}
    assert (new["gaps"], [row["path"] for row in new["files"]]) == ([gap], files)
    again = named.retain_workspace_evidence(plain, tmp_path / "ordinary-again", previous=ordinary)
    assert again == ordinary and not (tmp_path / "ordinary-again").exists(), "an ordinary summary still stands"


@pytest.mark.parametrize("tag", [0, 0x80000013])  # none, as lstat reports a resolved one; IO_REPARSE_TAG_DEDUP
def test_a_reparse_point_naming_nothing_else_is_the_file_it_is(tmp_path, monkeypatch, tag):
    """Since 3.8 lstat opens a reparse point as itself only when it names another entry (a junction, a symlink: the
    name-surrogate bit); a deduplicated or cloud file it resolves as stat does, which may keep the reparse attribute.
    That file stays evidence as before #4923, witnessed as one, while a destination parent (``linked``) still
    refuses every reparse point."""
    from ouroboros import delegate_named_evidence as named

    area = tmp_path / "area"
    log = area / ".review-evidence" / "run-1" / "check.log"
    log.parent.mkdir(parents=True)
    log.write_bytes(b"ran the checks\r\n")
    witness, real, real_path = named.named_evidence_witness(area), os.lstat, pathlib.Path.lstat
    resolved = type("Resolved", (_OwnReparsePoint,), {
        "st_file_attributes": stat.FILE_ATTRIBUTE_ARCHIVE | stat.FILE_ATTRIBUTE_REPARSE_POINT, "st_reparse_tag": tag})

    def own(path, info):
        return resolved(info) if os.fsdecode(path) == str(log) else info

    monkeypatch.setattr(os, "lstat", lambda path, **kwargs: own(path, real(path, **kwargs)))
    monkeypatch.setattr(pathlib.Path, "lstat", lambda path: own(path, real_path(path)))
    gaps = []
    files = named.retain_named_evidence(area, tmp_path / "kept", gaps)
    assert gaps == [] and [row["path"] for row in files] == [".review-evidence/run-1/check.log"]
    assert (tmp_path / "kept" / ".review-evidence" / "run-1" / "check.log").read_bytes() == b"ran the checks\r\n"
    assert named.named_evidence_witness(area) == witness and named.linked(log)


def test_a_run_that_named_no_evidence_records_empty_retention(tmp_path, monkeypatch):
    from ouroboros.tools.delegate import _capture_terminal_patch

    target, ctx, handle, copy = _snapshot(tmp_path, monkeypatch)
    (copy / "feature.py").write_text("VALUE = 3\n", encoding="utf-8")
    entry = _isolated_entry(ctx, target, handle)
    try:
        capture = _capture_terminal_patch(ctx, entry)
        assert capture["status"] == "ready_with_changes"
        named = capture["named_evidence"]
        assert named["status"] == "retained" and named["files"] == [] and named["gaps"] == []
        assert _saved(capture) == named
        assert _capture_terminal_patch(ctx, entry)["named_evidence"] == named
    finally:
        custody._CUSTODY.clear()


def test_a_writable_reviewer_copy_names_the_same_scratch_place():
    from ouroboros.review_checking import checking_instructions

    text = checking_instructions("/seats/x/area", {"kind": "git_tree", "tree": "t", "parent": "p", "root": "/repo"})
    assert ".review-evidence/" in text and "outside every Git working tree" in text and scratch_fact() in text
    assert "safe_test" not in text  # the body's launcher is named only in a body seat's environment facts
