"""The pre-commit preflight gate: what blocks a commit before review runs.

``_preflight_check`` (split verbatim out of ``tests/test_git_review_pipeline.py``):
the table-driven blocker cases and the P9 history/size limits it enforces. Then
the commit gate's preflight (decision 3A): the free deterministic checks and the
tests block, the author's ONE named row only looks (``review_change`` with
``surface=preflight``), and the commit record states the fact either way. The
``candidate`` fixture is the prepared commit candidate the gate tests share.
"""
import json
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
from tests._cases import case_folders

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


from tests._git_review_pipeline_shared import (
    _get_review_module,
)
from ouroboros import commit_admission, review_ledger
from ouroboros.mutation_attribution import capture_mutation_baseline  # noqa: E402
from ouroboros.review_state import load_state
from ouroboros.task_results import STATUS_RUNNING, write_task_result  # noqa: E402
from ouroboros.tools import commit_gate, git, review_change, review_helpers
from ouroboros.tools.patch_staging import index_entries  # noqa: E402
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.release_sync import sync_release_metadata  # noqa: E402
from ouroboros.tools.tool_result import (  # noqa: E402 -- after the sys.path setup
    _install_tool_result_sidecar,
    _published_tool_result,
    _restore_tool_result_sidecar,
)
from tests._review_change_fixtures import returned_reference  # noqa: E402


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    """One staged change in a fresh repository, its release-metadata and readiness checks
    and the managed-proof probe stubbed."""
    repo, drive = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    drive.mkdir()
    # Match the frozen-checkout fixture's EOL contract before the first index
    # write; custody tests must reach the review cycle on Windows as well.
    for args in (("init",), ("config", "user.name", "Test"), ("config", "user.email", "test@example.invalid"),
                 ("config", "core.autocrlf", "false")):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
    (repo / "change.py").write_text("value = 1\n")
    subprocess.run(["git", "add", "change.py"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    (repo / "change.py").write_text("value = 2\n")
    subprocess.run(["git", "add", "change.py"], cwd=repo, check=True)
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id="inline-task", emit_progress_fn=lambda *a: None)
    monkeypatch.setattr(review_helpers, "check_worktree_readiness", lambda *a, **kw: [])
    monkeypatch.setattr(commit_admission, "release_metadata_diagnostics", lambda *a, **kw: {
        "status": "not_applicable", "findings": [], "unavailable": []})
    monkeypatch.setattr(git, "_managed_candidate_needs_proof", lambda ctx: False)
    return ctx


def _make_agent_repo(tmp_path):
    """A minimal agent-repo layout (``ouroboros/__init__.py`` present)."""
    (tmp_path / "ouroboros").mkdir(exist_ok=True)
    (tmp_path / "ouroboros" / "__init__.py").write_text("")
    return tmp_path


def _init_git_repo(repo):
    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True)


def _stage_marker(repo):
    """``_make_agent_repo`` writes the (empty) marker to disk only; the index reader looks for it in the index."""
    subprocess.run(["git", "add", "--", "ouroboros/__init__.py"], cwd=str(repo), check=True)


def _stub_preflight_lanes(repo, monkeypatch):
    """Keep runner/checkout/proof real; stub only lane execution in composition tests."""
    from ouroboros import preflight_runner as pr, test_selection
    from tests.test_preflight_test_proof import _suite, stub_inventory

    _suite(repo)
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {"tests/test_candidate.py": "the candidate's own suite"})
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True, capture_output=True)
    monkeypatch.setenv("OUROBOROS_PRE_PUSH_TESTS", "1")
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TEST_WORKERS", "2")
    monkeypatch.setenv("OURO_TEST_WORKER_BUDGET", "2")  # nested slots: the gate must really run two workers
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_TIMEOUT_SEC", raising=False)
    monkeypatch.setattr(pr, "_verify_preflight_plugins", lambda *a: [])
    monkeypatch.setattr(pr, "observed_worker_ids", lambda *a: {"gw0", "gw1"})
    monkeypatch.setattr(git, "_consecutive_test_failures", 0)
    stub_inventory(monkeypatch)
    lanes = []

    def green_lane(python, worktree, temp_root, args, timeout):
        assert worktree != repo and (worktree / "candidate.txt").read_text(encoding="utf-8") == "tested"
        lanes.append((worktree, tuple(args)))
        return 0, "green fixture lane", ""

    monkeypatch.setattr(pr, "_execute_pytest_pass", green_lane)
    return lanes


def _write_release_files(repo, *, version, pyproject_version=None, minor_rows=1):
    (repo / "docs").mkdir(exist_ok=True)
    (repo / "VERSION").write_text(version + "\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text(
        '[project]\nname = "ouroboros"\nversion = "' + (pyproject_version or version.replace("-rc.", "rc")) + '"\n',
        encoding="utf-8", newline="\n",
    )
    rows = [f"| 5.{idx}.0 | 2026-05-15 | row {idx} |" for idx in range(30, 30 - minor_rows, -1)]
    if not any(row.startswith(f"| {version} |") for row in rows):
        rows.insert(0, f"| {version} | 2026-05-15 | current row |")
    (repo / "README.md").write_text(
        f"[![Version {version}](https://img.shields.io/badge/version-{version.replace('-', '--')}-green.svg)](VERSION)\n\n"
        "## Version History\n\n| Version | Date | Description |\n|---------|------|-------------|\n"
        + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    (repo / "docs" / "ARCHITECTURE.md").write_text(f"# Ouroboros v{version} — Architecture & Reference\n", encoding="utf-8")


# --- Unified review gate ---

# Each tuple: (case_id, message, staged_files, expected_substrings_or_none).
# expected_substrings_or_none is ``None`` when ``_preflight_check`` should
# pass; otherwise an iterable of substrings every one of which must appear in
# the returned blocker text.
_PREFLIGHT_CASES = [
    # Regression (#447): the commit-message version-reference heuristic was
    # removed — a version-shaped message no longer demands VERSION staged.
    (
        "version_ref_message_without_version_passes",
        "v3.24.0: big change",
        "ouroboros/tools/git.py\nREADME.md",
        None,
    ),
    # Regression (#447): the old "version" substring test matched "conversion"
    # and told an unrelated commit to bump VERSION.
    (
        "conversion_message_does_not_demand_version",
        "add unit conversion helper",
        "M  ouroboros/units.py",
        None,
    ),
    (
        "missing_readme",
        "some change",
        "M  VERSION\nM  ouroboros/tools/git.py",
        ("README.md",),
    ),
    (
        "all_present_passes",
        "v3.24.0: change",
        "M  VERSION\nM  README.md\nM  ouroboros/tools/git.py\nM  tests/test_commit_gate.py",
        None,
    ),
    (
        "no_version_ref_passes",
        "fix typo in docs",
        "M  docs/ARCHITECTURE.md",
        None,
    ),
    # Regression (#447): the tests-required predicate was removed — a .py
    # change under ouroboros/ (e.g. comment-only) without staged tests is no
    # longer refused; CHECKLISTS.md item 4 (tests_affected) owns coverage.
    (
        "logic_without_tests_passes",
        "fix something",
        "M  ouroboros/tools/shell.py\nM  VERSION\nM  README.md",
        None,
    ),
    (
        "supervisor_logic_without_tests_passes",
        "update supervisor",
        "M  supervisor/workers.py",
        None,
    ),
    (
        "docs_only_change_no_tests_required",
        "update docs",
        "M  docs/ARCHITECTURE.md\nM  README.md",
        None,
    ),
    (   # a new module is a row of the map by its manifest entry and its docstring lead, both read from the subject
        "new_module_without_its_manifest_row_blocked",
        "add new module",
        "A  ouroboros/new_module.py\nM  tests/test_new_module.py\nM  docs/ARCHITECTURE.md",
        ("PREFLIGHT_BLOCKED", "no `[modules]` row", "ouroboros/new_module.py"),
    ),
    (
        "new_module_without_a_docstring_blocked",
        "add new module",
        "A  ouroboros/new_module.py\nM  ouroboros/domains.toml",
        ("PREFLIGHT_BLOCKED", "no module docstring", "ouroboros/new_module.py"),
    ),
    (
        "new_module_with_an_unparsable_manifest_blocked",
        "add new module",
        "A  ouroboros/new_module.py\nM  ouroboros/domains.toml",
        ("PREFLIGHT_BLOCKED", "does not parse"),
    ),
    (   # no manual edit is demanded: whether the owning manual says enough is the reviewer's judgment (BIBLE P3)
        "new_module_with_its_row_and_docstring_passes_without_a_staged_manual",
        "add new module",
        "A  ouroboros/new_module.py\nM  ouroboros/domains.toml\nM  tests/test_new_module.py",
        None,
    ),
    (
        "new_package_init_needs_no_docstring",
        "add new package",
        "A  ouroboros/pack/__init__.py\nM  ouroboros/domains.toml",
        None,
    ),
    (   # a moved module is a new path: as the gate hands it (an added path) and as a raw rename line
        "moved_module_without_its_manifest_row_blocked",
        "move a module",
        "D  ouroboros/old_module.py\nA  ouroboros/new_module.py",
        ("PREFLIGHT_BLOCKED", "no `[modules]` row", "ouroboros/new_module.py"),
    ),
    (
        "renamed_module_line_without_its_manifest_row_blocked",
        "move a module",
        "R  ouroboros/old_module.py -> ouroboros/new_module.py",
        ("PREFLIGHT_BLOCKED", "no `[modules]` row", "ouroboros/new_module.py"),
    ),
    (
        "renamed_module_line_with_its_row_passes",
        "move a module",
        "R  ouroboros/old_module.py -> ouroboros/new_module.py\nM  ouroboros/domains.toml",
        None,
    ),
    (
        "modified_module_without_architecture_passes",
        "update existing module",
        "M  ouroboros/tools/shell.py\nM  tests/test_shell_run_shell.py",
        None,
    ),
]


_ROW = '[domains]\nD01 = "Core"\n\n[modules]\n"ouroboros/new_module.py" = "D01"\n"ouroboros/pack/__init__.py" = "D01"\n'
_DOCUMENTED = '"""What this module is for."""\nX = 1\n'
_SUBJECT_FILES = {  # what the subject's index holds for the new-module cases, beside the release files
    "new_module_without_its_manifest_row_blocked": {
        "ouroboros/domains.toml": '[domains]\nD01 = "Core"\n\n[modules]\n', "ouroboros/new_module.py": _DOCUMENTED},
    "new_module_without_a_docstring_blocked": {"ouroboros/domains.toml": _ROW, "ouroboros/new_module.py": "X = 1\n"},
    "new_module_with_an_unparsable_manifest_blocked": {
        "ouroboros/domains.toml": "[modules\n", "ouroboros/new_module.py": _DOCUMENTED},
    "new_module_with_its_row_and_docstring_passes_without_a_staged_manual": {
        "ouroboros/domains.toml": _ROW, "ouroboros/new_module.py": _DOCUMENTED},
    "new_package_init_needs_no_docstring": {"ouroboros/domains.toml": _ROW, "ouroboros/pack/__init__.py": ""},
    **{case: {"ouroboros/domains.toml": '[domains]\nD01 = "Core"\n\n[modules]\n', "ouroboros/new_module.py": _DOCUMENTED}
       for case in ("moved_module_without_its_manifest_row_blocked", "renamed_module_line_without_its_manifest_row_blocked")},
    "renamed_module_line_with_its_row_passes": {"ouroboros/domains.toml": _ROW, "ouroboros/new_module.py": _DOCUMENTED},
}


def test_a_git_mv_of_a_runtime_module_reaches_the_preflight_as_a_new_path(tmp_path):
    """The gate's own reading of the index: a real ``git mv`` arrives as the deleted old path and the added new one,
    so the new path owes its ``[modules]`` row like any new module."""
    import subprocess

    review = _get_review_module()
    repo = tmp_path / "repo"
    (repo / "ouroboros").mkdir(parents=True)
    (repo / "ouroboros" / "old_module.py").write_text(_DOCUMENTED, encoding="utf-8")
    (repo / "ouroboros" / "domains.toml").write_text(
        '[domains]\nD01 = "Core"\n\n[modules]\n"ouroboros/old_module.py" = "D01"\n', encoding="utf-8")
    git = ["git", "-c", "user.name=t", "-c", "user.email=t@t", "-C", str(repo)]
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "base"],
                 ["mv", "ouroboros/old_module.py", "ouroboros/new_module.py"]):
        subprocess.run([*git, *args], check=True, capture_output=True)
    staged = review._build_preflight_staged(str(repo))
    assert staged.splitlines() == ["D  ouroboros/old_module.py", "A  ouroboros/new_module.py"]
    blocked = review._preflight_check("move a module", staged, repo, neutral_allowed=True)
    assert blocked and "PREFLIGHT_BLOCKED" in blocked and "no `[modules]` row" in blocked and "new_module.py" in blocked


def test_preflight_check(subtests, monkeypatch, tmp_path):
    case_paths = case_folders(tmp_path)
    for case_id, message, staged_files, expected in _PREFLIGHT_CASES:
        tmp_path = next(case_paths)
        with subtests.test(case_id=case_id, message=message, staged_files=staged_files, expected=expected), monkeypatch.context() as monkeypatch:
            review = _get_review_module()
            values = {"VERSION": "3.24.0", "README.md":
                      "[![Version 3.24.0](https://img.shields.io/badge/version-3.24.0-green.svg)]\n| 3.24.0 | release |",
                      **_SUBJECT_FILES.get(case_id, {})}
            monkeypatch.setattr(review, "_git_show_staged", lambda repo, path: values.get(path))
            from ouroboros import commit_admission

            monkeypatch.setattr(commit_admission, "_head_text", lambda repo, path: values.get(path))  # HEAD == index
            result = review._preflight_check(message, staged_files, tmp_path)
            if expected is None:
                assert result is None, f"expected pass, got: {result!r}"
            else:
                assert result is not None
                for needle in expected:
                    assert needle in result, f"missing {needle!r} in: {result!r}"


# ---------------------------------------------------------------------------
# Check 7: P9 history limits in _preflight_check (v4.41.0)
# ---------------------------------------------------------------------------

class TestPreflightCheck7P9Limits:
    """Verify that _preflight_check check 7 blocks when README.md Version
    History exceeds BIBLE.md P9 limits (2 major / 5 minor / 5 patch rows)."""

    # Helper: build a fake git-show-staged for check 7 tests.
    # We monkeypatch _git_show_staged to return controlled content.

    def _run_with_readme(self, monkeypatch, readme_content: str,
                         extra_staged: str = "") -> "str | None":
        """Run _preflight_check with VERSION staged and a controlled README."""
        review = _get_review_module()

        def _fake_git_show(repo_dir, path: str) -> str:
            if path == "VERSION":
                return "4.99.0"
            if path == "README.md":
                return readme_content
            if path == "pyproject.toml":
                return 'version = "4.99.0"'
            if path == "docs/ARCHITECTURE.md":
                return "# Ouroboros v4.99.0 — "
            return None

        monkeypatch.setattr(review, "_git_show_staged", _fake_git_show)
        staged = f"M  VERSION\nM  README.md\nM  tests/test_foo.py\n{extra_staged}".strip()
        return review._preflight_check("v4.99.0 release", staged, "/repo")

    # README must also contain the version badge to pass check 5 (version carrier
    # sync) so check 7 is actually reached. The badge line is the real format from
    # README.md: [![Version X.Y.Z](...badge/version-X.Y.Z-green.svg)].
    _BADGE_LINE = (
        "[![Version 4.99.0](https://img.shields.io/badge/version-4.99.0-green.svg)](VERSION)"
    )

    def _wrap_readme(self, rows_section: str) -> str:
        # Include a row for 4.99.0 itself so check 6 passes (changelog row required).
        current_row = "| 4.99.0 | 2026-01-01 | current release |"
        return (
            f"{self._BADGE_LINE}\n\n"
            "## Version History\n\n"
            "| Version | Date | Description |\n"
            "|---------|------|-------------|\n"
            f"{current_row}\n"
            f"{rows_section}\n"
        )

    def _readme_with_patch_rows(self, count: int) -> str:
        rows = "\n".join(
            f"| 4.{i}.1 | 2026-01-01 | patch fix |"
            for i in range(count)
        )
        return self._wrap_readme(rows)

    def _readme_with_minor_rows(self, count: int) -> str:
        rows = "\n".join(
            f"| 4.{i}.0 | 2026-01-01 | minor feature |"
            for i in range(count)
        )
        return self._wrap_readme(rows)

    def _readme_with_major_rows(self, count: int) -> str:
        rows = "\n".join(
            f"| {i}.0.0 | 2026-01-01 | major release |"
            for i in range(count)
        )
        return self._wrap_readme(rows)

    def test_patch_limit_exceeded_blocks(self, monkeypatch):
        """6 patch rows (limit 5) → PREFLIGHT_BLOCKED."""
        result = self._run_with_readme(monkeypatch, self._readme_with_patch_rows(6))
        assert result is not None, "Expected block on too many patch rows"
        assert "PREFLIGHT_BLOCKED" in result
        assert "patch" in result.lower()

    def test_patch_limit_at_boundary_passes(self, monkeypatch):
        """Exactly 5 patch rows → passes."""
        result = self._run_with_readme(monkeypatch, self._readme_with_patch_rows(5))
        assert result is None, f"Expected pass at 5 patch rows, got: {result}"

    def test_minor_limit_exceeded_blocks(self, monkeypatch):
        """6 minor rows (limit 5) → PREFLIGHT_BLOCKED."""
        result = self._run_with_readme(monkeypatch, self._readme_with_minor_rows(6))
        assert result is not None, "Expected block on too many minor rows"
        assert "PREFLIGHT_BLOCKED" in result
        assert "minor" in result.lower()

    def test_minor_limit_at_boundary_passes(self, monkeypatch):
        """Exactly 5 minor rows → passes."""
        result = self._run_with_readme(monkeypatch, self._readme_with_minor_rows(5))
        assert result is None, f"Expected pass at 5 minor rows, got: {result}"

    def test_major_limit_exceeded_blocks(self, monkeypatch):
        """3 major rows (limit 2) → PREFLIGHT_BLOCKED."""
        result = self._run_with_readme(monkeypatch, self._readme_with_major_rows(3))
        assert result is not None, "Expected block on too many major rows"
        assert "PREFLIGHT_BLOCKED" in result
        assert "major" in result.lower()

    def test_major_limit_at_boundary_passes(self, monkeypatch):
        """Exactly 2 major rows → passes."""
        result = self._run_with_readme(monkeypatch, self._readme_with_major_rows(2))
        assert result is None, f"Expected pass at 2 major rows, got: {result}"

    def test_check7_only_fires_when_version_staged(self, monkeypatch):
        """Check 7 must be a no-op when VERSION is not in the staged set."""
        review = _get_review_module()

        # README with too many patch rows, but VERSION is NOT staged.
        bloated_readme = self._readme_with_patch_rows(10)

        def _fake_git_show(repo_dir, path: str) -> str:
            if path == "README.md":
                return bloated_readme + "\nClarified docs prose.\n"
            return None

        monkeypatch.setattr(review, "_git_show_staged", _fake_git_show)
        # The over-limit history is already HEAD's; this docs commit only edits prose,
        # so the docs-only carrier comparison finds every span byte-identical.
        from ouroboros import commit_admission
        compared = []
        monkeypatch.setattr(commit_admission, "_head_text",
                            lambda repo, path: compared.append(path) or {"README.md": bloated_readme}.get(path))
        # Only README staged — no VERSION, no ouroboros/*.py.
        result = review._preflight_check(
            "fix docs", "M  README.md", "/repo"
        )
        assert result is None, (
            "Check 7 fired without VERSION staged — it should be a no-op."
        )
        assert compared == ["README.md"]

    def test_stale_staged_uv_lock_root_version_blocks(self, monkeypatch):
        review = _get_review_module()
        readme = self._wrap_readme("")

        def _fake_git_show(repo_dir, path: str) -> str:
            values = {
                "VERSION": "4.99.0",
                "pyproject.toml": 'version = "4.99.0"',
                "uv.lock": (
                    '[[package]]\nname = "ouroboros"\nversion = "4.98.0"\n'
                    'source = { editable = "." }\n'
                ),
                "web/package.json": '{"version": "4.99.0"}',
                "web/modules/api_types.js": "GATEWAY_CONTRACT_VERSION = '4.99.0'",
                "README.md": readme,
                "docs/ARCHITECTURE.md": "# Ouroboros v4.99.0 — Architecture",
            }
            return values.get(path)

        monkeypatch.setattr(review, "_git_show_staged", _fake_git_show)
        result = review._preflight_check(
            "v4.99.0: release",
            "M  VERSION\nM  README.md\nM  uv.lock",
            "/repo",
        )

        assert result is not None
        assert "uv.lock" in result

    def test_stale_staged_web_package_lock_root_version_blocks(self, monkeypatch):
        """MAJOR-1 (rc.15 review): the staged lockfile is read like the sibling
        carriers (the staged blob, not the worktree), so a root-entry desync
        blocks the commit gate naming web/package-lock.json."""
        review = _get_review_module()
        readme = self._wrap_readme("")
        seen = []

        def _fake_git_show(repo_dir, path: str) -> str:
            seen.append(path)
            values = {
                "VERSION": "4.99.0",
                "pyproject.toml": 'version = "4.99.0"',
                "uv.lock": (
                    '[[package]]\nname = "ouroboros"\nversion = "4.99.0"\n'
                    'source = { editable = "." }\n'
                ),
                "web/package.json": '{"version": "4.99.0"}',
                "web/package-lock.json": (
                    '{\n  "name": "ouroboros-web",\n  "version": "4.99.0",\n  "lockfileVersion": 3,\n'
                    '  "packages": {\n    "": {\n      "name": "ouroboros-web",\n      "version": "4.98.0"\n'
                    '    }\n  }\n}\n'
                ),
                "web/modules/api_types.js": "GATEWAY_CONTRACT_VERSION = '4.99.0'",
                "README.md": readme,
                "docs/ARCHITECTURE.md": "# Ouroboros v4.99.0 — Architecture",
            }
            return values.get(path)

        monkeypatch.setattr(review, "_git_show_staged", _fake_git_show)
        result = review._preflight_check(
            "v4.99.0: release",
            "M  VERSION\nM  README.md\nM  web/package-lock.json",
            "/repo",
        )

        assert "web/package-lock.json" in seen, "the lockfile must be read from the staged index"
        assert result is not None and "PREFLIGHT_BLOCKED" in result
        assert 'web/package-lock.json (expected both root "version" entries = "4.99.0")' in result

    def test_missing_readme_reports_staging_and_source_problems(self, monkeypatch):
        """Missing indexed README retains the staging finding beside source unavailability."""
        review = _get_review_module()

        def _fake_git_show(repo_dir, path: str) -> str:
            if path == "VERSION":
                return "4.99.0"
            return None  # README absent from staged index

        monkeypatch.setattr(review, "_git_show_staged", _fake_git_show)
        result = review._preflight_check(
            "v4.99.0 bump", "M  VERSION\nM  tests/test_foo.py", "/repo"
        )
        assert result is not None and "Missing from staged: README.md" in result
        assert "PREFLIGHT_UNAVAILABLE" in result


# ---------------------------------------------------------------------------
# The free deterministic checks every commit runs ahead of any paid review
# ---------------------------------------------------------------------------

class TestSyntaxPreflightHelper:
    def test_non_agent_repo_skipped(self, tmp_path):
        """Target repos without `ouroboros/__init__.py` bypass the gate entirely."""
        (tmp_path / "broken.py").write_text("def foo(:\n")
        assert commit_admission.syntax_preflight_staged_py_files(tmp_path, ["broken.py"]) is None

    def test_agent_repo_valid_passes(self, tmp_path):
        repo = _make_agent_repo(tmp_path)
        (repo / "good.py").write_text("def foo():\n    return 1\n")
        assert commit_admission.syntax_preflight_staged_py_files(repo, ["good.py"]) is None

    def test_agent_repo_syntax_error_blocks(self, tmp_path):
        repo = _make_agent_repo(tmp_path)
        (repo / "broken.py").write_text("def foo(:\n")
        out = commit_admission.syntax_preflight_staged_py_files(repo, ["broken.py"])
        assert out is not None and "PREFLIGHT_BLOCKED" in out and "broken.py:1:" in out

    def test_multiple_errors_all_reported(self, tmp_path):
        repo = _make_agent_repo(tmp_path)
        (repo / "a.py").write_text("def a(:\n")
        (repo / "b.py").write_text("x = (\n")
        out = commit_admission.syntax_preflight_staged_py_files(repo, ["a.py", "b.py"])
        assert "a.py" in (out or "") and "b.py" in (out or "")

    def test_non_py_files_ignored(self, tmp_path):
        repo = _make_agent_repo(tmp_path)
        (repo / "README.md").write_text("# bad:\ndef foo(:")
        (repo / "data.json").write_text("not even python")
        assert commit_admission.syntax_preflight_staged_py_files(repo, ["README.md", "data.json"]) is None

    def test_staged_deletion_tolerated(self, tmp_path):
        """A staged deletion has no on-disk file — must not raise."""
        repo = _make_agent_repo(tmp_path)
        assert commit_admission.syntax_preflight_staged_py_files(repo, ["deleted.py"]) is None

    def test_no_pycache_created(self, tmp_path):
        """compile() with dont_inherit=True must not materialise __pycache__."""
        repo = _make_agent_repo(tmp_path)
        (repo / "good.py").write_text("x = 1\n")
        commit_admission.syntax_preflight_staged_py_files(repo, ["good.py"])
        assert not any("__pycache__" in str(p) for p in repo.rglob("*"))

    def test_empty_path_list_passes(self, tmp_path):
        repo = _make_agent_repo(tmp_path)
        assert commit_admission.syntax_preflight_staged_py_files(repo, []) is None

    def test_mixed_valid_and_broken(self, tmp_path):
        repo = _make_agent_repo(tmp_path)
        (repo / "ok.py").write_text("x = 1\n")
        (repo / "bad.py").write_text("def f(:\n")
        out = commit_admission.syntax_preflight_staged_py_files(repo, ["ok.py", "bad.py"])
        assert out is not None and "bad.py" in out and "- ok.py" not in out

    def test_the_index_reader_confirms_absence_by_the_exact_name(self, tmp_path):
        """A staged deletion of ``p.py`` whose name now holds ``p.py/child.py`` is absent (#2417): the entry below it
        is not the file; that entry, named itself, is compiled from the index."""
        repo = _make_agent_repo(tmp_path)
        _init_git_repo(repo)
        _stage_marker(repo)
        (repo / "p.py").write_text("x = 1\n")
        subprocess.run(["git", "add", "p.py"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-qm", "p"], cwd=repo, check=True)
        (repo / "p.py").unlink()
        (repo / "p.py").mkdir()
        (repo / "p.py" / "child.py").write_text("def f(:\n")
        subprocess.run(["git", "add", "-A", "p.py"], cwd=repo, check=True)
        assert commit_admission.syntax_preflight_staged_py_files(repo, ["p.py"], source="index") is None
        out = commit_admission.syntax_preflight_staged_py_files(repo, ["p.py", "p.py/child.py"], source="index")
        assert out is not None and "p.py/child.py:1:" in out and "- p.py:" not in out

    def test_an_unreadable_staged_version_blocks_unchecked(self, tmp_path):
        """A staged blob Git cannot read is neither absent nor valid: the check blocks and says it is unchecked."""
        repo = _make_agent_repo(tmp_path)
        _init_git_repo(repo)
        _stage_marker(repo)
        (repo / "lost.py").write_text("x = 1\n")
        subprocess.run(["git", "add", "lost.py"], cwd=repo, check=True)
        sha = subprocess.run(["git", "rev-parse", ":lost.py"], cwd=repo, check=True, capture_output=True,
                             text=True).stdout.strip()
        stored = repo / ".git" / "objects" / sha[:2] / sha[2:]
        stored.chmod(0o644)  # Git stores objects read-only, and Windows will not delete a read-only file
        stored.unlink()
        out = commit_admission.syntax_preflight_staged_py_files(repo, ["lost.py"], source="index")
        assert out is not None and "PREFLIGHT_BLOCKED" in out
        assert "lost.py:?: its staged version could not be read" in out and "its syntax is unchecked" in out

    @pytest.mark.parametrize("source", ["index", "worktree"])
    def test_the_marker_is_read_in_the_same_projection_as_the_files(self, tmp_path, source):
        """The empty marker counts by presence in the projection read: staged and gone from disk, the index check
        compiles and the disk check skips; on disk and never staged, the reverse. Both sides hold a broken file."""
        repo = _make_agent_repo(tmp_path)
        _init_git_repo(repo)
        (repo / "broken.py").write_text("def f(:\n")
        subprocess.run(["git", "add", "broken.py"], cwd=repo, check=True)
        if source == "index":
            _stage_marker(repo)
            (repo / "ouroboros" / "__init__.py").unlink()
        for read, marker_there in ((source, True), ("worktree" if source == "index" else "index", False)):
            out = commit_admission.syntax_preflight_staged_py_files(repo, ["broken.py"], source=read)
            assert (out is not None and "broken.py:1:" in out) is marker_there, (read, out)

    @pytest.mark.parametrize("source", ["index", "worktree"])
    @pytest.mark.parametrize("data, blocked", [
        (b"\xef\xbb\xbfvalue = 1\r\n", False),  # a BOM and CRLF line ends
        (b"# -*- coding: latin-1 -*-\nname = '\xe9'\n", False),  # a PEP 263 declaration
        (b"name = '\xff'\n", True),  # bytes the interpreter rejects without one
    ])
    def test_the_selected_side_compiles_as_the_interpreter_reads_its_bytes(self, tmp_path, source, data, blocked):
        """Exact bytes of the chosen projection are compiled; the other side holds the opposite verdict, so reading
        the wrong side, or text decoded with replacement, gives the wrong answer."""
        repo = _make_agent_repo(tmp_path)
        _init_git_repo(repo)
        subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=repo, check=True)
        _stage_marker(repo)
        other = b"value = 1\n" if blocked else b"value = (\n"
        staged, disk = (data, other) if source == "index" else (other, data)
        (repo / "probe.py").write_bytes(staged)
        subprocess.run(["git", "add", "probe.py"], cwd=repo, check=True)
        (repo / "probe.py").write_bytes(disk)
        out = commit_admission.syntax_preflight_staged_py_files(repo, ["probe.py"], source=source)
        assert (out is not None and "probe.py:" in out) is blocked, out

    def test_null_byte_source_is_blocked_as_preflight(self, tmp_path):
        """`compile()` raises ValueError (not SyntaxError) on null bytes; the check
        still blocks with an actionable PREFLIGHT_BLOCKED naming the file."""
        repo = _make_agent_repo(tmp_path)
        (repo / "null.py").write_bytes(b"x = 1\x00\n")
        out = commit_admission.syntax_preflight_staged_py_files(repo, ["null.py"])
        assert out is not None and "null.py" in out and "PREFLIGHT_BLOCKED" in out


class TestReleaseMetadataPreflight:
    def test_stale_uv_lock_blocks(self, tmp_path):
        repo = _make_agent_repo(tmp_path)
        _init_git_repo(repo)
        _write_release_files(repo, version="5.99.0-rc.1")
        (repo / "uv.lock").write_text(
            '[[package]]\nname = "ouroboros"\nversion = "5.98.0"\nsource = { editable = "." }\n', encoding="utf-8")
        result = commit_admission.release_metadata_preflight(repo, "v5.99.0-rc.1: release", ["VERSION"])
        assert result is not None and "uv.lock" in result

    def test_stale_web_package_lock_blocks(self, tmp_path):
        """The lockfile is a release carrier the sync writes; a root-entry desync is a
        typed PREFLIGHT_BLOCKED naming the file (also the SM1 stand check's carrier gate)."""
        repo = _make_agent_repo(tmp_path)
        _init_git_repo(repo)
        _write_release_files(repo, version="5.99.0-rc.1")
        (repo / "web").mkdir()
        (repo / "web" / "package.json").write_text(
            '{\n  "name": "ouroboros-web",\n  "version": "5.99.0-rc.1"\n}\n', encoding="utf-8")
        (repo / "web" / "package-lock.json").write_text(
            '{\n  "name": "ouroboros-web",\n  "version": "5.98.0",\n  "lockfileVersion": 3,\n'
            '  "packages": {\n    "": {\n      "name": "ouroboros-web",\n      "version": "5.98.0"\n'
            '    }\n  }\n}\n', encoding="utf-8")
        result = commit_admission.release_metadata_preflight(repo, "v5.99.0-rc.1: release", ["VERSION"])
        assert result is not None and "PREFLIGHT_BLOCKED" in result
        assert 'web/package-lock.json (expected both root "version" entries = "5.99.0-rc.1")' in result

    def test_serving_release_requirement_covers_documentation_and_code(self, tmp_path):
        """File extensions do not select release policy; contribution authority does."""
        repo = _make_agent_repo(tmp_path)
        _init_git_repo(repo)
        _write_release_files(repo, version="5.99.0-rc.1")
        subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
        subprocess.run(["git", "commit", "-qm", "base"], cwd=str(repo), check=True)
        (repo / "docs" / "NOTES.md").write_text("# notes\n", encoding="utf-8")
        (repo / "ouroboros" / "feature.py").write_text("x = 1\n", encoding="utf-8")
        (repo / "tests").mkdir(exist_ok=True)
        (repo / "tests" / "NOTES.md").write_text("# notes\n", encoding="utf-8")

        def _preflight(paths):
            return commit_admission.release_metadata_preflight(repo, "m", paths)

        for scope in (["docs/NOTES.md"], ["ouroboros/feature.py"],
                      ["docs/NOTES.md", "ouroboros/feature.py"], ["tests/NOTES.md"]):
            blocked = _preflight(scope)
            assert blocked is not None and "VERSION is not in scope" in blocked, scope
            assert commit_admission.release_metadata_preflight(repo, "m", scope, neutral_allowed=True) is None
        (repo / "pyproject.toml").write_text('[project]\nname = "ouroboros"\nversion = "5.98.0"\n', encoding="utf-8")
        stale = _preflight(["VERSION", "docs/NOTES.md"])
        assert stale is not None and "pyproject.toml" in stale

    @pytest.mark.parametrize("case", ["p9_history", "readme_not_staged"])
    def test_the_commit_gate_blocks_on_the_staged_index_before_any_look(self, tmp_path, monkeypatch, case):
        """``commit_gate.deterministic_preflight`` reads the STAGED index, so a P9
        overflow or a numbered release without its staged README blocks before the tests and
        before any paid look."""
        (tmp_path / "repo").mkdir()
        repo = _make_agent_repo(tmp_path / "repo")
        _init_git_repo(repo)
        if case == "p9_history":
            _write_release_files(repo, version="5.99.0-rc.1", minor_rows=6)
            message, paths, needle = "v5.99.0-rc.1: test", None, "Version History exceeds"
        else:
            _write_release_files(repo, version="5.99.0-rc.1")
            subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
            subprocess.run(["git", "commit", "-qm", "base"], cwd=str(repo), check=True)
            (repo / "VERSION").write_text("5.99.0-rc.2\n", encoding="utf-8")
            message, paths, needle = "v5.99.0-rc.2: bump", ["VERSION"], "Missing from staged: README.md"
        subprocess.run(["git", "add", "."], cwd=str(repo), check=True)
        monkeypatch.setattr(review_helpers, "check_worktree_readiness", lambda *a, **kw: [])
        ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "data", task_id="t-det", emit_progress_fn=lambda *a: None)
        assert needle in commit_gate.deterministic_preflight(ctx, message, paths)


class TestTestsPreflightProofBinding:
    """Admission forwards only runner-minted evidence to managed telemetry.

    A successful return without execution (including no suite) is not proof.
    """

    def _ctx(self, tmp_path):
        from types import SimpleNamespace
        return SimpleNamespace(task_id="t", task_metadata={}, repo_dir=str(tmp_path),
                               emit_progress_fn=lambda *_a, **_k: None)

    def test_red_run_returns_error_and_records_no_proof(self, tmp_path):
        ctx = self._ctx(tmp_path)
        err = commit_admission.run_tests_preflight_with_proof(ctx, runner=lambda c: "FAILED: 2 failed")
        assert err == "FAILED: 2 failed"
        assert not getattr(ctx, "_preflight_test_proof", None)
        assert ctx._preflight_tests_passed is False

    def test_green_run_records_the_managed_proof(self, tmp_path, monkeypatch):
        from ouroboros.tools.review_helpers import _run_review_preflight_tests
        from tests.test_update_merge_assisted import _init_repo
        import supervisor.update_merge as um

        repo, _ = _init_repo(tmp_path)
        lanes = _stub_preflight_lanes(repo, monkeypatch)
        ctx = self._ctx(repo)
        recorded = []
        monkeypatch.setattr(um, "record_managed_tests_proof",
                            lambda c: recorded.append((c, c._preflight_test_proof)) or c._preflight_test_proof.tree)
        assert commit_admission.run_tests_preflight_with_proof(ctx, runner=_run_review_preflight_tests) is None
        assert len(lanes) == 2 and len({worktree for worktree, _ in lanes}) == 1
        assert recorded == [(ctx, ctx._preflight_test_proof)]
        assert commit_admission.preflight_test_proof_matches(ctx, repo)

    def test_none_without_runner_receipt_records_no_proof(self, tmp_path, monkeypatch):
        ctx = self._ctx(tmp_path)
        monkeypatch.setattr("supervisor.update_merge.record_managed_tests_proof",
                            lambda c: pytest.fail("None is not an execution receipt"))
        assert commit_admission.run_tests_preflight_with_proof(ctx, runner=lambda c: None) is None
        assert ctx._preflight_test_proof is None
        assert ctx._preflight_tests_passed is False


# ---------------------------------------------------------------------------
# The commit gate's preflight (decision 3A)
# ---------------------------------------------------------------------------

def _roster(monkeypatch, *, enabled=True, subagent_id="api-scout"):
    """The catalog: the review pool (``tests.review_pool_rosters.mixed_pool_rows``) plus one
    enabled UNMARKED row the author may name for a look — a reviewer only when named."""
    from tests.review_pool_rosters import mixed_pool_rows, pool_roster, set_review_pool

    scout = {"subagent_id": subagent_id, "name": "API scout", "recommended_use": "An early look.",
             "route": {"kind": "api_model", "target_id": "openai/fake-reviewer"}, "effort": "high", "enabled": enabled}
    set_review_pool(monkeypatch, pool_roster(*mixed_pool_rows(), scout))
    return subagent_id


def _gate(ctx, paths=("change.py",), **kwargs):
    return git._preflight_and_tests_gate(ctx, "candidate", 0, classification_paths=list(paths), **kwargs)


def _suite(monkeypatch, calls, error=None):
    monkeypatch.setattr(git, "_run_review_preflight_tests", lambda ctx, **kw: calls.append("tests") or error)


def _look(monkeypatch, calls):
    def look(ctx, reviewer, **kw):
        calls.append(("look", reviewer, kw["review_rebuttal"], kw["goal"], kw["scope"]))
        return {"status": "performed", "record_id": "rl-look", "reviewer": reviewer, "aggregate": "PASS"}

    monkeypatch.setattr(commit_gate, "run_commit_preflight", look)


@pytest.mark.parametrize("skip, status", [(False, "not_performed"), (True, "skipped")])
def test_without_a_named_row_the_record_states_the_fact_and_nothing_looks(candidate, monkeypatch, skip, status):
    calls = []
    _suite(monkeypatch, calls)
    monkeypatch.setattr(commit_gate, "run_commit_preflight", lambda *a, **kw: pytest.fail("no row was named"))
    assert _gate(candidate, skip_advisory_pre_review=skip) is None
    assert calls == ["tests"], "the deterministic checks and the tests run either way"
    assert candidate._commit_preflight == {"status": status, "record_id": ""}
    assert commit_gate._review_preflight_facts(candidate) == {"status": status, "record_id": ""}


def test_a_named_row_looks_after_the_checks_and_the_tests(candidate, monkeypatch):
    calls = []
    _suite(monkeypatch, calls)
    _look(monkeypatch, calls)
    assert _gate(candidate, preflight_reviewer="api-scout", review_rebuttal="new evidence", goal="g", scope="s") is None
    assert calls == ["tests", ("look", "api-scout", "new evidence", "g", "s")]
    assert commit_gate._review_preflight_facts(candidate) == {
        "status": "performed", "record_id": "rl-look", "reviewer": "api-scout", "aggregate": "PASS"}


@pytest.mark.parametrize("named", [False, True])
def test_a_doc_only_diff_pays_the_suite_like_any_other_diff(candidate, monkeypatch, named):
    """Documentation has tests too (version rows, canon tables, inventories): a ``.md``-only
    diff runs the suite whether or not a row is named — the retired advisory's rule for every
    commit; ``skip_tests`` is the one exemption."""
    calls = []
    _suite(monkeypatch, calls)
    _look(monkeypatch, calls)
    assert _gate(candidate, paths=("docs/notes.md",), preflight_reviewer="api-scout" if named else "") is None
    assert calls.count("tests") == 1
    calls.clear()
    assert _gate(candidate, paths=("docs/notes.md",), skip_tests=True) is None
    assert calls.count("tests") == 0


def test_every_site_states_the_one_tests_rule_for_a_documentation_diff():
    """The gate condition preserves the test exemption and managed proof requirement."""
    import inspect

    assert "if not message and (not skip_tests or _managed_needs_proof):" in inspect.getsource(git._preflight_and_tests_gate)


@pytest.mark.parametrize("disk", [None, "value = 1\n"])  # the staged file as on disk, or a clean one since
def test_a_syntax_error_blocks_before_the_tests_and_the_look(candidate, monkeypatch, disk):
    """The staged version a commit takes is what compiles (#3544): a clean file on disk never hides it."""
    calls = []
    _suite(monkeypatch, calls)
    _look(monkeypatch, calls)
    _stage_marker(_make_agent_repo(candidate.repo_dir))
    (candidate.repo_dir / "change.py").write_text("value = (\n")
    subprocess.run(["git", "add", "change.py"], cwd=candidate.repo_dir, check=True)
    if disk is not None:
        (candidate.repo_dir / "change.py").write_text(disk)
    result = _gate(candidate, preflight_reviewer="api-scout")
    assert result["status"] == "blocked" and result["block_reason"] == "preflight"
    assert "syntax errors:" in result["message"] and "change.py:1" in result["message"]
    assert calls == [] and candidate._commit_preflight["status"] == "not_performed"


def test_a_clean_staged_version_passes_the_syntax_check_over_a_broken_file_on_disk(candidate, monkeypatch):
    """The reverse direction: a broken unstaged edit of a cleanly staged file is not what the commit takes."""
    calls = []
    _suite(monkeypatch, calls)
    _stage_marker(_make_agent_repo(candidate.repo_dir))
    subprocess.run(["git", "commit", "-qm", "the body"], cwd=candidate.repo_dir, check=True)  # its marker is no new module
    (candidate.repo_dir / "change.py").write_text("value = 1\n")
    subprocess.run(["git", "add", "change.py"], cwd=candidate.repo_dir, check=True)
    (candidate.repo_dir / "change.py").write_text("value = (\n")
    result = _gate(candidate, skip_advisory_pre_review=True)
    assert "syntax errors" not in str((result or {}).get("message", "")) and calls == ["tests"], result


@pytest.mark.parametrize("choice, status", [
    ({"preflight_reviewer": "api-scout"}, "not_performed"),
    ({}, "not_performed"),
    ({"skip_advisory_pre_review": True}, "skipped"),
])
def test_a_failed_suite_blocks_every_commit_before_any_look(candidate, monkeypatch, choice, status):
    calls = []
    _suite(monkeypatch, calls, error="failed targeted suite")
    _look(monkeypatch, calls)
    result = _gate(candidate, **choice)
    assert result["block_reason"] == "tests_preflight_blocked" and calls == ["tests"]
    assert candidate._commit_preflight["status"] == status
    # The refusal carries the failures; it offers no way around the gate.
    assert "failed targeted suite" in result["message"]
    assert "skip_tests" not in result["message"] and "OUROBOROS_PRE_PUSH_TESTS" not in result["message"]
    assert "neither reviewed nor committed" in result["message"]


def test_under_cyber_pro_the_red_preflight_text_says_the_panel_goes_on(monkeypatch):
    """The same refusal text is the Cyber Pro warning and override record: there the panel continues, so the
    text never says the candidate was neither reviewed nor committed."""
    monkeypatch.setattr(git, "cyber_review_authority", lambda: True)
    message = git._tests_preflight_block_message(False, "failed targeted suite")
    assert "failed targeted suite" in message and "continues to the review panel" in message
    assert "neither reviewed nor committed" not in message


@pytest.mark.parametrize("cyber", [False, True])
@pytest.mark.parametrize("free, left", [(1 << 29, ""), (12 << 30, "worker exit unconfirmed")])
def test_managed_resolution_memory_stop_reaches_the_review_status_preview(monkeypatch, free, left, cyber):
    from ouroboros.preflight_diagnosis import lane_block
    from ouroboros.process_overload import MemberMemory, OverloadStop
    from ouroboros.review_state_records import CommitAttemptRecord
    from ouroboros.review_status_projection import _review_status_attempt_payload

    monkeypatch.setattr(git, "cyber_review_authority", lambda: cyber)
    stop = OverloadStop("low memory", 32 << 30, 6 << 30, free, 2 << 30, MemberMemory(7, 5 << 30, "worker"))
    _, diagnosis = lane_block("the parallel-12 pass", left, stop, git.MAX_TEST_OUTPUT)
    message = git._tests_preflight_block_message(True, diagnosis)
    attempt = CommitAttemptRecord("t", "resolve", "blocked", block_details=message)
    preview = _review_status_attempt_payload(attempt)["block_details_preview"]
    assert all(fact in preview for fact in ("PREFLIGHT_MEMORY_STOP", "parallel-12", "32.0 GiB", f"{free / 1024**3:.1f} GiB",
                                             "Free memory or reduce OUROBOROS_PREFLIGHT_TEST_WORKERS."))
    if left:
        assert "critical pressure" in preview and "PREFLIGHT_CONTAINMENT_FAILED" in preview
        assert all(fact in message for fact in (left, "start time", "command line"))
    assert all(fact in message for fact in (diagnosis, "skip_tests", "OUROBOROS_PRE_PUSH_TESTS"))
    assert ("rollback" in message) is not cyber


def test_the_authors_request_reaches_the_seats_whole_even_when_a_module_is_not_run(candidate, monkeypatch):
    """Every requested module as supplied (one the preflight cannot run included) and an all-default request
    are kept as the author's words."""
    from ouroboros.test_selection import bind_commit_test_request

    _suite(monkeypatch, [])
    assert bind_commit_test_request(candidate, {"extra_tests": ["docs/notes.md"], "test_reason": "docs only"}) == ""
    _gate(candidate, skip_tests=True, staged=_staged(candidate.repo_dir))
    assert candidate._preflight_execution["author_request"] == {
        "skip_tests": True, "extra_tests": ["docs/notes.md"], "full_tests": False, "test_reason": "docs only"}
    assert bind_commit_test_request(candidate, {}) == ""
    _gate(candidate, skip_tests=False, staged=_staged(candidate.repo_dir))
    assert candidate._preflight_execution["author_request"] == {
        "skip_tests": False, "extra_tests": [], "full_tests": False, "test_reason": ""}


def _head_tree(repo):
    """The bound candidate: HEAD and the staged tree."""
    return tuple(subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
                 for args in (("rev-parse", "HEAD"), ("write-tree",)))


def _staged(repo):
    """The fingerprint the commit gate hands its tests exhibit: the binding of that HEAD and tree."""
    head, tree = _head_tree(repo)
    return {"binding": {"parents": [head], "tree_sha": tree}}


def _recorded_run(ctx, command, *, at, returncode=0, without_worktree=False, task=None, result=None):
    """One ``scripts/safe_test.py`` run of this task as its writers leave it: the Git recipe of the checkout as
    it is now (``test_evidence.source_evidence``), the owner and result records."""
    import pathlib
    import tempfile

    from ouroboros import test_evidence

    parent = test_evidence.task_evidence_parent(ctx.drive_root, task or ctx.task_id)
    parent.mkdir(parents=True, exist_ok=True)
    run = pathlib.Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    source = test_evidence.source_evidence(ctx.repo_dir, run / "source")
    if without_worktree:  # a record written before the tested working tree was recorded
        source.pop("worktree")
        test_evidence.write_record(run / "source" / "source.json", source)
    test_evidence.write_record(run / "owner.json", {"command": command})
    test_evidence.write_record(run / "result.json", result or {
        "command": command, "returncode": returncode, "containment_error": "", "launch_error": "", "stopped": "",
        "execution": "executed", "scratch": str(run / "scratch"), "elapsed_seconds": 2.5})
    os.utime(run / "owner.json", (at, at))
    return run


def test_a_skipped_gate_shows_this_works_runs_on_its_bytes_and_counts_the_rest(candidate, monkeypatch):
    """``skip_tests``: the gate's runner is never entered and the proof status stays NOT_RUN, yet every seat
    reads this task's own recorded runs on the staged candidate's bytes in full and the others as one count
    (how many, how many red, how many not related), with the author's request as the author's words. Locations
    and credentials of the record are masked; no observation becomes a proof, a tests fact or a receipt."""
    from ouroboros.preflight_receipts import execution_section

    calls = []
    _suite(monkeypatch, calls)
    repo = candidate.repo_dir
    command = ["python", str(repo / "scripts" / "run_tests.py"), "https://bot:hunter2secret@example.com/x"]
    _recorded_run(candidate, command, at=1_000)  # on the staged bytes
    (repo / "change.py").write_text("value = 3\n", encoding="utf-8")  # an unstaged edit the commit does not take
    _recorded_run(candidate, command, at=2_000, returncode=1)
    (repo / "change.py").write_text("value = 2\n", encoding="utf-8")
    _recorded_run(candidate, command, at=3_000, without_worktree=True)
    candidate._commit_test_words = {"extra_tests": [], "full_tests": False, "test_reason": ""}

    assert _gate(candidate, skip_tests=True, staged=_staged(repo)) is None and calls == []

    exhibit = candidate._preflight_execution
    assert (exhibit["status"], exhibit["reason"]) == ("not_run", "skipped by the author (skip_tests)")
    same, others = exhibit["observed"]
    assert (same["relation"], same["exit"], same["containment"], same["seconds"]) == ("same_bytes", 0, "clean", 2.5)
    assert "cases" not in same
    assert same["tested"]["tree"] == _head_tree(repo)[1]
    assert same["evidence"].startswith("task_results/artifacts/inline-task/source_handles/test-evidence/run-")
    assert others == {"source": "host_test_runs", "outcome": "counted", "runs": 2, "nonzero_exit": 1, "no_exit": 0,
                      "unrelated": 1, "unreadable": 0}
    assert "<repository>" in same["command"] and str(repo) not in json.dumps(exhibit)
    assert "hunter2secret" not in json.dumps(exhibit)
    assert exhibit["author_request"] == {"skip_tests": True, "extra_tests": [], "full_tests": False, "test_reason": ""}
    section = execution_section(exhibit)
    assert "NOT_RUN" in section and section.count("A recorded run") == 1
    assert commit_gate._review_tests_facts(candidate, None) == {"policy": "NOT_RUN", "result": "unknown"}
    assert not (candidate.drive_root / "state" / "preflight_receipts").exists()

    # A lookup that fails is a named gap, never "no runs".
    parent = same["evidence"].rsplit("/", 1)[0]
    (candidate.drive_root / parent).rename(candidate.drive_root / (parent + "-aside"))
    (candidate.drive_root / parent).write_text("not a folder", encoding="utf-8")
    assert _gate(candidate, skip_tests=True, staged=_staged(repo)) is None
    [gap] = candidate._preflight_execution["observed"]
    assert (gap["source"], gap["outcome"], gap["task"]) == ("host_test_runs", "unreadable", "inline-task")
    assert "could not be read" in execution_section(candidate._preflight_execution)


def test_the_compact_exhibit_counts_the_recorded_runs_and_keeps_the_gates_lines_and_the_authors_words(
        candidate, monkeypatch):
    """The packet fit ladder's compact form: the runs on the candidate's bytes and the counted others become one
    counted line under one fit note (no command, no address), a task that could not be listed stays named, an
    all-default request is left out and a request that says something stays whole; the gate's own lines and the
    full form are untouched, and an exhibit with nothing to count is the same in both forms."""
    from ouroboros import test_evidence
    from ouroboros.preflight_receipts import _host_run_lines, _request_lines, execution_section

    _suite(monkeypatch, [])
    repo = candidate.repo_dir
    candidate.task_metadata = {**(candidate.task_metadata or {}), "root_task_id": "root-task"}
    unlisted = test_evidence.task_evidence_parent(candidate.drive_root, "root-task")
    unlisted.parent.mkdir(parents=True)
    unlisted.write_text("not a folder", encoding="utf-8")  # the root task's evidence cannot be listed: a named gap
    command = ["python", str(repo / "scripts" / "run_tests.py"), "tests/test_x.py"]
    _recorded_run(candidate, command, at=1_000)  # on the staged bytes, green
    _recorded_run(candidate, command, at=2_000, returncode=1)  # on the staged bytes, red
    (repo / "change.py").write_text("value = 3\n", encoding="utf-8")
    _recorded_run(candidate, command, at=3_000, returncode=1)  # other bytes: counted
    (repo / "change.py").write_text("value = 2\n", encoding="utf-8")
    candidate._commit_test_words = {"extra_tests": [], "full_tests": False, "test_reason": ""}
    _gate(candidate, skip_tests=True, staged=_staged(repo))
    exhibit = candidate._preflight_execution
    green, red, others, gap = exhibit["observed"]
    assert (green["exit"], red["exit"], others["runs"], gap["task"]) == (0, 1, 1, "root-task")
    full, compact = execution_section(exhibit), execution_section(exhibit, compact=True)
    # The full form: every entry's own lines and the author's request, as rendered before this form existed.
    assert all("\n".join(_host_run_lines(entry)) in full for entry in exhibit["observed"])
    assert full.endswith("\n" + _request_lines(exhibit["author_request"])[0]) and full.count("A recorded run") == 2
    assert "FIT NOTE" not in full
    # The compact form: the gate's lines as they are, each run counted once, the gap named, no command or address.
    assert compact.split("\nFIT NOTE")[0] == full.split("\nRecorded by")[0] and compact.count("FIT NOTE") == 1
    assert "2 on this candidate's bytes (1 exited 0; 1 with a known non-zero exit; 0 recorded no exit)" in compact
    assert "other recorded runs: 1 in all; 1 with a known non-zero exit" in compact
    assert "\n".join(_host_run_lines(gap)) in compact and '"root-task"' in compact
    for absent in ("A recorded run", "Command:", "run_tests.py", "task_results/", "<repository>",
                   "The author's test request"):
        assert absent not in compact
    # A request that says something is the author's words, whole, in both forms.
    candidate._commit_test_words = {"extra_tests": [], "full_tests": False, "test_reason": "ran the focused module"}
    _gate(candidate, skip_tests=True, staged=_staged(repo))
    request = _request_lines(candidate._preflight_execution["author_request"])[0]
    assert '"ran the focused module"' in request
    assert execution_section(candidate._preflight_execution, compact=True).endswith("\n" + request)
    # Nothing to count and a request with words: the compact form is the full form.
    bare = {key: value for key, value in candidate._preflight_execution.items() if key != "observed"}
    assert execution_section(bare, compact=True) == execution_section(bare)


def test_the_gate_reads_every_task_this_work_records_under_and_a_standalone_exhibit_reads_none(candidate, monkeypatch):
    """A run recorded under the bound copy's owner (the root task) is this work's too and is shown once; an exhibit
    built without the gate's staged candidate (a standalone review) reads no recorded run."""
    from ouroboros.preflight_receipts import execution_exhibit

    _suite(monkeypatch, [])
    candidate.task_metadata = {**(candidate.task_metadata or {}), "root_task_id": "root-task"}
    _recorded_run(candidate, ["python", "-m", "pytest"], at=1_000, task="root-task")
    assert _gate(candidate, skip_tests=True, staged=_staged(candidate.repo_dir)) is None
    [run] = candidate._preflight_execution["observed"]
    assert run["source"] == "host_test_run" and "/root-task/" in run["evidence"]
    assert "observed" not in execution_exhibit(candidate, otherwise="a standalone review")


def test_a_run_before_a_new_file_was_staged_is_on_the_candidates_bytes_and_an_edit_is_not(candidate):
    """The working copy's tree recorded before the command decides: a run that read a new, still untracked file
    the commit then stages is on the candidate's bytes; a later edit the commit does not take is a difference."""
    from ouroboros import test_evidence

    repo = candidate.repo_dir
    (repo / "test_new.py").write_text("def test_new():\n    pass\n", encoding="utf-8")
    before = test_evidence.source_evidence(repo, candidate.drive_root / "probe" / "before")
    subprocess.run(["git", "add", "test_new.py"], cwd=repo, check=True)
    assert before["untracked"] and test_evidence.run_relation(before, *_head_tree(repo))["relation"] == "same_bytes"
    (repo / "test_new.py").write_text("def test_new():\n    assert False\n", encoding="utf-8")
    edited = test_evidence.source_evidence(repo, candidate.drive_root / "probe" / "edited")
    assert test_evidence.run_relation(edited, *_head_tree(repo))["differs"] == ["working tree"]
    failed = {**before, "worktree": {"tree": None, "error": "OSError: denied"}}
    assert test_evidence.run_relation(failed, *_head_tree(repo)) == {
        "relation": "unverified", "why": "the working tree could not be recorded (OSError: denied)"}


def test_a_run_is_shown_by_what_its_record_states(candidate, monkeypatch):
    """A command that never started has no exit; one whose process was created before its setup failed is
    attempted, outcome unknown, never "did not start"; after a timeout the status is the supervisor's, never the
    command's exit; containment is shown only when its record states one."""
    from ouroboros.preflight_receipts import execution_section

    _suite(monkeypatch, [])
    command = ["python", "-m", "pytest"]
    unstarted = {"command": command, "returncode": 2, "containment_error": "command not started",
                 "launch_error": "", "stopped": "", "execution": "not_run", "scratch": "/nowhere"}
    _recorded_run(candidate, command, at=1_000, result=unstarted)
    _recorded_run(candidate, command, at=2_000, result={"command": command, "returncode": 0})
    _recorded_run(candidate, command, at=3_000, result={**unstarted, "execution": "attempted",
                                                         "launch_error": "OSError: lifeline not attached"})
    _recorded_run(candidate, command, at=4_000, result={**unstarted, "execution": "executed", "stopped": "timeout",
                                                         "returncode": 124, "containment_error": ""})
    _gate(candidate, skip_tests=True, staged=_staged(candidate.repo_dir))
    not_started, silent, attempted, stopped = candidate._preflight_execution["observed"]
    assert not_started["outcome"] == "not_started" and "exit" not in not_started
    assert silent["exit"] == 0 and "containment" not in silent
    assert attempted["outcome"] == "attempted" and "exit" not in attempted and "supervisor_status" not in attempted
    assert (stopped["outcome"], stopped["supervisor_status"]) == ("stopped", 124) and "exit" not in stopped
    section = execution_section(candidate._preflight_execution)
    assert "exit 2" not in section and section.count("the command did not start") == 1
    assert "its process was created and setup then failed" in section and "exit 124" not in section
    assert "the supervisor's status 124" in section


def test_a_command_keeps_its_arguments_and_hides_a_secret_flags_value(candidate, monkeypatch):
    """A command is shown element by element: an ordinary ``tests/test_x.py -k name``, a flag after an
    ordinary one, a long or one-letter option after a secret-named flag (``--token --verbose``, ``--token -v``),
    the operand after a negated switch (``--no-token tests/test_y.py``) and a longer sibling of a private root
    reach the seats; a ``--password VALUE`` (a VALUE that starts with a dash too), ``--token=VALUE``, the value
    after two secret-named flags in a row, and an element ``NAME=value`` with a secret's name (however short)
    never do; a path under the data root or the user's home is a marker, attached to an option too
    (``-I<home>/include``), in the command and in the run's diagnosis, where a secret-named assignment (after
    dashes, or quoted with a space) is hidden too. The author's reason passes the same path markers."""
    import pathlib
    import shlex

    _suite(monkeypatch, [])
    interpreter = str(candidate.drive_root / "venv" / "bin" / "python")
    private = str(pathlib.Path.home() / "Downloads" / "case.py")
    sibling = f"-I{pathlib.Path.home()}sibling/include"  # not the home directory: shown as it is
    command = [interpreter, "scripts/run_tests.py", "--password", "plainvalue42", "--token=othervalue42",
               "--token", "--password", "pairedvalue42", "EXAMPLE_TOKEN=zqv1", "-k", "token=zqv2", "--verbose", "keep_me",
               "--token", "--verbose", "--password", "-dashzqv4", "--token", "-v", "--no-token", "tests/test_y.py",
               f"-I{pathlib.Path.home() / 'include'}", sibling, private, "tests/test_x.py", "-k", "name"]
    _recorded_run(candidate, command, at=1_000, result={
        "command": command, "returncode": 2, "execution": "executed", "stopped": "", "launch_error": "",
        "containment_error": f'left {private} with API_TOKEN=zqs3 API_KEY="zqs5 tailzq5" --password=zqs6',
        "scratch": "/nowhere"})
    candidate._commit_test_words = {"extra_tests": [], "full_tests": False,
                                      "test_reason": f"ran {candidate.repo_dir}/tests/test_x.py and {private}"}
    _gate(candidate, skip_tests=True, staged=_staged(candidate.repo_dir))
    exhibit = candidate._preflight_execution
    [run] = exhibit["observed"]
    for value in ("plainvalue42", "othervalue42", "pairedvalue42", "zqv1", "zqv2", "zqs3", "zqv4", "zqs5", "tailzq5",
                  "zqs6"):
        assert value not in json.dumps(exhibit), value
    sep = os.sep  # the masker replaces the root and keeps the rest of the element as written
    assert run["command"].startswith(f"'<data root>{sep}venv{sep}bin{sep}python' scripts/run_tests.py --password ")
    assert " --token --password " in run["command"] and "EXAMPLE_TOKEN=" in run["command"]
    assert (" -k 'token=***REDACTED***' --verbose keep_me --token --verbose --password '***REDACTED***' --token -v"
            f" --no-token tests/test_y.py '-I<home>{sep}include' " + shlex.quote(sibling)
            + f" '<home>{sep}Downloads{sep}case.py' "
            ) in run["command"]
    assert run["command"].endswith(" tests/test_x.py -k name")
    assert {"<data root>", "<home>"} <= set(run["masked_locations"])
    assert run["containment"] == (f"left <home>{sep}Downloads{sep}case.py with API_TOKEN=***REDACTED*** API_KEY=***REDACTED***"
                                  " --password=***REDACTED***")
    assert exhibit["author_request"]["test_reason"] == (f"ran <repository>/tests/test_x.py and <home>{sep}Downloads"
                                                        f"{sep}case.py")
    assert str(candidate.repo_dir) not in json.dumps(exhibit) and private not in json.dumps(exhibit)


def test_a_record_of_an_unexpected_shape_is_counted_and_never_hides_the_others(candidate, monkeypatch):
    """A source record whose working tree is not an object, or a run whose records name no command, is one
    "could not be read" count; the gate goes on and the run on these bytes is still shown."""
    from ouroboros import test_evidence
    from ouroboros.preflight_receipts import execution_section

    _suite(monkeypatch, [])
    command = ["python", "-m", "pytest"]
    _recorded_run(candidate, command, at=1_000)
    damaged = _recorded_run(candidate, command, at=2_000)
    record = json.loads((damaged / "source" / "source.json").read_text(encoding="utf-8"))
    test_evidence.write_record(damaged / "source" / "source.json", {**record, "worktree": "not an object"})
    nameless = _recorded_run(candidate, command, at=3_000)
    (nameless / "owner.json").write_text("{", encoding="utf-8")
    (nameless / "result.json").write_text("[]", encoding="utf-8")
    assert _gate(candidate, skip_tests=True, staged=_staged(candidate.repo_dir)) is None
    shown, counted = candidate._preflight_execution["observed"]
    assert shown["relation"] == "same_bytes"
    assert (counted["runs"], counted["unreadable"]) == (2, 2), "an unreadable run is one of the runs in all"
    assert "2 in all" in execution_section(candidate._preflight_execution)
    assert "2 could not be read" in execution_section(candidate._preflight_execution)


def test_runs_with_no_exit_are_counted_as_such_and_one_unreadable_store_keeps_the_others(candidate, monkeypatch):
    """A run killed with its supervisor (its owner record and no result) on other bytes is counted as having no
    exit, never under the known non-zero exits; an unreadable run is one of the runs in all; a red run whose source
    record cannot be read keeps its known exit and is counted once, its relation not established. A task's evidence
    that cannot be listed is a gap named by its task while the other task's runs stay; a gap is never counted as a
    run."""
    from ouroboros.preflight_receipts import execution_section, exhibit_summary

    _suite(monkeypatch, [])
    command = ["python", "-m", "pytest"]
    candidate.task_metadata = {**(candidate.task_metadata or {}), "root_task_id": "root-task"}
    _recorded_run(candidate, command, at=1_000, task="root-task")  # on the staged bytes
    killed = _recorded_run(candidate, command, at=2_000, task="root-task")
    (killed / "result.json").unlink()
    red = _recorded_run(candidate, command, at=3_000, task="root-task", returncode=1)
    unreadable = _recorded_run(candidate, command, at=4_000, task="root-task")
    (unreadable / "result.json").write_text("{", encoding="utf-8")
    sourceless = _recorded_run(candidate, command, at=5_000, task="root-task", returncode=7)
    (sourceless / "source" / "source.json").write_text("{", encoding="utf-8")
    for run in (killed, red):  # both ran on other bytes: their working tree differs from the staged one
        source = json.loads((run / "source" / "source.json").read_text(encoding="utf-8"))
        source["worktree"]["tree"] = "0" * 40
        (run / "source" / "source.json").write_text(json.dumps(source), encoding="utf-8")
    from ouroboros import test_evidence

    own = test_evidence.task_evidence_parent(candidate.drive_root, candidate.task_id)
    own.parent.mkdir(parents=True, exist_ok=True)
    own.write_text("not a folder", encoding="utf-8")
    assert _gate(candidate, skip_tests=True, staged=_staged(candidate.repo_dir)) is None
    shown, counted, gap = candidate._preflight_execution["observed"]
    assert shown["relation"] == "same_bytes"
    assert {key: counted[key] for key in ("runs", "nonzero_exit", "no_exit", "unrelated", "unreadable")} == {
        "runs": 4, "nonzero_exit": 2, "no_exit": 1, "unrelated": 1, "unreadable": 1}
    assert (gap["outcome"], gap["task"]) == ("unreadable", "inline-task")
    section = execution_section(candidate._preflight_execution)
    assert "2 with a known non-zero exit; 1 recorded no exit" in section and '"inline-task"' in section
    assert exhibit_summary(candidate._preflight_execution)["observed_runs"] == 5
    # A counted entry read back without a number is unknown, in the author summary as for the seats.
    malformed = {"status": "not_run", "observed": [{"source": "host_test_runs", "outcome": "counted", "runs": None}]}
    assert exhibit_summary(malformed)["observed_runs"] == "unknown"
    assert "an unknown number in all" in execution_section(malformed)


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="mode 0 denies a folder only to a POSIX non-root")
def test_a_run_folder_the_filesystem_denies_is_one_unreadable_run_beside_a_sound_one(candidate, monkeypatch):
    """A run folder whose ``owner.json`` cannot be examined for a reason other than absence is one unreadable run,
    never dropped and never attributed, and the sound run beside it is still shown; a folder with no owner record
    is no ``safe_test`` run and is not read."""
    from ouroboros import test_evidence

    _suite(monkeypatch, [])
    command = ["python", "-m", "pytest"]
    _recorded_run(candidate, command, at=1_000)
    denied = _recorded_run(candidate, command, at=2_000)
    (denied.parent / "run-of-another-owner").mkdir()
    denied.chmod(0)
    try:
        runs = test_evidence.recorded_runs(denied.parent)
        assert _gate(candidate, skip_tests=True, staged=_staged(candidate.repo_dir)) is None
    finally:
        denied.chmod(0o700)
    assert len(runs) == 2 and [run["run"] for run in runs if "unreadable" in run] == [denied]
    shown, counted = candidate._preflight_execution["observed"]
    assert shown["relation"] == "same_bytes"
    assert (counted["runs"], counted["unreadable"]) == (1, 1)


def test_what_this_calls_tests_did_is_decided_after_the_runner_returns(candidate, monkeypatch):
    """The author handback uses this runner's observation, not an evidence folder or the frozen wave's result."""
    from ouroboros.preflight_inventory import record_failed_attempt
    from ouroboros.preflight_receipts import exhibit_handback

    frozen = {"preflight_execution": {"status": "passed"}}

    def label():
        return exhibit_handback(frozen, candidate)["tests_exhibit"]["tests_this_call"]

    monkeypatch.setenv("OUROBOROS_PRE_PUSH_TESTS", "0")  # review_helpers' own disabled branch, before any lane
    assert _gate(candidate) is None
    assert label() == "not run: the suite is disabled or no lane applies"
    assert _gate(candidate, skip_tests=True) is None
    assert label() == "skipped by the author"

    def blocked(name, execution=None, lanes=()):
        def run(ctx, **kw):
            evidence = candidate.drive_root / f"run-{name}"
            evidence.mkdir(exist_ok=True)
            ctx._preflight_test_evidence = str(evidence)
            if execution is not None:
                record_failed_attempt(ctx, None, None, None, {"path": evidence, "execution": execution, "lanes": lanes})
            return f"⚠️ PRE_PUSH_TEST_ERROR: {name}"
        monkeypatch.setattr(git, "_run_review_preflight_tests", run)
        assert _gate(candidate)["block_reason"] == "tests_preflight_blocked"
        assert exhibit_handback(frozen, candidate)["tests_exhibit"]["status"] == "passed"
        return label()

    assert blocked("real red", "executed", [{"lane": "pytest", "returncode": 1}]) == "ran"
    unknown = "unknown: the runner did not establish whether a lane process started"
    assert blocked("real red") == unknown  # both the evidence pointer and its matching row are unchanged
    assert blocked("no new row") == unknown  # the preceding red row names another run
    assert blocked("PREFLIGHT_CANDIDATE_ASSEMBLY", "not_run") == "not run: the runner failed before starting a lane"
    assert blocked("first lane start unknown", "attempted") == unknown
    assert blocked("empty collection", "executed", [{"lane": "pytest", "returncode": 5}]).startswith("interrupted:")

    def runner(action, receipt=None):
        def run(ctx, **kw):
            ctx._preflight_test_evidence = str(candidate.drive_root / f"run-{action}-{receipt is not None}")
            ctx._preflight_tests_passed = True
            ctx._preflight_test_disclosure = {"type": "preflight_test_proof", "action": action,
                                              "evidence": ctx._preflight_test_evidence,
                                              **({"receipt": receipt} if receipt else {})}
        return run

    monkeypatch.setattr(git, "_run_review_preflight_tests", runner("reused"))
    assert _gate(candidate) is None
    assert label() == "not run: an earlier run of this process already covers the candidate"
    monkeypatch.setattr(git, "_run_review_preflight_tests", runner("reused", receipt={"status": "reused"}))
    assert _gate(candidate) is None
    assert label() == "not run: an unsigned durable receipt already covers the candidate"
    monkeypatch.setattr(git, "_run_review_preflight_tests", runner("created"))
    monkeypatch.setattr(git, "_managed_candidate_needs_proof", lambda ctx: True)
    assert _gate(candidate, skip_tests=True) is None
    assert label() == "forced despite skip_tests"
    monkeypatch.setattr(git, "_managed_candidate_needs_proof", lambda ctx: False)
    _stage_marker(_make_agent_repo(candidate.repo_dir))
    (candidate.repo_dir / "change.py").write_text("value = (\n", encoding="utf-8")
    subprocess.run(["git", "add", "change.py"], cwd=candidate.repo_dir, check=True)
    assert _gate(candidate)["block_reason"] == "preflight" and label() == "not started"
    assert exhibit_handback(frozen)["tests_exhibit"]["tests_this_call"] == "not run in this call"


def test_the_handback_follows_the_waves_own_record(candidate, monkeypatch):
    """A replayed or collected wave's handback summarizes the exhibit frozen in its record, never this call's
    context; a record without one says unobserved; a task's evidence the seats were told could not be listed is
    in ``gaps`` (only when there is one), never a run; a malformed optional seat row is left out while the exhibit
    and the rest stay; a read-only readback says this call ran no tests."""
    from ouroboros import review_ledger
    from ouroboros.preflight_receipts import exhibit_handback

    frozen = {"status": "not_run", "reason": "skipped by the author (skip_tests)", "observed": [
        {"source": "host_test_run", "relation": "same_bytes", "outcome": "exited", "exit": 1, "command": "x"},
        {"source": "host_test_runs", "outcome": "counted", "runs": 3, "nonzero_exit": 1, "no_exit": 1,
         "unrelated": 0, "unreadable": 1},
        {"source": "host_test_runs", "outcome": "unreadable", "task": "root-task", "why": "PermissionError"},
        {"source": "review_preparation", "outcome": "finding", "message": "m"}]}
    records = {"rl-replayed": {"preflight_execution": frozen, "rows": [None]}, "rl-legacy": {"rows": []}}
    monkeypatch.setattr(review_ledger, "load_record", lambda _root, record_id: records[record_id])
    candidate._preflight_execution = {"status": "passed", "observed": []}  # this call's context, not the wave's
    candidate._commit_tests_this_call = "skipped by the author"
    _, replayed = commit_gate._recorded_review(candidate, SimpleNamespace(review_record_id="rl-replayed"))
    assert "seat_verdicts" not in replayed
    assert replayed["tests_exhibit"] == {
        "author_request": "unrecorded",
        "status": "not_run", "reason": "skipped by the author (skip_tests)", "observed_runs": 4,
        "tests_this_call": "skipped by the author", "gaps": [frozen["observed"][2]], "observed": [
            {"source": "host_test_run", "relation": "same_bytes", "outcome": "exited", "exit": 1},
            {"source": "host_test_runs", "outcome": "counted", "runs": 3, "nonzero_exit": 1, "no_exit": 1,
             "unrelated": 0, "unreadable": 1}]}
    _, legacy = commit_gate._recorded_review(candidate, SimpleNamespace(review_record_id="rl-legacy"))
    assert legacy["tests_exhibit"] == {
        "status": "unobserved", "author_request": "unrecorded", "observed_runs": 0, "observed": [],
        "tests_this_call": "skipped by the author"}
    assert exhibit_handback(records["rl-replayed"])["tests_exhibit"]["tests_this_call"] == "not run in this call"


def _stored_exhibit_handbacks(candidate, monkeypatch, frozen):
    """The author's ``tests_exhibit`` of a settled record holding ``frozen``: read back by reference
    (``commit_readback_text``), then in a commit call's own handback (``_recorded_review``) that skipped its tests."""
    from types import SimpleNamespace

    from ouroboros import review_ledger, review_waiting

    record = {"record_id": "rl-stored", "task_id": candidate.task_id, "surface": "change", "state": "settled",
              "rows": [], "preflight_execution": frozen}
    monkeypatch.setattr(review_ledger, "load_record", lambda _root, _record_id: record)
    monkeypatch.setattr(review_ledger, "open_additional_seats", lambda _record: [])
    monkeypatch.setattr(review_waiting, "shown_outcomes", lambda *_a: "shown")
    monkeypatch.setattr(review_waiting, "publish_delivery", lambda _ctx, text, *_a, **_k: text)
    monkeypatch.setattr(commit_gate, "allowance_field", lambda *_a, **_k: {})
    monkeypatch.setattr(commit_gate, "_read_only_why", lambda *_a: "the index no longer holds the bytes it reviewed")
    attempt = SimpleNamespace(task_id=candidate.task_id, tool_name="commit_reviewed", repo_key="k", attempt=1,
                              review_record_id="rl-stored",
                              pre_review_fingerprint="f")
    text = commit_gate.commit_readback_text(candidate, attempt, record, {}, {"state": "settled", "rows": []}, "Read")
    payload = json.loads(text[text.index("{"):])
    assert payload["review_reference"]["review_record_id"] == "rl-stored"
    assert "skip_tests" in text.split("\n", 1)[0]
    candidate._commit_tests_this_call = "skipped by the author"
    _, handback = commit_gate._recorded_review(candidate, attempt)
    return payload["tests_exhibit"], handback["tests_exhibit"]


def test_the_author_can_recover_the_waves_test_choices_on_both_returns(tmp_path, monkeypatch):
    """A masked request is neither proof nor the current call's settings, even on a passing wave."""
    from ouroboros.preflight_receipts import with_author_request

    candidate = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data", task_id="inline-task")
    module = "tests/test_indirect.py"
    private = str(candidate.repo_dir / "notes.txt")
    candidate._commit_test_words = {"extra_tests": [module, private], "test_reason": "long rationale " * 800}
    frozen = with_author_request({"status": "passed"}, candidate, skip_tests=True)
    candidate._commit_test_words = {"full_tests": True}
    frozen["author_request"]["future_key"] = "private detail"
    for result in _stored_exhibit_handbacks(candidate, monkeypatch, frozen):
        request = result["author_request"]
        assert result["status"] == "passed" and request["skip_tests"] is True and request["full_tests"] is False
        assert request["extra_tests"] == [module, f"<repository>{os.sep}notes.txt"]
        assert request["test_reason_at"] == "preflight_execution.author_request.test_reason"
        assert "long rationale" not in str(result) and "private detail" not in str(result)
    full = with_author_request({"status": "not_run"}, candidate, skip_tests=False)
    malformed = {"author_request": {"skip_tests": "false", "extra_tests": [None], "full_tests": True}}
    for result in _stored_exhibit_handbacks(candidate, monkeypatch, full):
        assert result["author_request"]["full_tests"] is True and result["author_request"]["skip_tests"] is False
    for result in _stored_exhibit_handbacks(candidate, monkeypatch, malformed):
        assert result["author_request"] == "unrecorded"


@pytest.mark.parametrize("observed, runs", [(5, "unknown"), ("not a list", "unknown"), ([
    {"source": "host_test_run", "relation": "same_bytes", "outcome": "exited", "exit": 0, "command": "x"}], 1)])
def test_a_stored_exhibit_whose_observations_are_not_a_list_keeps_the_reference(candidate, monkeypatch, observed, runs):
    """A settled record whose frozen ``observed`` is not a list reads back by reference and in the wave feedback
    with its reference, status and reason and an unknown count of runs; a list is summarized as always."""
    frozen = {"status": "not_run", "reason": "skipped by the author (skip_tests)", "observed": observed}
    read, handed = _stored_exhibit_handbacks(candidate, monkeypatch, frozen)
    summary = {"status": "not_run", "reason": "skipped by the author (skip_tests)", "observed_runs": runs,
               "author_request": "unrecorded",
               "observed": [] if runs == "unknown" else [
                   {"source": "host_test_run", "relation": "same_bytes", "outcome": "exited", "exit": 0}]}
    assert read == {**summary, "tests_this_call": "not run in this call"}
    assert handed == {**summary, "tests_this_call": "skipped by the author"}


_PASSED_GATE = {"status": "passed", "authenticity": "unsigned", "evidence": "executed", "lanes": ["node", "pytest"],
                "tested": {"head": "a" * 40, "tree": "b" * 40, "index_tree": "c" * 40}}


@pytest.mark.parametrize("frozen, covered", [
    ({"tier": "selected", "rule": "floor, direct importers and widening", "files": ["tests/test_a.py"],
      "omitted_files": 812, "node_lane": {"web_test_files": 6, "scope": "floor"}},
     {"tier": "selected", "node_lane": {"scope": "floor", "web_test_files": 6}}),
    ({"tier": "full", "node_lane": {"web_test_files": 214, "scope": "every"}},
     {"tier": "full", "node_lane": {"scope": "every", "web_test_files": 214}}),
    ({"tier": "selected", "lanes": ["pytest"], "node_lane": {"web_test_files": 0, "scope": "none"}},
     {"tier": "selected", "node_lane": {"scope": "none", "web_test_files": 0}}),
    ({"tier": "full"}, {"tier": "full", "node_lane": "unrecorded"}),
    ({}, {"tier": "unrecorded", "node_lane": "unrecorded"}),
], ids=["selected-floor", "full-every", "no-web-tests", "before-node-scope", "before-tier"])
def test_a_passed_exhibit_hands_the_author_the_tier_and_node_scope_its_seats_were_shown(candidate, monkeypatch, frozen,
                                                                                          covered):
    """Handback and readback preserve the frozen tier and Node scope.
    Missing facts stay unrecorded in the author's summary and the seats' text."""
    from ouroboros.preflight_receipts import execution_section

    exhibit = {**_PASSED_GATE, **frozen}
    read, handed = _stored_exhibit_handbacks(candidate, monkeypatch, exhibit)
    for summary in (read, handed):
        assert summary["status"] == "passed" and {key: summary[key] for key in covered} == covered, summary
    rendered = execution_section(exhibit)
    gate = next(line for line in rendered.splitlines() if "hermetic test gate" in line)
    node = next(line for line in rendered.splitlines() if "Node lane" in line)
    if covered["tier"] == "unrecorded":
        assert "not recorded" in gate and "full" not in gate
    else:
        assert covered["tier"] in gate
    assert ("not recorded" in node) == (covered["node_lane"] == "unrecorded")


def test_extra_tests_of_a_wrong_type_is_an_argument_error_and_a_list_keeps_its_order(candidate):
    """A scalar ``extra_tests`` gets the typed argument error before anything is staged; a valid list reaches the
    reviewers in the order the author supplied it, a module the preflight cannot run included."""
    from ouroboros.test_selection import bind_commit_test_request

    for scalar in (True, 5):
        assert bind_commit_test_request(candidate, {"extra_tests": scalar, "test_reason": "why"}).startswith(
            "⚠️ TOOL_ARG_ERROR: extra_tests must be a list")
    (candidate.repo_dir / "tests").mkdir()
    (candidate.repo_dir / "tests" / "test_b.py").write_text("def test_b():\n    pass\n", encoding="utf-8")
    assert bind_commit_test_request(candidate, {"extra_tests": ["tests/test_b.py", "docs/a.md"],
                                                "test_reason": "why"}) == ""
    assert candidate._commit_test_words["extra_tests"] == ["tests/test_b.py", "docs/a.md"]


@pytest.mark.parametrize("enabled, selector", [(True, "api-scout"), (False, "api-scout"), (None, "nobody")])
def test_the_named_row_is_an_enabled_catalog_row_or_an_argument_error(candidate, monkeypatch, enabled, selector):
    if enabled is not None:
        _roster(monkeypatch, enabled=enabled)
    assert (commit_gate.preflight_reviewer_error(selector) == "") is bool(enabled)
    if not enabled:
        result = git._commit_reviewed(candidate, "candidate", preflight_reviewer=selector)
        assert "TOOL_ARG_ERROR" in result and "Nothing was staged, reviewed or recorded" in result
        assert load_state(candidate.drive_root).attempts == []


@pytest.mark.parametrize("extra", [
    {"skip_advisory_review": True},
    {"review_reference": {"review_record_id": "rl-x"},
     "author_disposition": {"disposition": "accepted", "rationale": "Known tradeoff."}},
])
def test_a_named_row_beside_a_skip_or_an_author_continuation_is_refused(candidate, monkeypatch, extra):
    _roster(monkeypatch)
    result = git._commit_reviewed(candidate, "candidate", preflight_reviewer="api-scout", **extra)
    assert "TOOL_ARG_ERROR" in result and "preflight_reviewer" in result
    assert load_state(candidate.drive_root).attempts == []


def _panel_rows():
    models = ("openai/gpt-5", "anthropic/claude-x", "google/gemini")
    return [{"slot_id": f"s{i}", "model_id": model, "status": "responded", "raw_text": "[]", "parsed_items": [],
             "cost_usd": 0.01} for i, model in enumerate(models, 1)]


def _cycle_with_a_look(candidate, monkeypatch, cap):
    """The real stage cycle under a cycle ceiling: the named row's wave is ``review_change``'s paid stub, the
    panel's one wave stamps its paid fact and answers. Returns ``(look, panel, run)``; ``run()`` is one call."""
    import hashlib

    from ouroboros import review_ledger as rl
    from ouroboros.review_dispatch import invoke_review_paid_stamp
    from ouroboros.review_ledger import CouplingOutcome
    from ouroboros.tools import review_change as rc
    from tests.test_review_change_tool import Wave

    _roster(monkeypatch)
    monkeypatch.setattr(commit_gate, "review_max_cycles", lambda: cap)
    look = Wave()
    monkeypatch.setattr(rc, "run_parallel_review", look)
    monkeypatch.setattr(git, "_run_review_preflight_tests", lambda *a, **kw: None)
    panel = []

    def reviewer(ctx, message, **kw):
        # The panel's one wave: the first seat retrieves and answers both parts, the
        # others read the packet (contract A); the ledger's facts the gate records.
        panel.append(message)
        if not getattr(ctx, "_review_reconcile_only", False):  # a collected round sends nothing
            invoke_review_paid_stamp(ctx._review_paid_stamp)
        rows = _panel_rows()
        texts = {hashlib.sha256(b"BRIEF").hexdigest(): "BRIEF", hashlib.sha256(b"PACKET").hexdigest(): "PACKET"}
        plan = []
        for index, row in enumerate(rows):
            retrieves = index == 0
            parts = ["change", "coupling"] if retrieves else ["change"]
            plan.append({"slot_id": row["slot_id"], "model": row["model_id"], "route": "api_chat", "effort": "high",
                         "parts": parts, "retrieves": retrieves,
                         "brief_sha": hashlib.sha256(b"BRIEF" if retrieves else b"PACKET").hexdigest()})
            if retrieves:
                row["parts"] = parts
                row["answers"] = {part: {"status": "responded", "verdict": "PASS", "findings": [], "critical": 0,
                                         "coverage": "complete"} for part in parts}
        ctx._last_triad_raw_results = rows
        ctx._last_review_structured = {"rows": plan, "brief_texts": texts, "quorum": rl._quorum_for(len(plan)),
                                       "started_ts": "2026-10-07T00:00:00+00:00"}
        return None, CouplingOutcome(verdict="PASS", blocked=False, status="responded"), "", []

    monkeypatch.setattr(git, "_run_parallel_review", reviewer)

    def run(preflight_reviewer="api-scout", **kwargs):
        git._reset_commit_review_state(candidate)
        return git._run_reviewed_stage_cycle(candidate, "candidate", 0, require_release_tag=False,
                                             preflight_reviewer=preflight_reviewer, **kwargs)

    return look, panel, run


def test_a_performed_preflight_of_the_same_tree_never_answers_the_commit_panel(candidate, monkeypatch):
    """The real cycle: the named row's ``surface=preflight`` wave reads the worktree, then the
    panel still runs over the same tree and writes its own record, which names the look."""
    import json

    from ouroboros import review_ledger as rl

    from ouroboros.preflight_receipts import exhibit_summary

    look, panel, run = _cycle_with_a_look(candidate, monkeypatch, None)
    result = run()
    assert [(call.triad, call.coupling) for call in look.calls] == [(["api-scout"], [])]
    assert panel == ["candidate"], "the panel runs after the look, over the same tree"
    fact = candidate._commit_preflight
    assert fact["status"] == "performed" and fact["record_id"] and fact["reviewer"] == "api-scout"
    preflight = rl.load_record(rl.ledger_root(candidate), fact["record_id"])
    gate = rl.load_record(rl.ledger_root(candidate), result["review_reference"]["review_record_id"])
    assert (preflight["surface"], gate["surface"]) == ("preflight", "commit_gate")
    assert [seat["seat_id"] for seat in preflight["rows"]] == ["api-scout"]
    assert preflight["fingerprints"]["reuse_key"] != gate["fingerprints"]["reuse_key"]
    assert gate["preflight"] == fact and result["status"] == "reviewed"  # the panel's PASS returns before Git
    # The handback says who answered what, in the record's own per-seat words.
    handback = json.loads(result["message"].split("\n", 1)[1])
    seats = handback["seat_verdicts"]
    assert {seat["seat_id"]: seat["verdict"] for seat in seats} == gate["verdict"]["per_row"]
    assert set(gate["verdict"]["per_row"].values()) == {"PASS"} and len(seats) == len(_panel_rows())
    # And what the seats were shown about tests, in brief: the record's exhibit, and that this call's runner (a stub
    # that returns without starting a run) ran nothing.
    assert handback["tests_exhibit"] == {**exhibit_summary(gate["preflight_execution"]),
                                         "tests_this_call": "not run: the suite is disabled or no lane applies"}
    assert handback["tests_exhibit"]["status"] == "not_run" and handback["tests_exhibit"]["observed_runs"] == 0


def test_the_named_looks_failed_preparation_is_said_beside_an_api_panels_outcome(candidate, monkeypatch):
    """#5353: the named row's start could not prepare its scratch (DELEGATED_ADMISSION §2) and the panel's API seats
    prepare none. The look's seat keeps the bare code, this call's preflight fact carries it to the commit record and the
    handback says it once, in the receipts' words; the advisory notes, committed as findings, never."""
    from ouroboros.helper_receipt import service_gaps
    from ouroboros.tools import review_change as rc

    look, _panel, run = _cycle_with_a_look(candidate, monkeypatch, None)

    def unprepared(ctx, *args, **kwargs):  # the stub's seat as such a start's receipts repeat it
        outcome = look(ctx, *args, **kwargs)
        for raw in ctx._last_triad_raw_results:
            raw["usage"] = {"review_source_delivery": {"service_gap": "scratch_unavailable"}}
        return outcome

    monkeypatch.setattr(rc, "run_parallel_review", unprepared)
    result = run()
    fact, [said] = candidate._commit_preflight, service_gaps("scratch_unavailable")
    assert (fact["status"], fact["service_gap"]) == ("performed", "scratch_unavailable")
    [seat] = review_ledger.load_record(review_ledger.ledger_root(candidate), fact["record_id"])["rows"]
    gate = review_ledger.load_record(review_ledger.ledger_root(candidate), result["review_reference"]["review_record_id"])
    assert seat["service_gap"] == "scratch_unavailable" and gate["preflight"] == fact
    assert not any("service_gap" in row for row in gate["rows"]), "the panel's seats prepared nothing"
    head = result["message"].split("\n", 1)[0]
    assert result["status"] == "reviewed" and head.count(f"Preflight look: {said}") == 1, head
    assert not any(said in str(note) for note in candidate._review_advisory)


def test_the_panel_is_shown_the_recorded_runs_and_the_early_look_of_the_worktree_none(candidate, monkeypatch):
    """Host-recorded runs belong to the commit gate's panel, related to its staged candidate: the panel's frozen
    exhibit lists a run recorded on these bytes in full and the others counted, the named early look (another
    subject, the worktree) lists neither."""
    from ouroboros import review_ledger as rl

    look, panel, run = _cycle_with_a_look(candidate, monkeypatch, None)
    _recorded_run(candidate, ["python", "-m", "pytest"], at=1_000)
    # A run recorded once the candidate is staged (in place of the gate's runner) is on its bytes.
    monkeypatch.setattr(git, "_run_review_preflight_tests", lambda ctx, **kw: _recorded_run(
        candidate, ["python", "-m", "pytest", "-k", "staged"], at=2_000) and None)
    result = run()
    gate = rl.load_record(rl.ledger_root(candidate), result["review_reference"]["review_record_id"])
    early = rl.load_record(rl.ledger_root(candidate), candidate._commit_preflight["record_id"])
    sources = [[entry.get("source") for entry in record["preflight_execution"].get("observed") or ()]
               for record in (gate, early)]
    assert {"host_test_run", "host_test_runs"} <= set(sources[0])
    assert not any(str(source).startswith("host_test_run") for source in sources[1])


def test_the_last_wave_of_the_allowance_goes_to_the_panel_and_the_look_is_said_not_performed(candidate, monkeypatch):
    """The look and the panel spend one allowance. With one wave left a new look is not bought: the panel
    reviews, and the commit's preflight fact, its record and the author's notes say the look was not performed
    for lack of review capacity, and the refusal never becomes the checkout's look. With two left both run; a look
    already paid is reused free beside the last wave; a panel that is only collected leaves the look its wave."""
    import json

    from ouroboros import review_ledger as rl
    from ouroboros.review_state import make_repo_key, stale_marker_status
    from ouroboros.tools.preflight_review import _handle_review_status

    def paid():
        return commit_gate.count_paid_review_cycles(candidate, root_task_id=candidate.task_id)

    def status():
        shown = json.loads(_handle_review_status(candidate))
        return shown["latest_advisory_status"], (shown["preflight"] or {}).get("record_id")

    look, panel, run = _cycle_with_a_look(candidate, monkeypatch, 1)
    result = run()
    assert look.calls == [] and panel == ["candidate"] and paid() == 1, "one wave, and it is the panel's"
    fact = candidate._commit_preflight
    assert (fact["status"], fact["reviewer"], fact["reason"]) == ("not_performed", "api-scout", "review_cycles_exhausted")
    assert rl.load_record(rl.ledger_root(candidate), fact["record_id"])["verdict"]["aggregate"] == "NOT_DISPATCHED"
    assert rl.load_record(rl.ledger_root(candidate), result["review_reference"]["review_record_id"])["preflight"] == fact
    [note] = [line for line in candidate._review_advisory if "was not performed" in str(line)]
    assert "api-scout" in note and "kept for the commit panel" in note
    assert status() == ("none", None), "a look that was not sent is no look of this checkout"

    # A new intent with room for both buys both, never more than the ceiling.
    monkeypatch.setattr(commit_gate, "review_max_cycles", lambda: 3)
    run(goal="another intent")
    assert len(look.calls) == 1 and len(panel) == 2 and paid() == 3
    assert candidate._commit_preflight["status"] == "performed"
    # A look already paid for is collected free beside the allowance's last wave, which the panel takes.
    monkeypatch.setattr(commit_gate, "review_max_cycles", lambda: 5)
    bought = commit_gate.run_commit_preflight(candidate, "api-scout", commit_message="candidate", goal="a third intent",
                                              scope="", review_rebuttal="")
    assert bought["status"] == "performed" and len(look.calls) == 2 and paid() == 4
    run(goal="a third intent")
    assert len(look.calls) == 2 and len(panel) == 3 and paid() == 5
    assert candidate._commit_preflight == {**bought, "reused": True}, "the same record, and nothing was sent"
    # A panel whose completed round this call only collects buys nothing, so the named look takes the last wave.
    monkeypatch.setattr(commit_gate, "review_max_cycles", lambda: 7)
    run(preflight_reviewer="", goal="a fourth intent")
    assert len(panel) == 4 and paid() == 6
    run(goal="a fourth intent")
    seen = candidate._commit_preflight
    assert seen["status"] == "performed" and len(look.calls) == 3 and paid() == 7
    assert status() == ("fresh", seen["record_id"])
    # An edit stales that look; a later look the allowance cannot cover leaves it the checkout's look, still stale.
    (candidate.repo_dir / "change.py").write_text("value = 3\n", encoding="utf-8")
    subprocess.run(["git", "add", "change.py"], cwd=candidate.repo_dir, check=True)
    commit_gate._invalidate_advisory(candidate, changed_paths=["change.py"], source_tool="edit_text")
    assert status() == ("stale", seen["record_id"])
    monkeypatch.setattr(commit_gate, "review_max_cycles", lambda: 8)
    run(goal="a fifth intent")
    assert candidate._commit_preflight["status"] == "not_performed" and len(look.calls) == 3 and paid() == 8
    assert status() == ("stale", seen["record_id"])
    assert stale_marker_status(load_state(candidate.drive_root), candidate.drive_root,
                               make_repo_key(candidate.repo_dir))[0], "the edit's marker still speaks"


# ---------------------------------------------------------------------------
# #5180: commit_reviewed over paths the index already holds in an older version.
#
# Reported: after a first wave reviewed the versions B the author had staged — four already-tracked
# files plus this task's own new file — the author corrected all five to C on disk, added a document,
# and called commit_reviewed again naming them. The second call froze the OLD index (B) for its paid
# waves and said nothing about the unstaged edits (#4987 keeps an entry the index already holds).
#
# Pinned here through the public handler over real Git, for the incident's explicit paths and for the
# omitted selection alike:
#   * a new wave over B refuses before the look, the tests, the release sync and the panel, names
#     the four MM, the one AM and the untracked document, and leaves the index (B), the disk (C),
#     HEAD and the document as they were;
#   * the unchanged call collects its paid wave at $0, buys nothing and names the same files as
#     outside that subject;
#   * ``stage_working_files=True`` takes the working versions instead: the look and the panel are
#     bought and the panel's own reviewed subject holds C and the document. That staging belongs to
#     this wave, so its handback returns the index to B and says how to land C again; a later edit
#     D is refused again;
#   * a release carrier the sync would stage (the single MM, VERSION selected) is refused before
#     the sync runs; with the flag the sync takes its working version, and the handback returns
#     the index to the staged carrier;
#   * negative control: with C and the document staged by hand the ordinary call reviews them.
#
# The look and the panel are ``_cycle_with_a_look``'s stand-ins, each recording that it was asked.
# What the panel was shown is read from the product's own review record,
# bound to the fingerprint the panel was handed — never from this test's view of the index.
# ---------------------------------------------------------------------------

TRACKED = ["mod0.py", "mod1.py", "mod2.py", "mod3.py"]  # already tracked: the incident's four MM
ADDED = "added.py"  # this task's own new file, staged in its B form: the incident's one AM
STAGED = TRACKED + [ADDED]  # the five already-indexed files the report names
DOC = "docs/fix.md"  # the new document, never staged
NAMES = STAGED + [DOC]
CARRIER = "pyproject.toml"  # the release carrier a VERSION bump makes the sync stage
VERSION = "VERSION"
PY_B = '[project]\nname = "ouroboros"\nversion = "1.0.0"\n# the staged note\n'
PY_C = PY_B + "# the later working remark\n"


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode("utf-8")


def _write(path: pathlib.Path, text: str) -> None:
    path.write_bytes(text.encode("utf-8"))  # LF bytes exactly as written, portable on Windows


def _read(repo: pathlib.Path, name: str) -> str:
    return (repo / name).read_text(encoding="utf-8")


def _index(repo: pathlib.Path, names) -> dict:
    """The index record of each name (None: the index holds no entry for it)."""
    entries = index_entries(repo, list(names))
    return {name: entries.get(name) for name in names}


def _frozen(repo: pathlib.Path, tree: str, name: str):
    """What a reviewed subject's tree holds at NAME: its text, or None when that tree has no such path."""
    shown = subprocess.run(["git", "show", f"{tree}:{name}"], cwd=repo, capture_output=True)
    return shown.stdout.decode("utf-8") if shown.returncode == 0 else None


def _status(repo: pathlib.Path, names) -> dict:
    return {row[3:]: row[:2] for row in _git(repo, "status", "--porcelain", "--", *names).splitlines()}


def _call(author, **kwargs):
    """One public call: its text, and the typed result the handler published for it."""
    door = next(tool.handler for tool in git.get_tools() if tool.name == "commit_reviewed")
    sentinel = object()
    token = _install_tool_result_sidecar(author.ctx, sentinel)
    try:
        return door(author.ctx, "candidate", **kwargs), _published_tool_result(author.ctx, sentinel)
    finally:
        _restore_tool_result_sidecar(token)


def _bought(author) -> tuple:
    """The waves in order (``look`` or ``panel``), how many test runs and how many release syncs."""
    return ([kind for kind, _binding in author.seen["waves"]], len(author.seen["tests"]), len(author.seen["syncs"]))


def _reviewed_tree(author, text: str) -> str:
    """The tree the product's own review record says this panel reviewed, checked against the fingerprint the panel
    was handed; the panel's subject tree is read through that record, not through this test's view of the index."""
    [binding] = [binding for kind, binding in author.seen["waves"] if kind == "panel"]
    record = review_ledger.load_record(review_ledger.ledger_root(author.ctx), returned_reference(text)["review_record_id"])
    assert record["fingerprints"]["binding"] == binding, "the panel was handed another subject's binding"
    return record["subject"]["tree_sha"]


def _disk(author) -> dict:
    return {name: _read(author.repo, name) for name in NAMES}


@pytest.fixture
def author(tmp_path, monkeypatch):
    """A real repository whose task baseline is captured. The author's own staging of B — four tracked files and
    this task's new one — is reviewed by a first wave; the five then move on to C and a new document appears.
    The named look and the passing panel are the gate's own stand-ins; each seam records that it was asked."""
    repo, drive = tmp_path / "repo", tmp_path / "data"
    (repo / "docs").mkdir(parents=True)
    drive.mkdir()
    for args in (("init", "-q"), ("config", "user.name", "Test"), ("config", "user.email", "test@example.invalid"),
                 ("config", "core.autocrlf", "false")):
        _git(repo, *args)
    for name in TRACKED:
        _write(repo / name, "state = 0\n")
    for name, text in ((VERSION, "1.0.0\n"), (CARRIER, PY_B.replace("# the staged note\n", "")),
                       (".gitignore", "__pycache__/\n")):  # committed: a whole-tree selection writes no ignore file
        _write(repo / name, text)
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    _roster(monkeypatch)
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id="task-5180", emit_progress_fn=lambda *a: None)
    ctx.branch_dev = _git(repo, "branch", "--show-current").strip()
    monkeypatch.setattr(review_helpers, "check_worktree_readiness", lambda *a, **kw: [])
    monkeypatch.setattr(commit_admission, "release_metadata_diagnostics", lambda *a, **kw: {
        "status": "not_applicable", "findings": [], "unavailable": []})
    monkeypatch.setattr(git, "_managed_candidate_needs_proof", lambda ctx: False)
    monkeypatch.setattr(git, "_post_commit_result", lambda *a, **kw: None)
    monkeypatch.setattr(git, "_auto_push", lambda *a, **kw: "")
    look, _panel, _run = _cycle_with_a_look(ctx, monkeypatch, None)
    panel, sync = git._run_parallel_review, commit_admission.auto_sync_release_metadata_if_needed
    seen = {"waves": [], "tests": [], "syncs": []}
    monkeypatch.setattr(review_change, "run_parallel_review",
                        lambda c, message, **kw: seen["waves"].append(("look", "")) or look(c, message, **kw))
    def passing(c, message, **kw):  # the gate's panel; a round only collected sends nothing and is not counted
        if not c._review_reconcile_only:
            seen["waves"].append(("panel", kw.get("review_binding_fingerprint", "")))
        return panel(c, message, **kw)

    monkeypatch.setattr(git, "_run_parallel_review", passing)
    monkeypatch.setattr(git, "_run_review_preflight_tests", lambda *a, **kw: seen["tests"].append(True) or None)

    def synced(*a, **kw):  # counted when the sync really rewrote a carrier
        if changed := sync(*a, **kw):
            seen["syncs"].append(True)
        return changed

    monkeypatch.setattr(commit_admission, "auto_sync_release_metadata_if_needed", synced)
    write_task_result(drive, ctx.task_id, STATUS_RUNNING)
    capture_mutation_baseline(drive, ctx.task_id, [{"surface_type": "system_repo", "host_root": str(repo)}])
    author = SimpleNamespace(repo=repo, ctx=ctx, seen=seen)

    for name in STAGED:
        _write(repo / name, f'state = "B {name}"\n')
    _git(repo, "add", "--", *STAGED)
    author.b = _index(repo, NAMES)
    first = _call(author, paths=STAGED, skip_advisory_review=True)[0]
    assert first.startswith("Review outcome returned before commit")
    author.reference = returned_reference(first)
    for name in STAGED:
        _write(repo / name, f'state = "C {name}"\n')
    _write(repo / DOC, "the correction\n")
    seen.update(waves=[], tests=[], syncs=[])
    author.c = _disk(author)
    return author


@pytest.mark.parametrize("paths", [NAMES, None], ids=["explicit-paths", "omitted-selection"])
def test_a_new_wave_over_older_staged_versions_refuses_before_anything_is_bought(author, paths):
    """The corrected files never reach a paid wave as their stale staged versions: the call is refused first — with the
    incident's five named paths and with the selection omitted alike — naming every file whose working copy is newer
    than what is staged and the untracked document with it; nothing is bought, staged or written."""
    head = _git(author.repo, "rev-parse", "HEAD")

    text, typed = _call(author, paths=paths, preflight_reviewer="api-scout", review_rebuttal="The first wave's findings are fixed.")

    assert (typed.status, typed.code) == ("blocked", "LEGACY_BLOCKED"), text[:300]
    assert all(name in text for name in STAGED) and DOC in text, text[:700]
    assert _bought(author) == ([], 0, 0)
    assert _index(author.repo, NAMES) == author.b, "the index keeps B and the document stays unstaged"
    assert _disk(author) == author.c
    assert _status(author.repo, STAGED) == {name: ("AM" if name == ADDED else "MM") for name in STAGED}
    assert _git(author.repo, "rev-parse", "HEAD") == head


@pytest.mark.parametrize("paths", [NAMES, None], ids=["explicit-paths", "omitted-selection"])
def test_the_unchanged_call_collects_its_paid_wave_and_names_what_is_outside_it(author, paths):
    """Even an explicit look cannot run while the index and working files differ: the paid wave on B is collected at $0, and the
    handback says which working files differ from the staged bytes and which are not staged, so the narrower subject
    is never mistaken for the whole working state."""
    text, _typed = _call(author, paths=paths, preflight_reviewer="api-scout")

    assert text.startswith("Review outcome returned before commit"), text[:300]
    assert _bought(author) == ([], 0, 0)
    assert all(name in text for name in STAGED) and DOC in text, text[:1500]
    assert _index(author.repo, NAMES) == author.b


@pytest.mark.parametrize("save", [False, True], ids=["unchanged", "during-tests"])
def test_named_look_on_paid_panel_replay_checks_for_a_save_during_tests(author, monkeypatch, save):
    """The paid panel stays readable; only its newly requested worktree look needs fresh bytes."""
    repo = author.repo
    head = _git(repo, "rev-parse", "HEAD")
    for name in STAGED:
        _write(repo / name, _git(repo, "show", f":{name}"))

    def tests(*_a, **_kw):
        author.seen["tests"].append(_read(repo, ADDED))
        if save:
            _write(repo / ADDED, 'state = "saved during tests"\n')

    monkeypatch.setattr(git, "_run_review_preflight_tests", tests)
    text, _typed = _call(author, paths=STAGED, preflight_reviewer="api-scout")

    assert _bought(author) == ([] if save else ["look"], 1, 0)
    assert author.seen["tests"] == [f'state = "B {ADDED}"\n']
    assert text.startswith("Review outcome returned before commit"), text
    assert returned_reference(text)["review_record_id"] == author.reference["review_record_id"]
    if save:
        assert ADDED in text and "not performed" in text and author.ctx._commit_preflight["status"] == "not_performed"
        assert _read(repo, ADDED) == 'state = "saved during tests"\n'
    else:
        assert author.ctx._commit_preflight["status"] == "performed"
    count = _bought(author)
    old, _typed = _call(author, review_reference=author.reference)
    assert returned_reference(old)["review_record_id"] == author.reference["review_record_id"]
    assert _bought(author) == count
    assert _index(repo, NAMES) == author.b and _git(repo, "rev-parse", "HEAD") == head


@pytest.mark.parametrize("paths", [NAMES, None], ids=["explicit-paths", "omitted-selection"])
def test_the_flag_takes_the_working_edits_and_the_handback_returns_the_staged_versions(author, paths):
    """An explicit choice takes the working versions of the commit's paths: the look and the panel are bought and the
    panel's own reviewed subject holds C and the document. That staging belongs to this wave, so its handback returns the
    index to the versions staged before (B) and says how to land the working files again, the files staying C. A later
    edit D is a new difference: the next call without the flag refuses it and the index keeps B."""
    head = _git(author.repo, "rev-parse", "HEAD")

    text, _typed = _call(author, paths=paths, stage_working_files=True, preflight_reviewer="api-scout",
                         review_rebuttal="The first wave's findings are fixed; one document was added.")

    assert text.startswith("Review outcome returned before commit"), text[:300]
    assert _bought(author) == (["look", "panel"], 1, 0)
    tree = _reviewed_tree(author, text)
    assert {name: _frozen(author.repo, tree, name) for name in NAMES} == author.c
    assert _index(author.repo, NAMES) == author.b, "the handback returns every staged version and the document"
    assert ("stage_working_files staged the working files of" in text and "returning the version staged before" in text
            and "repeat stage_working_files=true" in text), text[-1500:]
    assert _disk(author) == author.c and _git(author.repo, "rev-parse", "HEAD") == head

    _write(author.repo / ADDED, 'state = "D added.py"\n')
    text, typed = _call(author, paths=paths, preflight_reviewer="api-scout", review_rebuttal="A later, different intent.")

    assert typed.status == "blocked" and ADDED in text and _bought(author) == (["look", "panel"], 1, 0), text[:400]
    assert _read(author.repo, ADDED) == 'state = "D added.py"\n' and _index(author.repo, NAMES) == author.b


def test_with_the_working_edits_staged_by_hand_the_ordinary_call_reviews_them(author):
    """Negative control of the calls above, through the same seams they use: once C and the document are staged by
    hand nothing is ambiguous, so the look and the panel are bought, the panel's own reviewed subject holds C, and
    the hand's staging stays."""
    _git(author.repo, "add", "--", *NAMES)
    staged = _index(author.repo, NAMES)

    text, _typed = _call(author, paths=NAMES, preflight_reviewer="api-scout", review_rebuttal="Staged the corrections myself.")

    assert text.startswith("Review outcome returned before commit"), text[:300]
    assert _bought(author) == (["look", "panel"], 1, 0)
    assert {name: _frozen(author.repo, _reviewed_tree(author, text), name) for name in NAMES} == author.c
    assert _index(author.repo, NAMES) == staged, "the hand's own staging stays"


@pytest.mark.parametrize("when", ["before snapshot", "during tests"])
def test_a_selected_save_after_staging_refuses_before_the_paid_look(author, monkeypatch, when):
    """A save after the first drift check must not buy an early look or a panel on the stale index."""
    _git(author.repo, "add", "--", *NAMES)
    index, head = _index(author.repo, NAMES), _git(author.repo, "rev-parse", "HEAD")

    def save():
        _write(author.repo / ADDED, 'state = "later save"\n')

    if when == "before snapshot":
        fingerprint = git._fingerprint_staged_diff

        def save_after_fingerprinting(*args):
            result = fingerprint(*args)
            save()
            return result
        monkeypatch.setattr(git, "_fingerprint_staged_diff", save_after_fingerprinting)
    else:
        def tests(*_a, **_kw):
            author.seen["tests"].append(True)
            save()
        monkeypatch.setattr(git, "_run_review_preflight_tests", tests)

    text, _typed = _call(author, paths=NAMES, preflight_reviewer="api-scout", review_rebuttal="A new issue is fixed.")

    assert "REVIEW_REVALIDATION_FAILED" in text, text
    assert _bought(author) == ([], int(when == "during tests"), 0)
    assert _index(author.repo, NAMES) == index and _git(author.repo, "rev-parse", "HEAD") == head
    assert _read(author.repo, ADDED) == 'state = "later save"\n'


@pytest.mark.parametrize("flag", [False, True], ids=["refused", "flagged"])
def test_the_only_differing_carrier_stops_a_version_bump_before_the_sync_then_yields_to_the_flag(author, flag):
    """The conflicting file is the release carrier a VERSION bump makes the sync stage, and the only MM: the author
    staged an edit and edited on disk again, so the sync, due because VERSION is selected and bumped on disk, would
    rewrite it with the working remark. Without the flag the call refuses before the sync runs. With it the sync
    rewrites the carrier from the working file and the panel's record holds that rewrite beside the bumped VERSION; the
    handback returns the carrier to its staged version and VERSION to the index, the file keeping the rewrite."""
    repo = author.repo
    _git(repo, "restore", "--staged", "--", *STAGED)  # only the carrier is ambiguous now
    _write(repo / CARRIER, PY_B)
    _git(repo, "add", "--", CARRIER)
    _write(repo / CARRIER, PY_C)
    _write(repo / VERSION, "1.0.1\n")
    names, before, head = [CARRIER, VERSION], _index(repo, [CARRIER, VERSION]), _git(repo, "rev-parse", "HEAD")
    assert sync_release_metadata(str(repo), write=False) == [CARRIER], "the preview would rewrite the carrier"

    text, typed = _call(author, paths=[VERSION], stage_working_files=flag, preflight_reviewer="api-scout",
                        review_rebuttal="A version bump.")

    if not flag:
        assert typed.status == "blocked" and CARRIER in text and _bought(author) == ([], 0, 0), text[:400]
        assert _read(repo, CARRIER) == PY_C and sync_release_metadata(str(repo), write=False) == [CARRIER]
    else:
        assert text.startswith("Review outcome returned before commit") and _bought(author) == (["look", "panel"], 1, 1), text[:300]
        tree = _reviewed_tree(author, text)
        assert _frozen(repo, tree, CARRIER) == PY_C.replace("1.0.0", "1.0.1") and _frozen(repo, tree, VERSION) == "1.0.1\n"
        assert _read(repo, CARRIER) == PY_C.replace("1.0.0", "1.0.1") and sync_release_metadata(str(repo), write=False) == []
        assert _index(repo, names) == before, "the handback returns the carrier and VERSION to what the index held"
    assert _index(repo, names) == before
    assert _git(repo, "rev-parse", "HEAD") == head


@pytest.mark.parametrize("extra", [False, True], ids=["as reviewed", "extra working edit"])
def test_a_real_release_after_a_failed_wave_reviews_and_commits_only_the_version_projection(tmp_path, monkeypatch, extra):
    """#5180 over a real release layout with the real release diagnostics. The author hand-staged ``pyproject.toml`` B
    (a new line at the old version), bumped VERSION and wrote README's history row. A first wave fails; its handback
    returns the index to B while the sync left the file at B with the new version. The fresh review after the FAIL is no
    refusal and reads that projection, never B at the old version beside the new VERSION (which the real diagnostics
    would block); the continuation commits it with every carrier at the new version. With a later working edit the
    continuation is refused at $0 before the sync: the index keeps B and the file keeps its edit."""
    from tests.test_commit_index import LANDING_DECISION, _blob, _commit

    (tmp_path / "repo").mkdir()
    repo = _make_agent_repo(tmp_path / "repo")
    _init_git_repo(repo)
    subprocess.run(["git", "config", "core.autocrlf", "false"], cwd=repo, check=True)
    _write_release_files(repo, version="5.99.0")
    lock = b'version = 1\r\n\r\n[[package]]\r\nname = "ouroboros"\r\nversion = "5.99.0"\r\nsource = { editable = "." }\r\n'
    (repo / "uv.lock").write_bytes(lock)
    subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-qm", "base"], cwd=repo, check=True)
    ctx = ToolContext(repo_dir=repo, drive_root=tmp_path / "data", task_id="t-release", emit_progress_fn=lambda *a: None)
    ctx.branch_dev = subprocess.run(["git", "branch", "--show-current"], cwd=repo, check=True, capture_output=True,
                                    text=True).stdout.strip()
    monkeypatch.setattr(review_helpers, "check_worktree_readiness", lambda *a, **kw: [])
    monkeypatch.setattr(git, "_managed_candidate_needs_proof", lambda ctx: False)
    # One author-added CRLF beside LF is outside the version span and must survive both write paths.
    staged = (repo / "pyproject.toml").read_bytes() + b'dependencies = []\r\n'
    projected = staged.replace(b'"5.99.0"', b'"5.99.1"')
    (repo / "pyproject.toml").write_bytes(staged)
    subprocess.run(["git", "add", "pyproject.toml"], cwd=repo, check=True)
    _write(repo / "VERSION", "5.99.1\n")
    readme = (repo / "README.md").read_text(encoding="utf-8")
    (repo / "README.md").write_text(readme.replace("|---------|------|-------------|\n",
                                                   "|---------|------|-------------|\n| 5.99.1 | 2026-12-09 | fix |\n"),
                                    encoding="utf-8")
    paths, seen = ["VERSION", "README.md", "pyproject.toml", "docs/ARCHITECTURE.md", "uv.lock"], []
    expected = {"VERSION": b"5.99.1\n", "pyproject.toml": projected, "uv.lock": lock.replace(b"5.99.0", b"5.99.1")}

    def gate(*_a, **_kw):
        seen.append({name: _blob(repo, name) for name in expected})

    failed = _commit(ctx, monkeypatch, paths, verdict="FAIL", tests=gate, land=False)
    assert seen == [expected], failed
    assert _blob(repo, "pyproject.toml") == staged and (repo / "pyproject.toml").read_bytes() == projected, failed
    again = _commit(ctx, monkeypatch, paths, tests=gate, land=False, review_rebuttal="The finding is answered.")
    assert again.startswith("Review outcome returned before commit"), again
    assert seen[-1] == expected, again
    if extra:
        (repo / "pyproject.toml").write_bytes(projected + b"# a later remark\n")
    head = _git(repo, "rev-parse", "HEAD")

    landed = git._repo_commit_push(ctx, "candidate", skip_advisory_review=True, review_reference=returned_reference(again),
                                   author_disposition=dict(LANDING_DECISION))

    if extra:
        assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in landed, landed
        assert _git(repo, "rev-parse", "HEAD") == head, landed
        assert _blob(repo, "pyproject.toml") == staged, landed
        assert (repo / "pyproject.toml").read_bytes() == projected + b"# a later remark\n", landed
        return
    assert "OK: committed" in landed, landed
    assert {name: _blob(repo, name, "HEAD") for name in expected} == expected
    assert b"version-5.99.1" in _blob(repo, "README.md", "HEAD") and b"v5.99.1" in _blob(repo, "docs/ARCHITECTURE.md", "HEAD")
