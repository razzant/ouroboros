"""Focused regression tests for the exact-path repository size ratchet."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros.review import (
    BAND_MODULE_MAX_LINES,
    MAX_FUNCTION_LINES,
    MAX_MODULE_BYTES,
    MAX_MODULE_LINES,
    TARGET_MODULE_LINES,
    SizeRatchetManifest,
    candidate_repo_paths,
    collect_sections,
    collect_size_ratchet_inventory,
    collect_size_ratchet_inventory_at_ref,
    compute_complexity_metrics,
    compute_repo_complexity_metrics,
    iter_gated_functions,
    iter_gated_modules,
    parse_size_ratchet_manifest,
    resolve_committed_manifest_text,
    validate_manifest_transition,
    validate_size_ratchet,
    validate_size_ratchet_candidate,
    validate_size_ratchet_transition_against_base,
)
from ouroboros.tools.health import _codebase_health
from ouroboros.tools.review_helpers import check_worktree_readiness
from scripts import regenerate_size_ratchet as regenerate


def _write_lines(path: Path, count: int, line: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text((line + "\n") * count, encoding="utf-8")


def _manifest(
    *,
    giant_paths: frozenset[str] = frozenset(),
    function_debt: frozenset[tuple[str, str]] = frozenset(),
    band_baseline_paths: frozenset[str] = frozenset(),
    band_paths: dict[str, str | None] | None = None,
    byte_baseline_debt: dict[str, int] | None = None,
    byte_debt: dict[str, int] | None = None,
    sha: str = "a" * 40,
) -> SizeRatchetManifest:
    return SizeRatchetManifest(
        baseline_source_sha=sha,
        giant_paths=giant_paths,
        function_debt=function_debt,
        band_baseline_paths=band_baseline_paths,
        band_paths={} if band_paths is None else band_paths,
        byte_baseline_debt={} if byte_baseline_debt is None else byte_baseline_debt,
        byte_debt={} if byte_debt is None else byte_debt,
    )


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True).stdout.strip()


def _bootstrap_repo(repo: Path, *, files: dict[str, str] | None = None) -> str:
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.email", "ratchet@example.invalid")
    _git(repo, "config", "user.name", "Ratchet Test")
    for rel, text in (files or {"small.py": "x = 1\n"}).items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "base")
    return _git(repo, "rev-parse", "HEAD")


def _write_manifest(repo: Path, manifest: SizeRatchetManifest) -> None:
    path = repo / "ouroboros" / "size_ratchet_manifest.py"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(regenerate._render(manifest), encoding="utf-8")


def test_module_hard_boundary_is_1600_then_1601(tmp_path: Path) -> None:
    _write_lines(tmp_path / "at_limit.py", MAX_MODULE_LINES)
    _write_lines(tmp_path / "over_limit.py", MAX_MODULE_LINES + 1)

    modules = {item.path: item for item in iter_gated_modules(tmp_path)}
    inventory = collect_size_ratchet_inventory(tmp_path)

    assert modules["at_limit.py"].line_count == 1600
    assert modules["over_limit.py"].line_count == 1601
    assert inventory.giant_paths == frozenset({"over_limit.py"})


def test_module_scope_includes_devtools_and_leaves_test_modules_out(tmp_path: Path) -> None:
    _write_lines(tmp_path / "tests" / "foo.py", MAX_MODULE_LINES + 1)
    _write_lines(tmp_path / "devtools" / "helper.py", MAX_MODULE_LINES + 1)
    _write_lines(tmp_path / "web" / "tests" / "ui.test.js", 2)
    _write_lines(tmp_path / "web" / "modules" / "live.js", 2)
    _write_lines(tmp_path / "web" / "vendor" / "bundle.min.js", 2)
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "invalid.py").write_bytes(b"\xff")
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "invalid.py").write_bytes(b"\xff")

    paths = {item.path for item in iter_gated_modules(tmp_path)}

    assert "tests/foo.py" not in paths
    assert "devtools/helper.py" in paths
    assert "web/tests/ui.test.js" not in paths
    assert "web/modules/live.js" in paths
    assert "web/vendor/bundle.min.js" not in paths
    assert collect_size_ratchet_inventory(tmp_path).giant_paths == frozenset({"devtools/helper.py"})


def test_upstream_devtools_vendor_exemption_keeps_runtime_modules_counted(tmp_path: Path) -> None:
    paths = ["devtools/benchmarks/example/vendor/upstream.py", "ouroboros/vendor/local.py", "vendor/local.py"]
    for path in paths:
        _write_lines(tmp_path / path, MAX_MODULE_LINES + 1)
    assert collect_size_ratchet_inventory(tmp_path).giant_paths == frozenset(paths[1:])


def test_default_inventory_sees_untracked_but_injected_inventory_does_not(tmp_path: Path) -> None:
    _write_lines(tmp_path / "tracked.py", 1)
    _write_lines(tmp_path / "new.py", 1)

    assert {item.path for item in iter_gated_modules(tmp_path)} == {"tracked.py", "new.py"}
    assert {item.path for item in iter_gated_modules(tmp_path, repo_paths=("tracked.py",))} == {"tracked.py"}
    with pytest.raises(ValueError, match="does not exist"):
        tuple(iter_gated_modules(tmp_path, repo_paths=("missing.py",)))


def test_git_candidate_excludes_ignored_sources_and_matches_injected_inventory(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    _bootstrap_repo(
        repo,
        files={
            ".gitignore": "ignored/\n",
            "tracked.py": "x = 1\n",
        },
    )
    _write_lines(repo / "untracked.py", MAX_MODULE_LINES + 1)
    _write_lines(repo / "ignored" / "oversized.py", MAX_MODULE_LINES + 1)
    (repo / "ignored" / "invalid.py").write_bytes(b"\xff")

    paths = candidate_repo_paths(repo)
    default = tuple(iter_gated_modules(repo))
    injected = tuple(iter_gated_modules(repo, repo_paths=paths))

    assert {item.path for item in default} == {"tracked.py", "untracked.py"}
    assert default == injected
    assert collect_size_ratchet_inventory(repo).giant_paths == frozenset({"untracked.py"})


def test_repo_named_directory_keeps_its_exact_path_identity(tmp_path: Path) -> None:
    _write_lines(tmp_path / "huge.py", MAX_MODULE_LINES + 1)
    _write_lines(tmp_path / "repo" / "huge.py", MAX_MODULE_LINES + 1)

    inventory = collect_size_ratchet_inventory(tmp_path)

    assert inventory.giant_paths == frozenset({"huge.py", "repo/huge.py"})


def test_inventory_normalizes_checkout_newlines_to_posix_utf8_bytes(tmp_path: Path) -> None:
    lf = tmp_path / "lf.py"
    crlf = tmp_path / "crlf.py"
    cr = tmp_path / "cr.py"
    lf.write_bytes("value = '\u00e9'\nnext_value = 2\n".encode("utf-8"))
    crlf.write_bytes("value = '\u00e9'\r\nnext_value = 2\r\n".encode("utf-8"))
    cr.write_bytes("value = '\u00e9'\rnext_value = 2\r".encode("utf-8"))

    modules = {item.path: item for item in iter_gated_modules(tmp_path)}

    assert {item.line_count for item in modules.values()} == {2}
    assert {item.utf8_bytes for item in modules.values()} == {modules["lf.py"].utf8_bytes}
    assert {item._source_text for item in modules.values()} == {modules["lf.py"]._source_text}


def test_inventory_reads_each_gated_source_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "runtime.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    _write_lines(tmp_path / "web" / "app.js", 2)
    original_read_bytes = Path.read_bytes
    reads: list[str] = []

    def counted_read_bytes(path: Path) -> bytes:
        reads.append(path.relative_to(tmp_path).as_posix())
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", counted_read_bytes)

    inventory = collect_size_ratchet_inventory(tmp_path)

    assert {item.path for item in inventory.modules} == {"runtime.py", "web/app.js"}
    assert reads == ["runtime.py", "web/app.js"]


def test_collect_sections_reuses_the_single_source_read(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "runtime.py").write_text("def run():\n    return 1\n", encoding="utf-8")
    _write_lines(tmp_path / "web" / "app.js", 2)
    original_read_bytes = Path.read_bytes
    reads: list[str] = []

    def counted_read_bytes(path: Path) -> bytes:
        reads.append(path.relative_to(tmp_path).as_posix())
        return original_read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", counted_read_bytes)

    sections, stats = collect_sections(tmp_path, tmp_path)

    assert {path for path, _text in sections} == {"repo/runtime.py", "repo/web/app.js"}
    assert stats["files"] == 2
    assert reads == ["runtime.py", "web/app.js"]


def test_function_keys_use_exact_path_and_lexical_qualname(tmp_path: Path) -> None:
    source = """\
class Service:
    def run(self):
        def nested():
            return 1
        return nested()

def outer():
    def inner():
        return 2
    return inner()
"""
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "control.py").write_text(source, encoding="utf-8")
    _write_lines(tmp_path / "tests" / "skipped.py", 1, "def hidden(): pass")
    _write_lines(tmp_path / "devtools" / "skipped.py", 1, "def hidden(): pass")

    functions = {(item.path, item.qualname) for item in iter_gated_functions(tmp_path)}

    assert functions == {
        ("pkg/control.py", "Service.run"),
        ("pkg/control.py", "Service.run.<locals>.nested"),
        ("pkg/control.py", "outer"),
        ("pkg/control.py", "outer.<locals>.inner"),
    }


def test_same_basename_cannot_inherit_exact_path_debt() -> None:
    previous = _manifest(giant_paths=frozenset({"ouroboros/control.py"}))
    current = _manifest(giant_paths=frozenset({"gateway/control.py"}))

    errors = validate_manifest_transition(current, previous)

    assert errors == ["new module debt above 1600 lines: gateway/control.py"]


def test_grandfather_helpers_preserve_a_real_leading_repo_component(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from ouroboros import review

    monkeypatch.setattr(review, "GIANT_PATHS", frozenset({"a.py"}))
    monkeypatch.setattr(review, "FUNCTION_DEBT", frozenset({("a.py", "run")}))
    assert review.module_is_grandfathered("a.py")
    assert not review.module_is_grandfathered("repo/a.py")
    assert review.function_is_grandfathered("a.py", "run")
    assert not review.function_is_grandfathered("repo/a.py", "run")

    monkeypatch.setattr(review, "GIANT_PATHS", frozenset({"repo/a.py"}))
    monkeypatch.setattr(review, "FUNCTION_DEBT", frozenset({("repo/a.py", "run")}))
    assert not review.module_is_grandfathered("a.py")
    assert review.module_is_grandfathered("repo/a.py")
    assert not review.function_is_grandfathered("a.py", "run")
    assert review.function_is_grandfathered("repo/a.py", "run")


def test_transition_allows_a_same_qualname_relocation_but_not_a_swap() -> None:
    """Moving a debt function to another module keeps its debt row; it does not mint one.

    The owner relaxed the earlier "no swap at equal cardinality" rule for exactly one
    shape — the same lexical qualname leaving one path and appearing at one other path
    in the same transition — so extractions can carry an oversized function into its
    leaf. Everything else at equal cardinality is still new debt.
    """
    previous = _manifest(function_debt=frozenset({("a.py", "Service.run")}))
    assert validate_manifest_transition(_manifest(function_debt=frozenset({("b.py", "Service.run")})), previous) == []
    assert validate_manifest_transition(_manifest(function_debt=frozenset({("b.py", "Other.run")})), previous) == [
        "new function debt above 300 lines: b.py:Other.run"
    ]
    assert validate_manifest_transition(
        _manifest(function_debt=frozenset({("a.py", "Service.run"), ("b.py", "Service.run")})), previous
    ) == ["new function debt above 300 lines: b.py:Service.run"]
    two_sources = _manifest(function_debt=frozenset({("a.py", "Service.run"), ("c.py", "Service.run")}))
    assert validate_manifest_transition(_manifest(function_debt=frozenset({("b.py", "Service.run")})), two_sources) == [
        "new function debt above 300 lines: b.py:Service.run"
    ]


@pytest.mark.parametrize("rationale", [None, "", "   "])
def test_new_or_reentered_band_path_requires_nonblank_rationale(rationale: str | None) -> None:
    baseline = frozenset({"legacy.py"})
    previous = _manifest(band_baseline_paths=baseline, band_paths={})
    current = _manifest(
        band_baseline_paths=baseline,
        band_paths={"legacy.py": rationale},
    )

    assert validate_manifest_transition(current, previous) == [
        "new or re-entered 1001-1600 path needs a nonblank rationale: legacy.py"
    ]


def test_a_band_rationale_may_be_replaced_but_never_dropped() -> None:
    """Owner 2A (2026-11-06): a recorded reason may give way to a better one, Git keeps the old text;
    a reason once recorded never returns to none, and a baseline ``None`` may take a reason."""
    previous = _manifest(band_paths={"feature.py": "owner-approved extraction seam"})
    assert validate_manifest_transition(_manifest(band_paths={"feature.py": "rewritten"}), previous) == []
    assert validate_manifest_transition(_manifest(band_paths={"feature.py": None}), previous) == [
        "band rationale dropped: feature.py"
    ]
    previous_none = _manifest(band_paths={"feature.py": None})
    assert validate_manifest_transition(_manifest(band_paths={"feature.py": "written later"}), previous_none) == []
    assert validate_manifest_transition(previous_none, previous_none) == []


def test_byte_debt_cannot_grow_or_reenter() -> None:
    previous = _manifest(byte_debt={"large.py": MAX_MODULE_BYTES + 20})
    current = _manifest(
        byte_debt={
            "large.py": MAX_MODULE_BYTES + 21,
            "returned.py": MAX_MODULE_BYTES + 1,
        }
    )

    assert validate_manifest_transition(current, previous) == [
        "new or re-entered module debt above 200000 UTF-8 bytes: returned.py",
        "byte debt grew: large.py 200020 -> 200021",
    ]


def test_tree_validation_rejects_stale_and_new_exact_debt(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    head = _bootstrap_repo(repo)
    _write_lines(repo / "new_giant.py", MAX_MODULE_LINES + 1)
    manifest = _manifest(giant_paths=frozenset({"stale.py"}), sha=head)
    _write_manifest(repo, manifest)

    errors = validate_size_ratchet(repo)

    assert "GIANT_PATHS missing live entry: 'new_giant.py'" in errors
    assert "GIANT_PATHS contains stale entry: 'stale.py'" in errors


def _band_repo(tmp_path: Path, lines: dict[str, int], manifest: SizeRatchetManifest) -> Path:
    """A repository whose committed manifest is ``manifest`` over modules of ``lines`` lines."""
    files = {path: "x\n" * count for path, count in lines.items()}
    files["ouroboros/size_ratchet_manifest.py"] = regenerate._render(manifest)
    _bootstrap_repo(tmp_path / "repo", files=files)
    return tmp_path / "repo"


def test_band_entry_stays_only_while_its_module_sits_above_the_band(tmp_path: Path) -> None:
    """A module drifting to 1501-1600 lines keeps its band entry (live and staged); below
    the band, above the hard gate or deleted, the entry is stale, and a band module without
    one is still missing."""
    kept = _manifest(band_paths={"mod.py": "extraction seam"})
    repo = _band_repo(tmp_path, {"mod.py": 1450}, kept)
    stale = "BAND_PATHS contains stale entry: 'mod.py'"

    _write_lines(repo / "mod.py", 1504)
    _git(repo, "add", "mod.py")
    assert validate_size_ratchet(repo) == []
    _write_lines(repo / "mod.py", 1600)  # the top edge of the gap still keeps it
    _git(repo, "add", "mod.py")
    assert validate_size_ratchet(repo) == []
    _write_lines(repo / "new.py", 1100)
    assert validate_size_ratchet(repo) == ["BAND_PATHS missing live entry: 'new.py'"]
    (repo / "new.py").unlink()

    _write_lines(repo / "mod.py", 1000)  # the bottom edge of the band is already below it
    assert validate_size_ratchet(repo) == [stale]
    _write_lines(repo / "mod.py", 1700)
    _write_manifest(repo, _manifest(giant_paths=frozenset({"mod.py"}), band_paths={"mod.py": "extraction seam"}))
    assert validate_size_ratchet(repo) == [stale, "new module debt above 1600 lines: mod.py"]
    _write_manifest(repo, kept)
    (repo / "mod.py").unlink()
    assert validate_size_ratchet(repo) == [stale]
    # Only a band entry is kept: a giant entry for a module that shrank into the gap is still stale.
    _write_lines(repo / "big.py", 1550)
    _write_manifest(repo, _manifest(giant_paths=frozenset({"big.py"})))
    assert "GIANT_PATHS contains stale entry: 'big.py'" in validate_size_ratchet(repo)


def test_band_entry_kept_above_the_band_returns_with_its_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """1504 -> 1450 lines needs no new reason: the entry never left. A new reason may replace it, and the
    regenerator keeps the one written on disk."""
    repo = _band_repo(tmp_path, {"mod.py": 1504}, _manifest(band_paths={"mod.py": "extraction seam"}))
    assert collect_size_ratchet_inventory_at_ref(repo, "HEAD").above_band_paths == frozenset({"mod.py"})
    _write_lines(repo / "mod.py", 1450)
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)

    assert validate_size_ratchet(repo) == []
    assert regenerate._next_manifest({}).band_paths == {"mod.py": "extraction seam"}
    _write_manifest(repo, _manifest(band_paths={"mod.py": "a new reason"}))
    assert validate_size_ratchet(repo) == []
    assert regenerate.main([]) == 0
    assert parse_size_ratchet_manifest((repo / "ouroboros/size_ratchet_manifest.py").read_text(
        encoding="utf-8")).band_paths == {"mod.py": "a new reason"}


def test_a_touched_module_of_1001_to_1600_lines_needs_a_band_rationale() -> None:
    """Owner 2A (2026-11-06): above 1000 lines a record with its reason, owed by the change that touches
    the module; an untouched 1501-1600 module needs no entry and a baseline ``None`` may stay."""
    from ouroboros.review import touched_band_errors

    manifest = _manifest(band_paths={"none.py": None, "kept.py": "a reason", "top.py": None, "blank.py": " "})
    lines = {"gap.py": 1550, "none.py": 1200, "kept.py": 1550, "band.py": 1200, "low.py": 1000,
             "giant.py": 1601, "top.py": 1600, "blank.py": 1300}
    assert touched_band_errors(manifest, lines, lines) == [
        "touched 1300-line module needs a nonblank band rationale: blank.py",  # an in-memory blank is no reason
        "touched 1550-line module needs a nonblank band rationale: gap.py",
        "touched 1200-line module needs a nonblank band rationale: none.py",
        "touched 1600-line module needs a nonblank band rationale: top.py",
    ]
    assert touched_band_errors(manifest, lines, ["kept.py", "low.py", "giant.py", "gone.py"]) == []
    assert touched_band_errors(manifest, lines, []) == []
    # A touched band module without any entry is the exactness check's missing live entry, said once.
    assert touched_band_errors(manifest, lines, ["band.py"]) == []


def test_the_rule_reads_what_the_candidate_touched_and_an_unchanged_tree_stays_green(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    manifest_path = "ouroboros/size_ratchet_manifest.py"
    repo = _band_repo(tmp_path, {"gap.py": 1550, "legacy.py": 1200},
                      _manifest(band_baseline_paths=frozenset({"legacy.py"}), band_paths={"legacy.py": None}))
    assert validate_size_ratchet(repo) == []  # untouched: no entry owed, the baseline None stays
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)

    _write_lines(repo / "gap.py", 1551)
    _write_lines(repo / "legacy.py", 1201)
    _git(repo, "add", "legacy.py")
    gap = "touched 1551-line module needs a nonblank band rationale: gap.py"
    legacy = "touched 1201-line module needs a nonblank band rationale: legacy.py"
    assert validate_size_ratchet(repo) == [gap, legacy, f"staged: {legacy}"]
    before = (repo / manifest_path).read_bytes()
    assert regenerate.main([]) == 2 and (repo / manifest_path).read_bytes() == before
    assert regenerate.main(["--band-rationale", "gap.py=one parser", "--band-rationale", "legacy.py=its reason"]) == 2
    _git(repo, "add", manifest_path)  # written; only the staged copy lagged
    assert validate_size_ratchet(repo) == []
    assert regenerate.main([]) == 0  # a run without the flags keeps the reasons written on disk
    assert parse_size_ratchet_manifest((repo / manifest_path).read_text(encoding="utf-8")).band_paths == {
        "gap.py": "one parser", "legacy.py": "its reason"}
    assert regenerate.main(["--band-rationale", "low.py=no such module"]) == 2


def test_a_file_only_the_index_dropped_is_touched_when_git_would_add_it_otherwise(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``git rm --cached`` with the same file kept on disk touches nothing, so the live check and the
    regenerator stay green; kept with other content or another mode it is touched; a staged deletion passes."""
    repo = _band_repo(tmp_path, {"gap.py": 1599}, _manifest())
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)
    _git(repo, "rm", "-q", "--cached", "gap.py")
    assert validate_size_ratchet(repo) == []
    assert regenerate.main([]) == 0
    _write_lines(repo / "gap.py", 1598)
    assert validate_size_ratchet(repo) == ["touched 1598-line module needs a nonblank band rationale: gap.py"]
    if os.name != "nt":  # a Windows checkout keeps no executable bit
        _write_lines(repo / "gap.py", 1599)
        (repo / "gap.py").chmod(0o755)
        assert validate_size_ratchet(repo) == ["touched 1599-line module needs a nonblank band rationale: gap.py"]
    (repo / "gap.py").unlink()
    assert validate_size_ratchet(repo) == []


def test_the_pairwise_check_reads_touched_modules_when_the_manifest_did_not_change(tmp_path: Path) -> None:
    repo = _band_repo(tmp_path, {"gap.py": 1550}, _manifest())
    base = _git(repo, "rev-parse", "HEAD")
    (repo / "README.md").write_text("unrelated\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "unrelated")
    assert validate_size_ratchet_transition_against_base(repo, base) == []
    _write_lines(repo / "gap.py", 1551)
    _git(repo, "commit", "-qam", "touch gap.py, manifest unchanged")

    touched = ["touched 1551-line module needs a nonblank band rationale: gap.py"]
    assert validate_size_ratchet_transition_against_base(repo, base) == touched
    assert validate_size_ratchet_transition_against_base(repo, None) == touched  # the degraded parent base
    assert validate_size_ratchet(repo) == []  # the committed tree is clean against its own HEAD
    _write_manifest(repo, _manifest(band_paths={"gap.py": "one parser"}))
    _git(repo, "commit", "-qam", "its reason")
    assert validate_size_ratchet_transition_against_base(repo, base) == []
    assert validate_size_ratchet(repo) == []


def test_a_recorded_reason_leaves_only_with_its_module_or_the_band(tmp_path: Path) -> None:
    """Owner 2A: a reason is replaceable, never dropped. Deleting the entry of a module that still holds
    1001-1600 lines drops it (candidate, live, pairwise); a module deleted or out of the band retires it."""
    dropped = "band rationale dropped: gap.py (entry removed at 1550 lines)"
    previous = _manifest(band_paths={"gap.py": "one parser"})
    assert validate_manifest_transition(_manifest(), previous, {"gap.py": 1550}) == [dropped]
    for lines in ({"gap.py": 1601}, {"gap.py": 1000}, {}):  # a giant now, out of the band, deleted
        assert validate_manifest_transition(_manifest(), previous, lines) == []
    assert validate_manifest_transition(_manifest(), _manifest(band_paths={"gap.py": None}), {"gap.py": 1550}) == []

    kept = {"band.py": "a seam", "gone.py": "a reason", "low.py": "a reason"}
    repo = _band_repo(tmp_path, {"gap.py": 1550, "band.py": 1200, "gone.py": 1300, "low.py": 1400},
                      _manifest(band_paths={"gap.py": "one parser", **kept}))
    base = _git(repo, "rev-parse", "HEAD")
    without_gap = regenerate._render(_manifest(band_paths=kept))
    assert validate_size_ratchet_candidate(repo, without_gap) == [dropped]
    (repo / "ouroboros/size_ratchet_manifest.py").write_text(without_gap, encoding="utf-8")
    assert validate_size_ratchet(repo) == [dropped]  # gap.py itself is untouched
    _git(repo, "commit", "-qam", "drop the reason of a 1550-line module")
    assert validate_size_ratchet_transition_against_base(repo, base) == [dropped]
    assert validate_size_ratchet_transition_against_base(repo, None) == [dropped]

    _git(repo, "reset", "-q", "--hard", base)
    (repo / "gone.py").unlink()
    _write_lines(repo / "low.py", 900)
    _write_manifest(repo, _manifest(band_paths={"gap.py": "one parser", "band.py": "a seam"}))
    assert validate_size_ratchet(repo) == []
    _git(repo, "commit", "-qam", "two entries leave with their modules")
    assert validate_size_ratchet_transition_against_base(repo, base) == []


def test_a_tip_blob_git_cannot_give_is_a_partial_finding_never_an_absent_module(tmp_path: Path) -> None:
    repo = _band_repo(tmp_path, {"gap.py": 1550, "kept.py": 1550}, _manifest())
    base = _git(repo, "rev-parse", "HEAD")
    _write_lines(repo / "gap.py", 1551)
    (repo / "kept.py").unlink()
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "touch gap.py, delete kept.py")
    touched = ["touched 1551-line module needs a nonblank band rationale: gap.py"]
    assert validate_size_ratchet_transition_against_base(repo, base) == touched  # a deletion owes nothing
    blob = _git(repo, "rev-parse", "HEAD:gap.py")
    loose = repo / ".git" / "objects" / blob[:2] / blob[2:]
    loose.chmod(0o600)  # Git writes loose objects read-only; Windows refuses to unlink those.
    loose.unlink()
    [finding] = validate_size_ratchet_transition_against_base(repo, base)
    assert finding.startswith("partial: pairwise touched or recorded modules at HEAD unavailable "
                              "(SizeRatchetRefUnavailable: ")
    assert finding.endswith("not checked: band rationales of touched modules and removed entries")


def test_the_pairwise_reads_of_head_fetch_nothing_and_a_read_past_its_time_bound_is_partial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial clone, as installs are, that lacks HEAD's blob of a touched module answers ``partial:``
    and fetches nothing from its promisor; a read past its time bound is ``partial:``, never a pass."""
    from ouroboros import review

    for name in ("GIT_NO_LAZY_FETCH", "GIT_ALLOW_PROTOCOL"):  # the manifest reads may fetch, as on an install
        monkeypatch.delenv(name, raising=False)
    source = _band_repo(tmp_path, {"gap.py": 1550}, _manifest())
    base = _git(source, "rev-parse", "HEAD")
    _write_lines(source / "gap.py", 1551)
    _git(source, "commit", "-qam", "touch gap.py")
    _git(source, "config", "uploadpack.allowFilter", "true")
    clone = tmp_path / "clone"
    _git(tmp_path, "clone", "-q", "--filter=blob:none", "--no-checkout", source.as_uri(), str(clone))
    blob = _git(clone, "rev-parse", "HEAD:gap.py")

    def fetched() -> bool:
        probe = ["git", "cat-file", "-e", blob]
        return subprocess.run(probe, cwd=clone, env={**os.environ, "GIT_NO_LAZY_FETCH": "1"}).returncode == 0

    unavailable = "partial: pairwise touched or recorded modules at HEAD unavailable ("
    assert not fetched()
    [finding] = validate_size_ratchet_transition_against_base(clone, base)
    assert finding.startswith(unavailable + "SizeRatchetRefUnavailable: ") and not fetched()
    assert validate_size_ratchet_transition_against_base(source, base) == [
        "touched 1551-line module needs a nonblank band rationale: gap.py"]
    monkeypatch.setattr(review, "_GIT_READ_SECONDS", 1e-9)
    [finding] = validate_size_ratchet_transition_against_base(source, base)
    assert finding.startswith(unavailable + "TimeoutExpired: ")


def test_touched_runs_from_the_fork_point_of_a_base_that_moved_on(tmp_path: Path) -> None:
    """A base ahead of HEAD (a target that moved on) lends HEAD neither the modules it touched nor the
    reasons it recorded; HEAD's own touches still owe theirs, against either base."""
    repo = _band_repo(tmp_path, {"gap.py": 1550}, _manifest())
    fork = _git(repo, "rev-parse", "HEAD")
    _write_lines(repo / "gap.py", 1551)
    _write_manifest(repo, _manifest(band_paths={"gap.py": "a reason"}))
    _git(repo, "commit", "-qam", "the target touches gap.py and records why")
    target = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "feature", fork)
    (repo / "README.md").write_text("feature\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "an unrelated change")
    assert validate_size_ratchet_transition_against_base(repo, target) == []
    _write_lines(repo / "gap.py", 1549)
    _git(repo, "commit", "-qam", "the feature touches gap.py")
    touched = ["touched 1549-line module needs a nonblank band rationale: gap.py"]
    assert validate_size_ratchet_transition_against_base(repo, target) == touched
    assert validate_size_ratchet_transition_against_base(repo, fork) == touched


def test_a_drop_is_judged_against_the_reasons_the_fork_point_recorded(tmp_path: Path) -> None:
    """A target that moved on and gave an inherited ``None`` a reason lends a branch that never touched the
    module no drop; a reason the fork recorded and the branch drops is caught against the target and the
    fork. A push that rewinds a published branch is out of scope: force-pushing ``ouroboros`` is forbidden."""
    baseline = frozenset({"gap.py"})
    repo = _band_repo(tmp_path, {"gap.py": 1200, "kept.py": 1550},
                      _manifest(band_baseline_paths=baseline, band_paths={"gap.py": None, "kept.py": "a seam"}))
    fork = _git(repo, "rev-parse", "HEAD")
    _write_manifest(repo, _manifest(band_baseline_paths=baseline, band_paths={"gap.py": "a reason", "kept.py": "a seam"}))
    _git(repo, "commit", "-qam", "the target gives the inherited None a reason")
    target = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "feature", fork)
    (repo / "README.md").write_text("feature\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "an unrelated change")
    assert validate_size_ratchet_transition_against_base(repo, target) == []
    assert validate_size_ratchet_transition_against_base(repo, fork) == []
    for kept, dropped in (({}, "kept.py (entry removed at 1550 lines)"), ({"kept.py": None}, "kept.py")):
        _write_manifest(repo, _manifest(band_baseline_paths=baseline, band_paths={"gap.py": None, **kept}))
        _git(repo, "commit", "-qam", "the branch drops the reason the fork recorded")
        for base in (target, fork):
            assert validate_size_ratchet_transition_against_base(repo, base) == [f"band rationale dropped: {dropped}"]
        _git(repo, "reset", "-q", "--hard", "HEAD~1")


def test_without_an_event_base_a_merge_owes_only_what_it_changed_against_every_parent(tmp_path: Path) -> None:
    """A dispatch or tag run has no event base and reads HEAD against its parent: a target merged into a
    branch lends the branch none of the modules the target touched, while a module the merge itself
    changes, and an ordinary commit's own touch, still owe their reason."""
    repo = _band_repo(tmp_path, {"gap.py": 1550}, _manifest())
    fork = _git(repo, "rev-parse", "HEAD")
    _write_lines(repo / "gap.py", 1551)
    _git(repo, "commit", "-qam", "the target touches gap.py")
    target = _git(repo, "rev-parse", "HEAD")
    _git(repo, "checkout", "-q", "-b", "feature", fork)
    (repo / "README.md").write_text("feature\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "an unrelated change")
    _git(repo, "merge", "-q", "--no-ff", "--no-edit", target)
    assert validate_size_ratchet_transition_against_base(repo, "") == []
    _write_lines(repo / "gap.py", 1552)
    _git(repo, "commit", "-q", "--amend", "--no-edit", "-a")  # the merge itself changes gap.py
    touched = ["touched 1552-line module needs a nonblank band rationale: gap.py"]
    assert validate_size_ratchet_transition_against_base(repo, "") == touched
    _git(repo, "reset", "-q", "--hard", "HEAD^1")
    _write_lines(repo / "gap.py", 1552)
    _git(repo, "commit", "-qam", "the feature touches gap.py")
    assert validate_size_ratchet_transition_against_base(repo, "") == touched


def test_tree_validation_reads_staged_bytes_not_unstaged_worktree_bytes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo)
    _write_manifest(repo, _manifest(sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")

    _write_lines(repo / "staged_giant.py", MAX_MODULE_LINES + 1)
    _git(repo, "add", "staged_giant.py")
    _write_lines(repo / "staged_giant.py", 1)

    errors = validate_size_ratchet(repo)

    assert "staged: GIANT_PATHS missing live entry: 'staged_giant.py'" in errors
    assert "GIANT_PATHS missing live entry: 'staged_giant.py'" not in {
        error for error in errors if not error.startswith("staged:")
    }

    _git(repo, "reset", "-q", "HEAD", "staged_giant.py")
    _write_lines(repo / "staged_giant.py", MAX_MODULE_LINES + 1)
    errors = validate_size_ratchet(repo)
    assert "GIANT_PATHS missing live entry: 'staged_giant.py'" in errors
    assert not any(error.startswith("staged:") for error in errors)


@pytest.mark.parametrize("projection", ["staged", "live"])
def test_function_totals_are_descriptive_in_staged_and_live_trees(tmp_path: Path, projection: str) -> None:
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo)
    _write_manifest(repo, _manifest(sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")
    # Exceed the retired aggregate ceilings without per-unit size debt.
    paths = [f"batch_{index}.py" for index in range(13)]
    source = "".join(f"def f{index}(): pass\n" for index in range(1000))
    for rel in paths:
        (repo / rel).write_text(source, encoding="utf-8")
    if projection == "staged":
        _git(repo, "add", *paths)
        for rel in paths:
            (repo / rel).unlink()
        inventory = collect_size_ratchet_inventory_at_ref(repo, _git(repo, "write-tree"))
    else:
        inventory = collect_size_ratchet_inventory(repo)

    assert len(inventory.functions) == 13000
    assert validate_size_ratchet(repo) == []
    information: list[str] = []
    # Scope the diff readout; readiness still validates the whole inventory.
    assert check_worktree_readiness(repo, paths=[paths[0]], information=information) == []
    live_total = 0 if projection == "staged" else 13000
    assert compute_repo_complexity_metrics(repo)["total_functions"] == live_total
    count_line = f"Runtime functions: {live_total} (descriptive)."
    assert information[0] == count_line
    report = _codebase_health(SimpleNamespace(repo_dir=repo))
    assert f"**Functions:** {live_total}" in report
    assert count_line in report.splitlines()
    assert "No hard P7 limit violations detected" in report
    assert "manifest matches the live tree" in report
    assert "Complexity Status" not in report
    assert "Size-Ratchet Findings" not in report
    assert "total function count" not in report
    assert "Hard-limit total functions" not in report


@pytest.mark.parametrize(("source", "finding"), [
    ("x\n" * (MAX_MODULE_LINES + 1), "GIANT_PATHS missing live entry: 'oversized.py'"),
    ("def large():\n" + "    pass\n" * MAX_FUNCTION_LINES,
     "FUNCTION_DEBT missing live entry: ('oversized.py', 'large')"),
    ("#" + "é" * (MAX_MODULE_BYTES // 2) + "\n", "BYTE_DEBT differs from live exact counts:"),
], ids=["module-lines", "function-lines", "module-utf8-bytes"])
def test_public_validator_keeps_per_unit_limits(tmp_path: Path, source: str, finding: str) -> None:
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo)
    _write_manifest(repo, _manifest(sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")
    (repo / "oversized.py").write_text(source, encoding="utf-8")
    _git(repo, "add", "oversized.py")

    errors = validate_size_ratchet(repo)

    assert any(error.startswith(finding) for error in errors)
    assert any(error.startswith(f"staged: {finding}") for error in errors)


def test_public_validator_keeps_byte_debt_shrink_only(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    source = "#" + "x" * MAX_MODULE_BYTES + "\n"
    baseline = _bootstrap_repo(repo, files={"large.py": source})
    byte_baseline = {"large.py": len(source.encode("utf-8"))}
    _write_manifest(repo, _manifest(sha=baseline, byte_baseline_debt=byte_baseline, byte_debt=byte_baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")
    (repo / "large.py").write_text(source + "#\n", encoding="utf-8")
    _write_manifest(repo, _manifest(sha=baseline, byte_baseline_debt=byte_baseline,
                                    byte_debt={"large.py": byte_baseline["large.py"] + 2}))
    _git(repo, "add", ".")

    errors = validate_size_ratchet(repo)

    expected = f"byte debt grew: large.py {byte_baseline['large.py']} -> {byte_baseline['large.py'] + 2}"
    assert errors == [expected, f"staged: {expected}"]



def test_staged_manifest_cannot_self_authorize_staged_new_debt(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo)
    _write_manifest(repo, _manifest(sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")

    _write_lines(repo / "new.py", MAX_MODULE_LINES + 1)
    _write_manifest(repo, _manifest(giant_paths=frozenset({"new.py"}), sha=baseline))
    _git(repo, "add", "new.py", "ouroboros/size_ratchet_manifest.py")
    _write_lines(repo / "new.py", 1)
    _write_manifest(repo, _manifest(sha=baseline))

    assert "staged: new module debt above 1600 lines: new.py" in validate_size_ratchet(repo)


def test_staged_manifest_deletion_after_bootstrap_is_a_named_block(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo)
    _write_manifest(repo, _manifest(sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")
    _git(repo, "rm", "-q", "ouroboros/size_ratchet_manifest.py")
    _write_manifest(repo, _manifest(sha=baseline))

    assert "staged: size-ratchet manifest was removed after bootstrap" in validate_size_ratchet(repo)


def test_staged_gated_symlink_cannot_hide_behind_a_live_regular_file(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo, files={"target.txt": "target\n", "module.py": "x = 1\n"})
    _write_manifest(repo, _manifest(sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")

    blob = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"],
        cwd=repo,
        input="target.txt",
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    _git(repo, "update-index", "--add", "--cacheinfo", "120000", blob, "module.py")
    (repo / "module.py").write_text("x = 2\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"staged: gated source .* regular file: module\.py"):
        validate_size_ratchet(repo)


def test_unstaged_bootstrap_manifest_is_allowed_only_while_head_lacks_it(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    head = _bootstrap_repo(repo)
    _write_manifest(repo, _manifest(sha=head))

    assert validate_size_ratchet(repo) == []


def test_changed_bootstrap_index_must_include_its_manifest(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    head = _bootstrap_repo(repo)
    _write_lines(repo / "new.py", MAX_MODULE_LINES + 1)
    _git(repo, "add", "new.py")
    _write_lines(repo / "new.py", 1)
    _write_manifest(repo, _manifest(sha=head))

    assert (
        "staged: size-ratchet bootstrap manifest is missing from the changed index"
        in validate_size_ratchet(repo)
    )


def test_invalid_python_is_reported_as_a_typed_inventory_error(tmp_path: Path) -> None:
    (tmp_path / "broken.py").write_text("def broken(:\n", encoding="utf-8")

    with pytest.raises(ValueError, match=r"invalid syntax: broken\.py"):
        collect_size_ratchet_inventory(tmp_path)
    with pytest.raises(ValueError, match=r"invalid syntax: repo/broken\.py"):
        compute_complexity_metrics([("repo/repo/broken.py", "def broken(:\n")])


def test_tree_validation_rejects_stale_byte_count(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    head = _bootstrap_repo(repo)
    stale_count = MAX_MODULE_BYTES + 10
    manifest = _manifest(
        byte_baseline_debt={"small.py": stale_count},
        byte_debt={"small.py": stale_count},
        sha=head,
    )
    _write_manifest(repo, manifest)

    errors = validate_size_ratchet(repo)

    assert "BYTE_DEBT differs from live exact counts: live={}" in errors
    assert "bootstrap: BYTE_BASELINE_DEBT differs from the bootstrap candidate inventory" in errors


# ── New-semantics contract: merge-aware previous, pairwise base-vs-tip ──
#
# The first-parent committed-history replay was retired (official CI enforces
# the pairwise base-vs-tip transition instead; local surfaces only warn).
# Retired replay pins, each an accepted owner tradeoff recorded in the PR:
#   - test_clean_committed_tree_validates_transition_against_parent /
#     test_full_history_rejects_add_and_carry_bypass: a debt-adding commit is
#     now green LOCALLY once committed; the pairwise CI check against the
#     event base catches it (contract test below).
#   - test_full_history_rejects_retired_debt_reentry: re-entry WITHIN one
#     base..tip interval is no longer detected; re-entry across the interval
#     boundary still is (contract test below).
#   - test_full_history_rejects_transient_unrecorded_giant /
#     test_full_history_ignores_tree_controlled_export_attributes: transient
#     intra-interval states are invisible to a pairwise check by design
#     (exact-ref blob reading itself stays pinned by
#     test_ref_inventory_reads_unsubstituted_git_blob_bytes).


def test_committed_debt_is_green_locally_and_caught_by_the_pairwise_base_check(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(
        repo,
        files={
            "old.py": "x\n" * (MAX_MODULE_LINES + 1),
            "new.py": "x\n",
        },
    )
    _write_manifest(repo, _manifest(giant_paths=frozenset({"old.py"}), sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")
    bootstrap = _git(repo, "rev-parse", "HEAD")

    _write_lines(repo / "old.py", 1)
    _write_lines(repo / "new.py", MAX_MODULE_LINES + 1)
    _write_manifest(repo, _manifest(giant_paths=frozenset({"new.py"}), sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "swap debt")
    (repo / "README.md").write_text("carry\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "unrelated tip")

    # Local validation sees an exact manifest and no replay: green.
    assert validate_size_ratchet(repo) == []
    # The official-CI pairwise check against the event base still blocks the
    # swapped-in debt, even when a later unrelated commit carries it.
    assert validate_size_ratchet_transition_against_base(repo, bootstrap) == [
        "new module debt above 1600 lines: new.py"
    ]


def test_pairwise_check_catches_reentry_across_the_interval_boundary(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo, files={"old.py": "x\n" * (MAX_MODULE_LINES + 1)})
    _write_manifest(repo, _manifest(giant_paths=frozenset({"old.py"}), sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")
    _write_lines(repo / "old.py", 1)
    _write_manifest(repo, _manifest(sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "retire debt")
    retire = _git(repo, "rev-parse", "HEAD")
    _write_lines(repo / "old.py", MAX_MODULE_LINES + 1)
    _write_manifest(repo, _manifest(giant_paths=frozenset({"old.py"}), sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "reenter debt")

    assert validate_size_ratchet_transition_against_base(repo, retire) == [
        "new module debt above 1600 lines: old.py"
    ]
    # Degraded local semantics (no base env): the tip's parent is the retire
    # commit, so the same re-entry is still caught without any explicit base.
    assert validate_size_ratchet_transition_against_base(repo, None) == [
        "new module debt above 1600 lines: old.py"
    ]


def test_pairwise_base_semantics(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    pre_bootstrap = _bootstrap_repo(repo)
    _write_manifest(repo, _manifest(sha=pre_bootstrap))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")
    clean = _git(repo, "rev-parse", "HEAD")
    _write_lines(repo / "new.py", MAX_MODULE_LINES + 1)
    _write_manifest(repo, _manifest(giant_paths=frozenset({"new.py"}), sha=pre_bootstrap))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "grow debt")

    regression = ["new module debt above 1600 lines: new.py"]
    # Explicit resolvable base: the pairwise transition blocks the regression.
    assert validate_size_ratchet_transition_against_base(repo, clean) == regression
    # All-zeros base (new-branch / tag push): DEGRADES to the tip's parent —
    # a skip would let a recreated branch grandfather debt in one green run.
    assert validate_size_ratchet_transition_against_base(repo, "0" * 40) == regression
    # Resolvable base whose tree lacks the manifest: FAIL-CLOSED — inside an
    # interval this means the manifest was deleted (laundering vector), and
    # genuine first adoption re-runs with a post-adoption base.
    [pre_bootstrap_error] = validate_size_ratchet_transition_against_base(repo, pre_bootstrap)
    assert "does not carry the size-ratchet manifest" in pre_bootstrap_error
    assert "deletion inside the interval" in pre_bootstrap_error
    # No base / unresolvable base (force-push history loss): degrade to the
    # tip's parent manifest — still a real shrink-only check.
    assert validate_size_ratchet_transition_against_base(repo, None) == regression
    assert validate_size_ratchet_transition_against_base(repo, "deadbeef" * 5) == regression

    manifestless = tmp_path / "manifestless"
    _bootstrap_repo(manifestless)
    assert validate_size_ratchet_transition_against_base(manifestless, None) == [
        "pairwise: HEAD does not carry the size-ratchet manifest"
    ]


def test_pairwise_blocks_delete_then_rebootstrap_laundering(tmp_path: Path) -> None:
    """Two-push laundering: push 1 deletes the manifest, push 2 lands a fresh
    bootstrap manifest grandfathering new debt. The second push's base (push
    1's tip) resolves but lacks the manifest — the pairwise check must FAIL,
    never skip as 'pre-bootstrap'."""
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo)
    _write_manifest(repo, _manifest(sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")
    (repo / "ouroboros" / "size_ratchet_manifest.py").unlink()
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "delete manifest")
    deletion_tip = _git(repo, "rev-parse", "HEAD")
    _write_lines(repo / "fat.py", MAX_MODULE_LINES + 1)
    head = _git(repo, "rev-parse", "HEAD")
    _write_manifest(repo, _manifest(giant_paths=frozenset({"fat.py"}), sha=head))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "rebootstrap grandfathering fat.py")

    [error] = validate_size_ratchet_transition_against_base(repo, deletion_tip)
    assert "deletion inside the interval" in error


def test_pairwise_degraded_parent_base_must_match_its_own_tree(tmp_path: Path) -> None:
    """Force-push laundering: an unresolvable base degrades to the tip's parent
    manifest — which must first validate against the PARENT's own tree, or a
    fabricated parent manifest pre-declaring the tip's debt becomes transition
    authority."""
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo)
    # Parent commit: manifest FABRICATES giant debt for a file its tree lacks.
    _write_manifest(repo, _manifest(giant_paths=frozenset({"fat.py"}), sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "fabricated parent manifest")
    # Tip: actually adds the fat module the parent pre-declared.
    _write_lines(repo / "fat.py", MAX_MODULE_LINES + 1)
    _write_manifest(repo, _manifest(giant_paths=frozenset({"fat.py"}), sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "land the debt")

    [error] = validate_size_ratchet_transition_against_base(repo, "deadbeef" * 5)
    assert "fabricated base" in error or "does not match the parent's own tree" in error


def test_pairwise_degraded_red_parent_does_not_condemn_its_fix_forward(tmp_path: Path) -> None:
    """Two merges that each fit can push a band module past 1600 lines: that parent's tree holds debt its
    manifest omits, which is red, not fabricated. Against it, the tip that shrinks the module passes in the
    degraded mode (dispatch and tags carry no base); a tip that keeps the debt still fails its live check."""
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo)
    _write_lines(repo / "edge.py", MAX_MODULE_LINES)
    _write_manifest(repo, _manifest(band_paths={"edge.py": "sits at the module limit"}, sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "a band module at the limit")
    _write_lines(repo / "edge.py", MAX_MODULE_LINES + 5)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "two merges together cross the limit")
    assert validate_size_ratchet(repo), "the red parent fails its own live check"
    _write_lines(repo / "edge.py", MAX_MODULE_LINES - 1)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "fix forward")

    assert validate_size_ratchet_transition_against_base(repo, "deadbeef" * 5) == []
    assert validate_size_ratchet(repo) == []


def _degraded_history(repo: Path, steps: list) -> list[str]:
    """Commit each (files, manifest) step in order and return the degraded-mode transition at the tip."""
    baseline = _bootstrap_repo(repo)
    for index, (files, manifest) in enumerate(steps):
        for name, (count, line) in files.items():
            _write_lines(repo / name, count, line)
        _write_manifest(repo, manifest(baseline))
        _git(repo, "add", ".")
        _git(repo, "commit", "-q", "--allow-empty", "-m", f"step {index}")
    return validate_size_ratchet_transition_against_base(repo, "0" * 40)


def test_pairwise_degraded_red_parent_lends_the_tip_no_debt(tmp_path: Path) -> None:
    """Against an under-declaring parent, a tip that keeps the debt still fails its live check, and a tip
    that writes the debt into its manifest is new debt; a parent that pre-claims a small existing file, a
    byte count above its tree, or a band entry for a module that left the band downward stays fabricated."""
    band = lambda sha: _manifest(band_paths={"edge.py": "sits at the limit"}, sha=sha)  # noqa: E731
    edge = {"edge.py": (MAX_MODULE_LINES + 5, "x")}

    kept = _degraded_history(tmp_path / "kept", [({"edge.py": (MAX_MODULE_LINES, "x")}, band), (edge, band), (edge, band)])
    assert kept == [] and validate_size_ratchet(tmp_path / "kept"), "the transition alone is not the gate"
    claimed = _degraded_history(tmp_path / "claimed", [
        ({"edge.py": (MAX_MODULE_LINES, "x")}, band), (edge, band),
        (edge, lambda sha: _manifest(giant_paths=frozenset({"edge.py"}), sha=sha))])
    assert claimed == ["new module debt above 1600 lines: edge.py"]

    preclaim = _degraded_history(tmp_path / "preclaim", [
        ({}, lambda sha: _manifest(giant_paths=frozenset({"small.py"}), sha=sha)),
        ({"small.py": (MAX_MODULE_LINES + 1, "x")}, lambda sha: _manifest(giant_paths=frozenset({"small.py"}), sha=sha))])
    assert len(preclaim) == 1 and "does not match the parent's own tree" in preclaim[0]

    wide = "x" * 249  # 250 bytes a line: 1000 lines are 250 000 bytes, above MAX_MODULE_BYTES
    debt = lambda value: (lambda sha: _manifest(byte_debt={"big.py": value}, sha=sha))  # noqa: E731
    low = {"big.py": (920, wide)}
    assert _degraded_history(tmp_path / "bytes_fixed", [({"big.py": (1000, wide)}, debt(1000 * 250)),
                                                         ({"big.py": (1000, wide)}, debt(920 * 250)),
                                                         (low, debt(920 * 250))]) == []
    grew = _degraded_history(tmp_path / "bytes_grew", [({"big.py": (1000, wide)}, debt(1000 * 250)),
                                                       (low, debt(1000 * 250)), (low, debt(1001 * 250))])
    assert len(grew) == 1 and "does not match the parent's own tree" in grew[0]
    assert MAX_MODULE_BYTES < 920 * 250

    gone = _degraded_history(tmp_path / "band_down", [
        ({"low.py": (BAND_MODULE_MAX_LINES - 100, "x")}, lambda sha: _manifest(band_paths={"low.py": "in band"}, sha=sha)),
        ({"low.py": (900, "x")}, lambda sha: _manifest(band_paths={"low.py": "in band"}, sha=sha)),
        ({"low.py": (900, "x")}, lambda sha: _manifest(band_paths={"low.py": "in band"}, sha=sha))])
    assert len(gone) == 1 and "does not match the parent's own tree" in gone[0]


def test_interval_rationale_form_allows_legal_reentry_and_blocks_drops(tmp_path: Path) -> None:
    """Across an interval a band path may retire and re-enter with a fresh rationale, and between
    adjacent manifests a reason may be replaced: one rule accepts the changed rationale and rejects a
    dropped or blank one."""
    from ouroboros.review import parse_size_ratchet_manifest, validate_manifest_transition
    import scripts.regenerate_size_ratchet as regen

    base = _manifest(band_paths={"mod.py": "old reason"}, sha="a" * 40)
    tip_fresh = _manifest(band_paths={"mod.py": "fresh reason"}, sha="a" * 40)
    tip_dropped = _manifest(band_paths={"mod.py": None}, sha="a" * 40)

    def _parse(manifest):
        return parse_size_ratchet_manifest(regen._render(manifest))

    assert validate_manifest_transition(_parse(tip_fresh), _parse(base)) == []
    assert validate_manifest_transition(_parse(tip_dropped), _parse(base)) == ["band rationale dropped: mod.py"]
    # Blank strings are refused at the parse boundary ("nonblank or None"), so
    # a rendered manifest can never carry one; the transition guard still
    # treats a directly constructed blank rationale as a drop (defense in
    # depth for in-memory candidates that bypass the parser).
    for blank in ("", "   "):
        tip_blank = _manifest(band_paths={"mod.py": blank}, sha="a" * 40)
        assert validate_manifest_transition(tip_blank, _parse(base)) == ["band rationale dropped: mod.py"]


def _merge_commit_without_manifest(repo: Path, manifest: SizeRatchetManifest) -> str:
    """HEAD becomes a merge whose TREE lacks the manifest but whose second parent carries it."""
    local = _git(repo, "rev-parse", "HEAD")
    local_tree = _git(repo, "rev-parse", "HEAD^{tree}")
    _git(repo, "checkout", "-q", "-b", "official")
    _write_manifest(repo, manifest)
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "official manifest")
    official = _git(repo, "rev-parse", "HEAD")
    merge = _git(repo, "commit-tree", local_tree, "-p", local, "-p", official, "-m", "merge official")
    _git(repo, "checkout", "-q", "-")
    _git(repo, "reset", "-q", "--hard", merge)
    return official


def test_previous_manifest_resolves_through_any_merge_parent(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo)
    official_manifest = _manifest(sha=baseline)
    _merge_commit_without_manifest(repo, official_manifest)

    assert resolve_committed_manifest_text(repo) == regenerate._render(official_manifest)

    # The live manifest is validated as a TRANSITION against the merge
    # parent's manifest — not accepted as a fresh bootstrap.
    _write_lines(repo / "big.py", MAX_MODULE_LINES + 1)
    _write_manifest(repo, _manifest(giant_paths=frozenset({"big.py"}), sha=baseline))
    errors = validate_size_ratchet(repo)
    assert "new module debt above 1600 lines: big.py" in errors

    # And a debt-free live tree with the parent's manifest text is green.
    (repo / "big.py").unlink()
    _write_manifest(repo, official_manifest)
    assert validate_size_ratchet(repo) == []


def test_generator_previous_resolves_through_merge_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    _bootstrap_repo(repo)
    inherited_sha = "f" * 40
    _merge_commit_without_manifest(repo, _manifest(sha=inherited_sha))
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)

    generated = regenerate._next_manifest({})

    # Bootstrap would have stamped the merge HEAD; inheriting the merge
    # parent's baseline proves the previous manifest resolved merge-aware.
    assert generated.baseline_source_sha == inherited_sha


def test_ref_inventory_reads_unsubstituted_git_blob_bytes(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    source = "value = '$Format:%H$'\n"
    head = _bootstrap_repo(
        repo,
        files={
            ".gitattributes": "formatted.py export-subst\n",
            "formatted.py": source,
        },
    )

    inventory = collect_size_ratchet_inventory_at_ref(repo, head)

    module = next(item for item in inventory.modules if item.path == "formatted.py")
    assert module._source_text == source


@pytest.mark.parametrize("count", [0, 1024])
def test_git_source_snapshot_uses_file_input_and_preserves_all_blobs(tmp_path, monkeypatch, count):
    import stat
    from ouroboros import review

    repo = tmp_path / "repo"
    source = "value = '$Format:%H$'\n"
    files = {f"mod_{i:04d}.py": source for i in range(count)}
    head = _bootstrap_repo(repo, files={"seed.py": source} if count else {"README.md": "No gated sources.\n"})
    if count:
        oid = _git(repo, "rev-parse", "HEAD:seed.py")
        entries = b"".join(f"100644 blob {oid}\t{path}\0".encode() for path in files)
        head = subprocess.check_output(["git", "mktree", "-z"], cwd=repo, input=entries).decode().strip()
    real_run = subprocess.run
    observed = []

    def run(args, **kwargs):
        if args[:3] == ["git", "cat-file", "--batch"]:
            stream = kwargs.get("stdin")
            assert stream is not None and stat.S_ISREG(os.fstat(stream.fileno()).st_mode)
            assert "input" not in kwargs and kwargs["capture_output"] and kwargs["check"]
            assert stream.tell() == 0
            observed.append(stream)
        return real_run(args, **kwargs)

    monkeypatch.setattr(review.subprocess, "run", run)
    with review._git_source_snapshot(repo, head) as (snapshot, paths):
        assert set(paths) == set(files)
        for path, expected in files.items():
            assert (snapshot / path).read_bytes() == expected.encode()
    assert len(observed) == 1 and observed[0].closed


def test_bootstrap_accepts_the_current_tree_as_its_own_authority(tmp_path: Path) -> None:
    """Rewritten replay pin (was: bootstrap must equal the exact baseline-SHA
    inventory, and only while ``BASELINE_SOURCE_SHA == HEAD``). A checkout with
    no committed manifest anywhere now bootstraps from its own tree: existing
    debt is grandfathered by the manifest that records it exactly, and the
    baseline SHA is provenance, not a HEAD anchor — a fork adopting the
    ratchet is never trapped."""
    repo = tmp_path / "repo"
    _bootstrap_repo(repo, files={"big.py": "x\n" * (MAX_MODULE_LINES + 1)})

    # Uncommitted bootstrap with a foreign baseline SHA: accepted.
    _write_manifest(repo, _manifest(giant_paths=frozenset({"big.py"}), sha="b" * 40))
    assert validate_size_ratchet(repo) == []

    # A committed self-authorizing bootstrap is equally green.
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "self-grandfathering bootstrap")
    assert validate_size_ratchet(repo) == []


def test_bootstrap_baselines_must_match_the_bootstrap_tree(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    head = _bootstrap_repo(repo)
    _write_manifest(
        repo,
        _manifest(band_baseline_paths=frozenset({"phantom.py"}), sha=head),
    )

    errors = validate_size_ratchet(repo)

    assert errors == ["bootstrap: BAND_BASELINE_PATHS differs from the bootstrap candidate inventory"]


def test_shallow_clone_validates_without_baseline_ancestry(tmp_path: Path) -> None:
    """Rewritten replay pin (was: a depth-1 clone failed closed on inaccessible
    ancestry). The merge-aware previous resolves from HEAD's own tree, so a
    shallow clone validates exactly like a deep one."""
    source = tmp_path / "source"
    parent = _bootstrap_repo(source)
    _write_manifest(source, _manifest(sha=parent))
    _git(source, "add", ".")
    _git(source, "commit", "-qm", "bootstrap ratchet")

    shallow = tmp_path / "shallow"
    deep = tmp_path / "deep"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", source.as_uri(), str(shallow)],
        check=True,
    )
    subprocess.run(
        ["git", "clone", "-q", "--depth", "2", source.as_uri(), str(deep)],
        check=True,
    )

    assert validate_size_ratchet(shallow) == []
    assert validate_size_ratchet(deep) == []


def test_manifest_parser_rejects_blank_rationale() -> None:
    text = regenerate._render(_manifest(band_paths={"feature.py": "valid"}))
    text = text.replace('"valid"', '"   "')

    with pytest.raises(ValueError, match="rationale must be nonblank"):
        parse_size_ratchet_manifest(text)


def test_manifest_parser_rejects_executable_code_and_duplicate_dict_keys() -> None:
    text = regenerate._render(_manifest())
    with pytest.raises(ValueError, match="data-only"):
        parse_size_ratchet_manifest(text + "\n(17,)\n")
    duplicate = text.replace("BAND_PATHS = {", "BAND_PATHS = {'a.py': None, 'a.py': None,")
    with pytest.raises(ValueError, match="duplicate keys"):
        parse_size_ratchet_manifest(duplicate)
    distinct = text.replace("BAND_PATHS = {", "BAND_PATHS = {'a.py': None, 'repo/a.py': None,")
    assert set(parse_size_ratchet_manifest(distinct).band_paths) == {"a.py", "repo/a.py"}
    noncanonical = text.replace("BAND_PATHS = {", "BAND_PATHS = {'./a.py': None,")
    with pytest.raises(ValueError, match="not canonical POSIX"):
        parse_size_ratchet_manifest(noncanonical)
    wrong_shape = text.replace("GIANT_PATHS = (\n)", 'GIANT_PATHS = "a.py"')
    with pytest.raises(ValueError, match="GIANT_PATHS must be a tuple"):
        parse_size_ratchet_manifest(wrong_shape)
    extra = text + "\nEXTRA = 1\n"
    with pytest.raises(ValueError, match="unexpected assignments"):
        parse_size_ratchet_manifest(extra)


def _import_review_with_data_manifest(tmp_path: Path, *, unsupported: bool) -> subprocess.CompletedProcess[str]:
    source_root = Path(__file__).resolve().parents[1]
    package = tmp_path / "ouroboros"
    package.mkdir()
    # The real package bootstrap and review module run in a root without Git state.
    # Other modules resolve from the source package, not a copy of a helper stub.
    for name in ("__init__.py", "version.py", "review.py"):
        (package / name).write_bytes((source_root / "ouroboros" / name).read_bytes())
    (tmp_path / "VERSION").write_bytes((source_root / "VERSION").read_bytes())
    sha = "5eed" * 10
    text = regenerate._render(_manifest(sha=sha, giant_paths=frozenset({"fixture_only.py"})))
    if unsupported:
        # Syntactically valid, but a bare tuple is outside the data format.
        text += "\n(17,)\n"
    (package / "size_ratchet_manifest.py").write_text(text, encoding="utf-8")
    child = """
import os
from pathlib import Path
import sys

root, source_package, sha = sys.argv[1:]
package = Path(root) / "ouroboros"
review_file = os.path.normcase(str(package / "review.py"))
manifest_file = os.path.normcase(str(package / "size_ratchet_manifest.py"))
seen = []

def audit(event, args):
    if event != "exec":
        return
    code = args[0]
    filename = os.path.normcase(code.co_filename)
    if filename == manifest_file or sha in code.co_consts:
        seen.append("manifest")
        raise AssertionError("The manifest reached Python execution")
    if filename == review_file:
        seen.append("review")

sys.addaudithook(audit)
sys.path.insert(0, root)
try:
    import ouroboros
    ouroboros.__path__.append(source_package)
    from ouroboros import review
finally:
    # Also prove the spy saw the real module, and fail if a refusal swallowed it.
    assert seen == ["review"], seen
assert review.GIANT_PATHS == frozenset({"fixture_only.py"}), review.GIANT_PATHS
print("REVIEW_MANIFEST_DATA_LOADED")
"""
    env = {key: value for key, value in os.environ.items()
           if key.upper() == "SYSTEMROOT" or key.startswith("OURO_PROC_CONTAINER_")}
    env.update(HOME=str(tmp_path), USERPROFILE=str(tmp_path), TMPDIR=str(tmp_path),
               TEMP=str(tmp_path), TMP=str(tmp_path), OUROBOROS_DATA_DIR=str(tmp_path / "data"),
               OUROBOROS_SETTINGS_PATH=str(tmp_path / "settings.json"))
    return subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", "-c", child, str(tmp_path.resolve()),
         str(source_root / "ouroboros"), sha],
        cwd=tmp_path, env=env, capture_output=True, encoding="utf-8", timeout=60,
    )


def test_review_import_accepts_literal_manifest_without_executing_it(tmp_path: Path) -> None:
    result = _import_review_with_data_manifest(tmp_path, unsupported=False)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[-1:] == ["REVIEW_MANIFEST_DATA_LOADED"]


def test_review_import_rejects_executable_manifest_before_side_effect(tmp_path: Path) -> None:
    # Keep the historical node; exercise its import boundary with inert data.
    result = _import_review_with_data_manifest(tmp_path, unsupported=True)
    assert result.returncode == 1, (result.stdout, result.stderr)
    assert result.stderr.rstrip().split("\n")[-1].startswith("ValueError: size manifest is data-only"), result.stderr


def test_generator_rationale_parser_requires_explicit_nonblank_path_text() -> None:
    assert regenerate._parse_rationales(["feature.py=owner-approved extraction"]) == {
        "feature.py": "owner-approved extraction"
    }
    for malformed in ("feature.py", "feature.py=", "../feature.py=reason"):
        with pytest.raises(ValueError):
            regenerate._parse_rationales([malformed])


def test_generator_bootstrap_reads_exact_head_blobs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    _bootstrap_repo(repo, files={"old.py": ("x\n" * (MAX_MODULE_LINES + 1))})
    (repo / "old.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)

    generated = regenerate._next_manifest({})

    assert generated.giant_paths == frozenset({"old.py"})


def test_generator_candidate_requires_and_preserves_new_band_rationale(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    manifest_text = regenerate._render(_manifest())
    _bootstrap_repo(
        repo,
        files={
            "feature.py": "x\n" * TARGET_MODULE_LINES,
            "ouroboros/size_ratchet_manifest.py": manifest_text,
        },
    )
    (repo / "feature.py").write_text("x\n" * (TARGET_MODULE_LINES + 1), encoding="utf-8")
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)

    with pytest.raises(ValueError, match="needs a nonblank rationale"):
        regenerate._next_manifest({})
    generated = regenerate._next_manifest({"feature.py": "owner-approved extraction"})

    assert generated.band_paths == {"feature.py": "owner-approved extraction"}


def test_generator_check_reuses_checked_in_new_band_rationale(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo, files={"feature.py": "x\n" * TARGET_MODULE_LINES})
    _write_manifest(repo, _manifest(sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")
    (repo / "feature.py").write_text("x\n" * (TARGET_MODULE_LINES + 1), encoding="utf-8")
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)
    candidate = regenerate._next_manifest({"feature.py": "owner-approved extraction"})
    _write_manifest(repo, candidate)

    assert regenerate.main(["--check"]) == 0


def test_generator_check_sees_untracked_candidate_band_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    baseline = _bootstrap_repo(repo)
    _write_manifest(repo, _manifest(sha=baseline))
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "bootstrap ratchet")
    _write_lines(repo / "untracked.py", TARGET_MODULE_LINES + 1)
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)
    with pytest.raises(ValueError, match="untracked.py"):
        regenerate._next_manifest({})
    candidate = regenerate._next_manifest({"untracked.py": "disposable-preflight candidate"})
    _write_manifest(repo, candidate)

    assert regenerate.main(["--check"]) == 0


def test_generator_candidate_allows_tracked_source_deletion(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    old_manifest = _manifest(giant_paths=frozenset({"removed.py"}))
    _bootstrap_repo(
        repo,
        files={
            "removed.py": "x\n" * (MAX_MODULE_LINES + 1),
            "ouroboros/size_ratchet_manifest.py": regenerate._render(old_manifest),
        },
    )
    (repo / "removed.py").unlink()
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)

    generated = regenerate._next_manifest({})

    assert generated.giant_paths == frozenset()


def test_generator_keeps_a_band_entry_only_while_its_module_sits_above_the_band(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    committed = _manifest(band_paths={"down.py": "paid down", "up.py": "kept reason"})
    repo = _band_repo(tmp_path, {"down.py": 1450, "up.py": 1450}, committed)
    _write_lines(repo / "up.py", 1504)
    _write_lines(repo / "down.py", 900)
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)

    generated = regenerate._next_manifest({})

    assert generated.band_paths == {"up.py": "kept reason"}
    assert regenerate.main(["--check"]) == 1  # the 900-line module's entry is stale
    _write_manifest(repo, generated)
    assert regenerate.main(["--check"]) == 0


def test_manifest_render_is_deterministic() -> None:
    manifest_a = _manifest(
        giant_paths=frozenset({"z.py", "a.py"}),
        function_debt=frozenset({("z.py", "z"), ("a.py", "A.run")}),
        band_paths={"z.py": "reason", "a.py": None},
        byte_debt={"z.py": MAX_MODULE_BYTES + 2, "a.py": MAX_MODULE_BYTES + 1},
    )
    manifest_b = _manifest(
        giant_paths=frozenset({"a.py", "z.py"}),
        function_debt=frozenset({("a.py", "A.run"), ("z.py", "z")}),
        band_paths={"a.py": None, "z.py": "reason"},
        byte_debt={"a.py": MAX_MODULE_BYTES + 1, "z.py": MAX_MODULE_BYTES + 2},
    )
    assert regenerate._render(manifest_a) == regenerate._render(manifest_b)


@pytest.mark.size_ratchet
def test_checked_in_manifest_generator_check_is_exact() -> None:
    """Live-tree half of the old determinism test: rides the official-CI-only
    ``size_ratchet`` lane (render determinism above stays in the local lanes)."""
    result = subprocess.run(
        [sys.executable, "scripts/regenerate_size_ratchet.py", "--check"],
        cwd=Path(__file__).parents[1],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_generator_refuses_an_unmerged_index(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    _bootstrap_repo(repo, files={"x.py": "x = 1\n"})
    _git(repo, "checkout", "-q", "-b", "side")
    (repo / "x.py").write_text("x = 2\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "side change")
    _git(repo, "checkout", "-q", "-")
    (repo / "x.py").write_text("x = 3\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "main change")
    merge = subprocess.run(
        ["git", "merge", "side"], cwd=repo, check=False, capture_output=True, text=True
    )
    assert merge.returncode != 0
    assert _git(repo, "ls-files", "-u")
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)

    with pytest.raises(ValueError, match="merge in progress: resolve conflicts first"):
        regenerate._next_manifest({})


def test_generator_validates_the_candidate_before_writing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """E4 fix: a red candidate never reaches disk. The bootstrap candidate is
    seeded from exact HEAD blobs, so a live tree that diverged from HEAD makes
    the rendered manifest invalid — previously it was written first and the
    failure left the wrong manifest behind."""
    repo = tmp_path / "repo"
    _bootstrap_repo(repo, files={"old.py": "x\n" * (MAX_MODULE_LINES + 1)})
    (repo / "old.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)

    assert regenerate.main([]) == 2
    assert not (repo / "ouroboros" / "size_ratchet_manifest.py").exists()


def test_generator_writes_a_validated_candidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = tmp_path / "repo"
    _bootstrap_repo(repo)
    monkeypatch.setattr(regenerate, "REPO_ROOT", repo)

    assert regenerate.main([]) == 0
    assert (repo / "ouroboros" / "size_ratchet_manifest.py").exists()
    assert validate_size_ratchet(repo) == []
    assert validate_size_ratchet_candidate(
        repo, (repo / "ouroboros" / "size_ratchet_manifest.py").read_text(encoding="utf-8")
    ) == []


def test_health_metrics_use_the_same_inventory(tmp_path: Path) -> None:
    (tmp_path / "runtime.py").write_text("def f():\n    return 1\nvalue = f()\n", encoding="utf-8")
    _write_lines(tmp_path / "devtools" / "large.py", 4)
    _write_lines(tmp_path / "devtools" / "vendor" / "upstream.py", 1530)
    _write_lines(tmp_path / "web" / "modules" / "view.js", 5)

    inventory = collect_size_ratchet_inventory(tmp_path)
    metrics = compute_repo_complexity_metrics(tmp_path)
    report = _codebase_health(SimpleNamespace(repo_dir=tmp_path))

    assert metrics["total_files"] == len(inventory.modules) == 3
    assert metrics["total_lines"] == sum(item.line_count for item in inventory.modules)
    assert f"**Analyzed:** {len(inventory.modules)} files" in report
    assert f"**Functions:** {len(inventory.functions)}" in report


def test_health_report_renders_size_ratchet_findings_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``codebase_health`` renders the dedicated warn-only findings section
    naming the enforcing surface (official CI) when the validator reports
    findings, and omits it — reporting the green line instead — when the
    validator returns none."""
    from ouroboros import review as review_module

    (tmp_path / "runtime.py").write_text("x = 1\n", encoding="utf-8")

    finding = "byte debt grew: ouroboros/example.py 200001 -> 200002"
    monkeypatch.setattr(review_module, "validate_size_ratchet", lambda *_a, **_k: [finding])
    report = _codebase_health(SimpleNamespace(repo_dir=tmp_path))
    assert "### Size-Ratchet Findings (official CI will enforce)" in report
    assert f"  - {finding}" in report

    monkeypatch.setattr(review_module, "validate_size_ratchet", lambda *_a, **_k: [])
    report = _codebase_health(SimpleNamespace(repo_dir=tmp_path))
    assert "Size-Ratchet Findings" not in report
    assert "Size-ratchet manifest matches the live tree and is shrink-only against the committed authority" in report


def test_staged_tree_is_read_without_taking_the_live_index_lock(tmp_path: Path) -> None:
    """The validator must not die on a concurrent ``.git/index.lock``.

    ``git write-tree`` holds ``index.lock`` with ``LOCK_DIE_ON_ERROR``, so a
    parallel ``git status``/``git diff`` refresh of the same checkout (xdist
    workers, an agent shell) used to kill ``validate_size_ratchet`` with exit
    128 (CI run 31967137491). The staged tree is read from a private index copy.
    """
    from ouroboros.review import _staged_tree_without_index_lock

    repo = tmp_path / "repo"
    _bootstrap_repo(repo)
    (repo / "staged.py").write_text("y = 2\n", encoding="utf-8")
    _git(repo, "add", "staged.py")
    expected = _git(repo, "write-tree")
    assert expected != _git(repo, "rev-parse", "HEAD^{tree}")

    lock = repo / ".git" / "index.lock"
    lock.write_bytes(b"")
    try:
        # The fixture reaches the guarded branch: the plain command really dies here.
        with pytest.raises(subprocess.CalledProcessError):
            _git(repo, "write-tree")
        assert _staged_tree_without_index_lock(repo) == expected
        assert lock.exists()
    finally:
        lock.unlink(missing_ok=True)
    assert _staged_tree_without_index_lock(repo) == expected


def test_function_inventory_parses_each_distinct_module_text_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """One validation run inventories several trees sharing unchanged blobs.

    A function inventory is a pure function of (path, text): it is parsed once
    and reused, so a run that inventories the live tree, the staged index, and
    HEAD/parent refs (pairwise transition) scales with distinct module texts,
    not with trees x modules. A different text or a different path under the
    same text is a cache miss.
    """
    from ouroboros import review as review_module
    from ouroboros.review import GatedModule, _iter_gated_functions_from_modules

    calls: list[str] = []
    real_parse = review_module.ast.parse

    def counting_parse(source, filename="<unknown>", *args, **kwargs):
        calls.append(filename)
        return real_parse(source, filename, *args, **kwargs)

    monkeypatch.setattr(review_module.ast, "parse", counting_parse)
    monkeypatch.setattr(review_module, "_MODULE_FUNCTIONS_CACHE", {})
    text_a = "def one():\n    return 1\n\n\nclass K:\n    def two(self):\n        return 2\n"
    text_b = text_a + "\n\ndef three():\n    return 3\n"
    module = GatedModule("ouroboros/example.py", 7, len(text_a), text_a)

    first = tuple(_iter_gated_functions_from_modules([module]))
    second = tuple(_iter_gated_functions_from_modules([module]))
    assert first == second
    assert [f.qualname for f in first] == ["one", "K.two"]
    assert calls == ["ouroboros/example.py"]

    tuple(_iter_gated_functions_from_modules([GatedModule("ouroboros/example.py", 11, len(text_b), text_b)]))
    tuple(_iter_gated_functions_from_modules([GatedModule("ouroboros/other.py", 7, len(text_a), text_a)]))
    assert calls == ["ouroboros/example.py", "ouroboros/example.py", "ouroboros/other.py"]

    with pytest.raises(ValueError, match="invalid syntax"):
        tuple(_iter_gated_functions_from_modules([GatedModule("ouroboros/bad.py", 1, 8, "def (:\n")]))
