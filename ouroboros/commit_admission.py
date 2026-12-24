"""Deterministic commit-admission preflights (SSOT).

These checks decide whether a candidate tree may spend paid review budget at
all — release-metadata coherence (BIBLE P9), staged-Python syntax, and the
hermetic pytest run whose execution receipt can cover an equivalent later
preflight. They are ADMISSION policy the commit gate runs before any reviewer
is paid (``commit_gate.deterministic_preflight``); the critic delivery (which
model reads the tree, over which transport) is a separate axis and lives on
the review substrate.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import stat
import subprocess
from typing import List, NamedTuple, Optional

from ouroboros.tools.registry import ToolContext
from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger("ouroboros.commit_admission")


def changed_worktree_paths(
    repo_dir: pathlib.Path, paths: list[str] | None = None, *, strict: bool = False
) -> list[str]:
    """Changed worktree paths under the names Git holds (one that is not UTF-8 reads with U+FFFD, as in a packet), an
    untracked folder as one ``dir/`` row, asked by name: a repository's own ``status.showUntrackedFiles=no`` would hide
    new files. Admission and readiness use strict errors instead of empty-on-error."""
    from ouroboros.git_observation import host_git_env
    from ouroboros.tools.review_helpers import parse_changed_paths_from_porcelain_z

    path_args = (["--"] + [str(p) for p in paths]) if paths else []
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain", "-z", "--untracked-files=normal"] + path_args,
            cwd=str(repo_dir), capture_output=True, timeout=10, env=host_git_env(),
        )
        if result.returncode != 0:
            raise RuntimeError(f"git status failed (rc={result.returncode}): "
                               + result.stderr.decode("utf-8", "replace").strip())
    except Exception:
        if strict:
            raise
        return []
    return parse_changed_paths_from_porcelain_z(result.stdout.decode("utf-8", "replace"))


def _version_sync_due(repo_dir: pathlib.Path, paths: list[str] | None) -> bool:
    """The staging sync's trigger: VERSION is selected or changed in the worktree."""
    selected = set(str(p) for p in (paths or []) if str(p).strip())
    return "VERSION" in selected or "VERSION" in set(changed_worktree_paths(repo_dir))


def version_sync_refusal(repo_dir: pathlib.Path, paths: list[str], attribution: dict) -> str:
    """The refusal owed before the sync due for this staging would carry work its selection does not take:
    a carrier it would rewrite and stage whole, or VERSION when it would rewrite carriers from that value,
    holding known foreign changes or uncertain ones the selection left out. Read only; "" lets the sync
    run, clean and selected carriers included."""
    from ouroboros.tools.release_sync import CARRIER_SPAN_PATHS, sync_release_metadata

    foreign = set(attribution.get("excluded_preexisting_dirty") or [])
    held = foreign | set((attribution.get("selection") or {}).get("left_out") or [])
    if not held & CARRIER_SPAN_PATHS or not _version_sync_due(repo_dir, paths):
        return ""
    try:
        writes = set(sync_release_metadata(str(repo_dir), write=False))
    except Exception:  # the sync would stop at the same unreadable carrier, after rewriting those before it
        writes = set(CARRIER_SPAN_PATHS) - {"VERSION"}
    carried = sorted(held & (writes | ({"VERSION"} if writes else set())))
    if not carried:
        return ""
    facts = "; ".join(f"{path} (" + ("already changed when this task's baseline was captured" if path in foreign
                                     else "attribution uncertain, not in paths") + ")" for path in carried)
    remedies = [text for text, owed in (
        ("name an uncertain carrier in paths to review it with that gap disclosed", set(carried) - foreign),
        ("retry known foreign work once it is committed or set aside", set(carried) & foreign)) if owed]
    return ("⚠️ GIT_ATTRIBUTION_BLOCKED: this commit's VERSION sync would rewrite release carriers and stage them "
            f"whole, with work this selection does not take: {facts}. Nothing was synced, staged or reviewed; "
            f"{'; '.join(remedies)}.")


def auto_sync_release_metadata_if_needed(
    ctx: ToolContext,
    repo_dir: pathlib.Path,
    drive_root: pathlib.Path,
    paths: list[str] | None,
) -> list[str]:
    """Sync VERSION-derived carriers before admission snapshot hashing."""
    if not _version_sync_due(repo_dir, paths):
        return []
    try:
        from ouroboros.tools.release_sync import sync_release_metadata
        changed = list(sync_release_metadata(str(repo_dir)) or [])
        if changed:
            subprocess.run(
                ["git", "add", "--", *changed],
                cwd=str(repo_dir),
                capture_output=True,
                text=True,
                timeout=10,
                check=False,
            )
            append_jsonl(drive_root / "logs" / "events.jsonl", {
                "ts": utc_now_iso(),
                "type": "release_metadata_auto_synced",
                "changed_files": changed,
                "task_id": str(getattr(ctx, "task_id", "") or ""),
            })
        return changed
    except Exception as exc:
        log.debug("release metadata auto-sync failed (non-fatal): %s", exc, exc_info=True)
        return []


def read_release_file(repo_dir, path: str, *, source: str) -> str | None:
    """Read exact worktree/index text; absent optional carriers differ from failed reads."""
    if source == "worktree":
        try:
            return (pathlib.Path(repo_dir) / path).read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
    # Establish absence independently: a failed git-show is never empty content.
    present = subprocess.run(
        ["git", "ls-files", "--error-unmatch", "--", path], cwd=str(repo_dir),
        capture_output=True, timeout=10,
    )
    if present.returncode == 1:
        return None
    present.check_returncode()
    result = subprocess.run(
        ["git", "show", f":{path}"], cwd=str(repo_dir), capture_output=True,
        timeout=10, check=True,
    )
    # Decode on the caller thread (Windows pipe-reader errors otherwise disappear),
    # retaining the universal-newline semantics of worktree read_text().
    return result.stdout.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def release_metadata_diagnostics(
    repo_dir, paths: list[str] | None = None, *, source: str = "worktree", read_text=None,
    neutral_allowed: Optional[bool] = None, deleted: list[str] | None = None,
) -> dict:
    """Read-only release report; an index reader may supply already-classified active
    paths (and the ``deleted`` ones it classified apart).

    Source acquisition failures are unavailable evidence, independent of candidate
    findings. Optional carriers absent from older trees remain optional; VERSION
    and README are required when release checks apply. No review state is read.

    Explicit forms, told apart by the diff itself (``report["form"]``): a
    ``numbered`` release touches VERSION and must sync every carrier in the same
    diff; a ``development_marker`` commit, admitted only where the neutral form is,
    opens a cycle the same way, but keeps the download links and takes no history
    row or tag, and later moves those links and that history forward to a later
    release, VERSION untouched; a ``neutral`` contribution (VERSION untouched) must leave every
    version carrier span byte-identical to HEAD, and takes no tag. P9 admits the
    neutral form for a contribution to the official line (the prepared index lane)
    and for a body candidate or authorized managed update (``neutral_allowed``,
    passed by the caller that knows that authority); an ordinary serving commit remains a
    numbered release, including documentation-only changes. A partial carrier
    change is neither form and is reported as such.
    """
    from ouroboros.tools.release_sync import (
        CARRIER_SPAN_PATHS,
        is_development_marker,
        published_download_version,
        release_metadata_findings,
        resolve_release_windows_installer,
    )

    def carrier_texts() -> dict:
        texts = {}
        for path in sorted(CARRIER_SPAN_PATHS):
            try:
                content = read_text(path) if read_text else read_release_file(repo_dir, path, source=source)
                if content is not None:
                    texts[path] = content
                elif path in ("VERSION", "README.md"):
                    unavailable.append(f"{source}:{path} is missing; release checks require this source.")
            except Exception as exc:
                unavailable.append(f"{source}:{path} could not be read ({type(exc).__name__}).")
        return texts

    def _tree_has_file(rel: str) -> bool:
        try:
            if read_text is not None:
                return read_text(rel) is not None
            if source == "worktree":
                try:
                    return stat.S_ISREG((pathlib.Path(repo_dir) / rel).stat().st_mode)
                except (FileNotFoundError, NotADirectoryError):
                    return False
            return read_release_file(repo_dir, rel, source=source) is not None
        except Exception as exc:
            unavailable.append(f"{source}:{rel} could not be read ({type(exc).__name__}).")
            raise

    def _carrier_findings(texts: dict) -> List[str]:
        version = texts.get("VERSION", "").strip()
        surfaces = (texts.get("README.md", ""), texts.get("site/install/index.html", ""), texts.get("docs/install/index.html", ""))
        if not any("[download-" in text or 'data-release-download="' in text for text in surfaces):
            return release_metadata_findings(texts)
        published = published_download_version(*surfaces) if is_development_marker(version) else ""
        try:
            win_installer = resolve_release_windows_installer(
                repo_dir, version, published_version=published, path_exists=_tree_has_file,
            )
        except Exception:
            return release_metadata_findings(texts, check_downloads=False)
        return release_metadata_findings(texts, windows_installer=win_installer)

    report = {"source": source, "status": "clean", "findings": [], "unavailable": []}
    findings, unavailable = report["findings"], report["unavailable"]
    if source not in ("worktree", "index"):
        report.update(status="unavailable", unavailable=["source must be worktree or index"])
        return report
    touched = set(paths or []) if source == "worktree" or read_text else set()
    removed = set(deleted or ())
    try:
        if source == "worktree":
            touched.update(changed_worktree_paths(repo_dir, paths=paths, strict=True))
            if "VERSION" in touched and not (pathlib.Path(repo_dir) / "VERSION").exists():
                removed.add("VERSION")
        elif read_text is None:
            result = subprocess.run(
                ["git", "--no-optional-locks", "diff", "--cached", "--name-status", "--no-renames", "-z"],
                cwd=str(repo_dir),
                capture_output=True, timeout=10, check=True,
            )
            fields = result.stdout.decode("utf-8").split("\0")
            for status, path in zip(fields[::2], fields[1::2]):
                touched.add(path)
                if status == "D":
                    removed.add(path)
        touched |= removed
    except Exception as exc:
        unavailable.append(f"Changed {source} paths could not be read ({type(exc).__name__}).")

    version_in_scope = "VERSION" in touched - removed
    neutral_ok = neutral_allowed if neutral_allowed is not None else source == "index"
    if source == "worktree" and not version_in_scope and (neutral_ok or not touched):
        # Worktree status may list only a rename destination; a carrier renamed
        # away is still a carrier change. Index/read_text discovery includes deletions.
        # Surviving changes already refuse the neutral form where it is not allowed.
        removed |= _removed_carriers(repo_dir, source, paths, unavailable)
        touched |= removed
    if version_in_scope:
        report["form"] = "numbered"
        if source == "index" and version_in_scope and "README.md" not in touched - removed:
            findings.append("Missing from staged: README.md (badge + changelog). Stage all related files together.")
        texts = carrier_texts()
        findings.extend(_carrier_findings(texts))
        if is_development_marker(texts.get("VERSION", "")):
            if neutral_ok:
                report["form"] = "development_marker"
            else:
                findings.append(
                    f"VERSION is the development marker {texts['VERSION'].strip()}, which opens a cycle on the "
                    "official line through a contribution or a body candidate. BIBLE.md P9 makes a commit on the "
                    "serving checkout a numbered release.")
    elif touched:
        report["form"] = "neutral"
        if neutral_ok:
            moved = _moved_carrier_spans(repo_dir, touched & set(CARRIER_SPAN_PATHS), source, read_text, unavailable,
                                         removed)
            if _publishes_release_under_marker(repo_dir, moved):
                report["form"] = "development_marker"
                findings.extend(_carrier_findings(carrier_texts()))
            else:
                findings.extend(_neutral_carrier_findings(moved))
        else:
            findings.append(
                "Changed files are present but VERSION is not in scope. "
                "BIBLE.md P9 requires every commit on the serving checkout to bump VERSION and sync release "
                "artifacts; the version-neutral form belongs to a contribution or a body candidate commit. "
                f"Currently changed/in-scope: {', '.join(sorted(touched))}")
        if not findings and report["form"] == "neutral":
            report["status"] = "not_applicable"
    else:
        report["form"] = "none"
        report["status"] = "not_applicable"
    if unavailable:
        report["status"] = "unavailable"
    elif findings:
        report["status"] = "blocked"
    return report


def _removed_carriers(repo_dir, source: str, paths, unavailable: list) -> set:
    """Carrier files present at HEAD that the selected source deletes or renames away."""
    from ouroboros.tools.release_sync import CARRIER_SPAN_PATHS

    try:
        result = subprocess.run(
            ["git", "--no-optional-locks", "diff", "--cached" if source == "index" else "HEAD", "--no-renames",
             "--name-only", "--diff-filter=D", "-z", "--", *(paths or sorted(CARRIER_SPAN_PATHS))],
            cwd=str(repo_dir), capture_output=True, timeout=10, check=True,
        )
    except Exception as exc:
        unavailable.append(f"Removed {source} carrier files could not be read ({type(exc).__name__}).")
        return set()
    return set(result.stdout.decode("utf-8").split("\0")) & CARRIER_SPAN_PATHS


def _head_text(repo_dir, path: str) -> str | None:
    """HEAD's text for ``path``; None only when HEAD's readable tree lacks it."""
    # Establish absence independently: git-show fails alike for an absent path and an unreadable HEAD.
    listed = subprocess.run(["git", "ls-tree", "-z", "--name-only", "HEAD", "--", path], cwd=str(repo_dir),
                            capture_output=True, timeout=10, check=True)
    if not listed.stdout:
        return None
    shown = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=str(repo_dir), capture_output=True,
                           timeout=10, check=True)
    return shown.stdout.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def _moved_carrier_spans(repo_dir, carriers: set, source: str, read_text, unavailable: list,
                         removed: set = frozenset()) -> dict:
    """``{path: (moved span ids, text after, text at HEAD)}`` for what a change without VERSION moved.

    A ``removed`` carrier file has no span left, and a file HEAD's tree lacks had
    none, so each declared span present on one side only moved. An unreadable HEAD
    is unavailable evidence, never an absent file.
    """
    from ouroboros.tools.release_sync import carrier_spans_for, locate_carrier_span

    spans_moved = {}
    for path in sorted(carriers):
        try:
            after = None if path in removed else (
                read_text(path) if read_text else read_release_file(repo_dir, path, source=source))
            before = _head_text(repo_dir, path)
        except Exception as exc:
            unavailable.append(f"{source}:{path} could not be compared with HEAD ({type(exc).__name__}).")
            continue
        moved = []
        for span in carrier_spans_for(path):
            (status_after, loc_after), (status_before, loc_before) = (locate_carrier_span(after, span),
                                                                       locate_carrier_span(before, span))
            if status_after != status_before or (
                    loc_after and loc_before and after[slice(*loc_after)] != before[slice(*loc_before)]):
                moved.append(span.carrier_id)
        if moved:
            spans_moved[path] = (moved, after, before)
    return spans_moved


def _publishes_release_under_marker(repo_dir, spans_moved: dict) -> bool:
    """BIBLE P9's one carrier change without VERSION: a marker's links and history reach a newer release."""
    from ouroboros.tools.release_sync import (
        PUBLISHED_RELEASE_SPANS, is_development_marker, moves_published_release_forward,
    )

    if "README.md" not in spans_moved or any(set(moved) - PUBLISHED_RELEASE_SPANS for moved, *_ in spans_moved.values()):
        return False
    _moved, after, before = spans_moved["README.md"]
    try:
        marker = is_development_marker(_head_text(repo_dir, "VERSION"))
    except Exception:  # an unreadable HEAD grants nothing; the neutral findings stand
        return False
    return marker and moves_published_release_forward(before or "", after or "")


def _neutral_carrier_findings(spans_moved: dict) -> list:
    """Carrier spans a version-neutral change moved away from HEAD's, as findings."""
    findings = []
    for path, (moved, after, before) in spans_moved.items():
        change = "removes" if after is None else "introduces" if before is None else "alters"
        findings.append(
            f"Version-neutral change {change} the version carrier(s) {', '.join(moved)} in {path} while "
            "VERSION is unchanged. A neutral contribution keeps every carrier span byte-identical to HEAD; "
            "a numbered release bumps VERSION and syncs all carriers in the same diff. Choose one form.")
    return findings


def format_release_metadata_preflight(report: dict) -> Optional[str]:
    """Compatibility error text without collapsing unavailable evidence into a defect."""
    if not report["findings"] and not report["unavailable"]:
        return None
    code = "PREFLIGHT_UNAVAILABLE" if report["unavailable"] else "PREFLIGHT_BLOCKED"
    return (f"⚠️ {code}: Release metadata diagnostics ({report['source']}).\n"
            + "".join(f"  - {message}\n" for message in report["findings"])
            + "".join(f"  - Unavailable: {message}\n" for message in report["unavailable"]))


def preflight_evidence_unavailable(message: Optional[str]) -> bool:
    """Whether a preflight message reports unavailable evidence, not a candidate defect.

    The two admission gates need that split (an unreadable source is an infra
    failure, a bad carrier is the candidate's). Ask the one tool-result
    classifier for the code the agent will see, so neither gate grows a second
    private reading of the same warning text.
    """
    from ouroboros.tools.tool_result import LegacyTextResultAdapter

    return bool(message) and LegacyTextResultAdapter.from_text(
        "preflight_review", message,
    ).status == "unavailable"


def release_metadata_preflight(
    repo_dir: pathlib.Path, commit_message: str, paths: list[str] | None,
    *, source: str = "worktree", neutral_allowed: Optional[bool] = None,
) -> Optional[str]:
    """Cheap deterministic P9/release checks before any paid review spend."""
    return format_release_metadata_preflight(release_metadata_diagnostics(
        repo_dir, paths, source=source, neutral_allowed=neutral_allowed))


def _index_rows(repo_dir: pathlib.Path, rel: str) -> List[List[bytes]]:
    """Every index entry named exactly REL, each ``[mode, object, stage]``, through the work domain's own Git: an
    entry below it, as ``rel/child``, is not REL (#2417). Raises when Git cannot read the index: unknown is no absence."""
    from ouroboros import work_domain

    rows = work_domain.run(
        ["git", "-c", "core.precomposeunicode=false", "--no-optional-locks", "--literal-pathspecs", "ls-files", "-s",
         "-z", "--", rel], cwd=str(repo_dir), capture_output=True, timeout=10, check=True).stdout
    name = rel.encode("utf-8", "surrogateescape")
    return [meta.split() for meta, _tab, path in (row.partition(b"\t") for row in rows.split(b"\0")) if path == name]


def _python_bytes(repo_dir: pathlib.Path, rel: str, source: str) -> Optional[bytes]:
    """REL's exact bytes as SOURCE holds them: the index's stage-0 blob (the version a commit takes) or the file on
    disk. None when that projection holds no such file: a deletion, a directory now at that name, or in the index a
    symlink or gitlink. Raises when the read fails or the entry is unmerged: neither is absence."""
    from ouroboros import work_domain

    if source != "index":
        try:
            return work_domain.read_bytes(repo_dir / rel)
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError):
            return None
    own = _index_rows(repo_dir, rel)
    if not own:
        return None
    mode, sha = next(((m, sha) for m, sha, stage in own if stage == b"0"), (b"", b""))
    if not sha:
        raise RuntimeError("the entry is unmerged")
    if mode in (b"120000", b"160000"):
        return None
    return work_domain.run(["git", "--no-optional-locks", "cat-file", "blob", sha.decode("ascii")],
                           cwd=str(repo_dir), capture_output=True, timeout=10, check=True).stdout


def syntax_preflight_staged_py_files(
    repo_dir: pathlib.Path,
    resolved_paths: List[str],
    *,
    source: str = "worktree",
) -> Optional[str]:
    """Compile staged repo Python files before any paid review spend, as the interpreter reads their bytes (a BOM,
    a PEP 263 declaration, bytes it rejects): the file on disk, or with ``source="index"`` the staged version a
    commit takes. The ``ouroboros/__init__.py`` marker that names an agent repo is looked up in that same
    projection; a read that fails blocks, unchecked."""
    python = [rel for rel in resolved_paths if rel.endswith(".py")]
    if not python:
        return None
    marker = "ouroboros/__init__.py"
    errors: List[str] = []
    try:  # present by entry or path, whatever its bytes: an empty marker is still one
        from ouroboros import work_domain

        agent = bool(_index_rows(repo_dir, marker)) if source == "index" else work_domain.exists(repo_dir / marker)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        agent, python = True, []
        errors.append(f"{marker}:?: its {source} presence could not be read ({exc}); the syntax is unchecked")
    if not agent:
        return None

    for rel in python:
        try:
            data = _python_bytes(repo_dir, rel, source)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:  # a missing Git is no absence
            version = "staged version" if source == "index" else "file on disk"
            errors.append(f"{rel}:?: its {version} could not be read ({exc}); its syntax is unchecked")
            continue
        if data is None:
            continue
        try:
            compile(data, rel, "exec", dont_inherit=True)
        except SyntaxError as exc:
            line = getattr(exc, "lineno", None) or "?"
            msg = getattr(exc, "msg", None) or str(exc)
            errors.append(f"{rel}:{line}: {msg}")
        except ValueError as exc:
            # Null bytes and tokenizer rejects are syntax preflight blockers too.
            errors.append(f"{rel}:?: {exc}")

    if not errors:
        return None

    return (
        "⚠️ PREFLIGHT_BLOCKED: syntax errors:\n"
        + "\n".join(f"- {err}" for err in errors)
        + "\n\nFix the syntax error(s) above and re-run commit_reviewed. "
        "No reviewer was paid for this candidate."
    )


class PreflightTestProof(NamedTuple):
    """Process-held receipt of the runner's tested checkout and workload.

    Every workload binds HEAD as well as candidate files and the installed
    index: even an ordinary unmarked test can read committed Git content.
    No phase label, generated probe nonce or temporary pathname is a workload.
    A later process reuses only a complete default run, through its unsigned
    durable receipt (``preflight_receipts``).
    """

    tree: str
    index_tree: str
    workload: tuple
    head: str
    selection: object = None

    @property
    def tested_checkout(self) -> dict:
        return worktree_test_identity(self.head, self.tree, self.index_tree)

    @property
    def tier(self) -> str:
        if self.selection is not None:
            return self.selection.tier
        from ouroboros.preflight_inventory import MODULE
        from ouroboros.preflight_runner import DEFAULT_PYTEST_ARGS, SINGLE_PASS_ARGS

        specs = self.workload[0]
        complete = ([spec[0] for spec in specs] == ["parallel", "serial"]
                    and all(spec[1][0] == "tests/" for spec in specs))
        # OUROBOROS_PREFLIGHT_SERIAL's one pass, or an explicitly empty argv.
        legacy = len(specs) == 1 and tuple(specs[0][1]) in {
            (*args, *plugin) for args in (DEFAULT_PYTEST_ARGS, SINGLE_PASS_ARGS) for plugin in ((), ("-p", MODULE))}
        return "full" if complete or legacy else "selected"

    def covers(self, candidate: PreflightTestProof | None) -> bool:
        return candidate is not None and self == candidate


def worktree_test_identity(head, tree, index_tree) -> dict:
    """The hermetic test command starts in the disposable working files, with its own HEAD and index."""
    relation = "unknown" if not (tree and index_tree) else "same_git_tree" if tree == index_tree else "different_git_tree"
    return {"head": head, "tree": tree, "index_tree": index_tree, "file_surface": "worktree", "worktree_vs_index": relation}


def _executable_identity(executable: str) -> tuple:
    import shutil

    # Python locates pyvenv.cfg from the invocation path, before resolving the
    # binary symlink. Equal binary/stat facts need not mean the same environment.
    invocation = pathlib.Path(shutil.which(executable) or executable).absolute()
    path = invocation.resolve(strict=True)
    stat = path.stat()
    return str(invocation), str(path), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def workload_fingerprint(workload: tuple) -> str:
    return hashlib.sha256(json.dumps(workload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _proof_disclosure_identity(proof: PreflightTestProof, evidence) -> dict:
    return {"type": "preflight_test_proof", "head": proof.head, "tree": proof.tree, "index_tree": proof.index_tree,
            "workload_fingerprint": workload_fingerprint(proof.workload), "evidence": evidence}


def preflight_proof_disclosure(ctx, proof: PreflightTestProof, *, previous: bool = False) -> dict:
    """Read the proof's own event, not an equal checkout's other workload or evidence folder."""
    evidence = getattr(ctx, "_preflight_previous_evidence" if previous else "_preflight_test_evidence", None)
    row = getattr(ctx, "_preflight_test_disclosure", None)
    if not evidence or not isinstance(row, dict):
        return {}
    return row if all(row.get(key) == value for key, value in _proof_disclosure_identity(proof, evidence).items()) else {}


def log_preflight_test_proof(ctx, proof: PreflightTestProof, *, reused: bool, phase: str,
                             passes: list[tuple[str, float]] | None = None, receipt: dict | None = None,
                             empty_lanes: list[str] | None = None, kept: dict | None = None) -> None:
    """Disclose the runner's actual proof on the existing event log.

    ``passes`` are the executed passes' own `(label, seconds)`. A green run renders
    no pytest output at all, so this row is the only durable record of what the gate
    cost against `budget_sec`; a reused proof executed nothing and reports none.
    ``receipt`` is the durable receipt's disclosure (``preflight_receipts``). The same
    row stays on the ctx as the source of the reviewer exhibit (``execution_exhibit``).
    ``empty_lanes`` are the lanes the proof's run observed collecting no test (a green
    gate tolerates one, the exhibit must not call it green). ``kept`` are the red tests
    that run accepted as none of its change's (``preflight_whose.excused``): whoever
    accepts the proof reads them here. A reused process proof
    passes none and keeps all three from the row of THIS exact proof, so a proof taken
    from a receipt keeps that receipt as its provenance; any other row lends nothing.
    """
    from ouroboros.preflight_receipts import canonical_data_root
    from ouroboros.preflight_inventory import scope_record

    if reused and receipt is None and empty_lanes is None:
        prior = preflight_proof_disclosure(ctx, proof, previous=True)
        receipt, empty_lanes, kept = prior.get("receipt"), prior.get("empty_lanes"), prior.get("not_this_change")
    event = {
        **_proof_disclosure_identity(proof, getattr(ctx, "_preflight_test_evidence", None)), "ts": utc_now_iso(),
        "action": "reused" if reused else "created", "phase": phase,
        "task_id": str(getattr(ctx, "task_id", "") or ""),
        "pass_seconds": dict(passes or ()), "budget_sec": proof.workload[1],
        **scope_record(proof, getattr(ctx, "_preflight_test_inventory", None)),
        **({"receipt": receipt} if receipt is not None else {}),
        **({"empty_lanes": list(empty_lanes)} if isinstance(empty_lanes, list) else {}),
        **({"not_this_change": kept} if kept else {}),
    }
    ctx._preflight_test_disclosure = event
    root = canonical_data_root(ctx)
    try:
        if root and append_jsonl(pathlib.Path(root) / "logs" / "events.jsonl", event):
            return  # append_jsonl also forwards through the worker/server log sink.
    except Exception:
        log.warning("Preflight proof event could not be persisted", exc_info=True)
    # Diagnostics cannot turn completed tests into a failed gate. Keep the
    # binding visible even when no data root or durable log is available.
    log.warning("Preflight proof event (not persisted): %s", json.dumps(event, sort_keys=True))


def preflight_test_workload(
    repo, *, timeout=None, pytest_args=None, passes=None, agent_python=None, probe_module="", selection=None,
    packages=None, data_root=None, lock=None,
) -> tuple:
    """Effective runner inputs, with generated paths and probe names normalized.

    ``packages``: the identity of the managed packages a run tested ("" for none); omitted, of those a run would
    test now under the caller's ``data_root`` by the runtime ``lock`` (``preflight_packages``; HEAD's by default).
    Only an interpreter that has them gains this last element; every other workload keeps its shape."""
    import sys
    from ouroboros import preflight_packages, preflight_probe, preflight_runner as pr
    from ouroboros.preflight_node import candidate_node_tests, resolve_node
    from ouroboros.process_containment import CONTAINMENT_ENV_PREFIX
    from ouroboros.test_environment import OUTPUT_LOCATION_KEYS, default_temp_parent
    from ouroboros.preflight_inventory import MODULE, selection_passes
    from ouroboros.test_parallelism import requested_workers

    base = default_temp_parent() / "ouroboros-preflight-contract"
    # The Node tests the run executes: a selection's floor, else every web test (`test_selection.node_scope`).
    floor = getattr(selection, "node_tests", None)
    node_tests = tuple(candidate_node_tests(repo)) if floor is None else tuple(floor)
    node = resolve_node() if node_tests else None
    # The workload names the requested worker count. The count free memory admits
    # is an execution fact frozen in the run's own probe, so a memory sample never
    # changes what a proof covers, and naming the workload reads no memory at all.
    env = pr._preflight_env(base, base / "repo", create=False, workers=requested_workers(os.cpu_count() or 1), node=node)
    # Containment membership stays in the child env (an outer reap must see the
    # tree), but its keys are per-launch nonces, not test inputs. Evidence and
    # diagnostic destinations are output locations, never part of what a proof covers.
    environment = hashlib.sha256(json.dumps({key: value for key, value in env.items()
                                             if not key.startswith(CONTAINMENT_ENV_PREFIX)
                                             and key not in OUTPUT_LOCATION_KEYS},
                                            sort_keys=True).encode()).hexdigest()
    python = agent_python or os.environ.get("OUROBOROS_AGENT_PYTHON") or sys.executable or "python3"
    specs = passes if passes is not None else (
        selection_passes(selection) if pytest_args is None else pr._preflight_pass_specs(pytest_args))
    packages = preflight_packages.installed_identity(python, data_root, repo, lock) if packages is None else packages
    return (
        tuple((p.label, tuple(preflight_probe.WORKER_PROBE_MODULE if probe_module and arg == probe_module else
                             MODULE if arg.startswith(MODULE + "_") else arg
                             for arg in p.args), p.parallel) for p in specs),
        pr._resolve_preflight_timeout(timeout, unbounded=pr._unbounded(selection, pytest_args)),
        environment, _executable_identity(python),
        (_executable_identity(node), node_tests) if node_tests else (),
        preflight_probe.WORKER_PROBE_SOURCE,
    ) + (((preflight_packages.WORKLOAD, packages),) if packages else ())


def capture_preflight_test_subject(
    repo, *, timeout=None, pytest_args=None, passes=None, agent_python=None, probe_module="", selection=None,
    packages=None, data_root=None, lock=None,
) -> PreflightTestProof | None:
    """Describe the actual checkout before execution, or decline reuse.

    Reuse the candidate serializer, pass compiler and environment owner. This
    is not persisted authority and cannot turn a skipped/failed run into proof.
    """
    from ouroboros import preflight_runner as pr
    from supervisor.update_candidate import worktree_snapshot_tree

    repo = pathlib.Path(repo).resolve()
    try:
        index_tree, error = pr._capture_source_index_tree(repo, 8000)
        if error or not index_tree:
            return None
        tree, error = worktree_snapshot_tree("HEAD", cwd=str(repo))
        if error or not tree:
            return None
        head = pr._run_git(repo, ["rev-parse", "HEAD"])
        if head.returncode:
            return None
        head = head.stdout.strip()
        workload = preflight_test_workload(
            repo, timeout=timeout, pytest_args=pytest_args, passes=passes,
            agent_python=agent_python, probe_module=probe_module, selection=selection, packages=packages,
            data_root=data_root, lock=lock,
        )
        return PreflightTestProof(tree, index_tree, workload, head, selection)
    except (OSError, RuntimeError, subprocess.SubprocessError, TypeError, ValueError):
        log.debug("test workload could not be bound; no proof reuse", exc_info=True)
        return None


def preflight_test_proof_matches(ctx, repo, *, require_full=True) -> bool:
    proof = getattr(ctx, "_preflight_test_proof", None)
    if not isinstance(proof, PreflightTestProof) or (require_full and proof.tier != "full"):
        return False
    from ouroboros.preflight_packages import lock_of
    from ouroboros.preflight_receipts import canonical_data_root
    from ouroboros.test_selection import refresh_selection

    selection = refresh_selection(pathlib.Path(repo), proof.selection) if proof.selection else None
    return proof.covers(capture_preflight_test_subject(repo, selection=selection, data_root=canonical_data_root(ctx),
                                                       lock=lock_of(proof.workload)))


def preflight_test_workload_unchanged(proof, repo, *, timeout, pytest_args, data_root=None, packages=None) -> bool:
    try:
        return (pytest_args is not None or proof.tier == "full") and proof.workload == preflight_test_workload(
            repo, timeout=timeout, pytest_args=pytest_args, data_root=data_root, packages=packages)
    except (OSError, RuntimeError, subprocess.SubprocessError, TypeError, ValueError):
        return False  # inability to bind reuse is not a failed test


def selected_workload_unchanged(proof, repo, *, timeout, selection, data_root=None, packages=None) -> bool:
    """Selected proof reuse is separate from the full workload check."""
    from ouroboros.test_selection import refresh_selection

    try:
        return selection == refresh_selection(pathlib.Path(repo), selection) and proof.workload == preflight_test_workload(
            repo, timeout=timeout, selection=selection, data_root=data_root, packages=packages)
    except (OSError, RuntimeError, subprocess.SubprocessError, TypeError, ValueError):
        return False


def run_tests_preflight_with_proof(ctx: ToolContext, *, runner) -> Optional[str]:
    """Run the caller's seam; only the hermetic runner can attest execution.

    None includes no-suite and policy skips. The runner stamps the ctx only
    after every applicable lane and containment check succeeded (or matched a
    process-held proof or an unsigned durable receipt). Managed telemetry
    consumes that proof, never a later live-tree snapshot.
    """
    from ouroboros.tools.registry import _authorized_managed_update_resolver

    force = _authorized_managed_update_resolver(ctx)
    ctx._preflight_tests_passed = False
    test_err = runner(ctx, force=True) if force else runner(ctx)
    if test_err:
        ctx._preflight_test_proof = None
        return str(test_err)
    if not ctx._preflight_tests_passed:
        ctx._preflight_test_proof = None
        return None
    try:
        from supervisor.update_merge import record_managed_tests_proof

        if force:
            record_managed_tests_proof(ctx, force=True)
        else:
            record_managed_tests_proof(ctx)
    except Exception:
        log.debug("managed tests evidence recording failed", exc_info=True)
    return None
