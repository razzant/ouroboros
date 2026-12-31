"""Unsigned durable receipts of a complete hermetic test gate.

``commit_admission.PreflightTestProof`` is process-held, so a new process or a
Restart repeated the whole battery for an unchanged subject. Owner decision 3A
(12.10.2026): one full run per fixed code version, accepted after a restart
when everything matches, shown to reviewers, unsigned. This module keeps ONE
small JSON per exact identity under the caller's canonical data root. Only
``preflight_runner.run_hermetic_pytest`` writes it, after a complete run (the
node lane when the candidate carries web tests, the xdist ``not exclusive`` pass
(a ``serial("<resource>")`` group stays in it) green on two observed xdist workers
or the one admitted, the ``serial("exclusive")`` pass without xdist flags, a proven
containment reap). That runner reads it at its existing reuse
seam after the baseline and assembly checks; adoption reads it for exactly its
commit (``preflight_qualification.receipt_for_commit``).

A run whose red tests are none of the change's (``preflight_whose``) is a complete
run too. It never reads as "passed": its result is ``NO_NEW_RED`` and it names those
tests and the commits they were asked on, for which alone it holds.

A run of the full battery writes schema 1. A SELECTED run (owner choice A,
21.10.2026: local adoption may rest on exact selected qualification) is durable
only as an exact commit, the one subject adoption can name, or as an official update's
resolution, which a restart may interrupt before its commit; as schema 2 with its
selection scope (base, policy, changed paths, authored widening) in the identity:
every full-only reader, of any version, accepts schema 1 alone and skips it.

The identity is the process-held proof (tested HEAD, tree, index and effective
workload), the installation the test interpreter loads (probed under the exact
scrubbed child environment), the Git the tests invoke, and the executing
source of THIS process: a one-time baseline taken where its code generation is
loaded, re-read from disk before reuse and after green. A process whose loaded
code may predate the disk, or that never captured, still runs the tests; it
only cannot accept or mint a receipt.

Unsigned: the file is ordinary local writable state and a permitted writer can
forge it; nothing here authenticates a writer or a malicious local edit. A
receipt records one historical accepted execution, never "the latest attempt
passed", and a later red run deletes nothing.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import re
import shutil
import subprocess
import threading
from typing import Any, Callable, Optional

log = logging.getLogger(__name__)

RECEIPT_SCHEMA = 1
SELECTED_SCHEMA = 2  # a selected-tier record: never a full one, whatever reads it
NO_NEW_RED = "no_new_red"  # an accepted run with red tests, none of them this change's; never worded as "passed"
ACCEPTED = ("passed", NO_NEW_RED)
RECEIPTS_DIR = "preflight_receipts"  # <canonical data root>/state/preflight_receipts/<key>.json

# The executing implementation a server, worker or standalone review entry runs its
# gate from: Python beneath these trees of the package root, plus the root entry files.
_SOURCE_TREES = ("ouroboros", "supervisor", "scripts")
_SOURCE_FILES = ("server.py", "launcher.py")

_baseline_lock = threading.Lock()
_baseline: Optional[str] = None  # None: never captured; "": unavailable for this memory image


def canonical_data_root(ctx: Any) -> Optional[pathlib.Path]:
    """The caller's canonical data root, chosen from its own metadata before any test
    isolation (``tool_access_paths``: task budget root, ctx budget root, drive root);
    ``None`` for a ctx that names none."""
    from ouroboros.tool_access_paths import canonical_data_root as _canonical

    metadata = getattr(ctx, "task_metadata", None)
    named = ((metadata.get("budget_drive_root") if isinstance(metadata, dict) else "")
             or getattr(ctx, "budget_drive_root", "") or getattr(ctx, "drive_root", ""))
    return _canonical(ctx) if str(named or "").strip() else None


def _raise(error: OSError) -> None:
    raise error


def executing_source_digest() -> str:
    """sha256 over every executing ``.py`` file's root-relative path and bytes."""
    import ouroboros

    root = pathlib.Path(ouroboros.__file__).resolve().parent.parent
    if not (root / "ouroboros" / "__init__.py").is_file():
        raise OSError(f"the executing package is not on disk under {root}")
    digest = hashlib.sha256()

    def add(relative: str, content: Optional[bytes]) -> None:
        digest.update(relative.encode("utf-8", "surrogateescape") + b"\0"
                      + (hashlib.sha256(content).digest() if content is not None else b"absent"))

    for name in _SOURCE_FILES:
        add(name, (root / name).read_bytes() if (root / name).is_file() else None)
    for tree in _SOURCE_TREES:
        if not (root / tree).is_dir():
            add(tree, None)
            continue
        for directory, subdirs, names in os.walk(root / tree, onerror=_raise):
            subdirs[:] = sorted(name for name in subdirs if name != "__pycache__")
            for name in sorted(names):
                if name.endswith(".py"):
                    path = pathlib.Path(directory, name)
                    add(path.relative_to(root).as_posix(), path.read_bytes())
    return digest.hexdigest()


def capture_executing_source_baseline() -> str:
    """Pin this process's executing source ONCE, where its code generation is loaded.

    Callers: ``server.py`` at import; the pool worker's entry, including a worker whose
    ``__main__`` imports no server; and the standalone review entry before the rest of
    the body loads. Whether a forkserver preloads the main module or a child re-imports
    it depends on the Python runtime and entrypoint, not the new child's PID. The first capture wins for the life of the memory image: a fork or
    forkserver child inherits the value with the modules it inherits and never recaptures
    because its PID changed. An unreadable inventory leaves this image permanently without
    a baseline — a later disk read is not the loaded generation.
    """
    global _baseline
    if _baseline is None:
        with _baseline_lock:
            if _baseline is None:
                try:
                    _baseline = executing_source_digest()
                except (OSError, ValueError):
                    log.warning("Executing-source baseline unavailable; durable test receipts are off",
                                exc_info=True)
                    _baseline = ""
    return _baseline


def _source_status() -> tuple[str, str]:
    """``(digest, "")`` while the disk holds the bytes this process loaded, else ``("", why)``."""
    if not _baseline:
        return "", "no executing-source baseline was captured where this process loaded its code"
    try:
        current = executing_source_digest()
    except (OSError, ValueError) as exc:
        return "", f"the executing source could not be re-read ({type(exc).__name__})"
    if current != _baseline:
        return "", "the executing source changed after this process loaded it"
    return current, ""


# The SELECTED test interpreter under the exact scrubbed child environment and import
# order (no -I/-E), from the gate's own temp root rather than the candidate tree.
# Metadata hashes catch same-version reinstalls; site-packages bytes are not rehashed,
# so a manual in-place edit absent from metadata stays a local-trust limit.
_INSTALLATION_PROBE = r"""
import hashlib, json, os, platform, site, sys, sysconfig
from importlib import metadata
temp = sys.argv[1]
def local(path):
    path = str(path)
    return "<preflight-temp>" + path[len(temp):] if path.startswith(temp) else path
def text_digest(text):
    return None if text is None else hashlib.sha256(text.encode("utf-8", "surrogateescape")).hexdigest()
def file_digest(path):
    try:
        with open(path, "rb") as stream:
            return hashlib.sha256(stream.read()).hexdigest()
    except OSError:
        return None
dists, unidentified = [], []
for dist in metadata.distributions():
    where = local(getattr(dist, "_path", "") or dist.locate_file(""))
    meta, record, direct = (dist.read_text(name) for name in ("METADATA", "RECORD", "direct_url.json"))
    try:
        editable = bool((json.loads(direct) if direct else {}).get("dir_info", {}).get("editable"))
    except (ValueError, AttributeError):
        editable = True
    if editable or meta is None or record is None:
        unidentified.append(where)
    dists.append([where, text_digest(meta), text_digest(record), text_digest(direct)])
sites = [p for p in site.getsitepackages() + ([site.getusersitepackages()] if site.ENABLE_USER_SITE else [])
         if os.path.isdir(p)]
hooks = sorted([local(os.path.join(d, n)), file_digest(os.path.join(d, n))] for d in sites
               for n in os.listdir(d) if n.endswith(".pth") or n in ("sitecustomize.py", "usercustomize.py"))
print(json.dumps({
    "python": [sys.version, sys.implementation.name, sys.implementation.cache_tag, sys.platform,
               sysconfig.get_platform(), platform.platform()],
    "prefix": [sys.executable, sys.prefix, sys.base_prefix, sys.exec_prefix],
    "pyvenv_cfg": file_digest(os.path.join(sys.prefix, "pyvenv.cfg")),
    "path": [local(p) for p in sys.path[1:]],
    "distributions": dists, "site_hooks": hooks, "unidentified": unidentified,
}))
"""


def _digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _installation_identity(agent_python: str, env: dict, temp_root: pathlib.Path) -> tuple[Optional[dict], str]:
    """What the test interpreter loads and which Git the tests invoke, or ``(None, why)``.

    Physical paths stay in the identity, so another venv or a relocated (translocated)
    bundle is an intentional miss. ``git --version`` covers a shim whose own file never
    changes when the toolchain behind it does.
    """
    from ouroboros.commit_admission import _executable_identity

    try:
        probe = subprocess.run([agent_python, "-c", _INSTALLATION_PROBE, str(temp_root)], cwd=str(temp_root),
                               env=env, capture_output=True, text=True, timeout=120)
        if probe.returncode != 0:
            return None, f"the installation probe exited {probe.returncode}"
        installation = json.loads(probe.stdout)
        if installation["unidentified"]:
            return None, "editable or unidentifiable distributions: " + ", ".join(installation["unidentified"][:3])
        git = shutil.which("git", path=env.get("PATH"))
        if not git:
            return None, "no git on the test PATH"
        version = subprocess.run([git, "--version"], cwd=str(temp_root), env=env,
                                 capture_output=True, text=True, timeout=60)
        if version.returncode != 0:
            return None, f"git --version exited {version.returncode}"
        installation["git"] = [list(_executable_identity(git)), version.stdout.strip()]
        return installation, ""
    except (OSError, subprocess.SubprocessError, ValueError, KeyError, TypeError) as exc:
        return None, f"the installation could not be identified ({type(exc).__name__})"


_PROVENANCE = ("created_at", "task_id", "phase")


_SCOPE_TYPES = {"base": str, "policy": str, "changed": list, "extra_tests": list, "full_tests": bool,
                "test_reason": str}


def _node_facts(node_tests) -> dict:
    """What a selected record states of its Node lane: how many web test files ran and which (a digest, no list)."""
    return {"count": len(node_tests), "digest": _digest(sorted(node_tests))}


def _record_problem(document: Any, identity: dict, node_tests) -> str:
    """Why a receipt record cannot stand for this identity's complete run, or ``""``.

    Proportional coherence, not a forgery defence (the file is unsigned): the lanes must
    be the ones THIS identity's recipe requires — the node lane exactly when it requires web
    tests (``node_tests``, web-relative), a non-empty parallel lane on two observed workers
    (or the one the budget admitted), the serial lane — and the record must keep its run's
    provenance. A selected record also keeps its whole selection scope, and only a selected
    one does; it names the web tests it ran, since its Node lane may be a floor of them. A
    ``NO_NEW_RED`` record names the red tests it accepted, and only such a record does.
    """
    if not isinstance(document, dict):
        return "not a JSON object"
    schema = identity.get("schema") if isinstance(identity, dict) else None
    if schema not in (RECEIPT_SCHEMA, SELECTED_SCHEMA) or (schema == SELECTED_SCHEMA) != (
            identity.get("tier") == "selected"):
        return "schema does not match"
    result, kept = document.get("result"), document.get("not_this_change")
    for key, expected in (("schema", schema), ("identity", identity), ("authenticity", "unsigned"),
                          ("result", NO_NEW_RED if kept else "passed")):
        if document.get(key) != expected:
            return f"{key} does not match"
    if kept and not (isinstance(kept, dict) and isinstance(kept.get("starts"), list) and bool(kept["starts"]) >= bool(kept.get("before"))
                     and any(isinstance(kept.get(key), list) and kept[key] for key in ("before", "flaky"))):
        return "the accepted red tests are not named"
    scope = identity.get("scope")
    if schema == SELECTED_SCHEMA and not (isinstance(scope, dict) and set(scope) == set(_SCOPE_TYPES) and all(
            type(scope[key]) is kind for key, kind in _SCOPE_TYPES.items()) and not scope["full_tests"]):
        return "the selection scope is incomplete"
    lanes, seconds = document.get("lanes"), document.get("pass_seconds")
    if not isinstance(lanes, dict) or lanes.get("node") != (result if node_tests else "absent"):
        return "the node lane does not match the recipe this candidate requires"
    if schema == SELECTED_SCHEMA and node_tests and lanes.get("node_tests") != _node_facts(node_tests):
        return "the node lane did not run the web tests this selection requires"
    # The live proof's rule: two observed workers, or the one the memory budget admitted.
    workers, admitted = lanes.get("parallel_workers"), lanes.get("admitted_workers", 2)
    if (type(workers) is not int or type(admitted) is not int or admitted < 1
            or workers < min(2, admitted) or lanes.get("serial") not in (result, "empty")):
        return "the parallel/serial lane evidence is incomplete"
    if (not isinstance(seconds, dict) or set(seconds) != {"parallel", "serial"}
            or any(type(value) not in (int, float) or value < 0 for value in seconds.values())):
        return "the executed passes are not the parallel and serial lanes"
    if not all(isinstance(document.get(key), str) for key in _PROVENANCE) or not (
            document["created_at"] and document["phase"]):
        return "the original run's provenance is missing"
    return ""


class GateReceipt:
    """The durable identity of one complete gate attempt, or why it has none.

    ``status`` discloses what happened (``declined``, ``absent``, ``unreadable``,
    ``invalid``, ``reused``, ``published``, ``unwritten``); it is diagnostics, and no
    status ever turns a red or skipped gate green. ``origin`` is the reused record's own
    provenance (when, by which task, in which phase that run happened), ``empty_lanes``
    the lanes that run observed collecting no test and ``kept`` the red tests it accepted.
    """

    def __init__(self, path: Optional[pathlib.Path], identity: dict, reason: str = "", node_tests=()) -> None:
        self.path, self.identity, self.reason, self.node_tests = path, identity, reason, tuple(node_tests)
        self.status = "declined" if path is None else "unchecked"
        self.origin: dict = {}
        self.counts: dict = {}  # a selected record's selection size, disclosure only
        self.empty_lanes: Optional[list] = None
        self.evidence, self.kept = None, None

    @classmethod
    def prepare(cls, ctx: Any, subject: Any, passes, probe_module: str, agent_python: str,
                temp_root: pathlib.Path, worktree: pathlib.Path) -> "GateReceipt":
        """Bind the identity before any lane runs; any missing fact declines durability only."""
        from ouroboros import preflight_runner as pr
        from ouroboros.commit_admission import workload_fingerprint

        if subject is None:
            return cls(None, {}, "no tested subject (no caller ctx, or the checkout could not be bound)")
        if [spec.label for spec in passes] != ["parallel", "serial"] or probe_module not in passes[0].args:
            return cls(None, {}, "not the complete default recipe")
        selected = subject.tier != "full"
        if selected and (subject.selection is None or not subject.selection.official and not (
                subject.tree == subject.index_tree == pr._run_git(
                    worktree, ["rev-parse", "--verify", f"{subject.head}^{{tree}}"]).stdout.strip())):
            return cls(None, {}, "a selected run is durable only as an exact commit")
        root = canonical_data_root(ctx)
        if root is None:
            return cls(None, {}, "no canonical data root")
        source, why = _source_status()
        if not source:
            return cls(None, {}, why)
        installation, why = _installation_identity(agent_python, pr._preflight_env(temp_root, worktree), temp_root)
        if installation is None:
            return cls(None, {}, why)
        identity = {"schema": RECEIPT_SCHEMA, "head": subject.head, "tree": subject.tree,
                    "index_tree": subject.index_tree, "workload": workload_fingerprint(subject.workload),
                    "installation": _digest(installation), "source": source}
        if selected:  # a full identity keeps exactly its historical keys, so old receipts still match
            identity.update(schema=SELECTED_SCHEMA, tier="selected", scope=subject.selection.scope())
        receipt = cls(root / "state" / RECEIPTS_DIR / f"{_digest(identity)}.json", identity,
                      node_tests=subject.workload[4][1] if subject.workload[4] else ())
        if selected:
            record = subject.selection.record()
            receipt.counts = {key: record[key] for key in ("rule", "file_count", "omitted_files")}
        return receipt

    @property
    def key(self) -> str:
        return self.path.stem if self.path is not None else ""

    def covered(self, starts=()) -> bool:
        """Whether a coherent receipt of exactly this identity exists for a change from ``starts``; any doubt reads as
        absent."""
        from ouroboros.preflight_whose import still_holds

        if self.path is None:
            return False
        try:
            document = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self.status = "absent"
            return False
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            self.status, self.reason = "unreadable", type(exc).__name__
            log.warning("Preflight receipt %s is unreadable; running the gate", self.path, exc_info=True)
            return False
        problem = _record_problem(document, self.identity, self.node_tests) or (
            "" if still_holds(document.get("not_this_change"), starts) else "its red tests were red before another commit")
        if problem:
            self.status, self.reason = "invalid", problem
            log.warning("Preflight receipt %s is not usable (%s); running the gate", self.path, problem)
            return False
        self.status, self.origin = "reused", {key: document[key] for key in _PROVENANCE}
        self.evidence, self.kept = document.get("evidence"), document.get("not_this_change")
        # Only a non-empty parallel lane is ever published; the serial lane may have been empty.
        self.empty_lanes = ["serial"] if document["lanes"]["serial"] == "empty" else []
        return True

    def publish(self, ctx: Any, temp_root: pathlib.Path, worktree: pathlib.Path, agent_python: str,
                empty_passes: list, phase: str, timings: list, node_tests, parts: list, kept=None) -> None:
        """Write the receipt after a complete accepted run whose identity held throughout.

        Called only once every lane is green or its reds are ``kept`` as none of the change's
        (``preflight_whose.excused``), containment proven and its Node lane's
        proved files (``node_tests``) matched to the identity's. A source or
        installation that moved during the run, an empty parallel lane or fewer
        observed workers than the gate requires (two, or the one admitted) decline; a
        write failure is logged. Neither changes the verdict the runner returns. ``parts``
        are the workers observed in each part of the xdist pass (None: it ran no test): the
        record keeps the fewest and, of a divided pass, how many parts it went in.
        """
        from ouroboros import preflight_runner as pr
        from ouroboros.utils import atomic_write_json, utc_now_iso

        if self.path is None:
            return
        try:
            workers = min((count for count in parts if count is not None), default=0)
            admitted = pr.allocated_worker_count(temp_root)
            reason = ("the parallel pass collected no tests" if "parallel" in empty_passes else
                      f"{workers} observed xdist worker(s)" if workers < min(pr.MIN_PREFLIGHT_WORKERS, admitted) else "")
            if not reason:
                reason = _source_status()[1]
            if not reason:
                installation, reason = _installation_identity(
                    agent_python, pr._preflight_env(temp_root, worktree), temp_root)
                if installation is not None and _digest(installation) != self.identity["installation"]:
                    reason = "the installation changed during the run"
            if reason:
                self.status, self.reason = "declined", reason
                return
            self.evidence = getattr(ctx, "_preflight_test_evidence", None)
            # A full record keeps its historical lanes: its Node lane is every web test by construction.
            selected, result = self.identity["schema"] == SELECTED_SCHEMA, NO_NEW_RED if kept else "passed"
            ran = {"node_tests": _node_facts(node_tests)} if selected and node_tests else {}
            atomic_write_json(self.path, {
                "schema": self.identity["schema"], "identity": self.identity, "result": result,
                **({"not_this_change": kept} if kept else {}), "authenticity": "unsigned",
                "lanes": {"node": result if node_tests else "absent", **ran, "parallel_workers": workers,
                          "admitted_workers": admitted, "serial": "empty" if "serial" in empty_passes else result,
                          **({"parallel_parts": len(parts)} if len(parts) > 1 else {})},
                "pass_seconds": dict(timings), "phase": phase,
                "task_id": str(getattr(ctx, "task_id", "") or ""), "created_at": utc_now_iso(),
                "evidence": getattr(ctx, "_preflight_test_evidence", None),
                **({"selection": self.counts} if self.counts else {}),
            })
            self.status = "published"
        except Exception as exc:  # durability is an optimization; the verdict is already decided
            self.status, self.reason = "unwritten", f"{type(exc).__name__}: {exc}"
            log.warning("Preflight receipt %s could not be written", self.path, exc_info=True)

    def disclosure(self) -> dict:
        """The event-log projection: disclosure, never authority."""
        return {"status": self.status, "key": self.key, **({"reason": self.reason} if self.reason else {}),
                **({"evidence": self.evidence} if self.evidence else {}),
                **({"origin": dict(self.origin)} if self.origin else {})}


# ----------------------------------------------------------------- reviewer exhibit
# ``preflight_execution``: the gate's execution fact, frozen once per wave BEFORE any
# brief is sized or hashed, rendered inline to every seat, carried in each seat's
# persisted ``ReviewRequest.evidence`` and in the ledger record, and read back from
# that frozen request on a pending rejoin — never rebuilt from a later ctx. A wave
# nobody supplied one for (a standalone ``review_change``, a legacy pending wave)
# stays ``unobserved``. It enters no retry, reuse or contract identity.
#
# ``status`` is the proof claim alone (the ledger's ``tests`` is its projection): ``passed``,
# or ``no_new_red`` with the red tests in ``not_this_change``, or ``not_run``;
# ``observed`` (present only when non-empty) keeps what a ``not_run`` would otherwise
# erase: the latest run of this process that minted no green proof, a green run of
# other bytes or another workload, a review-preparation finding the wave continued
# past. Each names its source and how it relates to the subject; none is ever proof.
# A runner diagnosis or a finding is frozen whole, credentials redacted: the runner
# already bounds its diagnosis (``max_output``, tail kept), so no second cut drops
# the failing test it names; the run's result.json keeps the unredacted text. Unless
# the run's own record names a post-commit run, the seat-visible text of a run shows
# the run's known locations as markers (``_PRIVATE``) and says so, and a recorded command or diagnosis hides
# the value of a flag or an assignment named like a secret (``_argv_text``, ``_hidden_assignments``); nothing
# else is masked.
EXHIBIT_KEY = "preflight_execution"
UNOBSERVED = {"status": "unobserved"}
_LISTED_FAILED = 10
_PRIVATE = {"<test evidence>": "the run's evidence folder", "<test scratch>": "the run's disposable test root",
            "<repository>": "the author's checkout", "<data root>": "the installation's data root",
            "<home>": "the user's home directory"}
_FAILURES = {"failed": ("failed_tests", "failed_listed"), "worker_lost": ("worker_lost_tests", "worker_lost_listed"),
             "unclassified": ("unclassified_failed", "unclassified_listed")}


def staged_test_subject(staged: Any) -> Optional[tuple]:
    binding = staged.get("binding") if isinstance(staged, dict) else None
    return ((str(binding["parents"][0]), str(binding["tree_sha"]))
            if isinstance(binding, dict) and binding.get("tree_sha") and binding.get("parents") else None)


def _against_subject(tested: dict, subject: Optional[tuple]) -> dict:
    actual = (tested.get("head"), tested.get("tree"))
    if tested.get("file_surface") != "worktree":
        return tested  # an older exhibit's hashes do not attest its execution surface
    relation = ("same_git_inputs" if actual == subject else "different_git_inputs") if (
        subject and all(subject) and all(actual)) else "unknown"
    return {**tested, "worktree_vs_subject": relation}


def accepted_reds(ctx: Any) -> dict:
    """The red tests the live proof's run accepted as none of its change's (``preflight_whose.excused``), or ``{}``."""
    from ouroboros.commit_admission import PreflightTestProof, preflight_proof_disclosure

    proof = getattr(ctx, "_preflight_test_proof", None)
    return dict(preflight_proof_disclosure(ctx, proof).get("not_this_change") or {}) if isinstance(proof, PreflightTestProof) else {}


def reds_note(ctx: Any, commit: str) -> str:
    """What the author is told beside ``commit`` when the run that accepted it was not all green, and how much of the suite
    an official update's resolution ran; ``""`` when neither, or when the proof the task still holds is of another commit
    (``skip_tests``)."""
    from ouroboros.preflight_whose import summary
    from ouroboros.test_selection import BOOT_WITNESS, NOT_CHOSEN

    proof = getattr(ctx, "_preflight_test_proof", None)
    if not commit or getattr(proof, "head", None) != commit:
        return ""
    said, selection = summary(accepted_reds(ctx)), getattr(proof, "selection", None)
    lines = [f"no red test is known to be this change's ({said})."] if said else []
    if getattr(selection, "official", False) and selection.tier != "full":
        lines.append(f"{len(selection.files):,} of {selection.available:,} test modules were chosen by what this installation "
                     f"has apart from the official version; {NOT_CHOSEN}.")
    if getattr(selection, "unstarted", False):
        lines.append(f"NO proof that its server starts: this tree lacks {BOOT_WITNESS}.")
    return "\n\nTests: " + " ".join(lines) if lines else ""


def _shown_reds(kept: dict) -> dict:
    """``accepted_reds`` as a seat and a ledger record read them: names and texts without private paths or
    credentials, ``_LISTED_FAILED`` of a kind and how many there are."""
    from ouroboros.preflight_whose import label

    lists = {key: kept[key] for key in ("before", "flaky", "reads_otherwise") if kept.get(key)}
    return {"starts": list(kept["starts"]), "counts": {key: len(rows) for key, rows in lists.items()},
            **{key: [label(row) if isinstance(row, str) else {name: label(text) for name, text in row.items()}
                     for row in rows[:_LISTED_FAILED]] for key, rows in lists.items()}}


def passed_test_fact(ctx: Any, subject: Optional[tuple]) -> dict:
    """The caller already matched the proof to this checkout; do not borrow a frozen wave's older proof."""
    tested, kept = getattr(getattr(ctx, "_preflight_test_proof", None), "tested_checkout", None), accepted_reds(ctx)
    return {"policy": "run", "result": NO_NEW_RED if kept else "passed", "proof": "candidate_bound",
            **({"not_this_change": _shown_reds(kept)} if kept else {}),
            **({"tested": _against_subject(tested, subject)} if tested else {})}


def execution_exhibit(ctx: Any, *, otherwise: str = "", staged: Optional[dict] = None,
                      subject: Optional[tuple] = None, skipped: bool = False) -> dict:
    """What the runner established for the candidate ``ctx.repo_dir`` holds NOW.

    ``passed`` (``no_new_red`` when that run accepted red tests as none of the change's)
    only while the runner's process-held proof still covers the live
    candidate (the ``commit_gate._review_tests_facts`` rule), naming the tested
    HEAD/tree/index, the lanes and whether this process executed them, reused an
    identical earlier run of this process or reused an earlier run's unsigned
    receipt; anything else is ``not_run`` with the caller's reason (``otherwise``),
    else its own: a completed run may have minted no proof of the tested subject.
    ``lanes`` are the lanes the proof's run observed running tests, ``empty_lanes``
    those it observed collecting none; an undisclosed outcome names no lane, since
    the recipe says which lanes were started, not which ran a test. The scope is the
    proof's own: its selection's Python modules and, in ``node_lane``, how many web test
    files its workload names, the selection's floor or every one (``none``: no web test, no
    Node lane), whichever evidence stands for the run. A ``not_run``
    keeps the run it is about in ``observed``: the latest run of this process when it
    minted no green proof, or the green run whose proof covers other bytes; then, when
    the commit gate hands its ``staged`` fingerprint, this work's own ``scripts/safe_test.py``
    runs related to the HEAD and tree it binds (``_host_runs``); an unbound one relates none.
    """
    from ouroboros.commit_admission import PreflightTestProof, preflight_proof_disclosure, preflight_test_proof_matches
    from ouroboros.preflight_inventory import scope_record

    staged = staged_test_subject(staged)
    subject = subject or staged  # explicit for the contributor's frozen range, not a host-run lookup
    proof = getattr(ctx, "_preflight_test_proof", None)
    completed = getattr(ctx, "_preflight_tests_passed", None) is True
    if not completed or not isinstance(proof, PreflightTestProof):
        run = None if completed else _latest_run(ctx, subject)
        observed = ([run] if run else []) + _host_runs(ctx, staged)
        return {"status": "not_run", "reason": otherwise or (
            "skipped by the author (skip_tests)" if skipped
            else "the run completed but minted no proof of the tested subject" if completed
            else "no green hermetic run covers this candidate" if run
            else "no green hermetic run (disabled or no applicable suite)"),
            **({"observed": observed} if observed else {})}
    try:
        bound = preflight_test_proof_matches(ctx, ctx.repo_dir, require_full=False)
    except Exception:
        bound = False
    if not bound:
        return {"status": "not_run", "reason": "the accepted run's proof does not cover this candidate",
                "observed": [_green_run(ctx, proof, subject), *_host_runs(ctx, staged)]}
    event = preflight_proof_disclosure(ctx, proof)
    receipt = dict(event.get("receipt") or {})
    evidence = ("receipt" if receipt.get("status") == "reused" else "process_proof"
                if event and (skipped or event.get("action") == "reused")
                else "executed" if event.get("action") == "created" else "undisclosed")
    node = proof.workload[4]
    recipe = (["node"] if node else []) + [str(spec[0]) for spec in proof.workload[0]]
    empty = event.get("empty_lanes")
    empty = [lane for lane in recipe if lane in empty] if isinstance(empty, list) else None
    # The scope is the proof's own (its selection; the web test files its workload names), whatever the disclosure says.
    scope = {**scope_record(proof), **{key: event[key] for key in ("inventory",) if key in event}}
    kept = accepted_reds(ctx)
    return {"status": NO_NEW_RED if kept else "passed", "authenticity": "unsigned", "evidence": evidence, "tier": proof.tier,
            **({"not_this_change": _shown_reds(kept)} if kept else {}),
            **{key: scope[key] for key in ("base", "policy", "rule", "files", "reasons", "extra_tests",
                                           "full_tests", "test_reason", "expected_files", "omitted_files", "inventory") if key in scope},
            "node_lane": {"web_test_files": len(node[1]), "scope": "every" if getattr(proof.selection, "node_tests", None)
                          is None else "floor"} if node else {"web_test_files": 0, "scope": "none"},
            "lanes": [lane for lane in recipe if lane not in empty] if empty is not None else [],
            **({"empty_lanes": empty} if empty else {}),
            "tested": _against_subject(proof.tested_checkout, subject),
            **({"receipt": receipt["key"]} if receipt.get("status") in ("reused", "published") else {}),
            **({"receipt_origin": dict(receipt["origin"])} if evidence == "receipt" and receipt.get("origin") else {})}


def _redacted(text: Any) -> str:
    """The whole text, credentials redacted (``observability.redact_projection``)."""
    from ouroboros.observability import redact_projection

    return str(redact_projection(str(text or "")).value)


def _live_relation(ctx: Any, tested: dict, proof: Any = None) -> dict:
    """``tested`` against the live candidate of ``ctx.repo_dir``; a green ``proof`` also
    against its workload and selection, the rest of what that proof binds."""
    from ouroboros.commit_admission import capture_preflight_test_subject
    from ouroboros.preflight_packages import lock_of

    try:
        repo = pathlib.Path(ctx.repo_dir)
        selection = None
        if proof is not None and proof.selection is not None:
            from ouroboros.test_selection import refresh_selection

            selection = refresh_selection(repo, proof.selection)
        # Without a proof only the Git bytes are compared: the managed packages are not read (packages=""), so an
        # unreadable folder of them does not turn a known byte relation into "unknown".
        current = capture_preflight_test_subject(repo, selection=selection, data_root=canonical_data_root(ctx),
                                                 packages=None if proof is not None else "",
                                                 lock=lock_of(proof.workload) if proof is not None else None)
    except Exception:
        current = None
    if current is None:
        return {"relation": "unknown", "differs": [], "compared_with": "the live checkout, which could not be bound"}
    differs = [key for key, value in (("head", current.head), ("tree", current.tree),
                                      ("index_tree", current.index_tree)) if tested.get(key) != value]
    relation = "other_bytes" if differs else "same_bytes"
    if proof is not None:
        differs += [key for key in ("workload", "selection") if getattr(proof, key) != getattr(current, key)]
    return {"relation": relation, "differs": differs, "compared_with": "the live checkout"}


def _green_run(ctx: Any, proof: Any, subject: Optional[tuple]) -> dict:
    """A green run whose proof does not cover the live candidate: what it did cover."""
    from ouroboros.commit_admission import preflight_proof_disclosure, workload_fingerprint

    event, kept = preflight_proof_disclosure(ctx, proof), accepted_reds(ctx)
    tested = _against_subject(proof.tested_checkout, subject)
    return {"source": "hermetic_tests", "outcome": NO_NEW_RED if kept else "passed",
            **({"not_this_change": _shown_reds(kept)} if kept else {}), "repository": str(pathlib.Path(ctx.repo_dir).resolve()),
            "tier": proof.tier, **{key: event[key] for key in ("rule", "base", "policy") if event.get(key)},
            "tested": tested, "workload_fingerprint": workload_fingerprint(proof.workload),
            **({"evidence": event["evidence"]} if event.get("evidence") else {}), **_live_relation(ctx, tested, proof)}


def _spellings(root: Any) -> list:
    """``(spelling, windows)`` for each way a diagnosis spells the absolute ``root``: as
    recorded and, on this host, resolved; a Windows path also as Git prints it (forward
    slashes) and as Python quotes it (doubled backslashes). A bare drive or filesystem root
    is none: it would match every path."""
    root = str(root or "")
    windows = bool(pathlib.PureWindowsPath(root).drive)
    if not (pathlib.PureWindowsPath(root).is_absolute() if windows else os.path.isabs(root)):
        return []
    spelled = set()
    for path in {root, os.path.realpath(root)} if os.path.isabs(root) else {root}:
        if windows or os.name == "nt":
            native = pathlib.PureWindowsPath(path)
            if len(native.parts) > 1:
                spelled |= {(str(native), True), (native.as_posix(), True), (str(native).replace("\\", "\\\\"), True)}
        elif len(pathlib.PurePosixPath(path).parts) > 1:
            spelled.add((str(pathlib.PurePosixPath(path)), False))
    return sorted(spelled)


def _masker(roots: list) -> tuple[Callable[[str], str], set]:
    """``(mask, used)``: ``mask`` replaces each whole occurrence of a ``(root, marker)``
    spelling by its marker, the longest first and never inside a longer name, also where
    a one-letter option is attached to it (``-I<root>/include``; a Windows spelling in any
    case); ``used`` collects the markers it placed."""
    spelled = sorted({(spelling, windows, marker) for root, marker in roots for spelling, windows in _spellings(root)},
                     key=lambda item: (-len(item[0]), item))
    used: set = set()
    if not spelled:
        return (lambda text: text), used
    pattern = re.compile(r"(?:(?<![\w~.-])|(?<=^-[A-Za-z])|(?<=\s-[A-Za-z]))(?:" + "|".join(
        "(" + (f"(?i:{re.escape(spelling)})" if windows else re.escape(spelling)) + ")"
        for spelling, windows, _marker in spelled) + r")(?![\w~-]|\.\w)")

    def place(match: "re.Match") -> str:
        used.add(spelled[match.lastindex - 1][2])
        return spelled[match.lastindex - 1][2]

    return (lambda text: pattern.sub(place, text)), used


def _failures(row: dict, terminal: Optional[dict], clean: Callable[[Any], str]) -> dict:
    """The red tests a stopped run leaves unexplained, by its selection inventory's raw phases (legacy ids have none).
    A run that settled whose they are says so in its diagnosis, with why each stops it or does not."""
    from ouroboros.preflight_inventory import failed_reports

    if (terminal or {}).get("whose"):
        return {}
    classes, found = failed_reports(row.get("inventory")), {}
    for kind, (key, listed) in _FAILURES.items():
        if ids := classes.get(kind):
            found.update({key: [clean(node) for node in ids[:_LISTED_FAILED]], listed: len(ids)})
    return {"failures_from": "inventory", **found} if found else {}


def _latest_run(ctx: Any, subject: Optional[tuple] = None) -> Optional[dict]:
    """The latest hermetic run of this process, which minted no green proof: the runner's
    attempt row (``preflight_inventory.record_failed_attempt``) and the terminal record
    the runner wrote beside its evidence (``result.json``). ``None`` when this process
    holds no run, or its latest run returned without a failure (skipped, no suite).

    Every text a seat reads is credential-redacted and, unless that record names a
    post-commit run, shows the run's evidence folder, the gate's scratch root and the
    author's checkout as markers (``masked_locations`` names the ones placed)."""
    from ouroboros.preflight_inventory import attempt_outcome

    latest = str(getattr(ctx, "_preflight_test_evidence", "") or "")
    if not latest:
        return None
    row = getattr(ctx, "_preflight_test_disclosure", None)
    row = row if isinstance(row, dict) and (row.get("type"), row.get("evidence")) == (
        "preflight_test_attempt", latest) else {}
    try:
        terminal = json.loads((pathlib.Path(latest) / "result.json").read_text(encoding="utf-8"))
        problem = "" if isinstance(terminal, dict) else "not a JSON object"
    except (OSError, ValueError) as exc:
        terminal, problem = None, type(exc).__name__  # the seats' text names no host path
    terminal = terminal if not problem else None
    if not row and terminal is not None and not terminal.get("verdict"):
        return None
    run = {"source": "hermetic_tests", "outcome": row.get("outcome") or (
        attempt_outcome(terminal) if terminal is not None else "no_terminal"),
           "repository": str(pathlib.Path(ctx.repo_dir).resolve()),
           **{key: row[key] for key in ("tier", "rule", "base", "policy", "omitted_files", "workload_fingerprint")
              if row.get(key)},
           **({"selected_modules": len(row["files"])} if isinstance(row.get("files"), list) else {}),
           "lanes": row.get("lanes") or [], "evidence": latest,
           "terminal": "read" if terminal is not None else f"unavailable ({problem})"}
    if row.get("candidate"):
        tested = {"head": row.get("head"), "tree": row["candidate"], "index_tree": row.get("index_tree")}
        # A returned pytest lane (including timeout) acquired its process. Node can return before launch;
        # that case ends the run before warmup. The runner's executed phase proves a returned Node lane
        # started even without an exit code (timeout); the matched attempt row keeps it if the terminal is lost.
        executed = (terminal or {}).get("execution", row.get("execution")) == "executed"
        if run["outcome"] in ("failed", "interrupted") and any(
                (lane.get("lane") == "pytest" and "returncode" in lane) or
                (lane.get("lane") == "node" and (type(lane.get("returncode")) is int or executed))
                for lane in run["lanes"] if isinstance(lane, dict)):
            from ouroboros.commit_admission import worktree_test_identity

            tested = _against_subject(worktree_test_identity(**tested), subject)
        run["tested"] = tested
        run.update(_live_relation(ctx, tested))
    else:
        run.update(relation="unknown", differs=[], compared_with="no tested checkout was bound before the run stopped")
    post_commit = terminal is not None and terminal.get("phase") == "post_commit"
    mask, used = _masker([] if post_commit else [(latest, "<test evidence>"), (run["repository"], "<repository>"),
                                                 (row.get("scratch") or (terminal or {}).get("scratch"), "<test scratch>")])

    def clean(text: Any) -> str:
        return _redacted(mask(str(text if text is not None else "")))

    run.update(_failures(row, terminal, clean))
    if terminal is not None and str(terminal.get("verdict") or ""):
        run["diagnosis"] = clean(terminal["verdict"])
    # A lane that raised, including an interrupt, left no row or exit. Its first
    # teardown answer is the terminal's containment_error, independent of the stop.
    if stop := row.get("overload_stop") or (terminal or {}).get("overload_stop"):
        run["overload_stop"] = clean(stop)
        teardown = row.get("lane_teardown", (terminal or {}).get("containment_error"))
        if isinstance(teardown, str):
            run["lane_teardown"] = clean(teardown)
    run["lanes"] = [{**lane, **{key: clean(lane[key]) for key in ("containment_error", "overload_stop") if lane.get(key)}}
                    if isinstance(lane, dict) else lane for lane in run["lanes"]]
    if used:
        run["masked_locations"] = [marker for marker in _PRIVATE if marker in used]
    return run


def _host_runs(ctx: Any, staged: Optional[tuple]) -> list:
    """The ``scripts/safe_test.py`` runs recorded in this task's, its copy owner's or its root task's test evidence
    (``test_evidence.recorded_runs``), each related to the commit gate's ``staged`` candidate, its HEAD and tree
    (``test_evidence.run_relation``): observations, never proof. They are read from the test evidence of every task
    a run of this work records under: the task and, when it differs, the bound copy's owner (``body_candidate``: its
    record's task, the root task); a run is shown once. A run on this candidate's bytes is one entry, its command
    and diagnoses credential-redacted with the run's locations as markers and its evidence addressed under the data
    root; every other run is counted once in one ``host_test_runs`` entry: how many in all (unreadable ones
    included), how many with a KNOWN non-zero exit, how many recorded no exit, how many could not be related, how
    many could not be read. Without ``staged`` (no commit gate) nothing is read. A task's evidence that cannot be
    listed is one named gap, never "no runs", and the other task's runs stay."""
    from ouroboros import body_candidate, test_evidence
    from ouroboros.task_custody import canonical_owner_root

    drive = getattr(ctx, "drive_root", "") or ""
    tasks = dict.fromkeys(filter(None, (str(getattr(ctx, "task_id", "") or ""),
                                        str(body_candidate.descriptor(ctx).get("task_id") or ""),
                                        body_candidate.owner_id(ctx))))
    if not staged or not drive or not tasks:
        return []
    runs: dict = {}
    gaps = []
    for task in tasks:
        try:
            for found in test_evidence.recorded_runs(test_evidence.task_evidence_parent(drive, task)):
                runs.setdefault(found["run"].resolve(), found)
        except Exception as exc:
            gaps.append({"source": "host_test_runs", "outcome": "unreadable", "task": task, "why": type(exc).__name__})
    observed, others = [], dict.fromkeys(("runs", "nonzero_exit", "no_exit", "unrelated", "unreadable"), 0)
    for found in runs.values():
        try:  # one record of an unexpected shape is counted as unreadable; it never hides the others
            observed.extend(_host_run(found, staged, canonical_owner_root(drive), others))
        except Exception:
            others["runs"] += 1
            others["unreadable"] += 1
    if others["runs"]:
        observed.append({"source": "host_test_runs", "outcome": "counted", **others})
    return observed + gaps


def _host_run(found: dict, staged: tuple, data_root: Any, others: dict) -> list:
    """One recorded run: its entry when it is on the candidate's bytes, else counted in ``others``."""
    from ouroboros import test_evidence

    if found.get("unreadable"):
        raise ValueError(found["unreadable"])
    facts, source = dict(found), found.get("source") or {}
    relation = test_evidence.run_relation(source, *staged)
    if relation["relation"] != "same_bytes":
        known = type(found.get("exit")) is int
        for key, add in (("runs", True), ("nonzero_exit", known and found["exit"] != 0), ("no_exit", not known),
                         ("unrelated", relation["relation"] == "unverified")):
            others[key] += bool(add)
        return []
    mask, used = _masker([(found["run"], "<test evidence>"), (source.get("repository"), "<repository>"),
                          (found.get("scratch"), "<test scratch>"), (data_root, "<data root>"),
                          (os.path.expanduser("~"), "<home>")])
    facts.update({key: _redacted(_hidden_assignments(mask(str(facts[key])))) for key in (
        "launch_error", "containment", "stopped_by") if key in facts}, command=_argv_text(found["command"], mask))
    return [{**{key: value for key, value in facts.items() if key not in ("run", "scratch", "source")},
             "source": "host_test_run", "runner": "scripts/safe_test.py", **relation,
             "evidence": found["run"].relative_to(data_root).as_posix(),
             **({"masked_locations": [marker for marker in _PRIVATE if marker in used]} if used else {})}]


def _hidden_assignments(text: str) -> str:
    """``NAME=value`` (``--NAME=value`` too) with a secret's name (``redaction._is_secret_key_name``) shown as
    ``NAME=***REDACTED***``, whatever the value's length; a quoted value is hidden to its closing quote."""
    from ouroboros.redaction import _is_secret_key_name

    return re.sub(r"(?<![\w-])(-*[A-Za-z_][\w.-]*)=(\"[^\"]*\"?|'[^']*'?|\S+)", lambda match: f"{match[1]}=***REDACTED***"
                  if _is_secret_key_name(match[1].lstrip("-")) else match[0], text)


def _argv_text(argv: list, mask: Callable[[str], str]) -> str:
    """A command from its argv elements, boundaries kept (``shlex.join``): each element's private roots masked;
    the element after a flag named like a secret (``--token VALUE``) hidden unless it is itself a long option
    (``--name``) or a one-letter option (``-v``), which keeps its own obligation (``--token --password VALUE``
    hides VALUE); a negated switch (``--no-token``) takes no value; ``--token=VALUE`` and an element
    ``NAME=value`` whose NAME is a secret's hidden whatever the value's length; then credentials redacted. Only
    these shapes are hidden: an inline shell program (``sh -c "…"``) stays one element, and a diagnosis's
    ``--password VALUE`` or JSON pair stays as written, with path markers and the generic redaction, since no
    boundary can be established there (the command is the author's own text)."""
    import shlex

    from ouroboros.redaction import _is_secret_key_name

    words, hide = [], False
    for word in map(str, argv):
        if hide and not re.fullmatch(r"--[A-Za-z].*|-[A-Za-z]", word, re.S):
            words.append("***REDACTED***")
            hide = False
            continue
        name, equals, _value = word.lstrip("-").partition("=")
        secret = _is_secret_key_name(name)
        words.append(f"{mask(word.partition('=')[0])}=***REDACTED***" if secret and equals else mask(word))
        hide = word.startswith("-") and secret and not equals and not name.startswith("no-")
    return _redacted(shlex.join(words))


def with_preparation_finding(exhibit: Any, message: str, *, continued_under: str) -> dict:
    """The wave's exhibit plus a deterministic review-preparation finding the wave
    continued past (Advisory, Cyber Pro): seats read it beside the test facts. Those
    checks stop at their first finding, so nothing after it is claimed either way."""
    exhibit = dict(exhibit) if isinstance(exhibit, dict) and exhibit else dict(UNOBSERVED)
    observed = [entry for entry in exhibit.get("observed") or [] if isinstance(entry, dict)]
    exhibit["observed"] = [*observed, {"source": "review_preparation", "outcome": "finding",
                                       "continued_under": continued_under, "stops_at_first_finding": True,
                                       "message": _redacted(message)}]
    return exhibit


def _of_repository(entry: dict, root: str) -> bool:
    """Whether an observation is about the subject's repository: its tested HEAD is a
    commit there, or, with no tested checkout, it ran in this checkout or a linked one."""
    head = str((entry.get("tested") or {}).get("head") or "")
    if not root:
        return True
    if head:
        from ouroboros.git_observation import host_git_env

        try:
            return subprocess.run(["git", "cat-file", "-e", f"{head}^{{commit}}"], cwd=root, env=host_git_env(),
                                  capture_output=True, timeout=30).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
    from ouroboros.workspace_copies import source_is_system_repo

    return entry.get("source") != "hermetic_tests" or bool(
        entry.get("repository") and source_is_system_repo(entry["repository"], root))


def bind_execution_exhibit(exhibit: Any, frozen: Any, *, public: bool = False) -> dict:
    """A caller-supplied exhibit for one ``review_change`` subject: kept when its tested
    checkout IS the frozen subject (HEAD = the materialized parent, tree = the subject
    tree — a base..head proposal is tested on its base, never on its own head).

    Every observation is related to the subject by that same rule; a green run of other
    bytes joins them, never as this subject's result, and one about another repository
    is left out. Host-recorded runs (``_host_runs``) belong to the commit gate's panel, which
    relates them to its staged candidate: a rebound exhibit (the named early look of the worktree)
    carries none. A ``public`` exhibit, the author's own process, with nothing left for
    this repository stays ``unobserved``."""
    if not isinstance(exhibit, dict) or not exhibit:
        return dict(UNOBSERVED)
    subject = (str(getattr(frozen, "parent_sha", "") or ""), str(getattr(frozen, "tree_sha", "") or ""))
    tested = exhibit.get("tested") or {}
    observed = [dict(entry) for entry in exhibit.get("observed") or [] if isinstance(entry, dict)
                and entry.get("source") not in ("host_test_run", "host_test_runs")]
    bound = {key: value for key, value in exhibit.items() if key != "observed"}
    if exhibit.get("status") in ACCEPTED and (tested.get("head"), tested.get("tree")) != subject:
        bound = {"status": "not_run", "reason": "the supplied test execution names another subject",
                 **{key: exhibit[key] for key in ("author_request",) if key in exhibit}}
        observed.insert(0, {"source": "hermetic_tests", "outcome": exhibit["status"], "tier": exhibit.get("tier", "full"),
                            **{key: exhibit[key] for key in ("not_this_change",) if key in exhibit},
                            "tested": dict(tested), "lanes": list(exhibit.get("lanes") or [])})
    if bound.get("status") in ACCEPTED and tested:
        bound["tested"] = _against_subject(tested, subject)
    root = str(getattr(getattr(frozen, "spec", None), "root", "") or "")
    kept = []
    for entry in observed:
        if not _of_repository(entry, root):
            continue
        tested_bytes = entry.get("tested") or {}
        if tested_bytes.get("head") and tested_bytes.get("tree"):
            entry["tested"] = _against_subject(tested_bytes, subject)
            differs = [key for key, value in zip(("head", "tree"), subject) if tested_bytes.get(key) != value]
            entry.update(relation="other_bytes" if differs else "same_bytes", compared_with="the review subject",
                         differs=differs + [key for key in entry.get("differs") or [] if key in ("workload", "selection")])
        kept.append(entry)
    if public and not kept and bound.get("status") not in ACCEPTED:
        return dict(UNOBSERVED)
    return {**bound, **({"observed": kept} if kept else {})}


_OUTCOMES = {
    "failed": "FAILED: a lane exited red",
    "interrupted": "INTERRUPTED: a lane process started, but the run stopped before an accepted verdict",
    "not_started": "NOT STARTED: no lane process was created",
    "start_unknown": ("START UNKNOWN: the first lane failed before the runner could tell whether its process "
                      "was created, so neither a start nor its absence is claimed"),
    "no_terminal": "NO TERMINAL RECORD: its result could not be read, so no outcome is claimed",
    "passed": "PASSED",
    NO_NEW_RED: "NO RED TEST OF ITS CHANGE: every red one is accounted for below",
}


def _quoted(text: Any) -> list:
    """Producer text as data: a candidate's output can never open a host-looking heading."""
    return ["    | " + line for line in str(text or "").splitlines()]


def _host_run_lines(entry: dict) -> list:
    """A recorded ``safe_test`` run on this candidate's bytes (``_host_runs``), by what its record states; the
    counted others; a task's evidence that could not be listed."""
    if entry.get("source") == "host_test_runs" and entry.get("outcome") == "counted":
        return [f"- Other recorded runs, not on this candidate's bytes or not related to them, so not listed: "
                f"{_others(entry)}."]
    if entry.get("source") == "host_test_runs":
        return [f"- The recorded runs of {json.dumps(entry.get('task') or 'this task')}'s test evidence could not be "
                f"read ({entry.get('why') or 'unknown'}): none of them is shown, which does not mean none ran."]
    outcome, tested = str(entry.get("outcome")), entry.get("tested") or {}
    facts = [{"no_terminal": "no terminal record (still running, or stopped before it wrote one)",
              "not_started": f"the command did not start ({json.dumps(entry.get('launch_error') or 'no launch error')})",
              "attempted": "its process was created and setup then failed "
                           f"({json.dumps(entry.get('launch_error') or 'no launch error')}): outcome unknown",
              "stopped": f"stopped by {json.dumps(entry.get('stopped_by'))}"}.get(outcome, "")]
    facts += [f"exit {entry['exit']}" if "exit" in entry else f"the supervisor's status {entry['supervisor_status']} "
              "(the command's own exit is not claimed)" if "supervisor_status" in entry else "exit status not recorded"
              if outcome not in ("not_started", "attempted") else "", f"{entry['seconds']:g} s for the whole safe_test "
              "run" if "seconds" in entry else "duration not recorded", "" if "containment" not in entry
              else "process containment clean" if entry["containment"] == "clean"
              else f"containment error: {json.dumps(entry['containment'])}"]
    where = ("on the bytes of this candidate (same HEAD; the working copy's tree recorded before the command started "
             "equals the staged tree)" if entry.get("relation") == "same_bytes" else
             f"not on this candidate's bytes ({entry.get('relation') or 'not compared'})")
    lines = [f"- A recorded run ({entry.get('runner')}): " + "; ".join(fact for fact in facts if fact)
             + f"; {where}. Command: {json.dumps(entry.get('command'))}. Evidence: {json.dumps(entry.get('evidence'))} "
             "(under the data root)." + (f" Tested HEAD {tested.get('head')}, working tree {tested.get('tree')}, index "
                                         f"{json.dumps(tested.get('index_tree'))}." if tested else "")
             + " An observation, not proof: the status above is the only proof claim."]
    masked = [marker for marker in entry.get("masked_locations") or () if marker in _PRIVATE]
    if masked:
        lines.append("  The run's own locations are shown as "
                     + "; ".join(f"{marker} ({_PRIVATE[marker]})" for marker in masked) + ".")
    return lines


def _count(entry: dict, key: str) -> str:
    return str(entry[key]) if type(entry.get(key)) is int else "an unknown number"


def _others(entry: dict) -> str:
    return (f"{_count(entry, 'runs')} in all; {_count(entry, 'nonzero_exit')} with a known non-zero exit; "
            f"{_count(entry, 'no_exit')} recorded no exit (still running, stopped, attempted or never started); "
            f"{_count(entry, 'unrelated')} could not be related to this candidate; {_count(entry, 'unreadable')} "
            "could not be read")


def _counted_host_lines(hosted: list) -> str:
    """The compact form of the host-recorded runs: those on this candidate's bytes and the counted others in one
    counted line (no command, diagnosis or address) under one fit note, a task whose evidence could not be listed
    still named; ``""`` when nothing is counted. The frozen exhibit keeps every entry whole."""
    on = [entry for entry in hosted if entry.get("source") == "host_test_run" and entry.get("relation") == "same_bytes"]
    counted = next((entry for entry in hosted if entry.get("outcome") == "counted"), None)
    if not on and counted is None:
        return ""
    exits = [entry.get("exit") for entry in on if type(entry.get("exit")) is int]
    return ("\nFIT NOTE: the scripts/safe_test.py runs recorded in this task's, its copy owner's or its root task's test "
            "evidence (observations, not verdicts, never proof) are counted, not listed, to fit the strictest "
            f"configured reviewer's input limit:\n- {len(on)} on this candidate's bytes ({exits.count(0)} exited 0; "
            f"{len(exits) - exits.count(0)} with a known non-zero exit; {len(on) - len(exits)} recorded no exit)"
            + (f"; other recorded runs: {_others(counted)}." if counted else ".") + "".join(
                "\n" + line for entry in hosted if entry not in on and entry is not counted
                for line in _host_run_lines(entry)))


def _tested_checkout_line(tested: dict) -> str:
    identities = ", ".join(f"{label} {tested.get(key) or 'unrecorded'}" for label, key in (
        ("HEAD", "head"), ("working-tree Git tree", "tree"), ("index", "index_tree")))
    if tested.get("file_surface") != "worktree":
        return f"Recorded checkout: {identities}. Test file surface and its relation to the index are unrecorded."
    index = {"same_git_tree": "matches the index's Git tree", "different_git_tree": "differs from the index's Git tree"}
    subject = {"same_git_inputs": "matches the review checkout's starting HEAD and Git tree",
               "different_git_inputs": "differs from the review checkout's starting HEAD or Git tree"}
    return (f"Test checkout (working files; Git reads available): {identities}. Its working tree "
            f"{index.get(tested.get('worktree_vs_index'), 'has no proven Git-tree relation to the index')} and "
            f"{subject.get(tested.get('worktree_vs_subject'), 'has no proven relation to the review subject')}. "
            "Git identity does not attest exact on-disk bytes or which files tests read.")


def _observation_lines(entry: dict) -> list:
    if entry.get("source") == "review_preparation":
        return [f"- Review preparation's deterministic checks reported a finding and this wave continued under "
                f"{entry.get('continued_under') or 'non-blocking enforcement'}. Those checks stop at their first "
                "finding: no result of a later one is claimed. Finding (whole; credentials redacted):",
                *_quoted(entry.get("message"))]
    tested, differs = entry.get("tested") or {}, list(entry.get("differs") or [])
    target, relation = entry.get("compared_with"), entry.get("relation")
    if relation in ("same_bytes", "other_bytes"):
        direction = "match" if relation == "same_bytes" else "differ from"
        where = f"recorded Git inputs {direction} {target or 'an unrecorded comparison target'}"
        if differs:
            where += f" (different: {', '.join(differs)})"
    else:
        where = f"no recorded Git comparison ({target or 'comparison target unrecorded'})"
    scope = str(entry.get("tier") or "unknown tier") + (
        f", {entry['selected_modules']} selected modules" if entry.get("selected_modules") is not None else "")
    line = f"- Hermetic tests ({scope}): {_OUTCOMES.get(str(entry.get('outcome')), str(entry.get('outcome')))}; {where}."
    if entry.get("outcome") in ACCEPTED:
        line += " Not proof here: the status above is the only proof claim."
    lines = [line, *_reds_lines(entry.get("not_this_change"), "  "), *_failure_lines(entry)]
    if tested:
        lines.insert(1, "  " + _tested_checkout_line(tested))
    masked = [marker for marker in entry.get("masked_locations") or () if marker in _PRIVATE]
    if masked:
        lines.append("  The run's own locations are shown as "
                     + "; ".join(f"{marker} ({_PRIVATE[marker]})" for marker in masked) + ".")
    if entry.get("lanes"):
        lines.append("  Lanes: " + json.dumps(entry["lanes"], sort_keys=True))
    if entry.get("overload_stop"):
        facts = {key: entry[key] for key in ("overload_stop", "lane_teardown") if key in entry}
        lines.append("  A lane stopped before returning. " + json.dumps(facts, sort_keys=True))
    if entry.get("diagnosis"):  # the run's evidence path stays the author's; no seat is granted it
        how = ("whole; credentials redacted, the run's own locations as named above" if masked
               else "whole, as the runner recorded it; credentials redacted")
        lines += [f"  Runner diagnosis ({how}):", *_quoted(entry["diagnosis"])]
    elif str(entry.get("terminal") or "").startswith("unavailable"):
        lines.append(f"  Runner diagnosis: none shown, its result.json is {entry['terminal']}.")
    return lines


def _failure_lines(entry: dict) -> list:
    """Failed reports by what they are; an exhibit frozen before reports kept their phase
    lists the inventory's ids as ``failed_tests`` with no ``failures_from``: unclassified."""
    source = entry.get("failures_from")
    kinds = (("failed_tests", "failed_listed", "Failed tests", ""),
             ("worker_lost_tests", "worker_lost_listed", "Tests a worker was running when it died",
              " These reports do not themselves establish a test failure."),
             ("unclassified_failed", "unclassified_listed", "Failed reports of unknown phase",
              " No recorded phase distinguishes a test failure from worker loss here."))
    if source is None:
        kinds = (("failed_tests", "failed_listed", *kinds[2][2:]),)
    lines = []
    for key, listed, title, note in kinds:
        if ids := entry.get(key):
            total = entry.get(listed)
            count = (f"of {total} the {'selection inventory' if source == 'inventory' else 'record'} listed"
                     if type(total) is int else "shown; total unknown")
            lines.append(f"  {title} ({len(ids)} {count}): {json.dumps(ids)}.{note}")
    return lines


def _reds_lines(kept: Any, indent: str = "") -> list:
    """The accepted red tests of a run (``_shown_reds``): why none stopped it, and where the change altered one's text."""
    if not isinstance(kept, dict):
        return []
    counts, starts = kept.get("counts") or {}, ", ".join(str(sha)[:12] for sha in kept.get("starts") or ())
    lines = [f"{indent}- {title} ({len(kept[key])} of {counts.get(key, 'an unknown number')}): {json.dumps(kept[key])}."
             for key, title in (("before", f"Red the same way without this change, on {starts}"),
                                ("flaky", "Seen once with this change, and not again when asked alone")) if kept.get(key)]
    if rows := kept.get("reads_otherwise"):
        lines.append(f"{indent}- The change altered what {counts.get('reads_otherwise', len(rows))} of the first say while "
                     "the failing statements stayed the same. Judge whether it added a failure of its own:")
        lines += [f"{indent}    | {json.dumps(row)}" for row in rows]
    return lines


def with_author_request(exhibit: dict, ctx: Any, *, skip_tests: bool) -> dict:
    """The frozen exhibit plus the author's own test request to ``commit_reviewed`` (``skip_tests``, then the
    ``extra_tests``/``full_tests``/``test_reason`` as supplied, every requested module included), kept as the
    author's words even when all are defaults; nothing is checked. The words pass the run masker (the checkout,
    the data root and the user's home as markers) and credential redaction; the prose is not parsed for flags."""
    from ouroboros.task_custody import canonical_owner_root

    request = getattr(ctx, "_commit_test_words", None)
    request = request if isinstance(request, dict) else {}
    drive = getattr(ctx, "drive_root", "") or ""
    mask, used = _masker([(getattr(ctx, "repo_dir", None), "<repository>"),
                          *([(canonical_owner_root(drive), "<data root>")] if drive else []),
                          (os.path.expanduser("~"), "<home>")])
    stated = {"skip_tests": bool(skip_tests), "extra_tests": [_redacted(mask(str(path)))
                                                              for path in request.get("extra_tests") or ()],
              "full_tests": bool(request.get("full_tests")), "test_reason": _redacted(mask(str(request.get("test_reason") or "")))}
    return {**exhibit, "author_request": {**stated, **({"masked_locations": [marker for marker in _PRIVATE if marker in used]}
                                                       if used else {})}}


def _checkout_comparison(run: dict) -> dict:
    """Keep the recorded checkout and its comparison together; never fill a legacy or unbound gap."""
    return {**{key: run[key] for key in ("relation", "compared_with", "differs") if key in run},
            **({"tested": dict(run["tested"])} if isinstance(run.get("tested"), dict) else {})}


def commit_test_run(ctx: Any) -> dict:
    """What this call actually ran, apart from the frozen exhibit shown to the wave's seats.

    Only ``observe_commit_tests``'s fresh attestation admits a current run. The exhibit
    may also hold older hermetic or host runs; only the current runner's evidence matches.
    """
    gate = getattr(ctx, "_tests_gate_outcome", None)
    if gate not in ("executed", "failed", "interrupted"):
        return {}
    exhibit = getattr(ctx, "_preflight_execution", None) or {}
    outcome = gate if gate != "executed" else NO_NEW_RED if accepted_reds(ctx) else "passed"
    if gate == "executed" and exhibit.get("evidence") == "executed":
        return {"outcome": outcome, **_checkout_comparison(exhibit)}
    evidence = getattr(ctx, "_preflight_test_evidence", None)
    run = next((entry for entry in exhibit.get("observed") or () if evidence and isinstance(entry, dict) and
                (entry.get("source"), entry.get("outcome"), entry.get("evidence")) ==
                ("hermetic_tests", outcome, evidence)), {})
    return {"outcome": outcome, **(_checkout_comparison(run) if run.get("tested") else {})}


def _author_test_choices(exhibit: dict):
    """The wave's masked selections, including requested modules the runner may have declined.
    Keep the free-form rationale in the review record instead of copying it on every read."""
    request = exhibit.get("author_request")
    if not isinstance(request, dict):
        return "unrecorded"
    extra = request.get("extra_tests")
    if not (type(request.get("skip_tests")) is bool and type(request.get("full_tests")) is bool
            and isinstance(extra, list) and all(isinstance(path, str) for path in extra)):
        return "unrecorded"
    choices = {key: request[key] for key in ("skip_tests", "full_tests", "extra_tests")}
    if request.get("test_reason"):
        choices["test_reason_at"] = "preflight_execution.author_request.test_reason"
    return choices


def exhibit_summary(exhibit: Any, *, this_call: str = "") -> dict:
    """The exhibit a wave's seats were shown, in brief, for the author's ``commit_reviewed`` result: the gate's
    status and reason, the original author_request choices (test_reason_at points into the referenced record),
    the runs observed (a gap or a preparation finding is no run), each with its source,
    checkout comparison, outcome and exit, the counted ones as their counts; a count a record does not hold as a number, or
    observations that are not a list, make ``observed_runs`` ``"unknown"``; ``gaps``, only when there is one, are
    the tasks' evidence the seats were told could not be listed. An accepted gate's ``tier``, ``node_lane`` (its
    scope and web test file count) and ``not_this_change`` (the red tests it accepted) are the frozen ones,
    ``"unrecorded"`` where an exhibit frozen before the first two kept
    none (never ``none`` or every file). ``tests_this_call`` (``observe_commit_tests``'s
    values, or ``"not run in this call"`` for a collected wave) says what this call's tests did, which on a
    replayed or collected wave is not what produced the exhibit."""
    exhibit = exhibit if isinstance(exhibit, dict) else {}
    observed = exhibit.get("observed", [])
    entries = [entry for entry in (observed if isinstance(observed, list) else ()) if isinstance(entry, dict)
               and entry.get("source") in ("hermetic_tests", "host_test_run", "host_test_runs")]
    runs = [entry for entry in entries if entry.get("outcome") != "unreadable"]
    gaps = [entry for entry in entries if entry.get("outcome") == "unreadable"]
    counts = [entry.get("runs") if entry.get("outcome") == "counted" else 1 for entry in runs]
    node = exhibit.get("node_lane") if isinstance(exhibit.get("node_lane"), dict) else {}
    lane = ({"scope": node["scope"], "web_test_files": node["web_test_files"]}
            if node.get("scope") in ("floor", "every", "none") and type(node.get("web_test_files")) is int
            else "unrecorded")
    covered = {"tier": str(exhibit.get("tier") or "unrecorded"), "node_lane": lane,
               **{key: exhibit[key] for key in ("not_this_change",) if key in exhibit}} if exhibit.get("status") in ACCEPTED else {}
    summary = {"status": exhibit.get("status") or "unobserved", "author_request": _author_test_choices(exhibit),
               **covered, **({"gaps": gaps} if gaps else {}),
               "observed_runs": sum(counts) if isinstance(observed, list) and all(
                   type(count) is int for count in counts) else "unknown",
               "observed": [{**{key: entry[key] for key in ("source", "outcome", "exit", "supervisor_status",
                                                            "runs", "nonzero_exit", "no_exit", "unrelated", "unreadable")
                                if key in entry}, **_checkout_comparison(entry)} for entry in runs]}
    if exhibit.get("reason"):
        summary["reason"] = exhibit["reason"]
    if isinstance(exhibit.get("tested"), dict):
        summary["tested"] = dict(exhibit["tested"])
    return {**summary, **({"tests_this_call": this_call} if this_call else {})}


def exhibit_handback(record: Any, ctx: Any = None) -> dict:
    """``{"tests_exhibit": ...}`` for a commit handback (``ctx``: what this call's tests did,
    ``ctx._commit_tests_this_call``) or a read-only readback by reference (no ``ctx``: ``"not run in this call"``):
    the summary of the exhibit frozen in the wave's own ledger ``record``, ``"unobserved"`` when it holds none;
    never rebuilt from this call. A separately observed ``test_run_this_call`` is not part of that exhibit."""
    this_call = getattr(ctx, "_commit_tests_this_call", "") if ctx is not None else "not run in this call"
    run = commit_test_run(ctx) if ctx is not None else {}
    return {"tests_exhibit": exhibit_summary((record if isinstance(record, dict) else {}).get(EXHIBIT_KEY)
                                             or UNOBSERVED, this_call=this_call),
            **({"test_run_this_call": run} if run else {})}


def observe_commit_tests(ctx: Any, before: tuple, skip_tests: bool, forced: bool, refusal: str) -> tuple[Optional[str], str]:
    """One current observation for the review ledger and author handback, apart from the frozen exhibit.

    Only a fresh attempt row matching this run attests a red exit, interruption or known non-start; a missing
    row leaves start unknown. ``None`` preserves the existing tests fact on collection without an attempt
    (including a proof hit). ``executed`` records a fresh green execution, apart from
    a completed gate that did not attest whether it ran. Proof authority is unchanged."""
    if refusal in ("preflight", "infra_failure"):
        return None, "not started"
    if skip_tests and not forced:  # the runner was not entered
        return None, "skipped by the author"
    prior_event, prior_evidence = before
    evidence = getattr(ctx, "_preflight_test_evidence", None)
    event = getattr(ctx, "_preflight_test_disclosure", None)
    fresh = bool(evidence) and evidence != prior_evidence
    event = event if fresh and isinstance(event, dict) and event is not prior_event and event.get("evidence") == evidence else {}
    ran = "forced despite skip_tests" if skip_tests else "ran"
    if refusal:
        outcome = event.get("outcome") if event.get("type") == "preflight_test_attempt" else None
        return {"failed": ("failed", ran), "not_started": ("not_started", "not run: the runner failed before starting a lane"),
                "interrupted": ("interrupted", "interrupted: a lane process started, but the run had no accepted result")}.get(
                    outcome, ("unavailable", "unknown: the runner did not establish whether a lane process started"))
    if getattr(ctx, "_preflight_tests_passed", None) is not True:
        return None, "not run: the suite is disabled or no lane applies"
    if event.get("type") == "preflight_test_proof" and event.get("action") == "reused":
        source = "an unsigned durable receipt" if (event.get("receipt") or {}).get("status") == "reused" else "an earlier run of this process"
        return None, f"not run: {source} already covers the candidate"
    executed = event.get("type") == "preflight_test_proof" and event.get("action") == "created"
    return "executed" if executed else "completed", (
        ran if fresh else "unknown: the runner did not record whether tests ran in this call")


def _request_lines(request: Any, compact: bool = False) -> list:
    """The author's request as stated; the compact form leaves out one that states nothing but the defaults."""
    if not isinstance(request, dict) or not request or compact and not (
            request.get("extra_tests") or request.get("full_tests") or request.get("test_reason")):
        return []
    reason = str(request.get("test_reason") or "")
    return [f"The author's test request (the author's statement, not a host fact): skip_tests "
            f"{json.dumps(bool(request.get('skip_tests')))}, extra_tests {json.dumps(request.get('extra_tests') or [])}, "
            f"full_tests {json.dumps(bool(request.get('full_tests')))}; reason: "
            f"{json.dumps(reason) if reason else 'no reason given'}."
            + "".join(f" {marker} is {_PRIVATE[marker]}." for marker in request.get("masked_locations") or ()
                      if marker in _PRIVATE)]


def execution_section(exhibit: Any, *, compact: bool = False) -> str:
    """The seat-visible text of a frozen exhibit; ``""`` when none was supplied. ``compact`` (where shorter, the fit
    ladder's first step ``compact_tests_exhibit``): the host-recorded runs counted in one line (``_counted_host_lines``)
    and an all-default author request left out; the gate's own status and observations stay whole."""
    exhibit = exhibit if isinstance(exhibit, dict) else {}
    status = exhibit.get("status")
    observed = [entry for entry in exhibit.get("observed") or [] if isinstance(entry, dict)]
    request = _request_lines(exhibit.get("author_request"), compact)
    if status in ACCEPTED:
        tested = exhibit.get("tested") or {}
        how = {"executed": "executed by the hermetic runner in this process",
               "process_proof": "this process reused a proof of the identical tested checkout and workload, without re-executing tests",
               # The origin strings come from the unsigned file: JSON-quoted, they stay data.
               "receipt": ("an unsigned receipt " + str(exhibit.get("receipt") or "")[:16]
                           + " of one earlier run (" + ", ".join(
                               f"{key} {json.dumps(value)}"
                               for key, value in (exhibit.get("receipt_origin") or {}).items() if value)
                           + "): historical, not re-executed now"),
               }.get(str(exhibit.get("evidence")), "not disclosed")
        lanes, empty = exhibit.get("lanes") or [], exhibit.get("empty_lanes") or []
        green = "green" if status == "passed" else "ended"
        observed_lanes = (f": lanes {', '.join(lanes)}, {green} with proven process containment" if lanes
                          else "; which of its lanes ran tests is not disclosed")
        if empty:
            observed_lanes += f"; lanes {', '.join(empty)} collected no tests, so no test ran there"
        scope = ""
        if exhibit.get("tier") == "selected" and isinstance(exhibit.get("files"), list):
            scope = (f" over {len(exhibit['files'])} selected Python test modules ({exhibit.get('omitted_files', 0)} "
                     f"not run; {exhibit.get('rule', 'floor, direct importers and widening')})")
        node = exhibit.get("node_lane") if isinstance(exhibit.get("node_lane"), dict) else {}
        count = node.get("web_test_files") if type(node.get("web_test_files")) is int else None
        # An exhibit frozen before it kept the Node scope says nothing of it, which is no "none". A floor may hold every
        # file a small candidate has, so it claims no remainder.
        node = {"floor": f"Its Node lane covered the selection's floor: {count} web test files.",
                "every": f"Its Node lane covered every web test file the candidate holds ({count}).",
                "none": "It had no Node lane: the candidate holds no web test files."}.get(
            node.get("scope") if count is not None else None, "Which web test files its Node lane covered is not recorded.")
        tier, verdict = exhibit.get("tier"), "passed" if status == "passed" else "found no red test of this change"
        gate = (f"The {tier} hermetic test gate {verdict}" if tier
                else f"The hermetic test gate {verdict} (tier not recorded)")
        reds = "".join(line + "\n" for line in _reds_lines(exhibit.get("not_this_change")))
        text = ("## Preflight test execution (host fact)\n"
                f"{gate}{scope}{observed_lanes}.\n{reds}{node}\n"
                f"{_tested_checkout_line(tested)} Evidence: {how}.\n"
                "Unsigned host fact, not a verdict: decide yourself which further checks this change needs.")
    elif status == "not_run" and not observed:
        text = ("## Preflight test execution (host fact)\n"
                f"NOT_RUN: {exhibit.get('reason') or 'no hermetic run covers this candidate'}. "
                "No passing test result is claimed for this candidate.")
    elif status == "not_run":
        text = ("## Preflight test execution (host fact)\n"
                "No passing test result is claimed for this candidate (proof status NOT_RUN: "
                f"{exhibit.get('reason') or 'no hermetic run covers this candidate'}). NOT_RUN names the missing "
                "proof only; the runs and checks below were recorded.")
    elif observed or request:
        text = "## Preflight test execution (host fact)\nNo test execution was supplied for this subject."
    else:
        return ""
    hosted = [entry for entry in observed if str(entry.get("source")).startswith("host_test_run")]
    if len(hosted) < len(observed):
        text += "\nObserved (host facts, not verdicts, never proof):\n" + "\n".join(
            line for entry in observed if entry not in hosted for line in _observation_lines(entry))
    if hosted:
        text += compact and _counted_host_lines(hosted) or (
            "\nRecorded by scripts/safe_test.py runs in this task's, its copy owner's or its root task's test "
            "evidence (written by those runs' own processes; observations, not verdicts, never proof):\n"
            + "\n".join(line for entry in hosted for line in _host_run_lines(entry)))
    return "\n".join([text, *request])


def execution_material() -> list:
    """Review-contract material (``commit_gate.commit_review_contract_fingerprint``): the seat-visible test
    exhibit over fixed placeholder records in these branches (each evidence kind, lane, tier and Node scope wording, red tests
    that are not the change's, NOT_RUN with and without observations, each observation kind and outcome, each failure
    source, masked and unmasked diagnosis), in its full and its compact form. The recorded facts are data."""
    tested = {"head": "⟨head⟩", "tree": "⟨tree⟩", "index_tree": "⟨index⟩"}
    failures = {key: value for keys in _FAILURES.values() for key, value in zip(keys, (["⟨test⟩"], 1))}
    reds = {"starts": ["⟨start⟩"], "before": ["⟨test⟩"], "flaky": ["⟨test⟩"],
            "reads_otherwise": [{"id": "⟨test⟩", "now": "⟨text⟩", "without": "⟨text⟩"}],
            "counts": {"before": 1, "flaky": 1, "reads_otherwise": 1}}
    observed = [{"source": "review_preparation", "continued_under": "⟨enforcement⟩", "message": "⟨message⟩"},
                *({"relation": relation, "differs": ["⟨field⟩"], "outcome": outcome, "tier": "⟨tier⟩", "selected_modules": 1,
                   "tested": tested, "failed_tests": ["⟨test⟩"], "failed_listed": 1, "lanes": {"⟨lane⟩": "⟨state⟩"},
                   "compared_with": "⟨checkout⟩", "terminal": "unavailable ⟨why⟩"}
                  for relation in ("same_bytes", "unknown", "other_bytes") for outcome in _OUTCOMES),
                {"relation": "same_bytes", "outcome": "failed", "diagnosis": "⟨diagnosis⟩",
                 "overload_stop": "⟨stop⟩", "lane_teardown": "⟨teardown⟩"},
                *({"relation": "same_bytes", "outcome": "failed", "diagnosis": "⟨diagnosis⟩", "masked_locations": masked,
                   "failures_from": source, **failures}
                  for source, masked in (("inventory", list(_PRIVATE)), ("⟨source⟩", []))),
                {"relation": "same_bytes", "outcome": NO_NEW_RED, "not_this_change": reds},
                *({"source": "host_test_run", "runner": "⟨runner⟩", "outcome": outcome, "exit": 1, "stopped_by": "⟨stop⟩",
                   "launch_error": "⟨error⟩", "containment": containment, "seconds": 1, "relation": relation,
                   "command": "⟨command⟩", "evidence": "⟨address⟩", "tested": tested, "masked_locations": list(_PRIVATE)}
                  for outcome in ("exited", "stopped", "not_started", "attempted", "no_terminal", "⟨other⟩")
                  for relation in ("same_bytes", "⟨other⟩") for containment in ("clean", "⟨error⟩")),
                {"source": "host_test_run"}, {"source": "host_test_run", "outcome": "not_started"},
                {"source": "host_test_run", "outcome": "stopped", "supervisor_status": 1},
                {"source": "host_test_runs", "outcome": "counted", "runs": 1, "nonzero_exit": 1, "no_exit": 1,
                 "unrelated": 1, "unreadable": 1},
                {"source": "host_test_runs", "outcome": "counted"},
                {"source": "host_test_runs", "task": "⟨task⟩", "why": "⟨why⟩"}, {"source": "host_test_runs"}]
    passed = [{"status": "passed", "evidence": evidence, "tested": tested, "receipt": "⟨receipt⟩",
               "receipt_origin": {"⟨key⟩": "⟨value⟩"}, "lanes": lanes, "empty_lanes": ["⟨lane⟩"], "tier": "selected",
               "files": ["⟨file⟩"], "omitted_files": 1, "rule": "⟨rule⟩"}
              for evidence in ("executed", "process_proof", "receipt", "⟨other⟩") for lanes in ([], ["⟨lane⟩"])]
    passed += [{"status": "passed", "evidence": "executed", "tested": tested, "lanes": ["⟨lane⟩"], "tier": "⟨tier⟩",
                "node_lane": {"web_test_files": 1, "scope": scope}} for scope in ("floor", "every", "none")]
    passed += [{**passed[0], "status": NO_NEW_RED, "not_this_change": reds}]
    scoped = [{**passed[0], "tested": {**tested, "file_surface": "worktree", "worktree_vs_index": index,
                                      "worktree_vs_subject": subject}}
              for index, subject in (("same_git_tree", "same_git_inputs"), ("different_git_tree", "different_git_inputs"),
                                     ("unknown", "unknown"))]
    observed.insert(1, {"source": "hermetic_tests", "relation": "same_bytes", "outcome": "failed",
                        "tested": scoped[1]["tested"]})
    return [execution_section(exhibit, compact=compact) for exhibit in (
        *passed, *scoped, {"status": "passed", "tested": tested}, {"status": "not_run", "reason": "⟨reason⟩"}, {"status": "not_run"},
        {"status": "not_run", "observed": observed}, {"status": "⟨other⟩", "observed": observed},
        {"status": "not_run", "observed": observed[-4:-2]}, {"status": "not_run", "observed": observed[-2:]},
        *({"status": "⟨other⟩", "author_request": {"skip_tests": skip, "extra_tests": tests, "test_reason": reason,
                                                   "masked_locations": list(_PRIVATE)}}
          for reason in ("⟨reason⟩", "") for skip in (True, False) for tests in (["⟨test⟩"], [])))
        for compact in (False, True)]
