"""Commit/PR test scope: a contract floor, direct imports and authored widening.

Selection is computed from the candidate's files, including dirty and untracked
inputs. It is a minimum, not a claim about dynamic or indirect consumers. It names
modules; the runners' lane exclusions still decide which of their tests execute.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass, replace
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
from typing import Iterable


# Minimal witnesses of the contracts verification and every install rely on. Inventory
# checks read book chapters, runtime text, tracked paths and UI sources as data, not imports (#3188).
# Replacing a witness is a verifier change and requires full qualification.
# The Node lane runs in both runners with a floor of its own (NODE_FLOOR_TESTS below).
FLOOR_TESTS = {
    "tests/test_contracts.py": "frozen ABI and tool/context protocols",
    "tests/test_gateway_parity.py": "HTTP/WS wire schemas and router parity",
    "tests/test_packaging_sync.py": "release identity and public install carriers",
    "tests/test_process_custody.py": "every long-lived child has a lifetime owner",
    "tests/test_hermetic_data_root.py": "tests cannot bind the live data roots",
    "tests/test_preflight_process_containment.py": "a leaked test process cannot pass the gate",
    "tests/test_smoke.py": "the shipped Python modules import",
    "tests/test_safety_policy.py": "every built-in tool has an explicit safety policy",
    "tests/test_generated_inventories.py": "architecture source inventories and the byte-pinned UI control snapshot",
}

SELECTION_RULE = ("floor + changed tests + direct importers of changed code, tests and test helpers "
                  "+ the interface's static witnesses when web/ changes + the book witnesses when a runtime book "
                  "changes + the chapter witnesses when a handbook chapter changes + the voice census when a runtime "
                  "Python source changes + the reason-code guard when one under ouroboros/ changes + authored widening; "
                  "Node: its floor, or every web test when the lane's inputs change")
NOT_CHOSEN = "the selection can miss tests that import a changed file indirectly or read it as text"
OFFICIAL_RULE = "changed = what this installation has apart from the official version, no file asking for the whole suite; "
# An update's resolution becomes the running body with no candidate of its own between, and what would undo it starts with
# the server: so one real start of the resolved server is proven with it, whatever the person's edits touch.
BOOT_WITNESS = "tests/test_server_admission.py"
# The interface's static witnesses read web/ as data, which no import traces: a stylesheet edited alone ran none
# of them and left the target red (#3308, #3311). By name, with no dependency analysis: web/tests/ counts too,
# since a witness runs a fixture from there in Node, and so does a numbered release, whose version carrier
# web/modules/api_types.js is such a file (the eighteen take ten seconds).
_INTERFACE_SOURCES = (".css", ".js", ".html")
_STATIC_WITNESS = re.compile(r"tests/test_\w+_static\.py")
# These read the books the body loads at run time (BIBLE.md, docs/**/*.md, prompts/) and the domain manifest as
# data too: a chapter edited alone ran none of them (#5178). By name, the tests that build a real request or packet
# from them (the chapters a body plan inlines, the checklist sections a review carries), not every reader of
# Markdown. A tree without one (a synthetic one) skips it.
BOOK_WITNESSES = ("tests/test_nano_reference_capacity.py", "tests/test_reference_book_pack_assembly.py",
                  "tests/test_review_governance_delivery.py", "tests/test_review_session_scope_wiring.py",
                  "tests/test_two_part_brief.py")
DOMAIN_WITNESSES = ("tests/test_domain_manifest.py", "tests/test_domain_report.py")
_DOMAINS = "ouroboros/domains.toml"
# The tests that ask a chapter for its own words read the handbooks as data — most through
# tests/_governance_docs_shared.py, a few through the book loader or a chapter's own file — which no
# import of theirs names: a chapter edited alone selected none of them, and the modules that pin their
# words turned red only after the merge (#6754). By name, not every reader of Markdown. A tree without
# one (a synthetic one) skips them.
CHAPTER_WORDS_WITNESSES = ("tests/test_architecture_facts.py",
                           "tests/test_architecture_r1_contracts.py",
                           "tests/test_available_subagents_runtime_review_fixes.py",
                           "tests/test_claudexor_owned_daemon.py",
                           "tests/test_delegated_skill_payload.py",
                           "tests/test_development_residency.py",
                           "tests/test_docs_sync.py",
                           "tests/test_health_invariants_ownership.py",
                           "tests/test_packaging_sync.py",
                           "tests/test_repo_read_limits.py",
                           "tests/test_review_pool.py",
                           "tests/test_session_environment_facts.py",
                           "tests/test_settings_read_seam.py",
                           "tests/test_skill_widget_surface.py",
                           "tests/test_telegram_settings.py",
                           "tests/test_trust_metadata.py")


def chapter_words_input(path: str) -> bool:
    """A changed handbook source (an entrypoint or a chapter) the chapter witnesses quote."""
    from ouroboros.reference_books import book_path_role

    return book_path_role(path) in ("entrypoint", "chapter")


# The voice census (tests/test_host_message_voice.py) reads the runtime Python roots the same way — source
# text, never imports (#5639): a chat/send site or host row can appear wherever a producer is added, edited
# or removed, so any changed Python source under those roots selects it beside the ordinary scope.
# A tree without it (a synthetic one) skips it; the selection tests pin these roots to the corpus the
# census itself scans, so a census that starts scanning other roots turns its selector red.
VOICE_CENSUS = "tests/test_host_message_voice.py"


def voice_census_input(path: str) -> bool:
    """A changed Python source of the runtime roots the voice census scans."""
    posix = PurePosixPath(path)
    return posix.suffix == ".py" and (path == "server.py"
                                      or bool(posix.parts) and posix.parts[0] in ("ouroboros", "supervisor"))


# The reason-code guard reads the Python of ouroboros/ as text too: a new reason code without a recorded truncation
# decision was red only after the merge (#6805). A narrower corpus than the census's, pinned to the guard's own.
REASON_CODE_GUARD = "tests/test_benchmark_provenance_v6810.py"


def reason_code_input(path: str) -> bool:
    """A changed Python source the reason-code guard reads."""
    posix = PurePosixPath(path)
    return posix.suffix == ".py" and posix.parts[:1] == ("ouroboros",)


# The Node lane (web/tests/*.test.js) is no import graph either. A selected run takes this floor, the web tests that
# read files beyond the lane's inputs (#5253: the whole lane took 404 of a selected run's 666 s on a loaded Mac). The
# inputs (web/, skills/, tests/fixtures/, what picks its Node), a full tier, each-commit history, a deferred leg and
# a floor member the tree lacks run every web test; a tree without the suite, none. A missing Node is never waived.
NODE_FLOOR_TESTS = {
    "tests/chat_preview.test.js": "ouroboros/server_auth.py",
    "tests/consciousness_settings.test.js": "ouroboros/gateway/safety_settings.py",
    "tests/host_notice_text.test.js": "host notices across ouroboros/, supervisor/ and server.py",
    "tests/reason_detail.test.js": "the loop's reasons in ouroboros/loop*.py and outcomes.py",
    "tests/widget_card_example.test.js": "docs/examples/card_object/ and docs/CREATING_SKILLS.md",
    "tests/window_chrome_script.test.js": "ouroboros/launcher_window_chrome.py",
    "tests/wire_contract.test.js": "the gateway's wire contracts and the modules that build them",
}
_NODE_INPUTS = ("web/", "skills/", "tests/fixtures/")
_NODE_RUNTIME = frozenset({  # the pin and the modules `preflight_node.resolve_node` reaches it through
    "ouroboros/claudexor_runtime_pin.json", "ouroboros/node_runtime.py", "ouroboros/platform_layer.py",
    "ouroboros/claudexor_runtime.py", "ouroboros/claudexor_node_seed.py"})
# Bind the policy this process loaded, even if its source changes later on disk.
_POLICY_SOURCE = Path(__file__).read_bytes()
_APPARATUS = frozenset({
    "pyproject.toml", "pytest.ini", ".pytest.ini", "setup.cfg", "tox.ini",
    "uv.lock", "requirements.txt", "requirements-runtime.lock",
    "web/package.json", "web/package-lock.json", "site/pnpm-lock.yaml",
    "ouroboros/preflight_runner.py", "ouroboros/preflight_probe.py", "ouroboros/preflight_node.py",
    "ouroboros/preflight_case_facts.py", "ouroboros/preflight_diagnosis.py", "ouroboros/preflight_lanes.py",
    "ouroboros/preflight_whose.py",
    "ouroboros/test_bytecode.py", "ouroboros/preflight_packages.py",
    "ouroboros/preflight_receipts.py", "ouroboros/commit_admission.py",
    "ouroboros/test_selection.py", "ouroboros/preflight_inventory.py",
    "ouroboros/preflight_qualification.py", "scripts/run_tests.py", "scripts/safe_test.py",
    "ouroboros/test_environment.py", ".github/workflows/ci.yml",
    "ouroboros/process_containment.py", "ouroboros/process_lifeline.py",
    "ouroboros/process_overload.py", "ouroboros/test_parallelism.py", "ouroboros/host_memory.py",
    "tests/default_lane.py", "tests/browser_lane.py", "tests/ci_evidence.py", "tests/ci_verdicts.py",
    "tests/ci_accepted.py", "tests/stack_samples.py", "tests/_test_folders.py", "tests/_own_signals.py",
})
# What switches, attests, boots and restores a body: a selected run cannot qualify
# adopting a change to the machinery that adopts it. A minimum, not a risk classifier.
_CUTOVER = frozenset({
    "server.py", "launcher.py", "ouroboros/__init__.py", "ouroboros/body_switch.py",
    "ouroboros/body_adoption.py", "supervisor/update_recovery.py",
    "ouroboros/launcher_bootstrap.py", "supervisor/git_ops_reset.py", "supervisor/update_merge.py",
})


def _git(repo: Path, *args: str) -> bytes:
    # Git inspection is bounded transport, never a test-runner timeout.
    from ouroboros.git_observation import host_git_env

    return subprocess.run(["git", *args], cwd=repo, capture_output=True,
                          check=True, timeout=30, env=host_git_env()).stdout


def changed_paths(repo: Path, base: str, *, each_commit: bool = False) -> tuple[str, tuple[str, ...]]:
    """Resolve once; --no-renames keeps both sides of a module rename in scope. ``each_commit`` adds what each
    first-parent commit of base..HEAD changed against its first parent: a change the range's
    net diff hides (a later commit reverted it) still selects."""
    from ouroboros.git_observation import numstat_paths

    oid = _git(repo, "rev-parse", "--verify", "--end-of-options", f"{base}^{{commit}}").decode().strip()
    cmd = ["git", "diff", "--no-ext-diff", "--no-textconv", "--no-renames", "--numstat", "-z", oid, "--"]
    paths = numstat_paths(_git(repo, *cmd[1:]), cmd, lambda args: _git(repo, *args[1:]))
    paths.extend(os.fsdecode(p) for p in _git(repo, "ls-files", "--others", "--exclude-standard", "-z").split(b"\0") if p)
    if each_commit:
        history = _git(repo, "log", "--first-parent", "--diff-merges=first-parent", "--no-renames", "--format=",
                       "--name-only", "-z", f"{oid}..HEAD", "--")
        paths.extend(os.fsdecode(p) for p in history.split(b"\0") if p)
    return oid, tuple(sorted(set(paths)))


def is_test_module(path: str) -> bool:
    p = PurePosixPath(path)
    return bool(p.parts) and p.parts[0] == "tests" and p.name.startswith("test_") and p.suffix == ".py"


def is_test_helper(path: str) -> bool:
    """Python under tests/ that pytest neither collects nor loads as its configuration."""
    p = PurePosixPath(path)
    return (p.parts[0] == "tests" and p.suffix == ".py" and p.name != "conftest.py"
            and not is_test_module(path) and path not in _APPARATUS)


def apparatus_change(path: str) -> bool:
    p = PurePosixPath(path)
    # Under tests/, pytest configuration and fixture data are shared apparatus; a helper selects its importers.
    return (path in _APPARATUS or path in FLOOR_TESTS
            or (p.parts[0] == "tests" and not is_test_module(path) and not is_test_helper(path))
            or (p.name.startswith("requirements") and p.suffix in {".txt", ".lock"}))


# Release carriers bumped by every numbered release (P9): only a change beyond the
# release version makes them apparatus, or selection would never apply to a release.
_RELEASE_CARRIERS = frozenset({"pyproject.toml", "uv.lock", "web/package.json", "web/package-lock.json"})
_PYPROJECT_VERSION = re.compile(r'^version\s*=\s*"([^"]+)"', re.M)

_JSON_VERSION = r'(?:\s*"name"\s*:\s*"[^"\n]*"\s*,)?\s*"version"\s*:\s*"'
_CARRIER_VERSION = {
    "pyproject.toml": re.compile(r'(^\[project\]\n(?:name\s*=\s*"[^"\n]*"\n)?version\s*=\s*")([^"\n]+)', re.M),
    "uv.lock": re.compile(r'(^\[\[package\]\]\nname = "ouroboros"\nversion = ")([^"\n]+)', re.M),
    "web/package.json": re.compile(r'(\A\{' + _JSON_VERSION + r')([^"\n]+)'),
    "web/package-lock.json": re.compile(r'((?:\A\{|^  "packages": \{\s*"": \{)' + _JSON_VERSION + r')([^"\n]+)', re.M),
}


def _release_text(repo: Path, revision: str | None, path: str) -> str:
    if revision is None:
        return (repo / path).read_text(encoding="utf-8")
    return _git(repo, "show", f"{revision}:{path}").decode("utf-8").replace("\r\n", "\n").replace("\r", "\n")


def _release_versions(repo: Path, base: str, head: str | None = None) -> set[str]:
    """Both spellings of the release version on each side of this change."""
    versions = set()
    for name in ("VERSION", "pyproject.toml"):
        for revision in (base, head):
            try:
                text = _release_text(repo, revision, name)
            except (OSError, UnicodeError, subprocess.SubprocessError):
                continue
            if name == "VERSION":
                versions.add(text.strip())
            elif match := _PYPROJECT_VERSION.search(text):
                versions.add(match.group(1))
    return {version for version in versions if version}


def _version_only_change(repo: Path, base: str, path: str, versions: set[str], head: str | None = None) -> bool:
    try:
        old, new = (_release_text(repo, revision, path) for revision in (base, head))
    except (OSError, UnicodeError, subprocess.SubprocessError):
        return False
    # Only the project's own version fields are release bookkeeping. A dependency may
    # have the same version number. Unrecognized layout changes conservatively select full.
    if old == new:
        return True

    def mask(text):
        return _CARRIER_VERSION[path].sub(lambda m: m[1] + "\0" if m[2] in versions else m[0], text)

    return mask(old) == mask(new)


def _version_only_window(repo: Path, base: str, path: str, versions: set[str], each_commit: bool) -> bool:
    if not _version_only_change(repo, base, path, versions):
        return False
    if each_commit:
        # Path-limited first-parent history includes merges that changed the carrier relative to parent one.
        commits = _git(repo, "log", "--first-parent", "--format=%H", f"{base}..HEAD", "--", path)
        for commit in commits.decode("ascii").split():
            parent = f"{commit}^1"
            if not _version_only_change(repo, parent, path, _release_versions(repo, parent, commit), commit):
                return False
    return True


def _module(path: str) -> str:
    parts = list(PurePosixPath(path).with_suffix("").parts)
    if parts[-1] == "__init__":
        parts.pop()
    return ".".join(parts)


def direct_imports(source: str, path: str) -> set[str]:
    """Include imports in functions/TYPE_CHECKING; do not follow transitive edges."""
    imports: set[str] = set()
    package = path.removesuffix(".py").split("/")[:-1]
    for node in ast.walk(ast.parse(source, filename=path)):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            prefix = ".".join(package[:len(package) - node.level + 1]) if node.level else ""
            module = ".".join(part for part in (prefix, node.module or "") if part)
            if module:
                imports.add(module)
                imports.update(f"{module}.{alias.name}" for alias in node.names if alias.name != "*")
    return imports


# Every proof check re-selects; parsing ~2,000 test modules each time cost seconds per commit.
# Keyed by content, so an edited module is parsed again; the bound only caps memory.
_IMPORT_SCANS: dict[tuple[str, bytes], frozenset[str]] = {}
_IMPORT_SCAN_ENTRIES = 50_000


def _scanned_imports(repo: Path, path: str) -> frozenset[str]:
    source = (repo / path).read_text(encoding="utf-8")
    key = (path, hashlib.blake2b(source.encode("utf-8"), digest_size=16).digest())
    if key not in _IMPORT_SCANS:
        if len(_IMPORT_SCANS) >= _IMPORT_SCAN_ENTRIES:
            _IMPORT_SCANS.clear()
        _IMPORT_SCANS[key] = frozenset(direct_imports(source, path))
    return _IMPORT_SCANS[key]


def _imports_of(repo: Path, path: str) -> frozenset[str]:
    try:
        return _scanned_imports(repo, path)
    except (SyntaxError, UnicodeError) as exc:
        # An unavailable graph grants no extra automatic escalation rule.
        raise ValueError(f"import scan unavailable for {path}; repair it or request full_tests with test_reason") from exc


def _bound(imports: Iterable[str], modules: Iterable[str]) -> list[str]:
    """The modules that a set of imports names, a package or a member of it included."""
    return sorted(name for name in modules if any(i == name or i.startswith(name + ".") for i in imports))


def _reaching_helper(repo: Path, helper: str, sources: Iterable[str]) -> set[str]:
    """The non-test Python under tests/ that reaches ``helper`` through imports, itself included.

    A helper runs nothing alone: the test modules importing any of these answer for it.
    """
    reached = {helper}
    while True:
        names = {_module(path) for path in reached}
        more = {path for path in sources if path not in reached and _bound(_imports_of(repo, path), names)}
        if not more:
            return reached
        reached |= more


def validate_widening(repo: Path, extra_tests=(), full_tests=False, reason="", *, skipped=None) -> tuple[str, ...]:
    """The widening a commit asks; ``skipped`` (a list) collects the extra_tests entries the tests preflight cannot
    run, disclosed instead of refusing the call (06.11); without it such an entry refuses, as before."""
    if type(full_tests) is not bool or not isinstance(extra_tests, (list, tuple)):
        raise ValueError("extra_tests must be a list of paths and full_tests must be a boolean")
    if not isinstance(reason, str):
        raise ValueError("test_reason must be a string")
    if (extra_tests or full_tests) and not reason.strip():
        raise ValueError("test_reason is required when widening with extra_tests or full_tests")
    normalized = set()
    for path in extra_tests:
        if not isinstance(path, str) or "\\" in path or ".." in PurePosixPath(path).parts:
            problem = f"extra_tests needs repository-relative test modules: {path!r}"
        elif PurePosixPath(path).is_absolute() or not is_test_module(path) or not (repo / path).is_file():
            problem = f"extra_tests module is missing or invalid: {path!r}"
        elif not (repo / path).resolve().is_relative_to(repo.resolve()):
            problem = f"extra_tests module escapes the candidate: {path!r}"
        else:
            normalized.add(PurePosixPath(path).as_posix())
            continue
        if skipped is None:
            raise ValueError(problem)
        skipped.append(str(path))
    return tuple(sorted(normalized))


@dataclass(frozen=True)
class TestSelection:
    __test__ = False
    tier: str
    base: str
    files: tuple[str, ...]
    reasons: tuple[tuple[str, str], ...]
    changed: tuple[str, ...]
    policy: str
    available: int
    extra_tests: tuple[str, ...] = ()
    full_tests: bool = False
    test_reason: str = ""
    node_tests: tuple[str, ...] | None = None  # web-relative; None: every web test, (): none in the tree (node_scope)
    official: bool = False  # an official update's resolution: ``base`` is the version it merges (select_tests)

    @property
    def unstarted(self) -> bool:
        """An official update's run without the named proof that the server it resolved starts."""
        return self.official and BOOT_WITNESS not in self.files

    def scope(self) -> dict:
        """The selection inputs a durable selected record binds beside its workload; an official update's under a policy
        of its own, which no adoption accepts."""
        return {"base": self.base, "policy": self.policy, "changed": list(self.changed),
                "extra_tests": list(self.extra_tests), "full_tests": self.full_tests, "test_reason": self.test_reason}

    def record(self) -> dict:
        """What a run records of this selection, as its JSON copies read back (lists, never tuples)."""
        rule = SELECTION_RULE + ("" if self.tier == "full" else f"; {NOT_CHOSEN}")
        if self.official:
            rule = OFFICIAL_RULE + (f"NO proof that the server starts, for this tree lacks {BOOT_WITNESS}; "
                                    if self.unstarted else "a real start of the server + ") + rule
        record = json.loads(json.dumps({**asdict(self), "rule": rule, "omitted_files": self.available - len(self.files)}))
        # A full run would list every module; its count and the rule say the same far smaller.
        record["files"] = record["expected_files"] = list(self.files) if self.tier == "selected" else []
        record["file_count"] = len(self.files)
        return record


def _runtime_book(path: str) -> bool:
    head = PurePosixPath(path).parts[:1]
    return path in ("BIBLE.md", _DOMAINS) or head == ("prompts",) or (head == ("docs",) and path.endswith(".md"))


def node_scope(changed: Iterable[str], available: Iterable[str], *, whole: bool = False):
    """``(tests, reasons)`` of the Node lane: ``tests`` is ``None`` for every web test in ``available``
    (web-relative, as ``preflight_node.candidate_node_tests`` lists them), ``()`` when there are none (no lane,
    never a whole one), else the floor a selected run executes. The runners and the receipts that later qualify a
    commit read this one policy."""
    available = set(available)
    if not available:
        return (), []
    if whole:
        return None, []
    inputs = [(path, "Node lane input changed: every web test runs") for path in changed
              if path.startswith(_NODE_INPUTS) or path in _NODE_RUNTIME]
    missing = [(f"web/{path}", "Node floor member missing: every web test runs")
               for path in NODE_FLOOR_TESTS if path not in available]
    if inputs or missing:
        return None, inputs + missing
    return tuple(sorted(NODE_FLOOR_TESTS)), [(f"web/{path}", "Node floor: reads " + reads)
                                             for path, reads in NODE_FLOOR_TESTS.items()]


def select_from_paths(repo: Path, paths: Iterable[str], *, base: str, extra_tests=(), full_tests=False,
                      test_reason="", each_commit=False, whole_node=False, escalate=True) -> TestSelection:
    """Pure candidate scan seam, also used for historical shadow comparisons. ``whole_node`` asks for every web
    test and changes nothing else (the CLI's --defer-full leg). ``escalate=False``: what the paths select by themselves,
    where a file that forces the whole suite is one more changed file and says so in the reasons, and a floor module the
    base lacks too is not owed; only the author's ``full_tests`` still widens to the suite (an official update's
    resolution, whose floor is the older version's; the CLI's --whose --defer-full)."""
    repo = Path(repo)
    extra = validate_widening(repo, extra_tests, full_tests, test_reason)
    changed = tuple(sorted(set(paths)))
    floor = {path: invariant for path, invariant in FLOOR_TESTS.items() if (repo / path).is_file()}
    if missing := [path for path in FLOOR_TESTS if path not in floor and (escalate or path in changed)]:
        raise ValueError("required gate floor is missing: " + ", ".join(missing))
    python = sorted(p.relative_to(repo).as_posix() for p in (repo / "tests").rglob("*.py"))
    files = tuple(path for path in python if is_test_module(path))
    sources = tuple(path for path in python if not is_test_module(path))
    reasons = [(path, "floor: " + floor.get(path, "neither here nor in the base, so not owed")) for path in FLOOR_TESTS]
    versions = _release_versions(repo, base) if _RELEASE_CARRIERS & set(changed) else set()
    apparatus = "verification apparatus changed"
    full, spared = [("*", "author requested full: " + test_reason.strip())] if full_tests else [], []
    forcing = full if escalate else spared
    forcing += [(p, apparatus) for p in changed if apparatus_change(p)
                and not (p in _RELEASE_CARRIERS and _version_only_window(repo, base, p, versions, each_commit))]
    forcing += [(p, "body cutover/recovery changed") for p in changed if p in _CUTOVER]
    selected = set(floor)
    # A changed test module or helper is imported like product code; a helper's importers answer for it,
    # unless pytest configuration loads it for every test or nothing traced imports it (a child script).
    modules = {_module(p) for p in changed if p.endswith(".py")}
    helpers = {p: _reaching_helper(repo, p, sources) for p in changed
               if not full and is_test_helper(p) and (repo / p).is_file()}
    forcing += [(p, apparatus) for p, reached in helpers.items() if any(apparatus_change(r) for r in reached)]
    modules.update(_module(r) for reached in helpers.values() for r in reached)
    imported: set[str] = set()
    for path in files:
        if path in changed:
            selected.add(path)
            reasons.append((path, "changed test module"))
        if not full and modules:
            bound = _bound(_imports_of(repo, path), modules)
            if bound:
                selected.add(path)
                imported.update(bound)
                reasons.append((path, "direct import: " + ", ".join(bound)))
    if not full:
        forcing += [(p, apparatus) for p, reached in helpers.items() if not {_module(r) for r in reached} & imported]
        reasons.extend((p, why + ", but does not ask for the whole suite here") for p, why in dict.fromkeys(spared))
    if not full and any(p.startswith("web/") and p.endswith(_INTERFACE_SOURCES) for p in changed):
        witnesses = [path for path in files if _STATIC_WITNESS.fullmatch(path)]
        selected.update(witnesses)
        reasons.extend((path, "static witness of the interface: web/ changed") for path in witnesses)
    books = {p for p in changed if _runtime_book(p)}
    if not full and books:
        named = {**dict.fromkeys(BOOK_WITNESSES, "book witness: a runtime book changed"),
                 **dict.fromkeys(DOMAIN_WITNESSES if _DOMAINS in books else (), f"domain witness: {_DOMAINS} changed")}
        present = {path: why for path, why in named.items() if path in files}  # a synthetic tree lacks them
        selected.update(present)
        reasons.extend(present.items())
    if not full and any(chapter_words_input(p) for p in changed):
        why = "chapter witness: a handbook chapter changed"
        present = {path: why for path in CHAPTER_WORDS_WITNESSES if path in files}  # a synthetic tree lacks them
        selected.update(present)
        reasons.extend(present.items())
    if not full and VOICE_CENSUS in files and any(voice_census_input(p) for p in changed):
        selected.add(VOICE_CENSUS)
        reasons.append((VOICE_CENSUS, "voice census: a scanned runtime Python source changed"))
    if not full and REASON_CODE_GUARD in files and any(reason_code_input(p) for p in changed):
        selected.add(REASON_CODE_GUARD)
        reasons.append((REASON_CODE_GUARD, "reason-code guard: a Python source it reads changed"))
    reasons.extend((p, "author widening: " + test_reason.strip()) for p in extra)
    selected.update(extra)
    from ouroboros.preflight_node import candidate_node_tests

    node_tests, node_reasons = node_scope(changed, candidate_node_tests(repo),
                                          whole=bool(full) or each_commit or whole_node)
    return TestSelection("full" if full else "selected", base, files if full else tuple(sorted(selected)),
                         tuple(sorted(reasons + full + node_reasons)), changed, policy_digest(), len(files), extra,
                         full_tests, test_reason.strip(), node_tests)


def policy_digest() -> str:
    """The loaded selection policy; its source digest binds policy changes before any version label."""
    floors = json.dumps([FLOOR_TESTS, NODE_FLOOR_TESTS], sort_keys=True).encode()
    return hashlib.sha256(_POLICY_SOURCE + floors).hexdigest()


def select_tests(repo: Path, *, base="HEAD", extra_tests=(), full_tests=False, test_reason="",
                 each_commit=False, whole_node=False, official=False) -> TestSelection:
    """``official``: ``base`` is the version an official update's resolution merges, tested where it was made. What this
    installation has apart from it selects, beside the ``BOOT_WITNESS``, and no file of that asks for the whole suite
    (owner's choice A, 23.12.2026: minutes for a few edits, a distant break may show only after the update)."""
    oid, paths = changed_paths(Path(repo), base, each_commit=each_commit)
    chosen = select_from_paths(Path(repo), paths, base=oid, extra_tests=extra_tests, full_tests=full_tests,
                               test_reason=test_reason, each_commit=each_commit, whole_node=whole_node, escalate=not official)
    if not official:
        return chosen
    boot = {BOOT_WITNESS} if (Path(repo) / BOOT_WITNESS).is_file() else set()
    return replace(chosen, official=True, policy="official update " + chosen.policy,
                   files=tuple(sorted({*chosen.files, *boot})),
                   reasons=tuple(sorted({*chosen.reasons, *((path, "the resolved server really starts") for path in boot)})))


def covers_request(selection, request) -> bool:
    """Whether a run of SELECTION (None: of the whole suite) did all that REQUEST asks for beside the choice."""
    request = request or {}
    return selection is None or selection.tier == "full" or (
        not request.get("full_tests") and set(request.get("extra_tests") or ()) <= set(selection.files))


def inherit_widening(repo: Path, request: dict, earlier: dict) -> dict:
    """``request`` joined with what its unadopted predecessors declared: the indirect consumers
    still present, any broad impact (full) and the reasons for both."""
    kept = [p for p in earlier.get("extra_tests", ()) if is_test_module(p) and (Path(repo) / p).is_file()]
    reasons = (str(request.get("test_reason") or "").strip(), str(earlier.get("test_reason") or "").strip())
    return {"extra_tests": tuple(sorted({*request.get("extra_tests", ()), *kept})),
            "full_tests": bool(request.get("full_tests") or earlier.get("full_tests")),
            "test_reason": "; ".join(dict.fromkeys(reason for reason in reasons if reason))}


def refresh_selection(repo: Path, selection: TestSelection) -> TestSelection:
    return select_tests(repo, base=selection.base, extra_tests=selection.extra_tests, full_tests=selection.full_tests,
                        test_reason=selection.test_reason, official=selection.official)


def widening_properties() -> dict:
    """Tool-schema SSOT: the model chooses consumers the import graph cannot see."""
    return {
        "extra_tests": {"type": "array", "items": {"type": "string"}, "default": [],
                        "description": "Add Python test modules (tests/test_*.py of this repository) for indirect/dynamic, prompt or skill consumers beyond the floor and direct imports; explain in test_reason. Other entries are skipped with a note."},
        "full_tests": {"type": "boolean", "default": False,
                       "description": "Request the full battery for broad or unresolved impact; explain in test_reason. Adoption/evolution publication requires full; local adoption may use an exact whole-delta selection; an official update's resolution tests what differs from the official version. See DEVELOPMENT: The tiered commit and CI gates for publication limits."},
        "test_reason": {"type": "string", "default": "",
                        "description": "Why extra_tests or full_tests widens verification, or why skip_tests is enough; retained with the commit's test evidence and shown to reviewers."},
    }


def bind_commit_test_request(ctx, kwargs) -> str:
    ctx._commit_call_notes = []  # a commit call's notes start here (``review_collection.note_commit_call``)
    request = {key: kwargs.pop(key, default) for key, default in
               (("extra_tests", []), ("full_tests", False), ("test_reason", ""))}
    supplied, skipped = dict(request), []
    try:
        request["extra_tests"] = validate_widening(Path(ctx.repo_dir), **{
            "extra_tests": request["extra_tests"], "full_tests": request["full_tests"], "reason": request["test_reason"]},
            skipped=skipped)
    except ValueError as exc:
        return f"⚠️ TOOL_ARG_ERROR: {exc}. Nothing was staged or reviewed."
    # The words as supplied, in their order, once their shape is valid: reviewers read them.
    ctx._commit_test_words = {**supplied, "extra_tests": list(supplied["extra_tests"])}
    if skipped:  # what the tests preflight cannot run is disclosed, never a refusal of the commit (06.11)
        ctx._commit_call_notes.append("extra_tests skipped (only Python test modules tests/test_*.py of this "
                                      f"repository run in the tests preflight): {', '.join(skipped)}.")
    ctx._commit_test_request = request
    return ""


def commit_test_options(ctx, *, force=False, post_commit=False) -> dict:
    """The author's request, selected; ``{}`` (full) when forced or never requested.

    A bound body candidate stays selected even when forced (its evolution run): that proof
    can qualify only local adoption. Its post-commit run selects against the whole
    serving→candidate delta, not ``HEAD~1``. An official update's resolution, which is never
    bound, stays selected too: ``preflight_runner`` measures it from the official version.
    """
    from ouroboros import body_candidate
    from ouroboros.tools.registry_guards import _authorized_managed_update_resolver

    request, bound = getattr(ctx, "_commit_test_request", None), body_candidate.is_bound(ctx)
    if _authorized_managed_update_resolver(ctx):
        return {"selected": True, **(request or {})}
    if request is None or (force and not bound):
        return {}
    return {"selected": True, **(body_candidate.qualification_request(ctx, request) if bound and post_commit
                                 else request)}
