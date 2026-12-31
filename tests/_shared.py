"""Shared helpers for the Ouroboros test suite.

These functions are reused across multiple ``tests/test_*.py`` modules to
avoid duplicated boilerplate (extension-loader cleanup, mock contexts).
They are intentionally plain module-level callables, not fixtures — many
callers need them at module import time.
"""
from __future__ import annotations

import ast
import functools
import json
import os
import pathlib
import re
import sys
from contextlib import contextmanager
from unittest.mock import MagicMock


def installed_closure(names=("pytest", "pytest-xdist", "pytest-timeout", "starlette", "typing_extensions")):
    """NAMES as installed for this session (by default pytest, its two plugins the gate uses and what this suite's
    conftest imports besides), with their dependencies: ``files``, each ``(file, its path in a site)``, to copy into an
    interpreter's site, and the lock lines naming them (``pins``). Nothing is installed or fetched."""
    from importlib import metadata
    from types import SimpleNamespace

    from packaging.requirements import Requirement

    pending, pins, files = list(names), {}, []
    while pending:
        dist = metadata.distribution(pending.pop())
        name = dist.metadata["Name"].lower().replace("_", "-")
        if name in pins:
            continue
        pins[name] = dist.version
        direct = json.loads(dist.read_text("direct_url.json") or "{}")
        assert not direct.get("dir_info", {}).get("editable"), f"editable test dependency: {name}"
        assert dist.files is not None, f"missing installed file inventory: {name}"
        files += [(dist.locate_file(file), pathlib.Path(*file.parts)) for file in dist.files
                  if not (file.is_absolute() or ".." in file.parts or "__pycache__" in file.parts)]
        for text in dist.requires or ():
            requirement = Requirement(text)
            if requirement.marker is None or requirement.marker.evaluate({"extra": ""}):
                pending.append(requirement.name)
    return SimpleNamespace(files=files, pins="".join(f"{name}=={version}\n" for name, version in pins.items()))


def base_interpreter() -> str:
    """This interpreter outside a venv, else the one its venv was made from: what reads its own site-packages and a user
    site. Before Python 3.11 a POSIX venv names itself as its base executable, a link to the base interpreter's file."""
    if sys.prefix == sys.base_prefix:
        return sys.executable
    base = getattr(sys, "_base_executable", "") or sys.executable
    return base if os.name == "nt" else os.path.realpath(base)


def visible_filesystem(path):
    """The type names of the Linux filesystem PATH itself opens to, as coreutils ``stat -f -c %T`` reads it with
    ``statfs`` on PATH (``ext2/ext3`` split in two): the one that serves it, whatever a mount table lists at that
    path, a mount hidden under a later one included. None without ``stat`` or with no known name. Apart from the
    ``mountinfo`` and mount ID ``test_environment.disk_alternate`` reads."""
    import shutil
    import subprocess

    stat = shutil.which("stat")
    if stat is None:
        return None
    result = subprocess.run([stat, "-f", "-c", "%T", str(path)], capture_output=True, text=True, timeout=30)
    name = result.stdout.strip()
    return None if result.returncode or not name or name.startswith("UNKNOWN") else frozenset(name.split("/"))


def expected_bulky_parent():
    """Where new bulky scratch should go on this host (#5072), read apart from the selector under test: the real
    ``/var/tmp`` on Linux when ``/tmp`` is served by a memory filesystem and ``/var/tmp`` by a local disk one
    (``visible_filesystem``) mounted without ``ro``/``noexec``, writable and enterable, outside Git, short enough for
    the deepest socket and with ``BULKY_PEAK_BYTES`` free to an unprivileged writer (``statvfs``, whose refusal keeps
    ``/tmp`` as it does for the selector); ``/tmp`` otherwise. None on a Linux host whose filesystems ``stat`` cannot
    name (the caller skips)."""
    from ouroboros import test_environment as te

    former = pathlib.Path("/tmp")
    if not sys.platform.startswith("linux"):
        return former
    alternate = pathlib.Path(os.path.realpath("/var/tmp"))
    held, other = visible_filesystem(os.path.realpath(former)), visible_filesystem(alternate)
    if held is None or other is None:
        return None
    try:
        room = os.statvfs(alternate)
    except OSError:
        return former
    if (held & te.MEMORY_FILESYSTEMS and other & te.DISK_FILESYSTEMS and not room.f_flag & (os.ST_RDONLY | os.ST_NOEXEC)
            and os.access(alternate, os.W_OK | os.X_OK) and te.git_ancestor(alternate) is None
            and len(os.fsencode(str(alternate))) <= te.SUN_PATH - 1 - len(te.SOCKET_LAYOUT)
            and room.f_bavail * room.f_frsize >= te.BULKY_PEAK_BYTES):
        return alternate
    return former


# What an isolated nested session imports beyond the standard library: pytest and its plugins, and what the conftest's
# fixtures import of ouroboros (starlette, httpx, PyYAML, typing_extensions), with their dependencies.
SUITE = ("pytest", "pytest-xdist", "pytest-timeout", "starlette", "typing_extensions", "httpx", "PyYAML")


@functools.cache
def suite_python() -> str:
    """The interpreter of a test's own isolated child: a pytest or run_tests.py command, or a host it starts under
    ``isolated_environment`` (a server, worker or launcher), which imports what this session imports although that
    environment and scripts/safe_test.py give it an empty user base and no user site on purpose.

    That is this interpreter, unless this session reads a commit gate's verified copy of the managed packages as its
    user site (``test_environment.active_managed_user_base``), which such a child does not read. Then it is a venv made
    once per process from the base interpreter with its site-packages, and ahead of them a byte copy (a clone where the
    filesystem makes one) of that copy's site, as the gate selected and verified it: the gate's own order without a
    user site, whatever the child imports, and nothing from elsewhere, so what the base holds (a browser driver's heavy
    distribution included) is never copied. A host that restarts by exec keeps it, as its ``sys.executable``. Nothing
    is installed or fetched, and no copied file runs while it is made; the session's temp directory disposes of it."""
    import shutil
    import subprocess
    import tempfile

    from ouroboros.artifact_storage import clone_or_copy2
    from ouroboros.test_environment import active_managed_user_base

    startup = sys.modules.get("site")
    if not active_managed_user_base(startup):
        return sys.executable
    root = pathlib.Path(tempfile.mkdtemp(prefix="suite-python-"))
    env = {key: value for key, value in os.environ.items() if key != "__PYVENV_LAUNCHER__"}  # the base stays itself
    subprocess.run([base_interpreter(), "-I", "-m", "venv", "--without-pip", "--system-site-packages", str(root)],
                   env=env, capture_output=True, check=True, timeout=120)
    python = str(root / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))
    purelib = subprocess.run([python, "-I", "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                             env=env, capture_output=True, text=True, check=True, timeout=60).stdout.strip()
    shutil.copytree(startup.USER_SITE, purelib, copy_function=clone_or_copy2, dirs_exist_ok=True)
    return python


def answer_projects(route, rows):
    """``GET /api/projects`` from a page fixture's rows: the list, or the one row ``?id=`` names, as a reference reads
    its room (CLIENT_CONTRACT §6)."""
    from urllib.parse import parse_qs, urlparse

    wanted = parse_qs(urlparse(route.request.url).query).get("id")
    route.fulfill(json={"projects": [row for row in rows if not wanted or row["id"] == wanted[0]]})


def press_native_clear(page, selector):
    """A real press on the engine's own clear (×) of a filled search field, which Chromium and WebKit each draw at the
    field's trailing end a little apart: presses step in from that end (one elsewhere only moves the caret). Returns how
    far in the press that emptied the field landed, or None when none did (no clear is drawn)."""
    field = page.locator(selector)
    box = field.bounding_box()
    for inset in range(2, 36, 2):
        page.mouse.click(box["x"] + box["width"] - inset, box["y"] + box["height"] / 2)
        if field.input_value() == "":
            return inset
    return None


# A page's glyph that points to the line's end, read where it is drawn (Playwright `evaluate` on the glyph's element):
# its computed `scale` left to right, then right to left as i18n.js turns an RTL language on, the document's own
# direction put back. ["none", "-1 1"] is a glyph that its direction mirrors (DESIGN §10 "Icons").
LINE_END_SCALES = """el => {
    const root = document.documentElement, was = root.getAttribute('dir'), scale = () => getComputedStyle(el).scale;
    const ltr = scale();
    root.dir = 'rtl';
    const rtl = scale();
    if (was === null) root.removeAttribute('dir'); else root.setAttribute('dir', was);
    return [ltr, rtl];
}"""


def producer_evidence_dir(fallback, name, *, env=()):
    """Where one test producer's published diagnostics (frames, DOM, JSON) go: one destination per invocation.

    A destination the operator exported explicitly for this family wins unchanged. Otherwise
    the shared channel decides: ``diagnostic_directory`` redirects to the launcher's
    ``OUROBOROS_TEST_EVIDENCE_ROOT`` (scripts/safe_test.py and the native preflight both
    publish it) and falls back to ``fallback`` for a bare pytest, where nothing vouches for a
    directory outside the disposable scratch. A variable private to one test used to fall
    back straight into ``tmp_path``, so a released scratch took its screenshots, DOM and JSON
    with it while the migrated destinations survived.
    """
    from ouroboros.test_evidence import diagnostic_directory

    for key in ((env,) if isinstance(env, str) else tuple(env)):
        explicit = os.environ.get(key, "").strip()
        if explicit:
            path = pathlib.Path(explicit)
            path.mkdir(parents=True, exist_ok=True)
            return path
    return diagnostic_directory(fallback, name, publish=True)


def retire_synthetic_retention(directory, *reasons, release=None) -> bool:
    """Remove the retention marker THIS test manufactured, only when it says exactly ``reasons``.

    A fixture that fakes an unproven hold or an export fault proves no surviving
    process, yet its marker would keep the whole enclosing run. Any other line may
    describe a real one, so it keeps the marker. True when no marker remains.
    ``release`` frees what that marker held, only once it is proven synthetic; unless
    it returns True, the marker stays and keeps holding it.
    """
    from ouroboros.test_environment import RETENTION_MARKER

    marker = pathlib.Path(directory) / RETENTION_MARKER
    if marker.is_symlink():
        return False
    try:
        lines = marker.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return True
    except (OSError, UnicodeError):
        return False
    known = {line for reason in reasons for line in reason.rstrip().splitlines()}
    if not lines or not known.issuperset(lines):
        return False
    if release is not None and not release():
        return False
    marker.unlink()
    return True


def retire_injected_export_fault(result, error):
    """An injected export fault proves no process: retire only the producer's own exact marker."""
    for line in result.stderr.splitlines():
        if line.startswith("SAFE_TEST_RETAINED "):
            root = pathlib.Path(line.split(" ", 1)[1])
            retire_synthetic_retention(root, f"test diagnostics incomplete: {error}",
                                       f"retention marker or unreadable subtree: {root / 'OUROBOROS_RETAINED.txt'}")


def _retain_gate_source(source, gate):
    """Keep the source registration and its separately owned checkout together."""
    from ouroboros.test_environment import RETENTION_MARKER, retain_tree
    from ouroboros.work_domain import present

    marked = present(gate / RETENTION_MARKER)
    if marked is False and present(gate / "repo") is False:
        return
    source_kept = retain_tree(source, f"Git source for gate at {gate}")
    gate_kept = marked is True or retain_tree(gate, f"Checkout release unconfirmed for {source}")
    assert source_kept and gate_kept, (source, gate)


def retire_synthetic_gate_hold(repo, temp_root, reason) -> bool:
    """Undo a hermetic gate's hold over a lane this test stubbed or faulted, by its exact reason.

    Only a marker saying nothing but that reason (the gate's line and its release owner's)
    lets the worktree and its registration go, and the marker goes only after they did.
    A nested hold, an unreadable subtree or a failed removal keeps all three.
    """
    import subprocess

    from ouroboros.test_environment import RETENTION_MARKER, retention_markers
    from ouroboros.work_domain import present

    root = pathlib.Path(temp_root)
    if present(root) is False:
        return True
    markers = retention_markers(root)
    if not markers:
        return present(root / "repo") is False
    if markers != [root / RETENTION_MARKER]:
        return False

    def remove_worktree() -> bool:
        return subprocess.run(["git", "worktree", "remove", "--force", str(root / "repo")],
                              cwd=str(repo), capture_output=True).returncode == 0

    return retire_synthetic_retention(temp_root, reason, "hermetic preflight: " + reason, release=remove_worktree)


def retention_left_in(directory) -> str:
    """Name the retention markers beneath ``directory`` with each one's first reason; "" when none.

    The conftest retention guard's report over release_scratch's own walk: an unreadable
    subtree, which that walk also counts, is not a marker a test left; nor is a line holding an
    explicitly selected output (``retain_selected_output``), whose folder stays for its reader.
    Any other line in the same marker, or an unreadable one, is named.
    """
    from ouroboros.test_environment import (
        RETENTION_MARKER, SELECTED_CHILD_REASON, SELECTED_OUTPUT_REASON, retention_markers)

    left = []
    for marker in retention_markers(directory):
        if marker.name != RETENTION_MARKER:
            continue
        try:
            lines = marker.read_text(encoding="utf-8").splitlines()
            reason = next(line for line in lines
                          if not line.startswith((SELECTED_OUTPUT_REASON, SELECTED_CHILD_REASON)))
        except StopIteration:
            if lines:
                continue
            reason = "unreadable"
        except (OSError, UnicodeError):
            reason = "unreadable"
        left.append(f"{marker.parent} ({reason})")
    return "; ".join(left[:3]) + (f" (+{len(left) - 3} more)" if len(left) > 3 else "")


def reap_test_process_group(proc, *, timeout_sec: float = 5.0) -> None:
    """Reap a test child started in its own session; prove its helpers are gone.

    A best-effort signal can be refused for an already-exited group. Only the
    existing fresh member census decides cleanup success; unknown stays live.
    """
    import time
    from ouroboros.platform_layer import kill_process_group_id
    from ouroboros.process_containment import process_group_has_live_members

    kill_process_group_id(proc.pid)
    proc.wait(timeout=timeout_sec)
    deadline = time.monotonic() + timeout_sec
    while process_group_has_live_members(proc.pid):
        assert time.monotonic() < deadline, f"test process group {proc.pid} still has live or unknown members"
        time.sleep(0.05)


def stop_socket_sharer() -> None:
    """Stop multiprocessing's socket-transfer server once a test's spawned children are gone.

    On Windows a spawn child receives a socket argument (the worker stop channel) through the
    stdlib ``resource_sharer``, whose process-global ``_serve`` thread starts with the first such
    spawn and never ends by itself: it belongs to the test that spawned the child. Elsewhere
    nothing started it and this is a no-op; a later spawn starts a fresh one."""
    from multiprocessing import resource_sharer

    resource_sharer.stop(timeout=5)


def wait_test_child_stop(pid: int, *, timeout_sec: float = 3.0) -> dict:
    """Retain a fixture child's terminal observation before diagnostic reads.

    A zombie can be reaped between two probes. Check that state first, and keep
    the observed stop instead of asking again after the wait already succeeded.
    A still-live or unreadable child exhausts the original bound, never passes.
    """
    import time
    from ouroboros.platform_layer import pid_is_alive
    from ouroboros.process_containment import pid_is_zombie

    deadline = time.monotonic() + timeout_sec
    while True:
        stopped = pid_is_zombie(pid) or not pid_is_alive(pid)
        verdict = {"child_stopped": stopped, "t_ns": time.monotonic_ns()}
        if stopped or time.monotonic() >= deadline:
            return verdict
        time.sleep(.01)


# Every function in the tree that persists a settings document, as (repo-relative POSIX
# path, function name). Three route through `config.prepare_settings_for_persist`; the
# locked raw upgrades and the Colab generator (for a foreign root) are exempt from it by
# design and carry their reason in the prologue tripwire's exempt table. Two pins read this one list: the
# tripwire in tests/test_runtime_mode_elevation.py proves the scanned roots hold exactly
# these writers (plus its declared non-writer matches), and the byte pin in
# tests/test_settings_read_seam.py drives every one of them through its real entry point.
SETTINGS_WRITERS = (
    ("ouroboros/config.py", "save_settings"),
    # The owner endpoints' write lives in the locked read-modify-write primitive.
    ("ouroboros/gateway/owner_settings.py", "_owner_update_settings"),
    ("ouroboros/packaged_cli.py", "_save_settings"),
    ("ouroboros/safety_config.py", "_migrate_consciousness_safety"),
    ("ouroboros/context_mode_compat.py", "normalize_and_persist_context_mode_compat"),
    ("ouroboros/colab_bootstrap.py", "write_colab_settings"),
)

_SETTINGS_WRITE_SHAPES = re.compile(
    r"\.write_text\(|\.write_bytes\(|\.write\(|json\.dump\("
    r"|atomic_write_json\(|write_text_atomic\(|write_bytes_atomic\("
    # A rename or copy that lands on the settings path is a commit too (the
    # packaged saver once committed through replace_atomic); bare `.replace(` /
    # `.rename(` are NOT here — str.replace matches unrelated functions.
    r"|os\.replace\(|replace_atomic\(|shutil\.(?:copy|copyfile|copy2|move)\("
)


def calls_function(node: ast.AST, name: str) -> bool:
    """Whether ``node`` contains a call to ``name`` — as a bare name or as an attribute."""
    return any(
        isinstance(call, ast.Call)
        and (getattr(call.func, "id", "") == name or getattr(call.func, "attr", "") == name)
        for call in ast.walk(node)
    )


def settings_writers(repo: pathlib.Path) -> dict[tuple[str, str], bool]:
    """Every function under ``ouroboros/**``, ``supervisor/**``, ``server.py`` and
    ``launcher.py`` that persists a settings document, mapped to whether it CALLS the
    persistence prologue. The one predicate both settings-writer pins read.

    A function is a writer when it calls the one serializer (that is a settings document
    by definition), or when it names the settings path or file — ``SETTINGS_PATH``, a
    ``settings_path`` parameter, the ``settings.json`` literal — or carries "settings" in
    its own name, AND does a write-shaped thing: a ``.write_text`` / ``.write_bytes`` /
    ``.write`` / ``json.dump`` call, one of the atomic helpers, or a rename/copy commit
    (``os.replace``, ``replace_atomic``, ``shutil.copy*``/``move``). The shape half is a
    finite list: a writer that names the path but commits through a shape outside it is
    invisible to the scan. Both halves read the
    function's whole source, so prose can only ADD a candidate. Routing is read from the
    CALLS the function makes, never from its text: a docstring that merely named the
    prologue once vouched for a writer that never called it, which is the fail-open
    direction. Every file is parsed — a file-level prefilter once hid a writer whose module
    carried none of the prefilter's tokens. Keys are POSIX so lookups hold on Windows."""
    writers: dict[tuple[str, str], bool] = {}
    files = (sorted((repo / "ouroboros").rglob("*.py")) + [repo / "server.py", repo / "launcher.py"]
             + sorted((repo / "supervisor").rglob("*.py")))
    for path in files:
        src = path.read_text(encoding="utf-8")
        lines = src.splitlines(keepends=True)
        for node in ast.walk(ast.parse(src)):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            seg = "".join(lines[node.lineno - 1:node.end_lineno])
            names_settings = ("settings_path" in seg.lower() or "settings.json" in seg
                              or "settings" in node.name.lower())
            if calls_function(node, "serialize_settings") or (
                    names_settings and _SETTINGS_WRITE_SHAPES.search(seg)):
                writers[(path.relative_to(repo).as_posix(), node.name)] = calls_function(
                    node, "prepare_settings_for_persist")
    return writers


def clean_extension_runtime_state() -> None:
    """Reset every extension_loader namespace to a pristine state.

    Superset of cleanup logic that previously lived (with minor variations)
    in ``test_skill_exec.py``, ``test_extensions_api.py`` and
    ``test_extension_loader.py``. Extra clears are inert when the namespace
    is already empty, so the superset is safe for every caller.
    """
    from ouroboros import extension_loader
    from ouroboros.extension_reconcile_queue import _adopted_generations

    _adopted_generations.clear()
    with extension_loader._lock:
        loaded_names = list(extension_loader._extensions.keys())
    for name in loaded_names:
        extension_loader.unload_extension(name)
    with extension_loader._lock:
        extension_loader._extension_modules.clear()
        extension_loader._load_failures.clear()
        extension_loader._unloading.clear()
        extension_loader._lifecycle_locks.clear()
        extension_loader._tools.clear()
        extension_loader._routes.clear()
        extension_loader._ws_handlers.clear()
        extension_loader._ui_tabs.clear()
        extension_loader._settings_sections.clear()
        extension_loader.set_ws_broadcaster(None)


def make_safe_mock_ctx(tmp_path, *, repo_dir=None):
    """Return a MagicMock ToolContext whose drive paths resolve to real dirs.

    Several observability paths append to ``ctx.drive_logs() / "events.jsonl"``.
    A bare MagicMock would stringify into a filename in the repo root.
    """
    ctx = MagicMock()
    ctx.repo_dir = repo_dir if repo_dir is not None else tmp_path
    ctx.drive_root = tmp_path
    logs = tmp_path / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    ctx.drive_logs.return_value = logs
    ctx.emit_progress_fn = lambda *a, **kw: None
    ctx.task_id = "test-task"
    return ctx


def configure_test_subagent(
    monkeypatch,
    *,
    subagent_id: str = "api-scout",
    kind: str = "api_model",
    target: str = "openai/gpt-5.6-sol",
    profile_id: str = "",
    effort: str = "high",
) -> str:
    """Install one explicit Available-subagent row for scheduling tests."""
    route = {"kind": kind, "target_id": target}
    if kind == "agent_session" and profile_id:
        route["credential_profile_id"] = profile_id
    monkeypatch.setenv("OUROBOROS_SUBAGENTS", json.dumps({
        "enabled": True,
        "items": [{
            "subagent_id": subagent_id,
            "name": "Test subagent",
            "recommended_use": "Production-shaped test actor.",
            "route": route,
            "effort": effort,
        }],
    }))
    return subagent_id


def reconcile_receipt(action=None, reason=None):
    """Shape of ``_reconcile_extension_payload``'s return value for a test fake.

    The real helper returns a receipt dict that also names the answering process
    and the worker-to-server marker outcome, so a fake returning the older
    2-tuple silently breaks the caller. Keep fakes going through here.
    """
    return {"action": action, "reason": reason, "process": "", "server_reconcile": ""}


def live_worker_pids(data_root):
    """The ledger's live worker identities, including across pool respawns."""
    from ouroboros.process_custody import _read_ledger_strict, _fingerprint_matches
    readable, entries = _read_ledger_strict(data_root)
    assert readable, "worker custody is unreadable"
    return {int(row["pid"]) for row in entries
            if str(row.get("purpose") or "").startswith("worker:") and _fingerprint_matches(row)}


def live_worker_slots(data_root):
    """``{slot id: pid}`` of the ledger's live workers (``purpose="worker:<wid>"``).

    A RUNNING row's ``worker_id`` names its slot, so this maps a task to the one
    process carrying it; the pool's other live workers (the conversation lane's
    ready spare among them) stay apart."""
    from ouroboros.process_custody import _fingerprint_matches, _read_ledger_strict

    readable, entries = _read_ledger_strict(data_root)
    assert readable, "worker custody is unreadable"
    slots = {}
    for row in entries:
        purpose = str(row.get("purpose") or "")
        slot = purpose.removeprefix("worker:")
        if purpose.startswith("worker:") and slot.isdigit() and _fingerprint_matches(row):
            slots[int(slot)] = int(row["pid"])
    return slots


def write_queue_document(path, payload):
    """Publish a fixture document and its matching liveness stamp; retain its date."""
    from ouroboros.utils import atomic_write_json
    payload = {**payload, "generation": "fixture-generation"}
    atomic_write_json(path, payload)
    atomic_write_json(path.parent / "queue.alive", {
        "generation": payload["generation"], "ts": payload.get("ts"), "heartbeats": {},
    })
    return payload


# Measuring a reviewer's window (`reviewer_context_window` / `scope_window` ->
# `capability_evidence.probe`) asks OpenRouter's live `/models` catalog through
# `LLMClient.openrouter_context_length(allow_fetch=True)`; a retrieving work
# order, the `## Review` block's cost hint and the retrieving brief all measure.
# The answer lands in these CLASS caches for the rest of the process, so a later
# unrelated send already strips a field the catalog lists as unsupported (the
# `test_llm_no_proxy` parameter-rejection retry then has nothing left to drop).
_PROVIDER_CATALOG_CLASS_STATE = (
    "_SUPPORTED_PARAMS_CACHE", "_SUPPORTED_PARAMS_FETCHED",
    "_CONTEXT_LENGTH_CACHE", "_CONTEXT_LENGTH_OBSERVED_AT", "_CAPABILITIES_FETCH_OK", "_CAPABILITIES_FAILED_AT",
)
_PROVIDER_CATALOG_PRISTINE = {
    "_SUPPORTED_PARAMS_CACHE": {}, "_SUPPORTED_PARAMS_FETCHED": False,
    "_CONTEXT_LENGTH_CACHE": {}, "_CONTEXT_LENGTH_OBSERVED_AT": "", "_CAPABILITIES_FETCH_OK": False,
    "_CAPABILITIES_FAILED_AT": "",
}


def _provider_catalog_snapshot(cls):
    import copy
    return {name: copy.copy(getattr(cls, name)) for name in _PROVIDER_CATALOG_CLASS_STATE}


def _restore_provider_catalog(cls, saved):
    for name, value in saved.items():
        current = getattr(cls, name)
        if isinstance(current, dict) and isinstance(value, dict):
            current.clear()
            current.update(value)  # the mixin's dict object itself, not a rebinding
        else:
            setattr(cls, name, value)


@contextmanager
def offline_provider_catalog(monkeypatch):
    """Body of conftest's ``provider_catalog_offline`` fixture, for a process that
    has no fixture injection. A spawned child must not import ``tests.conftest``:
    its import-time isolation would rebind the inherited HOME, data, settings,
    TMPDIR and pycache prefix after config modules already read them.
    """
    from ouroboros.llm import LLMClient

    saved = _provider_catalog_snapshot(LLMClient)
    monkeypatch.setattr(LLMClient, "_fetch_openrouter_capabilities", classmethod(lambda cls: None))
    try:
        yield saved
    finally:
        _restore_provider_catalog(LLMClient, saved)


def saved_settings(monkeypatch, tmp_path, **values):
    """Point the settings document at the test's own tree and save ``values`` there (merged into a document
    this helper already wrote at that path).

    Route keys (``route_choice.ROUTE_SETTING_KEYS``: model slots, local flags, accounts, provider keys)
    read the document as it is now, in a task or not, and an unauthored slot takes its proposal — so
    "no fallback chain" is a SAVED blank Fallbacks, never an absent environment variable, and a model
    the test needs is a saved slot (a saved slot beats the environment). ``tmp_path=None`` keeps the
    path a previous call of this helper bound. Returns the document path."""
    from ouroboros import config

    path = pathlib.Path(tmp_path) / "settings.json" if tmp_path is not None else pathlib.Path(config.SETTINGS_PATH)
    if tmp_path is not None:
        monkeypatch.setattr(config, "SETTINGS_PATH", path)
    document = {}
    if path.exists() and getattr(saved_settings, "_wrote", None) == str(path):
        try:
            document = json.loads(path.read_text(encoding="utf-8"))
        except ValueError:
            document = {}
    document = {**(document if isinstance(document, dict) else {}), **values}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")
    saved_settings._wrote = str(path)
    return path


def write_legacy_capability_rows(root, *, effort_ceilings=None, effort_floors=None, rejected_params=None):
    """Leave model-global rows in ``root``'s capability-evidence store in the shape releases before
    exact-route request-wire recovery learned them. The store still loads them; nothing reads them."""
    from ouroboros import capability_evidence as ce
    from ouroboros.utils import utc_now_iso

    observed_at = utc_now_iso()
    with ce._store_transaction(root):
        data = ce._load(root)
        for key, ceiling in (effort_ceilings or {}).items():
            data["effort_ceilings"][key] = {"ceiling": ceiling, "observed_at": observed_at,
                                            "reason": "provider_rejected", "prev": ""}
        for key, floor in (effort_floors or {}).items():
            data["effort_floors"][key] = {"floor": floor, "observed_at": observed_at,
                                          "reason": "provider_required", "prev": ""}
        for key, params in (rejected_params or {}).items():
            data["rejected_params"][key] = {"params": sorted(params), "observed_at": observed_at,
                                            "reason": "provider_rejected"}
        assert ce._save(root, data)


def current_python_env(env_root) -> None:
    """Leave what ``isolated_deps._ensure_python_env`` leaves for THIS interpreter, without venv or pip:
    a ``pyvenv.cfg`` naming the running base and an interpreter entry. Fakes of the package installer call
    it, so the live reader corroborates their record (``isolated_deps.python_env_binding``)."""
    import sys

    venv = pathlib.Path(env_root) / "python"
    python = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    python.parent.mkdir(parents=True, exist_ok=True)
    python.touch()
    base = os.path.dirname(os.path.abspath(getattr(sys, "_base_executable", "") or sys.executable))
    version = ".".join(map(str, sys.version_info[:3]))
    (venv / "pyvenv.cfg").write_text(f"home = {base}\nversion = {version}\n", encoding="utf-8")


def full_disk_at(monkeypatch, part):
    """ENOSPC exactly where the platform lock creates its ``.lock`` file (``O_CREAT|O_EXCL``) under ``part``."""
    import errno

    real = os.open

    def create(path, flags, *args, **kwargs):
        if part in str(path) and str(path).endswith(".lock") and flags & os.O_CREAT and flags & os.O_EXCL:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC), str(path))
        return real(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", create)


def run_absent_in(store_id):
    """Claudexor's run-detail 404 (``run-detail-route.ts``): it names the store it read in ``context.storeId``."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    error = ClaudexorUnavailable("http_404", "no such run", status_code=404)
    error.problem = {"error": "no such run", "context": {"storeId": store_id}}
    return error


def reset_request(root, body, *, path="/api/reset/v1", alive=True, restarts=None, with_callback=True):
    """A ``POST`` to the Reset endpoint as the gateway hands it over: its body, path and the app state it reads."""
    from types import SimpleNamespace

    async def payload():
        return body

    app_state = {
        "drive_root": root,
        "restart_consumer": SimpleNamespace(is_alive=lambda: alive),
        "reset_launch_protection": lambda _root: "local",
    }
    if with_callback:
        app_state["request_restart"] = lambda *, owner: restarts.append(owner) if restarts is not None else None
    return SimpleNamespace(method="POST", json=payload, url=SimpleNamespace(path=path),
                           app=SimpleNamespace(state=SimpleNamespace(**app_state)))


def call_reset(request):
    """The Reset endpoint's answer to ``request`` (``reset_request``)."""
    import asyncio

    from ouroboros.gateway import control

    return asyncio.run(control.api_reset(request))


def _finish_reset(drive):
    from supervisor import state_initialization as reset

    reset_id = reset.request_runtime_reset(drive, launch_protection=lambda: "local")
    assert reset.hand_off_runtime_reset(drive, []) == "reset_requested"
    reset.accept_runtime_reset(drive, boot_protection=lambda: "local")
    receipt = reset.reset_status(drive)
    assert receipt["status"] == "complete" and receipt["reset_id"] == reset_id
    return reset_id
