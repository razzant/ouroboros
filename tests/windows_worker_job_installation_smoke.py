#!/usr/bin/env python3
"""TEMPORARY #5361 qualification on disposable GitHub-hosted Windows; removed with .github/workflows/win5361.yml.

One case per process under scripts/safe_test.py. witness: observation primitives and negative controls. crash, panic,
retire, birth: a real pool worker W whose Git Bash (outside run_command) leaves a grandchild holding a byte lock; crash
also runs dce80002's permissive Job flags and the base tree, which pass only by showing the escape. install: launcher,
server and pinned engine through owner Stop, recycle, planned Restart, server crash, Quit and Panic. Signals go only to
exact handles proven after the open, own Popen objects or held Jobs; boundary reads take no wait; unknown never passes.
"""
from __future__ import annotations

import argparse
import contextlib
import ctypes
import errno
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

SMOKE = Path(__file__).resolve()
LIVE_DEFAULT_PORTS = frozenset({8765, 8766, 8767})
SYNC_QUERY, TERMINATE = 0x00101000, 0x0001  # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION; PROCESS_TERMINATE
WAIT_OBJECT_0, WAIT_TIMEOUT, WAIT_FAILED = 0, 0x102, 0xFFFFFFFF
KILL_ON_CLOSE, BREAKAWAY_OK, SILENT_BREAKAWAY = 0x2000, 0x800, 0x1000
NO_WINDOW, NEW_GROUP = 0x08000000, 0x00000200  # CREATE_NO_WINDOW alone: no new group, no breakaway
SAFE = re.compile(r"[A-Za-z0-9_.:-]{0,80}")
TERMINAL = ("completed", "failed", "cancelled", "rejected_duplicate")
DOORS = "ABRKQP"
FIXTURE_OPENINGS = {label: f"[WJ-{label}] Windows worker Job smoke: follow the scripted steps, then finish."
                    for label in DOORS}
QUIET = {"stdin": subprocess.DEVNULL, "stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
IN_JOB, LOCK_STATE = {True: "in", False: "out"}, {True: "free", False: "held"}  # .get(value, "unknown")
_KEEP: list = []  # inside W: what its fixture started and must keep referenced (Popen, Playwright)
# Git Bash backgrounds the fixture and exits at once, as an MCP server's or raw Git's shell leaves its children.
_BASH = '"$1" -I -B "$2" --fixture lock "$3" "$4" </dev/null >/dev/null 2>&1 & exit 0'
_TRACKED_BASH = '"$1" -I -B "$2" --fixture bash-child "$3" </dev/null >/dev/null 2>&1 &'
if sys.platform == "win32":  # this smoke's own kernel32 prototypes; the product's ctypes objects stay untouched
    from ctypes import wintypes as W
    K32 = ctypes.WinDLL("kernel32", use_last_error=True)
    K32.OpenProcess.argtypes, K32.OpenProcess.restype = (W.DWORD, W.BOOL, W.DWORD), W.HANDLE
    K32.GetProcessTimes.argtypes = (W.HANDLE,) + (ctypes.POINTER(W.FILETIME),) * 4
    K32.WaitForSingleObject.argtypes, K32.WaitForSingleObject.restype = (W.HANDLE, W.DWORD), W.DWORD
    K32.TerminateProcess.argtypes, K32.CloseHandle.argtypes = (W.HANDLE, W.UINT), (W.HANDLE,)
    K32.IsProcessInJob.argtypes = (W.HANDLE, W.HANDLE, ctypes.POINTER(W.BOOL))
    K32.QueryInformationJobObject.argtypes = (W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD, ctypes.c_void_p)
    K32.SetInformationJobObject.argtypes = (W.HANDLE, ctypes.c_int, ctypes.c_void_p, W.DWORD)
_WATCH = r'''
launcher._headless = True
# Use the shipped CPython executable directly with the prepared dependency-only venv view.
# A Windows venv redirector's process is not the server to kill in the crash case.
launcher.EMBEDDED_PYTHON = sys._base_executable
os.environ["__PYVENV_LAUNCHER__"] = sys.executable
_wj = __import__("runpy").run_path(os.environ["WJ_SMOKE"], run_name="wj_watch")
_wj_watch = _wj["_watch_launcher"](launcher, root)
if os.environ.pop("WJ_PROBE_K_SUCCESSOR", "") == "1":
    _wj["_arm_k_successor"](launcher, root)
'''
_COMMANDS = '''    elif line.startswith("watch "):
        _wj_watch(json.loads(line[6:]))
    elif line.strip() == "seams":
        _wj["_write_json"](root / "wj-seams.json", dict(calls))
'''

def refusal():  # why this host may not run the smoke ('' when it may), decided before selected code is imported
    if sys.platform != "win32":
        return "not_windows"
    if os.environ.get("GITHUB_ACTIONS") != "true" or os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted":
        return "not_disposable: Panic and the controls run only on a GitHub-hosted runner"
    if (os.environ.get("GITHUB_REPOSITORY") != "razzant/ouroboros"
            or not os.environ.get("GITHUB_REF", "").startswith("refs/heads/qualification/win5361-")):
        return "not_qualification_branch"
    contained = any(key.startswith("OURO_PROC_CONTAINER_") for key in os.environ)
    if not (contained and os.environ.get("OUROBOROS_TEST_TEMP_ROOT")):
        return "not_contained: start the smoke under scripts/safe_test.py"
    if not (sys.flags.isolated and sys.flags.dont_write_bytecode):
        return "expected_isolated_python_without_bytecode"
    # Membership here is additional OS evidence, not a claim about which outer Job owns the process.
    member = W.BOOL()
    K32.GetCurrentProcess.restype = W.HANDLE
    if not K32.IsProcessInJob(K32.GetCurrentProcess(), None, ctypes.byref(member)) or not member.value:
        return "outer_job_unproven"
    return ""

def _stock_ports_free():  # a bind probe never connects to a preexisting application
    for port in LIVE_DEFAULT_PORTS:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                return False
    return True

def _created(handle):  # a process's creation time (FILETIME as an int) through a handle; None when unreadable
    times = [W.FILETIME() for _ in range(4)]
    if handle and K32.GetProcessTimes(handle, *map(ctypes.byref, times)):
        return (times[0].dwHighDateTime << 32) | times[0].dwLowDateTime

def _created_pid(pid):
    handle = K32.OpenProcess(0x1000, False, int(pid))
    created = _created(handle)
    if handle:
        K32.CloseHandle(handle)
    return created

def _row_birth(row):
    fingerprint = row.get("fingerprint") or {}
    match = re.fullmatch(r"win-filetime:([0-9]+)", str(fingerprint.get("start_time_boot")
                                                    or fingerprint.get("start_time") or ""))
    return int(match[1]) if match else None


class Held:  # exact birth for known fixtures; Job enumeration alone is observation-only and rechecks membership
    def __init__(self, role, pid, created, *, terminate=False, from_job=None):
        self.role, self.pid, self.created, self.handle, self.error = role, int(pid or 0), None, None, "no_birth"
        self.can_terminate = terminate and from_job is None
        if (created is None and from_job is None) or self.pid <= 4 or self.pid == os.getpid():
            return
        handle = K32.OpenProcess(SYNC_QUERY | (TERMINATE if self.can_terminate else 0), False, self.pid)
        open_error = ctypes.get_last_error() if not handle else 0
        actual = _created(handle)
        if actual is None or (created is not None and actual != int(created)):
            self.error = (f"open_failed_{open_error}" if not handle
                          else "birth_unreadable" if actual is None else "birth_mismatch")
            if handle:
                K32.CloseHandle(handle)
            return
        self.handle, self.created, self.error = handle, actual, ""
        if from_job is not None and _in_job(self, from_job) is not True:
            self.fail("job_membership_unproven")
    def fail(self, error):
        self.close()
        self.error = error
    def _wait(self, milliseconds):
        return K32.WaitForSingleObject(self.handle, int(milliseconds))
    def state(self, milliseconds=0):  # one wait bounded by ``milliseconds`` (0: a read with no wait)
        code = None if self.handle is None else self._wait(milliseconds)
        return "ended" if code == WAIT_OBJECT_0 else "alive" if code == WAIT_TIMEOUT else "unknown"
    def terminate(self):
        if self.can_terminate and self.state() == "alive":
            return bool(K32.TerminateProcess(self.handle, 1))
    def close(self):
        if self.handle is not None:
            K32.CloseHandle(self.handle)
            self.handle = None

def _in_job(held, job=None):  # the held process's membership of ``job`` (None: of any Job); None when unreadable
    member = W.BOOL()
    if held.handle is not None and K32.IsProcessInJob(held.handle, job, ctypes.byref(member)):
        return bool(member.value)

class _Limits(ctypes.Structure):  # JOBOBJECT_EXTENDED_LIMIT_INFORMATION (x64: 144 bytes); only LimitFlags is used
    _fields_ = [("times", ctypes.c_int64 * 2), ("LimitFlags", ctypes.c_uint32), ("rest", ctypes.c_uint32 * 31)]

def _job_flags(job, new_flags=None):  # W's Job limit flags, set first when given (the permissive control)
    info = _Limits()
    if not K32.QueryInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info), None):
        return None
    if new_flags is None:
        return int(info.LimitFlags)
    info.LimitFlags = new_flags
    return _job_flags(job) if K32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)) else None

def _lock_free(path):  # True when this process can take the raw grandchild's byte; None when the probe failed
    import msvcrt
    with contextlib.suppress(OSError), open(path, "r+b") as stream:
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            return False if exc.errno in (errno.EACCES, errno.EAGAIN) else None
        msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        return True

def _where(exc):
    return [f"{Path(frame.filename).name}:{frame.lineno}" for frame in traceback.extract_tb(exc.__traceback__)[-4:]]

def _wait(predicate, seconds, interval=0.5):  # the predicate's first true value, or its last value at the deadline
    deadline = time.monotonic() + seconds
    while not (value := predicate()) and time.monotonic() < deadline:
        time.sleep(interval)
    return value

def _read_json(path):  # None while a file is missing or mid-write
    with contextlib.suppress(OSError, ValueError):
        return json.loads(Path(path).read_text(encoding="utf-8"))

def _write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value), encoding="utf-8")
    os.replace(tmp, path)

def _states(helds):
    return {held.role: held.state() for held in helds}

def _watch_launcher(launcher, root):
    """Borrow L only while its publication lock is held; wait on independent process handles thereafter."""
    watched, retire = {}, launcher._quit.retire

    def arm(request):
        label, generation, specs = request
        held = [Held(*spec[:3]) for spec in specs]
        with launcher._agent_lock:
            job, proc = launcher._agent_job, launcher._agent_proc
            same_generation = (proc is not None and [proc.pid, _created(int(proc._handle))] == generation)
            matched = (job is not None and same_generation and all(
                one.state() == "alive" and _in_job(one, job) is spec[3] for one, spec in zip(held, specs)))
            for previous in watched.pop("held", ()):
                previous.close()
            watched.update(label=label, job=job if matched else None, held=held)
        _write_json(root / f"wj-watch-{label}.json", {"matched": matched, "count": len(held)})

    def retire_measured(job, **options):
        result = retire(job, **options)
        if not options.get("panic") and job is not None and job is watched.get("job"):
            # This is the instant after the *inner* QuitEngineStop.retire, before _retire_agent's record cleanup.
            # Panic does not observe, wait, persist, or enter this arm. A lost ordinary note stays a red check.
            held, label = watched["held"], watched["label"]
            states = _states(held)
            watched.clear()
            for one in held:
                one.close()
            with contextlib.suppress(OSError):
                _write_json(root / f"wj-retired-{label}.json", states)
        return result

    launcher._quit.retire = retire_measured
    return arm


_FENCE_BOOTSTRAP = r'''
import os, runpy, sys
from pathlib import Path
root, script, server = map(Path, (os.environ.pop(key) for key in ("WJ_FENCE_ROOT", "WJ_SMOKE", "WJ_FENCE_SERVER")))
sys.path[:] = [path for path in sys.path if Path(path).resolve() != Path(__file__).resolve().parent]
os.environ["PYTHONPATH"] = str(server.parent)
if Path(sys.argv[0]).resolve() == server:
    runpy.run_path(str(script), run_name="wj_fence")["_serve_k_fence"](root)
'''


def _arm_k_successor(launcher, root):
    """Start the real successor, adding only a private one-shot test probe. No source/argv or Job changes."""
    hidden, server = launcher._hidden_popen, (launcher.REPO_DIR / "server.py").resolve()
    probe = root / "wj-fence-probe"
    probe.mkdir()
    (probe / "sitecustomize.py").write_text(_FENCE_BOOTSTRAP, encoding="utf-8")
    armed = False

    def launch(argv, **kwargs):
        nonlocal armed
        if (not armed and isinstance(argv, list) and len(argv) == 2 and Path(argv[1]) == server
                and (root / "wj-retired-K.json").is_file()):
            armed = True
            env = kwargs["env"]
            kwargs["env"] = {**env, "PYTHONPATH": os.pathsep.join((str(probe), env["PYTHONPATH"])),
                             "WJ_FENCE_ROOT": str(root), "WJ_FENCE_SERVER": str(server)}
        return hidden(argv, **kwargs)

    launcher._hidden_popen = launch


def _kept_ledger(data, launch=None, *, task=None):
    from ouroboros.launch_custody import read_custody, windows_kept_row
    from ouroboros.process_custody import custody_record_id

    custody = read_custody(data, every_drive=True)
    require(custody.readable and not custody.blind, "K_custody_unreadable")
    rows = [row for row in custody.rows if windows_kept_row(row) and (
        custody_record_id(row) == launch if launch is not None else
        row.get("owner_task") == task and row.get("purpose") == "service:wj-kept-k")]
    require(len(rows) <= 1 and not any(id(row) in custody.unknown for row in rows), "K_custody_ambiguous")
    if task is not None:  # before the crash, prove the consumer's actual ledger row and its ownership copy
        require(len(rows) == 1 and id(rows[0]) in custody.copies, "K_writer_ownership_unproven")
    return next(iter(rows), None)


def _serve_k_fence(root):
    """Run inside the exact successor, with its real pool and inherited launch-retirement facts, on a private file."""
    def observe():
        identity = [os.getpid(), _created_pid(os.getpid())]
        request = _wait(lambda: _read_json(root / "wj-fence-request.json"), 720, 0.2)
        if (not isinstance(request, dict) or request.get("successor") != identity or identity[1] is None
                or not re.fullmatch(r"launch-[0-9a-f]{32}", str(request.get("launch") or ""))):
            return  # no effect on an absent request, unproven birth or another process
        reply = {"successor": identity, "launch": request["launch"]}
        try:
            from ouroboros.config import DATA_DIR
            from ouroboros.gateway import control
            from supervisor.git_ops import DRIVE_ROOT, REPO_DIR

            data = Path(DATA_DIR).resolve()
            require(data == Path(DRIVE_ROOT).resolve() == Path(request["data"]).resolve()
                    and data.is_relative_to(root) and Path(REPO_DIR).resolve() == root / "install" / "repo",
                    "K_fence_wrong_installation")
            reply["before"] = _kept_ledger(data, launch=request["launch"])
            # Production Update's admission/fence path, ending before history retirement, fetch or checkout writes.
            reply["blockers"] = control._quiesce_repo_writers("smart")
            reply["after"] = _kept_ledger(data, launch=request["launch"])
            if reply["blockers"] == []:
                control._respawn_workers_after_failed_update("managed_update:smart")  # Q still needs the pool
        except Exception:  # a gap in this single probe is red, never retried
            reply["error"] = traceback.format_exc()
        _write_json(root / "wj-fence-reply.json", reply)

    threading.Thread(target=observe, name="wj-fence-observer", daemon=True).start()


class Failed(Exception):
    def __init__(self, code, **facts):
        super().__init__(code)
        self.code, self.facts = code, facts

def require(ok, code, **facts):
    if not ok:
        raise Failed(code, **facts)

class Run:  # one case's facts: PASSED needs every check; summary.json keeps only code words, booleans and counts
    def __init__(self, out, case, variant):
        self.out, self.case, self.variant, self.stage, self.root = out, case, variant, "start", None
        self.checks, self.observed, self.counts, self.private, self.held, self.cleanups = {}, {}, {}, {}, [], []
        self.task_submit_failure = None
    def check(self, name, ok, **facts):
        self.checks[name] = bool(ok)
        self.private.update({name: facts} if facts else {})
        require(ok, name, **facts)
    def hold(self, role, pid, created, **access):
        self.held.append(Held(role, pid, created, **access))
        return self.held[-1]
    def cleanup(self, complete):
        if "cleanup_confirmed" in self.checks:
            return
        clean = complete  # an interrupted scenario can leave a birth this observer never opened
        for callback in reversed(self.cleanups):
            try:
                clean = (callback() is True) and clean
            except Exception as exc:
                self.private.setdefault("cleanup_errors", []).append([type(exc).__name__, _where(exc)])
                clean = False
        self.counts["alive_at_cleanup"] = sum(one.state() == "alive" for one in self.held)
        for one in self.held:
            one.terminate()
        deadline = time.monotonic() + 10
        for one in self.held:
            clean = (one.state(max(0, deadline - time.monotonic()) * 1000) == "ended") and clean
            one.close()
        self.checks["cleanup_confirmed"] = clean
    def note(self, stage):
        self.stage = stage
        print(f"STAGE {stage}", flush=True)
        self.publish("INCOMPLETE")
    def publish(self, verdict, reason="", error_at=()):
        def word(value):
            return value if isinstance(value, str) and SAFE.fullmatch(value) else "withheld"
        public = {"case": self.case, "variant": self.variant, "verdict": verdict, "reason": word(reason),
                  "stage": word(self.stage), "python": ".".join(map(str, sys.version_info[:3])),
                  "checks": {word(k): v for k, v in self.checks.items()},
                  "observed": {word(k): word(v) for k, v in self.observed.items()},
                  "counts": {word(k): int(v) for k, v in self.counts.items() if isinstance(v, int)},
                  "error_at": [word(where) for where in error_at][:8]}
        if self.task_submit_failure is not None:
            public["task_submit_failure"] = self.task_submit_failure
        (self.out / "summary.json.tmp").write_text(json.dumps(public, indent=1), encoding="utf-8")
        os.replace(self.out / "summary.json.tmp", self.out / "summary.json")

def _fixture(role, out, lock=None):  # a fixture tree's process (base interpreter, -I): pid, parent and birth first
    facts = {"pid": os.getpid(), "ppid": os.getppid(), "created": _created_pid(os.getpid())}
    if role in ("root", "hold"):  # the worker's identity: the parent's birth, read while it is the parent
        facts["parent_created"] = _created_pid(os.getppid())
    if lock:  # the raw grandchild holds the byte lock before it reports
        import msvcrt
        held = open(lock, "r+b")
        msvcrt.locking(held.fileno(), msvcrt.LK_NBLCK, 1)
    record = Path(out) if lock else Path(out) / f"{role}.json"
    _write_json(record, facts)
    if role in ("root", "child"):
        subprocess.Popen([sys.executable, "-I", "-B", str(SMOKE), "--fixture", "child" if role == "root" else "grandchild",
                          out], creationflags=NO_WINDOW, **QUIET)
    if role == "root":  # the command returns once both leftovers reported; they keep running after it
        reported = [Path(out) / f"{name}.json" for name in ("child", "grandchild")]
        return 0 if _wait(lambda: all(map(Path.is_file, reported)), 120, 0.1) else 3
    if role == "wrapper":
        subprocess.Popen([sys.executable, "-I", "-B", str(SMOKE), "--fixture", "wrapper-child", out],
                         creationflags=NO_WINDOW, **QUIET)
        if not _wait((Path(out) / "wrapper-child.json").is_file, 60, 0.1):
            return 3
    if role in ("kept", "wrapper"):
        print("READY", flush=True)
    if role == "wrapper":
        return 0 if _wait((Path(out) / "exit-wrapper").is_file, 900, 0.1) else 3
    time.sleep(900 if lock else 3600)
    return 0

def _raw_launch(spec):  # in W (top level: its spawn child resolves it here), outside run_command and contained_popen
    lock, report = Path(spec["lock"]), Path(spec["report"])
    lock.write_bytes(b"1")
    bash = subprocess.Popen([spec["bash"], "--noprofile", "--norc", "-c", _BASH, "wj5361",
                             Path(sys._base_executable).as_posix(), spec["smoke"], report.as_posix(), lock.as_posix()],
                            creationflags=NO_WINDOW, **QUIET)
    _KEEP.append(bash)  # its handle keeps the process object for the parent's exact open
    reported = _wait(report.is_file, 90, 0.1)
    return {"bash": [bash.pid, _created(int(bash._handle))], "grandchild": _read_json(report) if reported else None,
            "error": "" if reported else "grandchild_not_reported"}

def _chromium():  # in W: real Playwright Chromium, sandbox on and the product's arguments; processes as CDP names them
    from playwright.sync_api import sync_playwright
    from ouroboros import chromium_runtime
    from ouroboros.tools.browser import CHROMIUM_LAUNCH_ARGS
    executable = chromium_runtime.installed_executable(os.environ["PLAYWRIGHT_BROWSERS_PATH"],
                                                      chromium_runtime.host_pin())
    require(executable is not None, "pinned_chromium_not_prepared")
    playwright = sync_playwright().start()
    _KEEP.append(playwright)
    browser = playwright.chromium.launch(headless=True, chromium_sandbox=True, executable_path=str(executable),
                                        args=list(CHROMIUM_LAUNCH_ARGS))
    page = browser.new_page()
    _KEEP.extend((playwright, browser, page))
    page.set_content("<p>win5361</p>")
    rows = browser.new_browser_cdp_session().send("SystemInfo.getProcessInfo").get("processInfo", [])
    return {"evaluate": page.evaluate("1 + 1"), "pin_matches": browser.version == chromium_runtime.CHROMIUM_VERSION,
            "processes": [
        [str(row.get("type", ""))[:16], int(row["id"]), _created_pid(int(row["id"]))] for row in rows]}

def _memory_job(task, drive, out_q, in_q):
    from ouroboros import memory_view, memory_view_job as job
    published = job._published

    def observe(proc):  # real child; keep it at its input pipe until the parent opens the exact birth
        published(proc)
        out_q.put(("wj_memory", [proc.pid, _created(int(proc._handle))]))
        require(in_q.get(timeout=60) == "observed", "memory_observer_missing")

    job._published = observe
    try:
        view = job.held_view(drive, task, memory_view.view_spec_for_task(task, drive))
        return "captured_here" not in vars(view).get("_job", {"captured_here": True}) and not job._jobs
    finally:
        job._published = published


def _fixture_task(_runner, task, *, out_q, drive_root, **options):
    result = {"kept": None, "chromium": None, "error": ""}
    try:
        if task.get("kept"):
            from ouroboros import safety
            from ouroboros.tools import services
            from ouroboros.tools.registry import ToolContext
            safety.check_safety = lambda *_args, **_kw: (True, "")
            fixture = Path(task["workspace_root"])
            ctx = ToolContext(repo_dir=Path(options["repo_dir"]), drive_root=Path(drive_root), task_id=task["id"],
                              workspace_root=fixture, workspace_mode=task["workspace_mode"], task_lifecycle_bound=True)
            for name in ("kept", "wrapper") if task.get("two_kept") else ("kept",):
                raw = services._start_service(ctx, name=f"wj-{name}", keep_alive=True, cwd=str(fixture),
                    cmd=[sys._base_executable, "-I", "-B", "-u", str(SMOKE), "--fixture", name, str(fixture)],
                    readiness={"log_contains": "READY", "timeout_sec": 60})
                started = {} if raw.startswith("⚠️") else json.loads(raw)
                require(started.get("ready"), "kept_start_refused", detail=raw)
                require(started.get("cwd_root") == "active_workspace"
                        and Path(started.get("cwd") or "").resolve() == fixture, "kept_workspace_mismatch")
                report = _read_json(fixture / f"{name}.json") or {}
                require(report.get("pid") == started.get("pid") and report.get("created")
                        and started.get("launch_id"), "kept_report_mismatch")
                result[name] = {**report, "launch": started["launch_id"]}
            result["workspace_bound"] = True
        if task.get("chromium"):
            result["chromium"] = _chromium()
    except Exception as exc:  # noqa: BLE001 - reported to the parent as code words
        result["error"] = exc.code if isinstance(exc, Failed) else f"{type(exc).__name__}@{'|'.join(_where(exc))}"
        result["detail"] = exc.facts if isinstance(exc, Failed) else traceback.format_exc()
    out_q.put(("wj_task", result))

def _worker_fixture(*args, **kwargs):  # W's worker_main: after "go" its raw case; then idle or the real worker_main
    in_q, out_q, drive = args[1], args[2], Path(args[4])
    try:
        spec = json.loads((drive / "wj-spec.json").read_text(encoding="utf-8"))
        go = in_q.get(timeout=120) == "go"  # a control sets W's Job before it
        out_q.put(("wj_raw", _raw_launch(spec) if go and spec["raw"] else {"error": "" if go else "no_go"}))
    except Exception as exc:  # noqa: BLE001
        out_q.put(("wj_raw", {"error": f"{type(exc).__name__}@{'|'.join(_where(exc))}"}))
        return
    if not spec["task"]:
        in_q.get()  # a control W stays until its parent ends it
        return
    from ouroboros import agent, extension_loader
    from supervisor import worker_process
    agent.make_agent = lambda **_: SimpleNamespace()
    extension_loader.reload_all = lambda *_args, **_kw: None

    def work(runner, row, **options):
        if row.get("chromium"):
            out_q.put(("wj_memory_done", _memory_job(row, drive, out_q, in_q)))
        _fixture_task(runner, row, **options)

    worker_process.run_worker_task = work
    worker_process._log_worker_crash = lambda _wid, _drive, phase, error, _trace: out_q.put(
        ("wj_error", str(phase)[:40], type(error).__name__))
    worker_process.worker_main(*args, **kwargs)

def _pool_world(run, args, *, raw, task, before_go=lambda world: None):  # a real pool worker W; raw case by birth
    import multiprocessing as mp
    from ouroboros.config import DATA_DIR
    from supervisor import worker_process, workers
    drive = Path(DATA_DIR)
    spec = {"raw": raw, "task": task, "bash": args.git_bash.as_posix(), "smoke": SMOKE.as_posix(),
            "lock": (drive / "raw.lock").as_posix(), "report": (drive / "grandchild.json").as_posix()}
    (drive / "wj-spec.json").write_text(json.dumps(spec), encoding="utf-8")
    worker_process.worker_main, workers.DRIVE_ROOT = _worker_fixture, drive
    ctx = mp.get_context("spawn")
    world = SimpleNamespace(incoming=ctx.Queue(), outgoing=ctx.Queue(), drive=drive, spec=spec, proc=None, job=None)
    run.cleanups.append(lambda: _end_world(run, world))
    world.proc = worker_process.spawn_worker_process(ctx, 0, world.incoming, world.outgoing, args.repo, drive)
    world.job = vars(world.proc).get("_ouroboros_worker_job")
    world.root = run.hold("worker", world.proc.pid, _created(int(world.proc.sentinel)))
    run.check("worker_root_held", not world.root.error)
    before_go(world)
    world.incoming.put("go")
    found = _receive(world, "wj_raw", 150)
    run.check("fixture_started", not found.get("error"), error=found.get("error"))
    if raw:
        reported = found.get("grandchild") or {}
        world.bash = run.hold("bash", *found["bash"])
        world.grandchild = run.hold("grandchild", reported.get("pid"), reported.get("created"), terminate=True)
        run.check("raw_identities_proven", not world.bash.error and not world.grandchild.error)
        run.check("raw_grandchild_in_outer_job", _in_job(world.grandchild) is True)
        run.check("lock_held_before_action", _lock_free(spec["lock"]) is False)
        in_worker = _in_job(world.grandchild, world.job._handle) if world.job else None
        run.observed.update(grandchild_in_some_job=IN_JOB.get(_in_job(world.grandchild), "unknown"),
                            grandchild_in_worker_job=IN_JOB.get(in_worker, "unknown"))
    return world

def _end_world(run, world):  # W's Job via its holder, the kept-services Job, then W's own Process; never a PID
    from supervisor import worker_process
    # Panic never takes a new product exit census. Only the independent witness can satisfy this case;
    # any fallback cleanup of a fixture root below must not turn an unconfirmed Panic green.
    panicked = hasattr(world, "panic_exit_confirmed")
    clean = not panicked or world.panic_exit_confirmed
    for job in filter(None, (world.job, _kept_job())):
        if panicked and job is world.job:
            continue
        if not job.settled:
            job.request()
            clean = job.settle(5) and clean
    if world.proc is not None:
        if not (getattr(world, "root", None) and world.root.state() == "ended"):
            if world.proc.exitcode is None:
                world.proc.kill()  # its own multiprocessing handle, never a newly opened PID
            world.proc.join(5)
            clean = (world.proc.exitcode is not None) and clean
        worker_process.close_worker_stop_channel(world.proc)
    for channel in (world.incoming, world.outgoing):
        channel.close()
        channel.cancel_join_thread()
    return clean

def _kept_job():  # None in the base tree, which has no kept-services Job
    with contextlib.suppress(ImportError):
        from ouroboros.platform_process_target import kept_job
        return kept_job(create=False)

def _receive(world, kind, seconds):  # W's next message of ``kind``; its fixture's crash report fails at once
    from queue import Empty
    deadline = time.monotonic() + seconds
    with contextlib.suppress(Empty):
        while time.monotonic() < deadline:
            item = world.outgoing.get(timeout=max(0.1, deadline - time.monotonic()))
            if isinstance(item, tuple) and item[:1] == ("wj_error",):
                raise Failed("fixture_task_crashed", phase=item[1:])
            if isinstance(item, tuple) and item[:1] == (kind,):
                return item[1]
    raise Failed(f"no_{kind}", exitcode=world.proc.exitcode)

def _task(run, world, *, birth=False, **task):  # the fixture task as the pool's assignment of W, checked by its server
    from ouroboros.task_results import write_task_result
    from supervisor import queue, workers
    tid = "5361000000000001"
    row = {"type": "task", "id": tid, "root_task_id": tid, "drive_root": str(world.drive), "chat_id": 0,
           "_phase_generation": "g1", **task}
    if task.get("kept"):
        # An ordinary external workspace, a sibling of both the drive and the checkout inside safe_test scratch.
        world.service_workspace = (run.root / "wj-services").resolve()
        world.service_workspace.mkdir()
        row.update(workspace_root=str(world.service_workspace), workspace_mode="external")
    write_task_result(world.drive, tid, "running", root_task_id=tid)
    queue.RUNNING = workers.RUNNING = {tid: {"worker_id": 0, "phase_generation": "g1", "task": row}}
    workers.WORKERS = {0: workers.Worker(wid=0, proc=world.proc, in_q=world.incoming, busy_task_id=tid)}
    world.incoming.put(row)
    if birth:  # W dies inside the kept birth: no answer comes
        return None, None
    if task.get("chromium"):
        memory = run.hold("memory", *_receive(world, "wj_memory", 180), terminate=True)
        run.check("memory_view_child_in_worker_job", _in_job(memory, world.job._handle) is True
                  and memory.state() == "alive")
        world.incoming.put("observed")
        run.check("memory_view_child_exited", _receive(world, "wj_memory_done", 180) is True
                  and memory.state() == "ended")
    result = _receive(world, "wj_task", 300)
    run.check("fixture_task_ran", not result.get("error"), result=result)
    run.check("kept_service_workspace_bound", result.get("workspace_bound") is True)
    def reported(name, facts):
        return run.hold(name, facts["pid"], facts["created"], terminate=True)

    kept, job = reported("kept", result["kept"]), _kept_job()
    run.check("kept_in_kept_job_not_worker_job", not kept.error and job is not None
              and _in_job(kept, job._handle) is True and _in_job(kept, world.job._handle) is False)
    if task.get("two_kept"):
        from ouroboros.platform_process_target import held_launch
        facts = result["wrapper"]
        world.wrapper = reported("kept_wrapper", facts)
        child = _read_json(world.service_workspace / "wrapper-child.json")
        world.wrapped = reported("kept_wrapped", child)
        world.wrapped_launch = facts["launch"]
        launch = held_launch(world.wrapped_launch)
        run.check("wrapper_and_child_share_exact_launch_and_generation_jobs", launch is not None and
                  child["ppid"] == world.wrapper.pid and world.wrapper.pid == launch.pid and all(
                      _in_job(one, launch._ouroboros_job) is True and _in_job(one, job._handle) is True
                      and _in_job(one, world.job._handle) is False and one.state() == "alive"
                      for one in (world.wrapper, world.wrapped))
                  and _in_job(kept, launch._ouroboros_job) is False)
    return kept, result.get("chromium")

def _members(run, world):  # every process W's exact Job lists now, its membership re-read after the exact open
    class Ids(ctypes.Structure):  # JOBOBJECT_BASIC_PROCESS_ID_LIST
        _fields_ = [("assigned", ctypes.c_uint32), ("listed", ctypes.c_uint32), ("ids", ctypes.c_size_t * 512)]
    info = Ids()
    read = K32.QueryInformationJobObject(world.job._handle, 3, ctypes.byref(info), ctypes.sizeof(info), None)
    pids = [int(info.ids[i]) for i in range(info.listed)] if read and info.listed == info.assigned else []
    run.check("worker_job_listed", world.proc.pid in pids)
    known = {one.pid: one for one in run.held if one.state() == "alive"}
    held = [known.get(pid) or run.hold(f"member_{index}", pid, None, from_job=world.job._handle)
            for index, pid in enumerate(sorted(set(pids) - {world.proc.pid}))]
    unproven = sum(bool(member.error) for member in held)
    run.counts.update(worker_job_members=len(held), members_unproven=unproven)
    run.check("worker_job_members_proven", not unproven and all(_in_job(one, world.job._handle) is True for one in held))
    return held

def _release(run, world, everything, call, hook):  # the real recovery or retirement, replayed until ``hook`` ran
    pending = ()  # as the health loop retries it; the hook (the slot's release point) reads with no wait
    with contextlib.suppress(ImportError):
        from supervisor.task_reaper import TerminalFileRecoveryPending as pending
    released, deadline = [], time.monotonic() + 30
    setattr(*hook, lambda *_args, **_kw: released.append({"states": _states(everything), "lock_free": _lock_free(
        world.spec["lock"]), "settled": world.job.settled if world.job is not None else None}))
    while not released and time.monotonic() < deadline:
        try:
            call()
        except pending:
            time.sleep(0.05)
    run.check("release_reached", len(released) == 1, calls=len(released))
    states = released[0]["states"]
    run.observed.update({f"release_{role}": states[role] for role in ("grandchild", "bash", "kept") if role in states},
                        lock_at_release=LOCK_STATE.get(released[0]["lock_free"], "unknown"))
    run.counts["release_not_ended"] = sum(state != "ended" for role, state in states.items() if not role.startswith("kept"))
    return released[0]

def _judge_kept(run, world, seen, kept):  # at slot release, before the separate generation stop
    from ouroboros.platform_process_target import stop_kept_job
    if seen["lock_free"] is not True:  # a diagnosis only: whether the lock came free shortly after the release
        run.observed["lock_after_5s"] = LOCK_STATE.get(_wait(lambda: _lock_free(world.spec["lock"]), 5, 0.1), "unknown")
    run.check("everything_of_worker_ended_at_release", run.counts["release_not_ended"] == 0, states=seen["states"])
    run.check("lock_free_at_release", seen["lock_free"] is True)
    run.check("kept_alive_at_release", seen["states"].get("kept") == "alive" and seen["settled"] is True and all(
        state == "alive" for name, state in seen["states"].items() if name.startswith("kept")))
    if hasattr(world, "wrapped_launch"):
        from ouroboros.launch_custody import stop_kept_service
        (world.service_workspace / "exit-wrapper").touch(exist_ok=False)
        run.check("wrapper_exits_before_one_kept_stop", world.wrapper.state(15000) == "ended"
                  and world.wrapped.state() == kept.state() == "alive")
        outcome = stop_kept_service(world.drive, world.wrapped_launch, actor="owner:fixture", reason="win5361")
        one, other = world.wrapped.state(), kept.state()  # native handles NOW, not the service stop's claim
        run.check("single_kept_stop_spares_other_after_wrapper_exit", outcome.get("outcome") == "stopped"
                  and outcome.get("launch_id") == world.wrapped_launch and one == "ended" and other == "alive",
                  stop=outcome, stopped=one, kept=other)
    run.check("generation_stop_ends_kept", stop_kept_job(time.monotonic() + 10) is None and kept.state() == "ended")

def case_crash(run, args):
    from supervisor import queue, worker_health, workers
    production = run.variant == "production"
    def before_go(world):  # W's Job as the variant has it, before bash starts
        if run.variant == "base":
            return run.check("base_worker_has_no_job", world.job is None)
        run.check("worker_has_own_job", world.job is not None and world.job._handle is not None)
        flags = run.counts["job_flags"] = _job_flags(world.job._handle) or 0
        if production:
            return run.check("worker_job_kills_on_close_refuses_breakaway", bool(flags & KILL_ON_CLOSE)
                             and not flags & (BREAKAWAY_OK | SILENT_BREAKAWAY))
        run.counts["permissive_flags"] = _job_flags(world.job._handle, KILL_ON_CLOSE | BREAKAWAY_OK) or 0
        run.check("permissive_flags_set", run.counts["permissive_flags"] == KILL_ON_CLOSE | BREAKAWAY_OK)
    world = _pool_world(run, args, raw=True, task=production, before_go=before_go)
    alive, members, kept = [world.grandchild], [], None
    if production:
        run.check("grandchild_in_worker_job", run.observed["grandchild_in_worker_job"] == "in")
        run.note("task")
        kept, chromium = _task(run, world, kept=True, chromium=True)
        kinds = {kind for kind, _, _ in chromium["processes"]}
        run.check("chromium_works_with_sandbox", chromium["pin_matches"] is True and chromium["evaluate"] == 2
                  and {"browser", "renderer"} <= kinds)
        browser = [run.hold(f"chromium_{kind}_{index}", pid, born)
                   for index, (kind, pid, born) in enumerate(chromium["processes"])]
        run.check("chromium_in_worker_job", all(_in_job(one, world.job._handle) is True for one in browser))
        run.counts["chromium_processes"] = len(browser)
        alive += [*browser, kept]
        members = _members(run, world)
    elif run.variant == "permissive":
        run.check("grandchild_left_worker_job", run.observed["grandchild_in_worker_job"] == "out")
        run.check("grandchild_still_contained", run.observed["grandchild_in_some_job"] == "in")
    run.check("alive_before_crash", all(state == "alive" for state in _states(alive).values()))
    run.note("crash")
    world.proc.kill()
    world.proc.join(10)
    run.check("worker_root_died", world.proc.exitcode is not None and world.root.state() == "ended")
    run.check("raw_grandchild_outlives_root_alone", world.grandchild.state() == "alive")
    slot = workers.Worker(wid=0, proc=world.proc, in_q=world.incoming, busy_task_id="", reaping=True)
    workers.WORKERS, workers.RUNNING = {0: slot}, {}
    queue.RUNNING, queue.persist_queue_snapshot = workers.RUNNING, lambda **_kw: True
    workers._reconcile_confirmed_dead_review_owner = lambda _pid: None
    episode = {"kind": "confirmed_dead_worker", "worker_id": 0, "worker": slot, "task_id": "", "meta": None,
               "task": {}, "attempt": 1, "exitcode": world.proc.exitcode, "drive_root": str(world.drive),
               "observed_dead_at": time.time()}
    run.note("release")
    seen = _release(run, world, [*alive, *members, world.bash, world.root],
                    lambda: worker_health.recover_confirmed_dead_worker(episode), (workers, "respawn_worker"))
    if production:
        return _judge_kept(run, world, seen, kept)
    run.check("control_grandchild_alive_at_release", seen["states"]["grandchild"] == "alive")  # the escape, shown
    run.check("control_lock_held_at_release", seen["lock_free"] is False)
    run.check("control_worker_job_settled", run.variant == "base" or seen["settled"] is True)

def case_panic(run, args):
    from ouroboros import platform_layer as platform
    from ouroboros import platform_process_target as jobs
    world = _pool_world(run, args, raw=True, task=False)
    run.check("grandchild_in_worker_job", run.observed["grandchild_in_worker_job"] == "in")
    handle = world.job._handle
    members = _members(run, world)
    held = tuple(dict.fromkeys((world.root, world.grandchild, world.bash, *members)))
    run.note("panic")
    world.panic_exit_confirmed = False
    started = time.monotonic()
    reply = platform.request_process_tree_kill(world.proc)
    # Only the observer waits: the request spends the same 5 s as the backstop join.
    backstop = world.proc._ouroboros_stop_backstop
    backstop.join(timeout=max(0, started + 5 - time.monotonic()))
    joined_at = time.monotonic()
    deadline = min(joined_at + 3, started + 8)  # the immediate snapshot is already in this window
    backstop_alive = backstop.is_alive()
    backstop_seen_at = time.monotonic()
    at_backstop = (_states(held) if backstop_seen_at < deadline else
                   {one.role: "unknown" for one in held})
    snapshot_at = time.monotonic()
    run.private["panic_at_backstop"] = at_backstop
    run.counts.update({f"panic_backstop_{state}": tuple(at_backstop.values()).count(state)
                       for state in ("alive", "ended", "unknown")})
    run.check("panic_request_is_not_exit_proof", reply.get("confirmation") == "unconfirmed"
              and reply.get("scope") == "worker_owners" and reply.get("requested") is True
              and reply.get("error") == "" and world.job.panic_deferred)
    run.check("panic_asked_the_exact_job", backstop_seen_at <= started + 5 and not backstop_alive
              and bool(jobs._PANIC) and reply.get("native_request") == {"requested": True, "error": "", "scope": "job"},
              elapsed_seconds=backstop_seen_at - started, backstop_alive=backstop_alive)
    end = {}
    for one in held:
        left = deadline - time.monotonic()
        state = one.state(left * 1000) if left > 0 else "unknown"
        end[one.role] = state if time.monotonic() <= deadline else "unknown"
    run.private["panic_by_deadline"] = end
    run.counts.update({f"panic_deadline_{state}": tuple(end.values()).count(state)
                       for state in ("alive", "ended", "unknown")})
    free = _lock_free(world.spec["lock"]) if time.monotonic() < deadline else None
    lock_at = time.monotonic()
    same_job = world.job._handle == handle and not world.job.settled
    # A late synchronous read is diagnostic only, and a spent budget does not start another read.
    accounting = platform.job_process_counts(handle) if same_job and time.monotonic() < deadline else None
    job_at = time.monotonic()
    if accounting is not None:
        run.counts["panic_job_active"] = accounting[1]
    run.check("panic_job_not_certified", same_job)
    run.check("panic_held_reads_known", snapshot_at <= deadline
              and "unknown" not in at_backstop.values() and "unknown" not in end.values(),
              snapshot_seconds=snapshot_at - joined_at)
    run.check("panic_all_held_signalled", all(state == "ended" for state in end.values()))
    run.check("lock_free_after_panic", free is True and lock_at <= deadline,
              state=LOCK_STATE.get(free, "unknown"), elapsed_seconds=lock_at - joined_at)
    run.check("panic_job_empty", accounting is not None and accounting[1] == 0 and job_at <= deadline,
              elapsed_seconds=job_at - joined_at)
    world.panic_exit_confirmed = True

def case_retire(run, args):
    from supervisor import workers
    from supervisor import worker_pool_lifecycle as lifecycle
    world = _pool_world(run, args, raw=True, task=True)
    run.check("grandchild_in_worker_job", run.observed["grandchild_in_worker_job"] == "in")
    kept, _ = _task(run, world, kept=True, two_kept=True)
    run.note("retire")
    world.incoming.put(None)
    world.proc.join(15)
    run.check("worker_left_its_loop", world.proc.exitcode == 0)
    run.check("raw_grandchild_outlives_root_alone", world.grandchild.state() == kept.state() == "alive")
    slot = workers.WORKERS[0]
    slot.lane, slot.busy_task_id = "conversation", None
    slot.retiring, slot.reaping, slot.quiescence_token = True, True, "fixture"
    seen = _release(run, world, [world.grandchild, world.bash, world.root, kept, world.wrapper, world.wrapped],
                    lambda: lifecycle.reap_idle_worker({"worker": slot, "first_stop": True, "token": "fixture",
                                                         "drive_root": str(world.drive)}),
                    (lifecycle, "retire_or_replace_worker"))
    _judge_kept(run, world, seen, kept)

def case_birth(run, args):
    from ouroboros import process_custody as custody
    from ouroboros.gateway import control
    from starlette.responses import JSONResponse
    from supervisor import update_merge
    world = _pool_world(run, args, raw=False, task=True)
    arrived, gate, seen, original = threading.Event(), threading.Event(), {}, custody.spawn_supervised
    run.cleanups.append(lambda: gate.set() or True)
    def spawn(*spawn_args, **kwargs):  # the server's real ``spawn_supervised``; W dies inside its ``on_spawn``
        if kwargs.get("purpose") != "service:wj-kept":
            return original(*spawn_args, **kwargs)
        inner = kwargs.get("on_spawn")
        def on_spawn(child):
            if inner is not None:
                inner(child)
            try:
                seen["service"] = run.hold("service", child.pid, _created(int(child._handle)), terminate=True)
                seen["service_workspace_bound"] = Path(kwargs["cwd"]).resolve() == world.service_workspace
                readable, rows = custody._read_ledger_strict(Path(kwargs["drive_root"]))
                require(readable, "birth_ledger_unreadable")
                seen["ledger_rows"] = sum(int(row.get("pid") or 0) == child.pid for row in rows)
                job = _kept_job()
                seen["in_kept_job"] = (job is not None and _in_job(seen["service"], job._handle) is True
                                       and _in_job(seen["service"], world.job._handle) is False)
                world.proc.kill()
                world.proc.join(10)
                seen["worker_dead"] = world.root.state() == "ended"
            except Exception as exc:  # noqa: BLE001
                seen["error"] = _where(exc)
            finally:
                arrived.set()
                require(gate.wait(360), "update_observer_did_not_release_birth")
        kwargs["on_spawn"] = on_spawn
        return original(*spawn_args, **kwargs)
    custody.spawn_supervised = spawn
    _task(run, world, kept=True, birth=True)
    run.note("birth")
    run.check("kept_birth_reached", arrived.wait(240))
    run.check("kept_service_workspace_bound", seen.get("service_workspace_bound") is True)
    run.check("service_born_in_kept_job", not seen.get("error") and seen.get("in_kept_job") is True,
              error=seen.get("error"))
    run.check("worker_died_before_ledger_publication", seen.get("worker_dead") is True
              and seen.get("ledger_rows") == 0)
    service = seen["service"]
    run.check("service_alive_while_unanswered", service.state() == "alive")
    touched = []

    def first_write(**_kwargs):  # the real Update handler's first checkout write; no Git write in this witness
        touched.append(service.state())
        return {}, JSONResponse({"reason": "fixture_observed_first_checkout_write"}, status_code=418)

    control._stash_local_work_fenced = first_write
    base, target = "a" * 40, "b" * 40
    update_merge.plan_managed_update_merge = lambda **_: {"available": True, "kind": "clean",
                                                          "base_sha": base, "target_sha": target}

    def apply():
        result = control._apply_smart_update_fenced(None, expected_base_sha=base, expected_target_sha=target)
        return result.status_code, json.loads(result.body), service.state()

    run.note("fence")
    status, body, state = apply()  # _quiesce_repo_writers -> _stop_repo_writers; unrelated failures do not count
    in_flight = (status == 409 and body.get("reason") == "update_writer_fence_blocked"
                 and body.get("blockers") == ["kept_start_in_flight"] and not touched and state == "alive")
    run.check("update_blocks_unpublished_kept_start", in_flight, status=status, body=body, state=state, writes=touched)
    gate.set()
    status, body, state = apply()
    blockers = body.get("blockers") or []
    refused = (status == 409 and body.get("reason") == "update_writer_fence_blocked" and not touched
               and len(blockers) == 1 and str(blockers[0]).startswith("kept_services:unconfirmed:"))
    dead_at_write = status == 418 and body.get("reason") == "fixture_observed_first_checkout_write" and touched == ["ended"]
    run.observed.update(service_at_fence=state, fence_answer="refused" if refused else "first_write")
    run.check("update_fence_proves_kept_ended_or_refuses", refused or dead_at_write, status=status, body=body, writes=touched)

def case_witness(run, args):  # the primitives on own stdlib sleepers, with negative controls; no selected code
    def sleeper(seconds):
        proc = subprocess.Popen([sys._base_executable, "-I", "-B", "-c",
                                 f"import sys,time;sys.stdin.buffer.read(1);time.sleep({seconds})"],
                                creationflags=NO_WINDOW, **{**QUIET, "stdin": subprocess.PIPE})
        run.cleanups.append(lambda: _end_popen(proc))
        return proc, run.hold(f"sleeper_{seconds}", proc.pid, _created(int(proc._handle)), terminate=True)
    class Unreadable(Held):
        def _wait(self, milliseconds):
            return WAIT_FAILED
    def start(seconds):
        proc, exact = sleeper(seconds)
        require(exact.state() == "alive", "timed_witness_not_held")
        proc.stdin.write(b"1")
        proc.stdin.close()
        return exact
    run.check("early_exit_is_ended_by_its_boundary", start(0.2).state(3000) == "ended")
    late = start(4)  # exits about 1 s after its boundary: not ended there, ended later
    run.check("late_exit_is_not_ended_at_its_boundary", late.state(3000) == "alive")
    run.check("late_exit_is_seen_later", late.state(10000) == "ended")
    live_proc, live = sleeper(120)
    double = Held("double", live_proc.pid, live.created + 1)  # a reused number: same PID, another birth
    run.check("reused_number_is_unknown", double.error == "birth_mismatch" and double.state() == "unknown")
    unreadable = Unreadable("unreadable", live_proc.pid, live.created)
    try:
        run.check("unreadable_wait_is_unknown", unreadable.handle is not None
                  and unreadable.state() == unreadable.state(1000) == "unknown")
    finally:
        unreadable.close()
    run.check("missing_report_is_unknown", Held("missing", 0, None).state() == "unknown")
    run.check("live_is_alive", live.state() == "alive")
    live.terminate()
    run.check("held_terminate_ends_it", live.state(10000) == "ended" and live_proc.wait(10) is not None)

def _task_script(label, out, python, script, *, kept, git_bash, image_source):
    def command(*argv, seconds):
        return {"tool": "run_command", "arguments": {"cmd": list(argv), "cwd": "task_drive", "timeout_sec": seconds}}
    out.mkdir(parents=True)
    fixture = [python, "-I", "-B", str(script), "--fixture"]
    steps = [command(*fixture, "root", str(out), seconds=180)]
    if git_bash is not None:  # a tracked command: Git Bash through run_command leaves a native child
        steps.append(command(str(git_bash), "--noprofile", "--norc", "-c", _TRACKED_BASH, "wj5361",
                             Path(python).as_posix(), script.as_posix(), Path(out).as_posix(), seconds=90))
    if kept:
        steps.append({"tool": "call_tool", "arguments": {"name": "start_service", "arguments": {
            "name": f"wj-kept-{label.lower()}", "cmd": [*fixture, "kept", str(out)], "cwd": "task_drive",
            "keep_alive": True, "readiness": {"log_contains": "READY", "timeout_sec": 90}}}})
    if image_source:  # freshly minted nonexistent source; approved owned home has no vendor accounts
        steps.append({"tool": "call_tool", "arguments": {"name": "generate_image", "arguments": {
            "prompt": "Windows worker Job smoke: engine start only.",
            "model": f"claudexor::{image_source}=wjfixture-image"}}})
    return steps + [command(*fixture, "hold", str(out), seconds=1500)]

def _fixture_opening(texts):
    # turn_texts removes the framed local notice. The admission text is the first user row;
    # program history is inserted after it and may quote an older or still-running fixture.
    line = next(iter(texts), "").partition("\n")[0]
    return next((label for label, opening in FIXTURE_OPENINGS.items() if line == opening), "")


def _routed_stub(scripts, cold):
    from tests.system_e2e.harness import (
        MOCK_SLUG, NoticeFrameError, ScriptedStubModel, classify_call, message_text, scripted_completion, turn_texts,
    )

    class RoutedStub(ScriptedStubModel):
        def __init__(self):
            super().__init__(final_answer="Final answer: Windows worker Job smoke task done.")
            self.image_calls, self.image_refusals = [], set()
            self.openings, self.first_reply = {}, {}
            self.issued = {label: [] for label in DOORS}
            self.unattributed, self.bad_frames = 0, 0

        def _answer(self, body, seq):
            # _answer runs under the shared server's call lock. Count only whether an unattributed
            # request arrived; it cannot be credited to this task. Do not retain a new copy of the wire.
            try:
                texts = turn_texts(body)
            except NoticeFrameError:
                self.bad_frames += 1
                raise  # the shared loopback server sends a 500; it never silently consumes another script
            label = _fixture_opening(texts)
            if not label:
                self.unattributed += 1
            elif label not in self.openings:
                has_command = any(isinstance(tool, dict) and isinstance(tool.get("function"), dict)
                                  and tool["function"].get("name") == "run_command" for tool in body.get("tools") or ())
                self.openings[label] = ("other_model" if body.get("model") != MOCK_SLUG.split("::", 1)[1]
                                        else "with_run_command" if has_command else "no_run_command")
            if label in ("A", "P") and f"[WJ-{label}]" in self.image_calls:
                mark = f"[WJ-{label}]"
                for msg in body.get("messages") or ():
                    if msg.get("role") == "tool" and any(refusal in message_text(msg) for refusal in (
                            "Engine does not advertise requestKind=image; no request sent.",
                            "Selected engine source has no image facet; no request sent.")):
                        self.image_refusals.add(mark)
            if label and classify_call(body) == "finalization":
                # Safety and review have already taken precedence on the original wire. For this
                # fixture alone, recheck finalization against the framed reader's user text and
                # all non-user rows, preserving directives outside the discarded notice.
                body = {**body, "messages": [
                    *(msg for msg in body.get("messages") or ()
                      if isinstance(msg, dict) and msg.get("role") != "user"),
                    *({"role": "user", "content": text} for text in texts),
                ]}
            kind, reply = scripted_completion(body, seq, lambda _body: self._door_step(label), self.final_answer)
            if label and label not in self.first_reply:
                self.first_reply[label] = ("fixture_step" if self.issued[label] else
                                           kind if kind in ("final", "finalization") else "non_fixture")
            return kind, reply

        def _door_step(self, label):
            steps = scripts.get(label)
            if not steps:
                return None
            step = steps.pop(0)
            if step["arguments"].get("name") == "generate_image":
                if label == "A" and not cold():
                    return None  # another initiator intervened: do not issue the request or pass A
                self.image_calls.append(f"[WJ-{label}]")
            if step["tool"] == "run_command":
                cmd = step["arguments"]["cmd"]
                if len(cmd) == 7 and cmd[4] == "--fixture" and cmd[5] in ("root", "hold"):
                    self.issued[label].append(cmd[5])  # stub chose the reply, not proof the worker ran it
            return step

        def submit_observation(self, label, before=None):
            with self._lock:
                if before is None:
                    return self.unattributed, self.bad_frames
                return {"stub_opening": self.openings.get(label, "not_observed"),
                        "stub_first_reply": self.first_reply.get(label, "not_observed"),
                        "unattributed_post": self.unattributed > before[0], "bad_notice_frame": self.bad_frames > before[1],
                        "issued_steps": list(self.issued[label])}

    return RoutedStub()

def _settings(stub):  # two fresh ports (never a live default) in this root's keyless settings
    from devtools.benchmarks.common.server_runner import free_port
    from tests.system_e2e.harness import assert_settings_keyless, keyless_settings, write_settings_file
    chosen = set()
    while len(chosen) < 2:
        chosen = (chosen | {free_port()}) - LIVE_DEFAULT_PORTS
    port, host_port = sorted(chosen)
    settings = keyless_settings(stub, OUROBOROS_SERVER_HOST="127.0.0.1", OUROBOROS_SERVER_PORT=port,
                                OUROBOROS_HOST_SERVICE_PORT=host_port, OUROBOROS_RUNTIME_MODE="advanced")
    assert_settings_keyless(settings)
    write_settings_file(Path(os.environ["OUROBOROS_SETTINGS_PATH"]), settings)
    return port, host_port

def _start_launcher(run, ctx, name):
    from scripts.claudexor_quit_witness import _LAUNCHER
    anchors = {"args=(0,)": "args=(int(os.environ['WJ_SERVER_PORT']),)",
               "launcher.REPO_DIR, launcher.EMBEDDED_PYTHON = stub, sys.executable":
                   "launcher.REPO_DIR, launcher.EMBEDDED_PYTHON = stub, sys.executable\n" + _WATCH,
               '    elif line.strip() == "quit":\n': _COMMANDS + '    elif line.strip() == "quit":\n'}
    run.check("launcher_driver_anchors", all(_LAUNCHER.count(anchor) == 1 for anchor in anchors))
    code = _LAUNCHER
    for anchor, replacement in anchors.items():
        code = code.replace(anchor, replacement)
    with (ctx.logs / f"{name}.log").open("w", encoding="utf-8") as log:
        driver = subprocess.Popen(
            [sys._base_executable, "-u", "-c", code, str(ctx.root), str(ctx.repo), str(ctx.repo)], cwd=str(ctx.repo),
            env={**os.environ, "PYTHONPATH": str(ctx.repo), "OUROBOROS_REPO_DIR": str(ctx.repo),
                 "WJ_SERVER_PORT": str(ctx.port), "WJ_SMOKE": str(SMOKE), "__PYVENV_LAUNCHER__": sys.executable,
                 "WJ_PROBE_K_SUCCESSOR": "1" if name == "launcher-1" else "",
                 "OUROBOROS_WITNESS_CHECKOUT": str(ctx.repo), "OUROBOROS_WITNESS_ROOT": str(ctx.root)},
            stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, text=True)
    run.cleanups.append(lambda: _end_driver(driver))
    return driver

def _command(driver, line):
    driver.stdin.write(line + "\n")
    driver.stdin.flush()

def _exit(driver, seconds):  # the exit code the moment the launcher exits; -1 when it did not
    with contextlib.suppress(subprocess.TimeoutExpired):
        return int(driver.wait(seconds))
    return -1

def _end_popen(proc):
    if proc.poll() is None:
        proc.kill()
    return proc.wait(30) is not None


def _end_driver(driver):  # the launcher's own quit line first; its own Popen handle only if it does not leave
    try:
        if driver.poll() is None:
            _command(driver, "quit")
            driver.wait(180)
    except (OSError, subprocess.TimeoutExpired):
        return _end_popen(driver)
    finally:
        driver.stdin.close()
    return driver.poll() is not None


def _endpoint_matches(binding, port):
    from ouroboros.platform_tcp_owner import loopback_listener_owners
    from ouroboros.server_process import service_binding_is_live
    return port not in LIVE_DEFAULT_PORTS and binding.get("port") == port and bool(binding.get("pid")) and (
        loopback_listener_owners(port) == {binding["pid"]} and service_binding_is_live(binding))


def _wait_generation(run, ctx):  # identity first, then request only from this generation's own port
    from devtools.benchmarks.common.server_runner import _api, supervisor_state_is_ready
    from ouroboros.server_process import read_service_bindings
    previous = ctx.generations[-1] if ctx.generations else None
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        require(ctx.driver.poll() is None, "launcher_exited_early", exit_code=ctx.driver.returncode)
        with contextlib.suppress(Exception):  # a record mid-write or a server not yet answering: no generation yet
            current = read_service_bindings(ctx.data).get("main") or {}
            born = int((current.get("fingerprint") or {}).get("creation_time") or 0)
            if (born and (previous is None or born != previous.created) and _endpoint_matches(current, ctx.port)
                    and supervisor_state_is_ready(_api(ctx.base, "GET", "/api/state", timeout=10))):
                held = Held(f"server_{len(ctx.generations) + 1}", current["pid"], born, terminate=True)
                if held.state() == "alive":
                    ctx.generations.append(held)
                    run.held.append(held)
                    ctx.server = current
                    return
                held.close()
        time.sleep(0.5)
    raise Failed("generation_not_ready")

def _task_detail(ctx, task):  # no row when unanswered or unbound: such a read decides nothing
    from devtools.benchmarks.common.server_runner import _api
    with contextlib.suppress(Exception):
        if _endpoint_matches(ctx.server, ctx.port):
            row = _api(ctx.base, "GET", f"/api/tasks/{task}", timeout=10)
            if isinstance(row, dict) and row.get("task_id") == task:
                return row
    return {}


def _task_outcome(row):  # project only fixed tokens from the observed row of this admitted id
    from tests.system_e2e.harness import MOCK_SLUG

    def allowed(value, options):
        return value if isinstance(value, str) and value in options else "unknown"

    def mapping(value):
        return value if isinstance(value, dict) else {}

    model = mapping(row.get("model_execution"))
    requested = model.get("requested_model")
    execution = mapping(mapping(row.get("outcome_axes")).get("execution"))
    reason = execution.get("reason_code") or row.get("reason_code")
    if not reason:
        reason = "unreported"
    elif reason not in ("task_exception", "provider_unavailable", "provider_failure", "llm_api_error",
                        "context_capacity", "context_overflow", "required_reference_unavailable", "budget_exhausted",
                        "worker_job_refused", "worker_crash_retry_exhausted", "deadline_local", "deadline_exceeded"):
        reason = "other"
    return {"terminal_status": allowed(row.get("status"), TERMINAL),
            "terminal_origin": allowed(row.get("terminal_origin"), ("model_final", "host_notice", "host_salvage")),
            "execution_reason": reason,
            "requested_route": "loopback_fixture" if requested == MOCK_SLUG else "other" if requested else "unknown",
            "model_execution": allowed(model.get("source"), ("not_observed", "usable_solve_response"))}


def _task_phases(data, task):
    """Failure-only: bounded positive witnesses, never assume a missing/torn/trimmed row means nothing ran."""
    phases = {"worker_received": ("events.jsonl", "task_received"),
              "context_view_saved": ("events.jsonl", "context_memory_view"),
              "provider_error_recorded": ("events.jsonl", "llm_api_error"),
              "run_command_processing": ("tools.jsonl", "tool_call_started")}
    seen = set()
    for name in ("events.jsonl", "tools.jsonl"):
        with contextlib.suppress(OSError), (data / "logs" / name).open("rb") as source:
            cut = source.seek(max(0, source.seek(0, 2) - 256 * 1024))
            for line in source.read(256 * 1024).splitlines()[bool(cut):]:  # drop a potentially split first row
                with contextlib.suppress(ValueError, RecursionError):
                    event = json.loads(line)
                    if isinstance(event, dict) and event.get("task_id") == task:
                        for phase, match in phases.items():
                            if (name, event.get("type")) == match and (
                                    phase != "run_command_processing" or event.get("tool") == "run_command"):
                                seen.add(phase)
    return [phase for phase in phases if phase in seen]

def _submit(run, ctx, label, roles):  # a door's task; its processes held by their own reports; its worker by theirs
    from devtools.benchmarks.common.server_runner import _api_status
    out, task, row = ctx.fixtures / label, "", {}
    before = ctx.stub.submit_observation(label)
    cause, missing, observed = "endpoint_mismatch", None, "unknown"
    try:
        run.check(f"{label}_task_targets_fixture", _endpoint_matches(ctx.server, ctx.port))
        cause = "admission_unconfirmed"
        reply = _api_status(ctx.base, "POST", "/api/tasks", {
            "description": FIXTURE_OPENINGS[label], "memory_mode": "shared", "timeout_sec": 1800,
            "actor_id": "windows-job-smoke", "source": "windows-job-smoke",
            "metadata": {"source": "windows-job-smoke", "delegation_role": "root"}}, timeout=60)
        created = reply["body"] or {}
        if reply["status"] in (400, 409) and created.get("status") != "unconfirmed":
            cause = "admission_refused"
        task_id = created.get("task_id")
        run.check(f"{label}_task_admitted", reply["status"] == 200 and created.get("ok") is True
                  and created.get("status") == "scheduled" and isinstance(task_id, str)
                  and re.fullmatch(r"[0-9a-f]{16}", task_id) is not None)
        task, deadline, cause = task_id, time.monotonic() + 420, "report_or_handle_error"
        while True:
            missing = [role for role in ("root", *roles) if not (out / f"{role}.json").is_file()]
            if not missing:
                break
            row = _task_detail(ctx, task)
            status = row.get("status")
            # Strongest status actually seen, not proof of a model turn or of non-dispatch between polls.
            if status in TERMINAL:
                observed = "terminal"
            elif status == "running":
                observed = "running"
            elif observed == "unknown" and status in ("requested", "scheduled"):
                observed = "waiting_only"
            if ctx.driver.poll() is not None:
                cause = "launcher_exited"
            elif status in TERMINAL:
                cause = "task_terminal"
            elif time.monotonic() > deadline:
                cause = "report_deadline"
            else:
                time.sleep(1)
                missing = None  # the next pass can fail before producing its own list
                continue
            raise Failed(f"{label}_processes_not_reported", missing=missing, status=status)
        reports = {role: _read_json(out / f"{role}.json") for role in ("root", *roles)}
        root = reports["root"]
        held = {role: run.hold(f"{label}.{role}", reports[role]["pid"], reports[role]["created"], terminate=True)
                for role in roles}
        held["worker"] = run.hold(f"{label}.worker", root["ppid"], root["parent_created"])
        run.check(f"{label}_identities_proven", not any(one.error for one in held.values()))
        hold = reports["hold"]  # the hold step runs in the same worker as the root step
        run.check(f"{label}_tree_as_scripted", reports["child"]["ppid"] == root["pid"]
                  and reports["grandchild"]["ppid"] == reports["child"]["pid"]
                  and (hold["ppid"], hold["parent_created"]) == (root["ppid"], root["parent_created"]))
    except Exception:
        run.task_submit_failure = {"door": label, "cause": cause, "missing_roles": missing,
                                   "task_status_observed": observed, **_task_outcome(row),
                                   **ctx.stub.submit_observation(label, before),
                                   "observed_phases": _task_phases(ctx.data, task) if task else []}
        raise
    return task, held

def _engine_rows(data):
    from ouroboros.claudexor_daemon import CUSTODY_PURPOSE
    from ouroboros.process_custody import process_fingerprint_matches, process_stop_snapshot
    return [row for row in process_stop_snapshot(Path(data), {CUSTODY_PURPOSE})
            if process_fingerprint_matches(row, require_measured=True)]

def _engine_key(rows):
    return {(int(row["pid"]), _row_birth(row)) for row in rows}

def _hold_engine(run, label, rows):
    from ouroboros.process_custody import process_fingerprint_matches
    held = [run.hold(f"{label}.{index}", row["pid"], _row_birth(row), terminate=True)
            for index, row in enumerate(rows)]
    for one, row in zip(held, rows):  # an unproven handle is closed at once: nothing signals it later
        process_fingerprint_matches(row, require_measured=True) or one.fail("unverified")
    run.check(f"{label}_held_by_ledger_identity", bool(held) and all(one.state() == "alive" and _in_job(one) is True
                                                                  for one in held))
    return SimpleNamespace(key=_engine_key(rows), held=held)

def _engine_pin_matches(repo, data, identity):
    from ouroboros.claudexor_daemon import attached_endpoint
    from ouroboros.claudexor_runtime import load_runtime_pin
    from ouroboros.gateways.claudexor import ClaudexorGateway
    from ouroboros.platform_tcp_owner import loopback_listener_owners
    pin = load_runtime_pin(repo / "ouroboros" / "claudexor_runtime_pin.json")
    home = data / "claudexor"
    with contextlib.suppress(Exception):
        raw = _read_json(home / "daemon/control-api.json")
        token = Path(raw["tokenPath"])
        if not token.is_absolute() or not token.resolve().is_relative_to(home.resolve()):
            return False
        endpoint = attached_endpoint(home)
        owners = loopback_listener_owners(endpoint.port)
        if not owners or not owners <= {one.pid for one in identity.held if one.state() == "alive"}:
            return False
        with ClaudexorGateway(endpoint) as gateway:
            gateway.handshake(timeout_sec=15)
            return (gateway.engine_version.removeprefix("v"), gateway.engine_build_sha) == (pin.version, pin.build_sha)
    return False  # an unanswered engine is not the same engine

def _bystanders(run, ctx, name):
    run.check(f"{name}_bystanders_unaffected", ctx.control.state() == "alive" and _engine_key(
        _engine_rows(ctx.foreign_data)) == ctx.foreign.key and all(one.state() == "alive" for one in ctx.foreign.held)
              and _engine_pin_matches(ctx.repo, ctx.foreign_data, ctx.foreign))

def _boundary(run, name, ended=(), alive=(), *, states=None):  # a later read only explains, never passes the boundary
    states = _states([*ended, *alive]) if states is None else states
    bad = [one for one in ended if states.get(one.role) != "ended"] + [one for one in alive if states.get(one.role) != "alive"]
    later = time.monotonic() + 10
    run.observed.update({f"{name}.{role}": state for role, state in states.items()})
    run.observed.update({f"{name}.{one.role}.later": one.state(max(0.0, later - time.monotonic()) * 1000)
                         for one in bad})
    run.check(f"{name}_as_required_at_boundary", not bad, states=states)

def _start_foreign(run, ctx):  # another installation's owned engine on its own data root: a bystander
    code = ("import sys, time\nfrom ouroboros.claudexor_daemon import ensure_owned_gateway\n"
            "ensure_owned_gateway().close()\nopen(sys.argv[1], 'w').close()\ntime.sleep(3600)\n")
    ready = ctx.root / "foreign-ready"
    env = {**os.environ, "PYTHONPATH": str(ctx.repo), "OUROBOROS_REPO_DIR": str(ctx.repo),
           "OUROBOROS_APP_ROOT": str(ctx.root / "foreign-app"), "OUROBOROS_DATA_DIR": str(ctx.foreign_data),
           "OUROBOROS_SETTINGS_PATH": str(ctx.foreign_data / "settings.json")}
    with (ctx.logs / "foreign.log").open("w", encoding="utf-8") as log:
        proc = subprocess.Popen([sys.executable, "-u", "-c", code, str(ready)], cwd=str(ctx.repo),
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env)
    run.cleanups.append(lambda: _end_popen(proc))
    _wait(lambda: ready.is_file() or proc.poll() is not None, 300)
    run.check("foreign_engine_ready", ready.is_file() and proc.poll() is None)
    run.counts["foreign_attempts"] = 1
    return _hold_engine(run, "foreign", _engine_rows(ctx.foreign_data))

def case_install(run, args):
    from ouroboros.claudexor_daemon import owned_daemon_provisioned
    from ouroboros.claudexor_runtime import managed_runtime_root
    from ouroboros.config import DATA_DIR
    from tests.candidate_checkout import candidate_checkout
    from tests.system_e2e.harness import PROXY_ENV_KEYS, STRIPPED_PROVIDER_ENV_KEYS
    run.check("stock_ports_unoccupied", _stock_ports_free())
    for key in (*STRIPPED_PROVIDER_ENV_KEYS, *PROXY_ENV_KEYS):
        os.environ.pop(key, None)  # keyless and unproxied, as the e2e servers run
    os.environ["OUROBOROS_DISABLE_MANAGED_UPDATES"] = "1"  # boot and Restart keep the disposable copy as it is
    python, kept4 = str(sys._base_executable), ("child", "grandchild", "hold", "kept")
    roles = {"A": (*kept4, "bash-child"), "B": kept4[:3], "R": kept4[:3], "K": kept4, "Q": kept4, "P": kept4}
    ctx = SimpleNamespace(root=run.root, data=Path(DATA_DIR), fixtures=run.root / "fixtures", logs=run.out / "private",
                          generations=[], foreign_data=run.root / "foreign-data")
    with candidate_checkout(args.repo, run.root / "install" / "repo") as copy:
        copy.hold()  # the copy goes only with a clean end (below); a remainder keeps it
        ctx.repo, env = copy.path, {**os.environ, "PYTHONPATH": str(copy.path)}
        run.note("engine_fetch")  # the checkout's pinned runtime into this root's store; no daemon starts here
        fetch = [str(ctx.repo / "scripts" / "fetch_claudexor_runtime.py"), "--output-dir",
                 str(managed_runtime_root() / "cache")]
        ensure = ["-c", "from ouroboros.claudexor_runtime import get_runtime_manager as get\nget().ensure()"]
        with (ctx.logs / "engine-fetch.log").open("w", encoding="utf-8") as log:
            for command in (fetch, ensure):
                subprocess.run([sys.executable, *command], cwd=str(ctx.repo), env=env, stdout=log,
                               stderr=subprocess.STDOUT, check=True, timeout=1800)
        shutil.copytree(managed_runtime_root(), managed_runtime_root(ctx.foreign_data))
        run.note("bystanders")
        control = subprocess.Popen([python, "-I", "-c", "import time; time.sleep(7200)"],
                                   creationflags=NEW_GROUP | NO_WINDOW, **QUIET)
        run.cleanups.append(lambda: _end_popen(control))
        ctx.control = run.hold("control", control.pid, _created(int(control._handle)))
        ctx.foreign = _start_foreign(run, ctx)
        def cold():
            return not _engine_rows(ctx.data) and not owned_daemon_provisioned(strict=True)
        image_source = "wjfixture-" + os.urandom(16).hex()  # no such source in the keyless owned daemon
        script = ctx.repo / SMOKE.relative_to(SMOKE.parents[1])
        scripts = {label: _task_script(label, ctx.fixtures / label, python, script, kept="kept" in wanted,
                                                 git_bash=args.git_bash if label == "A" else None,
                                                 image_source=image_source if label in "AP" else "")
                   for label, wanted in roles.items()}
        with _routed_stub(scripts, cold) as stub:
            ctx.stub = stub
            for launcher in ("launcher-1", "launcher-2"):
                run.note(launcher)
                ctx.port, host_port = _settings(stub)
                ctx.base = f"http://127.0.0.1:{ctx.port}"
                ctx.driver = _start_launcher(run, ctx, launcher)
                _wait_generation(run, ctx)
                if launcher == "launcher-2":
                    _panic_door(run, ctx, roles["P"], host_port)
                    continue
                run.check("engine_cold_before_first_task", cold())
                _doors(run, ctx, roles)
        run.counts["generations"] = len(ctx.generations)
        run.cleanup(complete=True)
        if run.checks["cleanup_confirmed"]:
            copy.release()


def _watch_door(run, ctx, label, inside, outside):
    seed = ctx.generations[-1]
    checked = [(one, member) for helds, member in (([seed, *inside], True), (outside, False)) for one in helds]
    _command(ctx.driver, "watch " + json.dumps([label, [seed.pid, seed.created],
        [[one.role, one.pid, one.created, member] for one, member in checked]]))
    record = _wait(lambda: _read_json(ctx.root / f"wj-watch-{label}.json"), 30, 0.2)
    run.check(f"{label}_L_exact_membership", record == {"count": len(checked), "matched": True}, observed=record)


def _owner_stop(run, ctx, task, ended, alive):
    from devtools.benchmarks.common.server_runner import _api_status
    from ouroboros.store import StoreBusy, acquisition_budget
    from ouroboros.task_results import load_task_result

    require(_endpoint_matches(ctx.server, ctx.port), "A_endpoint_changed")
    processes = [*ended, *alive]
    answer = _api_status(ctx.base, "POST", f"/api/tasks/{task}/cancel", {"stop_policy": "immediate"}, timeout=300)
    status = answer["status"]
    at_ack = _states(processes) if status == 200 else None  # before any GET, store read or slower diagnosis
    run.counts["A_answer_status"], body = status, answer["body"] or {}
    run.check("A_owner_stop_accepted", (status == 200 or (status == 202 and body.get("cancel_state") == "pending"))
              and body.get("ok") is True and body.get("task_id") == task)

    def cancelled():
        with contextlib.suppress(StoreBusy), acquisition_budget(0):
            if (load_task_result(ctx.data, task, strict=True) or {}).get("status") == "cancelled":
                return at_ack if at_ack is not None else _states(processes)  # 202: first confirmed terminal

    observed = _wait(cancelled, 180, 0.2)
    run.check("A_task_cancelled", observed is not None, at_ack=at_ack)
    _boundary(run, "A", ended=ended, alive=alive, states=observed)


def _successor_fence(run, ctx, launch, kept):
    run.note("K_fence")
    successor = ctx.generations[-1]
    _watch_door(run, ctx, "K_successor", [], [*ctx.engine.held, ctx.control, *ctx.foreign.held])
    require(_endpoint_matches(ctx.server, ctx.port) and successor.state() == "alive", "K_successor_changed")
    identity = [successor.pid, successor.created]
    _write_json(ctx.root / "wj-fence-request.json", {"successor": identity, "data": str(ctx.data), "launch": launch})
    reply = _wait(lambda: _read_json(ctx.root / "wj-fence-reply.json") or successor.state() != "alive", 180, 0.2)
    run.check("K_successor_writer_fence_passed", isinstance(reply, dict) and reply.get("successor") == identity
              and reply.get("launch") == launch and reply.get("blockers") == [] and not reply.get("error")
              and successor.state() == "alive", reply=reply)
    after = reply["after"]
    run.check("K_kept_launch_no_longer_owes_writer_proof", kept.state() == "ended" and (
        after is None or (after.get("windows_job_settled") is True and after.get("pid") == kept.pid
                          and _row_birth(after) == kept.created)), after=after)


def _doors(run, ctx, roles):  # A owner Stop, B recycle, R planned Restart, K server crash, Q Quit, each at its boundary
    from devtools.benchmarks.common.server_runner import _api_status
    from scripts.claudexor_quit_witness import SEAMS
    def driver_note(name):  # the launcher's note file; a read mid-write is None and is read again
        return _read_json(ctx.root / name)
    def seams():  # the launcher's counted Restart seams now
        (ctx.root / "wj-seams.json").unlink(missing_ok=True)
        _command(ctx.driver, "seams")
        run.check("R_seams_read", isinstance(found := _wait(lambda: driver_note("wj-seams.json"), 30, 0.2), dict))
        return found
    for label in "ABRKQ":
        run.note(f"{label}_door")
        task, held = _submit(run, ctx, label, roles[label])
        if label == "A":  # the running task's worker cold-starts the engine through its image call
            import psutil
            rows = _wait(lambda: _engine_rows(ctx.data), 300, 2)
            run.check("A_engine_started_by_the_task", bool(rows))
            ctx.engine = _hold_engine(run, "engine", rows)
            run.check("A_cold_worker_engine_request", ctx.stub.image_calls == ["[WJ-A]"]
                      and "[WJ-A]" in ctx.stub.image_refusals and all(
                          psutil.Process(one.pid).ppid() == ctx.generations[-1].pid for one in ctx.engine.held))
            run.check("A_engine_matches_pin", _engine_pin_matches(ctx.repo, ctx.data, ctx.engine))
            kept_a = held.pop("kept")  # owner Stop leaves it; the next generation change ends it
        ended, engine, previous = [*held.values(), *[kept_a] * (label == "B")], ctx.engine.held, ctx.generations[-1]
        kept = [kept_a] if label == "A" else []
        _boundary(run, f"{label}_before", alive=[*ended, *kept, *engine])
        _watch_door(run, ctx, label, [*ended, *kept], [*engine, ctx.control, *ctx.foreign.held])
        if label == "A":
            _owner_stop(run, ctx, task, ended, [*kept, *engine, previous])
        elif label == "B":
            _command(ctx.driver, "recycle")
        elif label == "R":
            counted = seams()
            require(_endpoint_matches(ctx.server, ctx.port), "R_endpoint_changed")
            answer = _api_status(ctx.base, "POST", "/api/command", {"cmd": "/restart"}, timeout=60)
            run.counts["R_answer_status"] = int(answer["status"])  # 0: a dropped answer, judged by what follows
            body = answer["body"] or {}
            run.check("R_restart_not_refused", answer["status"] == 0 or (
                200 <= answer["status"] < 300 and body.get("ok") is not False and not body.get("error")))
        elif label == "K":  # crash via the already held exact generation, not a rediscovered PID
            from ouroboros.process_custody import custody_record_id

            old = _kept_ledger(ctx.data, task=task)
            launch = custody_record_id(old) if old else ""
            run.check("K_kept_writer_ledgered_before_crash", re.fullmatch(r"launch-[0-9a-f]{32}", launch) and (
                old.get("pid") == held["kept"].pid and _row_birth(old) == held["kept"].created
                and old.get("windows_job_settled") is not True and held["kept"].state() == "alive"), row=old)
            run.check("K_server_held_by_binding", previous.state() == "alive" and _endpoint_matches(ctx.server, ctx.port))
            run.check("K_crash_signal_requested", previous.terminate() is True)
        else:
            _command(ctx.driver, "quit")
            run.counts["Q_launcher_exit"] = _exit(ctx.driver, 240)
            run.check("Q_launcher_quit_cleanly", run.counts["Q_launcher_exit"] == 0)
            _boundary(run, "Q", ended=[*ended, previous, *engine])
        if label in "BRK":  # the first retire(L) after the action: every watched process had signalled by its return
            record = _wait(lambda: driver_note(f"wj-retired-{label}.json"), 180, 0.2)
            retired, survivors = [previous, *ended], [*engine, ctx.control, *ctx.foreign.held]
            run.check(f"{label}_retire_returned", isinstance(record, dict)
                      and record.keys() == {one.role for one in [*retired, *survivors]})
            states = {one.role: record[one.role] for one in retired}
            _boundary(run, label, ended=retired, alive=survivors, states=record)
            run.check(f"{label}_ended_when_retire_returned", set(states.values()) == {"ended"}, states=states)
            if label == "K":
                run.check("K_kept_ended_at_native_retire", states["K.kept"] == "ended" and all(
                    record.get(one.role) == "alive" for one in engine))
            _wait_generation(run, ctx)
            if label == "K":
                _successor_fence(run, ctx, launch, held["kept"])
        if label in "ABRK":  # same held roots and matching handshaken engine, never an after-crash replacement
            run.check(f"{label}_engine_same_and_answering", _engine_key(_engine_rows(ctx.data)) == ctx.engine.key
                      and all(one.state() == "alive" for one in engine) and _engine_pin_matches(ctx.repo, ctx.data, ctx.engine))
        if label == "R":
            after = seams()
            run.check("R_restart_went_through_each_seam_once",
                      {name: after.get(name, 0) - counted.get(name, 0) for name in SEAMS} == dict.fromkeys(SEAMS, 1))
        _bystanders(run, ctx, label)

def _panic_door(run, ctx, roles, host_port):  # a new engine on the second launcher; Panic leaves bystanders alive
    from devtools.benchmarks.common.server_runner import _api_status
    from ouroboros.server_process import read_service_bindings
    run.note("P_panic")
    _, held = _submit(run, ctx, "P", roles)
    rows = _engine_rows(ctx.data)
    run.check("P_engine_live_on_second_generation", bool(rows) and "[WJ-P]" in ctx.stub.image_refusals
              and _engine_key(rows).isdisjoint(ctx.engine.key))
    ctx.engine = _hold_engine(run, "engine_p", rows)
    run.check("P_engine_matches_pin", _engine_pin_matches(ctx.repo, ctx.data, ctx.engine))
    _watch_door(run, ctx, "P", held.values(), [*ctx.engine.held, ctx.control, *ctx.foreign.held])
    ended, bound = [*held.values(), *ctx.engine.held, ctx.generations[-1]], read_service_bindings(ctx.data)
    server, host = bound.get("main") or {}, bound.get("host_service") or {}
    run.check("P_endpoints_are_this_fixture", server.get("pid") == ctx.generations[-1].pid == host.get("pid")
              and _endpoint_matches(server, ctx.port) and _endpoint_matches(host, host_port))
    _boundary(run, "P_before", alive=ended)
    run.check("P_stock_ports_still_unoccupied", _stock_ports_free())  # launcher has a legacy port census on Panic
    answer = _api_status(ctx.base, "POST", "/api/command", {"cmd": "/panic"}, timeout=60)
    status, body = answer["status"], answer["body"] or {}
    run.counts["P_answer_status"] = int(status)
    run.check("P_panic_not_refused", status == 0 or (status == 200 and body.get("persisted") is True)
              or (status == 503 and body.get("code") == "panic_unconfirmed"))
    run.counts["P_launcher_exit"] = _exit(ctx.driver, 180)
    run.check("P_launcher_exited", run.counts["P_launcher_exit"] == 0)
    _boundary(run, "P", ended=ended)
    run.check("P_panic_flag_written", (ctx.data / "state" / "panic_stop.flag").is_file())
    _bystanders(run, ctx, "P")

CASES = {"witness": case_witness, "crash": case_crash, "panic": case_panic, "retire": case_retire,
         "birth": case_birth, "install": case_install}

def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["--fixture"]:  # a process of a fixture tree that this smoke's own cases launch
        return _fixture(*argv[1:])
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", required=True, choices=sorted(CASES))
    parser.add_argument("--variant", default="production", choices=("production", "permissive", "base"))
    for name in ("--repo", "--git-bash", "--evidence-dir"):  # the driven tree, MSYS2 bash.exe, evidence folder
        parser.add_argument(name, type=Path, required=True)
    args = parser.parse_args(argv)
    run = Run(args.evidence_dir.resolve(), args.case, args.variant)
    reason = refusal() or ("variant_only_for_crash" if args.variant != "production" and args.case != "crash" else "")
    runner_tmp = os.environ.get("RUNNER_TEMP")
    if not runner_tmp or not run.out.is_relative_to(Path(runner_tmp).resolve()) or run.out == Path(runner_tmp).resolve():
        print('{"verdict":"REFUSED","reason":"evidence_path_outside_runner_temp"}', flush=True)
        return 2
    (run.out / "private").mkdir(parents=True, exist_ok=False)
    if reason:
        reason = reason.split(":")[0]
        run.checks["cleanup_confirmed"] = False
        run.publish("REFUSED", reason)
        print(json.dumps({"verdict": "REFUSED", "reason": reason}), flush=True)
        return 2
    args.repo, args.git_bash = args.repo.resolve(), args.git_bash.resolve()
    sys.path.insert(0, str(args.repo))  # the selected tree only: -I keeps the script's folder and cwd out
    verdict, reason, error_at, runtime = "FAILED", "", (), None
    try:
        if args.case != "witness":
            # Bind all writable roots before project imports. Preserve ONLY the prepared, pinned Chromium path.
            # Executing the boundary by source is what safe_test already does; PYTHONPATH carries into children only
            # where they are not -I, while multiprocessing copies this selected sys.path in its preparation data.
            import runpy
            parent = Path(os.environ["OUROBOROS_TEST_TEMP_ROOT"]).resolve()
            run.root = Path(tempfile.mkdtemp(prefix="wj-", dir=parent))
            runtime = runpy.run_path(str(args.repo / "ouroboros/test_environment.py"))
            runtime["declare_scratch"](run.root, "process-temp")
            env = runtime["isolated_environment"](run.root, args.repo)
            env = {key: value for key, value in env.items() if not key.upper().startswith(("CLAUDEXOR_", "NPM_"))}
            env["OUROBOROS_TEST_TEMP_ROOT"] = str(run.root)
            env["OUROBOROS_DISABLE_MANAGED_UPDATES"] = "1"
            if args.case == "crash" and args.variant == "production":
                browser = Path(env.get("PLAYWRIGHT_BROWSERS_PATH") or ".")
                run.check("prepared_chromium_root_is_isolated", browser.is_absolute() and browser.is_dir()
                          and browser.resolve().is_relative_to(Path(runner_tmp).resolve()))
                env["PLAYWRIGHT_BROWSERS_PATH"] = str(browser.resolve())
            else:
                env.pop("PLAYWRIGHT_BROWSERS_PATH", None)
            os.environ.clear()
            os.environ.update(env)
            tempfile.tempdir = env["TMPDIR"]
            os.chdir(run.root)
            import ouroboros
            import supervisor
            run.check("imports_from_selected_tree", all(Path(module.__file__).resolve().is_relative_to(args.repo)
                                                        for module in (ouroboros, supervisor)))
            run.check("git_bash_present", args.git_bash.is_file())
        run.note(args.case)
        CASES[args.case](run, args)
        verdict = "PASSED"
    except Failed as exc:
        reason, run.private["failure"] = exc.code, exc.facts
    except Exception as exc:  # noqa: BLE001 - the primary failure is the verdict; its traceback stays private
        reason, error_at, run.private["error"] = "smoke_error", _where(exc), traceback.format_exc()
    run.cleanup(complete=verdict == "PASSED")
    if verdict == "PASSED" and run.checks["cleanup_confirmed"] is not True:
        verdict, reason = "FAILED", "cleanup_unconfirmed"
    if runtime is not None and run.root is not None and verdict != "PASSED":
        runtime["retain_tree"](run.root, "win5361 failed or cleanup not confirmed")
    private = {"checks": run.checks, "observed": run.observed, "counts": run.counts, "private": run.private}
    (run.out / "private" / "witness.json").write_text(json.dumps(private, indent=1, default=str), encoding="utf-8")
    run.publish(verdict, reason, error_at)
    print(json.dumps({"verdict": verdict, "reason": reason, "stage": run.stage}), flush=True)
    return 0 if verdict == "PASSED" else 1

if __name__ == "__main__":
    raise SystemExit(main())
