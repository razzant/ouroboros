"""Local llama-cpp-python server lifecycle, download, and health manager."""

from __future__ import annotations

import logging
import os
import pathlib
import re
import subprocess
import sys
import threading
import time
from contextvars import ContextVar
from typing import Any, Callable, Dict, Optional

from ouroboros import local_model_checkpoints
from ouroboros import local_model_launch  # its runtime_install_offer is read when asked, as the status route reads it
from ouroboros.local_model_launch import (
    GPU_PROBE, PROCESSOR_NOTE, SKIP_GPU_STEP, LaunchUnderway, _get_install_command, _get_install_env, _get_runtime_hint,
    exit_words, gpu_start_failed, launch_checked_model, loader_line, loader_refusal, local_model_settings,
    names_a_local_file, on_processor, runtime_load_error, runtime_missing_words, served_gpu_layers, server_popen_kwargs,
)
from ouroboros.platform_layer import (
    IS_WINDOWS, direct_python_command, terminate_process_tree, kill_process_tree, job_has_running_member,
    subprocess_new_group_kwargs, subprocess_hidden_kwargs,
)

log = logging.getLogger(__name__)

_LOCAL_MODEL_DEFAULT_PORT = 8766
# start_server appends this pair last, so a model path cannot supply it.
_SERVING_CONTEXT_ARGV_RE = re.compile(r"\s--n_ctx[ =](\d+)$")
# start_server places the artifact first: `--model <path> --port <port>`.
_SERVING_MODEL_ARGV_RE = re.compile(r"\s--model (.+?) --port (\d+)(?:\s|$)")
# huggingface_hub's cache layout: <cache>/models--<org>--<repo>/snapshots/<revision>/<path in repo>.
_HF_CACHE_PATH_RE = re.compile(r"[/\\]models--([^/\\]+)[/\\]snapshots[/\\][^/\\]+[/\\](.+)$")
# An install's own import check: its worker's ``check_runtime`` call runs in a context holding this report, which that
# call fills with why the check failed and never publishes. Ownership is the call's, never inferred from a runtime
# status a Stop may move meanwhile.
_INSTALL_CHECK: ContextVar[Optional[list]] = ContextVar("local_model_install_check", default=None)


def local_dispatch_port() -> int:
    return int(os.environ.get("LOCAL_MODEL_PORT", _LOCAL_MODEL_DEFAULT_PORT))


def configured_local_model(settings: dict) -> tuple[str, str, str] | None:
    """The selectable built-in model's display id, source and file as configured, without loading the model."""
    source = str(settings.get("LOCAL_MODEL_SOURCE") or "").strip()
    if not source:
        return None
    filename = str(settings.get("LOCAL_MODEL_FILENAME") or "").strip()
    name = (filename or source).replace("\\", "/").rstrip("/").rsplit("/", 1)[-1] or source
    return name, source, filename


def local_artifact_key(source: str = "", filename: str = "", *, model_path: str = "") -> str:
    """One identity for a configured artifact and the file ``download_model`` serves for it.

    A local file is its expanded path (the filename is unused there); a Hugging Face artifact is
    ``hf:<repo>:<repo-relative path>`` from settings or its cache path. Basename selections
    use the downloader's metadata resolver, never infer equivalence by dropping subfolders.
    This resolves metadata only; it never downloads an artifact."""
    if model_path:
        cached = _HF_CACHE_PATH_RE.search(str(model_path))
        return (f"hf:{cached.group(1).replace('--', '/')}:{cached.group(2).replace(chr(92), '/')}"
                if cached else os.path.expanduser(str(model_path)))
    source, filename = str(source or "").strip(), str(filename or "").strip()
    if not source or names_a_local_file(source) or os.path.isfile(source):
        return os.path.expanduser(source)
    filename = filename.replace(chr(92), '/')
    resolved = LocalModelManager._resolve_hf_path(source, filename) if filename else filename
    return f"hf:{source}:{resolved}"


def missing_repo_filename(source: str, filename: str = "") -> str:
    """Why these fields cannot start a model before anything runs: a Hugging Face repository named without the file to
    serve from it; "" for a local file (it needs no filename, a Windows drive or UNC path included), a named file or no
    source."""
    source = str(source or "").strip()
    if not source or str(filename or "").strip() or names_a_local_file(source) or os.path.isfile(source):
        return ""
    return ("filename is required when source is a HuggingFace repo ID. "
            "Example: filename='model-Q4_K_M.gguf' or 'quant/model-00001-of-00003.gguf'")


# What the owned server imports at start (``local_model_server`` runs ``llama_cpp.server``).
RUNTIME_PROBE = "import llama_cpp, llama_cpp.server.app"

def _with_hidden_subprocess(kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Add platform hidden-window flags to subprocess kwargs."""
    hidden = subprocess_hidden_kwargs()
    if hidden:
        kwargs = dict(kwargs)
        existing = kwargs.get("creationflags", 0)
        kwargs["creationflags"] = existing | hidden.get("creationflags", 0)
    return kwargs


def _run_runtime_probe(script: str = RUNTIME_PROBE) -> subprocess.CompletedProcess:
    """The server application's import probe, shared by the runtime check and start_server; ``GPU_PROBE`` too."""
    return subprocess.run(
        [sys.executable, "-c", script],
        **_with_hidden_subprocess({"capture_output": True, "text": True, "timeout": 15}),
    )


def _read_tail(stream, limit: int, publish: Optional[Callable[[bytes, bytes], None]] = None) -> bytes:
    """Read a pipe to EOF, retaining only its last ``limit`` bytes; ``publish`` gets that tail and the bytes just read
    after every read."""
    buf = b""
    try:
        while chunk := os.read(stream.fileno(), 4096):
            buf = (buf + chunk)[-limit:]
            if publish is not None:
                publish(buf, chunk)
    except Exception:
        pass
    return buf


# How long an exited installer's output may stay open: whatever still holds the pipe (outside its Job, or with no Job to
# end it) can keep it open as long as it runs, and the launch must not wait for that.
_OUTPUT_GRACE = 5


def _drain_aside(stream) -> Callable[[float], tuple[bytes, bool]]:
    """Drain ``stream`` on a thread of its own, keeping its last 4096 bytes. The returned call waits up to its seconds
    for the output's end and answers the tail read so far and whether the end came: a writer that outlives the
    installer keeps only that thread, never the worker that holds the launch."""
    tail = [b""]
    drain = threading.Thread(target=_read_tail, args=(stream, 4096, lambda buf, _chunk: tail.__setitem__(0, buf)),
                             daemon=True, name="llama-install-drain")
    drain.start()

    def collect(grace: float) -> tuple[bytes, bool]:
        drain.join(grace)
        return tail[0], not drain.is_alive()
    return collect


def _process_job(proc):
    return getattr(proc, "__dict__", {}).get("_ouroboros_job")


def _tree_runs(proc) -> bool | None:
    """Whether a tracked Job has live members; None if unreadable. Without a Job there is nothing to poll, which
    does not prove what a Windows installer started has exited."""
    job = _process_job(proc)
    return job_has_running_member(job) if job is not None else False


# What a Stop saw of an installer it could not confirm ended: something still running, or no read that could tell.
_INSTALL_OUTLIVED = "The local runtime installer did not stop when it was killed"
_INSTALL_UNCONFIRMED = "Could not confirm that all local runtime installer processes stopped"


_manager: Optional[LocalModelManager] = None
_manager_lock = threading.Lock()


def get_manager(*, create: bool = True) -> Optional[LocalModelManager]:
    global _manager
    if _manager is not None or not create:
        return _manager
    with _manager_lock:
        if _manager is None:
            _manager = LocalModelManager()
        return _manager


class LocalModelManager:
    """Lifecycle manager for a llama-cpp-python server subprocess."""

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen] = None
        self._service_binding: Optional[dict] = None
        self._model_launch: Optional[dict] = None
        self._install_proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._status = "offline"
        self._error: Optional[str] = None
        self._last_exit: tuple[str, str] | None = None  # full error object and its short status for the same exit
        self._model_refused = False  # the loader could not read the model file the last start ended on
        self._loader_said = b""  # the last loader line of the current server's stderr (``loader_line``)
        self._model_path: Optional[str] = None
        self._port: int = _LOCAL_MODEL_DEFAULT_PORT
        self._context_length: int = 0

        self._serving_context_length: int = 0
        self._measurement_route: bool = False
        self._served_gpu_layers: Optional[int] = 0  # the --n_gpu_layers the current launch passed (None: CONFIG_FILE's)
        self._gpu_note: str = ""  # why that launch keeps a requested -1 on the processor
        self._launch_cmd: list = []  # the command line of that launch, for its one processor start
        self._model_name: str = ""
        self._launch_settings: dict = {}
        self._applied_settings: dict = {}
        self._download_progress: float = 0.0
        self._stderr_buf: bytes = b""
        self._stderr_thread: Optional[threading.Thread] = None
        # Runtime (llama-cpp-python) install state
        self._runtime_status: str = "unknown"  # unknown | ok | missing | installing | install_ok | install_error
        self._runtime_load_error: str = ""  # what a missing runtime's import check observed (``runtime_load_error``)
        self._runtime_check_error: str = ""  # why that check itself did not run or finish: nothing is known of it
        self._runtime_install_log: str = ""
        self._pending_start: dict | None = None  # click-time settings, until spawn, cancellation or failure
        self._started_after_install = False
        self._install_updated = False  # the last install's pip upgraded an installed runtime to the newest release
        self._install_generation: int = 0
        self._install_running = False  # an accepted install's worker holds the launch claim until it ends
        self._install_cancelled = threading.Event()
        self._panic_requested = False
        self._stopping: set = set()  # children a stop detached and still awaits: Panic's request reaches them
        self._stop_pending: Optional[subprocess.Popen] = None  # the server a Stop ends: the manager's until it exits
        self._starting: Optional[subprocess.Popen] = None  # the server whose start its health wait settles (A5)
        self._launch_claim = threading.Lock()  # one launch at a time: Start and autostart hold it to its start (A5)

    def get_status(self) -> str:
        if self._install_running and self._install_cancelled.is_set():
            return "stopping"  # a stopped install's worker still ends its pip, import check or file transfer
        proc = self._proc
        # A start's end is its health wait's to record (and to start again on the processor), never a status read's.
        if proc is not None and proc is not self._starting and self._status != "loading" and proc.poll() is not None:
            self._record_process_exit(proc)
        return self._status

    def _panicked(self) -> bool:
        """An accepted Panic, also one that found no manager here to ask."""
        from ouroboros.server_control import panic_termination_requested

        return self._panic_requested or panic_termination_requested()

    def claim_launch(self) -> bool:
        """Reserve the model through its start. Another launch, installation, running server or a Panic refuses
        immediately."""
        if self._panicked() or not self._launch_claim.acquire(blocking=False):
            return False
        # An install keeps its own state and its one pip: a launch would probe the runtime pip is replacing.
        if self._runtime_status != "installing" and self.get_status() not in ("ready", "downloading", "loading"):
            return True
        self._launch_claim.release()
        return False

    def release_launch(self) -> None:
        self._launch_claim.release()

    def _record_process_exit(self, proc: Optional[subprocess.Popen]) -> None:
        """The one record of an exited server, written only while ``proc`` is still the manager's (after a stop or a
        newer start nothing is): its code, the log its own drain read, for a start the words of ``exit_words`` and
        whether its loader could not read the file (``loader_refusal``). Only a start, recorded by its health wait,
        waits for that drain (0.5 s at most); a later end, read on the event loop, keeps the log already read. An Auto
        start whose GPU start failed (``gpu_start_failed``) starts once more on the processor, its reason in
        ``gpu.note``: that right is this server's own start (``_starting``), whatever the status says meanwhile. The
        end of a server a Stop is ending is that Stop's (``stop_server``)."""
        with self._lock:
            if proc is None or self._proc is not proc or proc is self._stop_pending:
                return
            drain, starting = self._stderr_thread, proc is self._starting
        if starting and drain is not None:
            drain.join(timeout=0.5)  # the drain keeps the log only once it reads the end of the pipe
        with self._lock:
            if self._proc is not proc or proc is self._stop_pending:
                return
            code, log_text = getattr(proc, "returncode", "?"), self._stderr_buf.decode("utf-8", "replace")
            said = self._loader_said.decode("utf-8", "replace")
            self._proc = None
            auto = self._launch_settings.get("LOCAL_MODEL_N_GPU_LAYERS") == -1
            if not (starting and auto and self._served_gpu_layers and not self._panic_requested
                    and gpu_start_failed(log_text)):
                self._model_refused = starting and bool(loader_refusal(log_text, said))
                self._last_exit = exit_words(code, log_text, self._served_gpu_layers, starting=starting, said=said)
                self._error = self._last_exit[0]
                self._status = "error"  # an owner's number, a processor start, a Panic, an end not the GPU's
                self._gpu_note = self._gpu_note.removesuffix(SKIP_GPU_STEP)  # an ended start needs no next step
                return
            self._served_gpu_layers, self._gpu_note = 0, PROCESSOR_NOTE
            log.warning("Local model GPU start failed (code %s); starting on the processor: %s", code,
                        log_text.strip()[-300:])
            try:
                proc = self._spawn(on_processor(self._launch_cmd))
            except RuntimeError:  # its error stands; no processor start follows to skip a GPU attempt for
                self._gpu_note = self._gpu_note.removesuffix(SKIP_GPU_STEP)
                return
        self._watch(proc)

    @property
    def port(self) -> int:
        return self._port

    @property
    def is_running(self) -> bool:
        return self.get_status() == "ready"

    def status_dict(self) -> Dict[str, Any]:
        status = self.get_status()
        runtime = self._runtime_status
        if status == "error" and self._model_refused and runtime == "ok":  # an install's own state outranks it
            # Only the newest release refusing the file leaves no update to try: after a first install, of the verified
            # version, the refusal is the plain one, and its update is offered.
            updated = self._started_after_install and self._install_updated
            runtime = "model_refused_after_update" if updated else "model_refused"
        return {
            "status": status,
            "error": self._error,
            **({"error_summary": self._last_exit[1]} if self._last_exit and self._error is self._last_exit[0] else {}),
            "model_path": self._model_path,
            "model_name": self._model_name,
            "context_length": self._context_length,
            "port": self._port,
            "download_progress": self._download_progress,
            "gpu": {"layers": self._served_gpu_layers, "note": self._gpu_note},
            "runtime_status": runtime,
            "runtime_load_error": self._runtime_load_error if runtime == "missing" else "",
            "runtime_check_error": self._runtime_check_error if runtime == "missing" else "",
            "runtime_install_log": self._runtime_install_log[-500:] if self._runtime_install_log else "",
            # The installed llama-cpp-python ("" when none is) and the one Ouroboros's checks run against.
            "runtime_package_version": local_model_launch.installed_runtime_version(),
            "runtime_verified_version": local_model_launch.VERIFIED_RUNTIME_VERSION,
            "started_after_install": self._started_after_install,  # the last start was the one an install asked for
            "pending_start": None if self._install_cancelled.is_set() else self._pending_start,
            # A process this manager started is still its own, also one a Stop could not end: Stop can be pressed again.
            "stoppable": self._proc is not None or self._install_proc is not None or bool(self._kept_installers()),
            "config_file_override": bool(os.environ.get("CONFIG_FILE")),
        }

    def settings_application(self, settings: dict) -> dict:
        """A ready owned process applies its captured inputs; other states do not."""
        desired = local_model_settings(settings)
        status = self.get_status()  # read before the lock: an exited server's record takes it itself
        applied = {}
        if status == "ready":  # only a ready server's inputs are read: a loading start's probes hold the lock (N3)
            with self._lock:
                applied = dict(self._applied_settings)
        pending = sorted(key for key in desired if key in applied and desired[key] != applied[key])
        unknown = sorted(set(desired) - set(applied)) if status == "ready" else []
        if pending:
            action = "Stop, then Start" if desired["LOCAL_MODEL_SOURCE"] else "Stop"
            summary = f"Saved local model settings differ from the running model. Use {action} to apply them."
        elif status != "ready" and desired["LOCAL_MODEL_SOURCE"]:
            summary = "Local model settings are not applied to a ready model. Use the local model controls to start it."
        elif unknown:
            summary = "Some running local model settings were not reported."
        else:
            summary = ""
        return {"status": status, "pending_keys": pending, "unknown_keys": unknown, "summary": summary}

    def check_runtime(self, *, only_if_unknown: bool = False) -> bool:
        """Probe the server import. An overlapping install owns its outcome, even after the probe returns: while an
        install's worker holds the launch, a stopped one too (its pip may still be replacing the runtime), no check
        publishes, and a status read's check (``only_if_unknown``) does not run, so the runtime stays unknown for the
        first read after the worker ends. That worker's own check (``_INSTALL_CHECK``) tells only its caller what it
        observed, whatever a Stop did to the status meanwhile."""
        own = _INSTALL_CHECK.get()
        with self._lock:
            if only_if_unknown and (self._runtime_status != "unknown" or self._install_running):
                return self._runtime_status in ("ok", "install_ok")
            generation = None if self._runtime_status == "installing" else self._install_generation
        try:
            probe = _run_runtime_probe()
            imports, load_error, check_error = probe.returncode == 0, runtime_load_error(probe), ""
            said = str(probe.stderr or probe.stdout or "").strip()
            last = said.splitlines()[-1].strip() if said else f"exit code {probe.returncode}"
        except Exception as exc:  # no answer (a timeout, a process that could not start): not that it is missing
            log.warning("Runtime check failed: %s", exc)
            imports, load_error, check_error, last = False, "", f"{type(exc).__name__}: {exc}", ""
        if own is not None:  # why it did not finish, else the last line the failed import said: that install's log
            own.append((check_error, last))
            return imports
        with self._lock:
            if (self._install_generation == generation and self._runtime_status != "installing"
                    and not self._install_running and (not only_if_unknown or self._runtime_status == "unknown")):
                self._model_refused = False
                self._runtime_status = "ok" if imports else "missing"
                self._runtime_load_error = "" if imports else load_error
                self._runtime_check_error = check_error
        return imports

    def _record_unusable_runtime(self, offer: str, load_error: str, check_error: str) -> Dict[str, str]:
        """The one record of a runtime an import check could not use, left alike by Start, autostart and a start that
        checks it itself (the caller holds the lock): the runtime is missing with what the check observed (an
        install's own state stands), and the model is in error in ``runtime_missing_words`` for ``offer``. Returns
        those facts for Start's 412, with the pip line Settings runs only where this server offers it and the check
        answered: a runtime that could not be checked is checked again, never upgraded on a guess."""
        if self._runtime_status != "installing":
            self._runtime_status = "missing"
            self._runtime_load_error, self._runtime_check_error = load_error, check_error
        message = runtime_missing_words(offer, load_error, check_error)
        self._status, self._error = "error", message
        return {"message": message, "runtime_install": offer, "runtime_load_error": load_error,
                "runtime_check_error": check_error,
                "hint": _get_runtime_hint() if offer == "offered" and not check_error else ""}

    def runtime_unusable(self) -> Dict[str, str]:
        """After ``check_runtime`` answered False to a launch holding the claim: its record of what that check
        observed (``_record_unusable_runtime``), none of the last start's error."""
        offer = local_model_launch.runtime_install_offer()  # the deployment policy is read before the lock
        with self._lock:
            return self._record_unusable_runtime(offer, self._runtime_load_error, self._runtime_check_error)

    def install_runtime(self, launch: dict | None = None) -> bool:
        """The accepted worker holds the normal launch claim through install, verification and optional start."""
        if not self._launch_claim.acquire(blocking=False):
            if not self._install_cancelled.is_set() and (self._runtime_status == "installing" or self._pending_start):
                return False
            if self.get_status() == "stopping":
                raise LaunchUnderway("The local model is stopping. Try again when it has stopped.")
            raise LaunchUnderway("The local model is starting or running. Stop it first.")
        try:
            status, proc = self.get_status(), self._proc
            if status in ("ready", "downloading", "loading") or (proc is not None and proc.poll() is None):
                raise LaunchUnderway("The local model is starting or running. Stop it first.")
            with self._lock:
                self._install_cancelled.clear()
                if self._panicked():
                    self._install_cancelled.set()
                    raise RuntimeError("Local runtime install cancelled by Panic")
                self._model_refused = False
                if self._status == "error":  # the install's own state replaces the last start's error
                    self._go_offline()
                self._runtime_status, self._runtime_install_log = "installing", ""
                self._pending_start = dict(launch) if launch else None
                self._install_generation += 1
                self._install_running = True
            threading.Thread(target=self._install_and_start, daemon=True, name="llama-install").start()
        except BaseException:
            with self._lock:
                self._pending_start, self._install_running = None, False
                if self._runtime_status == "installing":
                    self._runtime_status, self._runtime_install_log = "install_error", "Could not start the installer."
            self.release_launch()
            raise
        return True

    def _install_and_start(self) -> None:
        try:
            if not self._run_install():
                return
            with self._lock:
                launch = self._pending_start
                if launch is None or self._install_cancelled.is_set():
                    return
            launch_checked_model(self, launch, after_install=True)
        except Exception as exc:
            with self._lock:
                if not self._install_cancelled.is_set() and self._status != "error":
                    self._status, self._error = "error", str(exc)
        finally:
            with self._lock:  # a read sees "stopping" until the claim is free, and the next install waits for this
                if self._status == "downloading" and self._install_cancelled.is_set():
                    self._go_offline()
                self._pending_start = None
                self.release_launch()
                self._install_running = False

    def _run_install(self) -> bool:
        """Only a successful exit and this worker's successful import probe authorize the optional start."""
        if self._install_cancelled.is_set():
            return False

        try:
            cmd, env = _get_install_command(), _get_install_env()
            self._install_updated = "--upgrade" in cmd  # what this install asks pip for: the newest, or the verified one
            log.info("Installing llama-cpp-python: %s", " ".join(cmd))
            kwargs = _with_hidden_subprocess({
                "stdout": subprocess.PIPE,
                "stderr": subprocess.STDOUT,
                "stdin": subprocess.DEVNULL,
                **subprocess_new_group_kwargs(),  # stopping the install signals its tree, never this server (#2353)
            })
            if IS_WINDOWS:  # born into a Job of its own: a Stop ends what pip starts (a compiler) and sees it end
                from ouroboros.tools.shell_process import contained_popen
                proc = contained_popen(subprocess.Popen, cmd, env=env, **kwargs)
            else:
                proc = subprocess.Popen(cmd, env=env, **kwargs)
            self._install_proc = proc

            # A Stop that ran during Popen never saw this child. It ends as a Stop ends the installer it sees (a signal,
            # then a kill after the grace) and stays the install's until its exit is seen: ``stoppable``, so another
            # Stop signals it again, and within Panic's reach. Its pipe drains aside, so a blocked write cannot keep it.
            if self._install_cancelled.is_set():
                self._stopping.add(proc)
                if proc.stdout:
                    threading.Thread(target=_read_tail, args=(proc.stdout, 4096), daemon=True,
                                     name="llama-install-drain").start()
                self._end_install(proc)
                self._reap_install(proc)  # one that outlived the kill is still the install's: a later Stop signals it
                with self._lock:
                    if self._install_proc is proc:
                        self._install_proc = None
                return False
            # Here too: an output something holds open after pip's exit keeps the drain, never the worker, which waits
            # for its end a bounded while (``_drain_aside``) with the installer still published to Stop and Panic.
            collect = _drain_aside(proc.stdout) if proc.stdout else None
            self._reap_install(proc)
            grace = 0 if self._install_cancelled.is_set() else _OUTPUT_GRACE  # a stopped one publishes no log
            output_bytes, ended = collect(grace) if collect else (b"", True)
            # Retired under the lock a Stop cancels and reads it with. Panic sets the cancellation before it reads the
            # installer, so one seen here may not have read it yet: it joins ``_stopping`` first, which only an observed
            # settlement leaves (``_forget_settled``), and its Job keeps the custody of a stop before pip's exit.
            with self._lock:
                if not (stopped := self._install_cancelled.is_set()):
                    self._install_proc = None
                else:
                    self._stopping.add(proc)
            if stopped:
                self._reap_install(proc)
                self._install_proc = None
            output = output_bytes.decode("utf-8", errors="replace")
            if not ended and grace:  # what it wrote last may be missing; its exit still ends the install
                log.warning("llama-cpp-python installer exited (code %s) but its output stayed open", proc.returncode)
                output += (f"\nThe installer exited, but its output stayed open for {_OUTPUT_GRACE} s; "
                           "its last lines may be missing.")
            report: list = []  # this install's own import check, its alone (``_INSTALL_CHECK``)
            own = _INSTALL_CHECK.set(report)
            try:
                verified = proc.returncode == 0 and not self._install_cancelled.is_set() and self.check_runtime()
            finally:
                _INSTALL_CHECK.reset(own)
            if proc.returncode == 0 and not verified:  # what that check observed
                unfinished, said = report[-1] if report else ("", "")
                output += (f"\nInstall succeeded, but its import check did not finish: {unfinished}" if unfinished
                           else f"\nInstall succeeded, but the runtime still fails to import: {said}" if said
                           else "\nInstall succeeded but import still fails.")
        except Exception as exc:
            self._install_proc = None
            verified, output = False, str(exc)
        with self._lock:
            if self._install_cancelled.is_set():
                return False
            if verified and self._pending_start is not None:
                self._runtime_status, self._status, self._error = "ok", "downloading", None
                self._download_progress = 0.0
            else:
                self._pending_start = None
                self._runtime_status = "install_ok" if verified else "install_error"
            self._runtime_install_log = output
            return verified

    @staticmethod
    def _resolve_hf_path(source: str, filename: str) -> str:
        """Resolve omitted HF subfolders; fail open so original errors propagate."""
        if "/" in filename:
            return filename
        try:
            from huggingface_hub import list_repo_files
            all_paths = list(list_repo_files(source))
        except Exception:
            return filename  # fail-open: caller will get the original 404 error
        matches = [p for p in all_paths if p.endswith("/" + filename) or p == filename]
        if not matches:
            return filename
        if len(matches) > 1:
            paths_str = "\n  ".join(matches)
            raise ValueError(
                f"Ambiguous filename '{filename}' in repo '{source}' — found in multiple locations:\n"
                f"  {paths_str}\n"
                f"Specify the full path including subfolder, "
                f"e.g. '{matches[0]}'"
            )
        resolved = matches[0]
        if resolved != filename:
            log.info(
                "Auto-resolved HF path: '%s' → '%s' (subfolder detected automatically)",
                filename, resolved,
            )
        return resolved

    @staticmethod
    def _normalize_hf_filename(filename: str):
        """Split an HF filename into (subfolder, basename)."""
        filename = filename.strip()
        if "/" in filename:
            subfolder, basename = filename.rsplit("/", 1)
            return subfolder.strip() or None, basename.strip()
        return None, filename

    @staticmethod
    def _detect_shard_info(basename: str):
        """Return split-GGUF shard metadata, preserving original digit widths."""
        import re
        m = re.match(r"^(.*?)-(\d+)-of-(\d+)(\.gguf)$", basename, re.IGNORECASE)
        if m:
            prefix, shard_str, total_str, suffix = m.groups()
            shard_num = int(shard_str)
            total_shards = int(total_str)
            if total_shards >= 1 and 1 <= shard_num <= total_shards:
                return prefix, shard_num, total_shards, len(shard_str), len(total_str), suffix
        return None

    @staticmethod
    def _all_shard_basenames(
        prefix: str,
        total_shards: int,
        suffix: str,
        shard_width: int = 5,
        total_width: int = 5,
    ):
        """Yield split-GGUF shard basenames using the original digit widths."""
        for i in range(1, total_shards + 1):
            yield f"{prefix}-{str(i).zfill(shard_width)}-of-{str(total_shards).zfill(total_width)}{suffix}"

    def download_model(
        self,
        source: str,
        filename: str = "",
        progress_cb: Optional[Callable[[float], None]] = None,
        *, after_install: bool = False,
    ) -> str:
        """Resolve/download a .gguf; split GGUFs download all shards from shard 1. A failure to find or fetch the file
        is this launch's status and error (none of the last start's stays); one while a server runs is that server's."""
        if self._proc is not None and self._proc.poll() is None:  # the status stays that launch's own (Astra r6 A5)
            raise RuntimeError("The local model is already starting or running. Stop it first.")
        with self._lock:
            self._started_after_install = after_install  # also of a start that ends here, before the server starts
        try:
            return self._find_or_fetch(source, filename, progress_cb, after_install)
        except Exception as e:
            with self._lock:
                if not (after_install and self._install_cancelled.is_set()) and self._error != f"Download failed: {e}":
                    self._status, self._error = "error", str(e)
            raise

    def _find_or_fetch(self, source: str, filename: str, progress_cb: Optional[Callable[[float], None]],
                       after_install: bool) -> str:
        if os.path.isfile(source):
            log.info("Using local model file: %s", source)
            return source

        if names_a_local_file(source):  # a path, also a Windows one: its absence is no repository without a filename
            expanded = os.path.expanduser(source)
            if os.path.isfile(expanded):
                return expanded
            raise FileNotFoundError(f"Local model file not found: {expanded}")

        try:
            from huggingface_hub import hf_hub_download
            from tqdm.auto import tqdm as _base_tqdm
        except ImportError:
            raise RuntimeError(
                "huggingface_hub is required for downloading models. "
                "Install with: pip install huggingface_hub"
            )

        if refusal := missing_repo_filename(source, filename):
            raise ValueError(refusal)

        # Common UX fix: resolve basename-only HF shard filenames to subfolders.
        if after_install and self._install_cancelled.is_set():
            raise RuntimeError("Local model start cancelled")
        filename = self._resolve_hf_path(source, filename)

        subfolder, basename = self._normalize_hf_filename(filename)
        shard_info = self._detect_shard_info(basename)

        if shard_info is not None:
            _prefix, shard_num, total_shards, _shard_w, _total_w, _suffix = shard_info
            if shard_num != 1:
                first_basename = next(self._all_shard_basenames(_prefix, total_shards, _suffix, _shard_w, _total_w))
                first_filename = f"{subfolder}/{first_basename}" if subfolder else first_basename
                raise ValueError(
                    f"Split GGUF: shard {shard_num} of {total_shards} specified. "
                    f"Please use the first shard to start the server. "
                    f"Change filename to: '{first_filename}'"
                )

        with self._lock:
            if after_install and self._install_cancelled.is_set():
                raise RuntimeError("Local model start cancelled")
            self._status, self._download_progress = "downloading", 0.0
        log.info("Downloading %s/%s from HuggingFace...", source, filename)

        # For split GGUFs, report global progress across all shards.
        manager_ref = self

        def _make_progress_tqdm(shard_index: int, total_shards_count: int):
            class _ProgressTqdm(_base_tqdm):
                def update(self, n=1):
                    result = super().update(n)
                    try:
                        if self.total and self.total > 0:
                            file_fraction = min(self.n / self.total, 1.0)
                            global_fraction = (shard_index - 1 + file_fraction) / total_shards_count
                            manager_ref._download_progress = global_fraction
                            if progress_cb is not None:
                                progress_cb(global_fraction)
                    except Exception:
                        pass
                    return result
            return _ProgressTqdm

        try:
            total = total_shards if shard_info else 1
            files = self._all_shard_basenames(_prefix, total, _suffix, _shard_w, _total_w) if shard_info else (basename,)
            for idx, name in enumerate(files, start=1):
                if after_install and self._install_cancelled.is_set():
                    raise RuntimeError("Local model start cancelled")
                log.info("Downloading file %d/%d: %s/%s", idx, total, subfolder or "", name)
                fetched = hf_hub_download(repo_id=source, filename=name, subfolder=subfolder or None,
                                          resume_download=True, tqdm_class=_make_progress_tqdm(idx, total))
                if idx == 1:
                    path = fetched

            self._download_progress = 1.0
            if progress_cb:
                progress_cb(1.0)
            log.info("Model downloaded to: %s", path)
            return path
        except Exception as e:
            with self._lock:
                if not (after_install and self._install_cancelled.is_set()):
                    self._status, self._error = "error", f"Download failed: {e}"
            raise

    def start_server(
        self,
        model_path: str,
        port: int = _LOCAL_MODEL_DEFAULT_PORT,
        n_gpu_layers: int = -1,
        n_ctx: int = 0,
        chat_format: str = "",
        source: str | None = None,
        filename: str | None = None,
        runtime_checked: bool = False,
        after_install: bool = False,
    ) -> None:
        """Start the server; rechecks the runtime before Popen unless its caller just did (``runtime_checked``)."""
        with self._lock:
            if self._panicked():
                raise RuntimeError("Local model startup cancelled by Panic")
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("Local model server is already running")

            if after_install and self._install_cancelled.is_set():
                raise RuntimeError("Local model start cancelled")
            self._started_after_install = after_install
            self._model_path = model_path
            self._status, self._error, self._model_refused = "loading", None, False
            self._served_gpu_layers, self._gpu_note = 0, ""  # nothing of an earlier launch shows while this one starts
            launch = local_model_settings({"LOCAL_MODEL_SOURCE": source, "LOCAL_MODEL_FILENAME": filename,
                "LOCAL_MODEL_PORT": port, "LOCAL_MODEL_N_GPU_LAYERS": n_gpu_layers,
                "LOCAL_MODEL_CONTEXT_LENGTH": n_ctx, "LOCAL_MODEL_CHAT_FORMAT": chat_format})
            self._launch_settings = {key: value for key, value in launch.items()
                                    if not ((key == "LOCAL_MODEL_SOURCE" and source is None)
                                            or (key == "LOCAL_MODEL_FILENAME" and filename is None))}
            self._applied_settings = {}
            self._port = port = launch["LOCAL_MODEL_PORT"]
            n_gpu_layers, chat_format = launch["LOCAL_MODEL_N_GPU_LAYERS"], launch["LOCAL_MODEL_CHAT_FORMAT"]
            effective_ctx = launch["LOCAL_MODEL_CONTEXT_LENGTH"]
            self._context_length = effective_ctx

            self._serving_context_length = effective_ctx
            self._measurement_route = True

            try:
                probe = None if runtime_checked else _run_runtime_probe()
            except Exception as exc:  # the check did not run or finish: it says nothing of the runtime
                offer = local_model_launch.runtime_install_offer()
                self._record_unusable_runtime(offer, "", f"{type(exc).__name__}: {exc}")
                raise RuntimeError(self._error) from exc
            if probe is not None and probe.returncode != 0:  # the words Start and autostart leave, Details beside them
                self._record_unusable_runtime(local_model_launch.runtime_install_offer(), runtime_load_error(probe), "")
                raise RuntimeError(self._error)

            # The applied settings keep the configured value; the command line carries what this runtime can serve.
            if os.environ.get("CONFIG_FILE"):  # the vendor takes the server from that file: nothing to check or retry
                self._served_gpu_layers = None
            else:
                self._served_gpu_layers, self._gpu_note = served_gpu_layers(
                    n_gpu_layers, lambda: _run_runtime_probe(GPU_PROBE))
            if self._gpu_note:
                log.warning("Local model runs on the processor: %s", self._gpu_note)
            cmd = [
                sys.executable, local_model_launch.RUN_OWN_MODULE, "ouroboros.local_model_server",
                "--model", model_path,
                "--port", str(port),
                "--n_gpu_layers", str(n_gpu_layers if self._served_gpu_layers is None else self._served_gpu_layers),
            ]
            if chat_format:
                cmd.extend(["--chat_format", chat_format])
            cmd.extend(["--n_ctx", str(effective_ctx)])

            if after_install:
                if self._install_cancelled.is_set():
                    raise RuntimeError("Local model start cancelled")
                self._pending_start = None
            proc = self._spawn(cmd)
        self._watch(proc)

    def _spawn(self, cmd: list) -> subprocess.Popen:
        """Start the server ``cmd`` names and its stderr drain, published together; the caller holds the lock."""
        log.info("Starting local model server: %s", " ".join(cmd))
        try:
            kwargs = server_popen_kwargs(self._port)
            argv, launcher_env = direct_python_command(cmd)
            # The memory the built-in model may keep for its saved states (``local_model_checkpoints``; 0 is off).
            kwargs["env"] = local_model_checkpoints.with_cache_limit({**kwargs["env"], **launcher_env})
            # Bind the owner's selection to the file the downloader actually handed this launch, even when it
            # resolved an HF subfolder. CONFIG_FILE owns the vendor's model instead of argv and proves no such link.
            selection = configured_local_model(self._launch_settings)
            model_path = cmd[4] if len(cmd) > 4 and cmd[2:4] == ["ouroboros.local_model_server", "--model"] else ""
            self._model_launch = ({"selection": list(selection), "artifact": local_artifact_key(model_path=model_path)}
                                  if selection and model_path and not kwargs["env"].get("CONFIG_FILE") else None)
            self._proc = proc = subprocess.Popen(argv, **_with_hidden_subprocess(kwargs))
        except OSError as error:  # no interpreter, or no memory or file handles for one more process
            self._proc, self._status = None, "error"
            self._error = ("Python executable not found. Cannot start local model server."
                           if isinstance(error, FileNotFoundError)
                           else f"Could not start the local model server: {error}")
            raise RuntimeError(self._error) from error
        self._starting = proc  # its health wait records its end, and only that end may start it on the processor
        if self._panicked():
            self.panic_stop(request_only=True)
        try:  # the session's custody row; one that cannot be written never stops the start
            from ouroboros.config import DATA_DIR
            from ouroboros.process_custody import record_process
            record_process(pathlib.Path(DATA_DIR), pid=proc.pid, cmd=argv, purpose="local_model_server", scope="session")
        except Exception:
            log.debug("local model custody record failed", exc_info=True)
        self._launch_cmd, self._stderr_buf, self._loader_said = cmd, b"", b""
        self._stderr_thread = threading.Thread(target=self._drain_stderr, args=(proc,), daemon=True,
                                               name="local-model-stderr")
        self._stderr_thread.start()
        return proc

    def _watch(self, proc: subprocess.Popen) -> None:
        threading.Thread(target=self._wait_for_healthy, kwargs={"proc": proc}, daemon=True,
                         name="local-model-health").start()

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        """Drain this process's stderr to avoid pipe deadlock; its tail and its last loader line (``loader_line``,
        which a long traceback can push out of the tail) are kept as they are read, while the process is still the
        manager's, so an end recorded before the pipe closes keeps what the server already said."""
        line, said = b"", b""

        def keep(tail: bytes, chunk: bytes) -> None:
            nonlocal line, said
            line, said = loader_line(line, chunk, said)
            with self._lock:
                if self._proc is proc:
                    self._stderr_buf, self._loader_said = tail, said

        if proc.stderr is not None:
            _read_tail(proc.stderr, 4096, keep)

    def _wait_for_healthy(self, timeout: float = 300.0, proc: Optional[subprocess.Popen] = None) -> None:
        """Poll this launch's server (``proc``; the current one when omitted) until healthy or timed out."""
        proc = self._proc if proc is None else proc
        start = time.monotonic()  # a computer that sleeps during the load does not spend the limit asleep
        while time.monotonic() - start < timeout:
            if proc is None or self._proc is not proc:
                return  # stopped, replaced, or its end already recorded
            if proc.poll() is not None:
                self._record_process_exit(proc)  # a start's end is this wait's to record (``get_status``)
                return
            try:
                health = self.health_check()
                if health.get("ok"):
                    from ouroboros.config import DATA_DIR
                    from ouroboros.server_process import record_service_binding

                    with self._lock:
                        # The health response belongs only to this live manager
                        # generation; a concurrent stop/restart cannot publish it.
                        if proc is None or self._proc is not proc or proc is self._stop_pending:
                            return
                        if proc.poll() is not None:
                            continue  # it ended after it answered: its end is recorded, never a lasting loading (A2)
                        try:
                            self._service_binding = record_service_binding(
                                DATA_DIR, "local_model", "127.0.0.1", self._port, pid=proc.pid,
                                model_launch=self._model_launch)
                        except Exception:
                            self._service_binding = None
                            log.warning("Local model service binding unavailable; health remains ready", exc_info=True)
                        self._status, self._starting = "ready", None
                        self._applied_settings = dict(self._launch_settings)
                        self._context_length = health.get("context_length") or self._serving_context_length
                        self._model_name = health.get("model_name", "")
                    log.info(
                        "Local model server ready (ctx=%d, model=%s)",
                        self._context_length, self._model_name,
                    )
                    return
            except Exception:
                pass
            time.sleep(2.0)

        with self._lock:  # a stop's offline and a newer start keep their own state
            if proc is None or self._proc is not proc or proc is self._stop_pending:
                return
        if proc.poll() is not None:  # it ended during the last sleep: its own end, never the limit (N2)
            self._record_process_exit(proc)
            return
        self._end(proc)  # it exits (killed after the grace) while it is still the manager's: no Start meanwhile
        with self._lock:
            if self._proc is not proc or proc is self._stop_pending:
                return  # a Stop took it over
            limit = f"The local model did not become ready within {timeout:.0f} seconds"
            self._starting = None  # the limit ended its start: one that outlived the kill ends in a status read
            self._gpu_note = self._gpu_note.removesuffix(SKIP_GPU_STEP)  # an ended start needs no next step (C1, N1)
            if proc.poll() is None:  # it outlived the kill: it still holds its memory and port
                self._status, self._error = "error", f"{limit} and did not stop when it was killed."
            else:
                self._proc, self._status = None, "error"
                self._error = f"{limit}, so it was stopped. " + (  # CONFIG_FILE chose its model and window (O1)
                    f"It was started with CONFIG_FILE {os.environ.get('CONFIG_FILE')}; Ouroboros waited for it at "
                    f"127.0.0.1:{self._port}." if self._served_gpu_layers is None
                    else "Start it again, or choose a smaller model or window.")
        log.error("Local model: %s", self._error)

    def panic_stop(self, *, request_only: bool = False) -> list:
        """Signal our captured children before manager locks or cleanup waits; release, never signal, an exited one."""
        from ouroboros.platform_layer import request_process_tree_kill

        self._panic_requested = True
        self._install_cancelled.set()
        children = dict.fromkeys((self._proc, self._install_proc, *self._stopping.copy()))  # one key per child
        requests = [request_process_tree_kill(proc) for proc in children  # a snapshot: each asked once
                    if proc is not None and not self._forget_settled(proc)]  # poll() and a Job read: no wait, no lock
        if not request_only:
            self.stop_server()
        return requests

    def stop_server(self) -> Optional[str]:
        """Stop the local model server and any install; return an error when the exit could not be confirmed.
        A still-owned process stays ``stoppable``, so a later Stop can signal it again."""
        for child in self._stopping.copy():  # an earlier stop's child that exited after that stop's poll goes now
            self._forget_settled(child)

        with self._lock:
            # The cancellation and the read of what it stops are one step under the lock the worker retires pip with:
            # a worker that saw it stopped has left pip to this read, so an exit without a Job is never answered as
            # confirmed; one that retired pip first ended unstopped. Before Popen, the worker's own check after it
            # publishes pip sees this. Panic sets it at once, without the lock (``panic_stop``).
            self._install_cancelled.set()
            if self._runtime_status == "installing":
                self._runtime_status = "unknown"
            proc = self._proc
            binding, self._service_binding = self._service_binding, None
            install_proc = self._install_proc
            installers = [child for child in (install_proc, *self._kept_installers()) if child is not None]
            self._stopping.update(child for child in (install_proc, proc) if child is not None)
            if proc is None:  # a stopped install's worker shows "stopping" until it frees the claim (``get_status``)
                self._go_offline()
            else:  # it stays the manager's until it has exited: no Start meets it alive
                self._stop_pending = proc

        failures = []
        for child in installers:  # the install's pip, and an earlier installer's Job no read has seen end
            if (failure := self._end_install(child)) is None:
                with self._lock:
                    if self._install_proc is child:
                        self._install_proc = None
            else:
                failures.append(failure)
        install_failure = _INSTALL_OUTLIVED if _INSTALL_OUTLIVED in failures else next(iter(failures), None)

        if proc is None:
            return install_failure
        self._end(proc)
        with self._lock:
            if self._proc is proc and proc.poll() is None:  # it outlived the kill: it still holds its memory and port,
                # and stays this Stop's, so a late answer of its readiness check never publishes it ready (Astra r7)
                failure = "The local model server did not stop when it was killed"
                self._status, self._error = "error", f"{failure}."
                return failure
            if self._stop_pending is proc:
                self._stop_pending = None
            if self._proc is proc:
                self._go_offline()
        if binding is not None and proc.poll() is not None:
            from ouroboros.config import DATA_DIR
            from ouroboros.server_process import clear_service_binding

            clear_service_binding(DATA_DIR, "local_model", binding)
        return install_failure

    def _go_offline(self) -> None:
        """Forget the launch: no process, offline, nothing of it shown (the caller holds the lock)."""
        self._proc = None
        self._status = "offline"
        self._started_after_install = False
        self._applied_settings = {}
        self._error = None
        self._context_length = 0

        self._serving_context_length = 0
        self._measurement_route = False
        self._served_gpu_layers, self._gpu_note = 0, ""
        self._model_name = ""
        self._stderr_buf = b""

    def _end(self, proc: subprocess.Popen) -> None:
        """Signal one server's process tree and wait for it, force-killing one that does not exit."""
        log.info("Stopping local model server (pid=%s)...", proc.pid)
        terminate_process_tree(proc)
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            log.warning("Local model server did not exit, force-killing")
            kill_process_tree(proc)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        self._forget_settled(proc)

    def _end_install(self, proc: subprocess.Popen) -> Optional[str]:
        """End a stopped install's process tree (Stop's, the installer a Stop that ran during its Popen never saw, and
        a kept one, ``_kept_installers``): a signal, after 5 s a kill, which on Windows ends its own Job whatever its
        members' reads say, then up to 5 s for its end. None once that end is seen; else what was seen, something still
        running or nothing that could tell: pip's exit without a Job stops the signals to its PID, never confirms."""
        log.info("Terminating ongoing llama-cpp-python install (pid=%s)...", proc.pid)
        can_confirm = not IS_WINDOWS or _process_job(proc) is not None
        for signal_tree in (terminate_process_tree, kill_process_tree):
            if self._forget_settled(proc):
                return None if can_confirm else _INSTALL_UNCONFIRMED
            grace = time.monotonic() + 5
            try:
                signal_tree(proc)
                proc.wait(timeout=5)
            except Exception:  # not seen to exit within the grace: the kill follows, and then the answer
                pass
            while _tree_runs(proc) is not False and time.monotonic() < grace:  # bounded even if unreadable
                time.sleep(0.05)
        if self._forget_settled(proc):
            return None if can_confirm else _INSTALL_UNCONFIRMED
        return _INSTALL_OUTLIVED if proc.poll() is None or _tree_runs(proc) else _INSTALL_UNCONFIRMED

    def _reap_install(self, proc: subprocess.Popen) -> None:
        """Wait for pip's exit; after cancellation, only a Job with observed live members can keep the worker waiting.
        An unreadable Job cannot hold the launch claim forever, nor is it let go: it stays in ``_stopping``, where Panic
        and the next Stop reach it (``_kept_installers``). With no cancellation, pip's exit is enough even when its Job
        still holds an idle build helper."""
        proc.wait()
        while self._install_cancelled.is_set() and _tree_runs(proc) is True:
            time.sleep(0.2)
        if proc in self._stopping:  # reaped here: a stop whose one poll came before the exit leaves it set
            self._forget_settled(proc)

    def _kept_installers(self) -> list:
        """Stopped installers whose Job no read has seen end, after their worker freed the launch: their own Job is the
        authority a later Stop ends their tree with until a read finds it empty (``_forget_settled``)."""
        install = self._install_proc
        return [child for child in self._stopping.copy() if child is not install and _process_job(child) is not None]

    def _forget_settled(self, child: subprocess.Popen) -> bool:
        """An exited child leaves what Panic's request reaches (True); an unconfirmed one stays reachable, as does an
        installer whose Job may still run what pip started (``_tree_runs``)."""
        if (settled := child.poll() is not None and _tree_runs(child) is False):
            self._stopping.discard(child)
        return settled

    def health_check(self) -> Dict[str, Any]:
        """Query local server health and loaded-model info."""
        import requests

        url = f"http://127.0.0.1:{self._port}/v1/models"
        with requests.Session() as session:
            session.trust_env = False  # Owned loopback never needs proxy discovery, in any process.
            resp = session.get(url, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        models = data.get("data", [])
        if not models:
            return {"ok": False, "error": "No models loaded"}

        model_info = models[0]
        ctx = model_info.get("meta", {}).get("n_ctx_train", 0)
        if not ctx:
            ctx = model_info.get("context_window", 0)

        return {"ok": True, "model_name": model_info.get("id", "unknown"), "context_length": ctx}

    def serving_context_evidence(self, *, bind_endpoint: bool = False) -> Dict[str, Any]:
        """The live owned server's configured window, distinct from training metadata."""
        from ouroboros.utils import in_worker_process

        if in_worker_process():  # A forked worker's inherited _proc is not its child.
            return self._published_serving_evidence()
        process = self._proc
        capacity = int(getattr(self, "_serving_context_length", 0) or 0)
        known = bool(process is not None and process.poll() is None and self._status == "ready" and capacity > 0)
        evidence = {"context_window": capacity if known else None, "confirmed": known,
                    "source": "owned_server_arguments" if known else "serving_window_unobserved",
                    "process_id": process.pid if known else None}
        if known:
            binding = getattr(self, "_service_binding", None)
            if binding and (binding.get("pid"), binding.get("port")) == (process.pid, int(self._port)):
                evidence["density_binding"] = binding
            if bind_endpoint:
                evidence["port"] = int(self._port)  # ready health outlives a failed binding write (``_wait_for_healthy``)
        return evidence

    def serving_artifact(self, *, for_routing: bool = False) -> Dict[str, Any]:
        """The model file and port the live server was launched with, else ``{}``.

        Saved settings stay pending until Stop/Start (``settings_application``), so a fact
        about the serving model binds this launch identity, never the desired settings.
        A worker reads the published, liveness-checked binding's own arguments.
        A scoped send also needs the launch's recorded selection and resolved file."""
        from ouroboros.utils import in_worker_process

        if not in_worker_process():
            process = self._proc
            live = process is not None and process.poll() is None and self._status == "ready"
            path, port, launch = self._model_path, self._port, self._model_launch
            if not live or not path or process is not self._proc or process is self._stop_pending:
                return {}
        else:
            evidence = self._published_serving_evidence(include_artifact=True)
            path, port = evidence.get("model_path"), evidence.get("port")
            if not path:
                return {}
            launch = evidence["density_binding"].get("model_launch")
        if for_routing and (not isinstance(launch, dict) or launch.get("artifact") != local_artifact_key(model_path=path)):
            return {}
        return {"model_path": str(path), "port": int(port), **({"selection": launch.get("selection")} if for_routing else {})}

    def _published_serving_evidence(self, *, include_artifact: bool = False) -> Dict[str, Any]:
        """A worker's view of the server its server process owns.

        Workers never own the server: the owner publishes the ready instance's service binding, which counts
        only while that exact process (pid and platform fingerprint) is live on this worker's loopback port;
        its window is that process's own ``--n_ctx`` argument.
        """
        unknown = {"context_window": None, "confirmed": False,
                   "source": "serving_window_unobserved", "process_id": None}
        try:
            from ouroboros.config import DATA_DIR
            from ouroboros.platform_layer import process_command
            from ouroboros.server_process import read_service_bindings, service_binding_is_live

            binding = read_service_bindings(pathlib.Path(DATA_DIR)).get("local_model") or {}
            # The endpoint this worker's LLMClient._get_local_client dispatches to.
            port = local_dispatch_port()
            if (binding.get("host"), binding.get("port")) != ("127.0.0.1", port):
                return unknown
            # Read argv before the identity check: a pid that still matches its
            # recorded birth afterwards already belonged to that process here.
            argv = process_command(int(binding["pid"]))
            match = _SERVING_CONTEXT_ARGV_RE.search(argv)
            window = int(match.group(1)) if match else 0
            if window <= 0 or not service_binding_is_live(binding):
                return unknown
            model = _SERVING_MODEL_ARGV_RE.search(argv) if include_artifact else None
        except Exception:
            return unknown
        return {"context_window": window, "confirmed": True, "source": "published_server_arguments",
                "process_id": int(binding["pid"]), "port": port, "density_binding": binding,
                **({"model_path": model.group(1).strip('"')} if model and int(model.group(2)) == port else {})}

    def measure_prepared_input(self, payload: Dict[str, Any], *, expected_port: Optional[int] = None,
                               loaded_only: bool = False) -> Dict[str, Any]:
        """Bounded read-only I/O to the same owned server; it never generates tokens."""
        from ouroboros.local_model_server import LOCAL_WIRE_API_KEY, MEASURE_CHAT_PATH, MEASURE_LOADED_CHAT_PATH, input_fingerprint

        evidence = self.serving_context_evidence(bind_endpoint=True)
        unknown = {"supported": False, "input_is_exact": False, "reason": "measurement_unavailable"}
        # A published instance was launched by start_server, which always serves this route.
        published = evidence.get("source") == "published_server_arguments"
        if not evidence["confirmed"] or not (published or getattr(self, "_measurement_route", False)):
            return unknown
        expected_pid, port = evidence["process_id"], evidence.get("port")
        try:
            if port is None or port != (local_dispatch_port() if expected_port is None else expected_port):
                return {**unknown, "reason": "measurement_endpoint_mismatch"}
            import requests

            with requests.Session() as session:
                session.trust_env = False  # Owned loopback must not use an external proxy.
                path = MEASURE_LOADED_CHAT_PATH if loaded_only else MEASURE_CHAT_PATH
                response = session.post(f"http://127.0.0.1:{port}{path}", json=payload, timeout=5.0,
                                        allow_redirects=False, **({"headers": {"Authorization": f"Bearer {LOCAL_WIRE_API_KEY}"}}
                                                                  if loaded_only else {}))
                if response.status_code != 200:
                    return unknown
                measured = response.json()
            current = self.serving_context_evidence(bind_endpoint=True)
            if (not isinstance(measured, dict) or measured.get("process_id") != expected_pid
                    or not current.get("confirmed")
                    or any(current.get(key) != evidence.get(key) for key in ("source", "process_id", "port", "context_window"))
                    or loaded_only and measured.get("loaded_only") is not True):
                return {**unknown, "reason": "measurement_route_changed"}
            if loaded_only and measured.get("reason") in (
                "count_busy", "selected_model_not_loaded", "no_weights", "no_decoder",
                "embedding_or_pooling_mode", "selected_formatter_unverified",
            ):
                return {**unknown, "reason": measured["reason"]}
            if (measured.get("native_input_sha256") != input_fingerprint(payload)
                    or measured.get("context_window") != current.get("context_window")):
                return {**unknown, "reason": "measurement_route_changed"}
            return measured
        except Exception as error:
            return {**unknown, "reason": f"measurement_unavailable:{type(error).__name__}"}

    def count_text_tokens(self, texts, *, expected_port: Optional[int] = None) -> Dict[str, Any]:
        """One bounded call counting every text with the loaded model's own vocabulary (``local_model_server``)."""
        from ouroboros.local_model_server import request_text_counts

        return request_text_counts(self, texts, expected_port=expected_port)

    def get_context_length(self) -> int:
        """Metadata (launch value while loading), or 0; not serving capacity or health."""
        try:
            self._context_length = max(0, int(
                self._context_length or self.health_check().get("context_length") or 0))
        except Exception:
            self._context_length = 0
        return self._context_length

    def test_tool_calling(self) -> Dict[str, Any]:
        """Run basic chat and tool-call checks against the local server (``local_model_probe``)."""
        from ouroboros.local_model_probe import run_tool_calling_test

        return run_tool_calling_test(int(self._port))  # one read: the SDK and its queue name one endpoint
