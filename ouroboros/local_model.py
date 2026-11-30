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
from typing import Any, Callable, Dict, Optional

from ouroboros.local_model_launch import (GPU_PROBE, PROCESSOR_NOTE, SKIP_GPU_STEP, exit_words, gpu_start_failed,
                                          local_model_settings, on_processor, served_gpu_layers, server_popen_kwargs)
from ouroboros.platform_layer import (
    IS_MACOS, terminate_process_tree, kill_process_tree,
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


def local_dispatch_port() -> int:
    return int(os.environ.get("LOCAL_MODEL_PORT", _LOCAL_MODEL_DEFAULT_PORT))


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
    if not source or os.path.isfile(source) or source.startswith(("/", "~")):
        return os.path.expanduser(source)
    filename = filename.replace(chr(92), '/')
    resolved = LocalModelManager._resolve_hf_path(source, filename) if filename else filename
    return f"hf:{source}:{resolved}"


# What the owned server imports at start (``local_model_server`` runs ``llama_cpp.server``).
RUNTIME_PROBE = "import llama_cpp, llama_cpp.server.app"

def _get_install_command() -> list:
    """Return the llama-cpp-python pip install command."""
    from ouroboros.platform_layer import pip_install_target_args

    return [sys.executable, "-m", "pip", "install",
            *pip_install_target_args(sys.executable), "--upgrade", "llama-cpp-python[server]"]


def _get_install_env() -> dict:
    """Return pip install env, enabling Metal flags on macOS."""
    env = os.environ.copy()
    if IS_MACOS:
        env.update(CMAKE_ARGS="-DGGML_METAL=on", FORCE_CMAKE="1")
    return env


def _get_runtime_hint() -> str:
    """Return a human-readable llama-cpp-python install hint."""
    prefix = 'CMAKE_ARGS="-DGGML_METAL=on" ' if IS_MACOS else ""
    return f"{prefix}pip install llama-cpp-python[server]"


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


def _read_tail(stream, limit: int, publish: Optional[Callable[[bytes], None]] = None) -> bytes:
    """Read a pipe to EOF, retaining only its last ``limit`` bytes; ``publish`` gets that tail after every read."""
    buf = b""
    try:
        while chunk := os.read(stream.fileno(), 4096):
            buf = (buf + chunk)[-limit:]
            if publish is not None:
                publish(buf)
    except Exception:
        pass
    return buf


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
        self._install_proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._status = "offline"
        self._error: Optional[str] = None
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
        self._runtime_install_log: str = ""
        # Cancellation flag — set in stop_server() so _run_install() can abort
        # even before _install_proc is assigned, closing the panic-window race.
        self._install_cancelled = threading.Event()
        self._panic_requested = False
        self._stopping: set = set()  # children a stop detached and still awaits: Panic's request reaches them
        self._stop_pending: Optional[subprocess.Popen] = None  # the server a Stop ends: the manager's until it exits
        self._starting: Optional[subprocess.Popen] = None  # the server whose start its health wait settles (A5)
        self._launch_claim = threading.Lock()  # one launch at a time: Start and autostart hold it to its start (A5)

    def get_status(self) -> str:
        proc = self._proc
        # A start's end is its health wait's to record (and to start again on the processor), never a status read's.
        if proc is not None and proc is not self._starting and self._status != "loading" and proc.poll() is not None:
            self._record_process_exit(proc)
        return self._status

    def claim_launch(self) -> bool:
        """One launch at a time (Astra r7 A5): True lets its caller check the runtime, list and download the files and
        start, and it calls ``release_launch`` once ``start_server`` has returned or failed; False while another
        launch does any of that, loads or runs. It never waits for another launch: the gateway asks on its loop."""
        if not self._launch_claim.acquire(blocking=False):
            return False
        if self.get_status() not in ("ready", "downloading", "loading"):
            return True
        self._launch_claim.release()
        return False

    def release_launch(self) -> None:
        self._launch_claim.release()

    def _record_process_exit(self, proc: Optional[subprocess.Popen]) -> None:
        """The one record of an exited server, written only while ``proc`` is still the manager's (after a stop or a
        newer start nothing is): its code, the log its own drain read, for a start the words of ``exit_words``. Only a
        start, recorded by its health wait, waits for that drain (0.5 s at most); a later end, read on the event loop,
        keeps the log already read. An Auto start whose GPU start failed (``gpu_start_failed``) starts once more on the
        processor, its reason in ``gpu.note``: that right is this server's own start (``_starting``), whatever the
        status says meanwhile (Astra r7 A5). The end of a server a Stop is ending is that Stop's (``stop_server``)."""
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
            self._proc = None
            auto = self._launch_settings.get("LOCAL_MODEL_N_GPU_LAYERS") == -1
            if not (starting and auto and self._served_gpu_layers and not self._panic_requested
                    and gpu_start_failed(log_text)):
                self._error = exit_words(code, log_text, self._served_gpu_layers, starting=starting)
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
        return {
            "status": self.get_status(),
            "error": self._error,
            "model_path": self._model_path,
            "model_name": self._model_name,
            "context_length": self._context_length,
            "port": self._port,
            "download_progress": self._download_progress,
            "gpu": {"layers": self._served_gpu_layers, "note": self._gpu_note},
            "runtime_status": self._runtime_status,
            "runtime_install_log": self._runtime_install_log[-500:] if self._runtime_install_log else "",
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

    def check_runtime(self) -> bool:
        """Check that the server the runtime is started as can import, and update runtime status.

        Importing ``llama_cpp`` alone passed on an install whose server could not start (its web stack lacked a
        module); the probe imports the server application, so a broken runtime offers its (upgrading) install."""
        try:
            probe = _run_runtime_probe()
            if probe.returncode == 0:
                self._runtime_status = "ok"
                return True
            self._runtime_status = "missing"
            return False
        except Exception as exc:
            log.warning("Runtime check failed: %s", exc)
            self._runtime_status = "missing"
            return False

    def install_runtime(self) -> None:
        """Install llama-cpp-python in a tracked background thread."""
        with self._lock:
            if self._runtime_status == "installing":
                log.info("Runtime install already in progress")
                return
            # stop_server may have cancelled a previous lifecycle.
            if self._panic_requested:
                raise RuntimeError("Local runtime install cancelled by Panic")
            self._install_cancelled.clear()
            self._runtime_status = "installing"
            self._runtime_install_log = ""

        threading.Thread(
            target=self._run_install, daemon=True, name="llama-install"
        ).start()

    def _run_install(self) -> None:
        """Background install worker."""
        # Check before spawning to close the install_runtime -> Popen race.
        if self._install_cancelled.is_set():
            self._runtime_status = "missing"
            return

        cmd = _get_install_command()
        env = _get_install_env()
        log.info("Installing llama-cpp-python: %s", " ".join(cmd))
        try:
            proc = subprocess.Popen(
                cmd,
                env=env,
                **_with_hidden_subprocess({
                    "stdout": subprocess.PIPE,
                    "stderr": subprocess.STDOUT,
                    "stdin": subprocess.DEVNULL,
                    **subprocess_new_group_kwargs(),  # stopping the install signals its tree, never this server (#2353)
                }),
            )
            self._install_proc = proc

            # stop_server may have run during Popen; kill immediately if so.
            if self._install_cancelled.is_set():
                self._stopping.add(proc)  # that stop never saw this child: Panic reaches it until its exit is seen
                try:
                    terminate_process_tree(proc)
                except Exception:
                    pass
                self._install_proc = None
                self._runtime_status = "missing"
                if proc.stdout:  # this thread sees the exit and lets the child go: no later Stop or Panic is needed
                    _read_tail(proc.stdout, 4096)
                proc.wait()
                self._stopping.discard(proc)
                return
            output_bytes = _read_tail(proc.stdout, 4096) if proc.stdout else b""
            proc.wait()
            self._install_proc = None
            self._stopping.discard(proc)  # reaped here: a stop whose one poll came before the exit leaves it set
            self._runtime_install_log = output_bytes.decode("utf-8", errors="replace")

            if proc.returncode == 0:
                if self.check_runtime():
                    self._runtime_status = "install_ok"
                    log.info("llama-cpp-python installed successfully")
                else:
                    self._runtime_status = "install_error"
                    self._runtime_install_log += "\nInstall succeeded but import still fails."
                    log.warning("llama-cpp-python install ran but import still fails")
            else:
                self._runtime_status = "install_error"
                log.error("llama-cpp-python install failed (rc=%d)", proc.returncode)
        except Exception as exc:
            self._install_proc = None
            self._runtime_status = "install_error"
            self._runtime_install_log = str(exc)
            log.error("llama-cpp-python install exception: %s", exc)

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
    ) -> str:
        """Resolve/download a .gguf; split GGUFs download all shards from shard 1."""
        if self._proc is not None and self._proc.poll() is None:  # the status stays that launch's own (Astra r6 A5)
            raise RuntimeError("The local model is already starting or running. Stop it first.")
        if os.path.isfile(source):
            log.info("Using local model file: %s", source)
            return source

        if source.startswith("/") or source.startswith("~"):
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

        if not filename:
            raise ValueError(
                "filename is required when source is a HuggingFace repo ID. "
                "Example: filename='model-Q4_K_M.gguf' or 'quant/model-00001-of-00003.gguf'"
            )

        # Common UX fix: resolve basename-only HF shard filenames to subfolders.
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

        self._status = "downloading"
        self._download_progress = 0.0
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

        def _download_one(basename_: str, subfolder_: Optional[str], shard_idx: int, total: int) -> str:
            """Download one file; return the local path."""
            return hf_hub_download(
                repo_id=source,
                filename=basename_,
                subfolder=subfolder_ or None,
                resume_download=True,
                tqdm_class=_make_progress_tqdm(shard_idx, total),
            )

        try:
            if shard_info is not None:
                first_path: Optional[str] = None
                for idx, shard_basename in enumerate(
                    self._all_shard_basenames(_prefix, total_shards, _suffix, _shard_w, _total_w), start=1
                ):
                    log.info(
                        "Downloading shard %d/%d: %s/%s",
                        idx, total_shards, subfolder or "", shard_basename,
                    )
                    p = _download_one(shard_basename, subfolder, idx, total_shards)
                    if idx == 1:
                        first_path = p
                path = first_path  # type: ignore[assignment]
            else:
                path = _download_one(basename, subfolder, 1, 1)

            self._download_progress = 1.0
            if progress_cb:
                progress_cb(1.0)
            log.info("Model downloaded to: %s", path)
            return path
        except Exception as e:
            self._status = "error"
            self._error = f"Download failed: {e}"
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
    ) -> None:
        """Start the server; rechecks the runtime before Popen unless its caller just did (``runtime_checked``)."""
        with self._lock:
            if self._panic_requested:
                raise RuntimeError("Local model startup cancelled by Panic")
            if self._proc is not None and self._proc.poll() is None:
                raise RuntimeError("Local model server is already running")

            self._model_path = model_path
            self._status, self._error = "loading", None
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
            except Exception as exc:
                self._status = "error"
                self._error = f"Failed to verify llama-cpp-python installation: {exc}"
                raise RuntimeError(self._error) from exc
            if probe is not None and probe.returncode != 0:
                self._status = "error"
                details = (probe.stderr or probe.stdout or "").strip()
                hint = _get_runtime_hint()
                self._error = f"llama-cpp-python is not installed or failed to import. Install with: {hint}"
                if details:
                    self._error += f": {details[-500:]}"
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
                sys.executable, "-m", "ouroboros.local_model_server",
                "--model", model_path,
                "--port", str(port),
                "--n_gpu_layers", str(n_gpu_layers if self._served_gpu_layers is None else self._served_gpu_layers),
            ]
            if chat_format:
                cmd.extend(["--chat_format", chat_format])
            cmd.extend(["--n_ctx", str(effective_ctx)])

            proc = self._spawn(cmd)
        self._watch(proc)

    def _spawn(self, cmd: list) -> subprocess.Popen:
        """Start the server ``cmd`` names and its stderr drain, published together; the caller holds the lock."""
        log.info("Starting local model server: %s", " ".join(cmd))
        try:
            self._proc = proc = subprocess.Popen(cmd, **_with_hidden_subprocess(server_popen_kwargs(self._port)))
        except OSError as error:  # no interpreter, or no memory or file handles for one more process
            self._proc, self._status = None, "error"
            self._error = ("Python executable not found. Cannot start local model server."
                           if isinstance(error, FileNotFoundError)
                           else f"Could not start the local model server: {error}")
            raise RuntimeError(self._error) from error
        self._starting = proc  # its health wait records its end, and only that end may start it on the processor
        if self._panic_requested:
            self.panic_stop(request_only=True)
        try:  # the session's custody row; one that cannot be written never stops the start
            from ouroboros.config import DATA_DIR
            from ouroboros.process_custody import record_process
            record_process(pathlib.Path(DATA_DIR), pid=proc.pid, cmd=cmd, purpose="local_model_server", scope="session")
        except Exception:
            log.debug("local model custody record failed", exc_info=True)
        self._launch_cmd, self._stderr_buf = cmd, b""
        self._stderr_thread = threading.Thread(target=self._drain_stderr, args=(proc,), daemon=True,
                                               name="local-model-stderr")
        self._stderr_thread.start()
        return proc

    def _watch(self, proc: subprocess.Popen) -> None:
        threading.Thread(target=self._wait_for_healthy, kwargs={"proc": proc}, daemon=True,
                         name="local-model-health").start()

    def _drain_stderr(self, proc: subprocess.Popen) -> None:
        """Drain this process's stderr to avoid pipe deadlock; its tail is kept as it is read, while the process is
        still the manager's, so an end recorded before the pipe closes keeps what the server already said."""
        def keep(tail: bytes) -> None:
            with self._lock:
                if self._proc is proc:
                    self._stderr_buf = tail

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
                                DATA_DIR, "local_model", "127.0.0.1", self._port, pid=proc.pid)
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
                    if proc is not None and not self._forget_settled(proc)]  # poll() only: no wait, no lock
        if not request_only:
            self.stop_server()
        return requests

    def stop_server(self) -> Optional[str]:
        """Stop the local model server subprocess and any ongoing install; the error when the server outlived its kill
        (Stop then answers it, never ``stopped``: Astra r7), else None."""
        # Abort install even before _install_proc exists.
        self._install_cancelled.set()
        for child in self._stopping.copy():  # an earlier stop's child that exited after that stop's poll goes now
            self._forget_settled(child)

        with self._lock:
            proc = self._proc
            binding, self._service_binding = self._service_binding, None
            install_proc = self._install_proc
            self._stopping.update(child for child in (install_proc, proc) if child is not None)  # before leaving view
            self._install_proc = None
            if proc is None:
                self._go_offline()
            else:  # it stays the manager's, in its status, until it has exited: no Start meets it alive (A3)
                self._stop_pending = proc

        if install_proc is not None:
            log.info("Terminating ongoing llama-cpp-python install (pid=%s)...", install_proc.pid)
            try:
                terminate_process_tree(install_proc)
                install_proc.wait(timeout=5)
            except Exception:
                try:
                    kill_process_tree(install_proc)
                except Exception:
                    pass
            self._forget_settled(install_proc)

        if proc is None:
            return None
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
        return None

    def _go_offline(self) -> None:
        """Forget the launch: no process, offline, nothing of it shown (the caller holds the lock)."""
        self._proc = None
        self._status = "offline"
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

    def _forget_settled(self, child: subprocess.Popen) -> bool:
        """An exited child leaves what Panic's request reaches (True); an unconfirmed one stays reachable."""
        if (settled := child.poll() is not None):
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
        if bind_endpoint and known:
            evidence["port"] = int(self._port)  # ready health outlives a failed binding write (``_wait_for_healthy``)
        return evidence

    def serving_artifact(self) -> Dict[str, Any]:
        """The model file and port the live server was launched with, else ``{}``.

        Saved settings stay pending until Stop/Start (``settings_application``), so a fact
        about the serving model binds this launch identity, never the desired settings.
        A worker reads the published, liveness-checked binding's own arguments."""
        from ouroboros.utils import in_worker_process

        if not in_worker_process():
            process = self._proc
            live = process is not None and process.poll() is None and self._status == "ready"
            return {"model_path": str(self._model_path), "port": int(self._port)} if live and self._model_path else {}
        evidence = self._published_serving_evidence()
        if not evidence.get("confirmed"):
            return {}
        from ouroboros.platform_layer import process_command

        match = _SERVING_MODEL_ARGV_RE.search(process_command(int(evidence["process_id"])))
        if not match or int(match.group(2)) != int(evidence.get("port") or 0):
            return {}
        return {"model_path": match.group(1).strip('"'), "port": int(match.group(2))}

    def _published_serving_evidence(self) -> Dict[str, Any]:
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
            match = _SERVING_CONTEXT_ARGV_RE.search(process_command(int(binding["pid"])))
            window = int(match.group(1)) if match else 0
            if window <= 0 or not service_binding_is_live(binding):
                return unknown
        except Exception:
            return unknown
        return {"context_window": window, "confirmed": True, "source": "published_server_arguments",
                "process_id": int(binding["pid"]), "port": port}

    def measure_prepared_input(self, payload: Dict[str, Any], *, expected_port: Optional[int] = None) -> Dict[str, Any]:
        """Bounded read-only I/O to the same owned server; it never generates tokens."""
        from ouroboros.local_model_server import input_fingerprint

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
                response = session.post(f"http://127.0.0.1:{port}/extras/measure_chat",
                                        json=payload, timeout=5.0, allow_redirects=False)
                if response.status_code != 200:
                    return unknown
                measured = response.json()
            current = self.serving_context_evidence(bind_endpoint=True)
            if (not isinstance(measured, dict) or measured.get("process_id") != expected_pid
                    or not current.get("confirmed")
                    or any(current.get(key) != evidence.get(key) for key in ("source", "process_id", "port", "context_window"))
                    or measured.get("native_input_sha256") != input_fingerprint(payload)
                    or measured.get("context_window") != current.get("context_window")):
                return {**unknown, "reason": "measurement_route_changed"}
            return measured
        except Exception as error:
            return {**unknown, "reason": f"measurement_unavailable:{type(error).__name__}"}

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
