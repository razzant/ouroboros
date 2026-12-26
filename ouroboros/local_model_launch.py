"""What one launch of the built-in llama-cpp server is made of and what its end means: the values a launch takes from
settings, the GPU layers it serves, how its process starts, and the error, the loader's refusal of the model file or
the processor start a server that exited leaves; and who installs a runtime a launch finds missing or unloadable."""

from __future__ import annotations

import os
import pathlib
import re
import shlex
import subprocess
import sys
from typing import Any, Callable, Optional, Tuple

from ouroboros.platform_layer import IS_MACOS, IS_WINDOWS

_TREE = str(pathlib.Path(__file__).resolve().parent.parent)  # the checkout or installed package this code runs from
# ``python -m`` for a module of this installation. ``-m`` looks first in the folder the server was called from, where
# another checkout's ``ouroboros`` may lie, and Python 3.10 cannot leave that folder out. This single argument stands in
# its place and puts this tree first; the caller's folder stays the working folder and next on the path, because a
# relative model path and the runtime's import check need it.
RUN_OWN_MODULE = (f"-cimport runpy, sys; sys.path.insert(0, {_TREE!a}); del sys.argv[0]; "
                  "runpy.run_module(sys.argv[0], run_name='__main__', alter_sys=True)")

# Asked only for -1, in a process of its own: a GPU driver that crashes it leaves the model on the processor with that
# reason, never a missing runtime. ``gpu_offload=1`` names a GPU the installed build can offload layers to.
GPU_PROBE = "import llama_cpp; print('gpu_offload=%d' % bool(llama_cpp.llama_supports_gpu_offload()))"

# A fatal GPU-backend failure in a server's own log: one line names a GPU backend (llama.cpp's Metal, CUDA, Vulkan or
# ROCm/HIP) and an allocation or initialisation failure, is no warning, and no line after it says the engine went on
# without what failed. The engine says so at the end of its own line (llama-cpp-python 0.3.38: "load_tensors: failed
# to allocate the layer input device buffer, using host copies", "llama_init_from_model: compute buffer allocation
# failed, retrying without pipeline parallelism"); the same words inside a model path are not the engine's (Astra r8
# A4). A processor buffer that could not be allocated (``ggml_backend_cpu_buffer_type_alloc_buffer``) is no GPU failure
# (Astra r6/r7 A4).
_GPU_BACKEND = re.compile(r"metal|cuda|vulkan|vk::|rocm|(?<![a-z])hip", re.I)
_GPU_FAILURE = re.compile(r"failed to (?:allocate|initiali[sz]e|init\b|create)|unable to allocate"
                          r"|out of (?:device )?memory|outofdevicememory|allocation of size \d+ failed|malloc failed", re.I)
_GPU_FALLBACK = re.compile(r", (?:using host copies|retrying without pipeline parallelism)\s*$", re.I)
_WARNING = re.compile(r"(?<![a-z])warning:", re.I)
_SHOWN_LOG_CHARS = 500

# A model file the loader read and refused: llama.cpp's one line for a load it gave up on names an architecture or
# tokenizer it does not know, or other tensors than it expects. Any other reason on that line (memory, a GPU, a file
# that is no GGUF or is cut off, a key the file lacks) is no such refusal. Run on llama-cpp-python 0.3.19 (2026-12-01,
# headers without weights); read in 0.3.38, which drops "error loading model architecture: ". Recheck on a vendor
# upgrade: words that changed only hide the update Settings offers.
_LOADER = "llama_model_load: error loading model: "
_LOADER_BYTES, _LOADER_LINE_BYTES = _LOADER.encode(), 1024  # the line kept as stderr is read (``loader_line``)
_GGUF_READER = re.compile(rb"^gguf_\w+: .*?(?:invalid ggml type\b|GGUF file is version\b)")
_REFUSED = re.compile(r"(?:error loading model \w+: )?(un(?:known|supported) model architecture: .*"
                      r"|unknown (?:pre-)?tokenizer.*|missing tensor '.*|check_tensor_dims: .*|done_getting_tensors: .*)")


_RUNTIME_PACKAGE = "llama-cpp-python[server]"
# The llama-cpp-python release Ouroboros's own checks run against (``local_model_server``'s audited layouts, the Setup
# tool test's reading): a first install takes exactly it; an update takes the newest release, which those checks may
# not know until a release of Ouroboros names it here. The install command and the status both read this one name.
VERIFIED_RUNTIME_VERSION = "0.3.38"
_METAL_BUILD = {"CMAKE_ARGS": "-DGGML_METAL=on", "FORCE_CMAKE": "1"}  # macOS: the runtime is built for its GPU
# A native Windows absolute path: a drive (C:\…, C:/…) or a UNC share (\\server\share\…). No Hugging Face repository id
# has a ':' or a '\', so on any platform it names a file, never a repository.
_WINDOWS_ABSOLUTE = re.compile(r"^(?:[A-Za-z]:[\\/]|\\\\[^\\/]+[\\/])")


def names_a_local_file(source: str) -> bool:
    """Whether a model source is written as a path on this computer, there yet or not: POSIX absolute, ``~`` or a
    native Windows absolute path (a drive or a UNC share). The text alone answers: no disk or share is asked. Start's
    admission, its fetch and the setup form's save read this one rule; a relative path keeps each one's own reading."""
    return source.startswith(("/", "~")) or bool(_WINDOWS_ABSOLUTE.match(source))


def installed_runtime_version() -> str:
    """The llama-cpp-python version the next model process imports, read in its import order: for a ``--user`` install
    the user site pip writes into, after ``PYTHONPATH`` and before the bundled packages (a folder that did not exist when
    this process started is not on its path). "" when none is installed or its record cannot be read."""
    import importlib.metadata
    import site

    from ouroboros.platform_layer import pip_install_target_args

    try:
        paths = list(sys.path)
        user_site = site.getusersitepackages() if "--user" in pip_install_target_args(sys.executable) else ""
        if user_site and user_site not in paths:  # made after this process started: Python would read it just there
            own = site.getsitepackages() if hasattr(site, "getsitepackages") else []
            at = next((i for i, folder in enumerate(paths) if folder in own), len(paths))
            paths.insert(at, user_site)
        for found in importlib.metadata.distributions(name="llama-cpp-python", path=paths):
            return str(found.version or "")
    except Exception:
        pass
    return ""


def _get_install_command(upgrade: Optional[bool] = None) -> list:
    """Return the llama-cpp-python pip install command. Where no runtime is installed it installs exactly
    ``VERIFIED_RUNTIME_VERSION``; where one is (``upgrade``, read from ``installed_runtime_version`` unless given) it
    upgrades to the newest release, the update Settings asks about before it requests it."""
    from ouroboros.platform_layer import pip_install_target_args

    if upgrade is None:
        upgrade = bool(installed_runtime_version())
    wanted = ["--upgrade", _RUNTIME_PACKAGE] if upgrade else [f"{_RUNTIME_PACKAGE}=={VERIFIED_RUNTIME_VERSION}"]
    return [sys.executable, "-m", "pip", "install", *pip_install_target_args(sys.executable), *wanted]


def _get_install_env() -> dict:
    """Return pip install env, enabling Metal flags on macOS."""
    env = os.environ.copy()
    if IS_MACOS:
        env.update(_METAL_BUILD)
    return env


def _get_runtime_hint() -> str:
    """The install Settings runs, to type by hand in this computer's shell (PowerShell on Windows, as the host's other
    copy-paste commands): its own argv (``_get_install_command``: this interpreter, its target, the verified version
    or ``--upgrade``), each
    part quoted, after the variables of ``_get_install_env`` it needs and no other. Those are the macOS build flags and,
    for a ``--user`` install, the ``PYTHONUSERBASE`` it installs into: the packaged interpreter's is under the data
    directory (``launcher_bootstrap``), and a terminal without it would install where this server never imports.
    Those hold for that one command, as a POSIX prefix does: PowerShell sets them in a script block whose ``finally``
    restores what the terminal had (unset again where it had none), also after Ctrl+C, so a later ``pip install
    --user`` there never writes into Ouroboros's data directory."""
    argv = _get_install_command()
    env = dict(_METAL_BUILD) if IS_MACOS else {}
    if "--user" in argv and os.environ.get("PYTHONUSERBASE"):
        env["PYTHONUSERBASE"] = os.environ["PYTHONUSERBASE"]
    if IS_WINDOWS:
        def quote(value: str) -> str:  # PowerShell's literal string
            return "'" + value.replace("'", "''") + "'"

        command = " ".join(["&", *map(quote, argv)])
        if not env:
            return command
        keys = list(env)
        saved = "; ".join(f"$was{i} = $env:{key}" for i, key in enumerate(keys))
        held = "; ".join(f"$env:{key} = {quote(env[key])}" for key in keys)
        back = "; ".join(f"$env:{key} = $was{i}" for i, key in enumerate(keys))
        return f"& {{ {saved}; try {{ {held}; {command} }} finally {{ {back} }} }}"
    return " ".join([*(f"{key}={shlex.quote(value)}" for key, value in env.items()), *map(shlex.quote, argv)])


class LaunchUnderway(RuntimeError):
    """An install asked while a launch checks the runtime, downloads or starts: it would replace what that runs."""


def launch_checked_model(manager, fields: dict, *, after_install: bool = False) -> str:
    """Both explicit starts use the same download, launch settings and server after their import probe."""
    options = {"after_install": True} if after_install else {}
    model_path = manager.download_model(fields["source"], fields["filename"], **options)
    manager.start_server(model_path, **fields, runtime_checked=True, **options)
    return model_path


def runtime_install_offer() -> str:
    """Whether this server installs or updates its own local runtime: "offered", or "managed" when a deployment's
    administrator provides it (its install refuses with 403 before pip); "" while its policy cannot be read, which
    offers neither until a read succeeds."""
    from ouroboros.deployment_policy import interpreter_refusal

    try:
        return "managed" if interpreter_refusal() else "offered"
    except Exception:
        return ""


def runtime_missing_words(offer: str, load_error: str = "", check_error: str = "") -> str:
    """The one sentence every door says of a runtime the import check could not use (Start's 412, autostart, Settings,
    setup): not installed, or failing to load when the check observed its error (``runtime_load_error``), then who
    installs or updates it, for the ``offer`` of ``runtime_install_offer`` (nobody named while unknown); or neither
    known, when the check itself did not run or finish (``check_error``): Start checks again."""
    if check_error:
        return "The local runtime could not be checked. Start the model to check it again."
    if load_error:
        return "The local runtime could not be loaded." + (
            " Updating it in Settings › Models › Local model may help." if offer == "offered"
            else " Only your organization’s administrator can update it." if offer == "managed" else "")
    if offer == "offered":
        return "The local runtime is not installed. Install it in Settings › Models › Local model."
    if offer == "managed":
        return "The local runtime is not installed. Only your organization’s administrator can install it."
    return "The local runtime is not installed."


# Python's last line when the import check found no ``llama_cpp`` at all: the one answer meaning it is not installed.
# Any other failure, one naming another module (``llama_cpp.server``, ``fastapi``) included, is a failure to load.
_ABSENT = "ModuleNotFoundError: No module named 'llama_cpp'"


def runtime_load_error(probe: Any) -> str:
    """What a failed import check said, for Details: the end of its output (a broken build, a library or module that
    is missing), or its exit code when it printed nothing; "" when the check passed or its last line says
    ``llama_cpp`` itself is not installed."""
    if probe.returncode == 0:
        return ""
    said = str(getattr(probe, "stderr", "") or getattr(probe, "stdout", "") or "").strip()
    if not said:
        return f"The import check exited with code {probe.returncode} and printed nothing."
    return "" if said.splitlines()[-1].strip().startswith(_ABSENT) else said[-_SHOWN_LOG_CHARS:]


def _setting_number(values: dict, key: str, default: int) -> int:
    """A launch number as saved; an absent, blank (Settings may hold ``""`` or ``null``) or malformed one is the
    default."""
    raw = values.get(key)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except (TypeError, ValueError):
        return default


def local_model_settings(values: dict) -> dict:
    """Effective launch values, shared by execution and saved/applied comparison."""
    from ouroboros.settings_defaults import SETTINGS_DEFAULTS

    default = int(SETTINGS_DEFAULTS["LOCAL_MODEL_CONTEXT_LENGTH"])
    context = _setting_number(values, "LOCAL_MODEL_CONTEXT_LENGTH", default)
    return {
        "LOCAL_MODEL_SOURCE": str(values.get("LOCAL_MODEL_SOURCE") or "").strip(),
        "LOCAL_MODEL_FILENAME": str(values.get("LOCAL_MODEL_FILENAME") or "").strip(),
        "LOCAL_MODEL_PORT": _setting_number(values, "LOCAL_MODEL_PORT", int(SETTINGS_DEFAULTS["LOCAL_MODEL_PORT"])),
        "LOCAL_MODEL_N_GPU_LAYERS": _setting_number(values, "LOCAL_MODEL_N_GPU_LAYERS",
                                                    int(SETTINGS_DEFAULTS["LOCAL_MODEL_N_GPU_LAYERS"])),
        "LOCAL_MODEL_CONTEXT_LENGTH": context if context > 0 else default,
        "LOCAL_MODEL_CHAT_FORMAT": str(values.get("LOCAL_MODEL_CHAT_FORMAT") or "").strip(),
    }


def served_gpu_layers(configured: int, run_probe: Callable[[], Any]) -> Tuple[int, str]:
    """The ``--n_gpu_layers`` a managed launch passes, and why a requested -1 stays on the processor.

    -1, the shipped default, offloads every layer only where ``run_probe`` (``GPU_PROBE``) printed ``gpu_offload=1``;
    a build that reports no GPU, and a probe that fails, crashes or times out, keep the processor launch (0) and say
    so. Any other saved number, 0 included, is the owner's: it launches as written and runs no probe (Qwen3.5-9B Q8_0
    on Apple Silicon, 2026-11-28: first token after 177.3 s on the processor, 1.49 s on Metal)."""
    if configured != -1:
        return configured, ""
    try:
        probe = run_probe()
    except subprocess.TimeoutExpired:
        return 0, "the GPU check did not answer in time"
    except Exception as error:
        return 0, f"the GPU check could not run ({type(error).__name__})"
    if getattr(probe, "returncode", None) != 0:
        return 0, f"the GPU check failed (exit code {getattr(probe, 'returncode', None)})"
    if "gpu_offload=1" in str(getattr(probe, "stdout", "") or "").split():
        return -1, ""
    return 0, "this runtime reports no GPU"


def exit_words(returncode: Any, log_text: str, served: int, *, starting: bool, said: str = "") -> tuple[str, str]:
    """The error a server that exited leaves: its exit code, what its model loader could not read in the file
    (``loader_refusal`` of the log and the loader's last line ``said``, which the end of the log may not hold), and the
    end of its log. A start that offloaded layers and whose log reports a memory or GPU failure also says how to start
    with fewer layers or on the processor; any other end keeps only its own words. Only an Auto start whose GPU start
    failed (``gpu_start_failed``) relaunches, once, on the processor (``PROCESSOR_NOTE``)."""
    words = (f"Server process exited during startup (code {returncode})" if starting
             else f"Server exited with code {returncode}")
    summary = words
    if starting:
        # The log tail can consist entirely of the Python cleanup traceback. The drain kept the loader's
        # explanation, including reader version/type diagnostics that do not establish an update would help.
        if not said:
            _, kept = loader_line(b"", log_text.encode() + b"\n", b"")
            said = kept.decode("utf-8", "replace")
        if refused := loader_refusal(log_text, said):
            summary += f": the model loader could not read this file ({refused})."
            words = summary + " Its log ends"
        elif said:
            summary += ": " + said.splitlines()[0].removeprefix(_LOADER)
            if said not in log_text.strip()[-_SHOWN_LOG_CHARS:]:
                words += f": {said}"
    if tail := log_text.strip()[-_SHOWN_LOG_CHARS:]:
        words += f": {tail}"
    if starting and served and gpu_start_failed(log_text):
        layers = "every layer" if served < 0 else f"{served} layer{'' if served == 1 else 's'}"
        advice = (f" The server was loading {layers} onto the GPU, and its log reports a memory or GPU failure. "
                  "Put fewer layers there, or 0 to run on the processor: Settings → Models → Local model → "
                  "More → Layers on the GPU, or GPU Layers during setup. Then start it again.")
        words += advice
        summary += advice
    return words, summary


# Why an Auto start runs on the processor after its GPU start failed, and the next step while it loads or runs there
# (an error after the processor start too keeps only the reason: ``LocalModelManager._record_process_exit``).
SKIP_GPU_STEP = ". To skip the GPU attempt, set Layers on the GPU to 0"
PROCESSOR_NOTE = "the GPU ran out of memory or failed to load it" + SKIP_GPU_STEP


def gpu_start_failed(log_text: str) -> bool:
    """Whether a start that loaded layers onto the GPU failed because of the GPU: a line of its own log names a GPU
    backend's allocation or initialisation failure, and no line after it says the engine went on without what failed
    (Astra r7 A4). A signal (an external SIGTERM, a kill), an empty log, a processor buffer, a GPU warning and a GPU
    failure the engine went on from are the errors they are, never a GPU failure."""
    failed = False
    for line in log_text.splitlines():  # the last GPU word decides
        if _GPU_FALLBACK.search(line):
            failed = False  # the engine went on: no failure before this line ended the start
        elif _GPU_BACKEND.search(line) and _GPU_FAILURE.search(line) and not _WARNING.search(line):
            failed = True
    return failed


def loader_refusal(log_text: str, said: str = "") -> str:
    """What the model loader said of a file it read and refused, in its own words; "" for any other end of a start. The
    loader's last word decides, at the start of its own line: a model path is not the loader's. A Python traceback of
    2,000 to over 4,000 bytes follows it, so the log's retained tail may have lost that line: ``said`` is the last
    loader line this start's own stderr held (``loader_line``), whatever its reason, and a later one in the log wins."""
    lines = [line for line in f"{said}\n{log_text}".splitlines() if line.startswith(_LOADER)]
    refused = _REFUSED.fullmatch(lines[-1][len(_LOADER):]) if lines else None
    return refused.group(1) if refused else ""


def loader_line(pending: bytes, chunk: bytes, kept: bytes) -> Tuple[bytes, bytes]:
    """What a start's server just wrote to stderr (``chunk``) after the line it had begun (``pending``): the line still
    open and the last loader line (``kept`` when no complete line is the loader's). Only a line's first
    ``_LOADER_LINE_BYTES`` are kept, so a line of any length costs no more."""
    *ended, pending = (pending + chunk).split(b"\n")
    for line in ended:
        line = line[:_LOADER_LINE_BYTES]
        if _GGUF_READER.match(line):
            kept = line
        elif line.startswith(_LOADER_BYTES):
            reader = (kept if kept.startswith(b"gguf_") and b"\n" not in kept
                      and line.startswith(_LOADER_BYTES + b"llama_model_loader: failed to load model") else b"")
            kept = (reader + b"\n" if reader else b"") + line
    return pending[:_LOADER_LINE_BYTES], kept


def on_processor(cmd: list) -> list:
    """The same launch with every layer on the processor."""
    index = cmd.index("--n_gpu_layers") + 1
    return [*cmd[:index], "0", *cmd[index + 1:]]


def server_popen_kwargs(port: int) -> dict:
    """How the managed server process starts: a process group of its own, stderr kept for its exit record, and in its
    environment this tree's import path, the last-position logits default (``with_last_position_logits``), streams
    never cut for a waiting request (``with_whole_streams``) and ``HOST``/``PORT`` set to where Main and the health
    wait reach it (127.0.0.1 and ``port``), over inherited ones in any letter case. llama-cpp-python 0.3.38 listens at
    ``HOST``/``PORT`` over ``--port`` and over a ``CONFIG_FILE`` (``server/__main__.py``): a platform's ``PORT`` would
    move the server off the port Ouroboros sends to, and ``HOST=0.0.0.0`` would open its API to the network (Opus r5
    N2, Astra r6 A6)."""
    from ouroboros.local_model_server import with_last_position_logits, with_whole_streams
    from ouroboros.platform_layer import subprocess_new_group_kwargs

    environ = {key: value for key, value in os.environ.items() if key.lower() not in ("host", "port")}
    paths = (_TREE, environ.get("PYTHONPATH", ""))
    environ.update(HOST="127.0.0.1", PORT=str(port), PYTHONPATH=os.pathsep.join(filter(None, paths)))
    return {"stdout": subprocess.DEVNULL, "stderr": subprocess.PIPE, "stdin": subprocess.DEVNULL,
            "env": with_whole_streams(with_last_position_logits(environ)), **subprocess_new_group_kwargs()}
