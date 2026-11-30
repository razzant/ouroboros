"""What one launch of the built-in llama-cpp server is made of and what its end means: the values a launch takes from
settings, the GPU layers it serves, how its process starts, and the error or processor start a server that exited
leaves."""

from __future__ import annotations

import os
import pathlib
import re
import subprocess
from typing import Any, Callable, Tuple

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


def exit_words(returncode: Any, log_text: str, served: int, *, starting: bool) -> str:
    """The error a server that exited leaves: its exit code and the end of its log. A start that offloaded layers and
    whose log reports a memory or GPU failure also says how to start with fewer layers or on the processor; any other
    end keeps only its own words. Only an Auto start whose GPU start failed (``gpu_start_failed``) relaunches, once, on
    the processor (``PROCESSOR_NOTE``)."""
    words = (f"Server process exited during startup (code {returncode})" if starting
             else f"Server exited with code {returncode}")
    if tail := log_text.strip()[-_SHOWN_LOG_CHARS:]:
        words += f": {tail}"
    if starting and served and gpu_start_failed(log_text):
        layers = "every layer" if served < 0 else f"{served} layer{'' if served == 1 else 's'}"
        words += (f" The server was loading {layers} onto the GPU, and its log reports a memory or GPU failure. "
                  "Put fewer layers there, or 0 to run on the processor: Settings → Models → Local model → "
                  "More → Layers on the GPU, or GPU Layers during setup. Then start it again.")
    return words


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


def on_processor(cmd: list) -> list:
    """The same launch with every layer on the processor."""
    index = cmd.index("--n_gpu_layers") + 1
    return [*cmd[:index], "0", *cmd[index + 1:]]


def server_popen_kwargs(port: int) -> dict:
    """How the managed server process starts: a process group of its own, stderr kept for its exit record, and in its
    environment this tree's import path, the last-position logits default (``with_last_position_logits``) and
    ``HOST``/``PORT`` set to where Main and the health wait reach it (127.0.0.1 and ``port``), over inherited ones in
    any letter case. llama-cpp-python 0.3.38 listens at ``HOST``/``PORT`` over ``--port`` and over a ``CONFIG_FILE``
    (``server/__main__.py``): a platform's ``PORT`` would move the server off the port Ouroboros sends to, and
    ``HOST=0.0.0.0`` would open its API to the network (Opus r5 N2, Astra r6 A6)."""
    from ouroboros.local_model_server import with_last_position_logits
    from ouroboros.platform_layer import subprocess_new_group_kwargs

    environ = {key: value for key, value in os.environ.items() if key.lower() not in ("host", "port")}
    paths = (str(pathlib.Path(__file__).resolve().parent.parent), environ.get("PYTHONPATH", ""))
    environ.update(HOST="127.0.0.1", PORT=str(port), PYTHONPATH=os.pathsep.join(filter(None, paths)))
    return {"stdout": subprocess.DEVNULL, "stderr": subprocess.PIPE, "stdin": subprocess.DEVNULL,
            "env": with_last_position_logits(environ), **subprocess_new_group_kwargs()}
