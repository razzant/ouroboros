"""What one launch of the built-in llama-cpp server is made of and what its end means: the values a launch takes from
settings or a ``CONFIG_FILE``, the GPU layers it serves, the port it needs free, how its process starts, and the error
or processor start a server that exited leaves."""

from __future__ import annotations

import json
import os
import pathlib
import re
import socket
import subprocess
from typing import Any, Callable, Mapping, Optional, Tuple

# Asked only for -1, in a process of its own: a GPU driver that crashes it leaves the model on the processor with that
# reason, never a missing runtime. ``gpu_offload=1`` names a GPU the installed build can offload layers to.
GPU_PROBE = "import llama_cpp; print('gpu_offload=%d' % bool(llama_cpp.llama_supports_gpu_offload()))"

# What a server's own log says when memory or the GPU device failed (llama.cpp's Metal, CUDA, ROCm and Vulkan words).
_DEVICE_FAILURE = re.compile(r"out of memory|outof(?:device)?memory|failed to allocate|unable to allocate|"
                             r"insufficient memory|cuda error|cudamalloc|hipmalloc|ggml_metal\w*: error", re.I)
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
    the processor (``processor_note``)."""
    words = (f"Server process exited during startup (code {returncode})" if starting
             else f"Server exited with code {returncode}")
    if tail := log_text.strip()[-_SHOWN_LOG_CHARS:]:
        words += f": {tail}"
    if starting and served and _DEVICE_FAILURE.search(log_text):
        layers = "every layer" if served < 0 else f"{served} layer{'' if served == 1 else 's'}"
        words += (f" The server was loading {layers} onto the GPU, and its log reports a memory or GPU failure. "
                  "Put fewer layers there, or 0 to run on the processor: Settings → Models → Local model → "
                  "More → Layers on the GPU, or GPU Layers during setup. Then start it again.")
    return words


def gpu_start_failed(returncode: Any, log_text: str) -> bool:
    """Whether a start that loaded layers onto the GPU ended because of the GPU: its log names a memory or device
    failure, or it was killed (a signal on POSIX, a crash status on Windows). Any other end is not the GPU's."""
    crashed = type(returncode) is int and (returncode < 0 or returncode >= 0xC0000000)
    return bool(_DEVICE_FAILURE.search(log_text)) or crashed


def processor_note(returncode: Any, log_text: str, *, remembered: bool = False) -> str:
    """Why an Auto start runs on the processor, in the owner's words with the next step (Settings shows it after "on
    the processor"; the raw failure stays in the server's log)."""
    if remembered:
        return ("its GPU start with this model file and window failed earlier; a new model file or window, or a "
                "restart of Ouroboros, tries the GPU again")
    what = ("the GPU ran out of memory or failed to load it" if _DEVICE_FAILURE.search(log_text)
            else f"its GPU start crashed (code {returncode})")
    return f"{what}. To skip the GPU attempt, set Layers on the GPU to 0"


def config_file_launch(environ: Mapping[str, str]) -> Optional[dict]:
    """What a non-empty ``CONFIG_FILE`` decides instead of the command line (llama-cpp-python 0.3.38
    ``server/__main__.py`` then takes every server and model setting from it): ``None`` without one, else its one
    model's window (0 where the file names none or cannot be read: nothing is confirmed), port and served name."""
    path = environ.get("CONFIG_FILE")
    if not path:
        return None
    facts: dict = {"n_ctx": 0, "port": None, "model": ""}
    try:
        with open(path, "rb") as handle:
            if path.endswith((".yaml", ".yml")):
                import yaml

                data = yaml.safe_load(handle)
            else:
                data = json.loads(handle.read())
        models = data.get("models") or []
        model = models[0] if len(models) == 1 and isinstance(models[0], dict) else {}
        window, port = model.get("n_ctx"), data.get("port", 8000)  # the vendor's ServerSettings.port default
        facts.update(n_ctx=window if type(window) is int and window > 0 else 0,
                     port=port if type(port) is int else None,
                     model=str(model.get("model_alias") or model.get("model") or ""))
    except Exception:
        pass
    note = "the server's CONFIG_FILE sets its GPU layers and window"
    return {**facts, "note": note + ("" if facts["n_ctx"] else "; the window is not confirmed")}


def served_names(model_path: str, environ: Mapping[str, str], config: Optional[dict]) -> frozenset:
    """The model ids this launch's ``/v1/models`` may list (llama-cpp-python names a model by its alias, else by its
    ``--model``; ``MODEL_ALIAS`` in any letter case is an alias too). A config file names its own, and one that names
    no single model leaves the set empty: then the launch cannot say, and any answer counts."""
    if config is not None:
        return frozenset({config["model"]} - {""})
    return frozenset({model_path, *(value for key, value in environ.items() if key.lower() == "model_alias" and value)})


def port_answers(port: int) -> bool:
    """Whether a program already answers on this loopback port, so the built-in server would not get it."""
    try:
        with socket.create_connection(("127.0.0.1", int(port)), timeout=0.5):
            return True
    except OSError:
        return False


def on_processor(cmd: list) -> list:
    """The same launch with every layer on the processor."""
    index = cmd.index("--n_gpu_layers") + 1
    return [*cmd[:index], "0", *cmd[index + 1:]]


def server_popen_kwargs() -> dict:
    """How the managed server process starts: a process group of its own, stderr kept for its exit record, and in its
    environment this tree's import path and the last-position logits default (``with_last_position_logits``)."""
    from ouroboros.local_model_server import with_last_position_logits
    from ouroboros.platform_layer import subprocess_new_group_kwargs

    paths = (str(pathlib.Path(__file__).resolve().parent.parent), os.environ.get("PYTHONPATH", ""))
    return {"stdout": subprocess.DEVNULL, "stderr": subprocess.PIPE, "stdin": subprocess.DEVNULL,
            "env": with_last_position_logits({**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, paths))}),
            **subprocess_new_group_kwargs()}
