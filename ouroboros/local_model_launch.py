"""What one launch of the built-in llama-cpp server is made of and what its end means, as pure decisions: the values a
launch takes from settings, the GPU layers it serves, and the error a server that exited leaves."""

from __future__ import annotations

import re
import subprocess
from typing import Any, Callable, Tuple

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


def exit_words(returncode: Any, log: str, served: int, *, starting: bool) -> str:
    """The error a server that exited leaves: its exit code and the end of its log. A start that offloaded layers and
    whose log reports a memory or GPU failure also says how to start with fewer layers or on the processor; any other
    end keeps only its own words. Nothing relaunches it by itself."""
    words = (f"Server process exited during startup (code {returncode})" if starting
             else f"Server exited with code {returncode}")
    if tail := log[-_SHOWN_LOG_CHARS:]:
        words += f": {tail}"
    if starting and served and _DEVICE_FAILURE.search(log):
        layers = "every layer" if served < 0 else f"{served} layer{'' if served == 1 else 's'}"
        words += (f" The server was loading {layers} onto the GPU, and its log reports a memory or GPU failure. "
                  "Put fewer layers there, or 0 to run on the processor: Settings → Models → Local model → "
                  "More → Layers on the GPU, or GPU Layers during setup. Then start it again.")
    return words
