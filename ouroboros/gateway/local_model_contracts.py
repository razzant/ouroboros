"""Local model envelopes: ``/api/local-model/start``, ``/status``, ``/test`` and ``/install-runtime``;
re-exported by ``gateway/contracts.py``."""

from typing import Any, Dict, Optional

try:  # Python 3.11+
    from typing import Literal, NotRequired, Required, TypedDict  # type: ignore[attr-defined]
except ImportError:  # pragma: no cover - CI supports Python 3.10.
    from typing_extensions import Literal, NotRequired, Required, TypedDict  # type: ignore[assignment]


class LocalModelStartRequest(TypedDict):
    """``POST /api/local-model/start``: the request stays open while the model downloads; then poll
    ``GET /api/local-model/status`` (downloading, loading, ready or error). Not idempotent. A field of the wrong
    type, or a ``port`` outside 1-65535, answers 400 before anything runs."""

    source: str  # a local path (absolute, ``~`` or a Windows drive or UNC path) or a Hugging Face repo
    filename: NotRequired[str]  # required for a repo
    port: NotRequired[int]  # 1-65535, default 8766; text only as ASCII digits
    n_gpu_layers: NotRequired[int]  # default -1
    n_ctx: NotRequired[int]  # 0 means the factory LOCAL_MODEL_CONTEXT_LENGTH
    chat_format: NotRequired[str]


class LocalModelInstallRequest(TypedDict, total=False):
    """``POST /api/local-model/install-runtime``: an empty body installs the runtime only, the verified version
    (the status's ``runtime_verified_version``) where none is installed, the newest release where one is;
    ``start_after_install`` (validated as Start validates it, before pip runs) also asks for one start after the
    install and its import check succeed. 403 where a deployment's administrator provides the runtime."""

    start_after_install: LocalModelStartRequest


class LocalModelStartResponse(TypedDict):
    """``POST /api/local-model/start``: the model is downloaded and its server is starting; poll the status."""

    status: Literal["starting"]
    model_path: str


class LocalModelRuntimeMissingResponse(TypedDict):
    """412 from Start: the import check could not use the local runtime. ``message`` says it is not installed (the
    check found no ``llama_cpp``), could not be loaded (``runtime_load_error``) or could not be checked (the check
    did not run or finish: ``runtime_check_error``), and who installs or updates it, by ``runtime_install``.
    ``hint`` is the pip command ``POST /api/local-model/install-runtime`` runs, given only where that
    install is offered and the check answered; otherwise it is empty."""

    error: Literal["runtime_missing"]
    message: str
    runtime_install: NotRequired[Literal["offered", "managed"]]  # absent while the policy cannot be read
    hint: str
    runtime_load_error: NotRequired[str]  # the check's output tail or exit code, for Details
    runtime_check_error: NotRequired[str]  # why the check did not run or finish, for Details


class LocalModelStatusResponse(TypedDict, total=False):
    """``GET /api/local-model/status``. ``status``: offline, downloading, loading, ready or error, or stopping
    while a stopped install's worker still ends its pip, import check or file transfer (an internal failure answers
    200 with only ``status`` and ``error``). ``runtime_status``: unknown, ok, missing, installing, install_ok or
    install_error, or model_refused when the installed loader could not read the model file the last start ended on
    (model_refused_after_update when that start followed an update of an installed runtime to the newest release;
    after a first install, of the verified version, it stays model_refused). ``runtime_install``: "offered" where this
    server installs and updates the runtime, "managed" where a deployment's administrator does; absent while the
    policy cannot be read. ``settings_application`` says whether the saved local-model settings are the ones
    running."""

    status: Required[str]
    error: Optional[str]
    error_summary: str  # process exit without the log tail; error retains the diagnosis for Details
    config_file_override: bool  # the vendor takes its model and window from CONFIG_FILE
    model_path: Optional[str]
    model_name: Any
    context_length: Any
    port: Any
    download_progress: Any
    gpu: Dict[str, Any]  # {"layers": the launch's --n_gpu_layers (-1 all, 0 CPU; null: CONFIG_FILE's), "note": why}
    runtime_status: str
    runtime_install: str
    runtime_load_error: str  # with runtime_status missing: as the 412's, empty when it is not installed
    runtime_check_error: str  # with runtime_status missing: as the 412's, empty when the check answered
    pending_start: Optional[LocalModelStartRequest]  # accepted click-time fields until spawn, failure or Stop
    stoppable: bool  # a process it started is still its own, also one a Stop could not end or see end: Stop again
    runtime_install_log: str  # the last 500 characters, with why the install's import check failed
    runtime_package_version: str  # the installed llama-cpp-python; "" when none is installed
    runtime_verified_version: str  # the release Ouroboros's checks run against: what a first install takes
    started_after_install: bool  # the last start was the one an install asked for (``start_after_install``)
    settings_application: Dict[str, Any]  # {status, pending_keys, unknown_keys, summary}


class LocalModelTestResponse(TypedDict):
    """``POST /api/local-model/test``: two real completions; a failed probe is still 200."""

    success: bool
    chat_ok: bool
    tool_call_ok: bool
    details: Any
    tokens_per_sec: Any


__all__ = [
    "LocalModelStartRequest", "LocalModelInstallRequest", "LocalModelStartResponse",
    "LocalModelRuntimeMissingResponse", "LocalModelStatusResponse", "LocalModelTestResponse",
]
