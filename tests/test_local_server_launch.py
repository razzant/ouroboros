"""The managed launch of the built-in llama-cpp server: last-position logits unless its environment chooses, every
layer on a GPU the runtime reports unless the owner saved a number, and one honest record of a server that ended,
with what its loader said of a model file it refused.

Keyless and model-free: ``Popen`` records instead of starting a process, the runtime and GPU probes are stand-ins (or
the real probe texts run against a stand-in ``llama_cpp`` package), and no model file is read.
"""
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import local_model, local_model_launch, local_model_server

_LOGITS_SETTINGS = ("logits_all", "draft_model", "config_file")
_REPO = str(pathlib.Path(local_model.__file__).resolve().parent.parent)
_GPU_LOG = b"ggml_metal_buffer_init: error: failed to allocate buffer, size = 9000.00 MiB\n" \
           b"ValueError: Failed to load model from file: /models/fixture.gguf\n"


def _clear_logits_settings(monkeypatch):
    for key in [key for key in os.environ if key.lower() in _LOGITS_SETTINGS]:
        monkeypatch.delenv(key)


class _StandIn(SimpleNamespace):
    """A recorded server process: no pid to signal, and hashable as a process is (a stop keeps it in a set)."""
    __hash__ = object.__hash__


def _answer(stdout="gpu_offload=1\n", returncode=0):
    return lambda: subprocess.CompletedProcess(["python"], returncode, stdout, "")


# Python's own words for an import check that found no ``llama_cpp`` at all: the one answer that it is not installed.
_ABSENT = subprocess.CompletedProcess(["python"], 1, "", "Traceback (most recent call last):\n  File \"<string>\", "
                                      "line 1, in <module>\nModuleNotFoundError: No module named 'llama_cpp'\n")


def _launch(monkeypatch, *, gpu=_answer(), n_gpu_layers=-1, exits=False, runtime_checked=False, port=8123):
    """``start_server`` with a recording ``Popen``; the import probe passes and the GPU probe answers ``gpu()`` (or
    raises). The manager, every launch it made and every probe script it ran."""
    launches, probes = [], []

    def popen(cmd, **kwargs):  # no process starts; the stand-in has no pid, so nothing can signal one
        launches.append({"cmd": list(cmd), "env": dict(kwargs["env"])})
        return _StandIn(poll=lambda: 1 if exits else None, returncode=1 if exits else None, stderr=None,
                        pid=None, wait=lambda timeout=None: 1 if exits else None)

    def run_probe(script=local_model.RUNTIME_PROBE):
        probes.append(script)
        if script == getattr(local_model, "GPU_PROBE", None):
            return gpu()
        return subprocess.CompletedProcess(["python"], 0, "", "")

    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": popen}))
    monkeypatch.setattr(local_model, "_run_runtime_probe", run_probe)
    manager = local_model.LocalModelManager()
    for name in ("_drain_stderr", "_wait_for_healthy"):
        monkeypatch.setattr(manager, name, lambda *args, **kwargs: None)
    process_environment = dict(os.environ)
    extra = {"runtime_checked": True} if runtime_checked else {}
    manager.start_server("/models/fixture.gguf", port=port, n_gpu_layers=n_gpu_layers, n_ctx=80000, **extra)
    assert dict(os.environ) == process_environment  # only the child's copy carries the default
    return manager, launches, probes


def _served(launch) -> str:
    cmd = launch["cmd"]
    return cmd[cmd.index("--n_gpu_layers") + 1]


@pytest.mark.parametrize("environ, added", [
    ({}, True),
    ({"PATH": "/usr/bin"}, True),
    ({"LOGITS_ALL": "true"}, False),
    ({"logits_all": "1"}, False),  # the vendor reads setting names in any letter case
    ({"LOGITS_ALL": ""}, False),  # an explicit value, malformed or not, is the vendor's to judge
    ({"draft_model": "prompt-lookup-decoding"}, False),
    ({"CONFIG_FILE": "/etc/llama.json"}, False),
    ({"CONFIG_FILE": ""}, True),  # the vendor reads an empty one as none: the command line decides (Astra r4 C6)
    ({"config_file": "/etc/llama.json"}, True),  # the vendor looks the config file up by its exact name only
])
def test_only_an_environment_that_configures_no_logits_choice_gets_the_default(environ, added):
    given = dict(environ)
    result = local_model_server.with_last_position_logits(environ)
    assert environ == given and result is not environ
    assert result == ({**given, "LOGITS_ALL": "false"} if added else given)


def test_the_managed_launch_adds_the_logits_default_and_keeps_every_explicit_choice(monkeypatch):
    """An unconfigured child gets ``LOGITS_ALL=false``; an operator's ``LOGITS_ALL`` (``true`` keeps logprobs), a
    ``DRAFT_MODEL`` or a ``CONFIG_FILE`` reaches it unchanged, and no command-line flag outranks the environment."""
    cases = [
        ({}, {"logits_all": "false"}),
        ({"LOGITS_ALL": "true"}, {"logits_all": "true"}),
        ({"LOGITS_ALL": "false"}, {"logits_all": "false"}),
        ({"DRAFT_MODEL": "prompt-lookup-decoding"}, {"draft_model": "prompt-lookup-decoding"}),
        ({"CONFIG_FILE": "/etc/llama.json"}, {"config_file": "/etc/llama.json"}),
        ({"CONFIG_FILE": ""}, {"config_file": "", "logits_all": "false"}),
    ]
    for operator, child in cases:
        with monkeypatch.context() as patch:
            _clear_logits_settings(patch)
            for key, value in operator.items():
                patch.setenv(key, value)
            _manager, [launch], _probes = _launch(patch)
            env = launch["env"]
            assert {key.lower(): value for key, value in env.items() if key.lower() in _LOGITS_SETTINGS} == child
            assert not [argument for argument in launch["cmd"]
                        if argument.startswith(("--logits_all", "--draft_model", "--config"))]
            assert env["PYTHONPATH"].split(os.pathsep)[0] == _REPO  # the child still imports this tree's server


@pytest.mark.parametrize("environ, added", [
    ({}, True),
    ({"PATH": "/usr/bin"}, True),
    ({"INTERRUPT_REQUESTS": "true"}, False),  # an operator who wants the vendor's interruption keeps it
    ({"interrupt_requests": "1"}, False),  # in any letter case
    ({"INTERRUPT_REQUESTS": ""}, False),  # an explicit value, malformed or not, is the vendor's to judge
    ({"CONFIG_FILE": "/etc/llama.json"}, False),  # the file owns every server setting
    ({"CONFIG_FILE": ""}, True),
    ({"LOGITS_ALL": "true", "DRAFT_MODEL": "prompt-lookup-decoding"}, True),  # the logits rules are the logits' own
])
def test_only_an_environment_that_configures_no_interruption_gets_whole_streams(environ, added):
    given = dict(environ)
    result = local_model_server.with_whole_streams(environ)
    assert environ == given and result is not environ
    assert result == ({**given, "INTERRUPT_REQUESTS": "false"} if added else given)


def test_the_managed_launch_never_cuts_a_stream_for_a_waiting_request_unless_configured(monkeypatch):
    """The child reads ``INTERRUPT_REQUESTS=false`` (llama-cpp-python 0.3.38 otherwise ends a stream mid-reply when
    another request waits); an operator's value or a ``CONFIG_FILE`` reaches it unchanged, and no flag outranks it."""
    for operator, child in (({}, "false"), ({"INTERRUPT_REQUESTS": "true"}, "true"),
                            ({"CONFIG_FILE": "/etc/llama.json"}, None)):
        with monkeypatch.context() as patch:
            _clear_logits_settings(patch)
            for key in [key for key in os.environ if key.lower() == "interrupt_requests"]:
                patch.delenv(key)
            for key, value in operator.items():
                patch.setenv(key, value)
            _manager, [launch], _probes = _launch(patch)
            assert launch["env"].get("INTERRUPT_REQUESTS") == child
            assert not [argument for argument in launch["cmd"] if argument.startswith("--interrupt")]


def test_the_managed_launch_names_the_saved_state_memory_limit(monkeypatch):
    """The child reads how much memory its model's saved states may take (``local_model_checkpoints``): 160 MiB
    unless the operator's environment names another whole number; 0 turns the reuse off. No vendor ``--cache``."""
    from ouroboros.local_model_checkpoints import CACHE_MAX_MIB_ENV

    for operator, child in ((None, "160"), ("0", "0"), ("64", "64"), ("a lot", "160")):
        with monkeypatch.context() as patch:
            patch.delenv(CACHE_MAX_MIB_ENV, raising=False)
            if operator is not None:
                patch.setenv(CACHE_MAX_MIB_ENV, operator)
            _manager, [launch], _probes = _launch(patch)
            assert launch["env"][CACHE_MAX_MIB_ENV] == child
            assert not [argument for argument in launch["cmd"] if argument.startswith("--cache")]


def _timeout():
    raise subprocess.TimeoutExpired("python", 15)


def test_the_gpu_probe_decides_only_a_default_launch_and_its_failure_is_a_visible_processor_launch(monkeypatch):
    """-1 asks a probe of its own: a GPU gives every layer; no GPU, a crashed (signal) or timed-out probe give the
    processor (0) with the reason in the status, and the runtime check is untouched. A saved number, 0 included,
    launches as written and runs no GPU probe; the applied settings keep the configured value either way."""
    cases = [
        (_answer(), -1, "-1", ""),
        (_answer("gpu_offload=0\n"), -1, "0", "this runtime reports no GPU"),
        (_answer(""), -1, "0", "this runtime reports no GPU"),
        (_answer("", -11), -1, "0", "the GPU check failed (exit code -11)"),
        (_timeout, -1, "0", "the GPU check did not answer in time"),
        (_answer("", -11), 0, "0", ""),
        (_answer(), 12, "12", ""),
        (_answer("gpu_offload=0\n"), 12, "12", ""),
    ]
    for gpu, configured, served, note in cases:
        with monkeypatch.context() as patch:
            manager, [launch], probes = _launch(patch, gpu=gpu, n_gpu_layers=configured)
            assert _served(launch) == served, (configured, note)
            status = manager.status_dict()
            assert status["status"] == "loading" and status["error"] is None  # never "runtime missing"
            assert status["gpu"] == {"layers": int(served), "note": note}
            assert manager._launch_settings["LOCAL_MODEL_N_GPU_LAYERS"] == configured
            assert probes == [local_model.RUNTIME_PROBE] + ([local_model.GPU_PROBE] if configured == -1 else [])
            line = " ".join(launch["cmd"])  # the published binding still reads the model, port and window
            assert local_model._SERVING_CONTEXT_ARGV_RE.search(line).group(1) == "80000"
            assert local_model._SERVING_MODEL_ARGV_RE.search(line).groups() == ("/models/fixture.gguf", "8123")
            manager._proc = None


def test_a_caller_that_just_checked_the_runtime_starts_without_a_second_check(monkeypatch):
    """The Start route and autostart run ``check_runtime`` themselves; the start that follows probes only the GPU."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.models import api_local_model_start
    from ouroboros.local_model_autostart import auto_start_local_model

    _manager, [launch], probes = _launch(monkeypatch, runtime_checked=True)
    assert probes == [local_model.GPU_PROBE] and _served(launch) == "-1"
    checks, started = [], []
    manager = SimpleNamespace(is_running=False, get_status=lambda: "offline",
                              claim_launch=lambda: True, release_launch=lambda: None,
                              check_runtime=lambda: checks.append(True) or True,
                              download_model=lambda source, filename: "/models/fixture.gguf",
                              start_server=lambda path, **kwargs: started.append(kwargs))
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    auto_start_local_model({"LOCAL_MODEL_SOURCE": "/models/fixture.gguf"})
    app = Starlette(routes=[Route("/api/local-model/start", api_local_model_start, methods=["POST"])])
    with TestClient(app) as client:
        assert client.post("/api/local-model/start", json={"source": "/models/fixture.gguf"}).status_code == 200
    assert len(checks) == 2 and [launch.get("runtime_checked") for launch in started] == [True, True]


def test_a_blank_or_malformed_launch_number_reads_its_default_everywhere(monkeypatch):
    """Settings may hold ``""`` or ``null`` for a cleared field: the launch values read the defaults, setup reads a
    blank GPU field as -1 (a typo stays its error), and Start reads a null ``n_gpu_layers`` as -1."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.models import api_local_model_start
    from ouroboros.onboarding_wizard import prepare_onboarding_settings

    values = local_model.local_model_settings({"LOCAL_MODEL_PORT": None, "LOCAL_MODEL_N_GPU_LAYERS": "",
                                               "LOCAL_MODEL_CONTEXT_LENGTH": "a lot"})
    assert (values["LOCAL_MODEL_PORT"], values["LOCAL_MODEL_N_GPU_LAYERS"], values["LOCAL_MODEL_CONTEXT_LENGTH"]) == (
        8766, -1, 80000)
    assert local_model.local_model_settings({"LOCAL_MODEL_N_GPU_LAYERS": "0"})["LOCAL_MODEL_N_GPU_LAYERS"] == 0
    local = {"TOTAL_BUDGET": 10, "OUROBOROS_PER_TASK_COST_USD": 20, "LOCAL_MODEL_SOURCE": "org/model-GGUF",
             "LOCAL_MODEL_FILENAME": "model.gguf", "LOCAL_MODEL_CONTEXT_LENGTH": 16384, "LOCAL_MODEL_CHAT_FORMAT": "",
             "LOCAL_ROUTING_MODE": "all", "OUROBOROS_MODEL": "openai::gpt-5.5",
             "OUROBOROS_MODEL_HEAVY": "openai::gpt-5.5", "OUROBOROS_MODEL_LIGHT": "openai::gpt-5.5-mini",
             "OUROBOROS_MODEL_FALLBACKS": "openai::gpt-5.5-mini"}
    prepared, error = prepare_onboarding_settings({**local, "LOCAL_MODEL_N_GPU_LAYERS": ""}, {})
    assert error is None and prepared["LOCAL_MODEL_N_GPU_LAYERS"] == -1
    assert prepare_onboarding_settings({**local, "LOCAL_MODEL_N_GPU_LAYERS": "many"}, {})[1]  # a typo stays an error

    started = []
    manager = SimpleNamespace(is_running=False, get_status=lambda: "offline", check_runtime=lambda: True,
                              claim_launch=lambda: True, release_launch=lambda: None,
                              download_model=lambda source, filename: source,
                              start_server=lambda path, **kwargs: started.append(kwargs))
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    app = Starlette(routes=[Route("/api/local-model/start", api_local_model_start, methods=["POST"])])
    with TestClient(app) as client:
        answer = client.post("/api/local-model/start", json={"source": "/models/fixture.gguf", "n_gpu_layers": None})
    assert answer.status_code == 200, answer.text
    assert [launch["n_gpu_layers"] for launch in started] == [-1]


def test_a_fresh_install_defaults_to_every_layer_on_a_gpu(monkeypatch):
    """No saved number: the shipped default, the launch values, the setup wizard's first state and autostart say -1."""
    from ouroboros import config
    from ouroboros.local_model_autostart import auto_start_local_model
    from ouroboros.settings_setup_contract import build_initial_setup_state

    assert config.SETTINGS_DEFAULTS["LOCAL_MODEL_N_GPU_LAYERS"] == -1
    assert local_model.local_model_settings({})["LOCAL_MODEL_N_GPU_LAYERS"] == -1
    monkeypatch.delenv("LOCAL_MODEL_N_GPU_LAYERS", raising=False)
    fresh = config.settings_of_document(None, present=False)  # what a read sees before any settings file exists
    assert fresh["LOCAL_MODEL_N_GPU_LAYERS"] == -1
    assert build_initial_setup_state(fresh, "web")["localGpuLayers"] == -1

    started = []
    manager = SimpleNamespace(is_running=False, get_status=lambda: "offline", check_runtime=lambda: True,
                              claim_launch=lambda: True, release_launch=lambda: None,
                              download_model=lambda source, filename: "/models/fixture.gguf",
                              start_server=lambda path, **kwargs: started.append(kwargs))
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    auto_start_local_model({"LOCAL_MODEL_SOURCE": "/models/fixture.gguf"})
    assert [launch["n_gpu_layers"] for launch in started] == [-1]


@pytest.fixture
def launch_settings(tmp_path, monkeypatch):
    """A settings document of its own, with no launch number from the environment."""
    from ouroboros import config

    monkeypatch.setattr(config, "DATA_DIR", tmp_path, raising=True)
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json", raising=True)
    for key in config.SETTINGS_DEFAULTS:
        monkeypatch.delenv(key, raising=False)
    config.reset_runtime_mode_baseline_for_tests()
    yield tmp_path / "settings.json"
    config.reset_runtime_mode_baseline_for_tests()


_GPU, _GPU_MARK, _WINDOW = "LOCAL_MODEL_N_GPU_LAYERS", "_local_gpu_layers_format", "LOCAL_MODEL_CONTEXT_LENGTH"


@pytest.mark.parametrize("saved", [0, "0", "00", " 0 ", 0.0])
def test_a_gpu_number_every_save_once_wrote_reads_as_auto_once_whatever_its_spelling(launch_settings, saved):
    """Every settings save once wrote every shipped default, so a saved 0 GPU layers may be no choice: without its
    marker it reads as Auto inside the document, however the document spells the number, the first whole-document save
    writes -1 with the marker, and a 0 chosen after it stays. Any other number was always a choice."""
    from ouroboros import config

    launch_settings.write_text(json.dumps({_GPU: saved}), encoding="utf-8")
    view = config.load_settings()
    assert (view[_GPU], view[_GPU_MARK]) == (-1, 1)
    assert local_model.local_model_settings(view)[_GPU] == -1
    config.save_settings(view)  # config's own whole-document writer (Settings writes through ``persisted_settings``)
    saved_document = json.loads(launch_settings.read_text(encoding="utf-8"))
    assert (saved_document[_GPU], saved_document[_GPU_MARK]) == (-1, 1)
    launch_settings.write_text(json.dumps({**saved_document, _GPU: 0}), encoding="utf-8")
    assert config.load_settings()[_GPU] == 0  # chosen again after the migration: the owner's
    launch_settings.write_text(json.dumps({_GPU: 12}), encoding="utf-8")
    assert config.load_settings()[_GPU] == 12


@pytest.mark.parametrize("provenance", [False, True])
def test_an_inherited_mirror_of_the_old_gpu_number_does_not_undo_the_migration(launch_settings, monkeypatch,
                                                                               provenance):
    """An earlier launcher exported every saved setting into the server's environment, with or without the record of
    that projection: the document's unmarked 0 still reads Auto, since a saved value outranks the environment, and
    the projection of what is in force carries -1; the first save writes it with the marker (Opus r4 C1)."""
    from ouroboros import config
    from ouroboros.settings_integrity import PROJECTED_SETTINGS_ENV

    launch_settings.write_text(json.dumps({_GPU: 0, _WINDOW: 16384}), encoding="utf-8")
    inherited = {}
    config.apply_settings_to_env({**config.SETTINGS_DEFAULTS, _GPU: 0, _WINDOW: 16384}, environ=inherited)
    monkeypatch.setenv(_GPU, inherited[_GPU])
    monkeypatch.setenv(_WINDOW, inherited[_WINDOW])
    monkeypatch.delenv(PROJECTED_SETTINGS_ENV, raising=False)
    if provenance:
        monkeypatch.setenv(PROJECTED_SETTINGS_ENV, inherited[PROJECTED_SETTINGS_ENV])
    loaded = config.load_settings(migrate=True)
    assert (loaded[_GPU], loaded[_GPU_MARK], loaded[_WINDOW]) == (-1, 1, 16384)
    projected = {}
    config.apply_settings_to_env(loaded, environ=projected)
    assert projected[_GPU] == "-1" and projected[_WINDOW] == "16384"
    config.save_settings(loaded)
    stored = json.loads(launch_settings.read_text(encoding="utf-8"))
    assert (stored[_GPU], stored[_GPU_MARK], stored[_WINDOW]) == (-1, 1, 16384)


def test_a_settings_file_an_earlier_release_saved_reads_auto_and_keeps_its_window(launch_settings):
    """The bytes v6.113.4's own ``save_settings`` wrote (0 GPU layers, a 16,384 window, no marker): Auto and that
    window are in force, and a whole-document save writes -1 with its marker and the window as it was."""
    from ouroboros import config

    fixture = pathlib.Path(__file__).parent / "fixtures" / "nminus1" / "settings_v6.113.4.json"
    launch_settings.write_text(fixture.read_text(encoding="utf-8"), encoding="utf-8")
    view = config.load_settings()
    assert (view[_GPU], view[_WINDOW]) == (-1, 16384)
    config.save_settings(view)
    stored = json.loads(launch_settings.read_text(encoding="utf-8"))
    assert (stored[_GPU], stored[_GPU_MARK], stored[_WINDOW]) == (-1, 1, 16384)
    assert not [key for key in stored if key.startswith("_local_context")]


def test_the_gpu_migration_writes_nothing_by_itself_and_an_environment_counts_where_no_number_is_saved(
        launch_settings, monkeypatch):
    """A document without the key reads the default and gains neither the key nor the marker, even on a boot's
    locked read; the environment sets it there. An unmarked saved 0 reads Auto whatever the environment says, and
    no read writes the document."""
    from ouroboros import config

    launch_settings.write_text(json.dumps({"LOCAL_MODEL_SOURCE": "org/model-GGUF"}), encoding="utf-8")
    assert config.load_settings(migrate=True)[_GPU] == -1
    assert not {_GPU, _GPU_MARK} & set(json.loads(launch_settings.read_text(encoding="utf-8")))
    monkeypatch.setenv(_GPU, "12")
    assert config.load_settings()[_GPU] == 12
    launch_settings.write_text(json.dumps({_GPU: 0}), encoding="utf-8")
    assert config.load_settings()[_GPU] == -1
    assert json.loads(launch_settings.read_text(encoding="utf-8")) == {_GPU: 0}


def test_a_start_that_ends_names_its_log_and_offers_fewer_layers_only_for_a_memory_or_gpu_failure(monkeypatch):
    """A start on the owner's number of GPU layers whose log reports a memory or GPU failure says where to put fewer
    layers or 0, in Settings and in setup; any other end, and a processor start, keep only their own words. None of
    them starts again by itself."""
    unrelated = b"llama_model_load: error loading model: unknown model architecture: 'fixture'\n"
    for layers, gpu, log, hinted in ((12, _answer(), _GPU_LOG, True), (12, _answer(), unrelated, False),
                                     (0, _answer(), _GPU_LOG, False),
                                     (-1, _answer("gpu_offload=0\n"), _GPU_LOG, False)):
        with monkeypatch.context() as patch:
            manager, launches, _probes = _launch(patch, gpu=gpu, n_gpu_layers=layers, exits=True)
            manager._stderr_buf = log
            local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
            status = manager.status_dict()
            assert status["status"] == "error" and len(launches) == 1
            assert log.decode().strip().splitlines()[0] in status["error"]
            where = ("fewer layers", "or 0", "Settings → Models → Local model → More → Layers on the GPU", "GPU Layers")
            offered = all(words in status["error"] for words in where)
            assert offered is hinted, status["error"]


def test_a_status_read_leaves_a_starts_end_to_its_health_wait_which_records_it_in_full(monkeypatch):
    """The settings page reads the status right after Start and every 3 s, on the gateway's event loop. The server
    dies while the health wait sleeps: the status read that comes first records nothing (it shows loading and can
    start nothing); the health wait that wakes later waits for the log the drain is still reading and records code,
    log and the GPU words (Astra r5 A4, Opus r5 N3)."""
    manager, _launches, _probes = _launch(monkeypatch, n_gpu_layers=12)
    proc, died, asked = manager._proc, threading.Event(), threading.Event()
    proc.poll, proc.returncode = (lambda: 1 if died.is_set() else None), 1

    def not_listening():
        asked.set()
        raise ConnectionError("not listening yet")

    monkeypatch.setattr(manager, "health_check", not_listening)
    waiter = threading.Thread(target=local_model.LocalModelManager._wait_for_healthy, args=(manager,),
                              kwargs={"timeout": 10})
    waiter.start()
    assert asked.wait(5)  # the health wait holds this generation and sleeps
    def drain():  # the end of the pipe arrives a moment after the exit
        time.sleep(0.05)
        manager._stderr_buf = _GPU_LOG

    manager._stderr_thread = threading.Thread(target=drain)
    died.set()
    manager._stderr_thread.start()
    assert manager.status_dict()["status"] == "loading" and manager._proc is proc  # the page's poll comes first
    waiter.join(10)
    status = manager.status_dict()
    assert not waiter.is_alive() and status["status"] == "error" and manager._proc is None
    assert "failed to allocate buffer" in status["error"] and "Layers on the GPU" in status["error"], status["error"]


class _EndedServer:
    """A stand-in server process that has already exited with code 1; its stderr is a real pipe."""
    pid, returncode = None, 1

    def __init__(self, stderr):
        self.stderr = stderr

    def poll(self):
        return 1

    def wait(self, timeout=None):
        return 1


def _crashed_start(monkeypatch, *, log=_GPU_LOG, n_gpu_layers=12, close_stderr_after=0.0,
                   during_custody=lambda manager: None):
    """A real ``start_server`` whose stand-in server has already exited (code 1) with ``log`` (the GPU failure) on a real
    stderr pipe that the real drain reads; the pipe ends ``close_stderr_after`` seconds after the custody record, which
    runs ``during_custody`` while the start still holds the manager. The health wait takes its first step only once
    ``gate`` opens; ``settled`` says it has returned. A writer thread fills the pipe, whose buffer can be 4 KiB."""
    from ouroboros import process_custody

    read_end, write_end = os.pipe()
    def write():
        left = memoryview(log)
        while left:
            left = left[os.write(write_end, left):]

    writer = threading.Thread(target=write, daemon=True)
    writer.start()
    proc = _EndedServer(os.fdopen(read_end, "rb"))
    manager, gate, settled = local_model.LocalModelManager(), threading.Event(), threading.Event()
    health = manager._wait_for_healthy

    def gated(*args, **kwargs):
        try:
            gate.wait(5)
            health(*args, **{"timeout": 2, **kwargs})
        finally:
            settled.set()

    def close():
        writer.join(5)
        os.close(write_end)

    def custody(*args, **kwargs):
        threading.Timer(close_stderr_after, close).start()
        during_custody(manager)

    def not_listening():
        raise ConnectionError("not listening")

    popen = SimpleNamespace(**{**vars(subprocess), "Popen": lambda *args, **kwargs: proc})
    monkeypatch.setattr(local_model, "subprocess", popen)
    monkeypatch.setattr(local_model, "_run_runtime_probe", lambda script=local_model.RUNTIME_PROBE: _answer()())
    monkeypatch.setattr(process_custody, "record_process", custody)
    monkeypatch.setattr(local_model, "terminate_process_tree", lambda child: None)
    monkeypatch.setattr(manager, "_wait_for_healthy", gated)
    monkeypatch.setattr(manager, "health_check", not_listening)
    manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=n_gpu_layers, n_ctx=80000)
    return manager, gate, settled, proc.stderr


def _full_start_exit(error):
    return all(words in (error or "") for words in ("during startup (code 1)", "failed to allocate buffer",
                                                    "Layers on the GPU"))


@pytest.mark.parametrize("calls", [("status",), ("status", "stop"), ("stop", "status")])
def test_a_status_read_and_a_stop_before_the_health_wait_keep_their_own_outcome(monkeypatch, calls):
    """The server is dead before the health wait's first step. A status read records nothing; a stop leaves a clean
    offline. The health wait that starts afterwards records the start's code, log and GPU words unless a stop came
    first, and never writes over its offline."""
    manager, gate, settled, stderr = _crashed_start(monkeypatch)
    seen = {}
    try:
        for call in calls:
            if call == "stop":
                manager.stop_server()
            seen[call] = manager.status_dict()
    finally:
        gate.set()
        assert settled.wait(5)
        manager._stderr_thread.join(5)
        stderr.close()
    if calls[0] == "status":
        assert seen["status"]["status"] == "loading" and seen["status"]["error"] is None, seen
    if "stop" in seen:
        assert seen["stop"]["status"] == "offline" and seen["stop"]["error"] is None, seen
    final = manager.status_dict()
    if "stop" in calls:
        assert (final["status"], final["error"]) == ("offline", None), final
    else:
        assert final["status"] == "error" and _full_start_exit(final["error"]), final


def test_the_health_wait_that_records_a_starts_end_waits_for_that_servers_log(monkeypatch):
    """The server dies before its drain exists, and its pipe ends a moment after the start recorded the process: the
    health wait waits for that same process's drain, so the record keeps code, log and the GPU words; a status read
    while the start still holds the manager records nothing."""
    reads = []

    def read_now(manager):  # a status read while the start holds the manager answers at once
        reader = threading.Thread(target=lambda: reads.append(manager.status_dict()))
        reader.start()
        reader.join(5)

    manager, gate, settled, stderr = _crashed_start(monkeypatch, close_stderr_after=0.25, during_custody=read_now)
    try:
        [read] = reads
    finally:
        gate.set()
        assert settled.wait(5)
        manager._stderr_thread.join(5)
        stderr.close()
    status = manager.status_dict()
    assert read["status"] == "loading" and status["status"] == "error" and _full_start_exit(status["error"]), status
    assert manager._proc is None


def test_a_status_read_of_a_ready_server_that_ended_does_not_wait_for_its_log(monkeypatch):
    """The gateway reads the status on its event loop. Only a start's record waits for the drain; a ready server that
    ends is recorded at once with its code while its drain may still be reading."""
    from ouroboros import server_process

    manager, _launches, _probes = _launch(monkeypatch)
    monkeypatch.setattr(manager, "health_check", _ready_health())
    monkeypatch.setattr(server_process, "record_service_binding", lambda *args, **kwargs: None)
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    assert manager.get_status() == "ready"
    reading = threading.Event()
    manager._stderr_thread = threading.Thread(target=reading.wait, args=(5,), daemon=True)
    manager._stderr_thread.start()
    manager._proc.poll, manager._proc.returncode = (lambda: -6), -6
    started = time.monotonic()
    status = manager.status_dict()
    elapsed = time.monotonic() - started
    reading.set()
    assert status["status"] == "error" and status["error"] == "Server exited with code -6", status
    assert elapsed < 0.25, elapsed


def test_the_log_of_a_server_that_is_no_longer_current_never_reaches_the_record(monkeypatch):
    """A stopped or replaced server's drain may finish late: its log stays out of the current buffer."""
    manager, _launches, _probes = _launch(monkeypatch)
    read_end, write_end = os.pipe()
    os.write(write_end, b"the previous server's last words\n")
    os.close(write_end)
    manager._stderr_buf = b"the current server's log"
    with os.fdopen(read_end, "rb") as stderr:
        local_model.LocalModelManager._drain_stderr(manager, SimpleNamespace(stderr=stderr))
    assert manager._stderr_buf == b"the current server's log"


@pytest.mark.parametrize("processor_start", ["ready", "ends"])
def test_an_auto_start_whose_gpu_start_ends_starts_once_on_the_processor_and_says_why(monkeypatch, processor_start):
    """Auto keeps the setup card's promise: a start that loaded its layers onto the GPU and ended before it was ready
    starts once more with every layer on the processor, the status says why (Settings shows it after "on the
    processor") and the saved Auto stays applied. The processor start's own end is an error, never a third start."""
    from ouroboros import server_process

    manager, launches, _probes = _launch(monkeypatch, exits=True)
    first = manager._proc
    manager._stderr_buf = _GPU_LOG
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)  # the GPU start's health wait records its end
    status = manager.status_dict()
    reason = "the GPU ran out of memory or failed to load it"
    step = ". To skip the GPU attempt, set Layers on the GPU to 0"
    assert [_served(launch) for launch in launches] == ["-1", "0"]
    assert launches[1]["cmd"] == [part if index != launches[0]["cmd"].index("--n_gpu_layers") + 1 else "0"
                                  for index, part in enumerate(launches[0]["cmd"])]
    assert (status["status"], status["error"], status["gpu"]) == ("loading", None, {"layers": 0, "note": reason + step})
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1, proc=first)  # a late wait for the GPU start
    assert len(launches) == 2 and manager._launch_settings["LOCAL_MODEL_N_GPU_LAYERS"] == -1
    if processor_start == "ready":
        manager._proc.poll = lambda: None
        monkeypatch.setattr(manager, "health_check", _ready_health())
        monkeypatch.setattr(server_process, "record_service_binding", lambda *args, **kwargs: None)
        local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
        status = manager.status_dict()
        assert (status["status"], status["gpu"]) == ("ready", {"layers": 0, "note": reason + step})
        saved = {"LOCAL_MODEL_PORT": 8123, "LOCAL_MODEL_N_GPU_LAYERS": -1, "LOCAL_MODEL_CONTEXT_LENGTH": 80000}
        assert manager.settings_application(saved)["pending_keys"] == []
        manager._proc = None
    else:
        local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)  # the processor start's health wait
        status = manager.status_dict()
        assert len(launches) == 2 and status["status"] == "error"
        assert status["error"] == "Server process exited during startup (code 1)", status["error"]
        assert status["gpu"] == {"layers": 0, "note": reason}, "no step to skip a GPU attempt the processor followed"


@pytest.mark.parametrize("layers, panic", [(12, False), (-1, True)])
def test_an_owners_number_or_a_panic_never_starts_it_again_on_the_processor(monkeypatch, layers, panic):
    """A number of GPU layers the owner saved keeps r2's answer, the error with where to change it; after Panic an
    ended start stays ended."""
    manager, launches, _probes = _launch(monkeypatch, n_gpu_layers=layers, exits=True)
    manager._stderr_buf, manager._panic_requested = _GPU_LOG, panic
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    status = manager.status_dict()
    assert len(launches) == 1 and status["status"] == "error" and status["gpu"]["note"] == ""
    assert "failed to allocate buffer" in status["error"] and "Layers on the GPU" in status["error"]


def test_stop_forgets_the_gpu_layers_its_launch_served(monkeypatch):
    manager, _launches, _probes = _launch(monkeypatch, gpu=_answer("gpu_offload=0\n"))
    assert manager.status_dict()["gpu"] == {"layers": 0, "note": "this runtime reports no GPU"}
    manager._proc = None  # nothing to signal: the stand-in never ran
    manager._served_gpu_layers = -1
    manager.stop_server()
    assert manager.status_dict()["gpu"] == {"layers": 0, "note": ""} and manager._served_gpu_layers == 0


def test_a_ready_server_that_reports_no_window_shows_the_window_it_was_started_with(monkeypatch):
    """llama-cpp-python's ``/v1/models`` names no window: the status shows the launched ``n_ctx``, never 0."""
    from ouroboros import server_process

    manager, _launches, _probes = _launch(monkeypatch)
    monkeypatch.setattr(manager, "health_check", _ready_health())
    monkeypatch.setattr(server_process, "record_service_binding", lambda *args, **kwargs: None)
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    status = manager.status_dict()
    assert status["status"] == "ready" and status["context_length"] == 80000
    manager._proc = None


def test_the_vendor_still_names_the_settings_the_launch_environment_relies_on():
    """``with_last_position_logits`` decides by setting names: a renamed field would bring the logits array back."""
    settings = pytest.importorskip("llama_cpp.server.settings")
    fields = settings.ModelSettings.model_fields
    assert {"logits_all", "draft_model"} <= set(fields)
    assert fields["logits_all"].default is True  # the vendor default the launch environment turns off


def test_the_vendor_reads_the_stream_interruption_from_the_environment(monkeypatch):
    """``with_whole_streams`` relies on it: ``INTERRUPT_REQUESTS`` in the child's environment is the server's own
    setting, true by default. Skips where the vendor package is absent; recheck on a vendor upgrade."""
    settings = pytest.importorskip("llama_cpp.server.settings")
    assert settings.ServerSettings.model_fields["interrupt_requests"].default is True
    monkeypatch.setenv("INTERRUPT_REQUESTS", "false")
    assert settings.ServerSettings().interrupt_requests is False


def test_the_runtime_probe_needs_only_the_import_and_the_gpu_probe_reports_offload(monkeypatch, tmp_path):
    """The real probe texts against a stand-in ``llama_cpp``: the runtime check passes whenever the server imports,
    whatever the GPU query does; the GPU probe reports a GPU, no GPU, or fails on its own."""
    cases = [
        ("def llama_supports_gpu_offload():\n    return True\n", True, "-1"),
        ("def llama_supports_gpu_offload():\n    return False\n", True, "0"),
        ("", True, "0"),
        ("def llama_supports_gpu_offload():\n    raise OSError('no backend')\n", True, "0"),
        ("raise ImportError('broken runtime')\n", False, "0"),
    ]
    for index, (package, importable, served) in enumerate(cases):
        root = tmp_path / f"runtime{index}"
        (root / "llama_cpp" / "server").mkdir(parents=True)
        (root / "llama_cpp" / "__init__.py").write_text(package, encoding="utf-8")
        (root / "llama_cpp" / "server" / "__init__.py").write_text("", encoding="utf-8")
        (root / "llama_cpp" / "server" / "app.py").write_text("", encoding="utf-8")
        monkeypatch.setenv("PYTHONPATH", str(root))
        runtime = local_model._run_runtime_probe()
        assert (runtime.returncode == 0) is importable, (index, runtime.stderr)
        layers, _note = local_model.served_gpu_layers(-1, lambda: local_model._run_runtime_probe(local_model.GPU_PROBE))
        assert str(layers) == served, index


# --- r6: the reviews of r5 against base, kept to the owner's choices ---

def _ready_health(name="fixture"):
    return lambda: {"ok": True, "model_name": name, "context_length": 0}


def _not_listening():
    raise ConnectionError("not listening")


def test_a_config_file_launch_is_the_base_launch_with_only_the_logits_exception(monkeypatch, tmp_path):
    """llama-cpp-python 0.3.38 takes every server and model setting from a non-empty ``CONFIG_FILE`` and ignores the
    command line (Astra r5 C2, Opus r5 N1). PR-0 claims nothing about such a server: the launch keeps the configured
    port and window as before, runs no GPU check, says nothing of the GPU and starts nothing again on the processor;
    only the logits default is the file's (``with_last_position_logits``)."""
    _clear_logits_settings(monkeypatch)
    path = tmp_path / "llama.json"
    path.write_text(json.dumps({"port": 8124, "models": [{"model": "/models/other.gguf", "n_ctx": 32768}]}),
                    encoding="utf-8")
    monkeypatch.setenv("CONFIG_FILE", str(path))
    manager, launches, probes = _launch(monkeypatch, exits=True)
    cmd = launches[0]["cmd"]
    assert probes == [local_model.RUNTIME_PROBE] and manager.port == 8123
    assert (cmd[cmd.index("--port") + 1], cmd[cmd.index("--n_ctx") + 1]) == ("8123", "80000")
    assert not {key.lower() for key in launches[0]["env"]} & {"logits_all"}
    manager._stderr_buf = _GPU_LOG
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    status = manager.status_dict()
    assert status["status"] == "error" and len(launches) == 1 and status["gpu"] == {"layers": None, "note": ""}


@pytest.mark.parametrize("code, log, again", [
    (1, _GPU_LOG, True),
    (1, b"llama_model_load: error loading model: unknown model architecture: 'fixture'\n", False),
    (-15, b"", False),  # an external SIGTERM during the load (Astra r5)
    (-9, b"", False),  # a kill that left nothing in the log
    (0xC0000005, b"", False),  # a Windows crash status with no log
    # Astra r6 A4: only a GPU backend's own allocation or initialisation failure is the GPU's.
    (1, b"ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size 128\n", False),
    (1, b"llama_model_load: failed to allocate the layer input device buffer, using host copies\n"
        b"ggml_metal_buffer_init: warning: failed to allocate buffer, copying through RAM\n"
        b"llama_model_load: error loading model: unknown model architecture: 'fixture'\n", False),
    (1, b"ggml_backend_cuda_buffer_type_alloc_buffer: allocating 9000.00 MiB on device 0: cudaMalloc failed: "
        b"out of memory\n", True),
    (1, b"ggml_vulkan: Device memory allocation of size 9437184000 failed.\n", True),
    (1, b"llama_model_load: error loading model: unable to allocate ROCm0 buffer\n", True),
])
def test_only_the_gpus_own_words_start_an_auto_start_again_on_the_processor(monkeypatch, code, log, again):
    """Only the log's memory or device words say the GPU failed (Astra r5): a signal or an empty log is the error it
    is, with no processor start; the GPU's own failure gets the one processor start (Opus r4 advisory 1)."""
    manager, launches, _probes = _launch(monkeypatch, exits=True)
    manager._proc.returncode, manager._stderr_buf = code, log
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    status = manager.status_dict()
    assert len(launches) == (2 if again else 1) and status["status"] == ("loading" if again else "error"), status


@pytest.mark.parametrize("outlives", [False, True])
def test_a_start_that_never_becomes_ready_stops_before_it_says_so_and_no_start_meets_it_alive(monkeypatch, outlives):
    """The readiness limit ends this start's own process (Astra r5 C3): until that process has exited (its grace,
    then a kill) it is still the manager's, so a second Start is refused while it lives; once it has exited the error
    says why and the next Start is free. One that outlives the kill keeps the port, and Start stays refused."""
    manager, launches, _probes = _launch(monkeypatch)
    proc, alive, attempts = manager._proc, [True], []

    def terminate(child):  # a Start while the process still exits
        try:
            manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=-1, n_ctx=80000)
        except RuntimeError as error:
            attempts.append(str(error))
        alive[0] = outlives

    def wait(timeout=None):
        if alive[0]:
            raise subprocess.TimeoutExpired("server", timeout)
        return -15

    proc.poll, proc.wait = (lambda: None if alive[0] else -15), wait
    monkeypatch.setattr(local_model, "terminate_process_tree", terminate)
    monkeypatch.setattr(local_model, "kill_process_tree", lambda child: None)
    monkeypatch.setattr(manager, "health_check", _not_listening)
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    status = manager.status_dict()
    assert attempts == ["Local model server is already running"] and len(launches) == 1, attempts
    assert status["status"] == "error" and "did not become ready within 1 seconds" in status["error"]
    if outlives:
        assert manager._proc is proc and "did not stop when it was killed" in status["error"]
        with pytest.raises(RuntimeError, match="already running"):
            manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=-1, n_ctx=80000)
        alive[0] = False
    else:
        assert manager._proc is None and "so it was stopped. Start it again" in status["error"]
        manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=-1, n_ctx=80000)
        assert len(launches) == 2
    manager._proc = None


@pytest.mark.parametrize("where", ["start", "processor start"])
def test_a_process_that_cannot_be_created_is_an_error_never_loading_without_a_process(monkeypatch, where):
    """``Popen`` can fail for want of memory or file handles (ENOMEM, EMFILE), on a start or on the processor start
    after a GPU failure (Astra r4 C3, Opus r4 4, Neon r4 1): the status is an error with the reason."""
    import errno

    manager, launches, _probes = _launch(monkeypatch, exits=(where == "processor start"))

    def no_memory(cmd, **kwargs):
        raise OSError(errno.ENOMEM, "Cannot allocate memory")

    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": no_memory}))
    if where == "start":
        manager._proc = None
        with pytest.raises(RuntimeError, match="Cannot allocate memory"):
            manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=-1, n_ctx=80000)
    else:
        manager._stderr_buf = _GPU_LOG
        local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    status = manager.status_dict()
    assert status["status"] == "error" and "Cannot allocate memory" in status["error"] and manager._proc is None
    assert status["gpu"]["note"] == ("the GPU ran out of memory or failed to load it" if where != "start" else "")


def test_a_status_read_or_the_test_button_of_a_start_that_ended_starts_nothing(monkeypatch):
    """Status, Settings and Test read the manager on the gateway's event loop (Astra r5 A4, Opus r5 N3): a read that
    meets a start whose GPU start just failed records nothing and starts nothing; its health wait, in its own thread,
    records the end and starts the processor start."""
    manager, launches, _probes = _launch(monkeypatch, exits=True)
    manager._stderr_buf = _GPU_LOG
    assert manager.status_dict()["status"] == "loading" and not manager.is_running
    assert manager.settings_application({"LOCAL_MODEL_SOURCE": "/models/fixture.gguf"})["status"] == "loading"
    assert len(launches) == 1 and manager._proc is not None
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    assert len(launches) == 2 and manager.status_dict()["gpu"]["layers"] == 0


def test_stop_waits_for_the_server_off_the_event_loop(monkeypatch):
    """Stop is open while a model loads, and a loading server can take its whole grace to exit (10 s, then a kill and
    5 s): the gateway waits for it in a worker thread, never on its event loop (Carbon r5 C3, Opus r5 N3)."""
    import asyncio

    from ouroboros.gateway import models

    seen = []

    def stop():
        try:
            asyncio.get_running_loop()
            seen.append("event loop")
        except RuntimeError:
            seen.append("worker thread")

    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(stop_server=stop))
    answer = asyncio.run(models.api_local_model_stop(SimpleNamespace()))
    assert json.loads(answer.body) == {"status": "stopped"} and seen == ["worker thread"], seen


def test_the_server_listens_only_where_ouroboros_reaches_it_whatever_the_environment(monkeypatch):
    """llama-cpp-python 0.3.38 takes HOST and PORT over ``--port`` (``server/__main__.py``): a platform's PORT would
    move the server off the port Ouroboros sends to, HOST=0.0.0.0 would open its API to the network (Opus r5 N2).
    The child gets the loopback and the manager's port, never an inherited value in any letter case (Astra r6 A6);
    the rest of the environment reaches it."""
    for key, value in (("HOST", "0.0.0.0"), ("PORT", "9999"), ("port", "8001"), ("Host", "::"), ("PATH_HINT", "kept")):
        monkeypatch.setenv(key, value)
    _manager, [launch], _probes = _launch(monkeypatch)
    env = launch["env"]
    assert {key: value for key, value in env.items() if key.lower() in ("host", "port")} == {
        "HOST": "127.0.0.1", "PORT": "8123"} and env["PATH_HINT"] == "kept"


def test_the_readiness_limit_counts_the_loads_own_time_not_the_wall_clock(monkeypatch):
    """A computer that sleeps during the load wakes with its wall clock far ahead (Opus r5 N4): the limit counts the
    time the load had, so a server that answers then is ready, never stopped for a sleep."""
    from ouroboros import server_process

    manager, _launches, _probes = _launch(monkeypatch)
    wall = iter([0.0] + [10.0 ** 9] * 50)
    monkeypatch.setattr(local_model, "time", SimpleNamespace(**{**vars(time), "time": lambda: next(wall)}))
    monkeypatch.setattr(local_model, "terminate_process_tree", lambda child: None)
    monkeypatch.setattr(manager, "health_check", _ready_health())
    monkeypatch.setattr(server_process, "record_service_binding", lambda *args, **kwargs: None)
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=300)
    assert manager.status_dict()["status"] == "ready"
    manager._proc = None


def test_the_test_passes_only_when_chat_and_tool_calling_both_work(monkeypatch, tmp_path):
    """A chat that answers and a tool call that fails is no pass (Astra r5): Settings then says the test did not pass
    and shows why, as setup does, instead of «Chat and tool calling work»."""
    import sys

    from ouroboros import config, llm_attempt
    from ouroboros import model_concurrency as mc
    from ouroboros.utils import atomic_write_json

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("TOTAL_BUDGET", "10")
    monkeypatch.setattr(config, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(llm_attempt, "require_physical_dispatch_window", lambda: None)
    atomic_write_json(tmp_path / "settings.json", {})
    mc.reset_for_tests()

    class Completions:
        def create(self, **payload):
            if payload.get("tools"):
                raise ConnectionError("the server dropped the tool call")
            message = SimpleNamespace(content="hello", tool_calls=[])
            return SimpleNamespace(choices=[SimpleNamespace(message=message)],
                                   usage=SimpleNamespace(completion_tokens=1))

    client = SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **_kwargs: client))
    try:
        result = local_model.LocalModelManager().test_tool_calling()
    finally:
        mc.reset_for_tests()
    assert (result["chat_ok"], result["tool_call_ok"], result["success"]) == (True, False, False), result
    assert result["details"].startswith("Tool call test failed"), result


def test_a_new_start_shows_nothing_of_the_last_launchs_gpu_while_it_starts(monkeypatch):
    """Neon r4 advisory 2: a start resets the GPU facts of the launch before it, so a start whose runtime check fails
    keeps no earlier reason."""
    manager, _launches, _probes = _launch(monkeypatch, gpu=_answer("gpu_offload=0\n"))
    assert manager.status_dict()["gpu"]["note"] == "this runtime reports no GPU"
    manager._proc = None
    monkeypatch.setattr(local_model, "_run_runtime_probe",
                        lambda script=local_model.RUNTIME_PROBE: subprocess.CompletedProcess(["python"], 1, "", "x"))
    with pytest.raises(RuntimeError):
        manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=-1, n_ctx=80000)
    assert manager.status_dict()["gpu"] == {"layers": 0, "note": ""}


def test_the_log_is_kept_as_it_is_read_so_an_end_recorded_first_keeps_it(monkeypatch):
    """Astra r4 advisory 3: a ready server that crashes is recorded by the next status read, maybe before its pipe
    closes; what it already wrote is in that record."""
    from ouroboros import server_process

    manager, _launches, _probes = _launch(monkeypatch)
    proc = manager._proc
    read_end, write_end = os.pipe()
    proc.stderr = os.fdopen(read_end, "rb")
    drain = threading.Thread(target=local_model.LocalModelManager._drain_stderr, args=(manager, proc), daemon=True)
    drain.start()
    os.write(write_end, b"GGML_ASSERT: ggml-metal.m:1234: failed\n")
    deadline = time.monotonic() + 5
    while b"GGML_ASSERT" not in manager._stderr_buf and time.monotonic() < deadline:
        time.sleep(0.01)
    monkeypatch.setattr(manager, "health_check", _ready_health())  # ready as its health wait publishes it (r8)
    monkeypatch.setattr(server_process, "record_service_binding", lambda *args, **kwargs: None)
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    proc.poll, proc.returncode = (lambda: -6), -6
    status = manager.status_dict()
    os.close(write_end)
    drain.join(5)
    proc.stderr.close()
    assert status["error"] == "Server exited with code -6: GGML_ASSERT: ggml-metal.m:1234: failed", status


# --- r7: Astra r6 A2-A6, Carbon r6 C1 = Neon r6 N1, Neon r6 N2/N3, Opus r6 O1 ---

def _alive_until_signalled(manager, monkeypatch, during_stop=lambda: None):
    """The current stand-in lives until ``terminate_process_tree`` reaches it, which first runs ``during_stop``."""
    proc, alive = manager._proc, [True]

    def terminate(child):
        during_stop()
        alive[0] = False

    proc.poll, proc.returncode = (lambda: None if alive[0] else -15), -15
    proc.wait = lambda timeout=None: None if alive[0] else -15
    monkeypatch.setattr(local_model, "terminate_process_tree", terminate)
    monkeypatch.setattr(local_model, "kill_process_tree", lambda child: None)
    return proc


@pytest.mark.parametrize("layers, log, again", [(12, b"", False), (-1, _GPU_LOG, True)])
def test_a_server_that_ends_right_after_it_answers_is_recorded_never_left_loading(monkeypatch, layers, log, again):
    """Astra r6 A2: the server answers ``/v1/models`` and exits before the next ``poll()``. Its end is recorded like
    any start's end (an error, or the one processor start after a GPU failure), never a lasting loading."""
    manager, launches, _probes = _launch(monkeypatch, n_gpu_layers=layers)
    proc, exited = manager._proc, []
    proc.poll, proc.returncode = (lambda: 1 if exited else None), 1
    manager._stderr_buf = log

    def answer_then_exit():
        exited.append(True)
        return _ready_health()()

    monkeypatch.setattr(manager, "health_check", answer_then_exit)
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=5, proc=proc)
    status = manager.status_dict()
    if again:
        assert len(launches) == 2 and status["status"] == "loading" and manager._proc is not proc, status
    else:
        assert len(launches) == 1 and manager._proc is None, status
        assert (status["status"], status["error"]) == ("error", "Server process exited during startup (code 1)")


@pytest.mark.parametrize("layers, again", [(12, False), (-1, True)])
def test_a_server_that_ends_during_the_last_sleep_keeps_its_own_end_not_the_limit(monkeypatch, layers, again):
    """Neon r6 N2: the server dies with a GPU failure while the health wait sleeps for the last time before the
    limit. Its code, log and (for Auto) the one processor start stand; it is not reported as a readiness timeout."""
    manager, launches, _probes = _launch(monkeypatch, n_gpu_layers=layers)
    proc, exited, signalled = manager._proc, [], []
    proc.poll, proc.returncode = (lambda: 1 if exited else None), 1
    manager._stderr_buf = _GPU_LOG
    clock = iter([0.0, 0.0])
    fake_time = {**vars(time), "monotonic": lambda: next(clock, 301.0), "sleep": lambda seconds: exited.append(True)}
    monkeypatch.setattr(local_model, "time", SimpleNamespace(**fake_time))
    monkeypatch.setattr(local_model, "terminate_process_tree", signalled.append)
    monkeypatch.setattr(manager, "health_check", _not_listening)
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=300, proc=proc)
    status = manager.status_dict()
    assert not signalled and "did not become ready" not in str(status["error"]), status
    if again:
        assert len(launches) == 2 and status["status"] == "loading", status
    else:
        assert len(launches) == 1 and status["status"] == "error" and _full_start_exit(status["error"]), status


def test_a_processor_start_that_times_out_after_the_gpu_failed_offers_no_gpu_step(monkeypatch):
    """Carbon r6 C1 = Neon r6 N1: Auto failed on the GPU, the processor start never became ready within the limit.
    The error keeps the reason the processor was used and no «set Layers on the GPU to 0» beside it."""
    manager, launches, _probes = _launch(monkeypatch, exits=True)
    manager._stderr_buf = _GPU_LOG
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    assert len(launches) == 2 and manager.status_dict()["gpu"]["note"].endswith(local_model.SKIP_GPU_STEP)
    _alive_until_signalled(manager, monkeypatch)
    monkeypatch.setattr(manager, "health_check", _not_listening)
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=0)
    status = manager.status_dict()
    assert status["status"] == "error" and "did not become ready within 0 seconds" in status["error"], status
    assert status["gpu"] == {"layers": 0, "note": "the GPU ran out of memory or failed to load it"}, status


def test_a_config_file_launch_that_times_out_names_the_file_and_the_address_waited_on(monkeypatch, tmp_path):
    """Opus r6 O1: under ``CONFIG_FILE`` the file chooses the model and window, so the readiness error names it and the
    address Ouroboros waited on instead of advising a smaller model or window."""
    _clear_logits_settings(monkeypatch)
    path = tmp_path / "llama.json"
    path.write_text(json.dumps({"models": [{"model": "/models/other.gguf"}]}), encoding="utf-8")
    monkeypatch.setenv("CONFIG_FILE", str(path))
    manager, _launches, _probes = _launch(monkeypatch)
    _alive_until_signalled(manager, monkeypatch)
    monkeypatch.setattr(manager, "health_check", _not_listening)
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=0)
    error = manager.status_dict()["error"]
    assert str(path) in error and "127.0.0.1:8123" in error and "smaller model" not in error, error


@pytest.mark.parametrize("state", ["ready", "loading"])
def test_no_start_meets_a_stopped_server_while_it_still_lives(monkeypatch, state):
    """Astra r6 A3: Stop waits off the event loop, so a Start can arrive while the old server still exits. Until its
    exit is confirmed the manager stays busy: the status is not offline, Start is refused (409 from the gateway), the
    old server's end starts nothing on the processor and records no error, and its answer can confirm no new launch.
    Once it has exited the status is offline and the next Start is free."""
    import asyncio

    from ouroboros import server_process
    from ouroboros.gateway import models

    manager, launches, _probes = _launch(monkeypatch)
    monkeypatch.setattr(server_process, "record_service_binding", lambda *args, **kwargs: None)
    if state == "ready":
        monkeypatch.setattr(manager, "health_check", _ready_health())
        local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    manager._stderr_buf = _GPU_LOG
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    monkeypatch.setattr(manager, "check_runtime", lambda: False)  # a Start that got past the refusal ends at 412
    seen = []

    class Request:
        async def json(self):
            return {"source": "/models/fixture.gguf", "port": 8123}

    def during_stop():
        seen.append(manager.status_dict()["status"])
        seen.append(asyncio.run(models.api_local_model_start(Request())).status_code)
        try:
            manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=-1, n_ctx=80000)
        except RuntimeError as error:
            seen.append(str(error))

    proc = _alive_until_signalled(manager, monkeypatch, during_stop)
    original_end = manager._end

    def end_then_health_wait(child):  # the old start's health wait meets the exited server before the stop settles
        original_end(child)
        local_model.LocalModelManager._wait_for_healthy(manager, timeout=1, proc=proc)
        seen.append(manager.get_status())

    monkeypatch.setattr(manager, "_end", end_then_health_wait)
    manager.stop_server()
    assert seen == [state, 409, "Local model server is already running", state] and len(launches) == 1, seen
    status = manager.status_dict()
    assert (status["status"], status["error"], manager._proc) == ("offline", None, None), status
    manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=-1, n_ctx=80000)
    assert len(launches) == 2


@pytest.mark.parametrize("state", ["downloading", "loading"])
def test_a_second_start_while_one_downloads_or_loads_is_refused_before_its_download(monkeypatch, state):
    """Astra r6 A5, chosen fix: one launch at a time. A Start while another downloads or loads gets 409 before any
    runtime check or download, so the first launch's status stays its own."""
    import asyncio

    from ouroboros.gateway import models

    manager, calls = local_model.LocalModelManager(), []
    manager._status = state
    monkeypatch.setattr(manager, "check_runtime", lambda: calls.append("runtime") or True)
    monkeypatch.setattr(manager, "download_model", lambda *args, **kwargs: calls.append("download"))
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)

    class Request:
        async def json(self):
            return {"source": "unsloth/Qwen3.5-9B-GGUF", "filename": "Qwen3.5-9B-Q4_K_M.gguf"}

    answer = asyncio.run(models.api_local_model_start(Request()))
    assert answer.status_code == 409 and "already starting" in json.loads(answer.body)["error"]
    assert calls == [] and manager._status == state


def test_a_download_never_takes_the_status_of_a_launch_whose_server_lives(monkeypatch):
    """Astra r6 A5: a Start that passed the gateway before the first launch began loading reaches the download while
    the first server loads. It is refused without touching the status, and the first launch's GPU failure still gets
    its one processor start."""
    import sys

    manager, launches, _probes = _launch(monkeypatch)
    hub = SimpleNamespace(hf_hub_download=lambda **kwargs: "/cache/Qwen3.5-9B-Q4_K_M.gguf")  # no network
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(local_model.LocalModelManager, "_resolve_hf_path", staticmethod(lambda source, name: name))
    with pytest.raises(RuntimeError, match="already starting"):
        manager.download_model("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf")
    assert manager.status_dict()["status"] == "loading"
    manager._proc.poll, manager._proc.returncode, manager._stderr_buf = (lambda: 1), 1, _GPU_LOG
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    assert len(launches) == 2 and manager.status_dict()["status"] == "loading"


def test_a_config_file_without_a_port_listens_where_main_and_the_health_wait_look(monkeypatch, tmp_path):
    """Astra r6 A6: a ``CONFIG_FILE`` with ``host: 0.0.0.0`` and no port, an operator's ``HOST=127.0.0.1`` and
    ``PORT=8766``. llama-cpp-python 0.3.38 listens at ``os.getenv("HOST", file host)`` and
    ``int(os.getenv("PORT", file port))`` (8000 by default): the child's environment puts it on the loopback port Main
    (``local_dispatch_port``) and the health wait use, and an inherited ``PORT=9999``/``HOST=0.0.0.0`` does not move
    it."""
    _clear_logits_settings(monkeypatch)
    path = tmp_path / "llama.json"
    path.write_text(json.dumps({"host": "0.0.0.0", "models": [{"model": "/models/fixture.gguf"}]}), encoding="utf-8")
    config_file = json.loads(path.read_text(encoding="utf-8"))
    monkeypatch.setenv("CONFIG_FILE", str(path))
    monkeypatch.delenv("LOCAL_MODEL_PORT", raising=False)
    for inherited in ({"HOST": "127.0.0.1", "PORT": "8766"}, {"HOST": "0.0.0.0", "PORT": "9999"}):
        with monkeypatch.context() as patch:
            for key, value in inherited.items():
                patch.setenv(key, value)
            manager, [launch], _probes = _launch(patch, port=8766)
        env = launch["env"]
        listens = (env.get("HOST", config_file.get("host", "localhost")),
                   int(env.get("PORT", config_file.get("port", 8000))))
        assert listens == ("127.0.0.1", manager.port) == ("127.0.0.1", local_model.local_dispatch_port()), listens


def test_the_vendor_still_listens_at_host_and_port_from_the_environment():
    """The rule the launch environment relies on (``server_popen_kwargs``); recheck on a vendor upgrade."""
    import inspect

    main = pytest.importorskip("llama_cpp.server.__main__")
    source = inspect.getsource(main)
    assert 'os.getenv("HOST", server_settings.host)' in source and 'os.getenv("PORT", server_settings.port)' in source


def test_status_and_settings_reads_do_not_wait_for_a_starts_probes():
    """Neon r6 N3: the start holds the manager lock through its GPU probe (up to 15 s). A status or Settings read
    while it loads answers at once; a ready server's answer still reads its applied settings under the lock
    (``test_an_auto_start_whose_gpu_start_ends_starts_once_on_the_processor_and_says_why``)."""
    manager, answers = local_model.LocalModelManager(), []
    manager._status = "loading"
    reader = threading.Thread(target=lambda: answers.append(
        manager.settings_application({"LOCAL_MODEL_SOURCE": "/models/fixture.gguf"})), daemon=True)
    with manager._lock:  # the start, in its GPU probe
        reader.start()
        reader.join(2)
        read_while_held = list(answers)
    reader.join(5)
    assert read_while_held and read_while_held[0]["status"] == "loading", answers


# --- r8: Astra r7 A5 and A4, and its Stop advisory ---

class _Body:
    def __init__(self, body):
        self.payload = body

    async def json(self):
        return self.payload

    async def body(self):
        return json.dumps(self.payload).encode()


_REPO_START = {"source": "unsloth/Qwen3.5-9B-GGUF", "filename": "Qwen3.5-9B-Q4_K_M.gguf"}


def _a_launch_that_lists_slowly(monkeypatch):
    """A real manager whose Hugging Face file list waits until ``listed`` is set (``listing`` says it began), with no
    network, a recording ``Popen`` and a GPU the probe reports; Start and autostart reach this manager."""
    import sys

    listing, listed, launches = threading.Event(), threading.Event(), []

    def list_repo_files(source):  # the launch waits here, before its status says downloading
        listing.set()
        listed.wait(10)
        return [_REPO_START["filename"]]

    def popen(cmd, **kwargs):
        launches.append({"cmd": list(cmd), "env": dict(kwargs["env"])})
        return _StandIn(poll=lambda: None, returncode=None, stderr=None, pid=None, wait=lambda timeout=None: None)

    hub = SimpleNamespace(list_repo_files=list_repo_files, hf_hub_download=lambda **kwargs: "/cache/model.gguf")
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "tqdm.auto", SimpleNamespace(tqdm=object))
    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": popen}))
    monkeypatch.setattr(local_model, "_run_runtime_probe", lambda script=local_model.RUNTIME_PROBE: _answer()())
    manager = local_model.LocalModelManager()
    for name in ("_drain_stderr", "_wait_for_healthy"):
        monkeypatch.setattr(manager, name, lambda *args, **kwargs: None)
    monkeypatch.setattr(manager, "check_runtime", lambda: True)
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    return manager, launches, listing, listed


@pytest.mark.parametrize("first", ["start", "autostart"])
def test_a_start_while_another_lists_its_files_gets_409_and_the_first_keeps_its_one_processor_start(
        monkeypatch, tmp_path, first):
    """Astra r7 A5: the first launch (a Start from Settings, or boot's autostart) waits for Hugging Face's file list
    while its status still says offline. A second Start then gets 409 and launches nothing; the first launch's Metal
    failure starts it once on the processor."""
    import asyncio

    from ouroboros.gateway import models
    from ouroboros.local_model_autostart import auto_start_local_model

    manager, launches, listing, listed = _a_launch_that_lists_slowly(monkeypatch)
    answers = []
    launcher = threading.Thread(daemon=True, target=(
        (lambda: answers.append(asyncio.run(models.api_local_model_start(_Body(_REPO_START))))) if first == "start"
        else (lambda: auto_start_local_model({"LOCAL_MODEL_SOURCE": _REPO_START["source"],
                                              "LOCAL_MODEL_FILENAME": _REPO_START["filename"]}))))
    launcher.start()
    try:
        assert listing.wait(10) and manager.status_dict()["status"] == "offline"
        model = tmp_path / "other.stub"  # a file that is there; never read
        model.write_bytes(b"")
        second = asyncio.run(models.api_local_model_start(_Body({"source": str(model)})))
        assert second.status_code == 409 and "already starting" in json.loads(second.body)["error"], second.body
        assert launches == []
    finally:
        listed.set()
        launcher.join(10)
    assert not launcher.is_alive() and [_served(launch) for launch in launches] == ["-1"]
    assert [answer.status_code for answer in answers] == ([200] if first == "start" else [])
    proc = manager._proc
    proc.poll, proc.returncode, manager._stderr_buf = (lambda: 1), 1, _GPU_LOG
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1, proc=proc)
    status = manager.status_dict()
    assert [_served(launch) for launch in launches] == ["-1", "0"] and status["status"] == "loading", status
    assert manager.claim_launch() is False  # the processor start loads: still one launch
    manager._proc = None


def test_a_start_whose_request_goes_away_keeps_its_launch_and_its_claim_to_the_end(monkeypatch, tmp_path):
    """Astra r5 C4 with r7 A5: the request of the first Start goes away (its handler is cancelled) while its launch
    lists the files. The launch still downloads and starts, and it holds the one launch until then: a second Start
    meanwhile gets 409, and once the first has started nothing of its claim is left."""
    import asyncio

    from ouroboros.gateway import models

    manager, launches, listing, listed = _a_launch_that_lists_slowly(monkeypatch)
    model = tmp_path / "other.stub"  # a file that is there; never read
    model.write_bytes(b"")

    async def two_starts():
        first = asyncio.create_task(models.api_local_model_start(_Body(_REPO_START)))
        try:
            assert await asyncio.to_thread(listing.wait, 10)
            first.cancel()  # its request went away while its launch lists the files
            second = await models.api_local_model_start(_Body({"source": str(model)}))
        finally:
            listed.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        return second

    second = asyncio.run(two_starts())
    assert second.status_code == 409 and "already starting" in json.loads(second.body)["error"], second.body
    assert [_served(launch) for launch in launches] == ["-1"] and manager.status_dict()["status"] == "loading"
    assert not manager._launch_claim.locked()
    manager._proc = None


def test_the_processor_start_belongs_to_the_launch_whatever_the_status_says(monkeypatch):
    """Astra r7 A5: the right to the one processor start is the launch's own, never the status's. While the status
    says something else (another launch's download wrote it), a status read records nothing of the starting server,
    and its health wait still starts it once on the processor."""
    manager, launches, _probes = _launch(monkeypatch, exits=True)
    manager._stderr_buf, manager._status = _GPU_LOG, "downloading"
    assert manager.status_dict()["status"] == "downloading" and manager._proc is not None
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    assert [_served(launch) for launch in launches] == ["-1", "0"], launches


_RECOVERED_GPU_LOG = (b"ggml_metal_buffer_init: error: failed to allocate buffer, size = 9000.00 MiB\n"
                      b"load_tensors: failed to allocate the layer input device buffer, using host copies\n"
                      b"ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size 9437184000\n")


@pytest.mark.parametrize("log, again", [
    (_RECOVERED_GPU_LOG, False),  # Astra r7 A4's probe: the engine went on after the Metal failure
    (b"ggml_backend_metal_buffer_type_alloc_buffer: error: failed to allocate buffer, size = 2048.00 MiB\n"
     b"llama_init_from_model: compute buffer allocation failed, retrying without pipeline parallelism\n"
     b"ggml_backend_cpu_buffer_type_alloc_buffer: failed to allocate buffer of size 2147483648\n", False),
    (_GPU_LOG, True),  # a fatal Metal failure: nothing after it says the engine went on
    (b"load_tensors: failed to allocate the layer input device buffer, using host copies\n"
     b"ggml_backend_metal_buffer_type_alloc_buffer: error: failed to allocate buffer, size = 2048.00 MiB\n"
     b"llama_init_from_model: failed to allocate compute pp buffers\n", True),  # it failed again after going on
], ids=["metal-then-host-copies", "metal-then-retrying-without-pipeline", "fatal-metal", "metal-after-going-on"])
def test_a_gpu_failure_the_engine_went_on_from_starts_nothing_on_the_processor(monkeypatch, log, again):
    """Astra r7 A4: a GPU failure followed by a line saying the engine went on without it (llama-cpp-python 0.3.38's
    "using host copies", "retrying without pipeline parallelism") did not end the start. Its end is one attempt with
    the processor's own error and no GPU words; a fatal GPU failure, with no such line after it, gets exactly one
    processor start."""
    manager, launches, _probes = _launch(monkeypatch, exits=True)
    manager._stderr_buf = log
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    status = manager.status_dict()
    if again:
        assert [_served(launch) for launch in launches] == ["-1", "0"] and status["status"] == "loading", status
        local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)  # the processor start ends too
        assert len(launches) == 2 and manager.status_dict()["status"] == "error"
    else:
        assert len(launches) == 1 and status["status"] == "error" and status["gpu"]["note"] == "", status
        assert log.decode().strip().splitlines()[-1] in status["error"] and "Layers on the GPU" not in status["error"]


@pytest.mark.parametrize("folder", ["Host Copy", "falling back", "copied through RAM"])
def test_the_engines_words_in_a_model_path_leave_a_fatal_gpu_failure_its_processor_start(monkeypatch, folder):
    """Astra r8 A4: the final error names the model's path. A folder named like the engine's words for going on is no
    engine line: the fatal Metal failure before it still gets its one processor start."""
    manager, launches, _probes = _launch(monkeypatch, exits=True)
    manager._stderr_buf = (b"ggml_metal_buffer_init: error: failed to allocate buffer, size = 9000.00 MiB\n"
                           + f"ValueError: Failed to load model from file: /models/{folder}/fixture.gguf\n".encode())
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    assert [_served(launch) for launch in launches] == ["-1", "0"] and manager.status_dict()["status"] == "loading"


def test_a_start_whose_launch_never_reached_a_thread_frees_its_claim_and_launches_nothing_later(monkeypatch):
    """Astra r8 A5: the pool cannot start a thread for a Start's launch, so the launch stays queued in the pool. Start
    answers the error, the next Start may claim the launch, and when other work later starts the pool's thread, the
    queued launch of the refused Start launches nothing."""
    import asyncio

    from ouroboros.gateway import models

    manager, launches, _listing, listed = _a_launch_that_lists_slowly(monkeypatch)
    listed.set()  # the file list answers at once
    start, refused = threading.Thread.start, []

    def no_new_thread(thread):  # the first worker thread of the loop's pool cannot start, once
        if thread.name.startswith("asyncio") and not refused:
            refused.append(thread.name)
            raise RuntimeError("can't start new thread")
        return start(thread)

    monkeypatch.setattr(threading.Thread, "start", no_new_thread)

    async def a_start_then_other_work():
        answer = await models.api_local_model_start(_Body(_REPO_START))
        claimed = manager.claim_launch()
        if claimed:
            manager.release_launch()
        await asyncio.to_thread(lambda: None)  # starts the pool's thread: the queued launch runs first
        return answer, claimed

    answer, claimed = asyncio.run(a_start_then_other_work())
    assert refused and answer.status_code == 500 and "can't start new thread" in json.loads(answer.body)["error"]
    assert claimed and launches == [] and manager.status_dict()["status"] == "offline"
    assert not manager._launch_claim.locked()


def test_a_stop_whose_server_outlives_its_kill_answers_an_error_and_no_late_readiness_publishes_it(monkeypatch):
    """Astra r7 advisory: the server outlives both waits of a Stop. Stop answers an error, never stopped, and the
    status says it; a readiness answer that arrives afterwards publishes nothing (no ready, no service binding, no
    confirmed window). Once the server has exited, Stop again answers stopped."""
    import asyncio

    from ouroboros import server_process
    from ouroboros.gateway import models

    manager, _launches, _probes = _launch(monkeypatch)
    proc, bindings = manager._proc, []

    def outlives(timeout=None):
        raise subprocess.TimeoutExpired("server", timeout)

    proc.poll, proc.wait = (lambda: None), outlives
    monkeypatch.setattr(local_model, "terminate_process_tree", lambda child: None)
    monkeypatch.setattr(local_model, "kill_process_tree", lambda child: None)
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    answer = asyncio.run(models.api_local_model_stop(SimpleNamespace()))
    assert answer.status_code == 500 and "did not stop when it was killed" in json.loads(answer.body)["error"]
    assert manager.status_dict()["status"] == "error" and manager._proc is proc
    monkeypatch.setattr(manager, "health_check", _ready_health())
    monkeypatch.setattr(server_process, "record_service_binding", lambda *args, **kwargs: bindings.append(args))
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1, proc=proc)
    status = _status_answer(monkeypatch, manager)  # what both screens read: Stop stays theirs to press again
    assert (status["status"], status["stoppable"]) == ("error", True) and "did not stop" in status["error"]
    assert bindings == [] and not manager.serving_context_evidence()["confirmed"]
    proc.poll, proc.wait = (lambda: -9), (lambda timeout=None: -9)
    assert _status_answer(monkeypatch, manager)["stoppable"], "its end is the second Stop's to record"
    answer = asyncio.run(models.api_local_model_stop(SimpleNamespace()))
    assert json.loads(answer.body) == {"status": "stopped"}
    assert {key: manager.status_dict()[key] for key in ("status", "stoppable")} == {"status": "offline", "stoppable": False}


# --- a model file the installed loader read and refused ---

_PARITY = json.loads((pathlib.Path(__file__).resolve().parents[1] / "web" / "tests" / "fixtures"
                       / "local_model_refusal_parity.json").read_text(encoding="utf-8"))
_REFUSALS = _PARITY["cases"]
_SAID = "llama_model_load: error loading model: "
_REFUSED_LOG = "\n".join(_REFUSALS[0]["log"]).encode()


def _status_answer(monkeypatch, manager, *, managed=False):
    """``GET /api/local-model/status`` of this manager, on a deployment its administrator manages when ``managed``
    (tests/test_deployment_policy_body.py reads that from the real policy)."""
    import asyncio

    from ouroboros import local_model_launch
    from ouroboros.gateway import models

    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    monkeypatch.setattr(local_model_launch, "runtime_install_offer", lambda: "managed" if managed else "offered")
    monkeypatch.setattr(models, "load_settings", lambda: {})
    return json.loads(asyncio.run(models.api_local_model_status(SimpleNamespace())).body)


@pytest.mark.parametrize("case", _REFUSALS, ids=lambda case: case["name"])
def test_what_the_loader_could_not_read_reaches_the_status_from_the_ended_servers_own_stderr(monkeypatch, case):
    """The stand-in server leaves the vendor's log on a real pipe; the real drain and health wait record the end and the
    gateway answers exactly what the page's own test is given. An Auto start: a file the loader could not read is no GPU
    failure, so nothing starts on the processor. The end of a whole log does not hold the loader's words; the error
    says them before it."""
    log = "\n".join(case["log"]).encode()
    manager, gate, settled, stderr = _crashed_start(monkeypatch, log=log, n_gpu_layers=-1)
    try:
        assert _status_answer(monkeypatch, manager)["status"] == "loading"
    finally:
        gate.set()
        assert settled.wait(5)
        manager._stderr_thread.join(5)
        stderr.close()
    manager._runtime_status = "ok"  # as the launch's runtime check left it
    answer = _status_answer(monkeypatch, manager, managed=case["managed"])
    assert {key: answer[key] for key in case["answer"]} == case["answer"]
    assert answer["gpu"] == {"layers": -1, "note": ""} and manager._proc is None
    if len(log) > 2000:
        assert _SAID not in log.decode().strip()[-500:] and "(missing tensor 'blk.64.ssm_conv1d.weight')" in answer["error"]


@pytest.mark.parametrize("said, words", [
    ("missing tensor 'blk.64.ssm_conv1d.weight'", "missing tensor 'blk.64.ssm_conv1d.weight'"),
    ("error loading model architecture: unknown model architecture: 'fixture'", "unknown model architecture: 'fixture'"),
    ("unknown model architecture: 'fixture'", "unknown model architecture: 'fixture'"),
    ("unsupported model architecture: 'fixture'", "unsupported model architecture: 'fixture'"),
    ("error loading model vocabulary: unknown pre-tokenizer type: 'fixture'", "unknown pre-tokenizer type: 'fixture'"),
    ("error loading model vocabulary: unknown tokenizer: 'fixture'", "unknown tokenizer: 'fixture'"),
    ("check_tensor_dims: tensor 'token_embd.weight' has wrong shape; expected 32, 16, got 16, 16",
     "check_tensor_dims: tensor 'token_embd.weight' has wrong shape; expected 32, 16, got 16, 16"),
    ("done_getting_tensors: wrong number of tensors; expected 13, got 12",
     "done_getting_tensors: wrong number of tensors; expected 13, got 12"),
    # Not the file's contents: what is no GGUF, is cut off, lacks a key, or did not fit.
    ("llama_model_loader: failed to load model from /models/missing tensor 'a'/unknown model architecture: 'b'.gguf", ""),
    ("tensor 'token_embd.weight' data is not within the file bounds, model is corrupted or incomplete", ""),
    ("error loading model hyperparameters: key not found in model: llama.context_length", ""),
    ("error loading model vocabulary: cannot find tokenizer merges in model file", ""),
    ("unable to allocate MTL0 buffer", ""),
    ("CLIP cannot be used as main model, use it with --mmproj instead", ""),
])
def test_the_loaders_last_word_says_what_it_could_not_read_in_a_file_and_nothing_else_does(said, words):
    """llama.cpp's words for a file (run on llama-cpp-python 0.3.19, the unwrapped architecture from 0.3.38's source), on
    its own line. The same words in a path or another program's line are not it."""
    from ouroboros.local_model_launch import loader_refusal

    rest = "llama_model_load_from_file_impl: failed to load model\nValueError: Failed to load model from file: /m.gguf\n"
    assert loader_refusal(f"load_tensors: loading\n{_SAID}{said}\n{rest}") == words
    assert loader_refusal(f"ValueError: Failed to load model from file: /models/{_SAID}{said}\n") == ""
    assert loader_refusal(f"fixture: {_SAID}{said}\n{rest}") == ""


def test_the_loaders_last_line_decides_whatever_its_line_ends():
    """Of two loads, the later loader line decides, and Windows line ends change nothing (a line split across reads is
    ``test_the_drain_keeps_only_the_start_of_the_loaders_last_complete_line``)."""
    from ouroboros.local_model_launch import loader_refusal

    said = "missing tensor 'blk.64.ssm_conv1d.weight'"
    rest = "llama_model_load_from_file_impl: failed to load model\r\nValueError: Failed to load model from file: /m.gguf\r\n"
    assert loader_refusal(f"load_tensors: loading\r\n{_SAID}{said}\r\n{rest}") == said
    buffer = f"{_SAID}unable to allocate CPU buffer\n"
    assert loader_refusal(f"{_SAID}{said}\n{rest}{buffer}") == ""
    assert loader_refusal(f"{buffer}{rest}{_SAID}{said}\n") == said


@pytest.mark.parametrize("before, after, refused", [
    ("missing tensor 'blk.64.ssm_conv1d.weight'", "", True),
    ("missing tensor 'blk.64.ssm_conv1d.weight'", "unable to allocate CPU buffer", False),
    ("tensor 'token_embd.weight' data is not within the file bounds, model is corrupted or incomplete", "", False),
])
def test_the_loaders_line_decides_when_a_long_traceback_pushed_it_out_of_the_kept_tail(monkeypatch, before, after, refused):
    """On the shipped Python 3.12 the vendor's traceback runs past the 4 KiB tail the error shows: the drain keeps the
    loader's last line as it reads the real pipe, the tail stays as it was, and a later loader line of another reason
    (a buffer it could not allocate) still decides."""
    site = "/Applications/Ouroboros.app/Contents/Resources/python-standalone/lib/python3.12/site-packages/llama_cpp"
    frames = "".join(f'  File "{site}/frame_{i}.py", line {i}, in load\n    model = load(path)\n' for i in range(40))
    later = f"{_SAID}{after}\n" if after else ""
    log = (f"{_SAID}{before}\nTraceback (most recent call last):\n{frames}{later}"
           "ValueError: Failed to load model from file: /models/fixture.gguf\n").encode()
    manager, gate, settled, stderr = _crashed_start(monkeypatch, log=log, n_gpu_layers=-1)
    manager._stderr_thread.join(5)  # the whole log read while the server is still the manager's
    gate.set()
    assert settled.wait(5)
    stderr.close()
    manager._runtime_status = "ok"
    assert len(log) > 5000 and len(manager._stderr_buf) == 4096 and b"missing tensor" not in manager._stderr_buf
    answer = _status_answer(monkeypatch, manager)
    assert answer["runtime_status"] == ("model_refused" if refused else "ok")
    assert (after or before) in answer["error"] and (after or before) in answer["error_summary"]
    assert "frame_" not in answer["error_summary"] and "frame_" in answer["error"]


@pytest.mark.parametrize("reader", ["this GGUF file is version N but this software only supports up to version M",
                                     "tensor … has invalid ggml type N. should be in [0, M)"])
def test_gguf_reader_diagnostic_survives_generic_loader_error_without_offering_update(reader):
    from ouroboros.local_model_launch import exit_words, loader_line, loader_refusal

    generic = _SAID + "llama_model_loader: failed to load model from /models/fixture.gguf"
    _, kept = loader_line(b"", f"gguf_init_from_file_impl: {reader}\n{generic}\n".encode(), b"")
    said = kept.decode()
    error, summary = exit_words(1, "ValueError: Failed to load model from file", 0, starting=True, said=said)
    assert reader in error and reader in summary and "ValueError" not in summary
    assert not loader_refusal("", said)


def test_the_drain_keeps_only_the_start_of_the_loaders_last_complete_line():
    """A line split across reads counts once complete; an endless line costs at most its first kilobyte."""
    from ouroboros.local_model_launch import loader_line

    pending, kept = loader_line(b"", f"load_tensors: x\n{_SAID}missing ten".encode(), b"")
    assert kept == b""
    pending, kept = loader_line(pending, b"sor 'a'\r\nnext", kept)
    assert (pending, kept) == (b"next", f"{_SAID}missing tensor 'a'\r".encode())
    pending, kept = loader_line(b"", f"{_SAID}{'x' * 5000}".encode(), kept)
    assert len(pending) == 1024 and kept == f"{_SAID}missing tensor 'a'\r".encode()
    pending, kept = loader_line(pending, b"y" * 5000 + b"\n", kept)
    assert pending == b"" and kept == f"{_SAID}{'x' * (1024 - len(_SAID))}".encode()


def _refused(monkeypatch, **launch):
    """A launch whose server ended on a file its loader could not read, recorded by its health wait."""
    manager, launches, _probes = _launch(monkeypatch, exits=True, **launch)
    manager._runtime_status, manager._stderr_buf = "ok", _REFUSED_LOG
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    assert manager.status_dict()["runtime_status"] == "model_refused"
    return manager, launches


def test_only_the_launch_that_ended_on_the_file_says_it(monkeypatch):
    """A GPU failure starts an Auto launch once on the processor and says nothing of the file; the processor start's own
    end decides. A server that was ready, however its log ends, was read: its end says nothing of the file."""
    from ouroboros import server_process

    manager, launches, _probes = _launch(monkeypatch, exits=True)
    manager._runtime_status, manager._stderr_buf = "ok", _GPU_LOG
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    status = manager.status_dict()
    assert (status["status"], status["runtime_status"]) == ("loading", "ok")
    assert [_served(launch) for launch in launches] == ["-1", "0"]
    manager._stderr_buf = _REFUSED_LOG
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    status = manager.status_dict()
    assert (status["status"], status["runtime_status"]) == ("error", "model_refused") and len(launches) == 2
    assert status["gpu"] == {"layers": 0, "note": "the GPU ran out of memory or failed to load it"}
    assert "could not read this file (missing tensor 'blk.64.ssm_conv1d.weight')" in status["error"]

    manager, launches = _refused(monkeypatch)
    assert [_served(launch) for launch in launches] == ["-1"], "no GPU failure: no processor start"
    manager, _launches, _probes = _launch(monkeypatch)
    manager._runtime_status = "ok"
    monkeypatch.setattr(manager, "health_check", _ready_health())
    monkeypatch.setattr(server_process, "record_service_binding", lambda *args, **kwargs: None)
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    manager._proc.poll, manager._proc.returncode, manager._stderr_buf = (lambda: 1), 1, _REFUSED_LOG
    status = manager.status_dict()
    assert (status["status"], status["runtime_status"]) == ("error", "ok") and "could not read" not in status["error"]


@pytest.mark.parametrize("log", [_GPU_LOG, b"", f"{_SAID}unable to allocate CPU buffer\n".encode()])
def test_the_next_launch_ends_the_refusal_whatever_its_own_end_is(monkeypatch, log):
    """A start that loads, is ready or ends in another error says nothing of the last one's file; nor does a Stop."""
    manager, _launches = _refused(monkeypatch, n_gpu_layers=12)
    assert manager.check_runtime() and manager.status_dict()["runtime_status"] == "ok", "a Start checks the runtime first"
    manager, _launches = _refused(monkeypatch, n_gpu_layers=12)
    manager.start_server("/models/other.gguf", port=8123, n_gpu_layers=12, n_ctx=80000)
    assert (manager.status_dict()["status"], manager.status_dict()["runtime_status"]) == ("loading", "ok")
    manager._stderr_buf = log
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    status = manager.status_dict()
    assert (status["status"], status["runtime_status"]) == ("error", "ok"), status
    manager, _launches = _refused(monkeypatch, n_gpu_layers=12)
    manager.stop_server()
    assert (manager.status_dict()["status"], manager.status_dict()["runtime_status"]) == ("offline", "ok")


def test_a_server_that_could_not_be_created_shows_its_own_error_without_the_last_refusal(monkeypatch):
    manager, _launches = _refused(monkeypatch)

    def no_process(*args, **kwargs):
        raise OSError("fixture: no process")

    monkeypatch.setattr(local_model.subprocess, "Popen", no_process)
    with pytest.raises(RuntimeError, match="fixture: no process"):
        manager.start_server("/models/other.gguf", port=8123, n_ctx=80000)
    status = manager.status_dict()
    assert (status["status"], status["runtime_status"]) == ("error", "ok") and "fixture: no process" in status["error"]


def test_a_start_that_fails_before_its_server_shows_its_own_error_without_the_last_refusal(monkeypatch):
    """The real Start: a missing file, a filename a repository needs, a failed download and a runtime that no longer
    imports each end the offer, in its answer and in the status every later read gives. ``/models/gone.gguf`` is a
    local path on every platform, as a Windows drive or UNC path is
    (``test_a_windows_drive_or_unc_path_is_a_missing_file_never_a_repository``)."""
    import asyncio
    import sys

    from ouroboros.gateway import models

    def no_download(**kwargs):
        raise RuntimeError("connection reset")

    hub = SimpleNamespace(list_repo_files=lambda source: [_REPO_START["filename"]], hf_hub_download=no_download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "tqdm.auto", SimpleNamespace(tqdm=object))
    for body, code, error, shown, runtime in (
            ({"source": "/models/gone.gguf"}, 500, "not found", "Local model file not found: /models/gone.gguf", "ok"),
            ({"source": _REPO_START["source"]}, 500, "filename is required", "filename is required", "ok"),
            (_REPO_START, 500, "connection reset", "Download failed: connection reset", "ok"),
            (_REPO_START, 412, "runtime_missing", "The local runtime is not installed.", "missing")):
        with monkeypatch.context() as patch:
            manager, launches = _refused(patch)
            patch.setattr(local_model, "get_manager", lambda: manager)
            if code == 412:
                patch.setattr(local_model, "_run_runtime_probe", lambda script="": _ABSENT)
            answer = asyncio.run(models.api_local_model_start(_Body(body)))
            assert answer.status_code == code and error in json.loads(answer.body)["error"], answer.body
            status = _status_answer(patch, manager)
            assert (status["status"], status["runtime_status"], len(launches)) == ("error", runtime, 1), status
            assert status["error"].startswith(shown) and "could not read" not in status["error"], status["error"]


@pytest.mark.parametrize("pip, imports, runtime", [(1, True, "install_error"), (0, True, "install_ok"),
                                                   (0, False, "install_error")])
def test_an_install_says_its_own_state_and_starts_nothing(monkeypatch, pip, imports, runtime):
    """The update is the same upgrading install: while pip runs, after it fails and after it ends, the status says the
    install's own state in place of the refusal, none of that start's error (the page is given this answer,
    ``after_refusal``), and the manager starts nothing; the next launch asks the loader."""
    manager, launches = _refused(monkeypatch)
    during = []

    def pip_process(cmd, **kwargs):
        during.append((cmd[1:4], "--upgrade" in cmd, manager.status_dict()["runtime_status"]))
        return _StandIn(poll=lambda: pip, returncode=pip, stdout=None, pid=None, wait=lambda timeout=None: pip)

    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": pip_process}))
    monkeypatch.setattr(local_model, "_run_runtime_probe", lambda script="": _answer("", 0 if imports else 1)())
    monkeypatch.setattr(local_model_launch, "installed_runtime_version", lambda: "0.3.19")  # the one that refused it
    manager.install_runtime()
    deadline = time.monotonic() + 10
    while manager._runtime_status != runtime and time.monotonic() < deadline:
        time.sleep(0.01)
    assert during == [(["-m", "pip", "install"], True, "installing")]
    status = _status_answer(monkeypatch, manager)
    shown = _PARITY["after_refusal"][runtime]
    assert {key: status.get(key) for key in shown} == shown and "error_summary" not in status and len(launches) == 1


def test_both_install_forms_refuse_an_active_model_before_pip(monkeypatch):
    import asyncio
    from ouroboros.gateway import models

    manager = local_model.LocalModelManager()
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    monkeypatch.setattr("ouroboros.deployment_policy.body_replacement_refusal", lambda: "")
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=lambda **kw: pytest.fail("installer started")))
    for manager._status in ("downloading", "loading", "ready"):
        for body in ({}, {"start_after_install": _REPO_START}):
            answer = asyncio.run(models.api_local_model_install_runtime(_Body(body)))
            assert answer.status_code == 409 and not manager._launch_claim.locked()


@pytest.mark.parametrize("outcome", ["refused again", "first install refused", "installer failed", "import failed",
                                     "stop at import", "stop during fetch", "stop after spawn", "install only"])
def test_install_owns_one_optional_start_until_stopped(monkeypatch, outcome):
    """Drive the real routes, installer and server launch with controlled completion and inert processes.
    No client remains connected to trigger the handover."""
    import asyncio
    from ouroboros import deployment_policy
    from ouroboros.gateway import models

    manager, launches = _refused(monkeypatch)
    commands = []
    model_popen = local_model.subprocess.Popen
    fields = {**_REPO_START, "n_gpu_layers": 7, "n_ctx": 8192, "port": 8772, "chat_format": "chatml"}
    monkeypatch.setattr(deployment_policy, "body_replacement_refusal", lambda: "")
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    # An installed runtime makes the install its update to the newest release; none makes it the first install.
    monkeypatch.setattr(local_model_launch, "installed_runtime_version",
                        lambda: "" if outcome == "first install refused" else "0.3.19")

    def post(body):
        return asyncio.run(models.api_local_model_install_runtime(_Body(body)))

    def stop():
        answer = asyncio.run(models.api_local_model_stop(_Body({})))
        assert json.loads(answer.body) == {"status": "stopped"}

    # Defer just the installer thread. Its target runs to completion after both POSTs have returned.
    def thread(**kw):
        if kw["name"] == "llama-install":
            return SimpleNamespace(start=lambda: commands.append(kw["target"]))
        return threading.Thread(**kw)

    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=thread))

    def popen(cmd, **kw):
        if cmd[1:3] != ["-m", "pip"]:
            return model_popen(cmd, **kw)
        rc = int(outcome == "installer failed")
        return _StandIn(pid=None, stdout=None, returncode=rc, wait=lambda: rc)

    monkeypatch.setattr(local_model.subprocess, "Popen", popen)

    def probe(script=local_model.RUNTIME_PROBE):
        if outcome == "stop at import" and manager._runtime_status == "installing":
            stop()
        return _answer("", int(outcome == "import failed"))()

    monkeypatch.setattr(local_model, "_run_runtime_probe", probe)

    # Stop from inside the first transfer. The hub is a stub and the paths are labels only.
    import sys
    fetched = []

    def fetch(**options):
        fetched.append(options["filename"])
        if outcome == "stop during fetch":
            stop()
            assert manager.get_status() == "stopping" and manager.status_dict()["pending_start"] is None
            assert not manager.claim_launch()
        return "/cache/selected.gguf"

    if outcome == "stop during fetch":
        fields["filename"] = "test-00001-of-00003.gguf"
    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=fetch))
    monkeypatch.setitem(sys.modules, "tqdm.auto", SimpleNamespace(tqdm=object))
    monkeypatch.setattr(manager, "_resolve_hf_path", lambda source, filename: filename)
    assert manager.claim_launch()
    assert post({"start_after_install": fields}).status_code == 409
    manager.release_launch()
    first = None if outcome == "install only" else fields
    assert json.loads(post({"start_after_install": first or {"source": " "}}).body) == {"status": "installing"}
    assert json.loads(post({"start_after_install": {**fields, "source": "another"}}).body) == {"status": "already_installing"}
    assert _status_answer(monkeypatch, manager)["pending_start"] == first
    assert not manager.claim_launch() and len(commands) == 1
    commands.pop()()
    if outcome in ("refused again", "first install refused", "stop after spawn"):
        assert len(launches) == 2
        assert launches[-1]["cmd"][3:] == ["--model", "/cache/selected.gguf", "--port", "8772", "--n_gpu_layers", "7",
                                           "--chat_format", "chatml", "--n_ctx", "8192"]
        if outcome == "stop after spawn":
            ended = []
            proc = manager._proc
            proc.returncode = None
            proc.poll = lambda: proc.returncode

            def end(child):
                ended.append(child)
                child.returncode = 0
            monkeypatch.setattr(manager, "_end", end)
            stop()
            assert ended == [proc]
        else:
            manager._stderr_buf = b"llama_model_load: error loading model: unknown model architecture: 'new'\n"
            manager._record_process_exit(manager._proc)
    last = _status_answer(monkeypatch, manager)
    assert last["pending_start"] is None
    if outcome == "stop during fetch":
        assert fetched == [fields["filename"]]
    if outcome.startswith("stop"):
        assert (last["status"], last["error"]) == ("offline", None)
    elif outcome == "refused again":  # the newest release could not read it either: no update is left to try
        assert last["runtime_status"] == "model_refused_after_update" and "'new'" in last["error"]
    elif outcome == "first install refused":  # the verified version could not read it: the update is offered
        assert last["runtime_status"] == "model_refused" and "'new'" in last["error"]
        assert (last["started_after_install"], last["runtime_install"]) == (True, "offered")
    else:
        assert last["runtime_status"] == ("install_ok" if first is None else "install_error")
    assert len(launches) == (2 if outcome in ("refused again", "first install refused", "stop after spawn") else 1)
    assert manager.claim_launch()
    manager.release_launch()


@pytest.mark.parametrize("taken", ["before the probe", "while the probe runs"])
def test_a_runtime_probe_never_writes_over_an_installs_end(monkeypatch, taken):
    """A status read's deferred probe that begins while an install runs, or before one is taken, still answers its
    bool, but the install's own end stands."""
    manager, _launches = _refused(monkeypatch)
    monkeypatch.setattr(manager, "_install_and_start", lambda: None)
    if taken == "before the probe":
        manager.install_runtime()

    def probe(script=""):  # the install is taken (if not yet) and ends while this probe runs
        if taken == "while the probe runs":
            manager.install_runtime()
        manager._runtime_status = "install_ok"
        return _answer("", 1)()

    monkeypatch.setattr(local_model, "_run_runtime_probe", probe)
    assert manager.check_runtime() is False and manager.status_dict()["runtime_status"] == "install_ok"


# --- The runtime check, the install request and its stop ---

@pytest.mark.parametrize("managed", [False, True])
def test_a_runtime_that_fails_to_import_says_so_with_its_own_error(monkeypatch, tmp_path, managed):
    """The real import check against a stand-in ``llama_cpp`` that raises while it loads: the status read, Start's 412
    and autostart say it could not be loaded, in the words the page shows (``unloadable``), and keep its error for
    Details; the 412 keeps its code and hint. So does one whose server needs a module that is missing. Only
    ``llama_cpp`` itself missing is not installed."""
    import asyncio

    from ouroboros import local_model_autostart
    from ouroboros.gateway import models

    offer = "managed" if managed else "offered"
    root = tmp_path / "runtime"
    (root / "llama_cpp").mkdir(parents=True)
    (root / "llama_cpp" / "__init__.py").write_text("raise ImportError('broken runtime')\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(root))
    manager = local_model.LocalModelManager()
    status = _status_answer(monkeypatch, manager, managed=managed)
    assert (status["status"], status["runtime_status"]) == ("offline", "missing")
    assert status["runtime_load_error"].endswith("ImportError: broken runtime")
    answer = asyncio.run(models.api_local_model_start(_Body({"source": "/models/fixture.gguf"})))
    body = json.loads(answer.body)
    assert answer.status_code == 412 and body["error"] == "runtime_missing"
    assert body["message"] == _PARITY["unloadable"][offer]
    assert body["runtime_load_error"].endswith("ImportError: broken runtime")
    assert body["hint"] == ("" if managed else local_model._get_runtime_hint())  # as rendered for this platform
    assert (manager.status_dict()["status"], manager._error) == ("error", _PARITY["unloadable"][offer])
    manager._error = None
    local_model_autostart.auto_start_local_model({"LOCAL_MODEL_SOURCE": "/models/fixture.gguf"})
    assert manager._error.startswith(_PARITY["unloadable"][offer])
    # A ``llama_cpp`` whose server needs a module that is not there: it could not be loaded, never "not installed".
    found = tmp_path / "runtime-without-a-dependency"
    (found / "llama_cpp" / "server").mkdir(parents=True)
    files = {"__init__.py": "", "server/__init__.py": "", "server/app.py": "import absent_server_dependency\n"}
    for name, text in files.items():
        (found / "llama_cpp" / name).write_text(text, encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(found))
    answer = asyncio.run(models.api_local_model_start(_Body({"source": "/models/fixture.gguf"})))
    body = json.loads(answer.body)
    assert answer.status_code == 412 and body["message"] == _PARITY["unloadable"][offer]
    assert body["runtime_load_error"].endswith("ModuleNotFoundError: No module named 'absent_server_dependency'")
    assert body["hint"] == ("" if managed else local_model._get_runtime_hint()) and "runtime_check_error" not in body
    assert _status_answer(monkeypatch, manager, managed=managed)["runtime_load_error"] == body["runtime_load_error"]
    monkeypatch.setattr(local_model, "_run_runtime_probe", lambda script="": _ABSENT)
    answer = asyncio.run(models.api_local_model_start(_Body({"source": "/models/fixture.gguf"})))
    body = json.loads(answer.body)
    assert answer.status_code == 412 and body["message"] == _PARITY["missing"][offer] and "runtime_load_error" not in body
    assert _status_answer(monkeypatch, manager, managed=managed)["runtime_load_error"] == ""


def test_an_import_check_that_did_not_run_or_finish_never_says_the_runtime_is_absent(monkeypatch):
    """The check's own failure (here its timeout) is no answer about the runtime: the status and Start's 412 say it
    could not be checked (``unchecked``) and keep why for Details; the 412 keeps its code but gives no pip line, since
    Start checks it again rather than upgrading on a guess. A check that failed without a word did run,
    and Python names a module it cannot find: its exit code is a load failure's Details."""
    import asyncio

    from ouroboros import local_model_launch
    from ouroboros.gateway import models

    def timed_out(script=""):
        raise subprocess.TimeoutExpired(["python", "-c", script], 15)

    manager = local_model.LocalModelManager()
    monkeypatch.setattr(local_model, "_run_runtime_probe", timed_out)
    status = _status_answer(monkeypatch, manager)
    assert (status["runtime_status"], status["runtime_load_error"]) == ("missing", "")
    assert status["runtime_check_error"].startswith("TimeoutExpired: ")
    answer = asyncio.run(models.api_local_model_start(_Body({"source": "/models/fixture.gguf"})))
    body = json.loads(answer.body)
    assert answer.status_code == 412 and body["error"] == "runtime_missing" and body["hint"] == ""
    assert body["message"] == manager._error == _PARITY["unchecked"]["offered"] and "runtime_load_error" not in body
    assert body["runtime_check_error"] == status["runtime_check_error"]
    silent = subprocess.CompletedProcess(["python"], -11, "", "")
    assert local_model_launch.runtime_load_error(silent) == "The import check exited with code -11 and printed nothing."


def test_an_install_request_it_cannot_read_or_could_never_start_is_refused_before_pip(monkeypatch, tmp_path):
    """The decoder's RecursionError, raised here by the request itself, answers 400 as any unreadable body does, never
    500; zero bytes install only. A repository named without its file could never start, so it is refused before the
    installer runs; a local file needs no filename, whether or not it is there yet."""
    import asyncio

    from ouroboros import deployment_policy
    from ouroboros.gateway import models

    installs = []
    monkeypatch.setattr(deployment_policy, "body_replacement_refusal", lambda: "")
    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(
        install_runtime=lambda launch: installs.append(launch) or True))

    class _Unreadable:
        def __init__(self, error, raw):
            self.error, self.raw = error, raw

        async def json(self):
            raise self.error

        async def body(self):
            return self.raw

    def post(request):
        answer = asyncio.run(models.api_local_model_install_runtime(request))
        return answer.status_code, json.loads(answer.body)

    code, body = post(_Unreadable(RecursionError("maximum recursion depth exceeded while decoding"), b"{}"))
    assert (code, installs) == (400, []) and body["error"].startswith("Invalid local model settings")
    assert post(_Unreadable(ValueError("Expecting value"), b"")) == (200, {"status": "installing"}) and installs == [None]
    for launch in ({"source": "org/model-GGUF"}, {"source": "org/model-GGUF", "filename": " "}):
        code, body = post(_Body({"start_after_install": launch}))
        assert code == 400 and "filename is required" in body["error"] and installs == [None]
    local = tmp_path / "model.stub"  # a file that is there; never read
    local.write_bytes(b"")
    for source in (str(local), "/models/absent.gguf"):
        assert post(_Body({"start_after_install": {"source": source}})) == (200, {"status": "installing"})
    assert [launch and launch["source"] for launch in installs] == [None, str(local), "/models/absent.gguf"]


def test_a_stopped_install_holds_the_launch_until_its_worker_ends_and_then_admits_the_next(monkeypatch):
    """On the real routes and manager with an inert installer. Stop during pip answers stopped at once, but the worker
    still ends its installer and holds the launch: the status says stopping, a read checks no runtime meanwhile, and
    Start and install answer 409 with that reason. Once the worker has ended, the next read checks the runtime as
    usual and an install is admitted."""
    import asyncio

    from ouroboros import deployment_policy
    from ouroboros.gateway import models

    manager, workers, probes, may_end = local_model.LocalModelManager(), [], [], threading.Event()

    def thread(**kw):
        workers.append(threading.Thread(**kw))
        return workers[-1]

    def pip(cmd, **kw):  # no process starts: the stand-in has no pid, and nothing signals one
        child = _StandIn(pid=None, stdout=None, returncode=None)

        def wait(timeout=None):
            if timeout is None:  # the worker's own wait: the installer exits when the test lets it
                assert may_end.wait(5)
            child.returncode = -15
            return -15

        child.wait, child.poll = wait, (lambda: child.returncode)
        return child

    monkeypatch.setattr(deployment_policy, "body_replacement_refusal", lambda: "")
    monkeypatch.setattr(local_model, "IS_WINDOWS", False)  # this stand-in models the POSIX stop, with no Job
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": pip}))
    for name in ("terminate_process_tree", "kill_process_tree"):
        monkeypatch.setattr(local_model, name, lambda child: None)
    monkeypatch.setattr(local_model, "_run_runtime_probe", lambda script="": probes.append(script) or _answer("", 0)())
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    monkeypatch.setattr(models, "load_settings", lambda: {})

    def call(route, body=None):
        answer = asyncio.run(route(_Body(body)))
        return answer.status_code, json.loads(answer.body)

    try:
        assert call(models.api_local_model_install_runtime, {}) == (200, {"status": "installing"})
        deadline = time.monotonic() + 5
        while manager._install_proc is None and time.monotonic() < deadline:  # pip has started: Stop signals it
            time.sleep(0.01)
        assert manager._install_proc is not None
        assert call(models.api_local_model_stop) == (200, {"status": "stopped"})
        status = call(models.api_local_model_status)[1]
        assert (status["status"], status["runtime_status"], status["pending_start"]) == ("stopping", "unknown", None)
        assert probes == [], "no runtime check while the stopped install's worker still runs"
        for route, body in ((models.api_local_model_install_runtime, {}),
                            (models.api_local_model_start, {"source": "/models/fixture.gguf"})):
            code, refused = call(route, body)
            assert code == 409 and "stopping" in refused["error"], refused
        may_end.set()
        workers[0].join(5)
        assert not workers[0].is_alive() and not manager._launch_claim.locked()
        status = call(models.api_local_model_status)[1]
        assert (status["status"], status["runtime_status"], len(probes)) == ("offline", "ok", 1), status
        assert call(models.api_local_model_install_runtime, {}) == (200, {"status": "installing"})
        workers[1].join(5)
        assert manager.status_dict()["runtime_status"] == "install_error" and not manager._launch_claim.locked()
    finally:  # a failed check leaves no worker waiting on its installer
        may_end.set()
        for worker in workers:
            worker.join(5)


# --- Windows paths, the install's own import check and the installer's stop ---

@pytest.mark.parametrize("source", ["C:\\models\\gone.gguf", "C:/models/gone.gguf", "\\\\server\\share\\gone.gguf"])
def test_a_windows_drive_or_unc_path_is_a_missing_file_never_a_repository(monkeypatch, source):
    """A native Windows absolute path, a drive or a UNC share, names a local file on every platform:
    admission takes it without a filename, it is its own identity, the setup form saves it so, and the real Start says
    the file is not found. Whether it is there is answered here, so no disk or share is asked. A repository id and a
    relative path still need their file, as before."""
    import asyncio

    from ouroboros.gateway import models
    from ouroboros.settings_setup_contract import validate_setup_payload

    real = os.path.isfile
    monkeypatch.setattr(os.path, "isfile", lambda path: False if path == source else real(path))
    assert local_model.missing_repo_filename(source) == "" and local_model.local_artifact_key(source) == source
    form = {"OPENROUTER_API_KEY": "sk-or-v1-abcdefghijklmnop", "OUROBOROS_MODEL": "openai/gpt-5.6-luna"}  # fictitious
    for path in (source, "/models/gone.gguf", "~/models/gone.gguf"):  # saved without a filename, there or not
        saved, refused = validate_setup_payload({**form, "LOCAL_MODEL_SOURCE": path}, {})
        assert (refused, saved["LOCAL_MODEL_SOURCE"]) == (None, path)
    for repository in ("org/model-GGUF", "models/relative.gguf"):
        assert local_model.missing_repo_filename(repository).startswith("filename is required")
        assert validate_setup_payload({**form, "LOCAL_MODEL_SOURCE": repository}, {})[1] == (
            "Local HuggingFace sources need a GGUF filename.")
    manager, launches = _refused(monkeypatch)
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    answer = asyncio.run(models.api_local_model_start(_Body({"source": source})))
    assert answer.status_code == 500 and json.loads(answer.body)["error"] == f"Local model file not found: {source}"
    assert len(launches) == 1, "nothing started after the refused launch"


_NOT_A_PORT = ("abc", "8_888", "\uff18\uff18\uff18\uff18", "0x22b8", "8 888", "8888.0", "65535.000000000001", "1e400", 8888.0)


@pytest.mark.parametrize("port", [65536, 0, -1, "70000", *_NOT_A_PORT])
def test_a_port_nothing_can_bind_is_refused_before_any_install_or_start(monkeypatch, port):
    """Start and an install's start refuse malformed or out-of-range ports before the runtime check, pip or a launch.
    Text is a port only as plain ASCII digits: the Port row refuses ``8_888`` and other scripts' digits, which Python's
    int() alone would read as 8888, and sends what it accepts (``8888.0``, ``8.888e3``) as a JSON number
    (``launchPort``), so no text it leaves for this 400 starts a model on another reading."""
    import asyncio

    from ouroboros import deployment_policy
    from ouroboros.gateway import models

    monkeypatch.setattr(deployment_policy, "body_replacement_refusal", lambda: "")
    monkeypatch.setattr(local_model, "get_manager", lambda: pytest.fail("the manager was reached"))
    launch = {"source": "/models/fixture.gguf", "port": port}
    for route, body in ((models.api_local_model_start, launch),
                        (models.api_local_model_install_runtime, {"start_after_install": launch})):
        answer = asyncio.run(route(_Body(body)))
        reason = "be a whole number" if port in _NOT_A_PORT else "be between 1 and 65535"
        assert (answer.status_code, json.loads(answer.body)["error"]) == (400, f"Invalid local model settings: port must {reason}")
    for given, taken in ((None, 8766), ("", 8766), (1, 1), ("8801", 8801), (" +8801 ", 8801), (65535, 65535)):
        assert models._local_start_fields({"source": "/models/fixture.gguf", "port": given})["port"] == taken


@pytest.mark.parametrize("check, said", [
    ("did not finish", "Install succeeded, but its import check did not finish: TimeoutExpired: Command "
                       "'['python', '-c', 'import llama_cpp, llama_cpp.server.app']' timed out after 15 seconds"),
    ("import raised", "Install succeeded, but the runtime still fails to import: "
                      "ImportError: dlopen(libllama.dylib, 0x0006): symbol not found"),
])
def test_an_install_whose_import_check_failed_says_how_and_starts_nothing(monkeypatch, check, said):
    """pip succeeded, but the install's own import check did not pass. A check that did not finish and an
    import that raised end the install's log differently, the latter with the exception's last line; both are an
    install error, and the model the install was to start is not started."""
    manager, launches = _refused(monkeypatch)
    pip = _StandIn(poll=lambda: 0, returncode=0, stdout=None, pid=None, wait=lambda timeout=None: 0)

    def probe(script=""):
        if check == "did not finish":
            raise subprocess.TimeoutExpired(["python", "-c", local_model.RUNTIME_PROBE], 15)
        return subprocess.CompletedProcess(["python"], 1, "", "Traceback (most recent call last):\n  File \"<string>\""
                                           ", line 1, in <module>\nImportError: dlopen(libllama.dylib, 0x0006): "
                                           "symbol not found\n")

    pip_subprocess = SimpleNamespace(**{**vars(subprocess), "Popen": lambda cmd, **kw: pip})  # Popen gives pip
    monkeypatch.setattr(local_model, "subprocess", pip_subprocess)
    inline = SimpleNamespace(Thread=lambda **kw: SimpleNamespace(start=kw["target"]))  # the worker runs in the call
    monkeypatch.setattr(local_model, "threading", inline)
    monkeypatch.setattr(local_model, "_run_runtime_probe", probe)
    launch = {"source": "/models/fixture.gguf", "filename": "", "port": 8123, "n_gpu_layers": -1, "n_ctx": 0,
              "chat_format": ""}
    assert manager.install_runtime(launch) is True  # its worker runs here, to its end
    status = manager.status_dict()
    assert (status["runtime_status"], status["pending_start"], len(launches)) == ("install_error", None, 1)
    assert status["runtime_install_log"].endswith(said), status["runtime_install_log"]
    assert not manager._launch_claim.locked()


def test_a_stop_during_the_installers_creation_ends_it_as_stop_ends_one_and_a_second_stop_completes(monkeypatch):
    """A Stop that ran while the installer was being created never saw it. The worker ends it as a Stop
    ends an installer it sees, a signal and after the grace a kill, and keeps it the install's: here it outlives that
    kill, so the status says stopping and Stop is offered again. The second Stop signals and kills it again, it ends,
    and the worker frees the launch."""
    manager, workers, signals, ended = local_model.LocalModelManager(), [], [], threading.Event()
    child = _StandIn(pid=None, stdout=None, returncode=None)

    def end(code):
        child.returncode = code
        ended.set()

    def wait(timeout=None):  # a bounded wait times out at once while it runs; the worker's own wait waits for its end
        if child.returncode is None and timeout is not None:
            raise subprocess.TimeoutExpired(["pip"], timeout)
        assert ended.wait(10), "the installer was never ended"
        return child.returncode

    def kill(proc):
        signals.append("kill")
        if signals.count("kill") == 2:  # it outlived the worker's kill; the second Stop's ends it
            end(-9)

    def thread(**kw):
        workers.append(threading.Thread(**kw))
        return workers[-1]

    def pip(cmd, **kw):  # a Stop runs while the installer is being created: it cannot see this child yet
        assert manager.stop_server() is None
        return child

    child.wait, child.poll = wait, (lambda: child.returncode)
    monkeypatch.setattr(local_model, "IS_WINDOWS", False)  # this stand-in models the POSIX process tree
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": pip}))
    monkeypatch.setattr(local_model, "terminate_process_tree", lambda proc: signals.append("term"))
    monkeypatch.setattr(local_model, "kill_process_tree", kill)
    try:
        assert manager.install_runtime() is True
        deadline = time.monotonic() + 5
        while signals != ["term", "kill"] and time.monotonic() < deadline:
            time.sleep(0.01)
        stopping = (signals, manager.get_status(), manager.status_dict()["stoppable"])
        assert stopping == (["term", "kill"], "stopping", True)
        assert not manager.claim_launch()
        assert manager.stop_server() is None  # Stop again
        workers[0].join(5)
        assert not workers[0].is_alive() and signals == ["term", "kill", "term", "kill"]
        assert (manager.get_status(), manager.status_dict()["stoppable"], child in manager._stopping) == (
            "offline", False, False)
        assert manager.claim_launch()
        manager.release_launch()
    finally:  # a failed check leaves no worker waiting on its installer
        end(-9)
        for worker in workers:
            worker.join(5)


@pytest.mark.parametrize("taken", ["before the check runs", "while the check runs"])
def test_a_status_check_queued_before_an_install_neither_probes_nor_publishes_while_its_worker_holds_it(monkeypatch,
                                                                                                         taken):
    """A status read found the runtime unknown and queued its check. An install was taken and stopped
    before that check ran (or while it ran), so the runtime is unknown again while the stopped install's worker still
    holds the launch and its pip may still be replacing the runtime. The queued check neither probes then nor
    publishes what it saw; once the worker has ended, the first idle read checks the runtime itself."""
    manager, workers, probes, may_end = local_model.LocalModelManager(), [], [], threading.Event()

    def thread(**kw):
        workers.append(threading.Thread(**kw))
        return workers[-1]

    def pip(cmd, **kw):  # no process starts: the stand-in has no pid, and nothing signals one
        child = _StandIn(pid=None, stdout=None, returncode=None)

        def wait(timeout=None):
            if timeout is None:  # the worker's own wait: the installer exits when the test lets it
                assert may_end.wait(5)
            child.returncode = -15
            return -15

        child.wait, child.poll = wait, (lambda: child.returncode)
        return child

    def take_and_stop():
        assert manager.install_runtime() is True
        deadline = time.monotonic() + 5
        while manager._install_proc is None and time.monotonic() < deadline:  # pip has started: Stop signals it
            time.sleep(0.01)
        assert manager.stop_server() is None
        assert (manager.get_status(), manager._runtime_status) == ("stopping", "unknown")

    def probe(script=""):
        probes.append(script)
        if taken == "while the check runs" and len(probes) == 1:
            take_and_stop()
            return _answer("", 1)()  # what it saw before the install was taken is no answer after it
        return _answer("", 0)()

    monkeypatch.setattr(local_model, "IS_WINDOWS", False)  # this stand-in models the POSIX process tree
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": pip}))
    for name in ("terminate_process_tree", "kill_process_tree"):
        monkeypatch.setattr(local_model, name, lambda child: None)
    monkeypatch.setattr(local_model, "_run_runtime_probe", probe)
    try:
        if taken == "before the check runs":
            take_and_stop()
        manager.check_runtime(only_if_unknown=True)  # the read's queued check runs now
        assert (len(probes), manager._runtime_status) == (0 if taken == "before the check runs" else 1, "unknown")
        may_end.set()
        workers[0].join(5)
        assert not workers[0].is_alive() and not manager._launch_claim.locked()
        status = _status_answer(monkeypatch, manager)  # the first idle read
        assert (status["status"], status["runtime_status"], len(probes)) == (
            "offline", "ok", 1 if taken == "before the check runs" else 2)
    finally:  # a failed check leaves no worker waiting on its installer
        may_end.set()
        for worker in workers:
            worker.join(5)


def test_an_installer_that_outlives_two_stops_stays_stoppable_until_its_exit_is_seen(monkeypatch):
    """A Stop that sees the installer: one that outlives the signal and the kill stays the install's until
    its exit is seen. Stop answers 500 with that, never stopped; the status says stopping and Stop is offered, so the
    second Stop signals it again, and it outlives that one too. Once it has exited, a Stop signals it no more and
    answers stopped while the worker still ends, as a Stop during pip does; the worker then frees the launch."""
    import asyncio

    from ouroboros.gateway import models

    manager, workers, signals = local_model.LocalModelManager(), [], []
    waiting, reaped = threading.Event(), threading.Event()
    child = _StandIn(pid=None, stdout=None, returncode=None)

    def wait(timeout=None):  # a Stop's bounded wait times out while it runs; the worker's waits for its reaping
        if timeout is not None:
            if child.returncode is None:
                raise subprocess.TimeoutExpired(["pip"], timeout)
            return child.returncode
        waiting.set()
        assert reaped.wait(10), "the installer was never reaped"
        return child.returncode

    def thread(**kw):
        workers.append(threading.Thread(**kw))
        return workers[-1]

    def stop():
        answer = asyncio.run(models.api_local_model_stop(SimpleNamespace()))
        return answer.status_code, json.loads(answer.body)

    child.wait, child.poll = wait, (lambda: child.returncode)
    monkeypatch.setattr(local_model, "IS_WINDOWS", False)  # this stand-in models the POSIX process tree
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": lambda cmd, **kw: child}))
    monkeypatch.setattr(local_model, "terminate_process_tree", lambda proc: signals.append("term"))
    monkeypatch.setattr(local_model, "kill_process_tree", lambda proc: signals.append("kill"))
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    try:
        assert manager.install_runtime() is True
        assert waiting.wait(5), "pip never ran"
        for stops in (1, 2):
            assert stop() == (500, {"error": "The local runtime installer did not stop when it was killed"})
            assert signals == ["term", "kill"] * stops and child in manager._stopping
            assert (manager.get_status(), manager.status_dict()["stoppable"], manager._install_proc) == (
                "stopping", True, child)
        child.returncode = -9  # it has exited; its worker has not yet reaped it
        assert stop() == (200, {"status": "stopped"}) and signals == ["term", "kill"] * 2
        assert (manager.get_status(), manager.status_dict()["stoppable"]) == ("stopping", False)
        reaped.set()
        workers[0].join(5)
        assert not workers[0].is_alive() and child not in manager._stopping
        assert (manager.get_status(), manager.status_dict()["stoppable"]) == ("offline", False)
        assert manager.claim_launch()
        manager.release_launch()
    finally:  # a failed check leaves no worker waiting on its installer
        child.returncode = -9
        reaped.set()
        for worker in workers:
            worker.join(5)


def test_a_windows_installer_whose_compiler_outlives_pip_stays_stoppable_until_its_job_is_empty(monkeypatch):
    """On Windows a Stop's signal ends pip alone, and a compiler it started keeps running.
    pip is born into a Job of its own, and its exit is not the installer's end while that Job still runs something:
    two Stops whose kill the compiler outlives answer 500, the status says stopping, Stop stays offered, and each runs
    the signal, the 5 s grace and the kill again. The worker that has reaped pip still holds the installer; the Stop
    that empties the Job answers stopped, and the worker frees the launch."""
    import asyncio

    from ouroboros.gateway import models
    from ouroboros.tools import shell_process

    manager, workers, signals, born = local_model.LocalModelManager(), [], [], []
    running, reaped, clock = {"pip", "compiler"}, threading.Event(), [0.0]
    child = _StandIn(pid=None, stdout=None, returncode=None, _ouroboros_job="job")

    def wait(timeout=None):  # a Stop's bounded wait sees pip's own exit; the worker's waits until the test reaps it
        if timeout is None:
            assert reaped.wait(10), "the installer was never reaped"
        elif child.returncode is None:
            raise subprocess.TimeoutExpired(["pip"], timeout)
        return child.returncode

    def term(proc):  # Windows: the signal is TerminateProcess, which ends pip and nothing it started
        signals.append(("term", clock[0]))
        running.discard("pip")
        child.returncode = 1

    def kill(proc):  # the Job's termination, which the compiler outlives twice
        signals.append(("kill", clock[0]))
        if [name for name, _at in signals].count("kill") == 3:
            running.clear()

    def sleep(seconds):  # a grace passes at once on this clock; a waiting loop still yields
        clock[0] += seconds
        time.sleep(0.001)

    def thread(**kw):
        workers.append(threading.Thread(**kw))
        return workers[-1]

    def stop():
        answer = asyncio.run(models.api_local_model_stop(SimpleNamespace()))
        return answer.status_code, json.loads(answer.body)

    def stop_signals():  # the signals of the last Stop, and how long each waited after its signal
        last = signals[-2:]
        return [name for name, _at in last], round(last[1][1] - last[0][1], 6)

    def outside(cmd, **kw):  # no real process ever starts here, and none outside the installer's Job
        raise AssertionError("the installer started outside its Job")

    child.wait, child.poll = wait, (lambda: child.returncode)
    monkeypatch.setattr(local_model, "IS_WINDOWS", True)
    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": outside}))
    monkeypatch.setattr(shell_process, "contained_popen",
                        lambda popen, cmd, **kw: born.append((popen, cmd[1:4])) or child)
    monkeypatch.setattr(local_model, "job_has_running_member", lambda job: job == "job" and bool(running))
    monkeypatch.setattr(local_model, "time",
                        SimpleNamespace(**{**vars(time), "monotonic": lambda: clock[0], "sleep": sleep}))
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(local_model, "terminate_process_tree", term)
    monkeypatch.setattr(local_model, "kill_process_tree", kill)
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    try:
        assert manager.install_runtime() is True
        deadline = time.monotonic() + 5
        while manager._install_proc is None and time.monotonic() < deadline:
            time.sleep(0.01)
        assert born == [(outside, ["-m", "pip", "install"])]  # pip, born into its Job
        for stops in (1, 2):
            started = clock[0]
            assert stop() == (500, {"error": "The local runtime installer did not stop when it was killed"})
            assert stop_signals()[0] == ["term", "kill"] and stop_signals()[1] >= 5  # the grace before the kill
            assert len(signals) == 2 * stops and 10 <= round(clock[0] - started, 6) < 11  # one after it: bounded
            assert (manager.get_status(), manager.status_dict()["stoppable"], manager._install_proc) == (
                "stopping", True, child)
            assert child in manager._stopping and running == {"compiler"}
        reaped.set()  # the worker reaps pip; the compiler still runs in its Job
        time.sleep(0.1)
        assert workers[0].is_alive() and manager._install_proc is child
        assert (manager.get_status(), manager.status_dict()["stoppable"]) == ("stopping", True)
        assert stop() == (200, {"status": "stopped"}) and stop_signals()[0] == ["term", "kill"] and not running
        workers[0].join(5)
        assert not workers[0].is_alive() and child not in manager._stopping
        assert (manager.get_status(), manager.status_dict()["stoppable"], manager._install_proc) == (
            "offline", False, None)
        assert manager.claim_launch()
        manager.release_launch()
    finally:  # a failed check leaves no worker waiting on its installer
        running.clear()
        child.returncode = 1
        reaped.set()
        for worker in workers:
            worker.join(5)


@pytest.mark.parametrize("job", [None, "unreadable"], ids=["no-job", "unreadable-job"])
def test_a_windows_installer_without_a_readable_job_cannot_confirm_stop_but_releases_the_claim(monkeypatch, job):
    """The gateway must not turn the pip leader's exit into proof of descendant exit. Neither mode says the
    installer did not stop: nothing was seen running, nothing could tell. Each frees the launch at pip's exit. Without a
    Job a later Stop has nothing left to signal; a Job whose members cannot be read stays the manager's (Stop is
    offered, Panic reaches it) and each Stop ends that Job again, until a read finds it empty and the Stop says so."""
    import asyncio

    from ouroboros.gateway import models
    from ouroboros.tools import shell_process

    manager, workers = local_model.LocalModelManager(), []
    waiting, may_reap = threading.Event(), threading.Event()
    signals, waits, sleeps = [], [], []
    clock = [0.0]
    child = _StandIn(pid=None, stdout=None, returncode=None)
    if job is not None:
        child._ouroboros_job = job

    def wait(timeout=None):
        if timeout is None:
            waiting.set()
            assert may_reap.wait(5), "the test never let the worker reap pip"
        else:
            waits.append(timeout)
            if child.returncode is None:
                clock[0] += timeout
                raise subprocess.TimeoutExpired("fake installer", timeout)
        return child.returncode

    def kill(proc):
        assert proc is child
        signals.append("kill")
        child.returncode = -9

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds
        assert seconds == 0.05, "only Stop's bounded wait may poll an unreadable Job"

    def thread(**kw):
        workers.append(threading.Thread(**kw))
        return workers[-1]

    def no_spawn(*args, **kwargs):
        pytest.fail("no real installer or probe may run")

    def stop():
        answer = asyncio.run(models.api_local_model_stop(SimpleNamespace()))
        return answer.status_code, json.loads(answer.body)

    child.wait, child.poll = wait, lambda: child.returncode
    monkeypatch.setattr(local_model, "IS_WINDOWS", True)
    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": no_spawn, "run": no_spawn}))
    monkeypatch.setattr(shell_process, "contained_popen", lambda popen, *args, **kw: child)
    monkeypatch.setattr(local_model, "_run_runtime_probe", no_spawn)
    members = [None]  # what a read of the Job's members answers: unreadable until the test lets one see it empty
    monkeypatch.setattr(local_model, "job_has_running_member", lambda handle: members[0])
    monkeypatch.setattr(local_model, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(local_model, "terminate_process_tree", lambda proc: signals.append("term"))
    monkeypatch.setattr(local_model, "kill_process_tree", kill)
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    unconfirmed = (500, {"error": "Could not confirm that all local runtime installer processes stopped"})
    try:
        assert manager.install_runtime() is True and waiting.wait(5)
        assert stop() == unconfirmed
        assert (signals, waits, child.poll()) == (["term", "kill"], [5, 5], -9)
        assert manager.get_status() == "stopping" and not manager.claim_launch()
        assert stop() == unconfirmed  # not a new acknowledgement while the worker still owns this install
        # Without a Job the exited leader is never signalled again; its own Job is ended again whatever reads say.
        assert signals == (["term", "kill"] if job is None else ["term", "kill"] * 2)
        may_reap.set()
        workers[0].join(5)
        assert not workers[0].is_alive() and 0.2 not in sleeps  # the worker never waited on an unreadable Job
        assert manager._install_proc is None and manager.claim_launch()  # the launch is free in both modes
        manager.release_launch()
        if job is not None:  # kept, not let go: Stop stays offered and ends that Job again; Panic's set holds it
            assert child in manager._stopping
            assert (manager.get_status(), manager.status_dict()["stoppable"]) == ("offline", True)
            assert stop() == unconfirmed and signals == ["term", "kill"] * 3
            members[0] = False  # a read now sees the Job empty: the next Stop says stopped and lets it go
        assert stop() == (200, {"status": "stopped"})
        assert child not in manager._stopping
        assert (manager.get_status(), manager.status_dict()["stoppable"]) == ("offline", False)
        assert signals == (["term", "kill"] if job is None else ["term", "kill"] * 3)  # nothing left to signal
    finally:
        may_reap.set()
        for worker in workers:
            worker.join(5)


@pytest.mark.parametrize("first", ["stop", "worker"], ids=["stop-reads-first", "worker-retires-first"])
def test_a_stop_without_a_job_never_confirms_an_install_its_worker_took_as_stopped(monkeypatch, first):
    """Windows, no Job: pip has exited by itself, so nothing can show what it started has ended. Two steps meet under
    the manager's lock: the worker retiring pip and the Stop cancelling the install with its read of the installer.
    Whichever takes the lock first, an install the worker took as stopped was read by that Stop, which cannot confirm
    its exit; a Stop after the worker retired pip finds an install that ended unstopped, and its 200 stops nothing new.
    No order lets a cancellation reach the worker before the Stop reads what it cancels. A later Stop signals nothing."""
    from ouroboros.tools import shell_process

    manager, workers, signals, answers = local_model.LocalModelManager(), [], [], []
    waiting, reap = threading.Event(), threading.Event()
    child = _StandIn(pid=None, stdout=None, returncode=0)

    def wait(timeout=None):  # pip has exited 0 by itself; the worker reaps it when the test lets it
        if timeout is None:
            waiting.set()
            assert reap.wait(5), "the test never let the worker reap pip"
        return 0

    def thread(**kw):
        workers.append(threading.Thread(**kw))
        return workers[-1]

    def outside(cmd, **kw):
        raise AssertionError("no real installer may run")

    class Ordered:  # the manager's lock: its first taker in the chosen order lets the other step run whole first
        def __init__(self, lock):
            self.lock, self.armed = lock, False

        def __enter__(self):
            if self.armed and (threading.current_thread() in workers) == (first == "stop"):
                self.armed = False
                if first == "stop":  # the worker is about to retire pip: the Stop runs whole before it
                    answers.append(manager.stop_server())
                else:  # the Stop is about to cancel: the worker reaps pip and ends whole before it
                    reap.set()
                    workers[0].join(5)
            return self.lock.__enter__()

        def __exit__(self, *exc):
            return self.lock.__exit__(*exc)

    child.wait, child.poll = wait, (lambda: 0)
    monkeypatch.setattr(local_model, "IS_WINDOWS", True)
    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": outside}))
    monkeypatch.setattr(shell_process, "contained_popen", lambda popen, cmd, **kw: child)  # born without a Job
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(local_model, "_run_runtime_probe", lambda script=local_model.RUNTIME_PROBE: _answer("", 0)())
    monkeypatch.setattr(local_model, "terminate_process_tree", lambda proc: signals.append(("term", proc.pid)))
    monkeypatch.setattr(local_model, "kill_process_tree", lambda proc: signals.append(("kill", proc.pid)))
    try:
        assert manager.install_runtime() is True and waiting.wait(5)
        manager._lock = Ordered(manager._lock)
        manager._lock.armed = True
        if first == "stop":
            reap.set()
        else:
            answers.append(manager.stop_server())
        workers[0].join(5)
        assert not workers[0].is_alive() and not manager._lock.armed
        took_as_stopped = manager._runtime_status != "install_ok"  # an unstopped install publishes its own end
        assert answers[0] is not None or not took_as_stopped, "a Stop confirmed an install its worker took as stopped"
        assert (answers, manager._runtime_status) == (
            ([local_model._INSTALL_UNCONFIRMED], "unknown") if first == "stop" else ([None], "install_ok"))
        assert signals == []  # pip had exited: no signal reached its PID
        assert manager.stop_server() is None and signals == []  # a later Stop has nothing to signal
        assert manager._install_proc is None and child not in manager._stopping
        assert manager.claim_launch()
        manager.release_launch()
    finally:
        reap.set()
        for worker in workers:
            worker.join(5)


def test_a_windows_install_nothing_stopped_ends_at_pips_own_exit_whatever_idle_helper_its_job_holds(monkeypatch):
    """Without a Stop, pip's own exit ends the install, as it did before its Job: a source build leaves idle helpers in
    that Job (an MSBuild node kept for reuse, a PDB server) that outlive a successful pip by minutes. The worker never
    waits for them: its own import check runs, the runtime is installed and the launch is free while the Job still
    lists that member, which nothing signals."""
    from ouroboros.tools import shell_process

    manager, workers, probes, waited = local_model.LocalModelManager(), [], [], []
    lingering = {"MSBuild.exe"}
    child = _StandIn(pid=None, stdout=None, returncode=0, _ouroboros_job="job")
    child.wait, child.poll = (lambda timeout=None: 0), (lambda: 0)

    def sleep(seconds):  # a wait for the Job: recorded, then the helper goes, so a waiting worker would still finish
        waited.append(seconds)
        lingering.clear()

    def thread(**kw):
        workers.append(threading.Thread(**kw))
        return workers[-1]

    def outside(cmd, **kw):  # no real process ever starts here, and none outside the installer's Job
        raise AssertionError("the installer started outside its Job")

    def signal(proc):
        raise AssertionError("nothing stopped this install")

    monkeypatch.setattr(local_model, "IS_WINDOWS", True)
    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": outside}))
    monkeypatch.setattr(shell_process, "contained_popen", lambda popen, cmd, **kw: child)
    monkeypatch.setattr(local_model, "job_has_running_member", lambda job: job == "job" and bool(lingering))
    monkeypatch.setattr(local_model, "time", SimpleNamespace(**{**vars(time), "sleep": sleep}))
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(local_model, "_run_runtime_probe", lambda script=local_model.RUNTIME_PROBE: (
        probes.append(script) or _answer("", 0)()))
    monkeypatch.setattr(local_model, "terminate_process_tree", signal)
    monkeypatch.setattr(local_model, "kill_process_tree", signal)
    try:
        assert manager.install_runtime() is True
        workers[0].join(5)
        assert not workers[0].is_alive()
        assert (waited, lingering, probes) == ([], {"MSBuild.exe"}, [local_model.RUNTIME_PROBE])  # no wait; its check
        assert (manager.get_status(), manager._runtime_status, manager.status_dict()["stoppable"]) == (
            "offline", "install_ok", False)
        assert manager._install_proc is None and child not in manager._stopping
        assert manager.claim_launch()
        manager.release_launch()
    finally:
        lingering.clear()
        for worker in workers:
            worker.join(5)


def test_a_stop_just_before_an_installs_import_check_leaves_the_runtime_to_the_next_idle_read(monkeypatch):
    """The Stop lands after pip has exited 0 and before the install's own import check begins,
    so the runtime is unknown again when that check runs. The check is the install's alone: what it saw (here that
    the runtime is missing) is published nowhere and starts nothing, and the first idle read checks the runtime."""
    manager, probes, stopped = local_model.LocalModelManager(), [], []
    pip = _StandIn(poll=lambda: 0, returncode=0, stdout=None, pid=None, wait=lambda timeout=None: 0)
    check = manager.check_runtime

    def stop_first(**kw):  # the install's own check: the Stop comes first
        if not stopped:
            stopped.append(manager.stop_server())
        return check(**kw)

    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": lambda cmd, **kw: pip}))
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=lambda **kw: SimpleNamespace(start=kw["target"])))
    monkeypatch.setattr(local_model, "_run_runtime_probe",
                        lambda script="": probes.append(script) or (_ABSENT if len(probes) == 1 else _answer("", 0)()))
    monkeypatch.setattr(manager, "check_runtime", stop_first)
    assert manager.install_runtime({"source": "/models/fixture.gguf", "filename": "", "port": 8123}) is True
    status = manager.status_dict()  # its worker ran here, to its end
    assert (stopped, len(probes), status["status"], status["runtime_status"], status["pending_start"]) == (
        [None], 1, "offline", "unknown", None)
    status = _status_answer(monkeypatch, manager)  # the first idle read
    assert (status["status"], status["runtime_status"], len(probes)) == ("offline", "ok", 2), status


def _hold_installer_output(monkeypatch, held, born):
    """The installer's real ``Popen`` (on Windows its own Job, ``contained_popen``) writes into a pipe whose second
    write end the test keeps open, as a process that outlives the installer would: its output has no end until the
    test closes that end (``held``). Only the installer's own creation is redirected; nothing else starts. ``born``
    gets that exact ``Popen`` as it is created, so the test can end and wait for its own process whatever fails."""
    import sys

    from ouroboros.tools import shell_process

    def with_held_output(create, cmd, **kw):
        if list(cmd[1:3]) != ["-c", _INERT_INSTALLER]:
            raise AssertionError(f"only the inert installer may start here: {cmd!r}")
        read_end, write_end = os.pipe()
        held.append(write_end)
        try:
            proc = create(cmd, **{**kw, "stdout": write_end})
        except BaseException:
            os.close(read_end)
            raise
        born.append(proc)
        proc.stdout = os.fdopen(read_end, "rb", buffering=0)
        return proc

    monkeypatch.setattr(local_model, "_get_install_command", lambda: [sys.executable, "-c", _INERT_INSTALLER])
    monkeypatch.setattr(local_model, "_get_install_env", lambda: dict(os.environ))
    if local_model.IS_WINDOWS:  # the genuine Popen, so the installer is born into its own Job as pip is
        contained = shell_process.contained_popen
        monkeypatch.setattr(shell_process, "contained_popen",
                            lambda popen, cmd, **kw: with_held_output(
                                lambda c, **k: contained(popen, c, **k), cmd, **kw))
    else:
        genuine = subprocess.Popen
        monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(
            **{**vars(subprocess), "Popen": lambda cmd, **kw: with_held_output(genuine, cmd, **kw)}))


# An installer that does nothing but wait to be stopped: it writes nothing, installs nothing and starts nothing.
_INERT_INSTALLER = "import time; time.sleep(60)"


def test_a_stopped_installer_whose_output_stays_open_after_its_exit_frees_the_launch(monkeypatch):
    """A real, inert installer process (Windows: in its own Job, as pip is) whose output the test keeps open past its
    exit. Stop comes only once the worker has begun reading that output, past the branch for a Stop that came during
    the installer's creation; it ends the installer and answers stopped, and the worker then frees the launch at once,
    without waiting for an end of output that has not come: the status leaves stopping and the next launch is admitted
    while the pipe is still open. Every signal reaches this installer alone (Windows: its own Job, read running before
    the Stop and empty after it); the test closes its own pipe end and ends the installer's tree whatever happens."""
    manager, threads, held, touched, born = local_model.LocalModelManager(), [], [], [], []
    reading, read_tail = threading.Event(), local_model._read_tail

    def thread(**kw):  # the real threads, recorded: the install's worker, then its output's drain
        threads.append(threading.Thread(**kw))
        return threads[-1]

    def witnessed_read(stream, limit, publish=None):  # the real read to the output's end; its start is witnessed
        if stream is getattr(manager._install_proc, "stdout", None):
            reading.set()
        return read_tail(stream, limit, publish)

    def recorded(signal_tree):  # the real signal, its target recorded
        def signal(target):
            touched.append(target)
            return signal_tree(target)
        return signal

    def no_probe(*args, **kwargs):
        raise AssertionError("a stopped install runs no import check")

    _hold_installer_output(monkeypatch, held, born)
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(local_model, "_read_tail", witnessed_read)
    monkeypatch.setattr(local_model, "_run_runtime_probe", no_probe)
    for name in ("terminate_process_tree", "kill_process_tree"):
        monkeypatch.setattr(local_model, name, recorded(getattr(local_model, name)))
    try:
        assert manager.install_runtime() is True
        assert reading.wait(15), "the worker never began reading the installer's output"
        proc, worker = manager._install_proc, threads[0]
        assert born == [proc] and proc.poll() is None, "the inert installer is not the one running"
        if local_model.IS_WINDOWS:  # native evidence: born into its own Job, which a read shows running it
            job = vars(proc).get("_ouroboros_job")
            assert job is not None, "the installer was not assigned its own Job"
            assert local_model.job_has_running_member(job) is True
        else:  # it leads its own process group, so the group's signal reaches nothing else
            assert os.getpgid(proc.pid) == proc.pid
        stopped_at = time.monotonic()
        assert manager.stop_server() is None  # its own tree ended and seen to end
        assert proc.poll() is not None
        assert touched and all(target is proc for target in touched), "a signal reached something else"
        if local_model.IS_WINDOWS:
            assert local_model.job_has_running_member(job) is False  # its Job read empty
        worker.join(15)
        freed_after = round(time.monotonic() - stopped_at, 1)
        assert not worker.is_alive(), "the worker still waits for the end of an output something holds open"
        assert [drain.name for drain in threads[1:]] == ["llama-install-drain"] and threads[1].is_alive(), (
            "the output reached its end, so this run did not keep it open")
        assert (manager.get_status(), manager.status_dict()["stoppable"], manager._install_proc) == (
            "offline", False, None)
        assert manager.claim_launch(), f"the launch is still held {freed_after} s after Stop"
        manager.release_launch()
        assert freed_after < 15
    finally:
        for end in held:  # the test's own end of the pipe: the drain reads the end of the output and stops
            os.close(end)
        for owned in born:  # only the installer this test started, its own tree (Windows: its own Job)
            if owned.poll() is None:
                local_model.kill_process_tree(owned)
            try:
                owned.wait(10)
            except subprocess.TimeoutExpired:
                pass
        for t in threads:
            t.join(10)
        for owned in born:
            if owned.stdout is not None and not any(t.is_alive() for t in threads):
                owned.stdout.close()  # never under a read still blocked on it


def test_an_installer_nothing_stopped_ends_at_its_exit_when_its_output_stays_open(monkeypatch):
    """Without a Stop, pip's exit ends the install even when something it left keeps its output open: after a bounded
    wait the worker runs its own import check, publishes the tail it read with a line saying the output stayed
    open, and frees the launch. The drain alone stays until the output ends."""
    manager, threads, probes = local_model.LocalModelManager(), [], []
    read_end, write_end = os.pipe()
    pip = _StandIn(poll=lambda: 0, returncode=0, pid=None, wait=lambda timeout=None: 0,
                   stdout=os.fdopen(read_end, "rb", buffering=0))
    os.write(write_end, b"Successfully installed llama-cpp-python\n")

    def thread(**kw):
        threads.append(threading.Thread(**kw))
        return threads[-1]

    monkeypatch.setattr(local_model, "IS_WINDOWS", False)
    monkeypatch.setattr(local_model, "_OUTPUT_GRACE", 0.2)
    monkeypatch.setattr(local_model, "subprocess",
                        SimpleNamespace(**{**vars(subprocess), "Popen": lambda *_a, **_k: pip}))
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(local_model, "_run_runtime_probe", lambda script=local_model.RUNTIME_PROBE: (
        probes.append(script) or _answer("", 0)()))
    try:
        assert manager.install_runtime() is True
        threads[0].join(5)
        worker, drain = threads
        worker.join(5)
        assert not worker.is_alive() and drain.is_alive()
        status = manager.status_dict()
        assert (status["status"], status["runtime_status"], probes) == (
            "offline", "install_ok", [local_model.RUNTIME_PROBE])
        assert status["runtime_install_log"] == (
            "Successfully installed llama-cpp-python\n"
            "\nThe installer exited, but its output stayed open for 0.2 s; its last lines may be missing.")
        assert manager.claim_launch()
        manager.release_launch()
    finally:
        os.close(write_end)
        for t in threads:
            t.join(5)
        pip.stdout.close()


def test_a_stop_during_the_bounded_output_wait_reaches_the_installers_job_and_keeps_it_until_empty(monkeypatch):
    """pip has exited and the worker waits a bounded while for the end of its output, which a build helper in pip's
    Job still holds open. The installer stays published meanwhile: a Stop then reaches that Job. Its kill ends the
    helper, and with it the output, but a compiler outlives it, so Stop answers 500, the status says stopping and Stop
    stays offered: the worker keeps the installer and the launch while that Job is seen running. The Stop that
    empties it answers stopped, and the worker frees the launch. Fake process, Job and clock; a real pipe the test
    owns."""
    from ouroboros.tools import shell_process

    manager, threads, signals, clock = local_model.LocalModelManager(), [], [], [0.0]
    read_end, write_end = os.pipe()
    held, running = [write_end], {"helper", "compiler"}  # the Job after pip's exit; the helper holds pip's output
    child = _StandIn(pid=None, returncode=0, _ouroboros_job="job", stdout=os.fdopen(read_end, "rb", buffering=0))
    child.wait, child.poll = (lambda timeout=None: 0), (lambda: 0)
    collecting, kept, drain_aside = threading.Event(), threading.Event(), local_model._drain_aside

    def witnessed_drain(stream):  # the real drain and its bounded wait, whose start is witnessed
        collect = drain_aside(stream)

        def witnessed(grace):
            collecting.set()
            return collect(grace)
        return witnessed

    def term(proc):  # Windows: TerminateProcess of pip, which has already exited
        assert proc is child
        signals.append("term")

    def kill(proc):  # the Job's termination: the first ends the helper and so the output; the compiler outlives it
        assert proc is child
        signals.append("kill")
        if "helper" in running:
            running.discard("helper")
            os.close(held.pop())
        else:
            running.clear()

    def sleep(seconds):  # a grace passes at once on this clock; only the worker's custody of a running Job waits 0.2 s
        clock[0] += seconds
        if seconds == 0.2:
            kept.set()
        time.sleep(0.001)

    def thread(**kw):
        threads.append(threading.Thread(**kw))
        return threads[-1]

    def outside(*args, **kwargs):
        raise AssertionError("no process starts outside the installer's Job, and no import check runs")

    monkeypatch.setattr(local_model, "IS_WINDOWS", True)
    monkeypatch.setattr(local_model, "_OUTPUT_GRACE", 30)
    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": outside}))
    monkeypatch.setattr(shell_process, "contained_popen", lambda popen, cmd, **kw: child)
    monkeypatch.setattr(local_model, "job_has_running_member", lambda job: job == "job" and bool(running))
    monkeypatch.setattr(local_model, "time",
                        SimpleNamespace(**{**vars(time), "monotonic": lambda: clock[0], "sleep": sleep}))
    monkeypatch.setattr(local_model, "threading", SimpleNamespace(Thread=thread))
    monkeypatch.setattr(local_model, "_drain_aside", witnessed_drain)
    monkeypatch.setattr(local_model, "terminate_process_tree", term)
    monkeypatch.setattr(local_model, "kill_process_tree", kill)
    monkeypatch.setattr(local_model, "_run_runtime_probe", outside)
    outlived = "The local runtime installer did not stop when it was killed"
    try:
        assert manager.install_runtime() is True
        assert collecting.wait(5), "the worker never began its bounded wait for pip's output"
        assert (manager._install_proc, manager.status_dict()["stoppable"]) == (child, True)  # published meanwhile
        assert manager.stop_server() == outlived
        assert (signals, running) == (["term", "kill"], {"compiler"})  # it reached the Job; the output ended
        assert kept.wait(5), "the worker let go of an installer whose Job still runs"
        worker = threads[0]
        assert worker.is_alive() and manager._install_proc is child and child in manager._stopping
        assert (manager.get_status(), manager.status_dict()["stoppable"]) == ("stopping", True)
        assert not manager.claim_launch()
        assert manager.stop_server() is None and signals == ["term", "kill"] * 2 and not running
        worker.join(5)
        assert not worker.is_alive() and child not in manager._stopping
        assert (manager.get_status(), manager.status_dict()["stoppable"], manager._install_proc) == (
            "offline", False, None)
        assert manager.claim_launch()
        manager.release_launch()
    finally:
        running.clear()
        for end in held:
            os.close(end)
        for t in threads:
            t.join(5)
        if not any(t.is_alive() for t in threads):
            child.stdout.close()


@pytest.mark.parametrize("installed, wanted", [
    ("", ["llama-cpp-python[server]==0.3.38"]),  # a first install: the verified release, never whatever is newest
    ("0.3.19", ["--upgrade", "llama-cpp-python[server]"]),  # an older runtime is there: the update, as before
    ("0.3.40", ["--upgrade", "llama-cpp-python[server]"]),  # a newer one is never taken back to the verified release
])
def test_a_first_install_takes_the_verified_runtime_and_an_installed_one_is_updated(monkeypatch, tmp_path, installed,
                                                                                    wanted):
    """Which llama-cpp-python the install asks pip for follows the real install record on this interpreter's own
    import path (``importlib.metadata`` of the Python the server runs, 3.10 in the packaged app): none installed takes
    exactly ``VERIFIED_RUNTIME_VERSION`` without ``--upgrade``, an installed one upgrades to the newest. The line to
    type by hand is that argv, and the status says both versions (``runtime_package_version``, ``runtime_verified_version``)
    from the same name. A ``--user`` install is found in the user site also where that folder is not on the path."""
    import asyncio  # noqa: F401  (with the next two: loaded before the import path below holds nothing else)
    import importlib.metadata  # noqa: F401
    import shlex
    import site

    from ouroboros import platform_layer
    from ouroboros.gateway import models  # noqa: F401

    def record(folder, version):
        info = folder / f"llama_cpp_python-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: llama_cpp_python\nVersion: {version}\n",
                                       encoding="utf-8")

    assert local_model_launch.VERIFIED_RUNTIME_VERSION == "0.3.38"
    packages = tmp_path / "site-packages"
    packages.mkdir()
    if installed:
        record(packages, installed)
    monkeypatch.setattr(sys, "path", [str(packages)])
    monkeypatch.setattr(site, "getsitepackages", lambda: [str(packages)], raising=False)
    monkeypatch.setattr(platform_layer, "pip_install_target_args", lambda interpreter: [])
    assert local_model_launch.installed_runtime_version() == installed
    argv = local_model_launch._get_install_command()
    assert argv == [sys.executable, "-m", "pip", "install", *wanted]
    assert local_model_launch._get_install_command(upgrade=True)[4:] == ["--upgrade", "llama-cpp-python[server]"]
    assert local_model_launch._get_install_command(upgrade=False)[4:] == ["llama-cpp-python[server]==0.3.38"]
    monkeypatch.setattr(local_model_launch, "IS_WINDOWS", False)
    assert shlex.split(local_model_launch._get_runtime_hint())[-len(argv):] == argv
    manager = local_model.LocalModelManager()
    manager._runtime_status = "ok" if installed else "missing"
    status = _status_answer(monkeypatch, manager)
    assert (status["runtime_package_version"], status["runtime_verified_version"]) == (installed, "0.3.38")
    # The packaged interpreter installs with --user: its record is read where pip wrote it, and Python imports that
    # site before the bundled packages, so an update over a bundled engine is the version the next model runs on.
    user_site = tmp_path / "userbase" / "site-packages"
    monkeypatch.setattr(site, "getusersitepackages", lambda: str(user_site))
    monkeypatch.setattr(platform_layer, "pip_install_target_args", lambda interpreter: ["--user"])
    assert local_model_launch.installed_runtime_version() == installed
    record(user_site, "0.3.40")
    assert local_model_launch.installed_runtime_version() == "0.3.40"
    # Python reads PYTHONPATH before either, whatever the folder is called: an engine there is the one the model runs on.
    for engines in (tmp_path / "engines", tmp_path / "outside" / "site-packages"):
        record(engines, "0.3.41")
        monkeypatch.setattr(sys, "path", [str(engines), str(packages)])
        assert local_model_launch.installed_runtime_version() == "0.3.41"
    monkeypatch.setattr(sys, "path", [str(packages)])
    assert local_model_launch._get_install_command()[4:] == ["--user", "--upgrade", "llama-cpp-python[server]"]
    assert (_status_answer(monkeypatch, manager)["runtime_package_version"]) == "0.3.40"


def test_a_failed_start_says_whether_an_install_asked_for_it(monkeypatch, tmp_path):
    """``started_after_install`` is of the last start, even one that ends at a missing model file before the server
    starts: the start an install asked for says so, a plain start after a Stop does not."""
    missing = str(tmp_path / "none.gguf")
    manager = local_model.LocalModelManager()
    with pytest.raises(FileNotFoundError, match="not found"):
        manager.download_model(missing, after_install=True)
    answer = _status_answer(monkeypatch, manager)
    assert (answer["status"], answer["started_after_install"]) == ("error", True)
    with manager._lock:
        manager._go_offline()
    assert _status_answer(monkeypatch, manager)["started_after_install"] is False
    with pytest.raises(FileNotFoundError, match="not found"):
        manager.download_model(missing)
    answer = _status_answer(monkeypatch, manager)
    assert (answer["status"], answer["started_after_install"]) == ("error", False)


@pytest.mark.parametrize("windows", [False, True])
def test_the_hand_install_line_is_the_install_settings_runs(monkeypatch, windows):
    """The line to type by hand is the argv Settings runs (its interpreter, here in a folder with a space,
    its --user target and --upgrade), never a bare pip of whatever Python a shell finds, quoted for this computer's
    shell, after only what that install needs: the macOS build flags and the userbase a --user install writes into,
    for that command alone (PowerShell restores the terminal's own). The server's other environment, a key among it,
    stays out; a target without --user names no userbase."""
    import shlex

    from ouroboros import local_model_launch

    python = "C:\\Program Files\\Ouroboros\\python.exe" if windows else "/Applications/Our App.app/bin/python3"
    userbase = "C:\\Users\\o\\Ouroboros\\state\\python-userbase" if windows else "/Users/o/Our data/python-userbase"
    argv = [python, "-m", "pip", "install", "--user", "--upgrade", "llama-cpp-python[server]"]
    monkeypatch.setattr(local_model_launch, "_get_install_command", lambda: list(argv))
    monkeypatch.setattr(local_model_launch, "IS_WINDOWS", windows)
    monkeypatch.setattr(local_model_launch, "IS_MACOS", not windows)
    monkeypatch.setenv("PYTHONUSERBASE", userbase)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-fictitious-never-shown")
    hint = local_model_launch._get_runtime_hint()
    if windows:  # the userbase holds for this install alone: the terminal's own value returns, also after Ctrl+C
        install = f"& '{python}' '-m' 'pip' 'install' '--user' '--upgrade' 'llama-cpp-python[server]'"
        assert hint == (f"& {{ $was0 = $env:PYTHONUSERBASE; try {{ $env:PYTHONUSERBASE = '{userbase}'; {install} }} "
                        "finally { $env:PYTHONUSERBASE = $was0 } }")
    else:
        assert shlex.split(hint) == ["CMAKE_ARGS=-DGGML_METAL=on", "FORCE_CMAKE=1", f"PYTHONUSERBASE={userbase}", *argv]
    assert "sk-or-v1-fictitious" not in hint and not hint.startswith("pip")
    argv.remove("--user")  # a virtual environment's interpreter installs into itself
    assert "PYTHONUSERBASE" not in local_model_launch._get_runtime_hint()
