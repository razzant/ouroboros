"""The managed launch of the built-in llama-cpp server: last-position logits unless its environment chooses, every
layer on a GPU the runtime reports unless the owner saved a number, and one honest record of a server that ended.

Keyless and model-free: ``Popen`` records instead of starting a process, the runtime and GPU probes are stand-ins (or
the real probe texts run against a stand-in ``llama_cpp`` package), and no model file is read.
"""
import json
import os
import pathlib
import subprocess
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import local_model, local_model_server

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
    monkeypatch.setattr(local_model, "port_answers", lambda port: False, raising=False)  # not this host's ports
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
    manager = SimpleNamespace(is_running=False, check_runtime=lambda: checks.append(True) or True,
                              download_model=lambda source, filename: "/models/fixture.gguf",
                              start_server=lambda path, **kwargs: started.append(kwargs),
                              begin_launch=lambda: True, end_launch=lambda: None)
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
    manager = SimpleNamespace(is_running=False, check_runtime=lambda: True,
                              download_model=lambda source, filename: source,
                              start_server=lambda path, **kwargs: started.append(kwargs),
                              begin_launch=lambda: True, end_launch=lambda: None)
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
    manager = SimpleNamespace(is_running=False, check_runtime=lambda: True,
                              download_model=lambda source, filename: "/models/fixture.gguf",
                              start_server=lambda path, **kwargs: started.append(kwargs),
                              begin_launch=lambda: True, end_launch=lambda: None)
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
    config.save_settings(view)  # the Settings form's whole-document save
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


def test_a_status_read_before_the_health_wait_records_the_same_full_exit(monkeypatch):
    """The settings page reads the status right after Start and every 3 s. The server dies while the health wait
    sleeps: the status read that comes first waits for the log the drain is still reading and records code, log and
    the GPU words; the health wait that wakes later finds the record and leaves it."""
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
    status = manager.status_dict()  # the page's poll comes first
    assert status["status"] == "error"
    assert "failed to allocate buffer" in status["error"] and "Layers on the GPU" in status["error"], status["error"]
    waiter.join(10)
    assert not waiter.is_alive() and manager.status_dict()["error"] == status["error"] and manager._proc is None


class _EndedServer:
    """A stand-in server process that has already exited with code 1; its stderr is a real pipe."""
    pid, returncode = None, 1

    def __init__(self, stderr):
        self.stderr = stderr

    def poll(self):
        return 1

    def wait(self, timeout=None):
        return 1


def _crashed_start(monkeypatch, *, close_stderr_after=0.0, during_custody=lambda manager: None):
    """A real ``start_server`` whose stand-in server has already exited (code 1) with the GPU failure on a real stderr
    pipe that the real drain reads; the pipe ends ``close_stderr_after`` seconds after the custody record, which runs
    ``during_custody`` while the start still holds the manager. The health wait takes its first step only once
    ``gate`` opens; ``settled`` says it has returned."""
    from ouroboros import process_custody

    read_end, write_end = os.pipe()
    os.write(write_end, _GPU_LOG)
    proc = _EndedServer(os.fdopen(read_end, "rb"))
    manager, gate, settled = local_model.LocalModelManager(), threading.Event(), threading.Event()
    health = manager._wait_for_healthy

    def gated(*args, **kwargs):
        try:
            gate.wait(5)
            health(*args, **{"timeout": 2, **kwargs})
        finally:
            settled.set()

    def custody(*args, **kwargs):
        threading.Timer(close_stderr_after, os.close, (write_end,)).start()
        during_custody(manager)

    def not_listening():
        raise ConnectionError("not listening")

    popen = SimpleNamespace(**{**vars(subprocess), "Popen": lambda *args, **kwargs: proc})
    monkeypatch.setattr(local_model, "subprocess", popen)
    monkeypatch.setattr(local_model, "_run_runtime_probe", lambda script=local_model.RUNTIME_PROBE: _answer()())
    monkeypatch.setattr(process_custody, "record_process", custody)
    monkeypatch.setattr(local_model, "terminate_process_tree", lambda child: None)
    monkeypatch.setattr(local_model, "port_answers", lambda port: False, raising=False)
    monkeypatch.setattr(manager, "_wait_for_healthy", gated)
    monkeypatch.setattr(manager, "health_check", not_listening)
    manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=12, n_ctx=80000)  # the owner's number
    return manager, gate, settled, proc.stderr


def _full_start_exit(error):
    return all(words in (error or "") for words in ("during startup (code 1)", "failed to allocate buffer",
                                                    "Layers on the GPU"))


@pytest.mark.parametrize("calls", [("status",), ("status", "stop"), ("stop", "status")])
def test_a_status_read_and_a_stop_before_the_health_wait_keep_their_own_outcome(monkeypatch, calls):
    """The server is dead before the health wait's first step. A status read records code, log and the GPU words; a
    stop leaves a clean offline. The health wait that starts afterwards writes nothing over either."""
    manager, gate, settled, stderr = _crashed_start(monkeypatch)
    seen = {}
    try:
        for call in calls:
            if call == "stop":
                manager.stop_server()
            seen[call] = manager.status_dict()
        expected = manager.status_dict()
    finally:
        gate.set()
        assert settled.wait(5)
        manager._stderr_thread.join(5)
        stderr.close()
    if calls[0] == "status":
        assert seen["status"]["status"] == "error" and _full_start_exit(seen["status"]["error"]), seen
    if "stop" in seen:
        assert seen["stop"]["status"] == "offline" and seen["stop"]["error"] is None, seen
    assert manager.status_dict() == expected
    assert expected["status"] == ("offline" if "stop" in calls else "error")


def test_a_status_read_while_the_start_still_holds_the_manager_waits_for_this_servers_log(monkeypatch):
    """The server dies before its drain exists, and a status read sees it while the start is still recording the
    process: the read waits for the start and then for that same process's drain, so the record keeps code, log and the
    GPU words; the health wait that comes later leaves it."""
    reads = []

    def read_now(manager):
        reader = threading.Thread(target=lambda: reads.append(manager.status_dict()))
        reader.start()
        time.sleep(0.1)  # the read has seen the dead server and waits for the manager
        reads.append(reader)

    manager, gate, settled, stderr = _crashed_start(monkeypatch, close_stderr_after=0.25, during_custody=read_now)
    try:
        reads.pop(0).join(5)
        [status] = reads
    finally:
        gate.set()
        assert settled.wait(5)
        manager._stderr_thread.join(5)
        stderr.close()
    assert status["status"] == "error" and _full_start_exit(status["error"]), status
    assert manager.status_dict()["error"] == status["error"] and manager._proc is None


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
    status = manager.status_dict()  # the first observer of the GPU start's end
    reason = ("the GPU ran out of memory or failed to load it. "
              "To skip the GPU attempt, set Layers on the GPU to 0")
    assert [_served(launch) for launch in launches] == ["-1", "0"]
    assert launches[1]["cmd"] == [part if index != launches[0]["cmd"].index("--n_gpu_layers") + 1 else "0"
                                  for index, part in enumerate(launches[0]["cmd"])]
    assert (status["status"], status["error"], status["gpu"]) == ("loading", None, {"layers": 0, "note": reason})
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1, proc=first)  # the GPU start's late health wait
    assert len(launches) == 2 and manager._launch_settings["LOCAL_MODEL_N_GPU_LAYERS"] == -1
    if processor_start == "ready":
        manager._proc.poll = lambda: None
        monkeypatch.setattr(manager, "health_check", _ready_health())
        monkeypatch.setattr(server_process, "record_service_binding", lambda *args, **kwargs: None)
        local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
        status = manager.status_dict()
        assert (status["status"], status["gpu"]) == ("ready", {"layers": 0, "note": reason})
        saved = {"LOCAL_MODEL_PORT": 8123, "LOCAL_MODEL_N_GPU_LAYERS": -1, "LOCAL_MODEL_CONTEXT_LENGTH": 80000}
        assert manager.settings_application(saved)["pending_keys"] == []
        manager._proc = None
    else:
        status = manager.status_dict()
        assert len(launches) == 2 and status["status"] == "error"
        assert status["error"] == "Server process exited during startup (code 1)", status["error"]


@pytest.mark.parametrize("layers, panic", [(12, False), (-1, True)])
def test_an_owners_number_or_a_panic_never_starts_it_again_on_the_processor(monkeypatch, layers, panic):
    """A number of GPU layers the owner saved keeps r2's answer, the error with where to change it; after Panic an
    ended start stays ended."""
    manager, launches, _probes = _launch(monkeypatch, n_gpu_layers=layers, exits=True)
    manager._stderr_buf, manager._panic_requested = _GPU_LOG, panic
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


# --- r5: CONFIG_FILE, a start that never becomes ready, one launch at a time, readiness of this start's own server ---

def _on_loop() -> bool:
    import asyncio

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _ready_health(name="/models/fixture.gguf"):
    return lambda: {"ok": True, "model_name": name, "context_length": 0}


@pytest.mark.parametrize("config, port, window", [
    ({"port": 8124, "models": [{"model": "/models/other.gguf", "n_gpu_layers": 17, "n_ctx": 32768}]}, 8124, 32768),
    ({"models": [{"model": "/models/other.gguf"}]}, 8000, 0),  # the vendor's port and a window it does not name
    (None, 8123, 0),  # a file that cannot be read
])
def test_a_config_file_sets_the_server_so_no_processor_window_or_retry_is_claimed(monkeypatch, tmp_path, config,
                                                                                 port, window):
    """llama-cpp-python 0.3.38 takes every server and model setting from a non-empty ``CONFIG_FILE`` and ignores the
    command line (Astra r4 C2): its GPU layers are not this manager's to state, check or retry, and its window is
    confirmed only as the file names it. The status says the file sets them, and why the window is unconfirmed."""
    monkeypatch.delenv("OUROBOROS_IN_WORKER", raising=False)
    path = tmp_path / "llama.json"
    if config is not None:
        path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv("CONFIG_FILE", str(path))
    manager, launches, probes = _launch(monkeypatch)
    assert probes == [local_model.RUNTIME_PROBE]  # no GPU check
    gpu = manager.status_dict()["gpu"]
    assert gpu["layers"] is None and gpu["note"].startswith("the server's CONFIG_FILE sets its GPU layers and window")
    assert ("the window is not confirmed" in gpu["note"]) is not bool(window)
    cmd = launches[0]["cmd"]
    assert (cmd[cmd.index("--n_ctx") + 1] if "--n_ctx" in cmd else None) == (str(window) if window else None)
    assert manager.port == port and manager._serving_context_length == window
    manager._status = "ready"  # as its health would make it
    evidence = manager.serving_context_evidence()
    assert (evidence["confirmed"], evidence["context_window"]) == (bool(window), window or None)
    manager._status, manager._stderr_buf = "loading", _GPU_LOG
    manager._proc.poll, manager._proc.returncode = (lambda: 1), 1
    assert manager.status_dict()["status"] == "error" and len(launches) == 1  # never a processor start


def test_a_program_already_on_the_port_is_refused_before_anything_starts(monkeypatch):
    """A server already listening on the port would answer this start's health check (Astra r4 C5): the start names
    the port and where to change it, and starts no process."""
    import socket

    started = []
    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{
        **vars(subprocess), "Popen": lambda cmd, **kwargs: started.append(cmd)}))
    monkeypatch.setattr(local_model, "_run_runtime_probe", lambda script=local_model.RUNTIME_PROBE: _answer()())
    manager = local_model.LocalModelManager()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        assert local_model.port_answers(port)
        with pytest.raises(RuntimeError, match=f"Another program already answers on port {port}"):
            manager.start_server("/models/fixture.gguf", port=port, n_gpu_layers=-1, n_ctx=80000)
    status = manager.status_dict()
    assert started == [] and status["status"] == "error" and "Local model → More → Port" in status["error"]
    assert not local_model.port_answers(port)  # nothing listens there any more


@pytest.mark.parametrize("alias", ["", "fixture-alias"])
def test_only_this_starts_own_model_on_the_port_is_readiness(monkeypatch, alias):
    """A program that begins answering on the port while this server loads names its own model in /v1/models: that
    is no readiness (Astra r4 C5). The start ends with the port named and its process stopped, and no window is
    confirmed. The server this start launched names its ``--model``, or the ``MODEL_ALIAS`` its environment sets."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    from ouroboros import server_process

    class Other(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"data": [{"id": "someone-else.gguf"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    monkeypatch.delenv("OUROBOROS_IN_WORKER", raising=False)
    if alias:
        monkeypatch.setenv("model_alias", alias)  # the vendor reads it in any letter case
    other = ThreadingHTTPServer(("127.0.0.1", 0), Other)
    thread = threading.Thread(target=other.serve_forever, daemon=True)
    thread.start()
    try:
        manager, _launches, _probes = _launch(monkeypatch, port=other.server_port)
        proc, ended = manager._proc, []
        monkeypatch.setattr(local_model, "terminate_process_tree", lambda child: ended.append(child))
        local_model.LocalModelManager._wait_for_healthy(manager, timeout=5)
        status = manager.status_dict()
        assert status["status"] == "error" and manager._proc is None and ended == [proc], status
        assert f"Another program answers on port {other.server_port}" in status["error"]
        assert "someone-else.gguf" in status["error"] and not manager.serving_context_evidence()["confirmed"]
    finally:
        other.shutdown()
        other.server_close()
        thread.join(5)
    manager, _launches, _probes = _launch(monkeypatch)
    monkeypatch.setattr(manager, "health_check", _ready_health(alias or "/models/fixture.gguf"))
    monkeypatch.setattr(server_process, "record_service_binding", lambda *args, **kwargs: None)
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    assert manager.status_dict()["status"] == "ready"
    manager._proc = None


def test_a_start_that_never_becomes_ready_is_stopped_with_its_reason_and_frees_the_next(monkeypatch):
    """The health wait's limit is a definite end of this start's own process (Astra r4 C3, Opus r4 5): the process is
    stopped, the error says why and what to do next, and the next Start is free (no "already running")."""
    manager, _launches, _probes = _launch(monkeypatch)
    proc, ended = manager._proc, []
    monkeypatch.setattr(local_model, "terminate_process_tree", lambda child: ended.append(child))

    def not_listening():
        raise ConnectionError("not listening")

    monkeypatch.setattr(manager, "health_check", not_listening)
    local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
    status = manager.status_dict()
    assert status["status"] == "error" and ended == [proc] and manager._proc is None, status
    assert "did not become ready within 1 seconds, so it was stopped" in status["error"]
    assert "Start it again" in status["error"]
    assert manager.begin_launch()
    manager.end_launch()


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
    status = manager.status_dict()
    assert status["status"] == "error" and "Cannot allocate memory" in status["error"] and manager._proc is None
    assert status["gpu"]["note"].startswith("the GPU ran out of memory") is (where == "processor start")


@pytest.mark.parametrize("code, log, again", [
    (1, _GPU_LOG, True),
    (1, b"llama_model_load: error loading model: unknown model architecture: 'fixture'\n", False),
    (-9, b"", True),  # killed by a signal, as an out-of-memory kill ends it
    (0xC0000005, b"", True),  # a Windows access violation
])
def test_only_the_gpus_failure_starts_an_auto_start_again_on_the_processor(monkeypatch, code, log, again):
    """Opus r4 advisory 1: an end that is not the GPU's (an unknown architecture, a busy port) keeps its own error
    instead of loading the model a second time; a failure the log names, or a crash, gets the one processor start."""
    manager, launches, _probes = _launch(monkeypatch, exits=True)
    manager._proc.returncode, manager._stderr_buf = code, log
    status = manager.status_dict()
    assert len(launches) == (2 if again else 1) and status["status"] == ("loading" if again else "error"), status


def test_a_failed_gpu_start_sends_the_same_model_and_window_straight_to_the_processor(monkeypatch):
    """Opus r4 advisory 2: once Auto's GPU start failed, the next start with that model file and window runs no GPU
    check, starts on the processor and says why in the owner's words; another window tries the GPU again."""
    manager, launches, probes = _launch(monkeypatch, exits=True, runtime_checked=True)
    manager._stderr_buf = _GPU_LOG
    manager.status_dict()  # the processor start after the GPU failure
    manager._proc = None
    probes.clear()
    manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=-1, n_ctx=80000, runtime_checked=True)
    assert _served(launches[-1]) == "0" and probes == []
    assert manager._gpu_note.startswith("its GPU start with this model file and window failed earlier")
    manager._proc = None
    manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=-1, n_ctx=65536, runtime_checked=True)
    assert _served(launches[-1]) == "-1" and probes == [local_model.GPU_PROBE]
    manager._proc = None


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
    manager._status = "ready"
    proc.poll, proc.returncode = (lambda: -6), -6
    status = manager.status_dict()
    os.close(write_end)
    drain.join(5)
    proc.stderr.close()
    assert status["error"] == "Server exited with code -6: GGML_ASSERT: ggml-metal.m:1234: failed", status


def test_one_launch_at_a_time_from_start_and_autostart(monkeypatch):
    """Astra r4 C4: Start and autostart hold the one launch from before the download, so another Start while one is
    held or a model loads or runs is refused before any download, and autostart starts nothing; a refused Start never
    turns a ready model into a download."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.models import api_local_model_start
    from ouroboros.local_model_autostart import auto_start_local_model

    manager, downloads, started = local_model.LocalModelManager(), [], []
    monkeypatch.setattr(manager, "check_runtime", lambda: True)
    monkeypatch.setattr(manager, "download_model", lambda source, filename: downloads.append(source) or source)
    monkeypatch.setattr(manager, "start_server", lambda path, **kwargs: started.append(path) or loops.append(_on_loop()))
    loops = []
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    app = Starlette(routes=[Route("/api/local-model/start", api_local_model_start, methods=["POST"])])
    body = {"source": "/models/fixture.gguf"}
    with TestClient(app) as client:
        assert manager.begin_launch() and not manager.begin_launch()  # held: a download may be under way
        refused = client.post("/api/local-model/start", json=body)
        auto_start_local_model({"LOCAL_MODEL_SOURCE": "/models/fixture.gguf"})
        assert refused.status_code == 409 and "already starting or running" in refused.json()["error"]
        assert downloads == [] and started == []
        manager.end_launch()
        assert client.post("/api/local-model/start", json=body).status_code == 200
        assert downloads == started == ["/models/fixture.gguf"] and manager.begin_launch()  # released after it
        assert loops == [False], "the GPU check a start runs (up to 15 s) is never on the event loop"
        manager.end_launch()
        for status in ("loading", "ready"):
            manager._status, manager._proc = status, SimpleNamespace(poll=lambda: None)
            assert client.post("/api/local-model/start", json=body).status_code == 409
            auto_start_local_model({"LOCAL_MODEL_SOURCE": "/models/fixture.gguf"})
            assert manager._status == status and len(downloads) == 1
    manager._proc = None


def test_the_status_read_records_an_end_and_its_processor_start_off_the_event_loop(monkeypatch):
    """Opus r4 advisory 3, Neon r4 5: the status read is where an ended Auto start is recorded and its processor start
    begins (a pipe drain of up to 0.5 s, a process start); the gateway does it in a worker thread."""
    import asyncio

    from ouroboros.gateway import models

    manager, launches, _probes = _launch(monkeypatch, exits=True)
    manager._stderr_buf, seen = _GPU_LOG, []
    record = manager._record_process_exit
    monkeypatch.setattr(manager, "_record_process_exit", lambda proc: seen.append(_on_loop()) or record(proc))
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    monkeypatch.setattr(models, "load_settings", dict)
    answer = json.loads(asyncio.run(models.api_local_model_status(SimpleNamespace())).body)
    assert seen and not any(seen), seen  # each record (the stand-in processor start ends too) ran off the loop
    assert len(launches) == 2 and answer["gpu"]["note"].startswith("the GPU ran out of memory"), answer
