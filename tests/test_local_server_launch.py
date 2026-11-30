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
    monkeypatch.setattr(manager, "_wait_for_healthy", gated)
    monkeypatch.setattr(manager, "health_check", not_listening)
    manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=12, n_ctx=80000)  # the owner's number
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
        self.body = body

    async def json(self):
        return self.body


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
        model = tmp_path / "other.gguf"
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
    model = tmp_path / "other.gguf"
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
    status = manager.status_dict()
    assert status["status"] == "error" and bindings == [] and not manager.serving_context_evidence()["confirmed"]
    proc.poll, proc.wait = (lambda: -9), (lambda timeout=None: -9)
    answer = asyncio.run(models.api_local_model_stop(SimpleNamespace()))
    assert json.loads(answer.body) == {"status": "stopped"} and manager.status_dict()["status"] == "offline"
