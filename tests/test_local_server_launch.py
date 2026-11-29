"""The managed launch of the built-in llama-cpp server: last-position logits unless its environment chooses, every
layer on a GPU the runtime reports unless the owner saved a number, and one honest record of a server that ended.

Keyless and model-free: ``Popen`` records instead of starting a process, the runtime and GPU probes are stand-ins (or
the real probe texts run against a stand-in ``llama_cpp`` package), and no model file is read.
"""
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


def _answer(stdout="gpu_offload=1\n", returncode=0):
    return lambda: subprocess.CompletedProcess(["python"], returncode, stdout, "")


def _launch(monkeypatch, *, gpu=_answer(), n_gpu_layers=-1, exits=False, runtime_checked=False):
    """``start_server`` with a recording ``Popen``; the import probe passes and the GPU probe answers ``gpu()`` (or
    raises). The manager, every launch it made and every probe script it ran."""
    launches, probes = [], []

    def popen(cmd, **kwargs):  # no process starts; the stand-in has no pid, so nothing can signal one
        launches.append({"cmd": list(cmd), "env": dict(kwargs["env"])})
        return SimpleNamespace(poll=lambda: 1 if exits else None, returncode=1 if exits else None, stderr=None)

    def run_probe(script=local_model.RUNTIME_PROBE):
        probes.append(script)
        if script == getattr(local_model, "GPU_PROBE", None):
            return gpu()
        return subprocess.CompletedProcess(["python"], 0, "", "")

    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": popen}))
    monkeypatch.setattr(local_model, "_run_runtime_probe", run_probe)
    manager = local_model.LocalModelManager()
    for name in ("_drain_stderr", "_wait_for_healthy"):
        monkeypatch.setattr(manager, name, lambda: None)
    process_environment = dict(os.environ)
    extra = {"runtime_checked": True} if runtime_checked else {}
    manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=n_gpu_layers, n_ctx=80000, **extra)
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
        8766, -1, 65536)
    assert local_model.local_model_settings({"LOCAL_MODEL_N_GPU_LAYERS": "0"})["LOCAL_MODEL_N_GPU_LAYERS"] == 0
    local = {"TOTAL_BUDGET": 10, "OUROBOROS_PER_TASK_COST_USD": 20, "LOCAL_MODEL_SOURCE": "org/model-GGUF",
             "LOCAL_MODEL_FILENAME": "model.gguf", "LOCAL_MODEL_CONTEXT_LENGTH": 16384, "LOCAL_MODEL_CHAT_FORMAT": "",
             "LOCAL_ROUTING_MODE": "all", "OUROBOROS_MODEL": "openai::gpt-5.5", "OUROBOROS_MODEL_HEAVY": "openai::gpt-5.5",
             "OUROBOROS_MODEL_LIGHT": "openai::gpt-5.5-mini", "OUROBOROS_MODEL_FALLBACKS": "openai::gpt-5.5-mini"}
    prepared, error = prepare_onboarding_settings({**local, "LOCAL_MODEL_N_GPU_LAYERS": ""}, {})
    assert error is None and prepared["LOCAL_MODEL_N_GPU_LAYERS"] == -1
    assert prepare_onboarding_settings({**local, "LOCAL_MODEL_N_GPU_LAYERS": "many"}, {})[1]  # a typo stays an error

    started = []
    manager = SimpleNamespace(is_running=False, check_runtime=lambda: True,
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
    manager = SimpleNamespace(is_running=False, check_runtime=lambda: True,
                              download_model=lambda source, filename: "/models/fixture.gguf",
                              start_server=lambda path, **kwargs: started.append(kwargs))
    monkeypatch.setattr(local_model, "get_manager", lambda: manager)
    auto_start_local_model({"LOCAL_MODEL_SOURCE": "/models/fixture.gguf"})
    assert [launch["n_gpu_layers"] for launch in started] == [-1]


def test_a_start_that_ends_names_its_log_and_offers_fewer_layers_only_for_a_memory_or_gpu_failure(monkeypatch):
    """A start that offloaded layers and whose log reports a memory or GPU failure says where to put fewer layers or
    0, in Settings and in setup; any other end, and a processor start, keep only their own words. Nothing relaunches."""
    unrelated = b"llama_model_load: error loading model: unknown model architecture: 'fixture'\n"
    for gpu, log, hinted in ((_answer(), _GPU_LOG, True), (_answer(), unrelated, False),
                             (_answer("gpu_offload=0\n"), _GPU_LOG, False)):
        with monkeypatch.context() as patch:
            manager, launches, _probes = _launch(patch, gpu=gpu, exits=True)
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
    manager, _launches, _probes = _launch(monkeypatch)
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
    monkeypatch.setattr(manager, "health_check", lambda: {"ok": True, "model_name": "fixture", "context_length": 0})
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
