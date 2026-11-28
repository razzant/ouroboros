"""The managed launch of the built-in llama-cpp server: last-position logits unless its environment chooses, and every
layer on a GPU the runtime reports unless the owner saved a number.

Keyless and model-free: ``Popen`` records instead of starting a process, the runtime probe is a stand-in (or the real
probe text run against a stand-in ``llama_cpp`` package), and no model file is read.
"""
import os
import pathlib
import subprocess
from types import SimpleNamespace

import pytest

from ouroboros import local_model, local_model_server

_LOGITS_SETTINGS = ("logits_all", "draft_model", "config_file")
_REPO = str(pathlib.Path(local_model.__file__).resolve().parent.parent)


def _clear_logits_settings(monkeypatch):
    for key in [key for key in os.environ if key.lower() in _LOGITS_SETTINGS]:
        monkeypatch.delenv(key)


def _launch(monkeypatch, *, probe_stdout="gpu_offload=1\n", n_gpu_layers=-1, exits=False):
    """``start_server`` with a recording ``Popen`` and a runtime probe that printed ``probe_stdout``: the manager and
    every argv and child environment it would start a server with."""
    launches = []

    def popen(cmd, **kwargs):  # no process starts; the stand-in has no pid, so nothing can signal one
        launches.append({"cmd": list(cmd), "env": dict(kwargs["env"])})
        return SimpleNamespace(poll=lambda: 1 if exits else None, returncode=1 if exits else None)

    monkeypatch.setattr(local_model, "subprocess", SimpleNamespace(**{**vars(subprocess), "Popen": popen}))
    monkeypatch.setattr(local_model, "_run_runtime_probe",
                        lambda: subprocess.CompletedProcess(["python"], 0, probe_stdout, ""))
    manager = local_model.LocalModelManager()
    for name in ("_drain_stderr", "_wait_for_healthy"):
        monkeypatch.setattr(manager, name, lambda: None)
    process_environment = dict(os.environ)
    manager.start_server("/models/fixture.gguf", port=8123, n_gpu_layers=n_gpu_layers, n_ctx=80000)
    assert dict(os.environ) == process_environment  # only the child's copy carries the default
    return manager, launches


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
            _manager, launches = _launch(patch)
            [launch] = launches
            env = launch["env"]
            assert {key.lower(): value for key, value in env.items() if key.lower() in _LOGITS_SETTINGS} == child
            assert not [argument for argument in launch["cmd"]
                        if argument.startswith(("--logits_all", "--draft_model", "--config"))]
            assert env["PYTHONPATH"].split(os.pathsep)[0] == _REPO  # the child still imports this tree's server


def test_the_launch_serves_the_default_per_runtime_and_an_owner_number_as_written(monkeypatch):
    """-1, the default, offloads every layer where the probe saw a GPU, and stays on the processor (0) on a build that
    reports none or says nothing; a saved number, 0 included, is launched as written on either build. The applied
    settings keep the configured value, so Settings reports no pending restart for it."""
    cases = [
        ("gpu_offload=1\n", -1, "-1"),
        ("gpu_offload=0\n", -1, "0"),
        ("", -1, "0"),  # a runtime whose probe prints nothing (an older build, a failed query)
        ("gpu_offload=1\n", 0, "0"),
        ("gpu_offload=1\n", 12, "12"),
        ("gpu_offload=0\n", 12, "12"),
    ]
    for probe_stdout, configured, served in cases:
        with monkeypatch.context() as patch:
            manager, [launch] = _launch(patch, probe_stdout=probe_stdout, n_gpu_layers=configured)
            assert _served(launch) == served, (probe_stdout, configured)
            assert manager._launch_settings["LOCAL_MODEL_N_GPU_LAYERS"] == configured
            line = " ".join(launch["cmd"])  # the published binding still reads the model, port and window
            assert local_model._SERVING_CONTEXT_ARGV_RE.search(line).group(1) == "80000"
            assert local_model._SERVING_MODEL_ARGV_RE.search(line).groups() == ("/models/fixture.gguf", "8123")
            manager._proc = None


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


def test_a_gpu_launch_that_dies_while_loading_names_the_processor_setting_and_is_not_retried(monkeypatch):
    """A server that offloaded layers and exited while starting says how to run it on the processor; a processor
    launch says nothing of the GPU. Neither is relaunched by itself."""
    for probe_stdout, hinted in (("gpu_offload=1\n", True), ("gpu_offload=0\n", False)):
        with monkeypatch.context() as patch:
            manager, launches = _launch(patch, probe_stdout=probe_stdout, exits=True)
            manager._stderr_buf = b"ggml_metal: failed to allocate buffer\nValueError: Failed to load model from file"
            local_model.LocalModelManager._wait_for_healthy(manager, timeout=1)
            status = manager.status_dict()
            assert status["status"] == "error" and len(launches) == 1
            assert "failed to allocate buffer" in status["error"]
            assert ("set Layers on the GPU to 0" in status["error"]) is hinted, status["error"]


def test_the_runtime_probe_reports_gpu_offload_without_failing_an_older_build(monkeypatch, tmp_path):
    """The real probe text against a stand-in ``llama_cpp``: a build that reports a GPU says so; one that reports none,
    lacks the query or fails it still passes the runtime check and reads as no GPU; a broken import still fails."""
    cases = [
        ("def llama_supports_gpu_offload():\n    return True\n", True, True),
        ("def llama_supports_gpu_offload():\n    return False\n", True, False),
        ("", True, False),
        ("def llama_supports_gpu_offload():\n    raise OSError('no backend')\n", True, False),
        ("raise ImportError('broken runtime')\n", False, False),
    ]
    for index, (package, importable, gpu) in enumerate(cases):
        root = tmp_path / f"runtime{index}"
        (root / "llama_cpp" / "server").mkdir(parents=True)
        (root / "llama_cpp" / "__init__.py").write_text(package, encoding="utf-8")
        (root / "llama_cpp" / "server" / "__init__.py").write_text("", encoding="utf-8")
        (root / "llama_cpp" / "server" / "app.py").write_text("", encoding="utf-8")
        monkeypatch.setenv("PYTHONPATH", str(root))
        probe = local_model._run_runtime_probe()
        assert (probe.returncode == 0) is importable, (index, probe.stderr)
        assert ("gpu_offload=1" in probe.stdout.split()) is gpu, (index, probe.stdout)
        assert local_model_server.served_gpu_layers(-1, probe.stdout) == (-1 if gpu else 0)
