"""Self-pin of the root conftest's first-import binding guard (#5071, #5115, #5086): a product module that names a
replaceable class as a base, or imports a replaceable function by name, keeps what stood at its source at its first
import. The guard (tests/conftest.py) imports those modules, and builds the work engine's cached gateway class, once
per test process before any test replaces a name. This file imports none of those modules at collection.
The tests check the class, function and data-root bindings through test-local replacements."""
from __future__ import annotations

import importlib.util
import sys

import pytest

from ouroboros import execution_domain, task_results
from ouroboros.gateway import host_service
from ouroboros.gateways import claudexor

_DOORS = ("ouroboros.gateway.host_call", "ouroboros.gateway.host_notify", "ouroboros.gateway.host_project_notice",
          "ouroboros.gateway.host_sign_in")
_PARK = "supervisor.park_confirmation"  # writes a park's own card with the write_task_result it bound (#5199)
_SERVER_PROCESS = "ouroboros.server_process"


def test_every_test_runs_under_the_binding_guard(request):
    assert "_first_import_binders_bind_the_real_names" in request.fixturenames


def test_the_bindings_stay_real_through_a_tests_replacement_and_after_it(
        monkeypatch, _first_import_binders_bind_the_real_names):
    binders = _first_import_binders_bind_the_real_names  # the list the guard imported, as the guard yields it
    real_gateway, real_auth = claudexor.ClaudexorGateway, host_service._authenticated
    real_writer = task_results.write_task_result
    assert (real_gateway.__module__, real_gateway.__qualname__) == ("ouroboros.gateways.claudexor", "ClaudexorGateway")
    assert (real_auth.__module__, real_auth.__qualname__) == ("ouroboros.gateway.host_service", "_authenticated")
    assert (real_writer.__module__, real_writer.__qualname__) == ("ouroboros.task_results", "write_task_result")
    expected = {"ouroboros.remote_engines", *_DOORS, _PARK}
    if importlib.util.find_spec("uvicorn") is not None:
        expected.add(_SERVER_PROCESS)
    assert set(binders) == expected
    # Already imported before this test began: a first import below would run under the stand-ins.
    assert [name for name in binders if name not in sys.modules] == []
    assert execution_domain._work_gateway_class.cache_info().currsize == 1

    def bound():  # the direct bases of both gateway classes and the four doors' bindings
        remote = sys.modules["ouroboros.remote_engines"].RemoteEngineGateway
        return (real_gateway in remote.__bases__, execution_domain._work_gateway_class().__bases__,
                [sys.modules[name]._authenticated for name in _DOORS])

    def park_writer():  # the writer a park's own card goes through
        return sys.modules[_PARK].write_task_result

    class StandInGateway:  # a class stand-in: a class statement under it would succeed and inherit it silently
        pass

    async def stand_in_auth(*_args, **_kwargs):
        raise AssertionError("a test's stand-in answered a real door")

    def stand_in_writer(*_args, **_kwargs):  # as the failing-write tests replace it
        raise OSError("a test's stand-in wrote a park's card")

    real = (True, (real_gateway,), [real_auth] * len(_DOORS))
    assert park_writer() is real_writer  # before the replacement
    with monkeypatch.context() as patch:
        patch.setattr(claudexor, "ClaudexorGateway", StandInGateway)
        patch.setattr(host_service, "_authenticated", stand_in_auth)
        patch.setattr(task_results, "write_task_result", stand_in_writer)
        for name in binders:  # the lazy imports a test under these stand-ins makes
            importlib.import_module(name)
        assert bound() == real
        assert task_results.write_task_result is stand_in_writer and park_writer() is real_writer
    assert claudexor.ClaudexorGateway is real_gateway and host_service._authenticated is real_auth
    assert task_results.write_task_result is real_writer and park_writer() is real_writer
    assert bound() == real


def test_a_tests_data_override_cannot_bind_the_server_to_that_tests_root(
        monkeypatch, tmp_path, _first_import_binders_bind_the_real_names):
    """The first /api/state read can import liveness while its test has overridden the data root (#5069)."""
    if importlib.util.find_spec("uvicorn") is None:
        pytest.skip("the minimal nested test interpreter has no uvicorn")
    from ouroboros import config, launch_roots

    session_root = config.DATA_DIR
    assert _SERVER_PROCESS in _first_import_binders_bind_the_real_names
    assert sys.modules[_SERVER_PROCESS].DATA_DIR == session_root
    with monkeypatch.context() as patch:
        patch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
        assert launch_roots.data_dir() == tmp_path != session_root
        liveness = importlib.import_module("ouroboros.server_liveness")
        assert liveness.DATA_DIR == session_root

    from ouroboros import server_restart

    assert server_restart.DATA_DIR == session_root
