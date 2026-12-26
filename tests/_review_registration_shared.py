"""One review session that registers its folder, on an engine that archives the run once that registration goes.

Shared by the suites of the delivered session and of the registration's lifetime.
"""
import json

import pytest

from ouroboros.review_substrate import run_review_request
from tests._review_session_route_shared import FakeLLM, _agent_request, _agent_slot, _terminal_detail


@pytest.fixture
def registered_review(fake_route, monkeypatch):
    """A release archives this project's runs, including their detail and artifact routes."""
    from tests._bound_registration import StartRegistry, enable_start_registry
    from tests._terminal_answer_pair import ANNOUNCED, B_PATH, LABEL, meta, opted, permanent

    enable_start_registry(monkeypatch, fake_route)
    fake_route.project_unregistered = True
    engine = fake_route()
    monkeypatch.setattr("ouroboros.claudexor_daemon.ensure_owned_gateway", lambda: engine)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda **kw: engine)
    engine.operations = lambda **kw: [*StartRegistry.operations(engine), *ANNOUNCED]
    start = engine.start_run
    engine.start_run = lambda *a, **kw: {**start(*a, **kw), "storeId": engine.store_identity}
    engine.final = json.dumps([LABEL])
    fake_route.detail = _terminal_detail(engine.final)
    fake_route.detail["summary"]["id"] = "run-1"
    fake_route.detail["primaryOutput"] = meta(B_PATH, engine.final)
    engine.earlier, engine.reads, engine.errors = None, [], {}
    ordinary = engine.get_run

    def read(what, run_id):
        engine.reads.append(what)
        if engine.removals:
            raise permanent("archived run")
        if what in engine.errors:
            raise engine.errors[what]
        if what == "earlier":
            return opted(ordinary(run_id), engine.earlier)
        return ordinary(run_id) if what == "detail" else engine.files[what]

    engine.get_run = lambda rid, **kw: read("detail", rid)
    engine.get_run_with_earlier_output = lambda rid, **kw: read("earlier", rid)
    engine.get_run_artifact = lambda rid, path, **kw: read(path, rid)
    engine.files = {B_PATH: engine.final.encode()}
    return engine


def _review_once(root, task_id="t-agent", surface="result_review"):
    request, slot = _agent_request(surface=surface, task_id=task_id, retry_key="one-review"), _agent_slot()
    llm = FakeLLM()
    [actor] = run_review_request(request, slots=[slot], drive_root=root, llm=llm).actors
    assert not llm.calls
    return request, slot, actor
