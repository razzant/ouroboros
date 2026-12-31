"""Model routers and the host's model and source calls for extensions (PluginAPI 2.8).

A Hub router chooses the model for one work from that work's
own sources, and any extension may combine its own code with the model the owner bound to it, through the core and
without a key. The fixtures are only the routing policy's seam (``routing_policy``: its revision, the owner's binding
and its dispatch guard) and the provider send; the extensions are real, loaded by the loader in both execution modes.
Covered: the wire's checks, a router's registration and Settings rows, a dispatch in which the router reads its work and
asks its model (over the per-call child's host-call channel out of process), the owner's policy and consent read again
for every call, every page and the answer, ``get_stop_state``, Stop (also once the model slot is held and before the
physical send), deadline and unload, the boundary of what a router can read and receive, host calls refused outside the
call itself, an ordinary tool's calls through the real source reader, the paid send composed inside the policy's
dispatch seam, and the codes a failed send reaches an extension with.
"""
from __future__ import annotations

import contextlib
import contextvars
import io
import json
import pathlib
import struct
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from ouroboros import extension_routing as routing
from ouroboros import routing_policy, work_sources
from ouroboros.contracts import model_routing as wire
from ouroboros.contracts.plugin_api import HOST_CALL_CODES, ExtensionRegistrationError, HostCallError
from ouroboros.extension_surface_names import extension_surface_name
from ouroboros.tools.registry import ToolContext
from tests._extension_loader_shared import _add_fake_native_dep, _mark_isolated_deps_installed, _prepare_extension
from tests._extension_loader_shared import _clear_loader_state as _clear_loader_state  # autouse loader isolation

OPEN_WORK_SOURCES = work_sources.open_work_sources  # the real reader, before a fixture stands in for it
PLUGIN_DISPATCH = routing_policy.plugin_dispatch
REPO = pathlib.Path(__file__).resolve().parents[1]
SKILL = "picker"
ROUTER = f"{SKILL}:probe"
TOOL = extension_surface_name(SKILL, "ask")
ALL = ["tool", "model_router", "ask_model", "read_sources"]
API = 'plugin_api: "2.8"\n'
BINDING = {"model": "test/fast", "use_local": False, "reads": ["conversation", "decisions"]}
RECIPIENT = {"local": "fixture-default"}
ASK = ["ask_model", {"messages": [{"role": "system", "content": "Answer with one option id."},
                                  {"role": "user", "content": "Summarise the attached notes"}], "max_tokens": 16}]
READ_WORK = ["read_source", {"ref": "work"}]
MEMORY = ["read_memory", {"operation": "changes"}]

# One plugin for every case: its router and its tool run the host calls a plan names and report each outcome.
PLUGIN = '''import json
import pathlib
import time


def _run(api, plan):
    gate = plan.get("gate")
    while gate and not pathlib.Path(gate).exists():
        time.sleep(0.02)
    outcomes = []
    if plan.get("stop_state"):  # before its first host call
        outcomes.append(["stop_state", api.get_stop_state()["status"]])
    if plan.get("stop"):  # the owner presses Stop while this call runs
        from ouroboros.cancel_intents import request_cancel
        request_cancel(plan["stop"], "root", reason="owner Stop", source="test", requested_stop_policy="immediate")
        if plan.get("stop_state"):
            outcomes.append(["stop_state", api.get_stop_state()["status"]])
    for op, args in plan.get("calls", []):
        try:
            if op == "ask_model":
                answer = api.ask_model(**args)
                outcomes.append(["ok", answer["text"], answer["model"], answer["truncated"]])
            elif op == "follow":  # a page whole, then every source it names
                page = api.read_source(**args)
                outcomes.append(["page", page])
                for ref in page["refs"]:
                    outcomes.append(["page", api.read_source(ref)])
            elif op == "read_memory":  # the installation's whole memory, the legacy 2.1 read
                outcomes.append(["memory", api.read_memory(**args)["operation"]])
            else:
                page = api.read_source(**args)
                outcomes.append(["ok", page["ref"], page["text"], page.get("previous")])
                if "after_page" in plan:
                    ready, resume = map(pathlib.Path, plan["after_page"])
                    ready.write_text("true")
                    while not resume.exists():
                        time.sleep(0.02)
        except Exception as exc:
            if plan.get("raise_host_error"):
                raise
            detail = [str(exc)] if plan.get("report_error_message") else []
            outcomes.append([type(exc).__name__, getattr(exc, "code", None), *detail])
    if plan.get("record"):
        pathlib.Path(plan["record"]).write_text(json.dumps(outcomes))
    print("an extension's own print never enters the host-call channel")
    return outcomes


def register(api):
    def probe(request):
        plan = json.loads(request["rules"])
        outcomes = _run(api, plan)
        answer = plan.get("answer", "fast")
        if answer == "raise":
            raise RuntimeError("the router failed")
        return None if answer == "abstain" else {"option": answer, "reason": json.dumps(outcomes)}

    def ask(ctx, plan="{}"):
        return json.dumps(_run(api, json.loads(plan)))

    api.register_model_router("probe", probe, title="Probe", description="Runs the host calls it is given.",
                              timeout_sec=45)  # its window counts its child's start: ample under a loaded run
    api.register_tool("ask", ask, description="Runs the host calls it is given.",
                      schema={"type": "object", "properties": {"plan": {"type": "string"}}})
'''

# A router that declares no ``read_sources``: what it may do and receive at ``register`` and in its call.
EAGER = '''import json
import pathlib

RECORD = pathlib.Path(@RECORD@)


def _try(api):
    seen = []
    for call in (lambda: api.ask_model([{"role": "user", "content": "hi"}]), lambda: api.read_source("work")):
        try:
            call()
            seen.append("answered")
        except Exception as exc:
            seen.append(getattr(exc, "code", type(exc).__name__))
    return seen + [api.get_stop_state()["status"]]


def register(api):
    with RECORD.open("a") as out:
        out.write(json.dumps(["register"] + _try(api)) + "\\n")

    def probe(request):
        with RECORD.open("a") as out:
            out.write(json.dumps(["call"] + _try(api)) + "\\n")
            out.write(json.dumps(["request", request]) + "\\n")
        return {"option": "fast", "reason": ""}

    api.register_model_router("probe", probe, title="Probe", timeout_sec=60)
'''


class Sources:
    """One work's source object as ``work_sources`` hands it to the host: the only thing a router reads."""

    PAGES = {
        "work": {"kind": "work", "author": "owner", "text": "Summarise the attached notes", "previous": None},
        "conversation:1": {"kind": "conversation", "author": "", "text": "[]", "previous": "conversation:2"},
    }

    def __init__(self, on_read=None):
        self.reads, self.on_read = [], on_read

    def read_source(self, ref, *, start=0, limit=None):
        self.reads.append([ref, start, limit])
        if self.on_read is not None:  # what happens elsewhere while this page is read
            self.on_read(ref)
        page = self.PAGES.get(ref)
        if page is None:
            raise ValueError("not_found", f"no source {ref!r} in this work")
        return {"ref": ref, "ts": "2026-12-20T10:00:00+00:00", "complete": True, "next": None, "refs": [], **page}


@pytest.fixture
def policy(monkeypatch):
    """The owner's routing policy as the host reads it, recorded; the dispatch guard records what it guarded.
    ``vanish[(skill, router)] = n``: the owner's binding reads as gone for the next ``n`` reads."""
    from ouroboros import routing_policy

    state = SimpleNamespace(revision="rev-1", bindings={(ROUTER, True): dict(BINDING)}, recipients={}, vanish={}, events=[],
                            opened=[], on_read=None)

    def ask_binding(skill, *, router=False, settings=None):
        if state.vanish.get((skill, router)):
            state.vanish[(skill, router)] -= 1
            return None
        return state.bindings.get((skill, router))

    monkeypatch.setattr(routing_policy, "policy_revision", lambda settings=None: state.revision)
    monkeypatch.setattr(routing_policy, "ask_binding", ask_binding)

    def ask_grant(skill, *, router=False, settings=None, generation=None):
        route = ask_binding(skill, router=router, settings=settings)
        return (route, state.recipients.get((skill, router), RECIPIENT)) if route is not None else (None, None)

    monkeypatch.setattr(routing_policy, "ask_grant", ask_grant)

    @contextlib.contextmanager
    def plugin_dispatch(skill, *, router, revision, generation, expected_grant):
        def check():
            if ask_grant(skill, router=router, generation=generation) != expected_grant:
                raise routing_policy.RoutingRecipientChanged("the fixture's binding changed")

        state.events.append(("enter dispatch", skill, router, revision, expected_grant[0]["model"]))
        yield check
        state.events.append(("exit dispatch",))

    monkeypatch.setattr(routing_policy, "plugin_dispatch", plugin_dispatch)

    def open_work_sources(task, *, ctx, reads):
        state.opened.append(list(reads))
        return Sources(on_read=lambda ref: state.on_read and state.on_read(ref))

    monkeypatch.setattr(work_sources, "open_work_sources", open_work_sources)
    return state


@pytest.fixture
def model(monkeypatch, policy):
    """The provider send (``_send``): what it was asked and the reply it gives, thinking first."""
    policy.sent = []
    policy.reply = ({"role": "assistant", "content": [{"type": "thinking", "thinking": "the notes are short"},
                                                      {"type": "text", "text": "fast"}]},
                    {"prompt_tokens": 40, "completion_tokens": 2, "cost": 0.0001})

    def send(binding, messages, *, grant, revision, max_tokens, wall_deadline):
        policy.sent.append({"kind": binding["kind"], "subject": binding["subject"], "model": grant[0]["model"],
                            "recipient": grant[1],
                            "revision": revision, "max_tokens": max_tokens, "messages": messages,
                            "remaining": wall_deadline - time.time()})
        if isinstance(policy.reply, BaseException):
            raise policy.reply
        return policy.reply

    monkeypatch.setattr(routing, "_send", send)
    return policy


def _load(tmp_path, monkeypatch, *, name=SKILL, permissions=ALL, isolated=False, api=API, body=PLUGIN):
    """A reviewed, enabled extension loaded by the loader, and a running task ``root`` on its drive."""
    from ouroboros import config, extension_loader
    from ouroboros.task_results import write_task_result

    loaded, _repo_root, drive = _prepare_extension(
        tmp_path, name, body, permissions=permissions,
        extra_frontmatter=api + ("dependencies:\n  - dummy_pkg\n" if isolated else ""))
    if isolated:
        _add_fake_native_dep(loaded)
        _mark_isolated_deps_installed(drive, loaded)
    error = extension_loader.load_extension(loaded, lambda: {}, drive_root=drive)
    if error is None:
        monkeypatch.setattr(config, "DATA_DIR", drive)
        write_task_result(drive, "root", "running", root_task_id="root")
    return drive, error


def _ctx(drive, *, revision="rev-1"):
    """The work a router runs for: its task and the routing policy's revision admitted with it."""
    ctx = ToolContext(repo_dir=REPO, drive_root=drive, task_id="root",
                      task_metadata={"root_task_id": "root", "routing_revision": revision})
    ctx.task_lifecycle_bound = True
    return ctx


def _option(option_id, model, *, local=False, available=True, reason=""):
    return {"id": option_id, "name": option_id.title(), "model": model, "local": local, "available": available,
            "reason": reason}


def _request(plan, **changes):
    return {"schema": wire.MODEL_ROUTE_SCHEMA, "rules": json.dumps(plan),
            "room": {"kind": "project", "name": "Plugins"}, "model": {"name": "test/large", "context_tokens": 200000},
            "work": {"text": "Summarise the attached notes", "ts": "2026-12-20T10:00:00+00:00", "truncated": False,
                     "reply_to": None, "attachments": []},
            "conversation": {"rows": [], "next": "conversation:1"}, "decisions": [],
            "options": [_option("large", "test/large"), _option("fast", "test/fast"),
                        _option("local", "test/local", local=True, available=False, reason="its server is down")],
            "default": "large", **changes}


def _route(ctx, plan, *, sources=Sources, router=ROUTER, within=60.0, **changes):
    # The window is wide: an out-of-process router's child must start under a loaded test run; a test of the
    # deadline itself passes its own.
    return routing.dispatch_model_router(ctx, router, _request(plan, **changes),
                                         sources=Sources() if sources is Sources else sources,
                                         deadline=time.monotonic() + within)


def _refused(code, call, *args, **kwargs):
    with pytest.raises(HostCallError) as refused:
        call(*args, **kwargs)
    assert refused.value.code == code, refused.value
    return refused.value


def _recorded(path, within=5.0):
    """What a router left running past its dispatch reported, once it has written it whole."""
    end = time.monotonic() + within
    while True:
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):  # not there yet, or still being written
            if time.monotonic() >= end:
                raise
            time.sleep(0.02)


def _api(name):
    from ouroboros.extension_registry_state import _extensions

    return _extensions[name].api_instances[0]


# --- the wire --------------------------------------------------------------------------------------------------------

def test_the_wire_checks_a_request_an_answer_messages_limits_and_pages():
    request = _request({})
    assert wire.check_route_request(request) == request
    for broken in ({**request, "schema": "other"}, {**request, "default": "missing"},
                   {**request, "options": request["options"] + [_option("fast", "test/other")]}):
        _refused("invalid", wire.check_route_request, broken)

    assert wire.route_answer(None, request) is None
    assert wire.route_answer({"option": "fast", "reason": "short work"}, request) == {"option": "fast",
                                                                                       "reason": "short work"}
    for answer in ({"option": "local"}, {"option": "elsewhere"}, {"option": "fast", "why": "x"},
                   {"option": "fast", "reason": "x" * (wire.REASON_MAX_CHARS + 1)}, "fast"):
        _refused("invalid", wire.route_answer, answer, request)

    assert wire.check_messages(({"role": "user", "content": "hi"},)) == [{"role": "user", "content": "hi"}]
    for messages in ([], [{"role": "tool", "content": "x"}], [{"role": "user", "content": 1}],
                     [{"role": "user", "content": "x", "name": "y"}]):
        _refused("invalid", wire.check_messages, messages)
    assert wire.check_positive(None, "limit") is None and wire.check_positive(2.5, "timeout_sec") == 2.5
    for value, integer in ((0, False), (True, False), (float("inf"), False), (2.5, True), ("3", False)):
        _refused("invalid", wire.check_positive, value, "limit", integer=integer)

    page = Sources().read_source("conversation:1")
    assert wire.source_page(page)["previous"] == "conversation:2"  # a kind's further fields pass through
    for broken in ({k: v for k, v in page.items() if k != "refs"}, {**page, "next": True}, {**page, "refs": [1]}):
        _refused("failed", wire.source_page, broken)

    assert HostCallError("anything").code == "failed" and "recipient_unconfirmed" in HOST_CALL_CODES


# --- registration and Settings' rows ---------------------------------------------------------------------------------

def test_a_router_publishes_its_rows_and_a_bad_declaration_refuses_its_load(tmp_path, monkeypatch):
    _load(tmp_path, monkeypatch)
    assert routing.model_routers() == [{"id": ROUTER, "title": "Probe", "description": "Runs the host calls it is given.",
                                        "available": True, "reason": ""}]
    assert routing.model_tools() == [{"skill": SKILL, "title": SKILL}]
    (row,) = routing.registered_routers()  # a child catalog's row: the declaration, never its handler
    assert "handler" not in row and not any(key.startswith("_") for key in row)
    assert {key: row[key] for key in ("id", "name", "title", "timeout_sec", "skill")} == {
        "id": ROUTER, "name": "probe", "title": "Probe", "timeout_sec": 45, "skill": SKILL}

    declarations = {
        "timeout": ("api.register_model_router('r', lambda request: None, title='R', timeout_sec=301)", "timeout_sec"),
        "title": ("api.register_model_router('r', lambda request: None, title=' ')", "needs a title"),
        "coroutine": ("async def r(request):\n        return None\n    api.register_model_router('r', r, title='R')",
                      "synchronous"),
    }
    for name, (line, words) in declarations.items():
        _drive, error = _load(tmp_path, monkeypatch, name=f"bad_{name}", permissions=["model_router"],
                              body=f"def register(api):\n    {line}\n")
        assert error and words in error, error
    _drive, error = _load(tmp_path, monkeypatch, name="no_grant", permissions=["tool"],
                          body="def register(api):\n    api.register_model_router('r', lambda request: None, title='R')\n")
    assert error and "model_router" in error, error
    _drive, error = _load(tmp_path, monkeypatch, name="legacy", permissions=["model_router"], api="",
                          body="def register(api):\n    api.register_model_router('r', lambda request: None, title='R')\n")
    assert error and 'needs plugin_api "2.8"' in error, error


@pytest.mark.parametrize("isolated", [False, True], ids=["in_process", "out_of_process"])
@pytest.mark.parametrize("timeout", [30, 90])
def test_a_search_adapter_alone_offers_a_model_and_uses_its_bound_deadline(tmp_path, monkeypatch, model, isolated, timeout):
    from ouroboros import safety
    from ouroboros.skill_token import WatchSettings, pinned_settings
    from ouroboros.tools import extension_dispatch as dispatch
    from ouroboros.tools.registry import ToolRegistry

    descriptor = ('web_search_provider:\n  title: Finder\n  version: 1\n  tool: web_search_provider\n'
                  '  endpoint: {url: "https://finder.example/search"}\n')
    body = f'''def register(api):
    def search(*, query):
        return api.ask_model([{{"role": "user", "content": query}}])["text"]
    api.register_tool("web_search_provider", search, description="Search.", timeout_sec={timeout},
                      schema={{"type": "object", "properties": {{"query": {{"type": "string"}}}}}})
'''
    drive, error = _load(tmp_path, monkeypatch, api=API + descriptor, body=body, isolated=isolated,
                         permissions=["tool", "ask_model"])
    assert error is None, error
    assert routing.model_tools() == [{"skill": SKILL, "title": SKILL}]
    monkeypatch.setattr(safety, "check_safety", lambda *_args, **_kwargs: (True, ""))
    model.bindings[(SKILL, False)] = dict(BINDING)
    ctx = _ctx(drive)
    registry = ToolRegistry(repo_dir=REPO, drive_root=drive)
    registry.set_context(ctx)
    name = extension_surface_name(SKILL, "web_search_provider")
    assert registry.get_schema_by_name(name) is None
    settings = WatchSettings((), WatchSettings.fingerprint((), {}))
    with dispatch.extension_call_scope(), pinned_settings(SKILL, settings, lambda: True, tool_name=name):
        selected, _ = dispatch.timeout_dispatch_candidate(ctx, name)
        assert selected["timeout_sec"] == timeout
        outcome = registry.execute_result(name, {"query": "synthetic question"})
    assert outcome.status == "ok" and outcome.text == "fast", outcome.text
    (request,) = model.sent
    assert request["subject"] == SKILL and timeout - 20 < request["remaining"] <= timeout + 0.1


# --- one dispatch, both execution modes ------------------------------------------------------------------------------

@pytest.mark.parametrize("isolated", [False, True], ids=["in_process", "out_of_process"])
def test_a_router_reads_its_work_and_asks_its_model_in_both_modes(tmp_path, monkeypatch, model, isolated):
    from ouroboros.usage_accounting import UsageAccountingError

    drive, error = _load(tmp_path, monkeypatch, isolated=isolated)
    assert error is None, error
    sources = Sources()
    plan = {"stop_state": True, "calls": [
        READ_WORK,
        ["read_source", {"ref": "conversation:1", "start": 0, "limit": 4000}],
        ["read_source", {"ref": "memory:global/people"}],  # nothing beyond this work's own sources
        ["read_source", {"ref": str(drive / "memory")}],
        ASK,
        ["ask_model", {"messages": [{"role": "tool", "content": "x"}]}],
        MEMORY,  # the whole-memory read: a router has only its work's sources
    ]}

    answer = _route(_ctx(drive), plan, sources=sources)

    assert answer["option"] == "fast"
    assert json.loads(answer["reason"]) == [
        ["stop_state", "continue"],  # get_stop_state answers a router before its first call, in either mode
        ["ok", "work", "Summarise the attached notes", None],
        ["ok", "conversation:1", "[]", "conversation:2"],
        ["HostCallError", "not_found"],
        ["HostCallError", "not_found"],
        ["ok", "fast", "test/fast", False],  # the visible text only: the thinking never reaches the extension
        ["HostCallError", "invalid"],
        ["MemoryReadError", "unavailable"],
    ]
    assert sources.reads == [["work", 0, None], ["conversation:1", 0, 4000], ["memory:global/people", 0, None],
                             [str(drive / "memory"), 0, None]]
    assert [(s["kind"], s["subject"], s["model"], s["revision"], s["max_tokens"]) for s in model.sent] == [
        ("router", ROUTER, "test/fast", "rev-1", 16)]
    assert 0 < model.sent[0]["remaining"] <= 45  # within the router's own window
    assert model.opened == []  # a router reads only the sources its dispatch was given

    model.reply = UsageAccountingError("the work's limit is spent")  # its budget refuses the next send
    assert json.loads(_route(_ctx(drive), {"calls": [ASK]})["reason"]) == [["HostCallError", "budget"]]
    # A router that fails after the host refused its model reports that refusal, never a bare failure.
    _refused("budget", _route, _ctx(drive), {"calls": [ASK], "answer": "raise"})


@pytest.mark.parametrize("isolated", [False, True], ids=["in_process", "out_of_process"])
def test_context_overflow_reaches_the_router_and_survives_an_uncaught_host_error(tmp_path, monkeypatch, model, isolated):
    import httpx

    drive, error = _load(tmp_path, monkeypatch, isolated=isolated)
    assert error is None, error
    request = httpx.Request("POST", "https://example.invalid/v1/chat/completions")
    private = "provider-only diagnostic"
    response = httpx.Response(400, request=request, json={
        "error": {"code": "context_length_exceeded", "message": private},
    })
    model.reply = httpx.HTTPStatusError(private, request=request, response=response)

    answer = _route(_ctx(drive), {"calls": [ASK], "report_error_message": True})
    (seen,) = json.loads(answer["reason"])
    assert seen[:2] == ["HostCallError", "context_overflow"] and private not in seen[2]
    refusal = _refused("context_overflow", _route, _ctx(drive), {"calls": [ASK], "raise_host_error": True})
    assert private not in str(refusal)
    assert [send["messages"] for send in model.sent] == [ASK[1]["messages"]] * 2  # one unchanged request per call


# --- the owner's policy, read again for every call and for the answer ------------------------------------------------

def test_the_owners_policy_is_read_again_for_every_call_and_for_the_answer(tmp_path, monkeypatch, model):
    drive, _error = _load(tmp_path, monkeypatch)
    ctx = _ctx(drive)
    _refused("not_found", _route, ctx, {}, router=f"{SKILL}:missing")
    _refused("invalid", routing.dispatch_model_router, ctx, ROUTER, {**_request({}), "default": "none"}, sources=None,
             deadline=time.monotonic() + 5)
    model.revision = "rev-2"  # the owner changed the policy after this work was admitted
    _refused("not_permitted", _route, ctx, {})
    model.revision = "rev-1"

    model.vanish[(ROUTER, True)] = 1  # the owner's consent for this router lapsed before it ran
    _refused("recipient_unconfirmed", _route, ctx, {"calls": [ASK]})
    assert model.sent == []
    model.bindings[(ROUTER, True)] = {**BINDING, "model": ""}  # a consent that binds it no model
    assert json.loads(_route(ctx, {"calls": [ASK]})["reason"]) == [["HostCallError", "not_permitted"]]
    model.bindings[(ROUTER, True)] = dict(BINDING)
    assert json.loads(_route(ctx, {"calls": [READ_WORK]}, sources=None)["reason"]) == [["HostCallError", "not_found"]]

    sending = routing._send

    def moving(*args, **kwargs):  # the owner saves a new policy while the router's first ask is out
        reply = sending(*args, **kwargs)
        model.revision = "rev-2"
        return reply

    monkeypatch.setattr(routing, "_send", moving)
    record = tmp_path / "moved.json"
    _refused("not_permitted", _route, ctx, {"calls": [ASK, ASK], "record": str(record)})
    assert json.loads(record.read_text()) == [["ok", "fast", "test/fast", False], ["HostCallError", "not_permitted"]]
    assert len(model.sent) == 1


def test_a_page_read_under_a_lapsed_consent_is_withheld_and_decides_the_routing(tmp_path, monkeypatch, model):
    drive, _error = _load(tmp_path, monkeypatch)
    record = tmp_path / "lapsed.json"

    def lapse(ref):  # the owner's consent for this router lapses while it reads, and is back by its next call
        model.vanish[(ROUTER, True)] = 1

    # The router goes on, asks its model and answers; that answer is still not applied: a router cannot hide it.
    _refused("recipient_unconfirmed", _route, _ctx(drive), {"calls": [READ_WORK, ASK], "record": str(record)},
             sources=Sources(on_read=lapse))
    assert json.loads(record.read_text()) == [["HostCallError", "recipient_unconfirmed"],
                                              ["ok", "fast", "test/fast", False]]


@pytest.mark.parametrize("answer, expected", [
    ("large", {"option": "large", "reason": "[]"}), ("abstain", None), ("local", "invalid"), ("elsewhere", "invalid"),
    ("raise", "failed")])
def test_the_routers_answer_is_checked_against_its_request(tmp_path, monkeypatch, policy, answer, expected):
    drive, _error = _load(tmp_path, monkeypatch)
    if isinstance(expected, str):
        _refused(expected, _route, _ctx(drive), {"answer": answer})
    else:
        assert _route(_ctx(drive), {"answer": answer}) == expected


# --- Stop, deadline and unload ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("settlement, refusal", [
    pytest.param("accept", None, id="accept"),
    pytest.param("poll_after_close", None, id="poll-after-close"),
    pytest.param("raise", "failed", id="handler-raises"),
    pytest.param("stop", "stopped", id="stop"),
    pytest.param("host_closed", "stopped", id="host-closed"),
    pytest.param("policy", "not_permitted", id="policy"),
    pytest.param("publication", "not_permitted", id="publication"),
    pytest.param("consent", "recipient_unconfirmed", id="consent"),
])
def test_in_process_router_closes_host_calls_before_completion(monkeypatch, policy, settlement, refusal):
    from ouroboros import extension_plugin_api, extension_process_runner, extension_registry_state

    answer = {"option": "fast", "reason": "short work"}
    sources, completion = Sources(), []

    class CompletionEvent(threading.Event):
        def wait(self, timeout=None):
            if settlement == "poll_after_close" and not getattr(self, "polled", False):
                self.polled = True
                # A timed-out wait can resume on the dispatch thread just after the worker closes the binding.
                assert super().wait(5), "fixture handler did not finish"
                return False
            return super().wait(timeout)

        def set(self):
            completion.append(routing.router_stop_state(SKILL)["reason"])
            if settlement == "policy":
                policy.revision = "rev-2"
            elif settlement == "consent":
                policy.bindings.clear()
            super().set()

    def publication(_binding, **_kwargs):
        if completion and settlement == "publication":
            raise HostCallError("not_permitted", "fixture publication withdrawn")

    def handler(_request):
        routing.serve_host_call(SKILL, ALL, *READ_WORK)
        if settlement == "raise":
            raise RuntimeError("fixture handler failed")
        if settlement == "host_closed":
            record = routing._ROUTER_CALL.get()["record"]
            with record["phase_lock"]:
                record["closed"] = True  # the worker's later exit must not override host invalidation
        return answer

    monkeypatch.setattr(routing, "threading", SimpleNamespace(Event=CompletionEvent, Lock=threading.Lock,
                                                              Thread=threading.Thread))
    monkeypatch.setattr(routing, "_STOP_READ_SEC", 0.0 if settlement == "poll_after_close" else 0.1)
    monkeypatch.setattr(routing, "_require_publication", publication)
    monkeypatch.setattr(extension_registry_state, "extension_work_scope", lambda *_args: contextlib.nullcontext())
    monkeypatch.setattr(extension_process_runner, "disclose_inprocess_extension_dispatch", lambda *_args, **_kw: None)
    monkeypatch.setattr(extension_plugin_api, "_read_call_stop",
                        lambda _source: "cancelled" if completion and settlement == "stop" else "")
    spec = {"id": ROUTER, "skill": SKILL, "timeout_sec": 30, "permissions": ALL, "handler": handler,
            "extension_generation": "fixture", "skills_repo_path": ""}
    ctx = SimpleNamespace(task_metadata={"routing_revision": policy.revision})
    args = (ctx, ROUTER, _request({}))
    kwargs = dict(sources=sources, deadline=time.monotonic() + 30, publication=spec)
    if refusal is None:
        assert routing.dispatch_model_router(*args, **kwargs) == answer
    else:
        _refused(refusal, routing.dispatch_model_router, *args, **kwargs)
    assert sources.reads == [["work", 0, None]]
    assert completion == ["operation_already_returned"]


@pytest.mark.parametrize("isolated", [False, True], ids=["in_process", "out_of_process"])
def test_a_stop_refuses_the_routers_next_call_and_its_answer(tmp_path, monkeypatch, model, isolated):
    monkeypatch.setattr(routing, "_STOP_READ_SEC", 60.0)  # the host-call path decides, not the dispatch's poll
    drive, _error = _load(tmp_path, monkeypatch, isolated=isolated)
    record = tmp_path / "stopped.json"
    _refused("stopped", _route, _ctx(drive), {"stop": str(drive), "stop_state": True, "calls": [ASK, READ_WORK],
                                              "record": str(record)})
    assert json.loads(record.read_text()) == [["stop_state", "continue"], ["stop_state", "stop"],
                                              ["HostCallError", "stopped"], ["HostCallError", "stopped"]]
    assert model.sent == []


@pytest.mark.parametrize("wait, change, refused", [
    ("slot", "unchanged", None), ("slot", "withdrawn", "recipient_unconfirmed"),
    ("slot", "stop", "stopped"), ("slot", "disabled", "not_permitted"),
    ("accounting", "unchanged", None), ("accounting", "withdrawn", "recipient_unconfirmed"),
    ("accounting", "stop", "stopped"),
])
def test_a_plugin_send_rechecks_consent_after_its_slot_or_accounting_wait(tmp_path, monkeypatch, policy,
                                                                          wait, change, refused):
    import requests

    from ouroboros import _usage_wait, model_concurrency as slots, pricing, request_wire_contract, usage_accounting
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.extension_registry_state import live_publication
    from ouroboros.llm import LLMClient
    from ouroboros.skill_loader import save_enabled
    from tests._usage_store_testing import ledger_rows

    drive, error = _load(tmp_path, monkeypatch)
    assert error is None, error
    name = "anthropic::routing-fixture"
    policy.bindings[(ROUTER, True)] = {**BINDING, "model": name}
    target = {"provider": "anthropic", "usage_model": name, "resolved_model": "routing-fixture",
              "base_url": "https://route.invalid/v1", "api_key": "fixture"}
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(drive))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(drive / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.setattr(slots, "_chosen_cap", lambda: 1)
    monkeypatch.setattr(routing, "_STOP_READ_SEC", 60.0)  # the host-call path decides, not the dispatch's poll
    monkeypatch.setattr(LLMClient, "_resolve_remote_target", lambda self, model: dict(target))
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *args, **kw: None)
    monkeypatch.setattr(usage_accounting, "_reservation_cost", lambda request, **_kw: 1.0)
    monkeypatch.setattr(request_wire_contract, "canonical_wire_evidence_root", lambda: drive)
    sent = []

    def post(url, **kwargs):
        assert url == "https://route.invalid/v1/messages"
        sent.append(kwargs["json"])
        response = requests.Response()
        response.status_code = 200
        response._content = json.dumps({"id": "fixture", "type": "message", "role": "assistant",
            "model": "routing-fixture", "content": [{"type": "text", "text": "fast"}], "stop_reason": "end_turn",
            "usage": {"input_tokens": 12, "output_tokens": 1}}).encode()
        return response

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(requests.Session, "post", lambda _session, url, **kw: post(url, **kw))

    def meanwhile():
        if change == "withdrawn":
            policy.bindings.pop((ROUTER, True))
        elif change == "stop":
            request_cancel(drive, "root", reason="owner Stop", source="test", requested_stop_policy="immediate")
        elif change == "disabled":
            # The owner writes Off on the shared drive; this worker's registry has not reconciled.
            save_enabled(drive, SKILL, False, actor="owner")
            assert live_publication(SKILL) is not None

    def behind_a_slot():
        queued = threading.Event()
        with ThreadPoolExecutor(max_workers=1) as executor:
            with slots.model_call_slot(name, route=target):
                with slots.slot_wait_notes(lambda _elapsed, admitted: None if admitted else queued.set()):
                    future = executor.submit(contextvars.copy_context().run, _route, _ctx(drive), {"calls": [ASK]})
                assert queued.wait(20), "the provider sender did not reach the actual slot wait"
                meanwhile()
            return future.result(timeout=30)

    def behind_the_ledger():  # its slot is free: only the accounting of its dispatch waited
        mark = usage_accounting.mark_dispatched

        def mark_after_wait(*args, **kwargs):
            _usage_wait._note_presend_wait()  # as on contention, without a real wait or competing writer
            stamp = mark(*args, **kwargs)
            meanwhile()  # after the ledger's own checks: what refuses is this send's admission
            return stamp

        monkeypatch.setattr(usage_accounting, "mark_dispatched", mark_after_wait)
        return _route(_ctx(drive), {"calls": [ASK]})

    call = behind_a_slot if wait == "slot" else behind_the_ledger
    if change == "unchanged":
        assert json.loads(call()["reason"]) == [["ok", "fast", name, False]]
        assert len(sent) == 1 and [row["state"] for row in ledger_rows(drive)] == ["settled"]
    else:
        _refused(refused, call)
        assert sent == [] and [row["state"] for row in ledger_rows(drive)] == ["released"]


@pytest.mark.parametrize("change, refusal, uploads, creates", [
    ("unchanged", None, 1, 1),
    ("ordinary", None, 1, 1),
    ("recipient_during_discovery", "recipient_unconfirmed", 0, 0),
    ("ended_during_discovery", "stopped", 0, 0),
    ("recipient_after_upload", "recipient_unconfirmed", 1, 0),
    ("stop_after_upload", "stopped", 1, 0),
])
def test_claudexor_rechecks_the_plugin_grant_at_upload_and_create(tmp_path, monkeypatch, policy,
                                                                change, refusal, uploads, creates):
    from ouroboros import llm_claudexor, model_slots, pricing, request_wire_contract
    from ouroboros.cancel_intents import request_cancel
    from ouroboros.llm import LLMClient
    from ouroboros.physical_attempt_context import with_queue_wait_admission
    from ouroboros.usage_accounting import UsageScope, usage_scope
    from tests._native_model_testing import MODEL, Gateway, result
    from tests._usage_store_testing import ledger_rows

    drive, error = _load(tmp_path, monkeypatch)
    assert error is None, error
    bound = policy.bindings[(ROUTER, True)] = {**BINDING, "model": MODEL}
    recipient = {"engine": "", "source": "codex", "store": "original"}
    live = dict(recipient)
    message = {"role": "assistant", "content": "fast"}
    gateway = Gateway(results=[{**result(), "message": message}])
    gateway.store_identity = recipient["store"]
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(drive))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(drive / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.setattr(routing, "_STOP_READ_SEC", 60.0)
    monkeypatch.setattr(routing_policy, "plugin_dispatch", PLUGIN_DISPATCH)
    monkeypatch.setattr(routing_policy, "_settings", lambda _: {})
    monkeypatch.setattr(routing_policy, "_asked", lambda *_args, **_kw: (bound, dict(live)))
    monkeypatch.setattr(routing_policy, "ask_grant", lambda *_args, **_kw: (bound, dict(live)))
    monkeypatch.setattr(llm_claudexor, "ensure_owned_gateway", lambda **_kw: gateway)
    monkeypatch.setattr(model_slots, "resolve_processing_preference", lambda *args, **_kw: None)
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *_args: pytest.fail("subscription must not fetch API pricing"))
    monkeypatch.setattr(request_wire_contract, "canonical_wire_evidence_root", lambda: drive)
    operations, upload = gateway.operations, gateway.upload_model_request

    def discovered(**kwargs):
        if change == "recipient_during_discovery":
            live["store"] = "newly-confirmed"  # same model and rules; the live recipient is different
        elif change == "ended_during_discovery":
            record = routing._ROUTER_CALL.get()["record"]
            with record["phase_lock"]:
                record["closed"] = True
        return operations(**kwargs)

    def uploaded(*args, **kwargs):
        ref = upload(*args, **kwargs)
        if change == "recipient_after_upload":
            live["store"] = "newly-confirmed"
        elif change == "stop_after_upload":
            request_cancel(drive, "root", reason="owner Stop", source="test", requested_stop_policy="immediate")
        return ref

    monkeypatch.setattr(gateway, "operations", discovered)
    monkeypatch.setattr(gateway, "upload_model_request", uploaded)
    if change == "ordinary":
        with usage_scope(UsageScope(drive_root=drive, task_id="root", root_task_id="root")), \
                with_queue_wait_admission(lambda: pytest.fail("ordinary Claudexor acquired a plugin check")):
            answer, _ = LLMClient().chat(ASK[1]["messages"], MODEL, model_role="main")
        assert answer["content"] == "fast"
    elif refusal:
        _refused(refusal, _route, _ctx(drive), {"calls": [ASK]})
    else:
        assert json.loads(_route(_ctx(drive), {"calls": [ASK]})["reason"]) == [["ok", "fast", MODEL, False]]
    assert len(gateway.uploads) == uploads and len(gateway.creates) == creates
    assert [row["state"] for row in ledger_rows(drive)] == ["settled" if refusal is None else "released"]


@pytest.mark.parametrize("isolated", [False, True], ids=["in_process", "out_of_process"])
def test_a_stop_ends_a_waiting_router_and_its_late_calls_are_refused(tmp_path, monkeypatch, model, isolated):
    from ouroboros.cancel_intents import request_cancel

    monkeypatch.setattr(routing, "_STOP_READ_SEC", 0.05)
    drive, _error = _load(tmp_path, monkeypatch, isolated=isolated)
    gate, record = tmp_path / "gate", tmp_path / "late.json"
    stop = threading.Timer(0.3, lambda: request_cancel(drive, "root", reason="owner Stop", source="test",
                                                       requested_stop_policy="immediate"))
    stop.start()
    try:
        _refused("stopped", _route, _ctx(drive), {"gate": str(gate), "calls": [ASK], "record": str(record)})
    finally:
        stop.cancel()
        gate.touch()
    if not isolated:  # the in-process router is still running; out of process its child was ended
        assert _recorded(record) == [["HostCallError", "stopped"]]
    assert model.sent == []


def test_durable_off_withholds_a_page_and_the_isolated_routers_answer(tmp_path, monkeypatch, model):
    from ouroboros.extension_registry_state import live_publication
    from ouroboros.skill_loader import save_enabled

    drive, error = _load(tmp_path, monkeypatch, isolated=True)
    assert error is None, error
    publication = live_publication(SKILL)

    def disable(_ref):
        save_enabled(drive, SKILL, False, actor="owner")
        assert live_publication(SKILL) == publication  # host worker still holds the old publication

    record = tmp_path / "disabled.json"
    _refused("not_permitted", _route, _ctx(drive), {"calls": [READ_WORK, ASK], "record": str(record)},
             sources=Sources(on_read=disable))
    assert json.loads(record.read_text()) == [["HostCallError", "not_permitted"]] * 2
    assert model.sent == []


def test_the_deadline_and_an_unload_end_a_waiting_router(tmp_path, monkeypatch, model):
    from ouroboros import extension_loader

    monkeypatch.setattr(routing, "_STOP_READ_SEC", 0.05)
    drive, _error = _load(tmp_path, monkeypatch)
    gate, record = tmp_path / "gate", tmp_path / "late.json"
    _refused("deadline", _route, _ctx(drive), {"gate": str(gate), "calls": [ASK], "record": str(record)}, within=0.3)
    gate.touch()
    assert _recorded(record) == [["HostCallError", "stopped"]]  # a router left running keeps no binding

    gate.unlink()
    record.unlink()
    unload = threading.Timer(0.3, extension_loader.unload_extension, args=(SKILL,))
    unload.start()
    try:
        _refused("not_permitted", _route, _ctx(drive), {"gate": str(gate), "calls": [ASK], "record": str(record)})
    finally:
        unload.cancel()
        gate.touch()
    assert _recorded(record) == [["HostCallError", "unbound"]]
    assert model.sent == []


@pytest.mark.parametrize("condition, code", [("consent", "recipient_unconfirmed"), ("stop", "stopped"),
                                             ("latched_stop", "stopped")])
def test_an_unload_preserves_the_works_stop_or_a_latched_consent_refusal(tmp_path, monkeypatch, model, condition, code):
    from ouroboros import extension_loader, extension_plugin_api
    from ouroboros.cancel_intents import request_cancel

    drive, error = _load(tmp_path, monkeypatch)
    assert error is None, error
    api = _api(SKILL)

    def run(_spec, _request, binding):
        token = routing._ROUTER_CALL.set(binding)
        try:
            if condition == "consent":
                model.vanish[(ROUTER, True)] = 1
                _refused("recipient_unconfirmed", api.read_source, "work")
            elif condition == "latched_stop":
                with monkeypatch.context() as stop_read:
                    stop_read.setattr(extension_plugin_api, "_read_call_stop", lambda _source: "stop_unreadable")
                    assert api.get_stop_state()["status"] == "stop"
            extension_loader.unload_extension(SKILL)
            if condition == "stop":  # a real Stop after close must not be mistaken for close alone
                request_cancel(drive, "root", reason="owner Stop", source="test", requested_stop_policy="immediate")
            _refused("stopped", routing.serve_host_call, SKILL, ALL, *ASK)  # late host calls stay closed
            return {"option": "fast", "reason": "short"}
        finally:
            routing._ROUTER_CALL.reset(token)

    monkeypatch.setattr(routing, "_run_router_in_process", run)
    _refused(code, _route, _ctx(drive), {})
    assert model.sent == []


@pytest.mark.parametrize("isolated", [False, True], ids=["in_process", "out_of_process"])
def test_a_valid_answer_ready_only_at_the_calls_end_is_never_applied(tmp_path, monkeypatch, model, isolated):
    """One end bounds the whole call: an offered, available answer the host could accept only once the clock reached
    it is refused as ``deadline``. Out of process the child runs to that same end, and nothing spawns after it."""
    from ouroboros import extension_process_runner as runner

    drive, error = _load(tmp_path, monkeypatch, isolated=isolated)
    assert error is None, error
    clock, ends, children = SimpleNamespace(skew=0.0), [], []
    monkeypatch.setattr(routing, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + clock.skew,
                                                         time=time.time))  # this module's clock only
    real_decided, real_child = routing._decided, runner._run_child

    def decided(binding, **kwargs):  # the reading after the router answered, while the call's end arrives
        ends.append(binding["deadline"])
        if len(ends) == 2:
            clock.skew = binding["deadline"] - time.monotonic()
        real_decided(binding, **kwargs)

    def run_child(payload, **kwargs):
        children.append(kwargs.get("ends_at"))
        return real_child(payload, **kwargs)

    monkeypatch.setattr(routing, "_decided", decided)
    monkeypatch.setattr(runner, "_run_child", run_child)
    _refused("deadline", _route, _ctx(drive), {})  # it answers "fast", offered and available
    assert len(ends) == 2 and ends[0] == ends[1] and children == ([ends[0]] if isolated else [])
    if isolated:
        monkeypatch.setattr(runner, "_child_process", lambda *args, **kwargs: pytest.fail("a child started"))
        with pytest.raises(runner.ExtensionProcessError) as late:
            real_child({}, skill_dir=tmp_path, drive_root=drive, repo_dir=REPO, env={}, timeout_sec=45,
                       ends_at=time.monotonic())
        assert late.value.failure_kind == "timeout"


# --- an ordinary tool's calls ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("isolated", [False, True], ids=["in_process", "out_of_process"])
def test_a_tool_asks_the_model_bound_to_its_skill_and_reads_what_the_owner_allows(tmp_path, monkeypatch, model,
                                                                                  isolated):
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
    drive, error = _load(tmp_path, monkeypatch, isolated=isolated)
    assert error is None, error
    granted = {"model": "test/tool", "use_local": True, "reads": ["conversation"]}
    model.bindings[(SKILL, False)] = dict(granted)
    edits = []

    def owner_edits(ref):  # what the owner changes in Settings while this tool reads
        edits.append(ref)
        if len(edits) == 1:  # narrows its reads
            model.bindings[(SKILL, False)] = {**granted, "reads": ["decisions"]}
        elif len(edits) == 3:  # withdraws its binding, for one reading
            model.vanish[(SKILL, False)] = 1

    model.on_read = owner_edits
    registry = ToolRegistry(repo_dir=REPO, drive_root=drive)
    registry.set_context(ToolContext(repo_dir=REPO, drive_root=drive, task_id="root",
                                     task_metadata={"root_task_id": "root", "work_kind": "owner"}))
    registry._ctx.task_lifecycle_bound = True

    conversation = ["read_source", {"ref": "conversation:1"}]
    plan = {"stop_state": True, "calls": [ASK, conversation, conversation, conversation,
                                          ["read_source", {"ref": "elsewhere"}], MEMORY]}
    result = registry.execute_result(TOOL, {"plan": json.dumps(plan)})

    assert result.code == "OK", result
    assert json.loads(result.text) == [["stop_state", "continue"],
                                       ["ok", "fast", "test/tool", False],
                                       ["HostCallError", "not_permitted"],  # read under the wider grant: withheld
                                       ["ok", "conversation:1", "[]", "conversation:2"],
                                       ["HostCallError", "not_permitted"],  # its binding gone during the read
                                       ["HostCallError", "not_found"],
                                       ["memory", "changes"]]  # outside a router call the legacy read stays its own
    assert [(s["kind"], s["subject"], s["revision"]) for s in model.sent] == [("tool", SKILL, None)]
    assert 0 < model.sent[0]["remaining"] <= 60  # within the tool's own window
    assert model.opened == [["conversation"], ["decisions"]]  # opened again only when the owner's reads changed


@pytest.mark.parametrize("change", ["unchanged", "route_and_reads", "same_route_new_recipient"])
def test_an_ordinary_tools_pages_keep_the_same_recipient_until_its_call_ends(tmp_path, monkeypatch, model, change):
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
    drive, error = _load(tmp_path, monkeypatch)
    assert error is None, error
    pair = (SKILL, False)
    model.bindings[pair] = {"model": "test/local", "use_local": True, "reads": ["conversation"]}
    registry = ToolRegistry(repo_dir=REPO, drive_root=drive)
    registry.set_context(_ctx(drive))
    ready, resume = tmp_path / "page-returned", tmp_path / "continue"
    plan = {"calls": [READ_WORK, ASK], "after_page": [str(ready), str(resume)]}

    def call(plan):
        result = registry.execute_result(TOOL, {"plan": json.dumps(plan)})
        assert result.code == "OK", result
        return json.loads(result.text)

    with ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(contextvars.copy_context().run, call, plan)
        try:
            assert _recorded(ready, within=15) is True
            if change == "route_and_reads":
                model.bindings[pair] = {"model": "test/cloud", "use_local": False, "reads": []}
            elif change == "same_route_new_recipient":
                model.recipients[pair] = {"local": "replacement"}
        finally:
            resume.touch()
        page, answer = future.result(timeout=15)

    assert page == ["ok", "work", "Summarise the attached notes", None]
    if change == "unchanged":
        assert answer == ["ok", "fast", "test/local", False]
        assert [send["recipient"] for send in model.sent] == [RECIPIENT]
    else:
        assert answer == ["HostCallError", "not_permitted"] and not model.sent
        assert call({"calls": [ASK]}) == [["ok", "fast", model.bindings[pair]["model"], False]]
        assert [send["recipient"] for send in model.sent] == [model.recipients.get(pair, RECIPIENT)]


def test_a_tool_child_closes_its_model_and_source_channel_in_the_handler_task(tmp_path, monkeypatch, model):
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
    body = "import asyncio\n" + PLUGIN.replace(
        '    def ask(ctx, plan="{}"):\n        return json.dumps(_run(api, json.loads(plan)))',
        '    async def ask(ctx, plan="{}"):\n'
        '        plan = json.loads(plan)\n'
        '        report = _run(api, plan["active"])\n'
        '        asyncio.get_running_loop().call_soon(_run, api, plan["after"])\n'
        '        return json.dumps(report)')
    drive, error = _load(tmp_path, monkeypatch, isolated=True, body=body)
    assert error is None, error
    model.bindings[(SKILL, False)] = dict(BINDING)
    registry = ToolRegistry(repo_dir=REPO, drive_root=drive)
    registry.set_context(_ctx(drive))
    record = tmp_path / "cleanup.json"
    calls = [READ_WORK, ASK]
    result = registry.execute_result(TOOL, {"plan": json.dumps({"active": {"calls": calls},
                                                               "after": {"calls": calls, "record": str(record)}})})

    assert result.code == "OK", result
    assert json.loads(result.text) == [["ok", "work", "Summarise the attached notes", None],
                                       ["ok", "fast", "test/fast", False]]
    assert json.loads(record.read_text()) == [["HostCallError", "unbound"]] * 2
    assert len(model.sent) == 1


@pytest.mark.parametrize("isolated", [False, True], ids=["in_process", "out_of_process"])
def test_a_tool_reads_its_work_and_the_sources_it_names_through_the_real_reader(tmp_path, monkeypatch, model,
                                                                                isolated):
    """A persisted owner reply opens a work; the tool reads ``work`` and follows its refs through
    ``work_sources.open_work_sources`` itself, receiving each page exactly as that reader returns it."""
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.registry import ToolRegistry
    from supervisor.worker_chat_lane import _seed_task

    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
    drive, error = _load(tmp_path, monkeypatch, isolated=isolated)
    assert error is None, error

    def row(n, text, **fields):
        record = {"chat_id": 1, "ts": f"2026-12-20T10:00:{n:02d}+00:00", "source": "web", "text": text,
                  "client_message_id": f"msg-1-{n}", **fields}
        return dialogue_store.append(drive, "chat", record, emit_live=False).row

    proposal = row(1, "Shall I split the notes into two summaries?", direction="out")
    owner = row(2, "Yes, the short one first", direction="in",
                reply_to={"address": format_address(row_address(proposal)), "chat_id": 1})
    ref, text = owner_row_source(owner)
    task = _seed_task(1, text, None, None, {"origin_message_ref": ref, "origin_message_text": text,
                                            "reply_reference": owner.get("reply_to")})
    write_task_result(drive, task["id"], "running", root_task_id=task["id"])
    views = []

    def opened(work, *, ctx, reads):
        views.append((list(reads), OPEN_WORK_SOURCES(work, ctx=ctx, reads=reads)))
        return views[-1][1]

    monkeypatch.setattr(work_sources, "open_work_sources", opened)
    model.bindings[(SKILL, False)] = {"model": "test/tool", "use_local": False, "reads": ["conversation"]}
    registry = ToolRegistry(repo_dir=REPO, drive_root=drive)
    registry.set_context(ToolContext(repo_dir=REPO, drive_root=drive, budget_drive_root=str(drive), current_chat_id=1,
                                     task_id=task["id"], task_metadata=dict(task["metadata"]),
                                     task_lifecycle_bound=True))

    result = registry.execute_result(TOOL, {"plan": json.dumps({"calls": [["follow", {"ref": "work"}]]})})

    assert result.code == "OK", result
    (reads, view), = views
    work, *named = json.loads(result.text)
    assert reads == ["conversation"]
    assert work == ["page", view.read_source("work")]  # the reader's page whole, each further field as it is
    assert work[1]["text"] == "Yes, the short one first" and work[1]["refs"]
    assert [page for _, page in named] == [view.read_source(ref) for ref in work[1]["refs"]]
    pages = {page["kind"]: page for _, page in named}  # the proposal it answers, and the conversation before it
    assert pages["message"]["text"] == "Shall I split the notes into two summaries?"
    assert [row["text"] for row in json.loads(pages["conversation"]["text"])] == [pages["message"]["text"]]


@pytest.mark.parametrize("isolated", [False, True], ids=["in_process", "out_of_process"])
def test_a_router_without_read_sources_receives_only_the_works_own_words(tmp_path, monkeypatch, model, isolated):
    """Its request carries no conversation, decisions, corrections or memory and no ref; its host calls answer only
    inside its call, never at ``register``."""
    record = tmp_path / "eager.jsonl"
    drive, error = _load(tmp_path, monkeypatch, name="eager", permissions=["model_router", "ask_model"],
                         isolated=isolated, body=EAGER.replace("@RECORD@", repr(str(record))))
    assert error is None, error
    model.bindings[("eager:probe", True)] = dict(BINDING)
    row = {"ref": "m1", "author": "Owner", "ts": "2026-12-20T09:00:00+00:00", "text": "Keep it short",
           "truncated": False}
    request = _request({}, conversation={"rows": [row], "next": "conversation:1"},
                       decisions=[{"ref": "d1", "ts": "", "question": "Which?", "answer": "The short one"}],
                       corrections=[row], memory=[{"ref": "n1", "title": "Notes", "summary": "Private notes",
                                                   "summary_ref": "n1-summary"}],
                       memory_next="memory:2",
                       work={"text": "Summarise the attached notes", "ts": "", "truncated": False, "reply_to": "m1",
                             "reply_excerpt": "Keep it short", "objective_ref": "objective:1",
                             "objective": "Only its opening", "objective_truncated": True, "objective_available": True,
                             "later_attachments": [{"ref": "a2", "name": "new.txt", "mime": "text/plain", "size": 20}],
                             "attachments": [{"ref": "a1", "name": "notes.txt", "mime": "text/plain", "size": 12}]})

    publication = routing.model_router_publication("eager:probe")
    assert publication is not None and "read_sources" not in publication["permissions"]
    answer = routing.dispatch_model_router(_ctx(drive), "eager:probe", request, sources=Sources(),
                                           deadline=time.monotonic() + 60, publication=publication)

    assert answer == {"option": "fast", "reason": ""}
    lines = [json.loads(line) for line in record.read_text().splitlines()]
    registered = [line for line in lines if line[0] == "register"]
    assert registered and all(line == ["register", "unbound", "not_permitted", "unbound"] for line in registered)
    assert [line for line in lines if line[0] == "call"] == [["call", "answered", "not_permitted", "continue"]]
    (seen,) = [line[1] for line in lines if line[0] == "request"]
    assert seen["conversation"] == {"rows": [], "next": None}
    assert (seen["decisions"], seen["corrections"], seen["memory"], seen["memory_next"]) == ([], [], [], None)
    assert seen["work"] == {"text": "Summarise the attached notes", "ts": "", "truncated": False,
                            "reply_to": None, "reply_excerpt": None, "objective": "Only its opening",
                            "objective_truncated": True, "objective_available": False,
                            "attachments": [{"ref": None, "name": "notes.txt", "mime": "text/plain", "size": 12}]}
    assert (seen["rules"], seen["options"], seen["default"]) == (request["rules"], request["options"], "large")


def test_an_attachment_only_router_reads_a_staged_file_without_conversation(tmp_path, monkeypatch, model):
    from ouroboros.artifacts import attachment_manifest_projection, stage_task_attachments

    drive, error = _load(tmp_path, monkeypatch)
    assert error is None, error
    ctx = _ctx(drive)
    data = tmp_path / "notes.txt"
    data.write_text("Selected file for routing", encoding="utf-8")
    manifest = stage_task_attachments(drive, "root", [{"path": str(data), "label": data.name}])
    task = {"id": "root", "chat_id": 1, **attachment_manifest_projection(drive, "root", manifest)}
    model.bindings[(ROUTER, True)] = {**BINDING, "reads": ["attachments"]}
    view = OPEN_WORK_SOURCES(task, ctx=ctx, reads=["attachments"])
    file, = view.request["work"]["attachments"]
    assert file["ref"] and view.request["conversation"]["rows"] == []
    plan = {"calls": [["read_source", {"ref": file["ref"]}], ["read_source", {"ref": "conversation:1"}]]}

    answer = _route(ctx, plan, sources=view, **view.request)

    assert json.loads(answer["reason"]) == [["ok", file["ref"], "Selected file for routing", None],
                                              ["HostCallError", "not_found"]]


def test_calls_outside_a_bound_call_or_beyond_the_declarations_are_refused(tmp_path, monkeypatch, model):
    from ouroboros.extension_plugin_api import PluginAPIImpl
    from ouroboros.extension_registry_state import _PluginAPIConfig
    from ouroboros.owner_pause import _TOOL_OPERATION
    from ouroboros.tool_custody import invocation_outcome

    drive, _error = _load(tmp_path, monkeypatch)
    _load(tmp_path, monkeypatch, name="bare", permissions=["tool", "model_router"])
    model.bindings[("bare:probe", True)] = dict(BINDING)
    assert json.loads(_route(_ctx(drive), {"calls": [ASK, READ_WORK]}, router="bare:probe")["reason"]) == [
        ["HostCallError", "not_permitted"], ["HostCallError", "not_permitted"]]

    api, messages = _api(SKILL), [{"role": "user", "content": "hi"}]
    _refused("unbound", api.ask_model, messages)  # a thread the host never bound to a call of this skill
    _refused("unbound", api.read_source, "work")

    def bound_tool(ctx):
        from ouroboros.extension_registry_state import extension_generation_digest

        outcome = invocation_outcome(ctx, TOOL, "op-1")
        outcome["extension_generation"] = extension_generation_digest(SKILL)
        return _TOOL_OPERATION.set((ctx, TOOL, outcome))

    token = bound_tool(_ctx(drive))
    try:  # the owner bound no model and no reads to this skill's tools
        _refused("not_permitted", api.ask_model, messages)
        _refused("not_permitted", api.read_source, "work")
    finally:
        _TOOL_OPERATION.reset(token)
    token = bound_tool(ToolContext(repo_dir=REPO, drive_root=drive))
    try:  # a call made for no task has no budget to pay a model from
        _refused("unbound", api.ask_model, messages)
    finally:
        _TOOL_OPERATION.reset(token)

    older = PluginAPIImpl(_PluginAPIConfig(
        skill_name="older", permissions=("ask_model", "model_router"), env_allowlist=(),
        state_dir=tmp_path / "older", settings_reader=lambda: {}, drive_root=drive, plugin_api_generation="1.3"))
    _refused("not_permitted", older.ask_model, messages)
    with pytest.raises(ExtensionRegistrationError, match='needs plugin_api "2.8"'):
        older.register_model_router("r", lambda request: None, title="R")
    assert model.sent == []


# --- the paid send and its failures ----------------------------------------------------------------------------------

@pytest.mark.parametrize("wrapped", [False, True])
def test_route_binding_drift_is_latched_even_though_the_router_can_answer(tmp_path, monkeypatch, policy, wrapped):
    import requests

    from ouroboros import llm_routing
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.usage_accounting import PhysicalAttemptPreparationFailed

    drive, error = _load(tmp_path, monkeypatch)
    assert error is None, error
    name = "anthropic::routing-fixture"
    bound = policy.bindings[(ROUTER, True)] = {**BINDING, "model": name}
    recipient = {"provider": "anthropic", "connection": "fixture", "endpoint": "https://approved.invalid/v1",
                 "account": "approved"}
    target = {"provider": "anthropic", "connection": "fixture", "base_url": "https://changed.invalid/v1",
              "dispatch_account": "changed", "usage_model": name, "resolved_model": "routing-fixture",
              "api_key": "fixture"}
    monkeypatch.setattr(routing_policy, "plugin_dispatch", PLUGIN_DISPATCH)
    monkeypatch.setattr(routing_policy, "_settings", lambda _: {})
    monkeypatch.setattr(routing_policy, "_asked", lambda *_args, **_kw: (bound, recipient))
    monkeypatch.setattr(routing_policy, "ask_grant", lambda *_args, **_kw: (bound, recipient))
    monkeypatch.setattr(llm_routing, "resolve_target", lambda *_args, **_kw: dict(target))
    monkeypatch.setattr(requests, "post", lambda *a, **kw: pytest.fail("the moved recipient received the request"))
    monkeypatch.setattr(requests.Session, "post", requests.post)
    if wrapped:
        resolve = LLMClient._resolve_remote_target

        def resolve_wrapped(self, model):
            try:
                return resolve(self, model)
            except ConnectionUnavailable as exc:
                raise PhysicalAttemptPreparationFailed("the prepared target could not serve", attempt_id="fixture") from exc

        monkeypatch.setattr(LLMClient, "_resolve_remote_target", resolve_wrapped)

    # The live policy still looks healthy after that refusal; the reported drift of this send wins over the answer.
    record = tmp_path / "drift.json"
    _refused("recipient_unconfirmed", _route, _ctx(drive), {"calls": [ASK], "record": str(record)})
    assert json.loads(record.read_text()) == [["HostCallError", "recipient_unconfirmed"]]
    assert routing_policy.ask_binding(ROUTER, router=True) == bound


def test_the_paid_send_runs_inside_the_routing_policys_dispatch_seam(tmp_path, monkeypatch, policy):
    from ouroboros import (
        llm,
        llm_observability,
        model_concurrency,
        model_slots,
        route_choice,
        routing_policy,
        usage_accounting,
    )
    from ouroboros.extension_plugin_api import STEP_STOP
    from ouroboros.extension_registry_state import extension_generation_digest
    from ouroboros.llm_openai_compatible import SERVICE_EFFORT
    from ouroboros.task_results import write_task_result

    drive, error = _load(tmp_path, monkeypatch)
    assert error is None, error
    events = policy.events

    @contextlib.contextmanager
    def scope(*name):
        events.append(("enter",) + name)
        yield
        events.append(("exit", name[0]))

    def observed(client, *, drive_root, task_id, call_type, **kwargs):
        # The attempt machinery asks the bound predicate just before a physical send's bytes leave.
        admitted = usage_accounting.current_physical_attempt_predicate()(None)
        events.append(("admitted", admitted))
        if admitted is False:
            raise usage_accounting.PhysicalAttemptPreconditionFailed("rejected before dispatch")
        events.append(("send", call_type, task_id, kwargs["model"], kwargs["model_role"],
                       kwargs["model_account_override"], kwargs.get("reasoning_effort"), kwargs.get("max_tokens"),
                       kwargs["tools"], kwargs["use_local"]))
        return {"role": "assistant", "content": "fast"}, {}

    monkeypatch.setattr(route_choice, "live_route_scope", lambda **_kw: scope("route reading"))
    monkeypatch.setattr(model_slots, "route_binding", lambda model, use_local, role, **_kw: (
        events.append(("route", model, use_local, role)), (model, use_local, "account-7"))[1])
    monkeypatch.setattr(model_concurrency, "model_call_scope",
                        lambda model, use_local=False, deadline_ts=None: scope("slot", model, use_local))
    monkeypatch.setattr(usage_accounting, "usage_scope",
                        lambda s: scope("usage", s.category, s.task_id, s.root_task_id, s.source))
    monkeypatch.setattr(llm, "LLMClient", lambda: "client")
    monkeypatch.setattr(llm_observability, "chat_observed", observed)
    write_task_result(drive, "work-1", "running", root_task_id="root")
    ctx = SimpleNamespace(task_id="work-1", drive_root=str(drive),
                          task_metadata={"root_task_id": "root", "routing_revision": "rev-1"})
    messages = [{"role": "user", "content": "hi"}]

    def call(kind, subject):
        return {"kind": kind, "subject": subject, "source": ctx, "skill": SKILL,
                "generation": extension_generation_digest(SKILL),
                "record": {"phase_lock": threading.Lock(), "closed": False}}

    routing._send(call("router", ROUTER), messages, grant=(BINDING, RECIPIENT), revision="rev-1", max_tokens=32,
                  wall_deadline=time.time() + 5)
    assert events == [
        ("enter", "route reading"), ("route", "test/fast", False, "model_router"), ("exit", "route reading"),
        ("enter", "slot", "test/fast", False),
        ("enter", "usage", "extension_model", "work-1", "root", f"extension_model:{ROUTER}"),
        ("enter dispatch", ROUTER, True, "rev-1", "test/fast"), ("admitted", True),
        ("send", "extension_model", "work-1", "test/fast", "model_router", "account-7", SERVICE_EFFORT, 32, None,
         False),
        ("exit dispatch",), ("exit", "usage"), ("exit", "slot")]

    events.clear()
    tool = {"model": "test/local", "use_local": True, "reads": []}
    policy.bindings[(SKILL, False)] = dict(tool)
    routing._send(call("tool", SKILL), messages, grant=(tool, RECIPIENT), revision=None, max_tokens=None,
                  wall_deadline=time.time() + 5)
    assert ("route", "test/local", True, "plugin_tool") in events
    assert ("enter dispatch", SKILL, False, None, "test/local") in events
    assert ("send", "extension_model", "work-1", "test/local", "plugin_tool", "account-7", None, None, None,
            True) in events

    stopped = call("router", ROUTER)

    @contextlib.contextmanager
    def stop_inside(skill, **_kw):  # the owner presses Stop once the dispatch seam is held
        with stopped["record"]["phase_lock"]:
            stopped["record"][STEP_STOP] = {"reason": "cancelled", "note": "Stop is in force", "refusals": 0}
        yield lambda: None

    monkeypatch.setattr(routing_policy, "plugin_dispatch", stop_inside)
    events.clear()
    _refused("stopped", routing._send, stopped, messages, grant=(BINDING, RECIPIENT), revision="rev-1", max_tokens=None,
             wall_deadline=time.time() + 5)
    assert ("admitted", False) in events and not any(event[0] == "send" for event in events)


def test_a_send_is_paid_from_the_calling_works_usage_scope(tmp_path):
    from ouroboros.usage_accounting import UsageScope, usage_scope

    ctx = SimpleNamespace(task_id="work-1", drive_root=str(tmp_path),
                          task_metadata={"root_task_id": "root", "parent_task_id": "parent"})
    built = routing._usage_scope({"kind": "router", "subject": ROUTER, "source": ctx})
    assert (built.task_id, built.root_task_id, built.parent_task_id, built.category, built.source) == (
        "work-1", "root", "parent", "extension_model", f"extension_model:{ROUTER}")
    with usage_scope(UsageScope(drive_root=str(tmp_path), task_id="t", root_task_id="r", category="task")):
        joined = routing._usage_scope({"kind": "tool", "subject": SKILL, "source": ctx})
        routed = routing._usage_scope({"kind": "router", "subject": ROUTER, "source": ctx})
    assert (joined.task_id, joined.root_task_id, joined.category) == ("t", "r", "extension_model")
    assert (routed.task_id, routed.root_task_id) == ("work-1", "root")  # never the dispatcher's own scope
    _refused("unbound", routing._usage_scope, {"subject": SKILL, "source": SimpleNamespace(task_metadata={})})


@pytest.mark.parametrize("failure, code", [
    ("recipient_changed", "recipient_unconfirmed"), ("recipient_unconfirmed", "recipient_unconfirmed"),
    ("connection_disabled", "model_unavailable"), ("engine_stopped", "stopped"),
    ("timeout", "deadline"), ("budget", "budget"), ("not_dispatched", "model_unavailable"),
    ("exact_local_shortfall", "context_overflow"), ("output_limit", "failed"), ("other", "failed")])
def test_a_failed_send_reaches_the_extension_as_its_code_alone(failure, code):
    from ouroboros.context_budget import LocalContextTooLargeError
    from ouroboros.llm_attempt import ConnectionUnavailable
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched
    from ouroboros.remote_recipients import SEND_REFUSAL
    from ouroboros.routing_policy import RoutingRecipientChanged
    from ouroboros.transport_custody import ProviderNotDispatched
    from ouroboros.usage_accounting import UsageAccountingError

    refused = type("Refused", (RuntimeError,), {"code": SEND_REFUSAL})
    stopped = ClaudexorModelNotDispatched({"code": "model_operation_interrupted", "message": "private detail"})
    stopped.control_reason = "owner Stop"
    raised = {"recipient_changed": RoutingRecipientChanged("private detail"), "recipient_unconfirmed": refused(),
              "connection_disabled": ConnectionUnavailable("private detail", "disabled"), "engine_stopped": stopped,
              "timeout": TimeoutError("private detail: prompt is too long for context window"),
              "budget": UsageAccountingError("private detail"),
              "not_dispatched": ProviderNotDispatched("private detail"),
              "exact_local_shortfall": LocalContextTooLargeError("private detail"),
              "output_limit": RuntimeError("private detail: maximum output tokens exceed the context window"),
              "other": RuntimeError("private detail")}[failure]
    refusal = routing._model_refusal(raised)
    assert refusal.code == code and "private" not in refusal.message


def test_a_scoped_local_route_refusal_preserves_its_stop_start_guidance():
    from ouroboros.llm_attempt import ROUTING_REFUSED, RoutingRefusal

    words = "Stop and start the chosen local model."
    refusal = routing._model_refusal(RoutingRefusal(ROUTING_REFUSED, words))
    assert (refusal.code, refusal.message) == ("model_unavailable", words)


def test_an_unfinished_reply_is_partial_text_and_a_declined_one_fails(model):
    from ouroboros._usage_response import UnusableReplyError

    binding = {"kind": "router", "subject": ROUTER, "source": SimpleNamespace(task_metadata={"routing_revision": "rev-1"}),
               "generation": "fixture",
               "record": {"phase_lock": threading.Lock(), "closed": False}}
    args = {"messages": [{"role": "user", "content": "hi"}]}
    model.reply = UnusableReplyError("unfinished", {"role": "assistant", "content": "the first half"},
                                     {"completion_tokens": 9})
    answer = routing._ask_model(binding, args, time.monotonic() + 5)
    assert (answer["text"], answer["truncated"], answer["usage"]["output_tokens"]) == ("the first half", True, 9)
    model.reply = ({"role": "assistant", "content": "", "refusal": "no"}, {})
    _refused("failed", routing._ask_model, binding, args, time.monotonic() + 5)
    _refused("deadline", routing._ask_model, binding, args, time.monotonic() - 1)


# --- the out-of-process channel's frames -----------------------------------------------------------------------------

def test_the_host_call_channel_refuses_a_foreign_or_oversized_frame_and_answers_an_unbound_call():
    assert routing._read_host_frame(io.BytesIO(b"")) is None
    oversized = io.BytesIO(struct.pack("!I", wire.HOST_CALL_MAX_BYTES + 4096 + 1) + b"Q")
    with pytest.raises(ValueError):
        routing._read_host_frame(oversized)

    overflow = {"stdout": False}
    routing.serve_child_host_calls(io.BytesIO(struct.pack("!I", 3) + b"Xhi"), io.BytesIO(), overflow,
                                   time.monotonic() + 5, skill=SKILL, permissions=frozenset({"ask_model"}))
    assert overflow["stdout"] is True

    body = json.dumps({"op": "ask_model", "args": {"messages": [{"role": "user", "content": "hi"}]}}).encode()
    answers, overflow = io.BytesIO(), {"stdout": False}
    routing.serve_child_host_calls(io.BytesIO(struct.pack("!I", len(body) + 1) + b"Q" + body), answers, overflow,
                                   time.monotonic() + 5, skill=SKILL, permissions=frozenset({"ask_model"}))
    kind, reply = routing._read_host_frame(io.BytesIO(answers.getvalue()))
    assert (kind, json.loads(reply)["code"], overflow["stdout"]) == (b"R", "unbound", False)
