"""Build a synthetic offline call through a shipped adapter and check the recorded startup headroom."""
from __future__ import annotations

import pathlib
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from ouroboros import context_fit as fit
from tests import _memory_scale_fixture as scale


def adapter_start(tmp_path, monkeypatch, host_world, skill, model_id, *, window=None, shape="fresh", published=None,
                   published_tools=None):
    """The ``shape`` drive's call start (``rich`` with its twelve MCP servers published through the real manager on
    the drive the call preparation reads; their guides go into ``published``, each server's published tool names, with
    their multiplicity, into ``published_tools``) through the adapter's own setup: the real ``ToolRegistry``, the call feature's
    ``INITIAL_TOOLS``, ``call_tools`` and ``session_options``, the ordinary builder for the call's messages, then
    ``realtime_setup.session_candidate`` with the adapter's registered session factory and a ``connect`` that fails the
    test. ``window`` narrows the catalogue's window for the candidate only (the ordinary build keeps the declared one).
    Builds the same ``LiveConversationTurn`` and settings as an owner call, without consulting credentials or opening a
    socket. Returns ``(session_candidate's answer, connection attempts)``; the plugin is loaded as a package."""
    import asyncio
    import importlib.util
    import sys
    from dataclasses import replace

    from ouroboros import capability_evidence as ce, config, context, live_conversation
    from ouroboros.call_peers import LiveCallHub
    from ouroboros.call_protocol import CallSpec
    from ouroboros.contracts.realtime import RealtimeSetupError
    from ouroboros.realtime_setup import session_candidate
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.tools.tool_context import ToolContext
    from skills.live_conversation.call_setup import INITIAL_TOOLS, call_tools, session_options
    from skills.live_conversation.plugin import validate

    path = pathlib.Path(__file__).resolve().parents[1] / "skills" / skill / "plugin.py"
    spec = importlib.util.spec_from_file_location(f"_adapter_start_{skill}", path,
                                                  submodule_search_locations=[str(path.parent)])
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    providers, attempts = {}, []

    def register_provider(name, **registration):
        providers[f"{skill}:{name}"] = dict(registration, extension_generation="synthetic")

    api = SimpleNamespace(register_realtime_provider=register_provider,
                          get_settings=lambda *_a, **_kw: pytest.fail("sizing read settings or an account"))
    module.register(api)
    provider, = providers
    call_config = validate({"enabled": True, "provider": provider, "model": model_id})
    drive = scale.installed(tmp_path, shape)
    # The data root is the drive before anything publishes: catalogues published on another root are dropped by the
    # ordinary settings refresh of the call preparation (``mcp_client`` rebinds to the root it reads).
    monkeypatch.setattr(config, "DATA_DIR", drive)
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: drive)
    if shape == "rich":
        from ouroboros import mcp_client
        monkeypatch.setenv("OUROBOROS_DATA_DIR", str(drive))
        _registry, guides = scale.mcp_registry(drive, monkeypatch)
        facts = mcp_client.get_manager().server_facts()
        assert all(facts[server]["instructions"] == guide for server, guide in guides.items())
        if published is not None:
            published.update(guides)
        if published_tools is not None:
            from collections import Counter
            for tool in mcp_client.get_manager().list_tools_for_registry():
                published_tools.setdefault(tool["server_id"], Counter())[tool["raw_name"]] += 1
    env, memory = scale.env_on(drive)
    # Only the grant check and publication lookup are synthetic; the turn and settings are production builders.
    monkeypatch.setattr(live_conversation, "call_offer", lambda _config: {"offered": True})
    monkeypatch.setattr(live_conversation, "loaded_provider", providers.__getitem__)
    spec = CallSpec("fixture-call", 1, provider, model_id, call_config.voice, client_message_id="call:fixture-call:open")
    feature = dict(key="live_conversation:call", initial_tools=INITIAL_TOOLS, call_tools=call_tools(drive))
    turn = live_conversation.LiveConversationTurn(feature, call_config, spec, publish=lambda _event: None)
    model = turn.catalog_model
    task = dict(host_world.task, text=turn.opening, chat_id=spec.chat_id, model=turn.model,
                origin_message_ref={"chat_id": spec.chat_id, "client_message_id": spec.client_message_id},
                metadata={"execution_transport": turn.request, "host_fact": {"kind": "call_open", "call_id": spec.call_id}})
    ctx = ToolContext(repo_dir=env.repo_dir, drive_root=drive, branch_dev="test", task_id=task["id"], current_chat_id=1,
                      is_direct_chat=True, task_metadata=task["metadata"], task_contract={})
    registry = ToolRegistry(env.repo_dir, drive)
    registry.set_context(ctx)
    monkeypatch.setattr(context, "get_context_mode", lambda: "nano")
    monkeypatch.setattr(fit, "main_output_reserve_tokens", lambda **_kw: 16_384)
    scope = f"{skill}-{shape}-start"
    route = dict(provider=turn.route.accounting_provider, model=turn.model, base_url=turn.route.endpoint,
                 use_local=False, model_role="main", options={})
    evidence = SimpleNamespace(route_fp=scope, status="confirmed", stale=False,
                               window_tokens=model.facts.conversation_window_tokens, source=model.facts.source,
                               route_facts=asdict(model.facts))
    selection = initial_tool_schemas(registry, context_mode="max", standing=False, schema_names=INITIAL_TOOLS)
    rows, _cap = context.build_llm_messages(env, memory, task, ctx=ctx, tool_schemas=selection, tool_registry=registry,
                                            nano_base=INITIAL_TOOLS,
                                            route_resolver=lambda _task, allow_fetch: (route, evidence))
    if window is not None:
        turn.catalog_model = replace(model, facts=replace(model.facts, conversation_window_tokens=window,
                                                          accepted_input_tokens=None))
    host = live_conversation.ConversationHost(turn, ctx, rows, registry, task, "", LiveCallHub(turn.spec))

    def connect(*_a, **_kw):
        attempts.append(1)
        pytest.fail("sizing tried to connect")

    def factory(*args, **kwargs):
        return providers[provider]["session"](*args, connect=connect, **kwargs)
    try:
        return session_candidate(host, factory, session_options(host), observation_fp=scope), attempts
    except RealtimeSetupError as refused:
        refused.measured = host.trace.get("fit_refusal", {}).get("fit", {}).get("measurement")  # what the call recorded of its size
        raise
    finally:
        asyncio.run(host.finish())
        host.wire.close()


START_ROOM = "Start room is smaller than requested"


def assert_start_room(proof, window):
    """The start's work-room record: present, consistent with the window, the selected input and the reserve, and, when
    less than the requested eighth is left, the recorded reason with the owner-facing detail. Its delivery (the in-model
    row when it fits, the owner's progress line otherwise) is pinned in tests/test_live_start_room.py and
    tests/test_live_conversation.py."""
    measured, room = proof["fit"]["measurement"], proof["work_room"]
    left = window - measured["estimated_input_tokens"] - measured["response_reserve_tokens"]
    assert room["remaining_tokens"] == left and room["requested_tokens"] == -(-window // 8)
    short = left < room["requested_tokens"]
    assert (room["deficit_tokens"] > 0) is short
    if short:
        assert room.get("reason") == "start_room_shortfall" and START_ROOM in room.get("detail", "")
