"""The Settings and setup Test of a started built-in server (``LocalModelManager.test_tool_calling``): one
short chat and one tool call, each an ordinary generation that takes the server's own queue slot."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional


def _call_name(call: Any) -> str:
    """The function name of a call the SDK returned (an object) or a reader read (a dict)."""
    function = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
    name = function.get("name") if isinstance(function, dict) else getattr(function, "name", None)
    return name if isinstance(name, str) else ""


def run_tool_calling_test(port: int) -> Dict[str, Any]:
    """Run basic chat and tool-call checks against the local server.

    Both probes are ordinary generations of the built-in model: each takes the server's own queue slot
    (``model_concurrency.built_in_route``) inside its physical sender, as the local lane's sends do, so a
    probe never opens beside a generation and the server's own count cannot enter while one is open. The
    send time starts after that slot, so a queued probe reports its own generation, not its wait. The owner
    pressed Test and waits for its answer, so its sends rank as a turn the owner awaits
    (``model_concurrency.owner_action_calls``): in arrival order with their chat turns, a background
    generation gives way to them, and a yield never cuts or fails the Test.

    The slot names THIS server's endpoint (the port read once at probe start, the one ``start_server``
    accepted) because the client below sends there: ``built_in_route`` otherwise names the lane's configured
    port, and a server listening elsewhere is a different one whose queue this probe must neither join nor
    block. One read also keeps a host that moves the port between them from splitting the address the SDK
    calls from the queue it holds onto.
    """
    from openai import OpenAI
    from ouroboros.local_model_server import LOCAL_WIRE_API_KEY
    from ouroboros.model_concurrency import built_in_route, limit_physical_send, owner_action_calls
    from ouroboros.net_transport import local_http_client, observe_sends
    from ouroboros.usage_accounting import (
        AttemptRequest,
        UsageAccountingError,
        UsageScope,
        current_usage_scope,
        execute_physical_attempt,
        usage_scope,
    )

    client = observe_sends(OpenAI(
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key=LOCAL_WIRE_API_KEY,
        max_retries=0,
        http_client=local_http_client(extra_ca=False),  # as the lane's own client: no proxy is asked for this computer
    ))
    # The queue this server's generations and its own count share, at the endpoint the client below reaches.
    route = built_in_route(port)

    def _dispatch_probe(payload: Dict[str, Any], counted: Optional[Dict[str, Any]] = None) -> Any:
        """Send ``payload`` in the server's queue slot; ``counted``, when given, first takes the server's exact count of
        this very request there (``LocalModelManager.measure_prepared_input``), as the lane's sends do."""
        request = AttemptRequest(
            model="local-model",
            provider="local",
            prompt_tokens_estimate=max(0, len(str(payload)) // 4),
            max_completion_tokens=int(payload.get("max_tokens") or 0),
            source="capability_probe.local_model",
        )
        elapsed = {"send": 0.0}

        def _send() -> Any:
            if counted is not None:
                from ouroboros.local_model import get_manager

                counted.update(get_manager().measure_prepared_input(payload, expected_port=port) or {})
            started = time.monotonic()
            try:
                return client.chat.completions.create(**payload)
            finally:
                elapsed["send"] = time.monotonic() - started

        def _attempt() -> Any:
            with owner_action_calls():  # the owner's own action, awaited like a turn of theirs
                return execute_physical_attempt(request, limit_physical_send(route, _send))

        if current_usage_scope() is not None:
            response = _attempt()
        else:
            with usage_scope(UsageScope(
                task_id="system:capability_probe",
                root_task_id="system:capability_probe",
                category="capability_probe",
                non_task_operation=True,
                source="capability_probe.local_model",
            )):
                response = _attempt()
        return response, elapsed["send"]

    result: Dict[str, Any] = {
        "success": False,
        "chat_ok": False,
        "tool_call_ok": False,
        "details": "",
        "tokens_per_sec": 0.0,
    }

    try:
        resp, elapsed = _dispatch_probe({
            "model": "local-model",
            "messages": [{"role": "user", "content": "Say hello in one word."}],
            "max_tokens": 32,
        })
        text = (resp.choices[0].message.content or "") if resp.choices else ""
        tokens = resp.usage.completion_tokens if resp.usage else len(text.split())
        result["chat_ok"] = bool(text.strip())
        if elapsed > 0 and tokens > 0:
            result["tokens_per_sec"] = round(tokens / elapsed, 1)
    except UsageAccountingError:
        raise
    except Exception as e:
        result["details"] = f"Basic chat failed: {e}"
        return result

    try:
        from ouroboros.llm_local import carry_template_effort
        from ouroboros.settings_scales import effort_range

        tools = [{
            "type": "function",
            "function": {
                "name": "get_time",
                "description": "Returns the current time.",
                "parameters": {"type": "object", "properties": {}},
            },
        }]
        payload = {
            "model": "local-model",
            "messages": [{"role": "user", "content": "What time is it? Use the get_time tool."}],
            "tools": tools,
            "tool_choice": "auto",
            "max_tokens": 1024,  # room for the thought a reasoning model writes before its call
        }
        # The tool check runs in the mode Main works in: Main's template switch at the owner's working effort
        # (``llm_local.carry_template_effort``), so a model that reasons there writes its thought here too.
        carry_template_effort(payload, effort_range()["recommended"], keeps_reasoning=True)
        counted: Dict[str, Any] = {}
        resp, _elapsed = _dispatch_probe(payload, counted)
        msg = resp.choices[0].message if resp.choices else None
        tool_calls = list(getattr(msg, "tool_calls", None) or []) if msg else []
        if msg and not tool_calls and getattr(msg, "content", None):
            from ouroboros.llm import LLMClient
            from ouroboros.llm_local import counted_gemma4_tail, counted_think_opened
            from ouroboros.local_reply_grammar import read_gemma4_reply

            # The lane's two readers (``llm_local._chat_local``), with what this very request's exact count says of how
            # its prompt ended; without such a count the reply's first marker alone decides, as in the lane.
            target = {"provider": "local", "local_input_measurement": counted}
            tail = counted_gemma4_tail(target, payload)
            reply = {"content": msg.content, "tool_calls": []}
            parsed = (read_gemma4_reply(reply, tools, tail=tail, tool_choice=payload["tool_choice"])
                      or LLMClient._parse_tool_calls_from_content(
                          reply, {"get_time"}, think_opened=counted_think_opened(target, payload)))
            tool_calls = parsed.get("tool_calls") or []
        # A call, and every call of the one tool it offered, read or returned: another beside it is no proof.
        if tool_calls and all(_call_name(call) == "get_time" for call in tool_calls):
            result["tool_call_ok"] = True
        else:
            result["details"] = "Model returned text instead of tool_call"
    except UsageAccountingError:
        raise
    except Exception as e:
        result["details"] = f"Tool call test failed: {e}"  # success needs both checks, on every exit
        return result

    result["success"] = result["chat_ok"] and result["tool_call_ok"]
    if result["success"]:
        result["details"] = "All tests passed"
    elif result["chat_ok"] and not result["tool_call_ok"]:
        result["details"] = (
            "Chat works but tool calling failed. "
            "This model may not work for main agent tasks. "
            "Consider using it for Light/Consciousness only."
        )
    return result
