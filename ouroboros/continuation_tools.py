"""Reconcile a cold resume's saved tool list with today's permitted catalog.

Every cold resume selects its list anew, whatever became of its system row: one kept because that row stayed the same
would carry a withdrawn tool, or an old contract under a current name. The standing selector owns what stands by itself
(its seed, the install's pins, pinned servers); the work adds what it loaded and what its history calls, each under its
current definition. A name an earlier request merely carried is not a choice. One body selects the same list in the same
order and bytes in every process, so an unchanged catalog repeats the start a provider cached, without a saved copy of
it (a checkpoint's copy, sorted JSON, is replaced by those bytes); a difference is adopted at once and named. A tool the
history calls and the catalog offers no more leaves only its own definition, which a route may need to read that
history: the return that finds it withdrawn says so, the checkpoint keeps the name, and the return that finds it offered
again says that. The same set in another order is the same start only where its sender sorts it (``sender_identity``).
The route owns its physical schema limit. This owner stages that list and fits it, history calls first at the ceiling;
only the final context frame adopts it and its notes. Roomier returns reconsider names the work loaded, including choices
older checkpoints saved without an omission list; entering Nano does not turn unselected full-mode extras into choices.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from ouroboros import transcript_prefix
from ouroboros.tool_policy import (
    adopt_route_omissions,
    format_capability_omissions,
    initial_tool_schemas,
    route_omitted_names,
    route_omitted_purposes,
    routine_capability_omissions,
)
from ouroboros.window_learning import RouteSchemas, fit_route_schemas


HISTORY_ONLY_ATTR = "_history_only_tool_names"  # the names a return said only the history declares


def _by_name(schemas: list) -> dict:
    return {schema["function"]["name"]: schema for schema in schemas}


def _contracts(schemas: list) -> dict:
    """What a call to each tool is held to, whatever order its definition's members stand in."""
    return {name: json.dumps(schema, sort_keys=True) for name, schema in _by_name(schemas).items()}


def _told(state: dict) -> set:
    return {name for name in state.get("history_only_tool_names") or () if isinstance(name, str)}


def capture_schema_choices(ctx: Any) -> dict:
    fields = ({"actor_loaded_tool_names": sorted(ctx._actor_loaded_tool_names)}
              if hasattr(ctx, "_actor_loaded_tool_names") else {})
    if told := getattr(ctx, HISTORY_ONLY_ATTR, None):  # declared for the history alone, as a return told the work
        fields["history_only_tool_names"] = sorted(told)
    if omitted := route_omitted_names(ctx):
        fields["route_left_out_tool_names"] = sorted(omitted)
        if shown := route_omitted_purposes(ctx):
            fields["route_left_out_tool_purposes"] = dict(shown)
    return fields


def restore_schema_choices(ctx: Any, state: dict) -> None:
    # Keep the set enable_tools closes over. A saved purpose records what was shown, never authority.
    if (loaded := getattr(ctx, "_actor_loaded_tool_names", None)) is not None:
        loaded.update(state.get("actor_loaded_tool_names") or ())
    setattr(ctx, HISTORY_ONLY_ATTR, _told(state))
    if isinstance(omitted := state.get("route_left_out_tool_names"), list):
        shown = state.get("route_left_out_tool_purposes")  # absent in names-only checkpoints
        adopt_route_omissions(ctx, (name for name in omitted if isinstance(name, str) and name),
                              purposes={n: p for n, p in shown.items() if isinstance(p, str)}
                              if isinstance(shown, dict) else None)


def history_tool_names(messages: list) -> set[str]:
    """Both canonical calls and native content blocks carry history contracts.

    Private native custody receipts replay only with matching canonical calls;
    those names are already covered here, without decoding opaque receipts.
    """
    names = set()
    for message in messages:
        for call in message.get("tool_calls") or ():
            name = (call.get("function") or {}).get("name")
            if name:
                names.add(name)
        content = message.get("content")
        if isinstance(content, list):
            names.update(block["name"] for block in content if isinstance(block, dict)
                         and block.get("type") == "tool_use" and block.get("name"))
    return names


def restore_omissions(tools):
    omissions = routine_capability_omissions(
        tools.capability_omissions() if hasattr(tools, "capability_omissions") else [])
    return ([{"role": "user", "content": "[SYSTEM NOTICE]\n" + "\n".join(format_capability_omissions(omissions))}]
            if omissions else [])


@dataclass
class RestoredTools:
    fitted: RouteSchemas
    change: dict | None = None
    same: bool = False  # today's contracts are the ones last sent (the order is ``sender_identity``'s)
    history_only: frozenset = frozenset()  # what the checkpoint keeps as told (``HISTORY_ONLY_ATTR``)

    def price(self):
        return self.fitted.price()

    def adopt(self, tools, frozen, messages):
        """Publish this frame's own rows, plus its unchanged or reconciled catalog."""
        ctx = tools._ctx
        self.fitted.adopt(ctx, frozen, messages, by="continuation_restored")
        setattr(ctx, HISTORY_ONLY_ATTR, set(self.history_only))
        loaded = getattr(ctx, "_actor_loaded_tool_names", set())
        loaded.intersection_update(name for name in loaded if tools.get_schema_by_name(name) is not None)
        if not self.change:
            return False
        from ouroboros.loop_messages import _emit_checkpoint_event

        trace = getattr(ctx, "_execution_trace", None)
        if isinstance(trace, dict):
            trace.setdefault("continuation_tools", []).append(self.change)
        drive_logs = getattr(ctx, "drive_logs", None)
        _emit_checkpoint_event(getattr(ctx, "event_queue", None), getattr(ctx, "task_id", ""),
                               drive_logs() if callable(drive_logs) else drive_logs, self.change)
        return True


def reconcile_restored_tools(tools: Any, state: dict, messages: list, mode: str, *, saved_mode, model, limit) -> RestoredTools:
    """Price one permitted catalog and its exact notices without adopting either."""
    from ouroboros.tool_capabilities import TOOL_GATEWAY_NAME

    frozen = state["tool_schemas"]
    old, history = _by_name(frozen), history_tool_names(messages)
    chosen = set(getattr(tools._ctx, "_actor_loaded_tool_names", ()))
    if "actor_loaded_tool_names" not in state and (mode != "nano" or saved_mode == "nano") and (
            TOOL_GATEWAY_NAME in old or TOOL_GATEWAY_NAME not in _by_name(initial_tool_schemas(tools, context_mode=mode))):
        chosen |= old.keys()  # an older body recorded no choices: its names stay, except where its list moves to the door
    offered = initial_tool_schemas(tools, context_mode=mode, schema_names=sorted(chosen | history))
    ended = sorted((history & old.keys()) - _by_name(offered).keys())
    fitted = fit_route_schemas(tools, messages, [*offered, *(old[name] for name in ended)], model, limit, loaded=chosen,
                               history=history, refreshed_full=mode != "nano")
    was, now, said, fact = _contracts(frozen), _contracts(fitted.schemas), [], None
    before, after = (transcript_prefix.tools_digest(schemas) for schemas in (frozen, fitted.schemas))
    if now != was:  # names and contracts; another order of the same ones is today's order and changes nothing to say
        added, removed = sorted(now.keys() - was.keys()), sorted(was.keys() - now.keys())
        changed = sorted(name for name in now.keys() & was.keys() if now[name] != was[name])
        said.append("The tool set changed since this task's last request: "
                    f"+added {', '.join(added) or 'none'}; −removed {', '.join(removed) or 'none'}; "
                    f"~changed {', '.join(changed) or 'none'}.")
        fact = {"checkpoint_kind": "continuation_tools_changed", "from_tools_digest": before,
                "to_tools_digest": after, "added": added, "removed": removed, "changed": changed}
    # An old spelling the catalog only hides still runs; every other name it lacks is gone for this work. Each change
    # of that is said once, against what the checkpoint keeps as told, by the catalog this return read.
    gone, told = [name for name in ended if not tools.is_builtin(name) or tools.policy_hidden_reason(name)], _told(state)
    if withdrawn := [name for name in gone if name not in told]:
        said.append("Still declared only because this task's history calls them, not offered now: "
                    + ", ".join(withdrawn) + ".")
    if back := sorted(told & _by_name(offered).keys()):
        said.append("Offered again: " + ", ".join(back) + ".")
    if said:
        fitted.notice.insert(0, {"role": "user", "content": "[SYSTEM NOTICE]\n" + "\n".join(said)})
    return RestoredTools(fitted, fact, same=after == before, history_only=frozenset(gone))
