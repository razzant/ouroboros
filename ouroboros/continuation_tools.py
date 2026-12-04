"""Reconcile cold-resume residency only after its frozen prefix was re-rendered.

The answered-send observer owns baseline identity; the route owns its physical
schema limit. This owner stages current contracts, checks history against the
fitted candidate; only the final context frame adopts its list and notes.
History calls take precedence at the ceiling. A missing history contract keeps the frozen array when mode and
cap permit. Roomier returns reconsider actor-selected names, including choices older checkpoints saved without
an omission list; entering Nano does not turn unselected full-mode extras into choices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ouroboros import transcript_prefix
from ouroboros.tool_policy import (
    adopt_route_omissions,
    format_capability_omissions,
    initial_tool_schemas,
    omitted_purpose_rows,
    route_omitted_names,
    route_omitted_purposes,
    route_tool_omission_purposes,
    routine_capability_omissions,
)
from ouroboros.window_learning import RouteSchemas, fit_route_schemas


def _by_name(schemas: list) -> dict:
    return {schema["function"]["name"]: schema for schema in schemas}


def capture_schema_choices(ctx: Any) -> dict:
    fields = ({"actor_loaded_tool_names": sorted(ctx._actor_loaded_tool_names)}
              if hasattr(ctx, "_actor_loaded_tool_names") else {})
    if omitted := route_omitted_names(ctx):
        fields["route_left_out_tool_names"] = sorted(omitted)
        if shown := route_omitted_purposes(ctx):
            fields["route_left_out_tool_purposes"] = dict(shown)
    return fields


def restore_schema_choices(ctx: Any, state: dict) -> None:
    # Keep the set enable_tools closes over. A saved purpose records what was shown, never authority.
    if (loaded := getattr(ctx, "_actor_loaded_tool_names", None)) is not None:
        loaded.update(state.get("actor_loaded_tool_names") or ())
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


def frozen_tool_frame(tools, frozen):
    """Keep the wire list; price updated guidance from today's visible catalog, not from the checkpoint."""
    omitted = route_omitted_names(tools._ctx)
    missing = sorted(omitted - _by_name(frozen).keys())
    if missing:
        visible = initial_tool_schemas(tools, context_mode="nano", schema_names=missing, standing=False)
        current = route_tool_omission_purposes(missing, visible)
        shown = route_omitted_purposes(tools._ctx)
        changed = {name: text for name, text in current.items() if shown.get(name) != text}
        if changed:  # An old checkpoint did not record what was shown; refresh it once, too.
            text = "[SYSTEM NOTICE]\nCurrent purposes of tools still outside the saved list:\n" + "\n".join(
                omitted_purpose_rows(sorted(changed), changed))
            return RouteSchemas(frozen, [{"role": "user", "content": text}], tuple(sorted(omitted)), changed)
    return RouteSchemas(frozen, [])


def frozen_tools_intact(tools, frozen, messages, mode, limit):
    previous, before_tools = transcript_prefix._baseline(tools._ctx)
    # Older checkpoints saved the actor's choices, but not the route's omissions.
    # Re-resolve a choice that's missing from the saved list if it might fit now.
    missing_choices = set(getattr(tools._ctx, "_actor_loaded_tool_names", ())) - _by_name(frozen).keys()
    room_for_omissions = (limit is None or len(frozen) < limit) and (
        missing_choices or route_omitted_names(tools._ctx))
    return (isinstance(previous, list) and bool(previous) and bool(messages)
            and not room_for_omissions
            and (limit is None or len(frozen) <= limit)
            and previous[0] == transcript_prefix.message_digest(messages[0])
            and before_tools == transcript_prefix.tools_digest(frozen) and not _gateway_due(tools, frozen, mode))


def _gateway_due(tools: Any, frozen: list, mode: str) -> bool:
    """A list saved before ``call_tool`` existed lacks it while a fresh start in ``mode`` carries it: adopting
    the current standing list once (with its notice) avoids dragging legacy full-catalog tool lists."""
    from ouroboros.tool_capabilities import TOOL_GATEWAY_NAME as gateway

    return gateway not in _by_name(frozen) and gateway in _by_name(initial_tool_schemas(tools, context_mode=mode))


@dataclass
class RestoredTools:
    fitted: RouteSchemas
    change: dict | None = None

    def price(self):
        return self.fitted.price()

    def adopt(self, tools, frozen, messages):
        """Publish this frame's own rows, plus its unchanged or reconciled catalog."""
        ctx = tools._ctx
        self.fitted.adopt(ctx, frozen, messages, by="continuation_restored")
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


def reconcile_restored_tools(tools: Any, state: dict, messages: list, mode: str, *, saved_mode, model, limit, held) -> RestoredTools:
    """Price one permitted catalog and its exact notices without adopting either."""
    from ouroboros.tool_capabilities import TOOL_GATEWAY_NAME

    ctx, frozen = tools._ctx, state["tool_schemas"]
    old, history = _by_name(frozen), history_tool_names(messages)
    loaded = getattr(ctx, "_actor_loaded_tool_names", set())
    migrating_to_door = (TOOL_GATEWAY_NAME not in old
                         and TOOL_GATEWAY_NAME in _by_name(initial_tool_schemas(tools, context_mode=mode)))
    retained = set() if migrating_to_door else (set(old) if mode != "nano" or saved_mode == "nano" else set())
    if mode != "nano" and not migrating_to_door:
        retained |= route_omitted_names(ctx)
    candidate = initial_tool_schemas(tools, context_mode=mode, schema_names=sorted(loaded | history | retained))
    # Retain only exact historical wire rows whose name is now alias-hidden (e.g. legacy ``call_mcp_tool``)
    # so migration adopts the new standing list + ``call_tool`` without dragging the entire pre-upgrade catalog
    # and while keeping the existing transcript representable on custom Chat routes.
    present_names = _by_name(candidate)
    for hist_name in sorted((history & old.keys()) - present_names.keys()):
        if migrating_to_door or hist_name == "call_mcp_tool":
            candidate.append(old[hist_name])
    legacy = (set() if migrating_to_door
              else set(old) if mode == saved_mode and "actor_loaded_tool_names" not in state else set())
    fitted = fit_route_schemas(tools, messages, candidate, model, limit, loaded=loaded | legacy, history=history,
                               refreshed_full=mode != "nano")
    current = _by_name(fitted.schemas)
    before, after = (transcript_prefix.tools_digest(schemas) for schemas in (frozen, fitted.schemas))
    missing = (history & old.keys()) - current.keys()
    if missing and mode == saved_mode and (limit is None or len(frozen) <= limit):
        why = {"role": "user", "content": ("[SYSTEM NOTICE]\nThe saved tool set was kept: the current tool set after route fitting "
                "cannot represent tools in this task's history: " + ", ".join(sorted(missing)) + ".")}
        return RestoredTools(RouteSchemas(frozen, [why, *held.notice], held.left_out, held.purposes_shown))
    if after == before:
        return RestoredTools(fitted)
    added, removed = sorted(current.keys() - old.keys()), sorted(old.keys() - current.keys())
    changed = sorted(name for name in current.keys() & old.keys()
                     if transcript_prefix.tools_digest([current[name]]) != transcript_prefix.tools_digest([old[name]]))
    fitted.notice.insert(0, {"role": "user", "content": (
        "[SYSTEM NOTICE]\nThe tool set changed since this task's last request: "
        f"+added {', '.join(added) or 'none'}; −removed {', '.join(removed) or 'none'}; "
        f"~changed {', '.join(changed) or 'none'}.")})
    fact = {"checkpoint_kind": "continuation_tools_changed", "from_tools_digest": before,
            "to_tools_digest": after, "added": added, "removed": removed, "changed": changed}
    return RestoredTools(fitted, fact)
