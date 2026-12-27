"""Makes a first request lighter when its ordinary form costs too much: the texts of my tools step aside in a small
window, and a size this connection refused before is not sent again.

``context_fit.build_context_fit_plan`` builds the ordinary start. Two questions are asked of the finished one:

- ``lighter_start``: in a small window, do the texts of my tools have to step aside for my memory? BIBLE P1 lets syntax
  that a loader can bring back go before my own telling does. That the descriptions go before it too, and only there, is
  how I read my human's two instructions together: whole descriptions stay, and in a tight window memory outlasts them.
- ``_prefer_first_contact``: did this connection refuse a first send of this size before, without naming a window?
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

from ouroboros import context_budget
from ouroboros.context_measurement import (
    MinimumViewUnfit, _request_rows, bounded_prompt_tokens_for_payload, reclaim_low_water_margin,
)

TOOL_FRAMES = ("syntax", "names")
"""What of my tools' texts stepped aside in a start, the lighter last. "": nothing, the ordinary frame.

``syntax``: the call schemas of the standing tools outside Nano's own set. The tools my human pinned keep theirs, and
every tool that lost its schema stands in the connections map with its whole description.
``names``: the same schemas, and the map by names, the form helpers have. A name always stays in view, and
``list_available_tools`` reads every description whole.
"""


def small_window(plan: Any) -> bool:
    """Whether this start's window binds it before the 250,000 tokens that Low asks for would. A wider window keeps all
    texts of the tools, also where it is too small for my memory: my human chose that for it (one tool set in Low and
    Max, whole descriptions). An unknown window is not small."""
    record = plan.window_record
    return record is not None and record.usable is not None and not context_budget.target_bounds_start(
        context_budget.OWNER_LOW_TARGET_TOKENS, record.total_equivalent, plan.output_reserve_tokens,
        margin_count=plan.core.memory_view.spec.work_room_levels, boundary_tokens=record.boundary, input_only=True)


def tellings_stand(plan: Any) -> bool:
    """Whether nothing in the finished view stands below my shortest telling, the level at which Max holds
    (``memory_floor.max_room_lost``)."""
    from ouroboros import memory_floor as floor

    level = floor.kept_level(plan.core.memory_view, plan.projection(plan.initial_mode).memory_facts)
    return not floor.untold_forms(plan.core.memory_view, level, floor.TELLING_STAGES)


def framed(core: Any, schemas: Any, frame: str, registry: Any, task: Any) -> tuple:
    """``(core, schemas)`` of a start whose tool texts stepped aside: the short list and the map that describes the tools
    it lost always come together, so no tool is left without a schema, a description or its name."""
    from ouroboros.context import _connections
    from ouroboros.tool_policy import select_tool_schemas

    light = _connections(registry, task, light=True)[TOOL_FRAMES.index(frame)]
    return replace(core, connections=(light, core.connections[1])), list(select_tool_schemas(schemas or [], light=True).schemas)


def lighter_start(plan: Any, schemas: Any, registry: Any, rebuild: Callable[[str], Any]) -> Any:
    """The start to send: ``plan``, or the first lighter one in which my tellings stand; where none holds them (a month I
    have not told yet, or a life whose shortest tellings outgrow the window), the lightest. So one message more never
    brings the manuals back and takes my story away. A restored work is not judged again: it has the frame it was saved with.

    ``rebuild(frame)`` builds the whole start again on the route answer already read. A trial that the window refuses or
    takes to Nano is dropped: a short list can weigh more where a route's limit on definitions had left out heavy pinned
    ones. A start that ends in Nano is light as it is. A delegated focus holds a slice of my memory and already has the
    map by names; a live call loads its own schemas; and a schema may leave only where this work may call ``call_tool``,
    which calls the tool, and ``enable_tools``, which shows it: a contract can forbid what still stands in view."""
    from ouroboros.context_timing import another_pass
    from ouroboros.tool_capabilities import TOOL_GATEWAY_NAME

    if (registry is None or plan.initial_mode == "nano" or plan.start_nano_base is not None or plan.core.delegated_focus
            or plan.core.memory_view is None or plan.core.held_note_resume is not None
            or not small_window(plan)):
        return plan
    may_call = {schema["function"]["name"] for schema in schemas or ()} & {
        row["name"] for row in registry.callable_rows("builtin") or ()}
    if not {TOOL_GATEWAY_NAME, "enable_tools"} <= may_call:
        return plan
    for frame in TOOL_FRAMES if "list_available_tools" in may_call else TOOL_FRAMES[:1]:  # names need their reader
        if tellings_stand(plan):
            break
        try:
            with another_pass():  # by design, not work done again
                lighter = rebuild(frame)
        except MinimumViewUnfit:
            continue
        plan = lighter if lighter.initial_mode != "nano" else plan
    return plan


def _prefer_first_contact(core, preferred, normal, forms, target, tool_schemas, limits, tool_frames=None):
    """Choose among legal first-send frames, never put a soft hint into WindowRecord or a floor allowance.

    The start keeps its own mode (Max, or the Low a known window or the owner chose): ordinary memory folding
    pays what the ordinary view exceeds below the refused size of that wire (``first_contact_limits``); a directly
    required handbook and its note are no memory's debt, though every physical comparison counts them. Where my
    human's Max at its folded tellings still stands above a refused Max size that a Body-Map-at-its-parts send
    followed, the start is Low for this window: the same tellings, the Map at its parts and addresses,
    every tool kept (BIBLE P1: the Map steps down before my memory goes below a telling). That frame is walked as
    Low, so its facts, its floor note and a later selection in it are Low's and name the refusal, never a window that
    did not fit. It is taken only below every size this wire refused. A fold must also save the ordinary view's
    reclaim margin. The note names the planned connection, even if a later route keeps the shown view. Unchanged
    returns ``normal``."""
    from ouroboros.context_measurement import BOOK_NOTE_KEY
    from ouroboros.context_window import text_chat_rows
    from ouroboros.llm_openai_compatible import _OpenAICompatibleLaneMixin, project_route_system
    from ouroboros.memory_floor import WINDOW_LOW
    from ouroboros.tool_policy import select_tool_schemas

    def raw(contents, mode):
        system, _facts, data = contents[mode]
        rows = _request_rows(system, core.user_content_json, core.supplementary_messages_json, room_data=data)
        if not text_chat_rows(rows):
            return 0
        schemas, notice = (tool_frames(mode) if tool_frames else
                           (list(select_tool_schemas(tool_schemas or [], context_mode=mode).schemas), []))
        return bounded_prompt_tokens_for_payload({"messages": project_route_system(dict(target), [*rows, *notice]),
                                                  "tools": schemas}, 0) if schemas else 0

    def noted(contents, mode, maps=False):
        system, facts, data = contents[mode]
        tail = {**system[-1], "text": system[-1]["text"] + (
            "\n\n### First-send composition\nAn earlier request was refused on the connection this first send was "
            "composed for, so this view is smaller than its ordinary form" + (
                f": {WINDOW_LOW}, the body map at its parts and addresses" if maps else "")
            + ". The refusal stated no window.")}
        facts = {**facts, "first_contact_preference": "maps" if maps else True}
        if room := normal[0][mode][1].get("max_room"):
            facts["max_room"] = {**room, "cause": "first_contact", "cuts": []} if maps else room
        return {**contents, mode: ([*system[:-1], tail], facts, data)}

    def safe(size):
        return size - max(1, reclaim_low_water_margin(None, size))

    def ordinary(size, contents, mode):
        return size - core.required_book_tokens() - int(contents[mode][1].get(BOOK_NOTE_KEY) or 0)

    contents, initial = normal
    max_wire, before_maps, any_form = limits
    refused = max_wire if initial == "max" else any_form
    if (initial not in {"max", "low"} or not refused
            or target["provider"] == "openrouter" and _OpenAICompatibleLaneMixin._openrouter_main_web_search_tool()):
        return normal
    goal = safe(min(refused, before_maps or refused)) if initial == "max" else safe(refused)
    if (whole := raw(contents, initial)) <= goal:
        return normal
    ordinary_whole = ordinary(whole, contents, initial)
    reclaim = safe(ordinary_whole)  # the ordinary request pays its own margin, not the required book's
    selected, size, folds = contents, whole, False
    lowers = initial == preferred == "max" and bool(before_maps) and not core.delegated_focus  # the Map's rung is proven
    if (saving := ordinary_whole - goal) > 0:
        try:
            folded, mode = forms(start_saving=saving)
        except MinimumViewUnfit:  # the optional fold and its own receipt must not refuse an otherwise legal start
            folded, mode = normal
        if mode == initial and folded[mode][1].get("floor", {}).get("runs") != contents[mode][1].get("floor", {}).get("runs"):
            candidate = noted(folded, mode)
            if 0 < (smaller := raw(candidate, mode)) and ordinary(smaller, candidate, mode) <= reclaim:
                selected, size, folds = candidate, smaller, True
    if lowers and ordinary(size, selected, initial) > safe(before_maps):
        try:  # the Low frame's own walk: the same fold, the Map at its parts
            lowered = noted(forms(select="low", books_rung=True, **({"start_saving": saving} if folds else {}))[0], "low", maps=True)
        except MinimumViewUnfit:
            lowered = None
        if lowered and 0 < raw(lowered, "low") < min(size, any_form):
            return lowered, "low"
    return (selected, initial) if folds else normal
