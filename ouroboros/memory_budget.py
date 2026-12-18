"""Read-only token budget of a Main text start in the Nano pressure form."""
from __future__ import annotations

import logging
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

from ouroboros.context_budget import NANO_MIN_HEADROOM_TOKENS, nano_work_reserve_tokens as work_floor

log = logging.getLogger(__name__)
_capture_slot = Lock()  # independent from inference: two open Settings pages do not build two full views at once
_STANDING = frozenset({"identity", "scratchpad", "shared_understanding", "owner_rules", "knowledge_index", "registry"})
_ROOM_MEMORY = frozenset({"marks", "late_reviews"})


def memory_limit(window: int, frame: int, extra: int = 0) -> int:
    return window - NANO_MIN_HEADROOM_TOKENS - work_floor(window) - frame - extra


class MeasurementUnavailable(ValueError):
    """No exact budget can be stated for this capture or route."""


def _variants(core, capture, schemas, baseline_connections, pending_edits, *, window_tokens):
    """Three complete envelopes of one capture: F, F+X, F+X+S. No substring ablation or additive token estimate."""
    from ouroboros.context_fit import _governance_blocks, _request_rows
    from ouroboros.context_layout import WHOLE_OR_OUTLINE_STEPS
    from ouroboros.held_notes import HeldNoteSection
    from ouroboros.memory_floor import HOST_STEPS, floor_note, telling_level, view_facts, view_receipt
    from ouroboros.memory_view import _room_parts, render_story, story_is_whole
    from ouroboros.memory_view_parts import join_room_parts
    from ouroboros.section_floor import OPTIONAL_STEPS, HostSection, _system_blocks, address_section, predicted_section

    snapshot = capture["memory_view"]
    if not snapshot.active or core.reference_book_errors or not (core.base_prompt_source and core.bible_source):
        raise MeasurementUnavailable("memory_snapshot_unavailable")
    level = telling_level(snapshot)
    tools, baseline_tools = schemas
    note = floor_note(level, window_tokens=window_tokens, mode="nano", snapshot=snapshot,
                      tool_names=(row["function"]["name"] for row in tools))
    parts = _room_parts(snapshot, dict(level.addressed), lambda key, make: (key[0], make()) if key[0] in _ROOM_MEMORY else ("", ""))
    room = {key: value for key, value in parts if key}
    room["story"] = render_story(snapshot, level)
    governance = _governance_blocks(None, core, mode="low")
    core_groups = (core.semi_stable_sections, core.dynamic_head_sections, core.dynamic_sections)
    steps = {*HOST_STEPS, *OPTIONAL_STEPS, *WHOLE_OR_OUTLINE_STEPS}
    baseline = {"always_on_skills": capture["baseline_instructions"], "organization_rules": "", "subagents": "",
                "review_pool": capture["baseline_review"], "review_activity": capture["baseline_review_activity"],
                "installed_skills": capture["baseline_skills"], "review_continuity": ""}
    if "baseline_runtime" in capture:
        baseline["runtime"] = capture["baseline_runtime"]
    standing = {p.section_id for group in core_groups for p in group
                if p.section_id in _STANDING or isinstance(p, HeldNoteSection)}
    if pending_edits is not None and not isinstance(pending_edits, Mapping):
        raise MeasurementUnavailable("pending_edit_unavailable")
    overrides = {} if pending_edits is None else dict(pending_edits)
    if set(overrides) - (standing | {"story"} | _ROOM_MEMORY) or not all(isinstance(v, str) for v in overrides.values()):
        raise MeasurementUnavailable("pending_edit_unavailable")
    # Rejoin the real producer blocks for each version, letting the actual template price separators and tool syntax.
    states = [(False, False, {}), (True, False, {}), (True, True, {})]
    if pending_edits is not None:
        states.append((True, True, overrides))

    def project(parts, reference):
        for part in parts:
            selected = baseline.get(part.section_id, part) if reference else part
            if selected and (not reference or getattr(part, "report_family", "") != "helper_facts"):
                yield selected if isinstance(selected, HostSection) else HostSection(part.section_id, selected)

    for index, (with_extra, with_memory, edits) in enumerate(states):
        full = {**room, **edits}
        chosen = {k: v for k, v in edits.items() if k in standing} if with_memory else dict.fromkeys(standing, "")
        groups = [tuple(part for part in project(parts, not with_extra) if chosen.get(part.section_id, part.full_text))
                  for parts in core_groups]
        for part in (*governance[0], *(p for group in groups for p in group)):
            if part.section_id in steps and part.section_id not in chosen:
                # Price the native form with its exact address, without materializing a retained source.
                address_section(part, [], chosen, root=core.section_root, task_id="projection", retain=predicted_section)
        view = replace(core, connections=core.connections if with_extra else baseline_connections,
                       semi_stable_sections=groups[0], semi_stable_text="", dynamic_head_sections=groups[1],
                       dynamic_head_text="", dynamic_sections=groups[2], dynamic_text="")
        body = join_room_parts((full.get(key) for key in ("late_reviews", "marks")), note) if with_memory else ""
        story = full["story"] if with_memory else ""
        system = _system_blocks(view, governance, story, body, "nano", chosen, story_whole=story_is_whole(level))
        if index == 2:  # The actual S view, not the memory-free ablations or a hypothetical draft.
            facts = view_facts(snapshot, level, window_tokens=window_tokens, mode="nano", allowances={})
            capture["registry"]._ctx._budget_memory_view = snapshot, view, view_receipt(snapshot, story, body, facts)
        yield _request_rows(system, core.user_content_json, core.supplementary_messages_json), tools if with_extra else baseline_tools


def _memory_revision(root, memory):
    """Cheap witnesses on each side of capture. Never create or wait on the knowledge writer's sidecar."""
    import os

    from ouroboros.knowledge import INDEX_FILE, OVERVIEW_TOPIC, resolve_knowledge_address
    from ouroboros.knowledge_versions import publication_view_stamp
    from ouroboros.platform_layer import file_lock_shared, file_unlock
    from ouroboros.utils import file_identity

    def stat(path):
        try:
            return file_identity(path.stat())
        except FileNotFoundError:
            return None

    address = resolve_knowledge_address(root, OVERVIEW_TOPIC, "global")
    lock = address.shelf / f"{INDEX_FILE}.lock"
    paths = (memory.identity_path(), memory.scratchpad_path(), memory.scratchpad_blocks_path(),
             memory.journal_path(), memory.world_path(), root / "memory/registry.md", address.shelf, address.path,
             root / "memory/chronicle/records.jsonl", root / "memory/chronicle/index.sqlite3")

    def witness(lock_revision):
        return publication_view_stamp(address), (lock_revision, *(stat(path) for path in paths))

    try:
        fd = os.open(lock, os.O_RDONLY)
    except FileNotFoundError:
        # The first writer creates a stable sidecar. Its appearance is a change, not an empty source.
        return witness(None)
    try:
        file_lock_shared(fd, blocking=False)
        try:
            return witness(file_identity(os.fstat(fd)))
        finally:
            file_unlock(fd)
    finally:
        os.close(fd)


def _capture(root, settings):
    import sqlite3

    from ouroboros import config, context
    from ouroboros.agent import Env
    from ouroboros.chronicle_store import capture as chronicle_capture
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.memory import Memory
    from ouroboros.memory_inventory import tail_read_plan
    from ouroboros.nano_budget_reference import web_reference_ingress
    from ouroboros.route_choice import following_route
    from ouroboros.routing_wait import routing_contract_for_turn
    from ouroboros.settings_integrity import live_subagents_mode
    from ouroboros.skill_builtin import default_on_names
    from ouroboros.subagent_runtime import model_visible_subagent_catalog
    from ouroboros.tool_connections import connection_views
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from ouroboros.tools.tool_discovery import mark_text_schemas

    repo = Path(config.REPO_DIR)
    env, memory = Env(repo_dir=repo, drive_root=root), Memory(drive_root=root, repo_dir=repo)
    if not (memory.identity_path().is_file() and memory.scratchpad_path().is_file()):
        raise MeasurementUnavailable("memory_snapshot_unavailable")
    model, local = following_route("main", read=settings.get)
    # Price the reference Web frame without acquiring an owner message or opening a routing history.
    metadata = web_reference_ingress()
    metadata["routing_contract"] = routing_contract_for_turn(source_lane="main", source_chat_id=WEB_UI_CHAT_ID)
    task = {"id": "", "chat_id": WEB_UI_CHAT_ID, "source": "web", "type": "task", "model": model,
            "use_local_model": local, "text": "", "context_requires_self_body_docs": True, "metadata": metadata}
    registry = ToolRegistry(repo, root)
    ctx = ToolContext(repo_dir=repo, drive_root=root, current_chat_id=WEB_UI_CHAT_ID,
                      current_task_type="task", task_metadata=metadata)
    registry.set_context(ctx)
    try:
        stamp = _memory_revision(root, memory)
        helpers = (model_visible_subagent_catalog(settings)
                   if live_subagents_mode(task=task, drive_root=root, settings=settings) != "off" else {})
        capture = {"settings": settings, "baseline_names": {*default_on_names(repo / "skills"), "anti-slop"},
                   "knowledge_stamp": stamp[0], "subagent_catalog": helpers,
                   "baseline_tool_names": set(), "registry": registry}
        with chronicle_capture(root, tail="terminal", read_only=True, view_plan=tail_read_plan()):
            core = context._capture_context_core(env, memory, task, None, ctx, registry, budget_capture=capture)
        if _memory_revision(root, memory) != stamp:
            raise MeasurementUnavailable("memory_snapshot_changed")
    except MeasurementUnavailable:
        raise
    except (OSError, sqlite3.Error, ValueError) as exc:
        raise MeasurementUnavailable("memory_snapshot_unavailable") from exc
    schemas = mark_text_schemas(registry, initial_tool_schemas(registry, "nano"))
    baseline = connection_views(registry, helper=False, budget_baseline=capture["baseline_names"],
                                budget_tools=capture["baseline_tool_names"])
    baseline_schemas = [row for row in schemas if row["function"]["name"] in capture["baseline_tool_names"]]
    return core, capture, (schemas, baseline_schemas), baseline


def _round_frame(rows, tools, registry, window, settings, route, effort):
    """Freeze the installed reference's first-round facts, without a live turn or usage anchor."""
    from ouroboros.capability_breakage import write_start_notice
    from ouroboros.context_budget import bound_host_row, context_mode_limits
    from ouroboros.context_measurement import estimate_context_prompt_tokens
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
    from ouroboros.loop_messages import context_facts_line, subagents_fact_line
    from ouroboros.route_choice import following_route

    # The registry's context is detached, not an admitted direct chat. The writer can only stamp its in-memory rows.
    if registry._ctx.is_direct_chat:
        raise MeasurementUnavailable("memory_snapshot_unavailable")
    model, registry._ctx.active_use_local = following_route("main", read=settings.get)
    with_notice = list(rows)
    write_start_notice(registry, with_notice)
    # Like the loop, estimate before the facts row. Freeze the same row for all exact counts,
    # so changing an estimate's digits is not charged as memory or as an installation option.
    estimate = estimate_context_prompt_tokens(with_notice, tools, provider=route["provider"],
        reasoning_effort=effort, base_url=route["base_url"], api_surface=route.get("api_surface") or "")
    target, reserve = context_mode_limits("nano", "nano", window.reserve)
    ctx = SimpleNamespace(messages=with_notice, tool_schemas=tools, tools=registry, round_idx=1, active_model=model,
                          active_effort=effort, active_context_mode="nano", context_fit_plan=None,
                          reference_window=window, reference_memory_view=registry._ctx._budget_memory_view,
                          accumulated_usage={"_context_capacity_total_tokens": window.admitted_equivalent,
                              "_context_profile": "owner_nano", "_context_target_total_tokens": target,
                              "_context_prompt_estimate": estimate, "_context_measurement_basis": "cold_estimate",
                              "_context_response_reserve_tokens": reserve, "_context_reply_allowance_tokens": reserve})
    line = context_facts_line(ctx, subagents_fact=subagents_fact_line(main_settings=settings))
    return with_notice[len(rows):], bound_host_row(CONTEXT_FACTS_NAME, line)


def _measure_variants(meter, capture, binding, window, *, artifact=None, settings=None, pending=False):
    from itertools import islice

    from ouroboros.agent_dispatch import _initial_effort_for
    from ouroboros.llm import LLMClient
    from ouroboros.llm_local import _rendered_sha
    from ouroboros.memory_budget_counter import CounterUnavailable, owned_vocabulary_counter
    from ouroboros.model_concurrency import built_in_route
    from ouroboros.send_clock import MainSendClock, main_clock_policy
    from ouroboros.nano_budget_reference import identify, probe

    port, pid = binding["port"], binding["process_id"]
    compatible = binding.get("target")
    route = compatible or built_in_route(port)
    client = LLMClient(api_key="unused")  # only its pure request builder, never a generation client

    settings = {} if settings is None else settings
    effort = _initial_effort_for({}, "task", settings=settings)
    thinking = effort != "none"
    model = route.get("resolved_model", "local-model")

    def read_count(facts, template=None):
        if facts.get("input_is_exact") is not True:
            reason = str(facts.get("reason", ""))
            raise MeasurementUnavailable(reason if reason in {"count_busy", "selected_model_not_loaded", "no_weights",
                                                               "no_decoder", "embedding_or_pooling_mode"} else
                "unverified_template" if reason.startswith(("selected_formatter", "formatter_measurement")) else
                "route_changed" if reason == "measurement_route_changed" else
                "counter_unavailable")
        peer, capacity = facts.get("process_id"), facts.get("context_window")
        peer_known = (isinstance(peer, str) and bool(peer)) if compatible else (type(peer) is int and peer > 0)
        capacity_known = type(capacity) is int and capacity > 0
        if (peer_known and peer != pid) or (capacity_known and capacity != binding["context_window"]):
            raise MeasurementUnavailable("route_changed")
        if not (peer_known and capacity_known):
            raise MeasurementUnavailable("counter_unavailable")
        evidence = facts.get("tokenizer_template_provenance")
        if not isinstance(evidence, Mapping):
            raise MeasurementUnavailable("counter_unavailable")
        observed = (evidence.get("source"), evidence.get("library_version"), evidence.get("formatter"),
                    evidence.get("chat_format"), facts.get("calibration_identity"))
        if (not all(isinstance(value, str) and value for value in observed[:3])
                or any(value is not None and not isinstance(value, str) for value in observed[3:])):
            raise MeasurementUnavailable("counter_unavailable")
        if template is not None and observed != template:
            if (observed[:3] != template[:3]
                    or (observed[3] and template[3] and observed[3] != template[3])
                    or (observed[4] and template[4] and observed[4] != template[4])):
                raise MeasurementUnavailable("route_changed")
            raise MeasurementUnavailable("counter_unavailable")
        source = "llama_cpp_apply_template" if compatible else "serving_llama_formatter"
        if observed[0] != source:
            raise MeasurementUnavailable("unverified_template")
        size = facts.get("input_tokens")
        if type(size) is not int or size <= 0:
            raise MeasurementUnavailable("counter_unavailable")
        return size, observed

    def public_proof(facts, size):
        lexical, rendered = facts.get("reference_text_tokens"), _rendered_sha(facts)
        if type(lexical) is not int or lexical <= 0 or not rendered:
            raise MeasurementUnavailable("counter_unavailable")
        return lexical, rendered, size

    public_probe = probe(model, thinking)
    if compatible:
        public_probe = _prepared_prompt(client, route, compatible, public_probe["messages"], public_probe["tools"],
                                        effort, public=True)
    try:
        probe_facts = meter.probe(public_probe)
        size, template = read_count(probe_facts)
        proof = public_proof(probe_facts, size)
        family = identify(thinking, *proof)
        if family is None:
            raise MeasurementUnavailable("reference_mismatch")
        vocabulary = None if compatible else owned_vocabulary_counter(artifact, probe_facts, public_probe)
    except (MeasurementUnavailable, CounterUnavailable) as exc:
        if pending and str(exc) != "route_changed":
            raise MeasurementUnavailable("pending_counter_unavailable") from exc
        raise
    # Select once, before opening any private capture. Drafts have no serving-counter fallback.
    if pending and vocabulary is None:
        raise MeasurementUnavailable("pending_counter_unavailable")
    variants, registry = capture()
    variants = list(islice(variants, 4 if pending else 3))
    notice, round_fact = _round_frame(*variants[2], registry, window, settings, route, effort)
    clock = MainSendClock(main_clock_policy(registry._ctx.task_metadata, task_type="task"))

    def private_payloads():
        first = None
        for index, (rows, tools) in enumerate(variants):
            # X includes the notice; F, X, S and pending S share exactly one fact line and clock line.
            rows = [*rows, *(notice if index else []), round_fact]
            with clock.bound():
                payload = _prepared_prompt(client, route, compatible, rows, tools, effort, first)
            if first is None:
                first = payload
            yield payload

    payloads = private_payloads()
    if vocabulary is not None:
        counts = vocabulary(payloads)
        meter.revalidate_vocabulary(probe_facts["calibration_identity"])
        return counts, family
    payloads = list(payloads)
    if compatible:
        counted = meter.measure(public_probe, probe_facts, payloads)
        return [read_count(item, template)[0] for item in counted], family
    # The pre-capture probe admits local preparation, not a private send. Prove the fresh batch socket
    # after preparation on the same owned instance. Once it is proven, do not reopen it for any reason.
    with meter.open_batch() as count:
        ready = count(public_probe)
        ready_size, _ = read_count(ready, template)
        if public_proof(ready, ready_size) != proof:
            raise MeasurementUnavailable("route_changed")
        return [read_count(count(payload), template)[0] for payload in payloads], family


def _prepared_prompt(client, route, compatible, rows, tools, effort, first=None, *, public=False):
    """Use the send's one-notice wire layout and clock assembly, with no admission, generation or count."""
    from ouroboros.llm_attempt import _physical_candidate
    from ouroboros.llm_local import carry_template_effort
    from ouroboros.send_clock import alternating_layout, joined_tail_layout, stamp_clock_note

    if compatible:
        target = dict(route)
        payload = client._build_remote_kwargs(target, rows, effort, NANO_MIN_HEADROOM_TOKENS,
                                              "auto", None, tools, skip_capability_fetch=True)
    else:
        target, payload = client._build_local_candidate(rows, tools, NANO_MIN_HEADROOM_TOKENS, "auto",
                                                        base_url=route["base_url"])
        carry_template_effort(payload, effort, keeps_reasoning=True)
    if not public:
        payload = stamp_clock_note(payload, alternating=alternating_layout(target), joined=joined_tail_layout(target),
                                   fresh_source=True, same_line_as=first)
    # A count measures the input only: do not resolve reply policy or register a transport attempt.
    payload = _physical_candidate(payload)
    if extra := payload.pop("extra_body", None):
        payload.update(extra)
    return payload


def _budget(window, counts):
    frame, base, full = counts
    if not 0 < frame <= base <= full:
        raise MeasurementUnavailable("incomparable_renders")
    extra, used = base - frame, full - base
    available = memory_limit(window, frame, extra)
    return {"status": "measured", "window_tokens": window, "frame_tokens": frame, "installation_tokens": extra,
            "work_reserve_tokens": work_floor(window), "reply_reserve_tokens": NANO_MIN_HEADROOM_TOKENS,
            "used_tokens": used, "available_tokens": available, "excess_tokens": max(0, used - max(0, available)),
            "too_small": available <= 0, "low_headroom": 0 < available < 4000}


def _effective_window(settings, root, model, local, serving):
    """Main's ordinary window authority, with the already verified serving buffer and no evidence writes."""
    from ouroboros.context_window import WindowLimit, resolve_window
    from ouroboros.gateway.settings import _active_main_route
    from ouroboros.response_limits import apply_context_role_window, bind_context_route, probe_context_route
    from ouroboros.server_window import MetadataWindow, SOURCE_LOCAL_HEALTH, SOURCE_SERVER_METADATA

    route = _active_main_route(settings, model_override=model, use_local_override=local)
    route.update(model_role="main", options={})
    bind_context_route(route, settings, target=serving.get("target"))
    observed = MetadataWindow(serving["context_window"], SOURCE_LOCAL_HEALTH if local else SOURCE_SERVER_METADATA,
                              str(serving["process_id"]) if local else "")
    evidence = probe_context_route(root, route, task={}, allow_fetch=False, serving_window=observed,
                                   include_response_limit=False)
    evidence = apply_context_role_window(evidence, route, settings)
    scope = route["window_observation_fp"]
    window = resolve_window(evidence, NANO_MIN_HEADROOM_TOKENS, root=root, bound=bool(scope), observation_fp=scope,
                            publish=False)
    if window.total is None or window.total.tokens > observed:
        # Accepted inputs cannot expand this measured physical buffer. Keep the bound's actual source.
        physical = WindowLimit(**evidence.server_window) if evidence.server_window else next(
            (limit for limit in window.declared if limit.tokens == observed and limit.source == observed.source), None)
        if physical is None:
            raise MeasurementUnavailable("unknown_window")
        window = replace(window, total=physical)
    return window


def measure_main_memory_budget(settings, drive_root, *, pending_edits=None):
    """Measure one captured Main budget, never apply it. Pending edits map captured producer ids to rendered texts.

    Numbers describe the verified local Main model's loaded instance. A source or template gap is not a zero.
    Pending edits require a verified in-process counter for the entire capture; none of its text is sent to a server.
    Pass the effective Main settings outside write locks; no measurement cache survives a change to this capture.
    """
    import os

    from ouroboros import config
    from ouroboros.local_model import get_manager, local_dispatch_port
    from ouroboros.local_model_server import LOCAL_WIRE_MODEL
    from ouroboros.memory_budget_counter import CounterUnavailable, built_in_binding_refusal, built_in_counter, standalone_counter
    from ouroboros.provider_models import parse_model_route
    from ouroboros.route_choice import following_route, live_route_scope
    from ouroboros.settings_integrity import SETTINGS_ENV_LOCK, task_settings_scope, task_settings_snapshot

    if not isinstance(settings, Mapping):
        raise TypeError("settings must be a mapping")
    model, local = following_route("main", read=settings.get)
    # Built-in Main bypasses the fallback setting's model. The alias and reference family are not a GGUF name.
    base = {"model": LOCAL_WIRE_MODEL if local else model, "write_limited": False, "scope": "main_nano"}
    pending = pending_edits is not None

    if pending and not local:
        return {**base, "status": "unavailable", "reason": "pending_counter_unavailable"}
    if not local and parse_model_route(model).kind != "openai-compatible":
        return {**base, "status": "unavailable", "reason": "not_builtin_local_main"}
    if not _capture_slot.acquire(blocking=False):
        return {**base, "status": "unavailable", "reason": "measurement_running"}
    try:
        # Constructing an empty manager starts nothing; in a fresh worker it reads the serving process's binding.
        manager = get_manager() if local else None
        binding = manager.serving_context_evidence(bind_endpoint=True) if manager else {}
        if local and (not binding.get("confirmed") or binding.get("port") != local_dispatch_port()):
            raise MeasurementUnavailable("pending_counter_unavailable" if pending else "unknown_window")
        root = Path(drive_root)
        artifact = manager.serving_artifact() if manager else None
        counter = built_in_counter(manager, binding) if local else standalone_counter(settings, model)

        def capture_variants():
            captured = _capture(root, settings)
            return _variants(*captured, pending_edits, window_tokens=window.total_equivalent), captured[1]["registry"]

        # Reuse Main's normal environment spelling without replacing the process or caller's task settings.
        with SETTINGS_ENV_LOCK:
            projected = dict(os.environ)
            config.apply_settings_to_env(settings, environ=projected)
        with task_settings_scope(task_settings_snapshot(dict(settings), projected)), \
                live_route_scope(read_only_settings=settings), counter as (meter, serving):
            window = _effective_window(settings, root, model, local, serving)
            counts, family = _measure_variants(meter, capture_variants, serving, window, artifact=artifact,
                                              settings=settings, pending=pending)
        if manager:
            reason = built_in_binding_refusal(binding, manager.serving_context_evidence(bind_endpoint=True))
            if reason == "route_changed":
                raise CounterUnavailable(reason)
            current_artifact = manager.serving_artifact()
            if artifact and current_artifact and current_artifact != artifact:
                raise CounterUnavailable("route_changed")
            # With no path at either observation the loaded-only counter can still prove the serving model.
            if reason or current_artifact != artifact:
                raise CounterUnavailable("counter_unavailable")
        capacity = min(serving["context_window"], window.total_equivalent)
        result = {**base, **_budget(capacity, counts[:3]), "reference": family}
        if pending:
            result["pending"] = _budget(capacity, [*counts[:2], counts[3]])
        return result
    except (MeasurementUnavailable, CounterUnavailable) as exc:
        reason = str(exc)
        return {**base, "status": "unavailable",
                "reason": "pending_counter_unavailable" if pending and reason == "counter_unavailable" else reason}
    except (OSError, ValueError, RuntimeError) as exc:
        log.warning("Main memory budget capture failed (%s)", type(exc).__name__)
        return {**base, "status": "unavailable", "reason": "memory_snapshot_unavailable"}
    finally:
        _capture_slot.release()
