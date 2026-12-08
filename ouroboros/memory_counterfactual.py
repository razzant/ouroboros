"""A pairwise start fit of other memories in one captured frame, and its reader's lines.

``counterfactual_starts`` fits each named memory as a fresh start of a plan's one captured frame by the start's own
fitter (``context_input_selection.start_view``); ``counterfactual_lines`` tells the result as the chronicle's
next-start forecast (``tools/chronicle.py``). Nothing is written: no view receipt, calibration, checkpoint or plan.
"""
from __future__ import annotations

import dataclasses
import logging
from typing import Any, Dict, List, Mapping, Tuple

from ouroboros import memory_view as mv
from ouroboros.context_input_selection import SENT_POINTER_KEY, start_view
from ouroboros.memory_form_facts import FORM_BINS, HOLDING, form_fact, forms_text, whole_text
from ouroboros.memory_floor import MODES, TEMPORARY_LOW, lowered_cause, measure_text, start_cause

log = logging.getLogger(__name__)


# --- a pairwise start fit of other memories in one captured frame ------------------------------------------------

STORY_FIELDS = ("legacy", "under_parts", "told")  # this room's records whose form my story decides


def reprojected(captured: mv.MemoryViewSnapshot, fresh: mv.MemoryViewSnapshot) -> mv.MemoryViewSnapshot:
    """The captured view with only what my story decides read again (``fresh``, a capture of the same spec with no
    lanes, conversations or marks): the story, its status and refusals, this room's retold records, pages under parts
    and told records. Rows, conversations, marks, notes and every other fact stay as this task captured them."""
    room = captured.room
    if room is not None and fresh.room is not None:
        room = {**room, **{key: fresh.room[key] for key in STORY_FIELDS if key in fresh.room}}
    return dataclasses.replace(captured, story=fresh.story, legacy_blocks=fresh.legacy_blocks,
                               store_status=fresh.store_status, fallback_refusals=fresh.fallback_refusals, room=room)


def counterfactual_starts(plan: Any, snapshots: Mapping[str, mv.MemoryViewSnapshot]) -> Dict[str, Any]:
    """Each named memory fitted as a fresh start of this plan's one captured frame by the start's own fitter
    (``context_input_selection.start_view``): the same core, books, assignment, tool schemas in the shape the start priced, window
    record, reply and working reserves, density and owner mode; nothing else is read. A host step's section is
    priced at the address its capture would publish (``section_floor.predicted_section``) and nothing is written: no
    view receipt, calibration, checkpoint or plan. When no view holds the whole input, the start's own rescue applies
    as production's (``context_input_selection.rescued_start``) to the deliveries this start captured, in its order
    (``rescued_inputs``); an arm on one says ``"input": "rescued"``. ``{"measured": False, "missing": [...]}`` names
    inputs this plan lacks; each arm is ``{"mode", "max_room", "forms", "holding", "host"}`` (``forms``, ``holding``: its
    floor fact's reduced forms as its floor note counts them, ``note_forms`` where its parent sent some, and
    ``holding_room`` tokens by kind, whether or not its floor note shows them; plus
    ``"local_admission_deferred": True`` where a local route deferred required-handbook admission to its exact count),
    ``{"refused": reason}`` when no
    start view fits, or ``{"unmeasured": reason}`` (a further rescue this start never captured included; an ordinary
    start's local owner-Nano view, which production counts first and this read never does: not "does not fit"; and every
    arm of a start a fresh chat's first-send preference shaped: its sizes are not this plan's, so no arm repeats it)."""
    from ouroboros import context_fit as cf
    from ouroboros.section_floor import predicted_section

    core, record = getattr(plan, "core", None), getattr(plan, "window_record", None)
    missing = [name for name, held in (
        ("the captured context core and memory view", core is not None and bool(getattr(core, "memory_view_json", ""))),
        ("the tool schemas its start priced", getattr(plan, "start_tool_schemas_json", None) is not None),
        ("its window record", record is not None)) if not held]
    if missing:
        return {"measured": False, "missing": missing}
    if core.held_note_resume is not None:  # a cold return's held frame, receipts and listed maps are its own, never a fresh start's
        core = dataclasses.replace(core, held_note_resume=None)
    shape, schema_count = cf.counterfactual_start_shape(plan)
    governance = {form: cf._governance_blocks(None, core, mode=form) for form in ("max", "low")}  # one frame, every arm
    rescues, last = rescued_inputs(plan)
    started, cause = plan.start or ("", "")
    if not started:
        started, cause = plan.initial_mode, start_cause(plan.projection(plan.initial_mode).memory_facts)
    advised = cause in cf.FIRST_CONTACT_START.values()
    physical_maps = started == "low" and bool(cause and not advised)
    # The window can choose the maps while a separate first-send preference folds memory within them.
    has_preference = advised or (
        physical_maps and plan.projection("low").memory_facts.get("first_contact_preference") is True)
    arms: Dict[str, Any] = {}
    for name, snapshot in snapshots.items():
        if started == "unknown":
            arms[name] = {"unmeasured": "the original start did not survive its continuation"}
            continue
        if not snapshot.active or has_preference:
            arms[name] = {"unmeasured": "its start took a first send's preference this fit does not repeat" if has_preference
                          else "memory capture unavailable: " + str(snapshot.store_status.get("state"))}
            continue  # an unreadable journal is not an empty history that fits Max
        def fit(user_content_json: str, snapshot=snapshot) -> Tuple[Dict[str, Any], str]:
            arm = dataclasses.replace(core, memory_view_json=mv.snapshot_json(snapshot))  # this memory in the frame
            return start_view(plan, user_content_json, core=arm, governance=governance, retain=predicted_section, shape=shape)
        rescued = False
        try:
            try:
                contents, mode = fit(core.user_content_json)
            except cf.MinimumViewUnfit as unfit:
                if not unfit.physical or unfit.required_book_tokens or not rescues:
                    raise  # a refusal production names too; or, with no captured rescue, unknown below
                for rescue in rescues:  # production's order; the last refusal stands as its own
                    try:
                        contents, mode = fit(rescue)
                        break
                    except cf.MinimumViewUnfit as refused:
                        unfit = refused
                else:
                    if not last:
                        raise _UncapturedRescue("every rescue this start captured is refused; its further forms "
                                                "were never captured") from unfit
                    raise unfit
                rescued = True
        except cf.MinimumViewUnfit as unfit:
            unknown = ("a local route's exact count decides this view (rescued_start); this read asks no count"
                       if plan.provider == "local" and plan.preferred_mode == "nano" and plan.view_kind != "own_wake"
                       else "the whole input does not fit and this start captured no rescue of it")
            arms[name] = ({"unmeasured": unknown} if unfit.physical and not unfit.required_book_tokens and not rescues
                          else {"refused": str(unfit)})
            continue
        except Exception as exc:  # the read keeps its other answers; this arm is unknown, never a mode
            if not (uncaptured := isinstance(exc, (_UncapturedRescue, cf.UncapturedStartToolShape))):
                log.warning("pairwise start fit of %s not measured", name, exc_info=True)
            arms[name] = {"unmeasured": str(exc) if uncaptured else type(exc).__name__}
            continue
        facts = contents[mode][1]
        deferred = plan.provider == "local" and record.usable is not None and bool(core.required_book_tokens())
        floor = facts.get("floor") or {}  # the reduced forms and what holds the room, as the start's own fact
        arms[name] = {"mode": mode, "max_room": facts.get("max_room"),
                      "forms": floor.get("note_forms") or floor.get("forms") or {},  # as its floor note counts them
                      "holding": dict((floor.get("holding") or {}).get("tokens") or {}), "host": [
                          (row["section_id"], row["tokens_saved"]) for row in facts.get("host_sections_addressed", ())],
                      **({"input": "rescued"} if rescued else {}),
            **({"local_admission_deferred": True} if deferred else {})}
    frame = {"core": plan.core_sha256[:12], "preferred": plan.preferred_mode, "window": record.total_equivalent,
             "known": record.usable is not None, "reserve": plan.output_reserve_tokens, "ratio": shape["ratio"],
             "schemas": schema_count, "started": started,  # the start's own mode
             "unmeasured": (started, cause) == ("max", "unmeasured"),
             "maps": physical_maps or (started == "low" and cause == cf.FIRST_CONTACT_START["maps"]),
             "advised": advised}
    return {"measured": True, "frame": frame, "arms": arms}


class _UncapturedRescue(Exception):
    """A pairwise start fit reached past the rescues its start captured: unknown, never a refusal."""


def rescued_inputs(plan: Any) -> Tuple[List[str], bool]:
    """The deliveries this plan's start used in place of its whole input (``context_input_selection.rescued_start``,
    held on its projections), in production's rescue order: a wake's bound form (every mode's) first, owner-Nano's
    exact input pointer (Nano's alone) last; and whether that last is production's last rescue, so its refusal is
    one. A pointer a refused send put in place (``SENT_POINTER_KEY``) is the send's, not the start's (Astra r13).
    Nothing is read or written: what the start did not capture is not here."""
    held = {mode: plan.projection(mode).user_content_json for mode in MODES}
    wake = held["max"] or held["low"]
    sent = (plan.projection("nano").memory_facts or {}).get(SENT_POINTER_KEY)
    pointer = held["nano"] if held["nano"] and held["nano"] != wake and not sent else None
    rescues = [text for text in (wake, pointer) if text]
    return rescues, bool(pointer) and plan.preferred_mode == "nano"


def counterfactual_lines(fit: Mapping[str, Any]) -> List[str]:
    """``counterfactual_starts`` as the reader's lines: the frame; where two arms are measured, every reduced form, then
    every holding kind (absent: 0 tokens), whose value differs between them, in the floor note's words (``forms_text``,
    ``HOLDING``), or that they are the same; then each arm's start mode and Max room in the host's measured parts
    (``measure_text``), its reduced forms and predicted host steps; a missing input is named. Measures only: no cause,
    advice or verdict."""
    head = "## The next start in this task's captured frame (a pairwise fit; nothing written)"
    if not fit.get("measured"):
        return ["", head, "not measured: this task's plan does not hold " + "; ".join(fit.get("missing") or ()) + "."]
    f = fit["frame"]
    started = (f"{TEMPORARY_LOW} after a refusal recorded on its connection" if f.get("maps") and f.get("advised") else
               TEMPORARY_LOW if f.get("maps") else "Max, window not measured at the start" if f.get("unmeasured")
               else f["started"])
    lines = ["", head, (
        f"frame: core {f['core']}, owner mode {f['preferred']}, window {f['window']:,}"
        f"{'' if f['known'] else ' (not known: no window bound applies)'}, reply reserve {f['reserve']:,}, density "
        f"{f['ratio']:.3f}, tool schemas for this fit: {f['schemas'] if f['schemas'] is not None else 'unmeasured'}; my story, its status and this "
        "room's retold records read now, everything else as this task captured it. "
        + ("This task's original start is not known: its continuation did not carry it."
           if f["started"] == "unknown" else f"This task started in {started} (its start projection, a separate "
           "fact: my chronicle may have changed since)."))]
    measured = [(name, arm) for name, arm in fit["arms"].items() if "mode" in arm]
    if len(measured) == len(fit["arms"]) == 2:  # an arm refused or unmeasured is said below, never compared
        before, after = (_forms(arm) for _name, arm in measured)
        names = " -> ".join(name for name, _arm in measured)
        differ = [f"- {bin_}, {label}: {before.get(key, 'none')} -> {after.get(key, 'none')}"
                  for key in dict.fromkeys([*before, *after]) if before.get(key) != after.get(key) for bin_, label in [key]]
        was, now = (arm["holding"] for _name, arm in measured)  # a kind an arm lacks holds nothing there
        differ += [f"- {HOLDING}, {kind}: {was.get(kind, 0):,} -> {now.get(kind, 0):,}{whole_text(kind)}"
                   for kind in dict.fromkeys([*was, *now]) if was.get(kind, 0) != now.get(kind, 0)]
        lines += [f"reduced forms and what holds the room where they differ, {names}, as my floor note counts them:",
                  *differ] if differ else [f"the reduced forms and what holds the room are the same in both arms ({names})."]
    for name, arm in fit["arms"].items():
        if "refused" in arm or "unmeasured" in arm:
            lines.append(f"- {name}: no start view fits ({arm['refused']})" if "refused" in arm
                         else f"- {name}: not measured ({arm['unmeasured']}); its mode is unknown")
            continue
        room = arm["max_room"]
        kinds = [kind for kind in FORM_BINS if arm["forms"].get(kind)]
        host = ", ".join(f"{section} ~{saved:,}" for section, saved in arm["host"])
        maps = arm["mode"] == "low" and f["preferred"] == "max"  # Low, temporarily, for the window: my human's Max
        mode_text = TEMPORARY_LOW if maps else arm["mode"].capitalize()
        lead = (f"projected {mode_text} (local required-handbook admission deferred: actual admission and final "
                "navigation are unknown until a matching exact local count)"
                if arm.get("local_admission_deferred") else f"starts {mode_text}")
        lines.append(f"- {name}: {lead}"
                     + (" on the input this start rescued" if arm.get("input") == "rescued" else "")
                     + (f"; Max room {'held' if room['cause'] == 'held' else 'lost, cause ' + lowered_cause(room)}: "
                        f"{measure_text(room)}" if room else "; no Max room measured")
                     + (f"; reduced forms — {forms_text(arm['forms'], kinds)}" if kinds else "; no reduced forms")
                     + (f"; host sections by address, if their capture succeeds: {host}" if host else ""))
    return lines


def _forms(arm: Mapping[str, Any]) -> Dict[Tuple[str, str], str]:
    """An arm's reduced forms (lines and sources), keyed by the floor note's bin and label."""
    return {(FORM_BINS[kind], label): form_fact(fact)
            for kind, labels in arm["forms"].items() for label, fact in labels.items()}
