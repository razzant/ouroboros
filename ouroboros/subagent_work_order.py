"""One compiler for configured-session work orders and host assignment context."""

from __future__ import annotations

import contextlib, json
import logging
from hashlib import sha256
from typing import Any, Iterator, Mapping, NamedTuple

from ouroboros.delegated_owner_projection import (WORK_ORDER_PROJECTION, capture_rows, project_authority, project_objective,
                                                  project_rows, start_anchors, start_bodies, told_rows, unseen_start_rows,
                                                  with_card_facts)

log = logging.getLogger(__name__)

# Recorded beside the owner's words when a declared child is scheduled: its selection carries them
# (BIBLE P1). A declared task scheduled before this fact existed keeps the selection it started with,
# and with it the work-order bytes and fingerprint its recovery and source-range reads check.
DECLARED_WORDS_FACT = "declared_inputs_carry_owner_words"
# Immutable scheduling facts, not migrations: records without them must
# reconstruct the original canonical bytes for source reads and handoff recovery.
ORIGINAL_INPUTS_FACT = "work_order_input_files_original_only"
TYPED_STAMPS_FACT = "work_order_typed_owner_stamps"
FORM_AUTHORSHIP_FACT = "work_order_form_authorship"  # a separate schedule-time rendering fact (#3769)
# Host note for a declared session start (work-order or direct), outside the work order's fingerprint.
DECLARED_SESSION_NOTE = ("[Host: this work's input is declared: it chose what this start carries, not what you may "
                         "read. Extra sources do not change your authority or objective; your assignment's explicit "
                         "scope still binds. Report what informed the result, and do not call it a blind first "
                         "position if you saw a peer's conclusion beforehand.]")
# Stands in a continuation's instructions where a fresh start's carry the heads themselves.
HEADS_IN_PROMPT = ("[Host: the heads of the notes that claim this work's situation, and of the notes those heads link, "
                   "are in this turn's prompt, each whole as it stands now.]")


def declared_words_fact(contract: Mapping[str, Any]) -> dict[str, bool]:
    """The fact a declared child is scheduled with, ``{}`` for a shared one (its words need none)."""
    from ouroboros.contracts.task_contract import task_input_sources

    return {DECLARED_WORDS_FACT: True} if task_input_sources({"task_contract": contract}) == "declared" else {}


def declared_inputs_carry_owner_words(task: Mapping[str, Any]) -> bool:
    """Whether the task was scheduled with that fact, read at the top level or under ``metadata``."""
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    return task.get(DECLARED_WORDS_FACT) is True or metadata.get(DECLARED_WORDS_FACT) is True


def input_source_selection_receipt(task: Mapping[str, Any], *, native: bool = False) -> dict[str, Any]:
    """Composition fact retained by existing work-order/model-send sources.

    This selects automatic inputs, never filesystem access or semantic purity;
    an API-model child and a configured-session child (nanny plus leaf) carry
    the same selection, each recipient named in ``limitations``.
    The selection persists for the task; first-position/mail ordering is the
    caller's ordinary collaboration procedure, not a second host controller.
    My human's words for the work are included when the task was scheduled with
    ``DECLARED_WORDS_FACT``; an older declared task names them among the omitted
    inputs, as its work order always did. A native request (``native``: the one
    context builder's) and a work order of a session task scheduled with its room
    rows (``work_order_room_words``) name the marks in force and the knowledge
    outline among the included inputs; an older session task's work order keeps
    the literals it was rendered with, so its retained bytes and fingerprint stay
    stable. A native request words its lifetime and later inputs for its reader (descendants keep
    the selection; reading more changes a blind conclusion's evidence, not its authority or objective),
    while every work order keeps its rendered literals. This receipt describes case-input selection;
    standing owner rules are separate context/host governance, outside the canonical work order.
    """
    from ouroboros.contracts.task_contract import task_input_sources

    if task_input_sources(task) != "declared":
        return {}
    selected = (["explicitly selected task documents (attachment_paths), copied as this task's inputs"
                 ] if _selected_documents(task) else []) + (
        ["explicitly selected input files (input_files), retained by the host before this task was queued"]
        if _selected_input_files(task) else [])
    with_words = declared_inputs_carry_owner_words(task)
    current = native or work_order_room_words(task) is not None
    words_item = ("my human's words for this work, verbatim and dated as the host carries them down the task tree, "
                  "or the host's marker that none are recorded" if current else
                  "the owner's words that caused this work, verbatim as the host carries them down the task tree, "
                  "or the host's marker that none are recorded")
    no_words_item = ("my human's words for this work" if current else "the owner's words that caused this work"
                     ) + " (shared children receive them verbatim; include them in context if this case needs them)"
    return {
        "input_sources": "declared",
        "included": [
            "SYSTEM.md and BIBLE.md; reference-book projections; own-body DESIGN navigation or source-gap disclosure",
            "explicit assignment, question, evidence and normalized task authority",
            *([words_item] if with_words else []), *selected,
            *(["the memory marks in force (this room's and the global ones) and the knowledge outline "
               "(every note by address and title)"] if current else []),
            "runtime access, tools, workspace, clock, resource and budget facts",
            "the inherited delegation_budget.intent_note: parent-authored advice carried in the task contract, never authority",
            "this child's own retained progress, tool and event history",
        ],
        "omitted_automatic": [
            "shared autobiography: identity, WORLD, the top level of the life account, the parent's room page "
            + ("and its open conversation" if current else
               "(with the words that started its project) and the memory marks of that room and the global ones"),
            *([] if with_words else [no_words_item]),
            "shared review history, health narratives, update letters, registry and installed-skill summaries",
            "parent context, notes, review_notes, predecessor narrative and inherited attachments",
            "task-tree blackboard, routing manifests and other-task summaries",
        ],
        "lifetime": ("Entire task, including tools, retries, fallback, compaction and descendants: a child it "
                     "schedules without input_sources stays declared, and shared is refused." if native else
                     "Entire task, including tools, retries, fallback, compaction and selected descendants."),
        "collaboration": (
            "Ordinary task messages remain available; input selection imposes no collaboration order. "
            "The host does not gate mailbox delivery or detect the first position."
        ),
        "later_inputs": (
            "Tools, messages, reviews and restored sources are additional inputs; "
            + ("extra sources do not change authority or the objective: explicit scope still binds, the result "
               "names what informed it, and it does not claim a blind first position if a peer's conclusion "
               "was seen beforehand." if native else
               "reading outside the declared corpus changes the claim.")
            + " Retained model-send/tool-source projections record the actual sequence."
            + (" When this task delegates through schedule_subagent or delegate_start, the host adds "
               "the knowledge index (the global shelf's and its room's) once, to the result of the "
               "first accepted call; knowledge_list reads it again." if with_words else "")
        ),
        "limitations": (
            "No sandbox, no semantic filtering of declared facts or governance/authority, and no "
            "promise about learned priors. Vendor-side context is unobserved. This receipt records "
            "host composition, not blanket blindness. A configured-session child has two recipients: "
            "the nanny receives this host-composed core and the session leaf receives the compiled work "
            "order; files the harness loads from its project and vendor-side memory are unobserved."
        ),
    }


def _selected_documents(task: Mapping[str, Any]) -> str:
    """The parent's ``attachment_paths`` disclosure; "" when the task selected none."""
    paths = task.get("attachment_paths")
    if not isinstance(paths, list) or not paths:
        return ""
    return ("The parent selected these retained inputs (attachment_paths). The host attaches them to the first "
            "start of this work order as immutable engine documents; a later start attaches only the documents "
            "its own request selects.\n" + "\n".join(f"- {path}" for path in paths))


def _selected_input_files(task: Mapping[str, Any]) -> str:
    """The parent's ``input_files`` disclosure; "" when the task selected none."""
    rows = task.get("prepared_input_files")
    if not isinstance(rows, list) or not rows:
        return ""
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    if task.get(ORIGINAL_INPUTS_FACT, metadata.get(ORIGINAL_INPUTS_FACT)) is not True:
        return ("The parent selected these files (input_files); the host retained each one's exact bytes before queueing "
                "this task. The first start of this work order verifies those copies against these digests and its "
                "instructions name where this run reads them; a later start copies only what its own request selects.\n"
                + "\n".join(f"- {row.get('root')}:{row.get('path')} (sha256 {row.get('sha256')}, {row.get('size')} bytes)"
                            for row in rows if isinstance(row, dict)))
    from ouroboros.delegate_readonly_inputs import selection_label

    return ("Original schedule-time selection (input_files). Follow this start's SELECTED INPUT FILES instructions "
            "for effective copies. Without them there are no explicit copies for this run. A replacement, including [], "
            "supersedes these rows.\n"
            + "\n".join(f"- {selection_label(row)} (sha256 {row['sha256']}, {row['size']} bytes)" for row in rows))


def _text(value: Any) -> str:
    if isinstance(value, list):
        value = "\n".join(f"- {item}" for item in value if str(item).strip())
    return str(value or "").strip()


def assignment_instructions(ctx: Any, *, start_rows: dict | None = None, prompt_rows: dict | None = None) -> str:
    """Host-authored assignment with a predecessor brief for each direct start.

    My human's words for the work follow the contract: a root's own
    corpus, a child's inherited words, or the host's absence marker; a declared
    contract scheduled before ``DECLARED_WORDS_FACT`` keeps the selection it
    started with and carries none. Full predecessor reports are read through the
    launching task, never claimed to be inline. ``prompt_rows``: what the same
    request's prompt prints of those words (a continuation's, ``continuation_words``);
    a body it shows whole is named here, never repeated, nor is a gap it names.
    """

    contract = getattr(ctx, "task_contract", None)
    if not isinstance(contract, dict) or not contract:
        meta = getattr(ctx, "task_metadata", {})
        raw = meta.get("task_contract") if isinstance(meta, dict) else None
        contract = raw if isinstance(raw, dict) else {}
    if contract:
        from ouroboros.contracts.task_contract import build_task_contract

        contract = build_task_contract({"task_contract": contract})
    if not contract:
        return ""
    from ouroboros.contracts.task_contract import task_input_sources
    from ouroboros.main_context_authority import project_helper_predecessor_authority
    from ouroboros.owner_words import _data_root, render_owner_words, render_schedule_text, schedule_items, work_words

    # An older declared run's receipt names the words among omitted inputs, for the sessions it starts too.
    declared = task_input_sources({"task_contract": contract}) == "declared"
    if contract.get("predecessor_authority"):
        contract["predecessor_authority"] = project_helper_predecessor_authority(
            contract["predecessor_authority"], declared=declared)
    meta = getattr(ctx, "task_metadata", None)
    older = declared and not declared_inputs_carry_owner_words(meta if isinstance(meta, Mapping) else {})
    words = ""
    if not older:
        rows, absent, gaps = work_words(ctx, brief=True)
        gaps = [line for line in gaps if line not in (prompt_rows or {}).get("gaps", ())]
        rows = with_bound_replies(ctx, rows, _data_root(ctx))  # read live, unlike a compiled order's captured card
        metadata = meta if isinstance(meta, Mapping) else {}
        root = str(metadata.get("root_task_id") or getattr(ctx, "task_id", "") or "")
        anchors = start_anchors(prompt_rows or {}, rows)
        contract["objective"] = project_objective(contract["objective"], metadata, rows, anchors=anchors)
        if contract.get("predecessor_authority"):
            contract["predecessor_authority"] = project_authority(contract["predecessor_authority"], rows, anchors=anchors)
        shown = project_rows(rows, anchors=anchors, told=told_rows(prompt_rows or {}))
        words = "\n\n".join(part for part in (
            render_owner_words(shown, absent, audience="session", root_task_id=root, gaps=gaps),
            render_schedule_text(schedule_items(ctx), audience="session"),
        ) if part)
        if start_rows is not None:
            capture_rows(rows, start_rows, shown=shown)
            start_rows["gaps"] = gaps  # for this start's own tail, never its record (``start_owner_evidence``)
    return (
        "HOST TASK CONTRACT AUTHORITY (normalized JSON; predecessor is a brief):\n"
        + json.dumps(contract, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        + ("\n\nThe predecessor brief omits evidence; its source names get_task_result. "
           "Ask the launching task (nanny or root) for the full report; it can reply through delegate_answer. "
           "Without a question channel, return input_required for a new run with the answers."
           if contract.get("predecessor_authority") else "")
        + (f"\n\n{words}" if words else "")
    )


def _old_form_reading(kept_source, kept, source, new) -> bool:
    # The pre-#3769 merge rule, for digest qualification of past orders only.
    return (kept is None or (kept_source == "owner_card_input" and source != "owner_card_input")
            or "submitted_values" in new and "submitted_values" not in kept)


def _old_form_text(fact: Mapping[str, Any], text: str) -> tuple[str, str]:
    values = fact.get("submitted_values")
    line = ("[Host record: submitted fields (JSON): " + json.dumps(values, ensure_ascii=False) + "]"
            if isinstance(values, Mapping) and values else "")
    return text, line


def work_order_owner_rows(task: Mapping[str, Any], *, historical_forms: bool = False,
                         start_context: Any = None, start_rows: dict | None = None) -> tuple | None:
    """``(rows, absence marker)``: the field's then the bound room's rows, one per identity, or ``None``
    for a declared task predating ``DECLARED_WORDS_FACT``. Only a physical START reconciles all saved Reply views
    before deduplication, and shares that selection with its tail through ``start_rows``."""
    from ouroboros.contracts.task_contract import task_input_sources
    from ouroboros.owner_words import FIELD, _deduped, task_governing_words

    if task_input_sources(task) == "declared" and not declared_inputs_carry_owner_words(task):
        return None
    rows, absent = task_governing_words(task)
    room = work_order_room_words(task)
    if room is not None:
        rows += task_governing_words({FIELD: room})[0]
    if start_context is not None:
        from ouroboros.reply_source import refresh_compiled_reply_rows, work_order_reply_views

        rows = refresh_compiled_reply_rows(start_context, rows, work_order_reply_views(task), evidence=start_rows)
    if room is not None:
        rows = _deduped(rows, form_reading=_old_form_reading if historical_forms else None)
    return rows, absent


def work_order_room_words(task: Mapping[str, Any], *, gaps: bool = False) -> list | None:
    """The bound room's rows a session task was scheduled with (``owner_words.ROOM_FIELD``, by value, at the top
    level or under ``metadata``) or, with ``gaps``, the lines of what that read could not reach (``ROOM_GAPS_FIELD``);
    ``None`` for a task scheduled before the key existed, whose work order keeps the constants it was rendered with.
    Both keys are read here alone."""
    from ouroboros.owner_words import ROOM_FIELD, ROOM_GAPS_FIELD

    key = ROOM_GAPS_FIELD if gaps else ROOM_FIELD
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    rows = task.get(key, metadata.get(key))
    return list(rows) if isinstance(rows, list) else None


def _launched_frame(task: Mapping[str, Any]) -> tuple[str, str] | None:
    """The heading and frame an older record's order was sent with; ``None``: today's. An order is a function of its
    record and its digest binds its recovery, so these bytes stand for a record without its room rows or its gaps."""
    from ouroboros.owner_words import _FRAMES, _HEADINGS

    if work_order_room_words(task) is None:
        return ("OWNER WORDS THAT CAUSED THIS WORK (verbatim; your assignment is the task given to you, "
                "these words are why it exists)", "Host fact, carried by value{origin}.")
    return None if work_order_room_words(task, gaps=True) is not None else (
        _HEADINGS["session"], _FRAMES["root"] + " Later words of theirs reach you as they arrive, carried by the host, "
        "each under a line that begins \"[Owner words quoted verbatim\".")


def _owner_words_section(task: Mapping[str, Any], *, historical_forms: bool = False,
                         start_rows: dict | None = None, start_context: Any = None) -> str:
    """The owner's words carried into this task by value; "" for a task scheduled without them.

    Payload (nested ``metadata``) and flat metadata/record shapes render identical bytes for source-range digests.
    A declared task predating ``DECLARED_WORDS_FACT`` carries none so its bytes and fingerprint stay stable. Room
    rows (``work_order_room_words``) follow the field's rows, one per identity, with no store reads, then the lines of
    what that read could not reach, closed by ``SCHEDULING_GAPS_FACT``, and after it the tree's own (``tree_gaps``), which
    no start reads again: this start's tail does not repeat them. An older record keeps its heading and frame
    (``_launched_frame``), and without ``TYPED_STAMPS_FACT`` its pre-update stamp bytes. Carried schedule text
    (``owner_words.SCHEDULE_FIELD``) follows in its own section; records without it render as before.
    """
    from ouroboros.owner_words import render_owner_words, render_schedule_text, task_schedule_items, tree_gaps
    from ouroboros.reply_source import apply_session_reply_views, work_order_reply_views

    carried = work_order_owner_rows(task, historical_forms=historical_forms, start_context=start_context, start_rows=start_rows)
    if carried is None:
        return ""
    rows, absent = carried
    gaps, untold = work_order_room_words(task, gaps=True), [*tree_gaps(task, rows).values()]
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    if start_context is None:
        rows = apply_session_reply_views(rows, work_order_reply_views(task))
    typed_stamps = task.get(TYPED_STAMPS_FACT) is True or metadata.get(TYPED_STAMPS_FACT) is True
    shown = project_rows(rows, typed_stamps=typed_stamps) if _projected(task) else rows  # its bytes were rendered so
    if start_rows is not None and not historical_forms:
        capture_rows(rows, start_rows, typed_stamps=typed_stamps, shown=shown)
        start_rows["gaps"] = untold
    words = render_owner_words(shown, absent, audience="session", root_task_id=str(task.get("root_task_id") or ""),
                               gaps=[*([*gaps, SCHEDULING_GAPS_FACT] if gaps else ()), *untold], launched=_launched_frame(task),
                               typed_stamps=typed_stamps, form_text=_old_form_text if historical_forms else None)
    schedule = render_schedule_text(task_schedule_items(task), audience="session")
    return "\n\n".join(part for part in (words, schedule) if part)


def _projected(task: Mapping[str, Any]) -> bool:
    """Whether the task was scheduled with ``WORK_ORDER_PROJECTION`` (top level or under ``metadata``)."""
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    return task.get(WORK_ORDER_PROJECTION) is True or metadata.get(WORK_ORDER_PROJECTION) is True


def _order_texts(task: Mapping[str, Any], objective: Any, contract: dict, historical_forms: bool) -> tuple[Any, dict]:
    """A projected order's objective and predecessor brief point at the full owner section below them."""
    if not (_projected(task) and (carried := work_order_owner_rows(task, historical_forms=historical_forms))):
        return objective, contract
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    if contract.get("predecessor_authority"):
        contract = {**contract, "predecessor_authority": project_authority(contract["predecessor_authority"], carried[0])}
    if isinstance(objective, str):
        objective = project_objective(_text(objective), {**task, **metadata}, carried[0])
    return objective, contract


def _render_external_work_order(task: Mapping[str, Any], *, historical_forms: bool = False,
                                start_rows: dict | None = None, start_context: Any = None) -> str:
    contract = task.get("task_contract") if isinstance(task.get("task_contract"), dict) else {}
    assignment_context = "" if task.get("context") is None else str(task.get("context"))
    inherited_context = "" if contract.get("context") is None else str(contract.get("context"))
    context_sections = []
    if assignment_context:
        context_sections.append("DELEGATED ASSIGNMENT CONTEXT\n" + assignment_context)
    if inherited_context and inherited_context != assignment_context:
        context_sections.append("INHERITED CALLER AUTHORITY CONTEXT\n" + inherited_context)
    represented_keys = {
        "objective", "context", "expected_output", "constraints", "acceptance_claims",
        "attachment_manifest",
    }
    remaining_contract = {
        key: value for key, value in contract.items() if key not in represented_keys
    }
    objective, remaining_contract = _order_texts(task, task.get("objective") or contract.get("objective")
                                                 or task.get("description"), remaining_contract, historical_forms)
    sections: list[tuple[str, Any]] = [
        ("INPUT SOURCE SELECTION", input_source_selection_receipt(task)),
        ("OBJECTIVE", objective),
        ("PARENT CONTEXT / REFERENCES", "\n\n".join(context_sections)),
        ("EXPECTED OUTPUT", task.get("expected_output") or contract.get("expected_output")),
        ("CONSTRAINTS / NON-GOALS", task.get("constraints") or contract.get("constraints")),
        ("ACCEPTANCE CLAIMS", contract.get("acceptance_claims")),
        ("TASK CONTRACT AUTHORITY", remaining_contract),
        ("INHERITED TASK INPUTS", contract.get("attachment_manifest")),
        ("SELECTED DOCUMENTS", _selected_documents(task)),
        ("SELECTED INPUT FILES", _selected_input_files(task)),
    ]
    authority = {
        "task_id": str(task.get("id") or ""),
        "parent_task_id": str(task.get("parent_task_id") or ""),
        "root_task_id": str(task.get("root_task_id") or ""),
        "workspace_root": str(task.get("workspace_root") or ""),
        "workspace_mode": str(task.get("workspace_mode") or ""),
        "task_constraint": task.get("task_constraint") if isinstance(task.get("task_constraint"), dict) else {},
        "allowed_resources": contract.get("allowed_resources") if isinstance(contract.get("allowed_resources"), dict) else {},
        "deadline_at": str(contract.get("deadline_at") or ""),
        "origin_message_ref": task.get("origin_message_ref") if isinstance(task.get("origin_message_ref"), dict) else {},
    }
    owner_words = _owner_words_section(task, historical_forms=historical_forms, start_rows=start_rows,
                                      start_context=start_context)
    rendered = []
    for title, value in sections:
        body = (
            str(value) if title == "PARENT CONTEXT / REFERENCES" and isinstance(value, str)
            else _text(value)
        )
        if body:
            rendered.append(f"{title}\n{body}")
        if title == "PARENT CONTEXT / REFERENCES" and owner_words:
            rendered.append(owner_words)  # verbatim, its own heading; absent for a task scheduled before it
    rendered.append(
        "HOST AUTHORITY BINDING (facts, not instructions to widen)\n"
        + _text(json.dumps(authority, ensure_ascii=False, sort_keys=True))
    )
    return "\n\n".join(rendered)


def _historical_forms(task: Mapping[str, Any]) -> bool:
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    return task.get(FORM_AUTHORSHIP_FACT) is not True and metadata.get(FORM_AUTHORSHIP_FACT) is not True


def work_order_versions(task: Mapping[str, Any], *, start_rows: dict | None = None) -> Iterator[tuple[str, str]]:
    """The current scheduled bytes and, when the scheduling record permits it, the legacy form rendering."""
    # A task queued before the change may have first started with the current renderer.
    for historical in ((False, True) if _historical_forms(task) else (False,)):
        text = _render_external_work_order(task, historical_forms=historical, start_rows=start_rows)
        yield sha256(text.encode("utf-8")).hexdigest(), text


def compiled_start_request(ctx: Any, prompt: str, fingerprint: str, coverage: str) -> tuple[str, dict]:
    """Project the full private order into a new request without changing its canonical digest or archive.

    The physical request and its row evidence are rendered together, never from a partial prompt or on retry.
    """
    import copy

    bootstrap = getattr(ctx, "_configured_actor_bootstrap", None)
    if (coverage != "partial" and isinstance(bootstrap, dict) and fingerprint
            and fingerprint == bootstrap.get("work_order_fingerprint") and prompt == bootstrap.get("canonical_work_order")):
        if (task := bootstrap.get("queued_task")) is not None:
            rows: dict = {}
            return _render_external_work_order(task, start_rows=rows, start_context=ctx), rows
        return prompt, copy.deepcopy(bootstrap.get("start_owner_rows") or {})
    return prompt, {}


def start_assignment(ctx, prompt, actor, facts, prompt_rows=None):
    """Return the prompt, host assignment and versions printed by either. ``prompt_rows``:
    what this request's own prompt prints of my human's rows (a continuation)."""
    if actor.get("compiled_work_order"):
        if prompt_rows is not None:  # a continuation sends its own words, not the old compiled prompt
            return prompt, "", {}
        text, rows = compiled_start_request(ctx, prompt, facts["work_order_fingerprint"], facts["work_order_coverage"])
        return text, "", rows
    rows = {}
    return prompt, assignment_instructions(ctx, start_rows=rows, prompt_rows=prompt_rows), rows


def host_instructions(authority: Any, assignment: str = "", payload_skill: str = "",
                      coordination_context: str = "") -> str:
    """The system-prompt text this run's shape earns. One builder, no dialect.

    ``assignment`` is the host-authored contract block (``assignment_instructions``);
    appended last so the prohibitions stay the opening statement. A payload run
    (``payload_skill`` non-empty) gets the truthful variant: editing the selected
    skill's user-authored files IS the assignment (gate fix 3).
    """
    from ouroboros import delegate_start_instructions as texts
    from ouroboros.answer_facts import QUOTE_LINES

    text = texts.HOST_INSTRUCTIONS.format(quote_lines=QUOTE_LINES)
    if payload_skill:
        from ouroboros.tools.delegate_integration import payload_host_instructions

        text = payload_host_instructions(text, payload_skill)
    text += texts.HOST_FACTS_INSTRUCTION  # the engine's host facts, once, for every delegated session
    text += "\n\n" + texts.SHARED_ENVIRONMENT_INSTRUCTION
    if authority.delegated:
        text += (
            " No filesystem sandbox is requested; scoped HOME selects native state "
            "and credentials, not filesystem confinement. Report actual access "
            "honestly and do not claim to be sandboxed."
            if authority.access == "full" else texts.UNPROVEN_BOUNDARY_INSTRUCTION
        )
    text += texts.access_instruction(authority.access, investigation=authority.investigation)  # powers, not a wider assignment
    if assignment:
        text += "\n\n" + assignment
    return texts.append_coordination_context(text, coordination_context)


def start_owner_evidence(evidence: dict | None) -> dict:
    """The fact a new START_REQUESTED row keeps of my human's rows its complete host blocks printed (``capture_rows``:
    the assignment or full compiled order and its tail, or a continuation's words), read from those blocks alone: each
    row's printed version, what a live frame of it would give, and each body shown whole by its stamp (``start_bodies``),
    which a later frame of the same words names. {} for a retry, which keeps its first row's."""
    return {} if evidence is None else {"start_owner_evidence": {
        "rows": sorted(evidence.get("keys") or ()), "frames": sorted(evidence.get("frames") or ()),
        "bodies": start_bodies(evidence)}}


def _matching_work_orders(task: Mapping[str, Any], fingerprints: set[str], *,
                          versions: Mapping[str, str] | None = None) -> dict[str, str]:
    """Read only versions proved byte-for-byte by a retained digest."""
    matches: dict[str, str] = {}
    for digest, text in versions.items() if versions is not None else work_order_versions(task):
        if digest in fingerprints:
            matches[digest] = text
            if len(matches) == len(fingerprints):
                break
    return matches


def _frozen_work_order(task: Mapping[str, Any], expected_sha: str = "") -> str | None:
    if not expected_sha:
        return _render_external_work_order(task)  # an unfixed brief is a current reading, not a legacy attribution
    return _matching_work_orders(task, {expected_sha}).get(expected_sha)


def _launched_session_fingerprints(identity_drive: Any, task_id: str, snapshot: Mapping[str, Any]) -> set[str]:
    """Read candidate digests for a task without an automatic bootstrap identity.

    The same actor can start independent work. Its fingerprints are only candidates until
    the canonical bytes match. An empty set means no applicable row in a readable snapshot.
    """
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import task_snapshot

    fields = ("selected_subagent_id", "config_fingerprint")
    actor = tuple(str(snapshot.get(key) or "") for key in fields)
    if not all(actor):
        raise ValueError("configured work-order identity is incomplete")
    view = task_snapshot(identity_drive, task_id)
    rows = [vars(run) for run in view["runs"].values() if not run.review_owned and not run.continuation_of]
    rows.extend(item for item in view["pending"]
                if not item.get("continuation_of") and not custody.review_owned_source(item.get("source")))
    fingerprints: set[str] = set()
    for row in rows:
        binding = tuple(str(row.get(key) or "") for key in fields)
        if any(known and known != requested for known, requested in zip(binding, actor)):
            continue
        digest = row.get("work_order_fingerprint")
        if not all(binding) or not isinstance(digest, str) or not digest:
            raise ValueError("recorded work-order identity is incomplete")
        fingerprints.add(digest)
    return fingerprints


def work_order_source_projection(
    task: Mapping[str, Any], start_char: Any = None, end_char: Any = None, *, identity_drive: Any = None,
) -> tuple[dict[str, Any] | None, str]:
    """Return one bounded, actor-readable slice of the canonical work order.

    ``get_task_result`` uses this projection, and source validation uses the same
    renderer, so the selector resolves to the exact bytes the host checks.  A caller
    must request both bounds; the reader never silently emits a large complete brief.
    """

    if not task:
        return None, "source_unavailable"
    if not task.get("id") and task.get("task_id"):
        task = {**task, "id": task.get("task_id")}
    fingerprints: set[str] = set()
    versions: dict[str, str] | None = None
    snapshot = task.get("configured_subagent")
    route = snapshot.get("route") if isinstance(snapshot, Mapping) else None
    if identity_drive is not None and isinstance(route, Mapping) and route.get("kind") == "agent_session":
        from ouroboros.delegate_bootstrap_identity import read_identity
        from ouroboros.store import StoreError
        from ouroboros.task_results import validate_task_id

        try:
            tid = validate_task_id(task.get("id"))
        except ValueError:
            return None, "source_selector_invalid"
        try:
            if identity := read_identity(identity_drive, tid):
                saved = identity.get("work_order_fingerprint")
                if not isinstance(saved, str) or not saved:
                    return None, "source_identity_unverifiable"
                fingerprints.add(saved)
            elif _historical_forms(task):
                # Unrelated starts cannot bind this brief. Read their digests only to disambiguate distinct versions.
                versions = dict(work_order_versions(task))
                if len(versions) > 1:
                    fingerprints = _launched_session_fingerprints(identity_drive, tid, snapshot)
        except (AttributeError, KeyError, OSError, StoreError, TypeError, ValueError):
            return None, "source_identity_unverifiable"
    if fingerprints:
        matches = _matching_work_orders(task, fingerprints, versions=versions)
        if len(matches) > 1:
            return None, "source_identity_unverifiable"  # the task selector does not name an invocation
        if not matches:
            return None, "source_digest_mismatch"
        rendered = next(iter(matches.values()))
    else:
        rendered = next(iter(versions.values())) if versions else compile_external_work_order(task)
    from ouroboros.artifacts import text_source_range_projection

    return text_source_range_projection(rendered, "canonical_work_order", start_char, end_char)


def _source_task_from_context(ctx: Any, task_id: str) -> dict[str, Any]:
    """The durable task-result row, over this task's own active context as its pre-write fallback. Another task's order
    is its stored row alone (``{}`` when none can be read): the reader's words, contract and folder are never its."""
    try:
        from pathlib import Path
        from ouroboros.task_status import load_effective_task_result

        root = Path(str(getattr(ctx, "budget_drive_root", "") or getattr(ctx, "drive_root", "")))
        stored = load_effective_task_result(root, task_id, materialize_artifacts=False)
    except Exception:
        stored = {}
    stored = {key: value for key, value in stored.items() if value not in (None, "")} if isinstance(stored, Mapping) else {}
    if task_id != str(getattr(ctx, "task_id", "") or "").strip():
        return {**stored, "id": task_id} if stored else {}
    metadata = getattr(ctx, "task_metadata", {})
    task = dict(metadata) if isinstance(metadata, Mapping) else {}
    contract = getattr(ctx, "task_contract", {})
    task["task_contract"] = dict(contract) if isinstance(contract, Mapping) else {}
    if not task.get("workspace_root"):
        workspace_root = getattr(ctx, "workspace_root", None)
        if workspace_root:
            task["workspace_root"] = str(workspace_root)
    if not task.get("workspace_mode"):
        workspace_mode = getattr(ctx, "workspace_mode", "")
        if workspace_mode:
            task["workspace_mode"] = str(workspace_mode)
    if "task_constraint" not in task:
        raw_constraint = getattr(ctx, "task_constraint", None)
        if isinstance(raw_constraint, Mapping):
            task["task_constraint"] = dict(raw_constraint)
    task = {**task, **stored, "id": task_id}
    if not isinstance(task.get("task_contract"), Mapping):
        task["task_contract"] = dict(contract) if isinstance(contract, Mapping) else {}
    return task


def canonical_work_order_source(ctx: Any, request: Mapping[str, Any]) -> tuple[str, str]:
    """Materialize the exact complete brief behind one source request.

    The source-range answer is checked against the same deterministic renderer that
    created the over-budget fingerprint.  This is an existing authority read, not a
    second retrieval system: ``ToolContext`` already carries the immutable contract,
    lineage, origin, workspace and raw constraint mapping used at task admission.
    """

    source = request.get("source") if isinstance(request, Mapping) else None
    task_id = str(source.get("task_id") or "").strip() if isinstance(source, Mapping) else ""
    task_id = task_id or str(getattr(ctx, "task_id", "") or "").strip()
    if not task_id or not isinstance(source, Mapping):
        return "", "source_selector_missing"
    try:
        from ouroboros.agent_startup_checks import valid_task_result_authority_source

        arguments = source.get("arguments")
        if (
            not valid_task_result_authority_source(source, task_id)
            or source.get("projection") != "canonical_work_order"
            or not isinstance(arguments, Mapping)
            or arguments.get("include_work_order_source") is not True
        ):
            return "", "source_selector_invalid"
    except Exception:
        return "", "source_selector_unverifiable"
    task = _source_task_from_context(ctx, task_id)
    if not task:
        return "", "source_unavailable"
    expected_sha = str(request.get("complete_sha256") or "")
    rendered = _frozen_work_order(task, expected_sha)
    if rendered is None or sha256(rendered.encode("utf-8")).hexdigest() != expected_sha:
        return "", "source_digest_mismatch"
    raw_chars = request.get("complete_chars")
    expected_chars = raw_chars if type(raw_chars) is int else -1
    if expected_chars != len(rendered):
        return "", "source_size_mismatch"
    return rendered, ""


def validate_work_order_source_response(
    ctx: Any, request: Mapping[str, Any], response: Any,
) -> tuple[dict[str, Any] | None, str]:
    """Verify one typed source range against canonical bytes before delivery.

    The model's ``complete`` claim is deliberately ignored.  Only an exact selector,
    digest, bounded interval and byte-for-byte range match earns a durable interval
    receipt; a host that cannot materialize the source answers with a typed refusal.
    """

    if not isinstance(response, Mapping):
        return None, "source_response_missing"
    if isinstance(response.get("schema"), bool) or response.get("schema") != 1 \
            or str(response.get("kind") or "") != "source_response":
        return None, "source_response_shape_invalid"
    request_source = request.get("source") if isinstance(request, Mapping) else None
    if not isinstance(request_source, Mapping) or response.get("source") != request_source:
        return None, "source_selector_mismatch"
    expected_sha = str(request.get("complete_sha256") or "")
    if str(response.get("complete_sha256") or "") != expected_sha:
        return None, "source_digest_mismatch"
    full_text, reason = canonical_work_order_source(ctx, request)
    if reason:
        return None, reason
    start, end = response.get("start_char"), response.get("end_char")
    if type(start) is not int or type(end) is not int:
        return None, "source_range_invalid"
    text = response.get("text")
    if not isinstance(text, str) or start < 0 or end <= start or end > len(full_text):
        return None, "source_range_invalid"
    if text != full_text[start:end]:
        return None, "source_range_mismatch"
    return {
        "start_char": start,
        "end_char": end,
        "complete_sha256": expected_sha,
        "source": dict(request_source),
        "text_chars": len(text),
        "text_sha256": sha256(text.encode("utf-8")).hexdigest(),
    }, ""


def compile_external_work_order(task: Mapping[str, Any]) -> str:
    """Compile the complete chosen brief; transport limits belong to the recipient."""

    return _render_external_work_order(task)


def _own_body_source(ctx: Any, target_root: str, source_root: str) -> tuple[Any, bool]:
    """``(root, prepared)``: where a session reads the author's own body, or ``(None, False)``.

    Identity comes from the selected task source; bytes come from the prepared copy
    (``prepared``), never a foreign target's file. Declared folderless body work
    reads the system docs, not its scratch."""
    from ouroboros import work_domain
    from ouroboros.context_layout import task_design_source

    selected = task_design_source(ctx, _context_task(ctx))
    if selected is None:
        return None, False
    try:
        folder = work_domain.settle(target_root).relative_to(work_domain.settle(selected))
    except ValueError:
        from ouroboros.tool_access_roots import RoomFolderUnavailable
        from ouroboros.tools.tool_resolution import active_repo_dir_for
        from ouroboros.workspace_copies import same_directory

        try:
            active = active_repo_dir_for(ctx)
        except RoomFolderUnavailable:
            return None, False  # An independent target does not inherit the unusable room's body identity.
        if not same_directory(target_root, active):
            return None, False  # e.g. a payload session launched by an own-body task
        return selected, False
    source = work_domain.settle(source_root)
    for _part in folder.parts:
        source = source.parent  # an investigation can start below the copied repo root
    return source, True


def _context_task(ctx: Any) -> dict[str, Any]:
    """The task facts a design source is selected by: the context's metadata and its contract."""
    metadata = getattr(ctx, "task_metadata", {})
    task = dict(metadata) if isinstance(metadata, Mapping) else {}
    task["task_contract"] = getattr(ctx, "task_contract", {})
    return task


def session_design_navigation(ctx: Any, *, target_root: str, source_root: str) -> str:
    """Pin the body's DESIGN in the prepared session request (``design_bible_view`` + digest).
    Sessions on a non-body working folder take ``author_design_source`` (declared self-work or folderless room)."""
    from ouroboros.context_layout import author_design_source, design_bible_view, read_design_source
    from ouroboros.tools.tool_resolution import active_repo_dir_for
    from ouroboros.workspace_copies import same_directory

    source, prepared = _own_body_source(ctx, target_root, source_root)
    installed, same_active = False, False
    with contextlib.suppress(ValueError):
        same_active = same_directory(target_root, active_repo_dir_for(ctx))
    if not prepared and same_active:
        source, installed = author_design_source(ctx, _context_task(ctx))
    if source is None:
        return ""
    path = source / "docs/DESIGN.md"
    raw, text = read_design_source(path) or (None, None)
    view = design_bible_view(text, source=str(path), installed=installed)
    digest = f"\nSource bytes SHA-256: {sha256(raw).hexdigest()}." if raw is not None else ""
    return "\n\nDESIGN DELIVERY (host instructions, separate from canonical work order)\n" + view + digest


def session_constitution_pointer(ctx: Any, *, target_root: str, source_root: str) -> str:
    """Point an own-body session at the constitution of the body it works on, beside DESIGN.

    The leaf is an executor, not Ouroboros, and starts before its nanny's first turn; a path
    and the pinned bytes' digest let its first proposals meet P1. The text is never inlined."""
    source, _prepared = _own_body_source(ctx, target_root, source_root)
    if source is None:
        return ""
    path = source / "BIBLE.md"
    head = "\n\nCONSTITUTION DELIVERY (host instructions, separate from canonical work order)\n"
    try:
        digest = sha256(path.read_bytes()).hexdigest()
    except OSError:
        return head + f"BIBLE.md source unavailable at {path}; no constitution delivered."
    return head + (f"This work concerns the body of Ouroboros, which {path} governs. Before your first proposal, "
                   "read its Principle 1 (continuity, memory and the cognitive horizon); read the rest as the "
                   f"work needs.\nSource bytes SHA-256: {digest}.")


def session_service_directories(ctx: Any, gateway: Any, route: Any, authority: Any, *, snapshot: Any,
                                payload: bool, execution_root: str, in_place: str = "", thread: bool = False) -> Any:
    """What ONE first start's private copy may write outside it, prepared before the binding, the host
    references and the request name it (``workspace_preflight.session_service_directories``).

    The delegating task's drive owns the short scratch, keyed by the snapshot. A same-tree
    continuation from another task can receive a different scratch. ``in_place`` is the invocation
    of an in-place run, which has no copy: at full access it gets its own scratch, named and never
    granted, in a private child of the home where it qualifies (``private``); a ``workspace_write``
    one gets none, since that would be a new grant. A ``thread`` start (a plan thread's, a promoted turn included)
    sends its engine the execution geometry only: a ``workspace_write`` one gets none made or named, since no grant
    could reach the engine; a full one still owns and names its own. A skill payload,
    an engine directory copy and any other session without a copy get none, as does a start in an engine's
    declared remote workspace, which works there and is sent no folder beside it (``remote_workspace``); a retry
    replays recorded old paths and never comes here, even if the original task's drive or the OS already
    retired them."""
    from ouroboros.tool_access_paths import canonical_data_root
    from ouroboros.workspace_preflight import ServiceDirectories, session_service_directories as prepare

    declared = getattr(gateway, "stages_workspace", False) and (getattr(gateway, "engine_ref", None) or {}).get("workspace")
    if payload or declared or (snapshot is None and not (in_place and authority.access == "full")):
        return ServiceDirectories()
    if thread and authority.mode == "agent" and authority.access == "workspace_write":  # its turn's grant never reaches the engine
        return ServiceDirectories(limitation="thread_turns_carry_no_grant: a plan thread's turns carry no execution grant")
    return prepare(gateway, route.route_id, access=authority.access, mode=authority.mode,
                   data_root=canonical_data_root(ctx), drive_root=getattr(ctx, "drive_root", ""),
                   task_id=str(getattr(ctx, "task_id", "") or ""),
                   key=snapshot.snapshot_id if snapshot is not None else f"in-place-{in_place}",
                   execution_root=execution_root, private=snapshot is None)


def in_place_scratch(ctx: Any, gateway: Any, route: Any, authority: Any, invocation_id: str, target_root: str) -> Any:
    """One in-place run's scratch preparation, deferred: ``delegate_directory.in_place_start`` calls it
    only after accepting the start (``session_service_directories`` with ``in_place``). A remote engine cannot
    edit this computer's folder: it would edit a copy on its host that no in-place capture brings back, so that
    start is refused here, before anything is recorded or sent."""
    from functools import partial

    if getattr(gateway, "stages_workspace", False):
        from ouroboros.gateways.claudexor import ClaudexorUnavailable

        raise ClaudexorUnavailable("remote_in_place_unsupported", "workspace='in_place' edits your folder directly, "
                                   "which a remote engine cannot reach. Omit workspace to work in a private copy (its "
                                   "result comes back for apply or reject), or use one of the engine's declared remote "
                                   "workspaces. Nothing was started.")

    return partial(session_service_directories, ctx, gateway, route, authority, snapshot=None, payload=False,
                   execution_root=target_root, in_place=invocation_id)


_ATTACHMENTS_HOLDER = (" An attachment named under a row is retained by the host: the task that started this "
                       "session holds it and can be asked for it.")
START_TAIL_FACT = ("[Host fact: these rows of my human's bring new or updated information beyond the work order and "
                   "instructions above, each with the message or card it answers; the host carries them with this start, "
                   "their words verbatim or, where a block above showed the same recorded words whole, named by its stamp."
                   + _ATTACHMENTS_HOLDER + "]")
# Closes the gap lines a session's order keeps from its scheduling: the start's own read says what became of them.
SCHEDULING_GAPS_FACT = ("[Host fact: the lines above name what could not be read when this work was scheduled. Each start "
                        "and continuation reads it again and says, in its host instructions or prompt, what is new or "
                        "still unreadable; where it says neither, that read found nothing new.]")
CONTINUATION_TAIL_FACT = ("[Host fact: the host carries all these rows of my human's with this continuation, each with "
                          "the message or card it answers, verbatim: the engine may continue in a new session that holds no "
                          "earlier start, so some may repeat what an earlier start of this work printed."
                          + _ATTACHMENTS_HOLDER + "]")


def continuation_words_tail(ctx: Any, evidence: dict | None = None) -> str:
    """Every row of my human's of the starter's set at this handoff (``work_words``: the room read live), each with the
    message it replies to (a work card by its address and preview) or the card it answers closed by its answer's facts
    (``with_bound_replies``), under the session heading with the gap lines of a store that could not be read; "" when the
    set holds none, its gap lines then in ``evidence`` alone (a notice for ``with_run_binding``, never this turn's
    words). A row a live frame could not reach (``unsupported``) rides here."""
    return _words_tail(ctx, CONTINUATION_TAIL_FACT, (), (), evidence, {})


def start_words_tail(ctx: Any, evidence: dict) -> str:
    """The current owner set minus the versions its fresh start's complete host blocks already print; a body they
    showed whole is named by its stamp there (``start_anchors``), as are the authored words of a message they showed
    whole by one view, now replied to by another (``views``), and ``evidence`` then holds the tail's rows too. An
    answered card is compared as it is now read, with its answer's facts (``with_bound_replies``: the asker's table, else
    the answer's own snapshot): a compiled order printed it as it was captured, so what the answer adds since rides
    here, beside the name of the card printed there. With no row to add, the lines of what this read could not reach
    stand alone, less those the assignment above already printed."""
    return (_words_tail(ctx, START_TAIL_FACT, evidence.get("keys") or (), (), evidence, evidence)
            or "\n".join(evidence["gaps"]))


def _bound_sources(ctx: Any, root: Any) -> list:
    """The records this work holds that bind my human's rows to what they answer: its held chat rows and its own mail,
    acknowledged included (``owner_mailbox.drain_owner_entries``, read only). A mail that cannot be read binds nothing."""
    held = getattr(ctx, "_held_owner_messages", None)
    sources = [row for row in (held.values() if isinstance(held, Mapping) else ()) if isinstance(row, Mapping)]
    try:
        from pathlib import Path

        from ouroboros.owner_mailbox import drain_owner_entries

        sources += [entry for entry in drain_owner_entries(Path(root), str(getattr(ctx, "task_id", "") or ""),
                                                           include_acknowledged=True) if isinstance(entry, Mapping)]
    except (OSError, ValueError):
        log.debug("this work's mail is unreadable for what its rows answer", exc_info=True)
    return sources


def with_bound_replies(ctx: Any, rows: list, root: Any, *, prepared: Any = None) -> list:
    """``rows`` with what each row's own record binds of the message it answers, for every START and continuation as for
    a live frame (``owner_words._chat_words``): a work card my human replied on, by its address and preview as acceptance
    captured it (``reply_beside``, the very line a frame names it by), where the row stands without it; and each answered
    card a row replies to closed by what its answer's frame gives beyond it (``with_card_facts``): as the asker's table
    records the card, else, where the table no longer holds it answered, by the snapshot bound to the answer itself
    (``answered_card_source``: a held row's quiz, a delivery's ``answer_snapshot``, a late answer's typed snapshot), so
    its times, its return route and whether its asker went on under the assumption are told. A record binds a row by
    its exact physical digest; nothing is inferred from text. No task is read and nothing granted. The work's records
    are read only for a row that lacks what they bind: one whose own record names a work card (``REPLY_ADDRESS``) without
    its line (a held or live row has it from its own reference, a corpus row from such a twin), or a card without its
    answer's facts; rows that need neither read none."""
    from ouroboros.delegated_owner_projection import CARD_FACTS, REPLY_ADDRESS
    from ouroboros.dialogue_provenance import relation_text
    from ouroboros.owner_quiz import STATE_ANSWERED, answer_card_facts, quiz_states
    from ouroboros.owner_relay import owner_row_identity
    from ouroboros.owner_words import REPLY_TARGET, answered_card_source
    from ouroboros.reply_source import WORK_ORDER_REPLY_VIEWS, held_reply_roots, session_reply_rows

    metadata = getattr(ctx, "task_metadata", None)
    views = metadata.get(WORK_ORDER_REPLY_VIEWS) if isinstance(metadata, Mapping) else None
    rows = session_reply_rows(rows, root, held_reply_roots(ctx), views=views, prepared=prepared)

    def card(row):
        ref = str(row.get("ref") or "")
        return row.get("source") == REPLY_TARGET and not row.get(CARD_FACTS) and ref.startswith("quiz ") and " of task " in ref
    bare = {id(row) for row in rows if row.get("source") != REPLY_TARGET and not row.get("reply_beside")
            and row.get("row_sha256") and str(row.get(REPLY_ADDRESS) or "").startswith("task:")}
    if root is None or not (bare or any(card(row) for row in rows)):
        return with_card_facts(rows, root)
    cards, beside = {}, {}
    for source in _bound_sources(ctx, root):
        block, asker = answered_card_source(source, source.get("_owner_source_root") or root)
        if isinstance(block, Mapping) and block.get("quiz_id") and asker:
            cards.setdefault(f"quiz {block['quiz_id']} of task {asker}", (dict(block), str(asker)))
        reference = source.get("reply_reference") if "reply_reference" in source else source.get("reply_to")
        if isinstance(reference, Mapping) and str(reference.get("address") or "").startswith("task:"):
            origin = source.get("origin_message_ref")
            digest = (origin.get("row_sha256") if isinstance(origin, Mapping) and "reply_reference" in source
                      else owner_row_identity(source).get("row_sha256") if source.get("direction") == "in" else "")
            if digest:
                beside.setdefault(str(digest), relation_text({"reply_to": dict(reference)}, model=True).strip())
    states: dict = {}
    closed = []
    for row in rows:
        ref = str(row.get("ref") or "")
        if card(row) and ref in cards:
            block, asker = cards[ref]
            quiz = ref.removeprefix("quiz ").partition(" of task ")[0]
            table = states[asker] if asker in states else states.setdefault(asker, quiz_states(root, asker))
            if (table.get(quiz) or {}).get("state") != STATE_ANSWERED and (facts := answer_card_facts(block, asker)):
                row = {**row, CARD_FACTS: facts}
        elif id(row) in bare and (line := beside.get(str(row["row_sha256"]))):
            row = {**row, "reply_beside": line}
        closed.append(row)
    return with_card_facts(closed, root)


def _words_tail(ctx, fact, keys, frames, evidence, above):
    from ouroboros.owner_words import _data_root, _earlier_refs, render_owner_words, work_words

    every, _marker, gaps = work_words(ctx, brief=True)
    gaps = [line for line in gaps if line not in above.get("gaps", ())]
    if evidence is not None:
        evidence["gaps"] = gaps
    bound = with_bound_replies(ctx, every, _data_root(ctx), prepared=above.get("compiled_reply_views"))
    rows = unseen_start_rows(bound, keys, _earlier_refs(ctx), frames)
    if not rows:
        return ""
    shown = project_rows(rows, anchors=start_anchors(above, rows), told=told_rows(above), views=above.get("views"))
    if evidence is not None:
        capture_rows(rows, evidence, shown=shown)
    meta = getattr(ctx, "task_metadata", None)
    root = str((meta.get("root_task_id") if isinstance(meta, Mapping) else "") or getattr(ctx, "task_id", "") or "")
    return render_owner_words(shown, audience="session", root_task_id=root, gaps=[*gaps, fact])


NAMED_NOTES = "knowledge_notes"  # the notes the delegating mind names for a helper, by knowledge_read's address


def knowledge_notes_parameter(text: str) -> dict[str, Any]:
    """Shared address shape; each tool documents when its selection takes effect.

    Compact custom projection keeps the address shape without the parameter prose.
    """
    item = {"type": "object", "required": ["topic"], "additionalProperties": False,
            "properties": {"topic": {"type": "string"}, "scope": {"type": "string"}}}
    return {NAMED_NOTES: {"type": "array", "items": item,
                          "description": "Notes of mine by their knowledge_read address ({topic, scope?}). A session gets them "
                                         "whole, under declared input too, because it cannot open my memory. " + text}}


class NamedNoteError(ValueError):
    """Named notes the caller cannot hand on, each problem with the call that works; nothing was queued or sent."""

    def __init__(self, problems: list[str], *, code: str = "knowledge_note_unresolved") -> None:
        super().__init__("; ".join(problems))
        self.code, self.detail = code, str(self)


def note_label(entry: Mapping[str, Any]) -> str:
    return f"{entry.get('topic')} ({entry.get('scope')})"


def _note_address(reader: Any, topic: str, scope: str, *, transfer: bool):
    """Check reader and path first; the range and revision may depend on the captured note."""
    from inspect import signature

    from ouroboros.delegate_readonly_inputs import admit_selected_path_policy, require_selected_tool
    from ouroboros.knowledge import shelf_spelling
    from ouroboros.tool_access import active_tool_profile, decide_tool_access, workspace_mode_block_reason
    from ouroboros.tool_access_types import ResolvedResourceBinding
    from ouroboros.tools.knowledge import _address, _knowledge_read, _range
    from ouroboros.tools.registry_core import PRESENCE_RESOURCE_BLOCKED, _presence_binding_allowed

    bound = require_selected_tool(reader, "knowledge_read", {"topic": topic, "scope": scope})
    if problem := workspace_mode_block_reason(reader):
        raise PermissionError(f"Workspace restriction ({problem}).")
    try:
        call = signature(_knowledge_read).bind(reader, **bound)
        call.apply_defaults()
        args = call.arguments
        start, end, version = args["start_char"], args["end_char"], args["version"]
        # A zero-length source is the necessary shape check: any valid whole
        # range starts at zero, and _range clamps a nonnegative end to EOF.
        _range(0, start, end)
    except (TypeError, ValueError):
        raise _not_whole() from None
    if (args["view"] not in ("note", None, "") or args["fingerprint"] not in (None, "")
            or (version is not None and not isinstance(version, str))):
        raise _not_whole()
    version = version if version and version.strip() else None
    if version is not None and (len(version) != 64 or version.strip("0123456789abcdef")):
        raise _not_whole()
    # A host binding may fill the default scope or name the same shelf entry, not select another one.
    effective = (args["topic"], args["scope"])
    requested = (topic, scope or args["scope"])
    address = _address(reader, *requested)
    # Project knowledge has a semantic reader and is deliberately not a generic
    # file-tool target. Check the positive ceiling and path policy on its exact canonical path.
    profile = active_tool_profile(reader)
    decision = decide_tool_access(profile=profile, root="runtime_data", operation="read")
    if not decision.allow:
        raise PermissionError(decision.reason)
    binding = ResolvedResourceBinding(
        profile=profile, root="runtime_data", operation="read", base_path=address.canonical_root,
        target_path=address.path.resolve(), source="runtime_data", skill_name="",
        state_drive_root=address.canonical_root, requested_path=address.path)
    if not _presence_binding_allowed(reader, binding):
        raise PermissionError(PRESENCE_RESOURCE_BLOCKED)
    admit_selected_path_policy(reader, binding, transfer=transfer)
    if effective != requested:
        bound_address = _address(reader, *effective)
        if bound_address != address and (bound_address.shelf != address.shelf
                                         or shelf_spelling(bound_address) != shelf_spelling(address)):
            raise PermissionError("The bound knowledge_read selects a different note.")
    return address, (end, version)


def _not_whole() -> PermissionError:
    return PermissionError("The bound knowledge_read does not select the whole current note.")


def named_note_arguments(value: Any, *, admitted: bool = False) -> tuple[list[dict] | None, list[str]]:
    """The shared shape pass for both launch commands. No reader or store is consulted."""
    from ouroboros.tools.arg_feedback import ignored_argument_note

    if value is None:
        return None, []
    code = "knowledge_note_unresolved" if admitted else "knowledge_notes_invalid"
    if not isinstance(value, list):
        raise NamedNoteError([f"{NAMED_NOTES}={value!r}: use an array of {{topic, scope?}} objects, as knowledge_read "
                              "takes them"], code=code)
    entries, problems, notes = [], [], []
    for index, item in enumerate(value, 1):
        name = f"{NAMED_NOTES} {index}"
        if isinstance(item, str):
            notes.append(f"{name}={item!r} read as {{'topic': {item!r}}}")
            item = {"topic": item}
        if (not isinstance(item, dict) or set(item) - {"topic", "scope"} or not isinstance(item.get("topic"), str)
                or not item["topic"].strip() or not isinstance(item.get("scope", ""), str)):
            problems.append(f"{name}={item!r}: an object {{topic, scope?}} with a nonempty topic, as knowledge_read "
                            "takes it")
            continue
        if "scope" in item and not item["scope"]:
            notes.append(ignored_argument_note(f"{name}.scope", item["scope"],
                                               "this task's project shelf, else global"))
        entries.append({"topic": item["topic"], "scope": item.get("scope", "")})
    if problems:
        raise NamedNoteError(problems, code=code)
    return entries, notes


def _note_readers(ctx, recipient, topic, scope, *, transfer, admitted):
    from ouroboros import knowledge as store

    address, limit = _note_address(ctx, topic, scope, transfer=transfer)
    limits = [limit]
    if admitted:
        if (address.topic, address.scope) != (topic, scope):
            raise PermissionError("The current knowledge_read does not select the admitted note address.")
    else:
        canonical = store.shelf_spelling(address)
        if canonical != address:
            address, limit = _note_address(ctx, canonical.topic, canonical.scope, transfer=transfer)
            if address != canonical:
                raise PermissionError("The bound knowledge_read does not select the canonical note address.")
            limits.append(limit)
    if recipient is not None:
        received, limit = _note_address(recipient, address.topic, address.scope, transfer=transfer)
        if received != address:
            raise PermissionError("The recipient's knowledge_read selects a different source.")
        limits.append(limit)
    return address, limits


def _whole_current(note, limits):
    from ouroboros.tools.knowledge import _range

    size = len(note.text) if any(end for end, _ in limits) else None
    for end, revision in limits:
        if ((revision is not None and revision != note.revision)
                or (end and _range(size, 0, end)[:2] != (0, size))):
            raise _not_whole()


class _SelectedNote(NamedTuple):
    entry: dict
    note: Any = None  # an immutable KnowledgeNote, held only by a start that will include its bytes
    gap: str = ""


def _selected_notes(ctx, entries, notes, *, recipient=None, transfer=False, capture=False, admitted=False):
    """Validate a schedule or take the one capture for a start. An admitted default may lose its source, not its gates."""
    from ouroboros import knowledge as store

    if entries is None:
        return None, notes
    found, problems = {}, []
    for index, entry in enumerate(entries, 1):
        name = f"{NAMED_NOTES} {index}"
        topic, scope = entry["topic"], entry["scope"]
        try:
            address, limits = _note_readers(ctx, recipient, topic, scope, transfer=transfer, admitted=admitted)
        except (PermissionError, ValueError) as exc:
            problems.append(f"{name} {topic!r}: {exc}")
            continue
        except OSError as exc:
            problems.append(f"{name} {topic!r}: the note address could not be checked ({type(exc).__name__})")
            continue
        identity = address.scope, address.topic
        entry = {"topic": address.topic, "scope": address.scope}
        if identity in found:
            notes.append(f"{name} names {note_label(entry)} again; it is carried once")
            continue
        try:
            note = store.read_knowledge_note(address)
        except (OSError, UnicodeDecodeError) as exc:
            if admitted:
                found[identity] = _SelectedNote(entry, gap=type(exc).__name__)
            elif any(end or revision for end, revision in limits):
                problems.append(f"{name} {topic!r}: {_not_whole()}")
            elif isinstance(exc, FileNotFoundError):
                elsewhere = _global_note_hint(ctx, recipient, address, transfer=transfer)
                problems.append(f"{name}: no note {address.topic!r} on the {address.scope} shelf; "
                                f"knowledge_list(scope={address.scope!r}) lists that shelf{elsewhere}")
            else:
                problems.append(f"{name} {topic!r}: the note could not be read ({type(exc).__name__})")
            continue
        try:
            _whole_current(note, limits)
        except PermissionError as exc:
            problems.append(f"{name} {topic!r}: {exc}")
            continue
        found[identity] = _SelectedNote(entry, note if capture else None)
    if problems:
        raise NamedNoteError(problems)
    return list(found.values()), notes


def _global_note_hint(ctx, recipient, address, *, transfer):
    if address.scope != "global":
        try:
            alternate, limits = _note_readers(ctx, recipient, address.topic, "global", transfer=transfer, admitted=True)
            if not any(end or revision for end, revision in limits) and alternate.path.is_file():
                return f"; a global note exists: {{'topic': {address.topic!r}, 'scope': 'global'}}"
        except (OSError, ValueError):
            pass  # A repair hint cannot reveal an unreadable alternate source.
    return ""


def resolve_named_notes(ctx, selection, *, recipient=None, session=False):
    """Schedule addresses, not bodies or claims about their eventual delivery."""
    rows, feedback = _selected_notes(ctx, *selection, recipient=recipient, transfer=session)
    return None if rows is None else [row.entry for row in rows], feedback


def prepare_named_notes(ctx, value, *, admitted=False):
    """Prepare one start from one read of each admitted note; rendering never reopens it."""
    rows, feedback = _selected_notes(ctx, *named_note_arguments(value, admitted=admitted),
                                     transfer=True, capture=True, admitted=admitted)
    return named_notes_section(rows), feedback


def named_notes_section(rows: list[_SelectedNote] | None) -> tuple[str, dict | None]:
    if not rows:
        return "", ({"sent": []} if rows == [] else None)
    parts = ["## Named knowledge notes\nThe notes named for this work (knowledge_notes), each whole as it stood when "
             "this start was prepared."]
    sent, gaps = [], []
    for entry, note, gap in rows:
        if gap:
            gaps.append({**entry, "reason": gap})
            parts.append(f"### {note_label(entry)}\n[Host: this named note could not be read at this start "
                         f"({gap}); its text is not here.]")
            continue
        topic, scope = entry["topic"], entry["scope"]
        text, revision = note.text, note.revision
        state = "metadata unavailable" if note.parse_error else f"state {note.state}"
        parts.append(f"### {note.title}\nNote: knowledge_read(topic={topic!r}, scope={scope!r})\n"
                     f"Revision: {revision} ({state}, {len(text)} chars)\n\n{text}")
        sent.append({**entry, "revision": revision, "chars": len(text)})
    return "\n\n".join(parts), {key: value for key, value in (("sent", sent), ("gaps", gaps)) if value}


def named_notes_block(entries: Any, *, session: bool) -> str:
    """A scheduled child's own reference to the notes its parent named, frozen into its first input: addresses only,
    as ``knowledge_read`` calls; "" without any, so a child scheduled without them keeps its first input."""
    if not entries:
        return ""
    calls = "\n".join(f"- knowledge_read(topic={entry['topic']!r}, scope={entry['scope']!r})" for entry in entries)
    where = ("These are the default for the initial session start only. Their text is not in this input." if session else
             "Their text is not in this input.")
    return ("[NAMED KNOWLEDGE NOTES]\nThe parent named these knowledge notes for this work (knowledge_notes). "
            f"{where}\n{calls}")


_CURRENT_SESSION = object()


def session_memory_references(ctx: Any, named: str = "", prompt_heads: list | None = None,
                              *, selection: Any = _CURRENT_SESSION) -> str:
    """The marks in force for the session task's room (this room's and the global ones), the knowledge outline
    (the global shelf's and its room's: every note by address and title, people's summaries kept) and the heads of
    the notes that claim the situation names a helper of this work carries and of the notes their heads link
    (``held_notes``, each whole, its reader named unavailable; a declared task names their omission instead), as text
    in a session's start request: what a native helper's view holds, pinned outside the canonical work order and its
    fingerprint, so a session task scheduled before the update starts with the marks and the outline too (it carries
    no situation names, so no heads). A continuation passes ``prompt_heads``: a resumed session may keep the
    instructions of its first request, so its current heads are handed back there for its prompt
    (``delegate_continuation.with_run_binding``) and this text only names them (``HEADS_IN_PROMPT``).
    A helper carries its parent's situation names even before the first claim. Marks keep their existing rule: a
    Presence starter's own once the install records a claim; with none, Main's outside a Project.
    Marks use the memory view's own capture. The final ``selection`` supplies the heads and global outline inventory
    (``context_sections.helper_navigation_sections``), never the launcher's earlier capture. The start's explicitly
    chosen ``named`` notes follow independently, shared or declared.
    ``ctx._session_held_heads`` keeps the heads sent, by address and revision, for the start's custody; nothing else
    is written or activated here. A retry replays the recorded bytes."""
    import dataclasses

    from ouroboros import held_notes, knowledge
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.context_sections import helper_navigation_sections
    from ouroboros.contracts.task_contract import task_input_sources
    from ouroboros.held_note_sources import flat, session_selection
    from ouroboros.memory_inventory import membership_facts
    from ouroboros.memory_view import (MemoryViewSnapshot, ROLE_DEFAULTS, _capture_marks, render_room, room_labeler,
                                       view_role, view_room_id)
    from ouroboros.memory_view_events import helper_names
    from ouroboros.tool_access_paths import canonical_data_root

    head = ("\n\nMEMORY DELIVERY (host instructions, separate from canonical work order)\n"
            "What my memory holds for this work as this start was prepared, as a native helper's request holds it: "
            "the marks in force for this work's room and the global ones, then the knowledge outline (every note by "
            "address and title). The calls named beside them are the host's own readers, not yours.\n\n")
    meta = getattr(ctx, "task_metadata", None)
    task = {**(meta if isinstance(meta, Mapping) else {}), "id": str(getattr(ctx, "task_id", "") or "")}
    task["task_contract"] = getattr(ctx, "task_contract", None) or task.get("task_contract")
    ctx._session_held_heads = held = None
    helper = declared = False  # the working-notes line closes held heads and named notes alike
    try:
        root, declared = canonical_data_root(ctx), task_input_sources(task) == "declared"
        selected = session_selection(ctx) if selection is _CURRENT_SESSION else selection
        navigation = {"names": selected.names if selected is not None else helper_names(ctx, root)}
        inventory = selected.inventory if selected is not None and selected.names and (
            selected.inventory or not selected.problem) else None
        outline = "\n\n".join(helper_navigation_sections(root, str(getattr(ctx, "project_id", "") or ""),
                                                         global_capture=navigation, inventory=inventory))
        # The heads' inventory decides the gate; view_role reads Presence under metadata, as helper_names passes it.
        if inventory is None:
            inventory = navigation.get("inventory", ())
        presence = (bool(knowledge.active_claims(root, inventory=inventory))
                    and view_role({"metadata": task}) == "presence")
        room = view_room_id(task, ctx, root, project_chat_ids=membership_facts(root).project_chat_ids,
                            presence=presence)
        spec = dataclasses.replace(ROLE_DEFAULTS["child"], room_id=room)
        store = ChronicleStore(root)  # a chronicle never activated holds no mark; nothing activates it here
        marks = tuple(_capture_marks(store, spec, room_labeler(root))) if store.log_path.exists() else ()
        marks_text = render_room(MemoryViewSnapshot(spec=spec, store_status={"state": "active"}, frontier={}, marks=marks))
        if declared:
            if topics := held_notes.claimed_topics(root, navigation["names"], inventory):
                held = ("[Host: this start does not automatically add heads of room-claiming notes or of the notes "
                        "those heads link, because its input is declared: " + ", ".join(topics) + ".]")
        elif selected is not None:
            if entries := selected.entries:
                held, helper = "\n\n".join(part.full_text for part in entries), True
                ctx._session_held_heads = held_notes.sent_heads(entries) or None
                if prompt_heads is not None:
                    prompt_heads.append(held)
                    held, helper = HEADS_IN_PROMPT, False
            if selected.problem:
                gap = f"[Host: some claimed or linked note heads could not be read ({flat(selected.problem)}).]"
                held = f"{held}\n\n{gap}" if held else gap
    except Exception as exc:  # an unreadable store is a named gap in the start, never a withheld start
        log.warning("session references: my memory could not be read at this start", exc_info=True)
        return head + "\n\n".join(part for part in (
            f"My memory could not be read here ({type(exc).__name__}); this start carries no marks and no outline.",
            declared and DECLARED_SESSION_NOTE, named, named and held_notes.HELPER_NOTE) if part)
    return head + "\n\n".join(part for part in (
        marks_text or "No marks are in force for this work's room or globally.", outline, held,
        declared and DECLARED_SESSION_NOTE, named, (helper or named) and held_notes.HELPER_NOTE) if part)


def session_host_references(ctx: Any, *, target_root: str, source_root: str,
                            private_copy: bool = False, payload_skill: str = "", service: Any = None,
                            start_owner_rows: dict | None = None, named_notes: str = "",
                            prompt_heads: list | None = None, selection: Any = _CURRENT_SESSION,
                            gateway: Any = None) -> str:
    """Host references pinned in a session's start request, computed once at first start.

    Own-body DESIGN (bible whole, the rest by headings) and BIBLE path, the owner's standing rules for every session
    (declared included), marks, outline, held heads and any named notes for this start (``session_memory_references``,
    outside the work order's fingerprint; a continuation's heads go to ``prompt_heads``), and the installed
    instruction-skill index for any workspace;
    a skill-payload builder also gets the serving host's skill contract, whatever its input
    selection, and any other private copy its environment facts: dependency files read at the
    copy's repository root, the environment placed where the session may write (``source_root``,
    possibly a folder below that root, or the scratch ``service`` grants); a read-only session
    has no copy, so it gets neither. A retry replays the recorded bytes. ``start_owner_rows`` (a fresh start's
    versions in complete host blocks) excludes just those rows from the starter's set in ``start_words_tail``, so
    nothing my human said between a session task's scheduling and its first start is lost; a continuation's rows ride
    its own prompt (``delegate_continuation``). Another conversation's words are never host instructions: the rows of
    the sources its held notes link ride the prompt of every start, from the same ``selection`` as the heads."""
    from ouroboros.safety_config import owner_rules_section
    from ouroboros.skill_catalogue import session_skill_index, skill_contract_references  # lazy skill reads

    text = (session_design_navigation(ctx, target_root=target_root, source_root=source_root)
            + session_constitution_pointer(ctx, target_root=target_root, source_root=source_root)
            + owner_rules_section(session=True) + session_memory_references(ctx, named_notes, prompt_heads, selection=selection)
            + session_skill_index(ctx))
    tail = start_words_tail(ctx, start_owner_rows) if start_owner_rows is not None else ""  # a fresh start's own
    tail = f"\n\n{tail}" if tail else ""
    if payload_skill:
        from ouroboros.body_candidate import serving_repo_dir_for

        return text + skill_contract_references(serving_repo_dir_for(ctx)) + tail
    if private_copy:
        from pathlib import Path

        from ouroboros.test_environment import git_ancestor
        from ouroboros.tool_access_paths import canonical_data_root
        from ouroboros.workspace_preflight import session_environment_facts

        start = Path(source_root).resolve()  # the session's execution root: its only write place in the copy
        root, body = _own_body_source(ctx, target_root, source_root)  # the copy's repository root
        root = root if body else git_ancestor(start) or start
        return text + session_environment_facts(root, data_root=canonical_data_root(ctx), body=body, write_root=start,
                                                **({"service": service} if service is not None else {}),
                                                remote=bool(getattr(gateway, "stages_workspace", False))) + tail
    return text + tail


def prepare_start_prompt(ctx: Any, request: dict, gateway: Any, *, selection: Any, bindings: Any = None) -> None:
    """Append linked rows to a fresh prompt; defer any remote ASK bound to its final workspace rendering."""
    from ouroboros.held_note_sources import session_rows

    ranges: list = []
    route = request.get("primaryHarness") if request.get("mode") == "ask" and not request.get("continueFrom") else None
    rows = session_rows(ctx, selection=selection, bindings=bindings, ranges=ranges if route else None)
    if not rows.text:
        return
    request["prompt"] = "\n\n".join(part for part in (request["prompt"], rows.text) if part)
    if not route or not ranges:
        return
    try:
        budget = gateway.ask_input_limits().get(route, {}).get("prompt_budget")
    except Exception:  # no applicable declaration: do not guess a limit
        return
    if type(budget) is not int or budget < 0:
        return
    # This sizing evidence travels only with the host's retry binding, never in an engine POST.
    request["_ordinary_ask_input"] = {"budget": budget, "ranges": [list(row) for row in ranges]}
    if not getattr(gateway, "stages_workspace", False):
        check_ordinary_ask_input(request)


def bind_continuation_memory(ctx, drive, start, authority, binding, instructions, workdir, inputs, named, selection, sources):
    """``(start, instructions)`` of one continuation: its current memory rendered in its prompt, the source proofs that
    prompt actually uses retained. An empty plan turn stays empty: its instructions then tell what the read of my
    human's rows could not reach (``owner_rows["gaps"]``), which every other turn's prompt tells."""
    from ouroboros.delegate_continuation import earlier_held_heads, with_run_binding
    from ouroboros.held_note_sources import session_rows

    rows = session_rows(ctx, selection=selection, bindings=sources)
    retired = bool(selection is not None and not start.heads and not (selection.problem or selection.entries)
                   and earlier_held_heads(drive, start.custody.get("continuation_of", "")))
    start = with_run_binding(start, authority, binding, workdir, inputs, named_notes=named,
                             linked_rows=rows.text, linked_notice_only=not sources,
                             selection=selection, prior_held=retired)
    if not start.prompt:
        instructions = "\n\n".join((instructions, *start.owner_rows.get("gaps", ())))
    return start, instructions


def append_remote_workspace_note(request: dict, note: str) -> None:
    """Finalize remote session text before touching the remote staged copy."""
    request["instructions"] = f"{request.get('instructions') or ''}{note}"
    if request.get("continueFrom"):  # a resumed session may keep its first instructions
        request["prompt"] = f"{request.get('prompt') or ''}{note}"
    check_ordinary_ask_input(request)


def check_ordinary_ask_input(request: dict) -> None:
    """Price the final prompt and instructions together in Unicode scalars, after all rendering for this host."""
    if (limit := request.pop("_ordinary_ask_input", None)) is None:
        return
    budget = limit["budget"]
    size = len(request["prompt"]) + len(request["instructions"])
    if size <= budget:
        return
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    if limit.get("review_result") is True:
        raise ClaudexorUnavailable("input_too_large", f"Nothing was sent. This route declares a text limit of {budget} "
                                   "characters for the prompt and host instructions together; with its host path map "
                                   f"the final request has {size}, and none of it is cut.")
    left = "; ".join(f"room {room}: {count} row(s), {first} to {last}" for room, first, last, count in limit["ranges"])
    raise ClaudexorUnavailable(
        "linked_rows_exceed_input_limit",
        f"Nothing was sent. This ASK route declares a text limit of {budget} characters for the prompt and host "
        f"instructions together; the final request has {size}. An external session cannot read what would be left "
        f"out, so none is cut. Not fitting: {left}. memory_read(room_id=<room>, rows=true) reads them here. "
        "Shorten the brief or choose a route with a larger limit. To change what this work hears, choose declared "
        "inputs for a new helper or explicitly change the source link.")


def session_host_sources(ctx: Any, gateway: Any, inputs: Any, *, target_root: str, source_root: str,
                         payload_skill: str = "", snapshot: Any = None, service: Any = None,
                         evidence_copy: bool = False) -> dict:
    """For an engine that cannot read this computer (``gateway.stages_workspace``; ``{}`` for any other, so a local
    start's request stays as it was), the typed manifest of host files a start's text names for its work, beside
    that text: host-only (``remote_workspace`` sends each, and every engine POST drops the key):
    ``input`` rows are this run's prepared inputs (``ReadonlyInputs.sources``, host-minted copies), ``reference``
    rows the governance files ``session_host_references`` names (the own body's DESIGN and BIBLE, installed
    instruction skills, a payload builder's skill contract). The same owners select both; no text is parsed.
    ``evidence_copy``: an evidence-only engine copy of a folderless start's prepared folder, whose files come home as
    its results and never into a folder (``remote_engines``' admission of a remote directory run reads it)."""
    from pathlib import Path

    from ouroboros.skill_catalogue import session_skill_reference_dirs

    if not getattr(gateway, "stages_workspace", False):
        return {}
    scope_dir = str(getattr(inputs, "scope_root", "") or "")
    rows = [{"path": str(p), "kind": "input", "type": "dir" if str(p) == scope_dir else "file"}
            for p in getattr(inputs, "sources", ()) or ()]
    source, _prepared = _own_body_source(ctx, target_root, source_root)
    references = [(str(source / name), "file", str(source)) for name in ("docs/DESIGN.md", "BIBLE.md")] if source else []
    references += [(str(p), "dir", "") for p in session_skill_reference_dirs(ctx)]
    if payload_skill:
        from ouroboros.body_candidate import serving_repo_dir_for
        from ouroboros.tools.governance_context import (CREATING_SKILLS_PATH, SKILL_PLUGIN_API_PATH,
                                                        SKILL_UI_VALIDATION_PATH)

        serving = Path(serving_repo_dir_for(ctx))
        references += [(str(serving / rel), "file", str(serving)) for rel in
                       (CREATING_SKILLS_PATH, SKILL_PLUGIN_API_PATH, SKILL_UI_VALIDATION_PATH)]
    rows += [{"path": p, "kind": "reference", "type": typ, **({"root": base} if base else {})}
             for p, typ, base in dict.fromkeys(references) if Path(p).exists()]
    out = {"_host_inputs": rows} if rows else {}
    scratch = str(getattr(service, "scratch", "") or "")
    roots = set(getattr(service, "roots", ()) or ())
    if scratch and scratch not in roots:  # a declared remote workspace has none (``session_service_directories``)
        out["_host_scratch"] = scratch
    if evidence_copy:
        out["_evidence_copy"] = True
    # The private checkout may be wider than the investigation's selected starting folder. Keep that difference
    # in the producer's own names; only the selected part is an input to the remote run.
    if snapshot is not None and getattr(snapshot, "snapshot_id", ""):
        root = str(getattr(snapshot, "copy_root", "") or snapshot.path)
        try:
            folder = list(Path(str(snapshot.path)).relative_to(root).parts)
        except ValueError:
            folder = None
        if folder is not None:
            out["_prepared_copy"] = {"snapshot_id": str(snapshot.snapshot_id), "copy_root": root, "folder": folder,
                                     "provenance": "start_folder" if folder else "copy"}
    return out


def session_host(ctx: Any, gateway: Any, inputs: Any, *, target_root: str, source_root: str, snapshot: Any = None,
                 reference: Any = None, payload_skill: str = "", service: Any = None,
                 start_owner_rows: dict | None = None, named_notes: str = "",
                 prompt_heads: list | None = None, selection: Any = _CURRENT_SESSION) -> tuple[str, dict]:
    """A new start's host references (``session_host_references``, with a continuation's ``prompt_heads`` and the start's
    one final memory ``selection``) and their typed manifest for an engine on another host (``session_host_sources``),
    from one reading of its facts: a private copy (``snapshot``, or the task's own) gets its environment facts, and a run
    whose ``reference`` records this start's own prepared folder (``inputs.scope_root``) as its engine copy's source
    (``delegate_directory.prepare_directory_execution``) is that evidence copy whose files come home as its results. Only
    a read-only run or an investigation prepares inputs, and only an investigation's engine copies that folder."""
    from ouroboros.delegate_directory import in_own_copy
    staged = str(getattr(inputs, "scope_root", "") or "")
    text = session_host_references(ctx, target_root=target_root, source_root=source_root, payload_skill=payload_skill,
                                   private_copy=snapshot is not None or in_own_copy(ctx, reference, target_root),
                                   service=service, start_owner_rows=start_owner_rows, named_notes=named_notes,
                                   prompt_heads=prompt_heads, selection=selection, gateway=gateway)
    return text, session_host_sources(ctx, gateway, inputs, target_root=target_root, source_root=source_root,
                                      payload_skill=payload_skill, snapshot=snapshot, service=service,
                                      evidence_copy=bool(staged) and (reference or {}).get("source_root") == staged)


def start_binding_fingerprints(ctx: Any, prompt: str) -> tuple[str, str]:
    """Digest the exact brief and the existing normalized task authority."""

    from ouroboros.delegate_recovery import authority_fingerprint_from_context

    return (
        sha256(str(prompt).encode("utf-8")).hexdigest(),
        authority_fingerprint_from_context(ctx),
    )


def work_order_fingerprint(task: Mapping[str, Any], *, expected_sha: str | None = None) -> str:
    """Digest the schedule-time brief, or prove a recorded digest by reproducing its exact bytes."""

    if expected_sha is not None:
        return expected_sha if expected_sha and _frozen_work_order(task, expected_sha) is not None else ""
    return sha256(compile_external_work_order(task).encode("utf-8")).hexdigest()


__all__ = [
    "DECLARED_WORDS_FACT", "TYPED_STAMPS_FACT", "FORM_AUTHORSHIP_FACT",
    "declared_inputs_carry_owner_words", "declared_words_fact",
    "assignment_instructions", "compile_external_work_order", "canonical_work_order_source",
    "work_order_source_projection", "work_order_versions",
    "validate_work_order_source_response",
    "start_binding_fingerprints", "work_order_fingerprint", "work_order_room_words", "continuation_words_tail",
]
