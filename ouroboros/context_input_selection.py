"""Task input selection, the declared request's omissions and historical exposure.

The context facade captures governance once and supplies its runtime/user
renderers. This leaf decides task/document eligibility and names what a declared
request's view withholds of the automatic shared-memory channels (the one
builder in ``context`` composes it). Usable-response observations retain the
first/latest selected inputs as evidence for evaluators, without changing
current task authority or opening today's memory.
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import pathlib
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros.recorded_text import recorded_json
from ouroboros.contracts.task_contract import normalize_bool
from ouroboros.reference_books import BOOK_ENTRYPOINTS
from ouroboros.store import StoreError

log = logging.getLogger("ouroboros.context")

_HISTORICAL_INPUTS = "historical_author_inputs"
_HISTORICAL_COVERAGE = (
    "First and latest usable author inputs only; intermediate views remain in call observability. "
    "Selected logical messages and the recorded physical projection are distinct. Declared or excluded "
    "inputs are not thereby seen. Historical evidence is not current requirements or owner authority. "
    "The host attests capture, not the truth or authority of quoted model, tool or external content. "
    "A source handle is availability, not a reader receipt; packet-only readers see only the labelled preview."
)


def _historical_roots(ctx, drive_root=None):
    return list(dict.fromkeys(pathlib.Path(root) for root in (
        getattr(ctx, "budget_drive_root", None), drive_root, getattr(ctx, "drive_root", None),
    ) if isinstance(root, (str, pathlib.Path)) and str(root)))


def _historical_state(ctx, roots, task_id):
    """Restore only this task's recorded anchors; never look up its room or predecessor."""
    from ouroboros.task_results import load_task_result

    state = getattr(ctx, "_historical_author_inputs", None)
    if isinstance(state, dict) and state.get("task_id") == task_id:
        return state
    for root in roots:
        try:
            row = load_task_result(root, task_id, strict=True) or {}
        except (OSError, ValueError, StoreError):
            return {"version": 1, "task_id": task_id, "status": "unavailable",
                    "coverage": _HISTORICAL_COVERAGE, "anchors": [], "reason": "record_unavailable"}
        saved = (row.get("review_evidence") or {}).get(_HISTORICAL_INPUTS)
        if isinstance(saved, dict):
            return copy.deepcopy(saved)
    return {"version": 1, "task_id": task_id, "status": "unavailable",
            "coverage": _HISTORICAL_COVERAGE, "anchors": [], "reason": "no_usable_input_captured"}


# The carriers a handoff reads as background rather than as words addressed to this work
# (``owner_words._live_words``): the bound Project room's rows, the Project's retained origin rows
# and the rows the marks in force target. A row that went to another work is background here too.
_BACKGROUND_CARRIERS = frozenset({"room", "origin", "marked"})


def owner_row_standing(row) -> str:
    """``"context"`` for a row the starting words held as background, ``"tree"`` for words addressed to this work.

    The carrier is the producer's own label (``owner_words``): ``room``, ``origin`` and ``marked``
    are the rows a handoff reads as background, and ``went to …`` one that went to another work;
    anything else stands for words addressed to this work. The birth pin's ``helper_owner_rows``
    carries this standing and ``owner_relay.inject_carried`` reads it, so a background row that
    arrives addressed is told so rather than shown its words again.
    """
    carrier = str(row.get("carrier") or "")
    return "context" if carrier in _BACKGROUND_CARRIERS or carrier.startswith("went to ") else "tree"


def helper_owner_rows_in_system(ctx, messages, system=None, notice=None, parts=None) -> dict[str, str]:
    """Exact row identities in the helper's rendered owner-word fragment, at its system slot.

    The memory renderer puts these words first in the room; the system composer
    puts the room immediately after its captured dynamic head. The accepted send
    holds that system text in the layout its own lane produced: the leading system
    row's blocks, the one string a string-system lane folded them into, a native
    request's top-level ``system`` blocks (either list put back together where the send's own record
    ``parts`` says it cut one, ``llm_messages.whole_system_blocks``), the OpenAI-family split of that row, or a
    local server's one system row with its notice (Gemini on OpenRouter: behind the host's closing turn), where the
    send's insertion fact ``notice`` (``llm_messages.project_local_system_prefix``, kept on its manifest) put it.
    Only the composed text at that layout's own position attests the placement; a
    printout of a stamp does not, and any other layout attests nothing.
    """
    from ouroboros.chat_chain import _FULL_DIGEST
    from ouroboros.context_compaction import WIRE_TEXT_TYPES
    from ouroboros.llm_messages import whole_system_blocks
    from ouroboros.owner_words import REPLY_TARGET, SCHEDULE_TEXT
    from ouroboros.section_floor import render_sections, section_views

    def last_text(blocks):
        """The last text block's own text of a block list, or None for any other shape."""
        item = blocks[-1] if isinstance(blocks, list) and blocks else None
        return item.get("text") if isinstance(item, dict) and item.get("type") in WIRE_TEXT_TYPES else None

    def block_texts(content):
        """One row's content as text: the one string a lane folded, or its declared text blocks."""
        if isinstance(content, str):
            return [content]
        if not isinstance(content, list):
            return []
        return [block["text"] for block in content if isinstance(block, dict)
                and block.get("type") in WIRE_TEXT_TYPES and isinstance(block.get("text"), str)]

    def folded_matches(folded, composed):
        """Whether a string system row is this lane's own fold of the composed text blocks.

        The joins are the built-in lane's (``llm_local``: a blank line between blocks), native
        Ollama's (``llm_ollama_wire._content_rows``: one newline) and the no-separator fold of a
        lane that flattens block lists into text. A lane that reorders, trims or adds to the
        blocks matches none, and ordinary delivery stays.
        """
        texts = block_texts(composed)
        return bool(texts) and folded in {"\n\n".join(texts), "\n".join(texts), "".join(texts)}

    def split_matches(composed, rows):
        """Whether the sealed rows open with a lane's split of the composed message.

        The comparison is the lane's own declared projection of the same message
        (``llm_messages.split_leading_system_prefix``): its leading system items and the one
        notice row it puts before the task, at their own positions, with the same roles and
        text, in each form a sender takes: resident memory cut at its shared head (an item-end
        cache) or whole (``keep_marked``, a route whose marks are breakpoints), and the notice as
        the last system item (Claude Code's split start). The ``after_task`` placement is another
        shape, and keeps the ordinary delivery.
        """
        from ouroboros.llm_messages import split_leading_system_prefix

        for placement, marked in (("before_task", False), ("before_task", True), ("in_system", False)):
            sent, moved = split_leading_system_prefix([composed, {"role": "user", "content": ""}],
                                                      placement=placement, keep_marked=marked)
            own = sent[:-1]  # without the task made up for the projection
            if moved and len(rows) >= len(own) and all(
                    isinstance(row, dict) and row.get("role") == mine["role"]
                    and block_texts(row.get("content")) == block_texts(mine["content"]) for row, mine in zip(rows, own)):
                return True
        return False

    def local_matches(composed, rows):
        """Whether the sealed rows open with the local projection of the composed message its insertion
        fact ``notice`` names (``llm_messages.project_local_system_prefix``): its one system row, as blocks
        or one lane's fold of them, then the user row the fact names, opened by the same notice under the
        same end line, whose first end line closes the body the composed message restores, before the
        task's own words or alone as the fact says. The rows between them, if any, are exactly the host's closing
        turn (``llm_messages.close_declared_system_prefix``). Without the fact, ordinary delivery stays."""
        from ouroboros.llm_messages import PREFIX_CLOSING_TURN, local_notice_body, project_local_system_prefix

        if "pieces" in (notice or {}):
            return paged_matches(composed, rows)
        at = (notice or {}).get("message")
        if (at not in (1, 1 + len(PREFIX_CLOSING_TURN)) or len(rows) <= at
                or not all(isinstance(row, dict) for row in rows[:at + 1])
                or [(row.get("role"), block_texts(row.get("content"))) for row in rows[1:at]]
                != [(turn["role"], [turn["content"]]) for turn in PREFIX_CLOSING_TURN[:at - 1]]):
            return False
        system, opened = rows[0], rows[at]
        texts = block_texts(opened.get("content"))
        bounds = local_notice_body(texts[0], notice) if texts else None
        sent, moved, placed = project_local_system_prefix([composed], end=notice["end"]) if bounds else ([], 0, None)
        if not moved or placed["chars"] != notice["chars"] or not texts[0].startswith(sent[1]["content"]):
            return False
        content, kept, after = system.get("content"), sent[0]["content"], texts[0][notice["chars"]:]
        same = folded_matches(content, kept) if isinstance(content, str) else block_texts(content) == block_texts(kept)
        return (same and system.get("role") == "system" and opened.get("role") == "user"
                and texts[0].find("\n" + notice["end"], bounds[0] - 1) == bounds[1]  # a reader's end is the host's
                and (after == "" if notice.get("part") == "alone" else after.startswith("\n\n")))

    def paged_matches(composed, rows):
        """Whether the sealed rows open with the paged projection of the composed message (``local_request_pages``)
        its insertion fact ``notice`` names: the same system row, each page's message as the fact places it, and the
        turn's message opening with the same notice under the same end line before the person's words."""
        from ouroboros.llm_messages import project_local_system_prefix

        last = notice.get("message")
        if type(last) is not int or len(rows) <= last or not all(isinstance(row, dict) for row in rows[:last + 1]):
            return False
        sent, moved, placed = project_local_system_prefix([composed, {"role": "user", "content": ""}],
                                                          end=notice["end"], layered=True)
        if not moved or not placed or placed.get("pieces") != notice["pieces"] or len(sent) != last + 1:
            return False
        content, kept = rows[0].get("content"), sent[0]["content"]
        same = folded_matches(content, kept) if isinstance(content, str) else block_texts(content) == block_texts(kept)
        texts = [block_texts(row.get("content"))[:1] for row in rows[1:last + 1]]
        return (same and rows[0].get("role") == "system" and all(len(text) == 1 for text in texts)
                and all(row.get("role") == "user" for row in rows[1:last + 1])
                and [text[0] for text in texts[:-1]] == [row["content"] for row in sent[1:last]]
                and texts[-1][0].startswith(sent[last]["content"]))

    plan = getattr(ctx, "context_fit_plan", None)
    core = getattr(plan, "core", None)
    if getattr(core, "memory_view", None) is None or core.section_task_id != getattr(ctx, "task_id", None):
        return {}
    try:
        snapshot = core.memory_view
        if snapshot.spec.role not in ("child", "nanny") or not snapshot.owner_words or not snapshot.owner_words_sources.get("rows"):
            return {}
        projection = plan.projection(getattr(ctx, "active_context_mode", None) or plan.initial_mode)
        composed = projection.system_message()
        composed_tail = last_text(composed.get("content"))
        if not isinstance(composed_tail, str):
            return {}
        rows = messages if isinstance(messages, list) else []
        leading = rows[0] if rows and isinstance(rows[0], dict) and rows[0].get("role") == "system" else None
        if leading is not None:
            content = leading.get("content")
            if isinstance(content, str):  # a string-system lane folded the declared blocks into one string
                placed = folded_matches(content, composed.get("content")) or local_matches(composed, rows)
            else:
                placed = (last_text(whole_system_blocks(content, parts)) == composed_tail or split_matches(composed, rows)
                          or local_matches(composed, rows))
        else:  # a native lane carries the request's system text outside the message list
            placed = last_text(whole_system_blocks(system, parts)) == composed_tail
        if not placed:
            return {}
        head = render_sections(core.dynamic_head_sections, core.dynamic_head_text, section_views(
            core.dynamic_head_sections, projection.memory_facts.get("host_sections_addressed", ())))
        if not composed_tail.startswith(snapshot.owner_words, len(head) + 2 if head else 0):
            return {}
    except (AttributeError, KeyError, ValueError, TypeError):
        log.debug("Exact helper owner-word fragment unavailable", exc_info=True)
        return {}
    return {row["row_sha256"]: owner_row_standing(row)
            for row in snapshot.owner_words_sources["rows"]
            if isinstance(row, dict) and row.get("source") not in (None, REPLY_TARGET, SCHEDULE_TEXT)
            and isinstance(row.get("row_sha256"), str) and _FULL_DIGEST.fullmatch(row["row_sha256"])}


def _historical_anchor(ctx, observation, roots, task_id, *, birth=False):
    """One plain, redacted source, copied into the existing reader stores before publication. A physical input
    whose bytes cannot be located now is recorded as ``evidence_unavailable`` with its address, from which a reader
    gets the bytes later; the anchor itself never captures it again."""
    from ouroboros.artifacts import read_actor_source_bytes, store_actor_source_bytes
    from ouroboros.context_compaction import physical_message_rows
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.observability import read_blob_ref, read_call_manifest_ref, redact_projection
    from ouroboros.utils import truncate_within_limit

    state = getattr(ctx, "_historical_author_inputs", {}) or {}
    unpublished = None
    for anchor in state.get("anchors", []):
        if (anchor.get("observed_view_revision") == observation.get("revision")
                and anchor.get("physical_attempt_id") == observation.get("physical_attempt_id")):
            if anchor.get("source_ref"):
                return copy.deepcopy(anchor)  # Published bytes are checked, never reconstructed.
            unpublished = anchor  # Retry only this still-retained, never-published observation.
    payload = {"version": 1, "kind": "historical_author_input", "task_id": task_id,
               "task_attempt": observation.get("historical_task_attempt"),
               "observed_at": observation.get("historical_observed_at"),
               "selected_messages": observation["messages"],
               "selected_view_revision": observation.get("revision"),
               "presence_origin": observation.get("historical_presence_origin"),
               "coverage": _HISTORICAL_COVERAGE, "physical_source_status": "unavailable"}
    owner_rows = {}
    if observation.get("physical_source_status") == "observed_projection":
        unlocated = None
        for root in roots:
            try:
                ref = observation["physical_source_ref"]
                manifest = read_call_manifest_ref(root, ref, task_id=task_id)
                sealed = read_blob_ref(root, manifest["full_payload_ref"], task_id=task_id)
                physical = physical_message_rows(sealed)
                if physical is None:
                    continue
                payload.update(physical_messages=physical, physical_source_status="observed_projection",
                               physical_source_identity=ref,
                               physical_projection_seal=manifest.get("model_send_seal"),
                               physical_attempt_id=observation.get("physical_attempt_id"))
                attempt = observation.get("physical_attempt_id")
                if (birth and attempt and manifest.get("call_type") == "physical_llm_candidate"
                        and manifest.get("call_id") == attempt
                        and (manifest.get("model_send_seal") or {}).get("attempt_id") == attempt):
                    # A native lane keeps the system text outside the message list; the recorded source holds it.
                    native_system = sealed.get("system")
                    owner_rows = helper_owner_rows_in_system(
                        ctx, physical, native_system if isinstance(native_system, list) else None,
                        manifest.get("local_notice"), manifest.get("system_parts"))
                break
            except EvidenceUnavailable as exc:
                unlocated = exc
            except (OSError, ValueError, KeyError, TypeError):
                continue
        else:
            if unlocated is not None:  # observed, but where its bytes lie cannot be learned now: keep the address
                payload.update(physical_source_status="evidence_unavailable", physical_source_reason=unlocated.reason,
                               physical_source_identity=observation["physical_source_ref"],
                               physical_attempt_id=observation.get("physical_attempt_id"))
    redacted = redact_projection(payload)
    # Call identity differs even for the same selected view. It is provenance,
    # not a reason to duplicate identical first/latest input bodies.
    view = {key: redacted.value.get(key) for key in (
        "selected_messages", "physical_messages", "physical_source_status", "presence_origin")}
    if payload["physical_source_status"] == "evidence_unavailable":  # no bytes to compare yet: its address tells it
        view["physical_source_identity"] = redacted.value.get("physical_source_identity")
    view_sha = hashlib.sha256(recorded_json(view, sort_keys=True).encode()).hexdigest()
    if unpublished is not None and unpublished.get("view_sha256") != view_sha:
        return copy.deepcopy(unpublished)  # Its exact inputs are no longer available.
    for anchor in state.get("anchors", []):
        if anchor.get("view_sha256") == view_sha and anchor is not unpublished:
            return copy.deepcopy(anchor)
    raw = recorded_json({**redacted.value, "redaction": redacted.manifest()},
                     ensure_ascii=False, sort_keys=True, indent=2).encode()
    anchor = {"status": "unavailable", "view_sha256": view_sha,
              "observed_view_revision": observation.get("revision"),
              "physical_attempt_id": observation.get("physical_attempt_id"),
              "physical_source_status": payload["physical_source_status"],
              "preview_complete": False,
              "preview": truncate_within_limit(raw.decode(), limit=1200),
              "preview_scope": "Bounded source preview; omitted input requires the source reader."}
    try:
        if not roots:
            raise ValueError("source_store_unavailable")
        for root in roots:
            ref = store_actor_source_bytes(root, task_id, category="context_checkpoints",
                source_id="historical-author-input", data=raw, extension="json")
            read_actor_source_bytes(root, task_id, ref)
        anchor.update(status="captured", source_ref=ref)
        if owner_rows:
            anchor["helper_owner_rows"] = owner_rows
    except (OSError, ValueError) as exc:
        anchor["source_error"] = type(exc).__name__
    return anchor


def capture_historical_inputs(ctx) -> None:
    """Called only after the loop observed a usable response, before its tools.

    Pin first now; the existing observation holds latest until an evaluator or
    terminal package asks for it. Ordinary intermediate rounds write no second
    transcript corpus. Presence metadata is admission provenance, not exposure
    proof; included topic bodies come solely from the selected messages.
    """
    task_id = str(getattr(ctx, "task_id", "") or "")
    observation = getattr(ctx, "_last_context_observation", None)
    if not task_id or not isinstance(observation, dict):
        return
    roots = _historical_roots(ctx)
    state = _historical_state(ctx, roots, task_id)
    from ouroboros.utils import utc_now_iso

    observation["historical_task_attempt"] = getattr(ctx, "task_attempt", None)
    observation["historical_observed_at"] = utc_now_iso()
    metadata = getattr(ctx, "task_metadata", None)
    presence = metadata.get("presence") if isinstance(metadata, dict) else None
    if isinstance(presence, dict):
        observation["historical_presence_origin"] = copy.deepcopy({
            key: presence[key] for key in ("event", "observed_text", "instructions", "profile_fingerprint",
                                           "behavior_skill", "context_topics") if key in presence})
    if not state["anchors"]:
        # A cold attempt without an earlier pin must not rename today's input
        # as the original. Saved continuation observations restore their pin.
        resumed = int(getattr(ctx, "task_attempt", 0) or 0) > 1 or state.get("reason") == "record_unavailable"
        reason = "record_unavailable" if state.get("reason") == "record_unavailable" else "original_input_not_retained"
        first = ({"status": "unavailable", "reason": reason} if resumed
                 else _historical_anchor(ctx, observation, roots, task_id, birth=True))
        state["anchors"] = [{**first, "position": "first"}]
        state["status"] = first["status"]
        state.pop("reason", None)
    ctx._historical_author_inputs = state


def historical_inputs_exhibit(ctx, drive_root=None, task_id="") -> dict:
    """Project retained anchors, verifying bytes; no current room/profile fallback."""
    from ouroboros.artifacts import read_actor_source_bytes

    task_id = str(task_id or getattr(ctx, "task_id", "") or "")
    roots = _historical_roots(ctx, drive_root)
    state = _historical_state(ctx, roots, task_id) if task_id else {
        "version": 1, "status": "unavailable", "anchors": [], "coverage": _HISTORICAL_COVERAGE}
    observation = getattr(ctx, "_last_context_observation", None)
    if state["anchors"] and isinstance(observation, dict):
        latest = _historical_anchor(ctx, observation, roots, task_id)
        first = state["anchors"][0]
        if (not first.get("source_ref") and latest.get("source_ref")
                and latest.get("view_sha256") == first.get("view_sha256")):
            first = {**latest, "position": "first"}
        state["anchors"] = [first] if latest.get("view_sha256") == first.get("view_sha256") else [
            first, {**latest, "position": "latest"}]
        state["latest_matches_first"] = len(state["anchors"]) == 1
        state["latest_observation"] = {key: observation.get(key) for key in (
            "revision", "physical_attempt_id", "historical_task_attempt", "historical_observed_at")}
    result = copy.deepcopy(state)
    for anchor in result["anchors"]:
        if not anchor.get("source_ref"):
            continue
        for root in roots:
            try:
                read_actor_source_bytes(root, task_id, anchor["source_ref"])
                anchor["status"] = "captured"
                anchor.pop("source_error", None)
                break
            except (OSError, ValueError) as exc:
                anchor.update(status="unavailable", source_error=type(exc).__name__)
    result["status"] = ("captured" if result["anchors"] and
                        all(a["status"] == "captured" for a in result["anchors"]) else "unavailable")
    if ctx is not None:
        ctx._historical_author_inputs = copy.deepcopy(result)
    return result


def _explicit_self_body_docs_flag(task: Dict[str, Any]) -> Optional[bool]:
    """Explicit context_requires_self_body_docs from the task or its contract;
    None when neither declares it."""
    explicit = task.get("context_requires_self_body_docs")
    if explicit is not None:
        return normalize_bool(explicit)
    contract = task.get("task_contract") if isinstance(task.get("task_contract"), dict) else {}
    explicit = contract.get("context_requires_self_body_docs") if isinstance(contract, dict) else None
    if explicit is not None:
        return normalize_bool(explicit)
    return None


def development_required(task: Dict[str, Any]) -> bool:
    """This task's own direct requirement of the whole handbook in every mode (owner 1.11.2026).

    Only its contract's ``context_requires_development`` is true: ``start_task`` authors that key for the new
    task alone, and no descendant or follow-up inherits it. ``context_requires_self_body_docs`` is a subject marker
    (it selects whose DESIGN an author carries, ``context_layout.author_design_source``): it is not this requirement,
    and nothing else preloads the handbook (BIBLE P1).
    """
    contract = task.get("task_contract")
    return isinstance(contract, dict) and contract.get("context_requires_development") is True


def required_book_unavailable(core: Any) -> Dict[str, Any]:
    """The existing source-unavailable refusal when the capture could not read a handbook the task directly requires,
    else ``{}``, under its own typed cause (``required_reference_unavailable``, which Continue may continue; the other
    authority refusals keep theirs). No map or partial book stands in for it; without the requirement the gap stays a
    disclosed one in the view, as before."""
    if not core.development_required or core.development_md.strip():
        return {}
    path = BOOK_ENTRYPOINTS["development"]
    error = next((line for line in core.reference_book_errors if path in line), f"{path} could not be read.")
    return {"reason_code": "required_reference_unavailable", "source": {"kind": "reference_book", "path": path},
            "human_label": f"this task's directly required development handbook ({path})",
            "detail": (f"{error} The whole book is this task's own requirement; no map or partial book stands in. "
                       "Restore the source, then Continue with that requirement; changing it needs an explicit new task."),
            "recovery_choices": ["retry_after_source_recovery", "start_explicit_fresh_task"]}


_INPUT_PREFIX = ("[Exact task input source]\nThe complete original user input is stored as JSON at this source. "
                 "Read its full content through the given reader in ranges before substantive decisions. "
                 "This pointer is not a summary or a change to the task.\n")


def task_input_source(text: str) -> Optional[dict]:
    """The host's exact-input address, before any interruption notes appended by rescued_start."""
    if text.startswith(_INPUT_PREFIX):
        return json.loads(text[len(_INPUT_PREFIX):].partition("\n")[0])
    return None


def task_input_pointer(env: Any, task: Dict[str, Any], user_content_json: str, raw_opening: Any = None) -> Optional[str]:
    """The exact task input as a source pointer (user content JSON), or ``None`` when it cannot be retained.

    The original input stays exact in the captured core and the actor source store; only its Nano delivery
    changes. This is neither the external-assignment compiler nor a summary.
    """
    try:
        from ouroboros.artifacts import store_actor_source_bytes
        if raw_opening is not None:  # the request carries its reading form, the reader gets the original
            user_content_json = recorded_json(raw_opening, sort_keys=True)
        source = store_actor_source_bytes(env.drive_root, str(task["id"]), category="context_checkpoints",
            source_id="task_input", data=user_content_json.encode("utf-8"), extension="json")
    except (OSError, ValueError, KeyError):
        log.warning("Exact task input source could not be retained; preserving complete input", exc_info=True)
        return None
    return json.dumps(_INPUT_PREFIX + json.dumps(source, ensure_ascii=False, sort_keys=True), ensure_ascii=False)


# A start view's receipt fact (``rescued_start``): the serving instance's exact count that admitted it whole.
EXACT_VIEW_KEY = "exact_view_tokens"
# The fact of a view a refused send walked for its exact input pointer (``exact_input_delivery``): the pointer is the
# send's, never a rescue its start chose (Astra r13).
SENT_POINTER_KEY = "input_pointer_at_send"


def _send_pointer_start(plan: Any, facts: Any, last: bool) -> bool:
    """Whether a size-refused send may move this start's unread input behind its exact pointer: its view holds the
    exact receipt (``EXACT_VIEW_KEY``), before the memory passes; or, ``last`` and after them, it is an ordinary local
    owner-Nano start (never an own wake's, nor one whose task directly requires the handbook: ``rescued_start``),
    with no receipt (Astra r35) and with or without a count of its own (pr1q-r2); a pass may still fit it whole (r36a)."""
    return isinstance(facts, dict) and bool(facts.get(EXACT_VIEW_KEY) if not last else getattr(plan, "provider", "") == "local"
        and plan.preferred_mode == "nano" and plan.view_kind != "own_wake" and not plan.core.required_book_tokens())


def exact_input_delivery(drive_root: Any, task_id: str, plan: Any, mode: str, message: Dict[str, Any], last: bool) -> Any:
    """Owner-Nano's exact input pointer for a send its size refused (``project_start_input``), while
    ``message`` still carries the whole input of a start ``_send_pointer_start`` names. A receipt's count admitted the
    minimum view (``EXACT_VIEW_KEY``) and left out the round's own lines, so no view of the known window holds
    the whole input beside them (#1527). ``(the pointer as the first user content, the plan whose view the start walks
    for that pointer)``: the view the start-time rescue sends (``rescued_start``), the room the work leaves going back
    to memory (BIBLE P1: an outline only where the window needs the room), marked ``SENT_POINTER_KEY``; the plan as it
    is (the view its count admitted, r12) when even that walk is refused, or fails. ``None`` otherwise, or when the
    source cannot be retained (``task_input_pointer``)."""
    from dataclasses import replace

    from ouroboros.context_fit import MinimumViewUnfit, _request_tokens
    from ouroboros.section_floor import projection_fields

    projection = plan.projection(mode) if drive_root and hasattr(plan, "projection") else None
    facts = getattr(projection, "memory_facts", None)
    if (not _send_pointer_start(plan, facts, last) or projection.user_content_json is not None
            or message.get("content") != json.loads(plan.user_content_json)):
        return None
    pointer = task_input_pointer(SimpleNamespace(drive_root=drive_root), {"id": task_id}, plan.user_content_json,
                                 getattr(plan.core, "raw_opening", None))
    if pointer is None:
        return None
    try:
        contents, walked = start_view(plan, pointer)
    except Exception as error:  # a walk that failed ends no round (Opus r13, N1): the pointer goes out all the same
        if not isinstance(error, MinimumViewUnfit):
            log.warning("The send-time pointer's walk failed; the view its count admitted stays", exc_info=True)
        return json.loads(pointer), plan
    if walked != mode:
        return json.loads(pointer), plan
    system, facts, data = contents[walked]
    estimated = _request_tokens(system, pointer, supplementary_messages_json=plan.core.supplementary_messages_json,
                                room_data=data, provider=plan.provider, base_url=plan.route_base_url,
                                api_surface=getattr(plan, "route_api_surface", ""))
    view = replace(projection, system_content_json=json.dumps(system, ensure_ascii=False, sort_keys=True),
                   estimated_tokens=estimated, calibrated_tokens=int(estimated * projection.calibration_ratio),
                   user_content_json=pointer, room_data=data, **projection_fields(system, {**facts, SENT_POINTER_KEY: True}))
    return json.loads(pointer), replace(plan, **{f"{mode}_projection": view})


def start_view(plan: Any, user_content_json: str) -> Tuple[Any, str]:
    """``user_content_json`` walked as a fresh start of this plan's one captured frame by the start's own fitter
    (``context_fit._view_projections``): its core and books, the tool schemas in the shape the start priced (its
    density, tools and their observed price, ``context_measurement.counterfactual_start_shape``), window record, reply
    and working reserves, density and owner mode."""
    from ouroboros import context_fit as cf

    core, record = plan.core, plan.window_record
    return cf._view_projections(
        core, {form: cf._governance_blocks(None, core, mode=form) for form in ("max", "low")}, user_content_json,
        preferred=plan.preferred_mode, window_tokens=record.total_equivalent, known_window=record.usable is not None,
        output_reserve=plan.output_reserve_tokens, window_record=record, **cf.counterfactual_start_shape(plan),
        working_reserve_tokens=plan.working_reserve_tokens, provider=plan.provider,
        ordinary_start=cf.ordinary_text_start(core, getattr(plan, "view_kind", ""), getattr(plan, "start_nano_base", None)),
        nano_base=getattr(plan, "start_nano_base", None), reasoning_effort=getattr(plan, "start_reasoning_effort", ""),
        base_url=getattr(plan, "route_base_url", ""))


def unconsumed_input(messages: List[Dict[str, Any]], plan: Any, usage: Any, slot: Any) -> Optional[int]:
    """The first user input's index while no response consumed it, else ``None``: only then may the round boundary
    deliver it by a source (``loop_model_call._project_wake_input``, ``project_start_input``). A response consumed
    it when a reply read it (``transcript_prefix.note_prefix_answer``, an empty or output-limited one included), the
    work came back cold (``slot``), or an assistant row follows it beyond the start's own rows
    (``plan.core.supplementary_messages_json``, never a reply; a review history's applied capsules are host rows)."""
    from ouroboros.loop_round_limits import COLD_RETURN_ATTR
    from ouroboros.transcript_prefix import _answer

    index = next((i for i, message in enumerate(messages) if message.get("role") == "user"), None)
    if index is None:
        return None
    core = getattr(plan, "core", None)
    own = sum(row.get("role") == "assistant" for row in json.loads(getattr(core, "supplementary_messages_json", "[]")))
    replies = sum(isinstance(row, dict) and row.get("role") == "assistant" for row in messages[index + 1:])
    return None if _answer(usage)[0] or getattr(slot, COLD_RETURN_ATTR, False) or replies > own else index


def exact_start_unread(ctx: Any) -> bool:
    """Whether ``project_start_input`` may move this round's input: unread, whole, beside a view its start's local
    exact count admitted (its receipt, ``_send_pointer_start``). The caller refreshes the Runtime section first (r26)."""
    plan = ctx.context_fit_plan
    projection = plan.projection(ctx.active_context_mode) if hasattr(plan, "projection") else None
    if not _send_pointer_start(plan, getattr(projection, "memory_facts", None), last=False):
        return False  # no receipt (an own wake's start; an ordinary one moves its input last, if at all): no history walk
    index = unconsumed_input(ctx.messages, plan, ctx.accumulated_usage, ctx.tools._ctx)
    return (index is not None and projection.user_content_json is None
            and ctx.messages[index].get("content") == json.loads(plan.user_content_json))


def project_start_input(ctx: Any, last: bool = False) -> bool:
    """Owner-Nano's exact input pointer in place of the whole input a size refusal met, before a response consumed it,
    beside a view its start admitted or planned without the round's own lines (``_send_pointer_start``), with the view the
    start walks for that pointer (``exact_input_delivery``, #1527): delivered like a wake's source
    (``loop_model_call._project_wake_input``), then the passes, its reply following that view
    (``loop_model_call._recover_context_overflow``); or, ``last``, where this round's own size refusal would end it
    with nothing sent, for the loop's redial of the same round, its passes open again (``loop.run_llm_loop``). The
    round's call context ``ctx`` is changed in place."""
    from ouroboros import loop
    from ouroboros.loop_model_call import CONTEXT_REFUSAL_ROUND_KEY, _adopt_view_facts, _context_fit_round_id
    from ouroboros.transcript_prefix import rewrite_view
    from ouroboros.usage_accounting import invalidate_task_cache_splits

    if last and (ctx.accumulated_usage.get(CONTEXT_REFUSAL_ROUND_KEY) != ctx.round_idx  # as ``renew_after_refusal`` reads it
                 or ctx.accumulated_usage.get("_pending_transport_outcome")  # no new generation over an unknown outcome
                 or ctx.context_fit_plan is not ctx.tools._ctx.context_fit_plan):  # the round's own view still acts
        return False  # the last rescue serves only a round its own size refusal would end with nothing sent
    if (index := unconsumed_input(ctx.messages, ctx.context_fit_plan, ctx.accumulated_usage, ctx.tools._ctx)) is None:
        return False  # consumed history, never rewritten
    root = getattr(ctx, "drive_root", None) or getattr(ctx.tools._ctx, "drive_root", None)
    delivered = exact_input_delivery(root, getattr(ctx, "task_id", ""), getattr(ctx, "context_fit_plan", None),
                                     ctx.active_context_mode, ctx.messages[index], last)
    if delivered is None:
        return False
    content, plan = delivered
    ctx.messages[index] = {"role": "user", "content": content}
    if plan is not ctx.context_fit_plan:  # the view the start walks for the pointer: its system rows and room data
        ctx.messages[:] = plan.reproject_transcript(ctx.messages, ctx.active_context_mode)
        ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = plan
        _adopt_view_facts(ctx.tools._ctx, plan, ctx.active_context_mode)
        rewrite_view(ctx.tools._ctx, ctx.task_id, "input_pointer")  # its cached splits go with the old view
    else:
        invalidate_task_cache_splits(ctx.task_id)
    loop.seal_task_transcript(ctx.messages)
    ctx.tools._ctx.messages = ctx.messages
    loop._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs, {
        "checkpoint_kind": "task_input_by_source", "round": ctx.round_idx, "after_overflow": True})
    if last:  # the same round is dialled again (r38): each of its passes may run once more, on this new view
        done = loop._context_overflow_retries(ctx.tools._ctx)
        done.difference_update({key for key in done if key[0] == _context_fit_round_id(ctx)})
    return True


def _wake_forms(wake: Dict[str, Any], *, exact_start: Optional[str] = None) -> List[str]:
    """A wake's bound deliveries in rescue order (``consciousness_wake.bind_wake_observation``): the projection (my
    human's card answers, every interruption line (``consciousness_observation_views.INTERRUPTION_KINDS``: moved
    Project work and my human's Main turns) and the standing sections whole beside the exact pointer), an older wake's
    middle step when it bound one, then the bare pointer when bound apart (those lines kept, the sections counted).
    The choice among them is only ever their actual fit."""
    keys = ("projection_text", "owner_projection_text", "pointer_text")
    return [text for text in dict.fromkeys([*(wake.get(key) for key in keys), exact_start]) if text]


def wake_deliveries(wake: Dict[str, Any], full: Dict[str, Any], *, exact_start: Optional[str] = None) -> List[Dict[str, Any]]:
    """The round boundary's choices (``loop_model_call._project_wake_input``): this wake's bound forms as its first
    user message, in rescue order (owner-Nano's exact-input pointer last if it was bound at start), only when
    strictly smaller than ``full``."""
    size = len(json.dumps(full, ensure_ascii=False))
    forms = [{"role": "user", "content": text} for text in _wake_forms(wake, exact_start=exact_start)]
    return [form for form in forms if len(json.dumps(form, ensure_ascii=False)) < size]


def wake_input_checkpoint(wake: Dict[str, Any], content: Any, *, round_idx: int, after_overflow: bool) -> Dict[str, Any]:
    """The record of the wake delivery a request carried (``content``; ``None``: the whole observation): its
    ``form`` is ``whole``, ``projection`` (my human's card answers or the standing sections inline) or ``pointer``
    (the bare pointer: no card answer or standing row inline, only any interruption lines)."""
    forms = _wake_forms(wake)
    if content is None:
        form = "whole"
    elif content in forms[:-1]:  # any bound form before the last carries my human's words or standing facts inline
        form = "projection"
    else:  # the last bound form, or a projection with no card answer or standing row: the bare pointer
        form = "pointer"
    return {"checkpoint_kind": "wake_input_inline" if form == "whole" else "wake_input_by_source", "round": round_idx,
            "after_overflow": after_overflow, "form": form, "composition": wake.get("composition"),
            "source_sha256": (wake.get("source") or {}).get("sha256")}


def wake_projection_inputs(task: Dict[str, Any]) -> List[str]:
    """An own-clock wake's bound deliveries as user content JSON (``_wake_forms``), only while its complete source
    reads back exactly.

    ``consciousness_wake.bind_wake_observation`` stores the whole observation and renders these around its pointer;
    the round boundary delivers the same texts (``loop_model_call._project_wake_input``). A source its producer could
    not store, or one that no longer verifies, leaves none: the whole input stays the only delivery and a refused
    start names its frame.
    """
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.consciousness_authority import is_own_clock_wake
    from ouroboros.consciousness_wake import WAKE_OBSERVATION_KEY

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    wake = metadata.get(WAKE_OBSERVATION_KEY)
    if not is_own_clock_wake(metadata) or not isinstance(wake, dict) or not wake.get("projection_text"):
        return []
    source = wake.get("source")
    try:
        read_actor_source_bytes(source["canonical_root"], str(source["task_id"]), source)
    except (KeyError, TypeError, OSError, ValueError) as exc:
        log.warning("Wake %s observation source does not verify (%s: %s); its whole input stays the only delivery",
                    task.get("id"), type(exc).__name__, exc)
        return []
    return [json.dumps(str(text), ensure_ascii=False, sort_keys=True) for text in _wake_forms(wake)]


def wake_interruption_notes(task: Dict[str, Any]) -> List[str]:
    """What owner-Nano's exact input pointer adds for an own-clock wake whose observation names turns that ended
    technically (``INTERRUPTION_KINDS``, its composition's counts), larger first: those lines from the verified source,
    each kind under its heading, then their counts, read in the exact input that pointer names. ``[]`` for any other
    task."""
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.consciousness_authority import is_own_clock_wake
    from ouroboros.consciousness_observation_views import INTERRUPTION_KINDS
    from ouroboros.consciousness_wake import WAKE_OBSERVATION_KEY

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    wake = metadata.get(WAKE_OBSERVATION_KEY)
    composition = wake.get("composition") if isinstance(wake, dict) else None
    named = [(kind, f"{heading}, named by this wake's observation", start, count)
             for kind, heading, start in INTERRUPTION_KINDS
             if isinstance(composition, dict) and type(count := composition.get(kind)) is int and count > 0]
    if not is_own_clock_wake(metadata) or not named:
        return []
    notes = []
    try:
        source = wake["source"]
        data = read_actor_source_bytes(source["canonical_root"], str(source["task_id"]), source)
        # JSON lines: one record per LF (a value may hold any other line separator, e.g. U+2028).
        rows = [json.loads(line.decode("utf-8")) for line in data.split(b"\n") if line]
        found = [(head, [row["line"] for row in rows if row.get("kind") == kind], count) for kind, head, _, count in named]
        if all(len(lines) == count for _head, lines, count in found):
            notes.append("\n\n".join(f"{head}:\n" + "\n".join(lines) for head, lines, _count in found))
    except (KeyError, TypeError, AttributeError, OSError, ValueError):
        pass
    return [*notes, "\n".join(f"{head}: {count}, each a line starting \"{start}\" in the exact input above."
                              for _kind, head, start, count in named)]


def opening_owner_turn(env: Any, view: Any, task: Dict[str, Any]) -> bool:
    """Require a first physical row and no earlier history in its captured logical room, not the Main fallback."""
    from ouroboros import dialogue_store
    from ouroboros.owner_relay import owner_row_source
    from ouroboros.project_dialogue import owner_message_ref_is_valid

    origin = task.get("origin_message_ref") or (task.get("metadata") or {}).get("origin_message_ref")
    if not owner_message_ref_is_valid(origin) or origin["chat_id"] != task.get("chat_id") or origin["chat_id"] <= 0:
        return False
    room = view.room or {}
    facts = room.get("facts", {})
    if not view.active or view.frontier.get("status") != "exact" or (room.get("room_id") == str(origin["chat_id"]) and (
            not facts or facts.get("rows", 0) > 1 or any(facts.get(k) for k in ("gaps", "pages", "notes", "task_facts"))
            or any(room.get(k) for k in ("sealed_by", "origins", "origin_gaps", "project_words", "legacy", "told", "under_parts")))):
        return False
    root = task.get("budget_drive_root") or getattr(env, "budget_drive_root", None) or env.drive_root
    try:
        first = dialogue_store.first_room_row(root, origin["chat_id"], origin["client_message_id"])
    except (OSError, StoreError, ValueError):
        return False
    return bool(first and first.row.get("direction") == "in" and first.row.get("user_id") == 1
                and not any(first.row.get(key) for key in ("historical_import", "host_fact", "ui_control", "reply_to"))
                and owner_row_source(first.row)[0] == origin)


def fit_start_input(env, task, core, preferred, fit, *, local, probe_prices, accepted_prices):
    """Choose the original input or its rescue; only physical evidence may make an unpriced local offer yield."""
    from ouroboros.context_measurement import MinimumViewUnfit, exact_whole_start_count

    user_content_json, intact = core.user_content_json, None
    try:
        initial = fit(user_content_json)
        while probe_prices is not None and probe_prices.unpriced_overflow:
            forms, usable = local  # this probe exists only for a known window and the ordinary local wire shape
            contents, mode = initial
            addressed = {r["section_id"] for r in contents[mode][1].get("host_sections_addressed", ())}
            key = probe_prices.index_form(addressed)
            design = getattr(accepted_prices[0], "design", None) if accepted_prices else None
            offer = ({**contents, mode: design.outline}, mode) if design else initial
            if (key in probe_prices.refused_index_forms
                    or exact_whole_start_count(offer, forms, probe_prices.instance) <= usable):
                break
            intact, intact_price = (*initial, {}), accepted_prices[:]
            # A refused offer permits the next index step, not skipping the intermediate offer.
            probe_prices.refused_index_forms.add(key)
            probe_prices.unpriced_overflow = False
            initial = fit(user_content_json)
        return (*initial, {})
    except MinimumViewUnfit as unfit:
        result = rescued_start(env, task, user_content_json, unfit, preferred, fit, local=local,
                               intact=intact, instance=probe_prices.instance if intact else "", raw_opening=core.raw_opening)
        if result is intact:  # the selected offer gets its own price back if the minimum could not be counted
            accepted_prices[:] = intact_price
        return result


def adopt_start_view(ctx, refused):
    """Replace the unconsumed system view; this offer is the next refusal's baseline."""
    from dataclasses import replace

    from ouroboros.context_measurement import _request_tokens
    from ouroboros.loop_messages import _unsent_facts_row
    from ouroboros.loop_model_call import _adopt_view_facts
    from ouroboros.section_floor import projection_fields

    plan = ctx.context_fit_plan
    selected = plan.projection("nano")
    system, facts, data = refused.view
    size = _request_tokens(system, selected.user_content_json or plan.user_content_json,
                           supplementary_messages_json=plan.core.supplementary_messages_json, room_data=data,
                           provider=plan.provider, base_url=plan.route_base_url, api_surface=plan.route_api_surface)
    projection = replace(selected, system_content_json=json.dumps(system, ensure_ascii=False, sort_keys=True),
                         **projection_fields(system, facts), estimated_tokens=size,
                         calibrated_tokens=int(size * selected.calibration_ratio))
    plan = replace(plan, nano_projection=projection, start_index_forms=refused.price)
    if (index := _unsent_facts_row(ctx.messages, ctx.accumulated_usage, ctx.round_idx)) is not None:
        del ctx.messages[index]  # it described the unsent whole offer, not the newly selected view
    ctx.messages[0] = projection.system_message()
    ctx.refusal_view = ctx.active_context_mode, ctx.messages[0]
    ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = plan
    _adopt_view_facts(ctx.tools._ctx, plan, "nano")


def rescued_start(env: Any, task: Dict[str, Any], user_content_json: str, unfit: Any, preferred: str,
                  fit: Callable[..., Tuple[Any, str]], local: Any = None, *, intact=None,
                  instance: str = "", raw_opening: Any = None) -> Tuple[Any, str, Dict[str, str]]:
    """The start a physical refusal of the whole input leaves: ``(contents, mode, {mode: delivered input JSON})``.

    Physical rescue only (owner 2026-10-13, #1527): an exact source replaces the whole input only when no view of the
    known window holds it; a room-only shortfall, the directly required handbook, an unusable source or an unfit
    rescue names the start (7A). On a local route (``local``: the start's request forms and usable input) the owner-Nano
    minimum view the estimate refused is first counted once by the serving instance, drawn with its memory even where
    the estimate found the frame alone over the window (identity or the knowledge index dense beside a cold witness),
    and, when that exact count fits, sent with the whole input (owner 15.11, 28.11: the minimum Nano view is priced by
    an exact count on this computer); its receipt keeps the count (``EXACT_VIEW_KEY``), and a send its size then
    refuses delivers the exact input pointer before the passes (``exact_input_delivery``). An own-clock wake's start is
    never counted (owner 02.12: a wake keeps #4662's own deliveries): its bound deliveries come first, in every mode:
    its projection, then, after that too proves physically unfit, its bare pointer (``wake_projection_inputs``);
    owner-Nano's exact input pointer stays the last rescue (``task_input_pointer``), with a wake's interruption lines,
    else their count (``wake_interruption_notes``), where the window holds them, alone where it holds nothing more.
    All of it stands beside my human's messages by address; refused whole, it is tried once more beside their count
    (``memory_forms.last_forms``), the whole input first, each only where its refusal says that the count lets it
    through (``countable``); the refusal raised is the first round's.
    Each rescue walks the start again by design, a pass of its own (``context_timing.another_pass``).
    """
    from ouroboros.consciousness_authority import is_own_clock_wake
    from ouroboros.context_fit import MinimumViewUnfit
    from ouroboros.context_timing import another_pass

    def again(text: str, **options: Any) -> Tuple[Any, str]:
        with another_pass():  # a repeat by design, not work done again (``context_health`` names only the latter)
            return fit(text, **options)

    if not unfit.physical or unfit.required_book_tokens:
        raise unfit
    if local and preferred == "nano" and not is_own_clock_wake(task.get("metadata")):
        from ouroboros.context_fit import _request_rows
        from ouroboros.context_measurement import exact_view_count, exact_view_fits, messages_carry_native_images

        (forms, usable), walked = local, []
        supplementary = forms.core.supplementary_messages_json

        def view():  # the minimum view the estimate refused, as its send carries it: walked once a count can open
            contents, mode = again(user_content_json, refuse_by_estimate=False)
            walked.append((contents, mode))
            system, _facts, data = contents[mode]
            return _request_rows(system, user_content_json, supplementary, room_data=data)

        fits = False
        # Its images ride the input (a server counts their placeholders): such a view is never walked to be counted.
        if not messages_carry_native_images(_request_rows([], user_content_json, supplementary)):
            if intact is not None:
                minimum = exact_view_count(view, forms.schemas("nano"), forms, instance=instance)
                if not minimum:
                    return intact  # an unavailable count isn't physical pressure on the minimum
                fits = minimum <= usable
            else:
                fits = exact_view_fits(view, forms.schemas("nano"), usable, forms)
        if fits:
            (contents, mode), counted = walked[-1], forms.exact_view[1]
            system, facts, data = contents[mode]
            return {**contents, mode: (system, {**facts, EXACT_VIEW_KEY: counted}, data)}, mode, {}
    refused, savable = unfit, [(user_content_json, ())] if unfit.countable else []  # what the count would let through

    def shorter():  # each shorter input and the modes it is delivered to (None: every one), in rescue order
        nonlocal refused
        yield from ((wake, None) for wake in wake_projection_inputs(task))
        if preferred != "nano":
            return
        if refused is not unfit:
            log.info("Wake %s projections cannot fit the owner-Nano start either; the exact input pointer is the last "
                     "rescue", task.get("id"))
        refused = unfit  # it stands where no pointer can be retained
        if (pointer := task_input_pointer(env, task, user_content_json, raw_opening)) is not None:
            for note in wake_interruption_notes(task):
                yield json.dumps(json.loads(pointer) + "\n\n" + note, ensure_ascii=False), ("nano",)
            yield pointer, ("nano",)

    for by_count in (False, True):
        for text, modes in savable if by_count else shorter():
            try:
                contents, mode = again(text, **({"last_forms": True} if by_count else {}))
            except MinimumViewUnfit as exc:
                if not by_count:
                    refused = exc
                    savable += [(text, modes)] if exc.countable else []
                continue
            return contents, mode, dict.fromkeys(contents if modes is None else modes, text)
    raise refused


def nano_wake_start_pointer(message: Dict[str, Any], plan: Any, wake: Dict[str, Any], *, slot: Any = None) -> Optional[str]:
    """The Nano rescue installed at start, or its verified opening after a zero-dispatch Pause."""
    from ouroboros.loop_round_limits import COLD_RETURN_ATTR

    content = message.get("content")
    if not isinstance(content, str) or content in _wake_forms(wake):
        return None
    start = getattr(plan, "start", ())
    shown = getattr(getattr(plan, "nano_projection", None), "user_content_json", None)
    whole = getattr(plan, "user_content_json", None)
    if shown and shown != whole and start[:1] == ("nano",) and content == json.loads(shown):
        return content
    # A wider return may need no fresh override. Only rebind_restored_route sets this
    # mark to False. restore_wake verified the saved opening and its separate JSON.
    if getattr(slot, COLD_RETURN_ATTR, None) is not False or not isinstance(whole, str):
        return None
    opening = next((row for row in getattr(slot, "_owner_directives", ())
                    if isinstance(row, dict) and row.get("source") == "initial_text"), {})
    if opening.get("content") == content and (opening.get("wake_form") == "nano_pointer"
            or wake.get("safety_source_error") and opening.get("wake_source_sha256")):
        ref = task_input_source(content)
        if isinstance(ref, dict) and ref.get("sha256") == hashlib.sha256(whole.encode()).hexdigest():
            return content
    return None


def whole_wake_input(message: Dict[str, Any], plan: Any, wake: Dict[str, Any], *,
                     exact_start: Optional[str] = None) -> Dict[str, Any]:
    """The whole wake input the round boundary measures again (``loop_model_call._project_wake_input``).

    A first message that already holds one of this wake's deliveries (including a captured exact-input pointer)
    (``rescued_start``, or a restored transcript), is that message with its plan's captured whole input; any other
    first message is itself.
    """
    from ouroboros.context_fit import extract_plain_text_from_content

    whole, captured = copy.deepcopy(message), getattr(plan, "user_content_json", None)
    if isinstance(captured, str) and extract_plain_text_from_content(
            message.get("content")) in _wake_forms(wake, exact_start=exact_start):
        whole["content"] = json.loads(captured)
    return whole


def wake_start_checkpoint(task: Dict[str, Any], plan: Any) -> Optional[Dict[str, Any]]:
    """The round boundary's ``wake_input_by_source`` checkpoint for a start that delivered a bound projection or
    bare pointer, naming which (``wake_input_checkpoint``).

    ``round`` 0 is the start itself, before the first round; ``None`` when the start delivered any other input.
    """
    shown = plan.projection(plan.initial_mode).user_content_json
    if shown is None:  # the whole input, as an ordinary start delivers it
        return None
    from ouroboros.consciousness_wake import WAKE_OBSERVATION_KEY

    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    wake = metadata.get(WAKE_OBSERVATION_KEY)
    if not isinstance(wake, dict) or json.loads(shown) not in _wake_forms(wake):
        return None
    return wake_input_checkpoint(wake, json.loads(shown), round_idx=0, after_overflow=False)


def _validate_declared_input_task(task: Dict[str, Any]) -> None:
    """A selected request must not silently enter an unqualified task class."""
    meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    contract = task.get("task_contract") or meta.get("task_contract") or {}
    lineage = contract.get("lineage") if isinstance(contract.get("lineage"), dict) else {}
    role = task.get("delegation_role") or meta.get("delegation_role") or lineage.get("delegation_role")
    actor = task.get("configured_subagent") or meta.get("configured_subagent") or {}
    route = actor.get("route") if isinstance(actor, dict) else {}
    if (not task.get("id") or role != "subagent" or not isinstance(route, dict)
            or route.get("kind") not in {"api_model", "agent_session"}):
        raise ValueError("INPUT_SOURCE_SELECTION_UNSUPPORTED: declared inputs require a scheduled child "
                         "(API model or configured session)")


def _declared_omissions(task: Dict[str, Any], spec: Any) -> Any:
    """The one builder's view of a declared request: the role's (a child's or a nanny's) without the story, the
    parent's room page and its open conversation; my human's words ride it as a shared child's unless the task
    was scheduled before ``DECLARED_WORDS_FACT``; the marks in force and the knowledge outline ride it. Identity,
    WORLD, review history, skills and parent context are gated in the builder (``context._capture_context_core``).
    The receipt (``subagent_work_order.input_source_selection_receipt``) names each omission."""
    import dataclasses

    from ouroboros.subagent_work_order import declared_inputs_carry_owner_words  # D03->D07 is lazy-only

    return dataclasses.replace(spec, story=False, room_page=False, room_lanes=False, origin_words=False,
                               other_conversations=False, owner_words=declared_inputs_carry_owner_words(task))


def declared_receipt_section(task: Dict[str, Any], held_omitted: Any = (), *, governed: bool = True) -> str:
    """``## Input source selection``: the native request's receipt, the one builder's view named in it, and the notes
    whose heads, with the heads theirs link, a shared child of this situation would hold (``held_omitted``, the
    claiming topics; none named when none claim it). ``governed`` False: a governing text could not be loaded."""
    from ouroboros.subagent_work_order import input_source_selection_receipt  # D03->D07 is lazy-only

    receipt = input_source_selection_receipt(task, native=True)
    if held_omitted:  # outside the receipt the work order carries, whose fingerprint stays
        receipt["omitted_automatic"].append("the heads of the knowledge notes that claim this work's room, and of the "
                                            "notes their heads link, which a shared child holds: "
                                            + ", ".join(held_omitted))
    if not governed:
        receipt["omitted_automatic"].append("SYSTEM.md or BIBLE.md: it could not be loaded, as its place above says")
    return "## Input source selection\n\n" + json.dumps(receipt, ensure_ascii=False, sort_keys=True)
