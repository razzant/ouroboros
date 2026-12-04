"""Child handoff evidence: a whole result is proposed at render and credited at an answered send.

Only digests and child identities ride the existing continuation's usage. The
prepared-request atom manifest is the exposure authority, not a staged tool
return or a wait's status poll. The separate join ledger owns disposition.
"""
from __future__ import annotations

import hashlib
import json
from collections import Counter

WHOLE_CHILD_CANDIDATE = "whole_child_candidate"
_WHOLE_BATCH = "whole_batch_children"
_STATE = "_child_handoff_exposure"
# A Finish reminder is a host row of its own from the moment it is inserted.
CHILD_HANDOFF_KIND = "child_handoff"


def _state(ctx, *, create=False):
    task_id = getattr(ctx, "task_id", None)
    usage = getattr(ctx, "_accumulated_usage", None)
    if not task_id or not isinstance(usage, dict):
        return {}
    state = usage.get(_STATE) or {}
    if state.get("reader") != task_id:
        if not create:
            return {}
        state = usage[_STATE] = {"reader": task_id, "candidates": {}, "shown": {}}
    return state


def _model_key(ctx, *, attempt_id=None):
    call = getattr(ctx, "_current_llm_call_meta", None) or {}
    if (call.get("usable_solve_response") is not True or not call.get("physical_attempt_id")
            or (attempt_id is not None and call["physical_attempt_id"] != attempt_id)):
        return ""
    provider = call.get("physical_provider") or call.get("provider")
    model = call.get("reported_model") or call.get("physical_model") or call.get("resolved_model")
    return json.dumps([provider, model], ensure_ascii=False) if provider and model else ""


def effective_child_id(data, requested_id):
    """Use the effective reader's structured retry path, never a name found in the answer."""
    physical = data.get("task_id")
    if not isinstance(physical, str) or not physical:
        return ""
    if requested_id == physical:
        return physical
    lineage = data.get("retry_lineage")
    cursor = requested_id
    for hop in lineage if isinstance(lineage, list) else ():
        if not isinstance(hop, dict) or hop.get("task_id") != cursor:
            return ""
        cursor = hop.get("retry_task_id")
        if cursor == physical:
            return physical
    return ""


def _has_settled_body(row: dict) -> bool:
    from ouroboros.task_status import SETTLED_STATUSES

    body = row.get("result")
    return isinstance(body, str) and bool(body) and str(row.get("status") or "").strip().lower() in SETTLED_STATUSES


def whole_child_id(data: dict, requested_id: str, reader: str, *, body: object) -> str:
    """Attest an unchanged, nonempty result from the reader's settled direct child."""
    if (reader and data.get("parent_task_id") == reader and data.get("delegation_role") == "subagent"
            and _has_settled_body(data) and body == data["result"]):
        return effective_child_id(data, requested_id)
    return ""


class ChildHandoff(str):
    """A reminder's string ABI, with the renderer's separate list of whole bodies."""

    def __new__(cls, text, complete_children=()):
        message = super().__new__(cls, text)
        message.complete_children = tuple(complete_children)
        return message


def whole_batch_meta(payload, complete_children):
    """Bind full rows with compact ordinals in the sorted task map, not hundreds of hashes in tool metadata."""
    ordinals = [index for index, tid in enumerate(sorted(payload.get("tasks") or {})) if tid in complete_children]
    return {_WHOLE_BATCH: ordinals} if ordinals else {}


def child_pairs_for_text(meta, text):
    """The single reader's pair, or the proved nested pairs of this exact batch producer's JSON."""
    if isinstance(pair := meta.get(WHOLE_CHILD_CANDIDATE), str) and pair:
        return (pair,)
    if not (ordinals := meta.get(_WHOLE_BATCH)):
        return ()
    try:
        tasks = json.loads(text)["tasks"]
        ids = sorted(tasks)
        pairs = []
        for i in ordinals:
            if type(i) is not int or not 0 <= i < len(ids):
                return ()
            tid = ids[i]
            row = tasks[tid]
            if not isinstance(row, dict):
                return ()
            compact = "view" not in row
            # The ordinal attests lineage. A compact row's task_id is already physical;
            # its key in the batch is the requested address, including when it is an alias.
            physical = row.get("task_id") if compact else row.get("effective_task_id", tid)
            digest = row.get("child_result_sha256")
            if (not isinstance(physical, str) or not physical or not isinstance(digest, str) or not digest
                    or row.get("result_unchanged") is True):
                continue
            if (compact and _has_settled_body(row)) or (
                    row.get("view") == "full" and row.get("task_id") == tid and row.get("handoff")):
                pairs.append(f"{physical}:{digest}")  # the producer marked this exact full body
            elif (row.get("view") == "answer" and row.get("task_id") == physical
                  and isinstance(row.get("answer"), str) and row["answer"]
                  and row.get("answer_sha256") == hashlib.sha256(row["answer"].encode("utf-8")).hexdigest()):
                # A short view proves its whole body only when the authored answer is
                # present and its own digest matches; a summary or an unchanged
                # reference carries neither.
                pairs.append(f"{physical}:{digest}")
        return tuple(pairs)
    except (KeyError, TypeError, ValueError, IndexError, RecursionError):
        return ()  # no exact producer carrier can be recovered here


def stage_whole_children(ctx, pairs, messages):
    """Observe the carrier as produced, without rewriting it or claiming delivery."""
    if not pairs or not (state := _state(ctx, create=True)):
        return
    from ouroboros.context_compaction import UNENCODABLE_SOURCE_ATOM, _source_atoms

    atoms = _source_atoms(messages)
    if atoms and UNENCODABLE_SOURCE_ATOM not in atoms:
        state["candidates"][" ".join(sorted(atoms.elements()))] = list(pairs)


def _current_batch_function(messages, call_id):
    """The exact function expression the model sent for ``call_id`` in the current assistant batch, or ``None``.

    The transcript keeps the model's own expression (a gateway call is the outer ``call_tool`` envelope), while
    execution sees the resolved inner tool; exposure evidence must be what the model actually sent, not a
    reconstruction from the executed inner name/arguments. Only the latest assistant batch is searched: it is
    the batch this result belongs to, and scanning older history would make every staged result pay for the
    whole transcript.
    """
    for row in reversed(messages or ()):
        if not isinstance(row, dict) or row.get("role") != "assistant":
            continue
        calls = row.get("tool_calls") or ([{"function": row["function_call"]}] if row.get("function_call") else [])
        for call in calls:
            if not isinstance(call, dict) or str(call.get("id") or "") != call_id:
                continue
            function = call.get("function") or call.get("custom") or {}
            if isinstance(function, dict):
                return {"name": str(function.get("name") or ""),
                        "arguments": function.get("arguments", function.get("input"))}
        return None
    return None


def stage_tool_result(ctx, executed, view, shown, messages=None):
    """Bind the complete typed producer output to the actual tool row, including delivery notes."""
    name, typed = executed["fn_name"], executed.get("tool_result")
    if (name not in {"get_task_result", "wait_task", "wait_tasks"} or executed["is_error"] or typed is None
            or view.get("result_partial") or view["result"] != typed.text):
        return
    producer = typed.producer_text if typed.producer_text is not None else typed.text
    if not (producer and producer in shown and (pairs := child_pairs_for_text(typed.meta, producer))):
        return
    call_id = str(executed["tool_call_id"])
    function = _current_batch_function(messages if messages is not None else getattr(ctx, "messages", ()), call_id)
    if function is None:
        return  # no proof of the expression the model actually sent: no exposure credit
    stage_whole_children(ctx, pairs, [
        {"role": "assistant", "tool_calls": [{"id": call_id, "function": function}]},
        {"role": "tool", "tool_call_id": call_id, "content": shown},
    ])


def observe_answered_request(ctx, atoms, *, attempt_id):
    """Promote only identities present in this usable response's own prepared candidate."""
    if (not attempt_id or not (state := _state(ctx)) or not state["candidates"]
            or not (key := _model_key(ctx, attempt_id=attempt_id))):
        return
    shown = set(state["shown"].get(key, ()))
    for fingerprint, pairs in state["candidates"].items():
        pairs = (pairs,) if isinstance(pairs, str) else pairs  # older same-id saved state
        if not shown.issuperset(pairs) and all(atoms.get(atom, 0) >= count
                                              for atom, count in Counter(fingerprint.split()).items()):
            shown.update(pairs)
    if shown:
        state["shown"][key] = sorted(shown)


def shown_child_readers(ctx) -> dict[str, str]:
    """A historical attribution stays true when the prepared reminder is sent to another model."""
    key = _model_key(ctx)
    if not (pairs := _state(ctx).get("shown", {}).get(key, ())):
        return {}
    provider, model = json.loads(key)
    return dict.fromkeys(pairs, f"{json.dumps(model, ensure_ascii=False)} via {json.dumps(provider)}")


def claim_changed_reminder(ctx, children) -> bool:
    """Offer a changed set once, independent of which bodies reached the answering model.

    This historical field limits Finish reminders across Resume. A clipped first
    reminder must not cause a loop, and does not add to the model's full-read evidence.
    """
    from ouroboros.tools.join_ledger import _child_result_sha256

    pairs = {f"{row.get('task_id') or row.get('id')}:{_child_result_sha256(row)}" for row in children}
    offered = set(getattr(ctx, "_subagent_handoff_shown", None) or ())
    if pairs.issubset(offered):
        return False
    ctx._subagent_handoff_shown = sorted(offered | pairs)
    return True
