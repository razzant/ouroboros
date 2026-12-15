"""Run bounded JSON steps against a caller-bound window using native AX receipts.

``read`` supplies exact-window op_tree results with include_web=True. ``act``
accepts (zero-based step index, session act options) and returns the native
facts, without the image. The caller owns window identity, native call budgets
and cancellation inside callbacks. A callback's outcome and a fresh AX
postcondition are separate evidence. A program never replays an action.
"""
from __future__ import annotations

import json
import math
import time
from copy import deepcopy

_MAX_STEPS = 24
_MAX_TEXT = 4096
_MAX_WAIT_MS = 5000
_DEFAULT_WAIT_MS = 1500
_POLL_S = 0.1
_MAX_TREE_NODES = 10000
_MAX_PANEL_NODES = 200
_MAX_PANEL_BYTES = 16000
_MODAL_ROLES = frozenset({"sheet", "dialog", "alert", "alertdialog", "systemdialog",
                          "applicationdialog", "applicationalert", "applicationalertdialog"})
_AX_TEXT = ("title", "description", "value", "url")


def _object(properties, *required):
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False}


_VALUE_TEXT = {"type": "string", "maxLength": _MAX_TEXT, "pattern": r"^[^\u0000]*$"}
_EXACT_TEXT = {**_VALUE_TEXT, "minLength": 1, "allOf": [{"pattern": r"\S"}]}
_SELECT = {
    **_object({"role": {**_EXACT_TEXT, "description": "AX role, with or without AX prefix."},
               "identifier": {**_EXACT_TEXT, "description": "Exact AXIdentifier."},
               "label": {**_EXACT_TEXT, "description": "Exact AXTitle or AXDescription."}}),
    "anyOf": [{"required": ["identifier"]}, {"required": ["label"]}],
}
_EXPECT = {"description": "A unique exact predicate that must change from false to true after dispatch.", "oneOf": [
    _object({"select": _SELECT, "state": {"enum": ["present", "absent"]}}, "select", "state"),
    _object({"select": _SELECT, "state": {"const": "value"},
             "value": {**_VALUE_TEXT, "description": "Exact reported AXValue."}},
            "select", "state", "value"),
]}
_TARGET = {"type": "integer", "minimum": 1, "maximum": _MAX_STEPS - 1,
           "description": "Zero-based index of a later step."}
_TIMEOUT = {"type": "integer", "minimum": 1, "maximum": _MAX_WAIT_MS, "default": _DEFAULT_WAIT_MS,
            "description": "Milliseconds to poll for fresh AX evidence."}


def _step(op, description, options, *required):
    return {"description": description,
            **_object({"op": {"const": op}, "select": _SELECT, **options}, "op", "select", *required)}


_ACTION_OPTIONS = {"expect": _EXPECT, "timeout_ms": _TIMEOUT,
                   "modal": {**_SELECT, "description": "Exact identity of an already open modal containing the target."}}
_STEPS = {
    "match": _step("match", "Check one snapshot for a unique match and optionally branch.",
                   {"if_found": _TARGET, "if_missing": _TARGET}),
    "wait": _step("wait", "Poll until the exact selector matches one node.", {"timeout_ms": _TIMEOUT}),
    "read": _step("read", "Return the selected panel and its AX descendants.", {}),
    "press": _step("press", "Send one exact AXPress, then observe the required change.", _ACTION_OPTIONS, "expect"),
    "set_value": _step("set_value", "Write one exact AXValue, then observe the required change.",
                       {**_ACTION_OPTIONS, "text": {**_VALUE_TEXT, "description": "Text to write. Empty clears."}},
                       "expect", "text"),
}
STEPS_SCHEMA = {"type": "array", "minItems": 1, "maxItems": _MAX_STEPS, "items": {"oneOf": list(_STEPS.values())}}


class _Halt(Exception):
    def __init__(self, reason, **details):
        self.reason = reason
        self.details = details


def _check_fields(obj, shape, name):
    if not isinstance(obj, dict) or obj.keys() - shape["properties"].keys() or set(shape["required"]) - obj.keys():
        raise _Halt("invalid_program", error=f"{name} has missing or unexpected fields")


def _check_text(value, name, *, required=True):
    if (not isinstance(value, str) or len(value) > _MAX_TEXT or "\x00" in value
            or (required and not value.strip())):
        raise _Halt("invalid_program", error=f"{name} needs {'nonblank ' if required else ''}text up to {_MAX_TEXT} characters")


def _check_selector(select, name):
    _check_fields(select, _SELECT, name)
    if "identifier" not in select and "label" not in select:
        raise _Halt("invalid_program", error=f"{name} needs an exact identifier or label")
    for key, value in select.items():
        _check_text(value, f"{name}.{key}")


def _validate_step(step, index, count):
    op = step.get("op") if isinstance(step, dict) else None
    if not isinstance(op, str) or op not in _STEPS:
        raise _Halt("invalid_program", error="unknown step operation")
    _check_fields(step, _STEPS[op], op)
    _check_selector(step["select"], "select")
    for field in ("if_found", "if_missing"):
        if field in step and (type(step[field]) is not int or not index < step[field] < count):
            raise _Halt("invalid_program", error=f"{field} must name a later step")
    timeout = step.get("timeout_ms", _DEFAULT_WAIT_MS)
    if type(timeout) is not int or not 1 <= timeout <= _MAX_WAIT_MS:
        raise _Halt("invalid_program", error=f"timeout_ms must be an integer from 1 to {_MAX_WAIT_MS}")
    if "modal" in step:
        _check_selector(step["modal"], "modal")
    if "text" in step:
        _check_text(step["text"], "text", required=False)
    if "expect" in step:
        expect = step["expect"]
        state = expect.get("state") if isinstance(expect, dict) else None
        if state not in ("present", "absent", "value"):
            raise _Halt("invalid_program", error="expect.state must be present, absent or value")
        _check_fields(expect, _EXPECT["oneOf"][int(state == "value")], "expect")
        _check_selector(expect["select"], "expect.select")
        if state == "value":
            _check_text(expect["value"], "expect.value", required=False)


def _role(value):
    # Native strips the case-sensitive AX prefix, then compares case-insensitively.
    return value.removeprefix("AX").lower() if isinstance(value, str) else ""


def _exact(row, key, want):
    """True/False for a proved equality/mismatch, None for a possibly equal cut."""
    value = row.get(key)
    if key + "_len" in row:
        if len(want) == row[key + "_len"] and want.startswith(value):
            return None
        return False
    return value == want


def _matches(row, select):
    if "role" in select and _role(row.get("role")) != _role(select["role"]):
        return False
    if "identifier" in select and row.get("identifier") != select["identifier"]:
        return False
    if "label" not in select:
        return True
    answers = [_exact(row, key, select["label"]) for key in ("title", "description")]
    if True in answers:
        return True
    return None if None in answers else False


def _validate_row(row):
    if not isinstance(row, dict) or type(row.get("id")) is not int:
        raise _Halt("invalid_tree", error="AX row lacks a numeric id")
    if row.get("role") is not None and not isinstance(row["role"], str):
        raise _Halt("invalid_tree", error="AX role is not text")
    if "children_unread" in row:
        raise _Halt("incomplete_tree", node_id=row["id"], children_unread=row["children_unread"])
    for field in _AX_TEXT:
        size = row.get(field + "_len")
        value = row.get(field)
        if (field in row and not isinstance(value, str)) or (field + "_len" in row and
                (type(size) is not int or value is None or size <= len(value))):
            raise _Halt("invalid_tree", error=f"AX {field} or its length is malformed", node_id=row["id"])


def _description_only(errors):
    return (isinstance(errors, dict) and errors.keys() == {"AXDescription:Failure"}
            and type(errors["AXDescription:Failure"]) is int and errors["AXDescription:Failure"] > 0)


def _by_identifier(select):
    return "identifier" in select and "label" not in select


def _allows_description_gap(step):
    if not _by_identifier(step["select"]):
        return False
    if step["op"] == "read":
        return True
    return (step["op"] == "set_value" and step["expect"]["state"] == "value"
            and _by_identifier(step["expect"]["select"])
            and ("modal" not in step or _by_identifier(step["modal"])))


class _Snapshot:
    def __init__(self, raw, step):
        if raw.get("ok") is not True:
            raise _Halt("read_failed", native={key: raw[key] for key in ("reason", "error", "truncated_by", "errors", "refusal")
                                              if key in raw})
        self.errors = raw.get("errors")
        if (raw.get("truncated") is not False or raw.get("truncated_by") != [] or
                (self.errors != {} and not (_description_only(self.errors) and _allows_description_gap(step)))):
            raise _Halt("incomplete_tree", truncated=raw.get("truncated"), truncated_by=raw.get("truncated_by"),
                        errors=raw.get("errors"), visited=raw.get("visited"))
        rows = raw.get("nodes")
        if not isinstance(rows, list) or not rows or raw.get("visited") != len(rows):
            raise _Halt("invalid_tree", error="AX walk lacks a consistent, nonempty node list")
        if len(rows) > _MAX_TREE_NODES:
            raise _Halt("tree_limit", nodes=len(rows), limit=_MAX_TREE_NODES)
        self.nodes = {}
        self.modals = []
        # op_tree is breadth-first: a parent must already exist. This makes cycles and missing parents invalid.
        for index, row in enumerate(rows):
            _validate_row(row)
            parent = row.get("parent_id")
            if (row["id"] in self.nodes or (index == 0 and "parent_id" in row) or
                    (index != 0 and (type(parent) is not int or parent not in self.nodes))):
                raise _Halt("invalid_tree", error="duplicate id or missing earlier AX parent", node_id=row["id"])
            self.nodes[row["id"]] = row
            if _role(row.get("role")) in _MODAL_ROLES or _role(row.get("subrole")) in _MODAL_ROLES:
                self.modals.append(row)

    def find(self, select):
        hits = []
        uncertain = 0
        for row in self.nodes.values():
            matched = _matches(row, select)
            if matched is True:
                hits.append(row)
            uncertain += matched is None
        if len(hits) > 1:
            raise _Halt("ambiguous", select=select, matches=len(hits), uncertain=uncertain)
        if uncertain:
            raise _Halt("incomplete_match", select=select, matches=len(hits), uncertain=uncertain)
        return hits[0] if hits else None

    def check_modal(self, *allowed):
        if not self.modals:
            return
        if len(self.modals) == 1 and self.modals[0]["id"] in allowed:
            return
        raise _Halt("unexpected_modal", modal_count=len(self.modals),
                    modals=[{key: row[key] for key in ("id", "role", "subrole") if key in row}
                            for row in self.modals[:5]])

    def contains(self, ancestor, node):
        while node is not None:
            if node["id"] == ancestor["id"]:
                return True
            node = self.nodes.get(node.get("parent_id"))
        return False

    def panel(self, root):
        members = set()
        rows = []
        remaining = _MAX_PANEL_BYTES - 2
        for node_id, node in self.nodes.items():
            if node_id != root["id"] and node.get("parent_id") not in members:
                continue
            if len(rows) == _MAX_PANEL_NODES:
                raise _Halt("panel_limit", limit=_MAX_PANEL_NODES, unit="nodes")
            cuts = [key for key in _AX_TEXT if key + "_len" in node]
            if cuts:
                raise _Halt("incomplete_panel", node_id=node_id, fields=cuts)
            row = {key: node[key] for key in ("id", "role", "subrole", "identifier", *_AX_TEXT, "enabled", "focused")
                   if key in node}
            if node_id != root["id"]:
                row["parent_id"] = node["parent_id"]
            if any(isinstance(value, str) and len(value) > remaining for value in row.values()):
                raise _Halt("panel_limit", limit=_MAX_PANEL_BYTES, unit="bytes")
            remaining -= len(json.dumps(row, separators=(",", ":"))) + bool(rows)
            if remaining < 0:
                raise _Halt("panel_limit", limit=_MAX_PANEL_BYTES, unit="bytes")
            members.add(node_id)
            rows.append(row)
        return rows


def _node_id(row):
    return row["id"] if row is not None else None


def _check_write_value(snapshot, target):
    if snapshot.errors and ("value" not in target or "value_len" in target):
        raise _Halt("unread_target_value", node_id=target["id"], field="value")


def _condition(snapshot, expect):
    row = snapshot.find(expect["select"])
    state = expect["state"]
    if state == "present":
        return row is not None, row
    if state == "absent":
        return row is None, row
    if snapshot.errors and (row is None or "value_len" in row):
        raise _Halt("unread_postcondition", node_id=_node_id(row), field="value")
    if row is None:
        return False, row
    value = _exact(row, "value", expect["value"])
    if value is None or "value" not in row:
        raise _Halt("unread_postcondition", node_id=row["id"], field="value")
    return value, row


def recheck(step, prior, current):
    """Recheck a program's semantic assumptions after the pointer moved, before AX revalidates its retained ref."""
    def context(frame):
        snapshot = _Snapshot(frame, step)
        target = snapshot.find(step['select'])
        modal = snapshot.find(step['modal']) if 'modal' in step else None
        snapshot.check_modal(_node_id(modal))
        if target is None or target.get('enabled') is False:
            raise _Halt('element_changed')
        if 'modal' in step and (modal not in snapshot.modals or not snapshot.contains(modal, target)):
            raise _Halt('modal_context_changed')
        _check_write_value(snapshot, target)
        if _condition(snapshot, step['expect'])[0]:
            raise _Halt('postcondition_already_true')
        lineage = []
        while target:
            lineage.append({k: v for k, v in target.items() if k not in ('id', 'parent_id')})
            target = snapshot.nodes.get(target.get('parent_id'))
        return lineage, snapshot.errors

    try:
        return '' if context(prior) == context(current) else 'element_changed'
    except _Halt as stop:
        return stop.reason


class _Run:
    def __init__(self, read, act, cancelled, deadline, pump):
        self.read = read
        self.act = act
        self.cancelled = cancelled
        self.deadline = deadline
        self.pump = pump
        self.raw = None
        self.reads = 0

    def guard(self):
        if self._call("cancelled", self.cancelled):
            raise _Halt("cancelled")
        if time.monotonic() >= self.deadline:
            raise _Halt("deadline")

    def _call(self, name, callback, *args):
        try:
            return callback(*args)
        except Exception as exc:
            raise _Halt("callback_error", callback=name, error=f"{type(exc).__name__}: {exc}"[:1000]) from exc

    def snapshot(self, step):
        self.guard()
        self.raw = None
        self.reads += 1
        raw = self._call("read", self.read)
        if not isinstance(raw, dict):
            raise _Halt("invalid_tree", error="read must return native AX tree facts")
        if isinstance(raw.get("nodes"), list) and raw["nodes"]:
            self.raw = raw
        self.guard()
        return _Snapshot(raw, step)

    def poll(self, step, check, reason):
        timeout_ms = step.get("timeout_ms", _DEFAULT_WAIT_MS)
        end = time.monotonic() + timeout_ms / 1000
        # The attempt cap also bounds a misbehaving pump that returns immediately.
        for _ in range(2 + math.ceil(timeout_ms / (1000 * _POLL_S))):
            answer = check(self.snapshot(step))
            self.guard()
            now = time.monotonic()
            if now >= self.deadline:
                raise _Halt("deadline")
            if answer and now <= end:
                return answer
            if now >= end:
                raise _Halt(reason)
            self._call("pump", self.pump, min(_POLL_S, end - now, self.deadline - now))
            self.guard()
            if time.monotonic() >= end:
                raise _Halt(reason)
        raise _Halt("poll_limit", waiting_for=reason)

    def observe(self, index, step, receipt):
        def check(snapshot):
            row = snapshot.find(step["select"])
            snapshot.check_modal(_node_id(row))
            return row

        op = step["op"]
        if op == "wait":
            row = self.poll(step, check, "wait_timeout")
        else:
            snapshot = self.snapshot(step)
            if snapshot.errors:
                receipt["tree_errors"] = snapshot.errors
            row = check(snapshot)
        receipt["node_id"] = _node_id(row)
        receipt["matched"] = row is not None
        if op == "match":
            branch = "if_found" if row is not None else "if_missing"
            if row is None and branch not in step:
                raise _Halt("no_match", select=step["select"])
            return step.get(branch, index + 1)
        if op == "read":
            if row is None:
                raise _Halt("no_match", select=step["select"])
            receipt["panel"] = snapshot.panel(row)
        return index + 1

    def action(self, index, step, receipt):
        expect = step["expect"]
        snapshot = self.snapshot(step)
        if snapshot.errors:
            receipt["tree_errors"] = snapshot.errors
        modal = snapshot.find(step["modal"]) if "modal" in step else None
        snapshot.check_modal(_node_id(modal))
        target = snapshot.find(step["select"])
        if target is None:
            raise _Halt("no_match", select=step["select"])
        if "modal" in step and (modal not in snapshot.modals or not snapshot.contains(modal, target)):
            raise _Halt("modal_context_changed", select=step["modal"])
        if target.get("enabled") is False:
            raise _Halt("element_disabled", select=step["select"])
        _check_write_value(snapshot, target)
        post = {"expect": expect, "before": None, "after": None}
        receipt["postcondition"] = post
        before, _ = _condition(snapshot, expect)
        post["before"] = before
        if before:
            raise _Halt("postcondition_already_true")
        options = {"do": step["op"], "select": {**step["select"], "include_web": True}}
        if "text" in step:
            options["text"] = step["text"]
        self.guard()
        self.raw = None  # The pre-action tree cannot describe the window after dispatch.
        receipt["native"] = {"dispatched": None, "action_outcome": "unknown"}
        native = self._call("act", self.act, index, options)
        if not isinstance(native, dict):
            raise _Halt("invalid_action_receipt")
        receipt["native"] = native
        if native.get("action_outcome") == "unknown":
            raise _Halt("action_unknown")
        if native.get("dispatched") is False:
            raise _Halt("cancelled" if native.get("reason") == "cancelled" else "action_refused")
        if native.get("action_outcome") == "failed":
            raise _Halt("action_failed")
        if native.get('verified') is False:
            raise _Halt('value_mismatch')
        if not (native.get("ok") is True and native.get("dispatched") is True and
                native.get("action_outcome") == "completed"):
            raise _Halt("invalid_action_receipt")
        searched, errors = native.get("searched_whole_window"), native.get("errors")
        description_only = (searched is True and _description_only(errors) and step["op"] == "set_value"
                            and _by_identifier(step["select"]))
        if searched is False or native.get("truncated_by") or (errors and not description_only):
            raise _Halt("incomplete_action_search")
        self.guard()

        def check(current):
            if current.errors:
                post["tree_errors"] = current.errors
            after, row = _condition(current, expect)
            allowed = [None if expect["state"] == "absent" else _node_id(row)]
            if "modal" in step and current.modals:
                allowed.append(_node_id(current.find(step["modal"])))
            current.check_modal(*allowed)
            if not after:
                post["after"] = False
            return after

        self.poll(step, check, "postcondition_timeout")
        post["after"] = True
        return index + 1


def run(steps, *, read, act, cancelled, deadline, pump) -> tuple[dict, dict | None]:
    """Return program facts and the final raw tree, which may be partial on halt.

    Receipts are in execution order. ``step`` and ``next_step`` are zero-based.
    ``reason`` is ``completed`` or the first halt reason. ``reads`` counts calls
    to the native reader. There is no final tree when the latest read produced
    none, or when dispatch was attempted without a subsequent read.
    """
    receipts = []
    facts = {"ok": False, "receipts": receipts, "reads": 0}
    try:
        if not isinstance(steps, list) or not 1 <= len(steps) <= _MAX_STEPS:
            raise _Halt("invalid_program", error=f"steps needs an array of 1 to {_MAX_STEPS} entries")
        for index, step in enumerate(steps):
            facts["step"] = index
            _validate_step(step, index, len(steps))
        facts.pop("step")
        if type(deadline) not in (int, float):
            raise _Halt("invalid_deadline", error="deadline must be a finite absolute monotonic time")
        try:
            deadline = float(deadline)
        except OverflowError:
            deadline = math.inf
        if not math.isfinite(deadline):
            raise _Halt("invalid_deadline", error="deadline must be a finite absolute monotonic time")
    except _Halt as stop:
        return {**facts, "reason": stop.reason, **stop.details}, None

    steps = deepcopy(steps)
    engine = _Run(read, act, cancelled, deadline, pump)
    index = 0
    while index < len(steps):
        step = steps[index]
        receipt = {"step": index, "op": step["op"], "select": step["select"], "ok": False}
        receipts.append(receipt)
        try:
            engine.guard()
            if step["op"] in ("press", "set_value"):
                index = engine.action(index, step, receipt)
            else:
                index = engine.observe(index, step, receipt)
            engine.guard()
        except _Halt as stop:
            receipt["reason"] = stop.reason
            if stop.details:
                receipt["detail"] = stop.details
            return {**facts, "reason": stop.reason, "step": receipt["step"], "reads": engine.reads}, engine.raw
        receipt.update(ok=True, next_step=index if index < len(steps) else None)
    return {**facts, "ok": True, "reason": "completed", "reads": engine.reads}, engine.raw
