"""Run bounded JSON steps against a caller-bound window using native AX receipts.

``read`` supplies exact-window op_tree results with include_web=True. ``act``
accepts (zero-based step index, session act options) and returns the native
facts, without the image. The caller owns window identity, native call budgets
and cancellation inside callbacks. A callback's outcome and a fresh AX
postcondition are separate evidence. A program never replays an action.
"""
from __future__ import annotations

import importlib.util
import json
import math
import time
from collections import Counter
from copy import deepcopy
from pathlib import Path

if __package__:
    from . import ax_semantics as _semantic
else:  # imported by path in the isolated MCP server
    _spec = importlib.util.spec_from_file_location("_unix_computer_use_ax_semantics", Path(__file__).with_name("ax_semantics.py"))
    _semantic = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_semantic)

AX_ACTIONS = _semantic.AX_ACTIONS
MODAL_TRACKING = {**_semantic.MODAL_TRACKING, "description": "press and show_menu only. allow: this one action may open a "
                  "native menu, which can take the keys a person types in any app until it closes."}

_MAX_STEPS = 24
_MAX_TEXT = _semantic.PROGRAM_TEXT_LIMIT
_MAX_WAIT_MS = 5000
_DEFAULT_WAIT_MS = 1500
_POLL_S = 0.1
_EARLY_PUMP_BACKOFF_S = 0.005
_MAX_TREE_NODES = 10000
_MAX_PANEL_NODES = 200
_MAX_PANEL_BYTES = 16000
_MODAL_ROLES = frozenset({"sheet", "dialog", "alert", "alertdialog", "systemdialog",
                          "applicationdialog", "applicationalert", "applicationalertdialog"})
_AX_TEXT = _semantic.TREE_TEXT_FIELDS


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
_EXPECT = {"description": "A unique exact predicate that must change after dispatch; select_item also accepts an already selected target.", "oneOf": [
    _object({"select": _SELECT, "state": {"enum": ["present", "absent", "selected"]}}, "select", "state"),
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
_TEXT_ACTION_OPTIONS = {**_ACTION_OPTIONS, "text": {**_VALUE_TEXT, "description": "Text to write. Empty clears."}}
_STEPS = {
    "match": _step("match", "Check one snapshot for a unique match and optionally branch.",
                   {"if_found": _TARGET, "if_missing": _TARGET}),
    "wait": _step("wait", "Poll until the exact selector matches one node.", {"timeout_ms": _TIMEOUT}),
    "read": _step("read", "Return the selected panel and its AX descendants.", {}),
    **{verb: _step(verb, f"Send one exact {_semantic.AX_ACTION_CODES[verb]}, then observe the required change.",
                   {**_ACTION_OPTIONS, **({"modal_tracking": MODAL_TRACKING} if verb in _semantic.MENU_ACTIONS else {})},
                   "expect") for verb in AX_ACTIONS if verb not in ("set_value", "select_item")},
    "set_value": _step("set_value", "Write one exact AXValue, then observe the required change.",
                       _TEXT_ACTION_OPTIONS, "expect", "text"),
    "select_item": _step("select_item", "Set AXSelected=true once on an exact row, cell or list item if needed, then read it back.",
                         {**_ACTION_OPTIONS, "expect": _object({"select": {**_SELECT, "description": "Same selector as the action."},
                                                                "state": {"const": "selected"}}, "select", "state")}, "expect"),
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
    if op in _semantic.MENU_ACTIONS:
        tracking = step.get("modal_tracking")
        if error := _semantic.tracking_error(op, tracking):
            raise _Halt("invalid_program", error=error)
        # What the step's own words name is refused before any step runs; ``act`` asks the element it finds.
        risk = _semantic.menu_risk(op, step["select"].get("role", "unnamed"), False)
        if refusal := _semantic.menu_refusal(risk, tracking):
            raise _Halt(**refusal)
    if "expect" in step:
        expect = step["expect"]
        state = expect.get("state") if isinstance(expect, dict) else None
        if state not in ("present", "absent", "value", "selected"):
            raise _Halt("invalid_program", error="expect.state must be present, absent, value or selected")
        _check_fields(expect, _EXPECT["oneOf"][int(state == "value")], "expect")
        _check_selector(expect["select"], "expect.select")
        if op == "select_item" and (state != "selected" or expect["select"] != step["select"]):
            raise _Halt("invalid_program", error="select_item requires expect.state=selected and the same expect.select")
        if state == "value":
            _check_text(expect["value"], "expect.value", required=False)


def _role(value):
    return _semantic.role_key(value)


def _matches(row, select):
    return _semantic.selector_match(select, row.get("role"), row.get("title"), row.get("description"),
                                    row.get("identifier"), row.get("unread", ()),
                                    title_len=row.get("title_len"), desc_len=row.get("description_len"))


def _validate_row(row):
    if not isinstance(row, dict) or type(row.get("id")) is not int:
        raise _Halt("invalid_tree", error="AX row lacks a numeric id")
    for field in ("role", "subrole", "identifier"):
        if row.get(field) is not None and not isinstance(row[field], str):
            raise _Halt("invalid_tree", error=f"AX {field} is not text", node_id=row["id"])
    if "selected" in row and type(row["selected"]) is not bool:
        raise _Halt("invalid_tree", error="AX selected is not boolean", node_id=row["id"])
    if "unread" in row and (not isinstance(row["unread"], dict) or any(
            attr not in _semantic.WALK_ATTRS or not isinstance(reason, str) or not reason
            for attr, reason in row["unread"].items())):
        raise _Halt("invalid_tree", error="AX attribute errors are malformed", node_id=row["id"])
    if "children_unread" in row:
        raise _Halt("incomplete_tree", node_id=row["id"], children_unread=row["children_unread"])
    for field in _AX_TEXT:
        size = row.get(field + "_len")
        value = row.get(field)
        if (field in row and not isinstance(value, str)) or (field + "_len" in row and
                (type(size) is not int or value is None or size <= len(value))):
            raise _Halt("invalid_tree", error=f"AX {field} or its length is malformed", node_id=row["id"])


class _Snapshot:
    def __init__(self, raw):
        if raw.get("ok") is not True:
            raise _Halt("read_failed", native={key: raw[key] for key in ("reason", "error", "truncated_by", "errors", "refusal")
                                              if key in raw})
        self.errors = raw.get("errors")
        if (raw.get("truncated") is not False or raw.get("truncated_by") != [] or not isinstance(self.errors, dict)
                or any(type(count) is not int or count < 1 for count in self.errors.values())
                or (raw.get("until_text") or {}).get("status") == "unknown"):
            raise _Halt("incomplete_tree", truncated=raw.get("truncated"), truncated_by=raw.get("truncated_by"),
                        errors=raw.get("errors"), visited=raw.get("visited"))
        rows = raw.get("nodes")
        if not isinstance(rows, list) or not rows or raw.get("visited") != len(rows):
            raise _Halt("invalid_tree", error="AX walk lacks a consistent, nonempty node list")
        if len(rows) > _MAX_TREE_NODES:
            raise _Halt("tree_limit", nodes=len(rows), limit=_MAX_TREE_NODES)
        self.nodes = {}
        self.modals = []
        self.modal_unknown = []
        self.binding = tuple(raw.get(key) for key in ("pid", "window_id", "root"))
        localized = Counter()
        # op_tree is breadth-first: a parent must already exist. This makes cycles and missing parents invalid.
        for index, row in enumerate(rows):
            _validate_row(row)
            parent = row.get("parent_id")
            if (row["id"] in self.nodes or (index == 0 and "parent_id" in row) or
                    (index != 0 and (type(parent) is not int or parent not in self.nodes))):
                raise _Halt("invalid_tree", error="duplicate id or missing earlier AX parent", node_id=row["id"])
            self.nodes[row["id"]] = row
            unread = row.get("unread", {})
            if unread:
                localized.update(f"{attr}:{reason}" for attr, reason in unread.items())
            if _role(row.get("role")) in _MODAL_ROLES or _role(row.get("subrole")) in _MODAL_ROLES:
                self.modals.append(row)
            elif "AXRole" in unread or "AXSubrole" in unread:
                self.modal_unknown.append(row["id"])
        if localized != self.errors:
            raise _Halt("incomplete_tree", errors=self.errors, error="AX errors could not be localized to readable nodes")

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
        if self.modals and (len(self.modals) != 1 or self.modals[0]["id"] not in allowed):
            raise _Halt("unexpected_modal", modal_count=len(self.modals),
                        modals=[{key: row[key] for key in ("id", "role", "subrole") if key in row}
                                for row in self.modals[:5]])
        if self.modal_unknown:
            raise _Halt("incomplete_tree", modal_unknown=self.modal_unknown[:5], errors=self.errors)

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
            row = {key: node[key] for key in ("id", "role", "subrole", "identifier", *_AX_TEXT, "enabled", "focused", "selected", "unread")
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


def _check_target(step, target):
    unread = target.get("unread", {})
    enabled = _semantic.enabled_refusal(target.get("enabled"), unread)
    if enabled == "element_unread":
        raise _Halt("unread_target_state", node_id=target["id"], field="enabled", unread=unread)
    if enabled:
        raise _Halt(enabled, select=step["select"])
    # A clipped value can still be compared with the walk's private evidence; an unread one cannot.
    if step["op"] == "set_value" and "AXValue" in unread:
        raise _Halt("unread_target_value", node_id=target["id"], field="value")
    if step["op"] == "select_item" and not _semantic.item_role(target.get("role")):
        raise _Halt("unsupported_selection_role", node_id=target["id"])


def _condition(snapshot, expect):
    row = snapshot.find(expect["select"])
    state = expect["state"]
    if state == "present":
        return row is not None, row
    if state == "absent":
        return row is None, row
    if row is None:
        return False, row
    if state == "selected":
        selected = _semantic.selection_state(row)
        if selected is None:
            raise _Halt("unread_postcondition", node_id=row["id"], field="selected")
        return selected, row
    value = _semantic.exact_text(row.get("value"), row.get("value_len"), expect["value"],
                                 unread="AXValue" in row.get("unread", ()))
    if value is None or "value" not in row:
        raise _Halt("unread_postcondition", node_id=row["id"], field="value")
    return value, row


def _action_context(step, snapshot, *, missing="no_match"):
    modal = snapshot.find(step["modal"]) if "modal" in step else None
    snapshot.check_modal(_node_id(modal))
    target = snapshot.find(step["select"])
    if target is None:
        raise _Halt(missing, select=step["select"])
    if "modal" in step and (modal not in snapshot.modals or not snapshot.contains(modal, target)):
        raise _Halt("modal_context_changed", select=step["modal"])
    _check_target(step, target)
    return target


def _text_digest(row, field, clipped):
    if field + '_len' not in row:
        return None
    digest = clipped.get((row['id'], field)) if clipped is not None else None
    if digest is None:
        raise _Halt('incomplete_tree', node_id=row['id'], field=field)
    return digest


def _record_role(row):
    return 'AX' + (row.get('role') or '')


def _record_labels(snapshot, records, clipped):
    """Group whole label evidence by its nearest enclosing record on the target path, in one BFS pass.

    A cell's own label also counts in its parent record; its descendants are attributed to the cell when the target
    is inside it. Other nested records own their own labels. Geometry is optional in an AX-only snapshot.
    """
    if not records:
        return ()
    labels, scopes = {node_id: Counter() for node_id in records}, {}
    for node_id, row in snapshot.nodes.items():
        role = _record_role(row)
        parent, owner = scopes.get(row.get('parent_id'), (None, None))
        if role in _semantic.RECORD_BOUNDARIES:
            owner = None
        if owner is not None and role in _semantic.RECORD_LABELS:
            if any(attr in row.get('unread', ()) for attr in ('AXTitle', 'AXDescription', 'AXValue')):
                raise _Halt('incomplete_tree', node_id=node_id)
            name = tuple((row.get(k), _text_digest(row, k, clipped)) for k in ('title', 'description', 'value'))
            if any(text is not None for text, _ in name):
                place = tuple(row.get(k) for k in ('x', 'y', 'w', 'h'))
                labels[owner][role, place, name] += 1
        if node_id in labels:
            owner = node_id
        if owner is not None and (scope := _semantic.record_scope(role, parent)):
            scopes[node_id] = (scope, owner)
    return tuple(labels.values())


def recheck(step, prior, current, *, evidence=None, prior_clipped=None):
    """Recheck the final native walk and identify an explicit value or selection predicate on the target."""
    def context(frame, clipped):
        snapshot = _Snapshot(frame)
        target = _action_context(step, snapshot, missing="element_changed")
        met, predicate_row = _condition(snapshot, step["expect"])
        if met:
            raise _Halt("postcondition_already_true")
        # The selectors may differ and still name the same element. A plain press ignores incidental AXValue
        # on the control but keeps the enclosing rows' evidence of which record holds it.
        state = step['expect']['state']
        target_predicate = state if predicate_row is target and state in ('value', 'selected') else None
        keep_value = _semantic.value_matters(step['op'], target.get('role')) or target_predicate == 'value'
        lineage, records = [], []
        while target:
            if _record_role(target) in _semantic.RECORD_ROLES:
                records.append(target['id'])
            omit = {"id", "parent_id", "focused", "selected", "unread"}
            ignore = {"AXSelected"}
            if not lineage and not keep_value:
                omit.update(("value", "value_len"))
                ignore.add("AXValue")
            shape = {k: v for k, v in target.items() if k not in omit}
            if unread := {k: v for k, v in target.get("unread", {}).items() if k not in ignore}:
                shape["unread"] = unread
            lineage.append((shape, tuple(_text_digest(target, key, clipped) for key in _AX_TEXT if key in shape)))
            target = snapshot.nodes.get(target.get("parent_id"))
        return snapshot.binding, lineage, _record_labels(snapshot, records, clipped), target_predicate

    if evidence is not None and isinstance(current, dict):
        evidence.update({k: current[k] for k in ("errors", "truncated_by", "refusal") if current.get(k)})
    try:
        was = context(prior, prior_clipped)
        latest = context(current, evidence.get('clipped_text') if evidence is not None else None)
        if was != latest:
            return 'element_changed'
        if evidence is not None:
            evidence['target_predicate'] = latest[-1]
        return ''
    except _Halt as stop:
        if evidence is not None and stop.details:
            evidence["detail"] = stop.details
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
        self.binding = None

    def guard(self):
        if self._call("cancelled", self.cancelled):
            raise _Halt("cancelled")
        now = time.monotonic()
        if now >= self.deadline:
            raise _Halt("deadline")
        return now

    def _call(self, name, callback, *args):
        try:
            return callback(*args)
        except Exception as exc:
            raise _Halt("callback_error", callback=name, error=f"{type(exc).__name__}: {exc}"[:1000]) from exc

    def _read(self, *, until=None, timeout_reason=None):
        now = self.guard()
        if until is not None and now >= until:
            raise _Halt(timeout_reason)
        self.raw = None
        self.reads += 1
        raw = self._call("read", self.read)
        if not isinstance(raw, dict):
            raise _Halt("invalid_tree", error="read must return native AX tree facts")
        if isinstance(raw.get("nodes"), list) and raw["nodes"]:
            self.raw = raw
        return raw

    def snapshot(self, receipt):
        raw = self._read()
        self.guard()
        return self._parsed(raw, receipt)

    def _parsed(self, raw, receipt):
        snapshot = _Snapshot(raw)
        if snapshot.errors:
            # Retain every original error code across polls; counts are the largest seen in a single snapshot.
            errors = receipt.setdefault("tree_errors", {})
            for name, count in snapshot.errors.items():
                errors[name] = max(count, errors.get(name, 0))
        if self.binding is None:
            self.binding = snapshot.binding
        elif self.binding != snapshot.binding:
            raise _Halt("wrong_window", binding=snapshot.binding)
        return snapshot

    def poll(self, step, check, reason, receipt):
        """The first answer of a read begun within the step's window, however late it came. ``check`` writes what it saw
        into the receipt before the guard: Stop and the program's deadline still halt before anything follows."""
        timeout_ms = step.get("timeout_ms", _DEFAULT_WAIT_MS)
        end = time.monotonic() + timeout_ms / 1000
        # Bound AX reads independently of how often CoreFoundation returns to service a source.
        for _ in range(2 + math.ceil(timeout_ms / (1000 * _POLL_S))):
            raw = self._read(until=end, timeout_reason=reason)
            try:
                answer = check(self._parsed(raw, receipt))
            except _Halt:
                self.guard()  # Stop or the program's deadline is the reason before what this read could not show
                raise
            now = self.guard()
            if answer:
                return answer
            if now >= end:
                raise _Halt(reason)
            wake = min(now + _POLL_S, end, self.deadline)
            while now < wake:
                self._call("pump", self.pump, wake - now)
                now = self.guard()
                if now < wake:  # early return, including a run loop with no sources: never spin
                    time.sleep(min(_EARLY_PUMP_BACKOFF_S, wake - now))
                    now = self.guard()
            if now >= end:
                raise _Halt(reason)
        raise _Halt("poll_limit", waiting_for=reason)

    def observe(self, index, step, receipt):
        def check(snapshot):
            row = snapshot.find(step["select"])
            snapshot.check_modal(_node_id(row))
            if row is not None:
                receipt.update(node_id=row["id"], matched=True)
            return row

        op = step["op"]
        if op == "wait":
            row = self.poll(step, check, "wait_timeout", receipt)
        else:
            snapshot = self.snapshot(receipt)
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
        snapshot = self.snapshot(receipt)
        _action_context(step, snapshot)
        post = {"expect": expect, "before": None, "after": None}
        receipt["postcondition"] = post
        before, _ = _condition(snapshot, expect)
        post["before"] = before
        if before:
            if step["op"] == "select_item":
                receipt["already_selected"] = True
                post["after"] = True
                return index + 1
            raise _Halt("postcondition_already_true")
        options = {"do": step["op"], "select": {**step["select"], "include_web": True}}
        options.update({key: step[key] for key in ("text", "modal_tracking") if key in step})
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
            stopped = native.get("stop_check")  # the host's Stop refused this effect: its own reason halts the program
            raise _Halt(stopped if isinstance(stopped, str) and stopped else native["reason"]
                        if native.get("reason") in ("cancelled", _semantic.MENU_REFUSED) else "action_refused")
        if native.get("action_outcome") == "failed":
            raise _Halt("action_failed")
        if step["op"] == "select_item" and native.get("verified") is not True:
            raise _Halt("selection_mismatch" if native.get("verified") is False else "selection_unread")
        if native.get('verified') is False:
            raise _Halt('value_mismatch')
        if not (native.get("ok") is True and native.get("dispatched") is True and
                native.get("action_outcome") == "completed"):
            raise _Halt("invalid_action_receipt")
        searched, errors = native.get("searched_whole_window"), native.get("errors")
        if (searched is False or native.get("truncated_by") or
                (errors and not (searched is True and native.get("selector_proven") is True))):
            raise _Halt("incomplete_action_search")
        self.guard()

        def check(current):
            after, row = _condition(current, expect)
            allowed = [None if expect["state"] == "absent" else _node_id(row)]
            if "modal" in step and current.modals:
                allowed.append(_node_id(current.find(step["modal"])))
            current.check_modal(*allowed)
            post["after"] = after
            return after

        self.poll(step, check, "postcondition_timeout", post)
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
            if step["op"] in AX_ACTIONS:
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
