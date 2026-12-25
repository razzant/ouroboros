"""Desktop AX verbs, menu rule, call outcomes, exact selectors and tree projections, without a native API or session."""
from __future__ import annotations

import json
import math
from hashlib import sha256
from typing import Any

AX_ACTION_CODES = {
    "press": "AXPress",
    "set_value": "AXValue",
    "confirm": "AXConfirm",
    "increment": "AXIncrement",
    "decrement": "AXDecrement",
    "show_menu": "AXShowMenu",
    "scroll_to_visible": "AXScrollToVisible",
    "select_item": "AXSelected",
}
AX_ACTIONS = tuple(AX_ACTION_CODES)
AX_ERR = {0: "ok", -25200: "Failure", -25201: "IllegalArgument", -25202: "InvalidUIElement", -25204: "CannotComplete",
          -25205: "AttributeUnsupported", -25206: "ActionUnsupported", -25207: "NotificationUnsupported",
          -25208: "NotImplemented", -25211: "APIDisabled", -25212: "NoValue", -25213: "ParameterizedAttributeUnsupported",
          -25214: "NotEnoughPrecision"}
AX_ABSENT = (-25212, -25205)  # NoValue / AttributeUnsupported: ordinary absence, not a failed read
AX_SETTLE_MS = 150  # after an action, before native readback; a watch budgets this separately from its extra wait
WALK_ATTRS = ("AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXValue", "AXPosition", "AXSize", "AXIdentifier",
              "AXURL", "AXEnabled", "AXFocused", "AXSelected")
WINDOW_TEXT_LIMIT = 2048  # public window_tree and the program's optional final view
PROGRAM_TEXT_LIMIT = 4096  # exact program operands, including both comparison reads and the context recheck
TREE_TEXT_FIELDS = ("title", "description", "value", "url")
RECORD_ROLES = frozenset(("AXRow", "AXOutlineRow", "AXListItem", "AXCell"))
RECORD_BOUNDARIES = RECORD_ROLES - {"AXCell"}
RECORD_LABELS = RECORD_ROLES | {"AXStaticText", "AXHeading"}
_RECORD_LAYOUT = frozenset(("AXGroup", "AXLayoutArea", "AXLayoutItem"))
SELECT_KEYS = ("window", "role", "label", "identifier", "nth", "text", "include_web")
# These roles get a numbered position, never a claim that they react to a click.
_MARKED = {"AXButton", "AXTextField", "AXTextArea", "AXLink", "AXCheckBox", "AXRadioButton", "AXPopUpButton",
           "AXComboBox", "AXMenuButton", "AXTab", "AXMenuItem", "AXRow", "AXCell", "AXStaticText", "AXImage"}
_TOGGLE_ROLES = {"checkbox", "radiobutton", "switch", "togglebutton", "disclosuretriangle"}
# An open native menu tracks in a loop of its own and can take the keys a person types, even in another application.
MENU_ACTIONS = ("press", "show_menu")  # the verbs that can open one
MENU_REFUSED = "modal_menu_tracking_refused"
MODAL_TRACKING = {"type": "string", "enum": ["never", "allow"], "default": "never"}
MENU_OPEN = "a native menu may be open and take the keys a person types until it closes"
_MENU_CONTROLS = {"popupbutton", "menubutton", "menubaritem"}
_MENU_RISKS = {
    "show_menu": "AXShowMenu opens a menu",
    "menu_control": "pressing this control opens a menu",
    "submenu": "pressing this menu item opens its submenu",
    "submenu_unread": "whether this menu item opens a submenu could not be read",
    "role_unread": "the element reports no role, so it is not proved to be an ordinary control",
}
_MENU_ITEM_CHILDREN = 64  # a longer list leaves a menu item unproved


def unknown_action(action: Any) -> str:
    return "" if isinstance(action, str) and action in AX_ACTION_CODES else f"do must be one of {', '.join(AX_ACTIONS)}, not {action!r}"


def ax_error(code: int) -> str:
    return AX_ERR.get(code, str(code))


def call_outcome(code: int) -> str:
    """What the status of a CALLED AX action or write says of its effect: ``completed`` on 0, else ``unknown``.

    An error is not read as a refusal: an AppKit view scrolled for AXScrollToVisible while the call answered
    AttributeUnsupported (live, one synthetic macOS guest run, December 2026; a menu action there took effect with the
    same answer, writes and other applications are unmeasured). For AXUIElementPerformAction, AXUIElement.h (macOS 26
    SDK) says that CannotComplete does not necessarily mean failure. Recheck live before a status gets a meaning of its
    own: read as a refusal it invites a second effect, read as unknown it costs a look. A call that was never made is
    refused by whoever withheld it.
    """
    return "completed" if code == 0 else "unknown"


def tracking_error(action: str, value: Any) -> str:
    """The problem of one call's ``modal_tracking``. None and the empty string (a voice model's unused field) mean
    never; no other spelling is read as either word."""
    if value is None or value == "":
        return ""
    if value not in ("never", "allow"):
        return f"modal_tracking must be 'never' or 'allow', not {value!r}"
    if value == "allow" and action not in MENU_ACTIONS:
        return f"modal_tracking='allow' belongs to {' and '.join(MENU_ACTIONS)} only: {action} opens no menu"
    return ""


def holds_menu(roles: Any) -> bool | None:
    """Whether a menu item's children, given by role, include a menu; None while one of them gave no role."""
    kinds = {role_key(role) for role in roles}
    return True if "menu" in kinds else None if "" in kinds else False


def submenu(ax: Any, item: Any, spent: Any = lambda _stage: None) -> bool | None:
    """``holds_menu`` of a menu item, read over any ``_AX``-shaped ``ax``; a failed or cut list of children is None.
    The list and each role are calls to the application: ``spent`` (None while the caller's call goes on) is asked before
    every one, and a child left unasked gave no role."""
    if spent("reading a menu item"):
        return None
    # A failed native count can report the returned range's length as the total. Read one past the limit.
    err, kids, total = ax.children(item, _MENU_ITEM_CHILDREN + 1)
    try:
        if err not in (0, *AX_ABSENT) or len(kids) > _MENU_ITEM_CHILDREN or (total or 0) > len(kids):
            return None
        return holds_menu(None if spent("reading a menu item") else ax.attr(kid, "AXRole")[0] for kid in kids)
    finally:
        for kid in kids:
            ax.CFRelease(kid)


def menu_risk(action: str, role: Any, opens_submenu: bool | None) -> str:
    """The known way this action can open a native menu, as a key of ``_MENU_RISKS``; '' when none is known.

    An advertised AXShowMenu does not make a press risky. A menu item proved to hold no submenu is terminal: its
    press runs the command and opens nothing. A missing role proves nothing, an ordinary control included.
    """
    if action == "show_menu":
        return "show_menu"
    kind = role_key(role)
    if action != "press" or (kind == "menuitem" and opens_submenu is False):
        return ""
    if kind == "menuitem":
        return "submenu" if opens_submenu else "submenu_unread"
    return "role_unread" if not kind else "menu_control" if kind in _MENU_CONTROLS else ""


def menu_refusal(risk: str, modal_tracking: Any) -> dict[str, str] | None:
    """Only this call's own ``allow`` admits a menu risk: neither an open menu nor a named modal stands in for it."""
    if not risk or modal_tracking == "allow":
        return None
    return {"reason": MENU_REFUSED, "menu_tracking": risk,
            "error": f"{_MENU_RISKS[risk]}; an open native menu can take the keys a person types, even in another application, "
                     "until it closes. Nothing was done. Press a MenuItem without a submenu directly if the window already "
                     "exposes it, or pass modal_tracking='allow' with this action when nobody is typing"}


def text_error(action: str, text_present: bool) -> str:
    if action == "set_value" and not text_present:
        return "set_value needs text as a string: pass an empty string to clear the field"
    if action != "set_value" and text_present:
        return f"text belongs to set_value only: {action} ignores it"
    return ""


def role_name(role: Any) -> Any:
    return role.removeprefix("AX") if isinstance(role, str) else role


def role_key(role: Any) -> str:
    return role_name(role).lower() if isinstance(role, str) else ""


def enabled_refusal(enabled: Any, unread) -> str:
    """Ordinary absence of AXEnabled permits action; a failed read or a confirmed disabled state does not."""
    if "AXEnabled" in unread:
        return "element_unread"
    return "element_disabled" if enabled is False else ""


def value_matters(action: str, role: Any) -> bool:
    """A plain press names a control, not its incidental value. A toggle's value is its state."""
    return action != "press" or role_key(role) in _TOGGLE_ROLES


def point_value_matters(role):
    return role in RECORD_LABELS or value_matters("press", role)


def record_scope(role, parent):
    """Which record/cell structure may carry sibling labels; a nested record owns its own labels."""
    if role == "AXCell" or (parent == "cell" and role not in RECORD_ROLES):
        return "cell"
    if role in RECORD_ROLES or (parent == "row" and role in _RECORD_LAYOUT):
        return "row"
    return None


def destination(value, unread):
    """A link destination's full string and distinct unread status; ordinary AX absence is a known None."""
    if value is not None and not isinstance(value, str):
        unread.setdefault("AXURL", "not_text")
    return value if "AXURL" not in unread else None


def bounds(pos: Any, size: Any) -> list[int] | None:
    """[x, y, w, h] from AX position/size tuples; None when either is missing or not a finite number."""
    if not (isinstance(pos, tuple) and isinstance(size, tuple)):
        return None
    try:
        values = [float(pos[0]), float(pos[1]), float(size[0]), float(size[1])]
    except (TypeError, ValueError, IndexError):
        return None
    if not all(math.isfinite(v) for v in values):
        return None
    return [int(v) for v in values]


def _clip(row: dict[str, Any], key: str, text: str, limit: int, clipped=None) -> None:
    """Project a text prefix, preserving the original length when projecting an already cut prefix."""
    row[key] = text[:limit]
    if len(text) > limit:
        row.setdefault(key + "_len", len(text))
        if clipped is not None:
            clipped[row["id"], key] = sha256(text.encode("utf-8", "surrogatepass")).digest()


def node_row(vals: list[Any], *, node_id: int, depth: int, parent_id: int | None, text_limit: int,
             clipped=None) -> dict[str, Any]:
    """Project WALK_ATTRS. Legacy label is at most 200 characters; exact text fields disclose cuts with _len.

    A cut omits [len(prefix), full length). An optional caller-owned map gets a digest of the full cut text for
    comparisons; neither the digest nor the full text is part of the row. Enabled appears only as false and focused
    only as true.
    """
    role, subrole, title, desc, value, pos, size, ident, url, enabled, focused, selected = (list(vals) + [None] * 12)[:12]
    node: dict[str, Any] = {"id": node_id, "depth": depth}
    if parent_id is not None:
        node["parent_id"] = parent_id
    node["role"] = role_name(role)
    if subrole:
        node["subrole"] = subrole
    if label := title or desc:
        node["label"] = str(label)[:min(text_limit, 200)]
    for key, text in (("title", title), ("description", desc)):
        if text:
            _clip(node, key, str(text), text_limit, clipped)
    if isinstance(ident, str) and ident:
        node["identifier"] = ident
    if isinstance(value, (str, float, bool)) and (value != "" or role in ("AXTextField", "AXTextArea", "AXComboBox")):
        _clip(node, "value", str(value), text_limit, clipped)
    if isinstance(url, str) and url:
        _clip(node, "url", url, text_limit, clipped)
    if rect := bounds(pos, size):
        node["x"], node["y"], node["w"], node["h"] = rect
    if enabled is False:
        node["enabled"] = False
    if focused is True:
        node["focused"] = True
    if type(selected) is bool:
        node["selected"] = selected
    return node


def marks_from(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Number positions of supported roles in global logical points; a position conveys no action authority."""
    marks = []
    for node in nodes:
        if "AX" + str(node.get("role")) in _MARKED and "x" in node and node.get("w", 0) > 0 and node.get("h", 0) > 0:
            marks.append({"id": len(marks) + 1, "role": node["role"], "title": node.get("label", ""),
                          "center_x": node["x"] + node["w"] // 2, "center_y": node["y"] + node["h"] // 2,
                          "x": node["x"], "y": node["y"], "w": node["w"], "h": node["h"]})
    return marks


def public_window_tree(tree: dict[str, Any]) -> dict[str, Any]:
    """Project a program's last comparison read as window_tree would, without changing that read or its cut facts."""
    nodes = []
    for source in tree["nodes"]:
        row = source
        if isinstance(source, dict):
            for key in TREE_TEXT_FIELDS:
                value = source.get(key)
                if isinstance(value, str) and len(value) > WINDOW_TEXT_LIMIT:
                    if row is source:
                        row = dict(source)
                    _clip(row, key, value, WINDOW_TEXT_LIMIT)
        nodes.append(row)
    view = {**tree, "nodes": nodes}
    if isinstance(tree.get("limits"), dict):
        view["limits"] = {**tree["limits"], "text_limit": WINDOW_TEXT_LIMIT}
    return view


def selection_state(row: dict[str, Any]) -> bool | None:
    selected = row.get("selected")
    return selected if type(selected) is bool and "AXSelected" not in row.get("unread", ()) else None


def item_role(role: Any) -> bool:
    return role_key(role) in {"row", "outlinerow", "cell", "listitem"}


def selection_refusal(row, settable):
    if not item_role(row.get("role")):
        return {"reason": "unsupported_selection_role", "error": "select_item needs an AX row, cell or list item"}
    state = selection_state(row)
    if state is None:
        return {"reason": "selection_unread", "error": "the element did not report a boolean AXSelected"}
    if state is True:
        return None  # a read-only no-op is possible without querying write access
    writable, err = settable()
    if err != 0 or writable is None:
        return {"reason": "selection_settable_unread", "error": f"the element did not answer whether AXSelected is writable ({err})"}
    if not writable:
        return {"reason": "selection_not_settable", "error": "the application does not allow writing this element's AXSelected"}
    return None


def selection_receipt(after, outcome):
    state = selection_state(after)
    if outcome != "completed":
        return {"verified": state}
    if state is True:
        return {"verified": True, "note": "the element reads back AXSelected=true"}
    reason = "selection_unread" if state is None else "selection_mismatch"
    observation = "could not be read back" if state is None else "reads back false"
    return {"ok": False, "verified": state, "reason": reason,
            "note": f"the application accepted the write but AXSelected {observation}; read the window before acting again"}


def exact_text(value: Any, full_len: int | None, want: str, *, unread: bool = False) -> bool | None:
    """A known comparison, or None when an unread attribute or cut suffix may change it."""
    if unread:
        return None
    if full_len is not None:
        return None if len(want) == full_len and want.startswith(value) else False
    return value == want


def selector_match(sel: dict[str, Any], role: Any, title: Any, desc: Any, ident: Any, unread=(), *,
                   title_len: int | None = None, desc_len: int | None = None) -> bool | None:
    """A known mismatch defeats any unread conjunct; either known label can prove the label disjunction."""
    unresolved = False
    if "role" in sel:
        if "AXRole" in unread:
            unresolved = True
        elif role_key(role) != role_key(sel["role"]):
            return False
    if "identifier" in sel:
        if "AXIdentifier" in unread:
            unresolved = True
        elif not isinstance(ident, str) or ident != sel["identifier"]:
            return False
    if "label" in sel:
        name = exact_text(title, title_len, sel["label"], unread="AXTitle" in unread)
        if name is not True:
            detail = exact_text(desc, desc_len, sel["label"], unread="AXDescription" in unread)
            if name is False and detail is False:
                return False
            if detail is not True:
                unresolved = True
    return None if unresolved else True


def window_want(window: Any) -> tuple[dict[str, Any], str]:
    """A window as ``apps`` prints it -> ({window_id} or {title}, error): digits are a window id, else an exact title."""
    if isinstance(window, bool) or not isinstance(window, (int, str)):
        return {}, f"window must be a window_id or an exact title, not {window!r}"
    text = str(window).strip()
    try:
        return ({"window_id": int(text)} if text.isdecimal() else {"title": str(window)}), ""
    except ValueError:
        return {}, "window_id is too long"


def parse_selector(raw: Any) -> tuple[dict[str, Any], str]:
    """Parse window identity, role, exact title/description, AXIdentifier, 1-based nth and explicit web scope.

    Marks and node ids only number a particular read. An optional text value belongs to ``set_value``.
    """
    if isinstance(raw, str):
        try:
            raw = json.loads(raw) if raw.strip() else {}
        except ValueError as exc:
            return {}, f"selector is not JSON: {exc}"
    if not isinstance(raw, dict):
        return {}, "selector must be a JSON object"
    unknown = sorted(str(k) for k in raw if k not in SELECT_KEYS)
    if unknown:
        return {}, f"selector: unknown field(s) {', '.join(unknown)}; allowed: {', '.join(SELECT_KEYS)}"
    sel: dict[str, Any] = {}
    for key in ("role", "label", "identifier"):
        value = raw.get(key)
        if value is None or value == "":
            continue
        if not isinstance(value, str) or not value.strip():
            return {}, f"selector.{key} must be a non-empty string, not {value!r}"
        sel[key] = value
    if not sel:
        return {}, ("selector is empty: name the element by role, label and/or identifier "
                    "(a mark or node id of an earlier read is not an identity)")
    nth = raw.get("nth")
    if nth is not None:
        if type(nth) is not int or nth < 1:
            return {}, f"selector.nth is 1-based (1 = the first match in walk order), not {nth!r}"
        sel["nth"] = nth
    window = raw.get("window")
    if window is not None and window != "":
        sel["window"], err = window_want(window)
        if err:
            return {}, "selector." + err
    text = raw.get("text")
    if text is not None:
        if not isinstance(text, str):
            return {}, f"text must be a string (an empty string clears the field), not {text!r}"
        if "\x00" in text:
            return {}, "text may not contain NUL"
        try:
            text.encode("utf-8")
        except UnicodeEncodeError:
            return {}, "text must contain valid Unicode characters"
        sel["text"] = text
    include_web = raw.get("include_web", False)
    if type(include_web) is not bool:
        return {}, f"selector.include_web must be a boolean, not {include_web!r}"
    sel["include_web"] = include_web
    return sel, ""


def choose(found: int, nth: int | None, complete: bool) -> str:
    """Even an explicit ordinal needs a complete walk: unseen subtrees may hide an earlier match."""
    if not complete:
        return "incomplete"
    if found < (nth or 1):
        return "none"
    return "ambiguous" if nth is None and found > 1 else "one"
