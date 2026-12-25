"""Bind a pixel of a served window to a single Accessibility press.

The binding, target identity, permission and Stop are checked before dispatch.
A window session does not post hardware mouse events.
"""

from __future__ import annotations

import importlib.util
import math
import pathlib
import secrets
from typing import Any, Callable


def _sibling(file: str) -> Any:
    """A module beside this file, by its path (``-I`` keeps this folder off ``sys.path``)."""
    path = pathlib.Path(__file__).resolve().with_name(file)
    spec = importlib.util.spec_from_file_location("_unix_computer_use_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


stops = _sibling("window_stop.py")
mac_input = _sibling("mac_input.py")
semantics = _sibling("ax_semantics.py")
observations = _sibling("window_frame_evidence.py")
lifetime = _sibling("window_lifetime.py")

APPROACH_BUDGET_S = 2.0  # the pointer may use at most half of it before a click
AX_BUDGET_S = 1.5  # one point resolution: the whole descent, its reads and the identity re-read
FRESH_BUDGET_S = observations.STILL_AFTER_S + observations.STILL_S  # the stream's word, then one sample, after Stop
AX_MAX_NODES = 3000  # elements read while descending; the deadline usually cuts first
AX_MAX_DEPTH = 60
AX_MAX_CHILDREN = 2000  # one level's list; a longer or cut list leaves the point unresolved
ANCHOR_TRIES = 3  # a frame landing between the pixel proof and the commit voids the proof; the pair is retaken
PAIR_SURVEYS = 2  # a request reads the window again once when its picture changed while it was read
_RESURVEY = ("target_changed", "view_changed", "ax_window_changed")  # a contradicted observation
PRESS_ACTION = "AXPress"
POINT_ATTRS = ["AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXIdentifier", "AXPosition", "AXSize", "AXEnabled",
               "AXValue", "AXURL"]
_AX_ABSENT, ax_error = semantics.AX_ABSENT, semantics.ax_error

UNAVAILABLE = {
    "input_geometry_unavailable": "The held window’s process or live geometry could not be confirmed at begin.",
}
STALE = "The held window or its image changed. Observe it again before clicking."


ACCESSIBILITY_ERRORS = {
    "accessibility_untrusted": "This process is not trusted for Accessibility, so no element can be pressed.",
    "accessibility_unavailable": "The Accessibility permission check could not be read, so nothing was pressed.",
}


class AccessibilityUnavailable(Exception):
    """The session's exact-window accessor distinguishes a denied grant from an unread check."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _grant_reason(ax):
    try:
        trust = ax.AXIsProcessTrusted()
    except Exception:  # noqa: BLE001 - this read does not request a grant
        return "accessibility_unavailable"
    if type(trust) not in (int, bool) or trust not in (0, 1):
        return "accessibility_unavailable"
    return "" if trust else "accessibility_untrusted"


def _stop_error(reason: str) -> str:
    return stops.ERRORS.get(reason, "The host's Stop check refused this click, so nothing was sent.")


def pixel_rect(frame, bounds):
    """The SCK image content in encoded pixels, or None for an ambiguous mapping."""
    reported = frame["reported"]
    rect = reported.get("content_rect")
    factor = reported.get("scale_factor")
    scale = reported.get("content_scale")
    if rect is None or factor is None or scale is None or not all(
        math.isfinite(n) for n in (*rect, factor, scale)
    ) or not (factor > 0 and scale > 0):
        return None
    x, y, w, h = (v * factor for v in rect)
    # Attachment sizes can round at the output edge. Allow a pixel of rounding,
    # but never extend the admitted pixel domain outside the PNG.
    if not (x >= 0 and y >= 0 and w > 0 and h > 0
            and x + w <= frame["width"] + 1 and y + h <= frame["height"] + 1
            and abs(w - bounds[2] * factor * scale) <= 1
            and abs(h - bounds[3] * factor * scale) <= 1):
        return None
    return x, y, w, h


def _finite(value):
    """A finite float from an accessibility value, or None; a bool or an unanswered attribute is never a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        return float(value) if math.isfinite(value) else None
    except OverflowError:
        return None


def element_frame(position, size):
    """(x, y, w, h) in points, EXACTLY as the application reports it: a fractional or negative origin is kept, and a
    pair that is not two finite numbers each -- an AXError answer included -- is no frame at all."""
    if not (isinstance(position, tuple) and isinstance(size, tuple) and len(position) == 2 and len(size) == 2):
        return None
    values = [_finite(v) for v in (*position, *size)]
    if any(v is None for v in values) or values[2] < 0 or values[3] < 0:
        return None
    return tuple(values)


def contains(frame, point):
    """Whether the element's own frame covers the point, its right and bottom edges excluded."""
    x, y, w, h = frame
    return x <= point[0] < x + w and y <= point[1] < y + h


def _text(value):
    return value if isinstance(value, str) and value else None


def _element_facts(facts):
    return {"role": facts["role"], "subrole": facts["subrole"], "label": facts["label"],
            "identifier": facts["identifier"],
            "rect_pt": [round(v, 3) for v in facts["frame"]] if facts["frame"] else None,
            **({"label_chars": facts["label_chars"], "label_truncated": True} if facts["label_chars"] else {})}


def read_element(ax, elem):
    """One element's public attributes: (facts, unread). ``facts`` is None when the whole read failed; ``unread``
    names the attributes the application answered with an error of its own (plain absence is not one).

    ``frame`` is the element's place, EXACTLY as reported; ``frame_unreadable`` says the difference between an
    application that answered "no position at all" (it draws nothing to point at) and one that failed the
    question or answered something that is not two finite numbers (its place is unknown, so it cannot be ruled out
    of the point)."""
    err, values = ax.multi(elem, POINT_ATTRS)
    if err != 0:
        return None, {"element": ax_error(err)}
    if len(values) < len(POINT_ATTRS):
        return None, {"element": "short_answer"}
    clean, unread, absent = [], {}, set()
    for name, value in zip(POINT_ATTRS, values):
        if isinstance(value, tuple) and value and value[0] == "axerror":
            if value[1] in _AX_ABSENT:
                absent.add(name)
            else:
                unread[name] = ax_error(value[1])
            clean.append(None)
        else:
            clean.append(value)
    role, subrole, title, description, identifier, position, size, enabled, value, url = clean
    if enabled is not None and not isinstance(enabled, bool):
        unread["AXEnabled"] = "not_boolean"
    frame = element_frame(position, size)
    raw = tuple(_text(v) for v in (role, subrole, title, description, identifier))
    label = raw[2] or raw[3]
    if not semantics.point_value_matters(raw[0]):
        value = None
    elif value is not None and (type(value) not in (str, bool, int, float)
                                or (type(value) is float and not math.isfinite(value))):
        unread["AXValue"] = "not_scalar"
        value = None
    facts = {"role": raw[0], "subrole": raw[1], "label": label[:160] if label else None,
             "label_chars": len(label) if label and len(label) > 160 else 0,
             "identifier": raw[4], "enabled": enabled if isinstance(enabled, bool) else None,
             "frame": frame, "frame_unreadable": frame is None and not {"AXPosition", "AXSize"} <= absent,
             "raw": raw, "value": value, "url": semantics.destination(url, unread), "unread": unread}
    return facts, unread


def signature(facts):
    """Whole identity, geometry and action-relevant state. An ordinary button's incidental value may tick."""
    keep_value = semantics.point_value_matters(facts["role"])
    return (facts["raw"], facts["frame"], facts["enabled"], observations.value_key(facts["value"]), facts["url"],
            tuple(sorted((key, value) for key, value in facts["unread"].items() if keep_value or key != "AXValue")))


class Unresolved(Exception):
    """The point does not resolve to one element: (reason, error, facts). Nothing is pressed and nothing is retried."""

    def __init__(self, reason, error, *, issued_incomplete=False, **facts):
        super().__init__(error)
        self.reason, self.error, self.facts, self.issued_incomplete = reason, error, facts, issued_incomplete


def resolve_point(ax, window, point, *, deadline, cancelled, now, require_action=PRESS_ACTION,
                  max_nodes=AX_MAX_NODES, max_depth=AX_MAX_DEPTH, issued=None, modal_tracking=None):
    """The one element under ``point`` inside the held ``window`` -> a hit (its reference RETAINED for the caller).

    Public attributes only, and only inside this window: each level asks the current element for its own children
    (``AXChildren``) and descends into the single child whose own frame covers the point. Several children over the
    point, a child whose read failed, a child list the application did not answer or answered short, the node or
    depth bound, the deadline and cancellation all raise ``Unresolved``: this resolver never guesses which of two
    overlapping elements is on top, and never asks the system or the application to hit-test for it. So does a
    proved element whose press may open a native menu, without ``modal_tracking='allow'``.

    The window reference is borrowed (the session's accessor owns it); every child this descent reads is released
    exactly once, and the returned ``ref`` is the one reference the caller must release.
    """
    read, owned = 0, []  # the point and row walks share these per-resolution bounds and retains

    def budget(where):
        if cancelled():
            raise Unresolved("cancelled", "The call ended before the point was resolved.", at=where)
        if now() >= deadline:
            raise Unresolved("point_unresolved", "The application did not answer about this point in time; nothing "
                             "was pressed.", truncated_by="deadline", at=where, nodes_read=read)

    def look(elem, where):
        nonlocal read
        budget(where)
        read += 1
        facts, unread = read_element(ax, elem)
        if facts is None:
            raise Unresolved("point_unresolved", "An element needed to resolve this point could not be read.",
                             unread=unread, at=where)
        return facts

    def children(node, depth):
        budget("children")
        if node.children is not None:
            return node.children  # reuse the facts of this read when proving the containing row
        if depth > max_depth:
            raise Unresolved("point_unresolved", "The element tree under this point is deeper than this click "
                             "reads.", truncated_by="max_depth", depth=depth)
        err, refs, total = ax.children(node.ref, AX_MAX_CHILDREN + 1)
        owned.extend(refs)
        if err not in (0,) + _AX_ABSENT:
            raise Unresolved("point_unresolved", "The application did not answer with the elements under this "
                             "point.", children_error=ax_error(err), depth=depth)
        if len(refs) > AX_MAX_CHILDREN:
            raise Unresolved("point_unresolved", "This level has too many elements to resolve the point.",
                             truncated_by="max_children", depth=depth)
        if total is not None and total > len(refs):
            raise Unresolved("point_unresolved", "The application reported more elements at this level than it "
                             "returned, so the one under the point cannot be told apart.",
                             children_unread=total - len(refs), depth=depth)
        if len(owned) + 1 > max_nodes:
            raise Unresolved("point_unresolved", "More elements sit over this point than this click reads.",
                             truncated_by="max_nodes", nodes_read=read, children=len(refs))
        kids = tuple(observations.Node(ref) for ref in refs)
        for kid in kids:
            kid.facts = look(kid.ref, "child")
        node.children = kids
        return kids

    try:
        root = observations.Node(window)
        root.facts = facts = look(window, "window")
        if facts["frame"] is None:
            raise Unresolved("point_unresolved", "The window did not report its own position and size, so the served "
                             "pixel cannot be placed inside it.", unread=facts["unread"], at="window")
        if not contains(facts["frame"], point):
            raise Unresolved("point_outside_window", "The point is outside the window's own accessibility frame; "
                             "observe the window again.", window_frame=list(facts["frame"]))
        nodes = [root]
        while True:
            hits, unplaced = [], 0
            for kid in children(nodes[-1], len(nodes)):
                f = kid.facts
                if f["frame"] is None:
                    if f["frame_unreadable"]:
                        # An unknown position cannot exclude this element from the hit.
                        raise Unresolved("point_unresolved", "An element at this level did not say where it is, so "
                                         "whether it covers that pixel is unknown; nothing was pressed.",
                                         unread=f["unread"] or {"AXPosition": "not_two_finite_numbers"},
                                         depth=len(nodes), role=f["role"])
                    unplaced += 1
                elif contains(f["frame"], point):
                    hits.append(kid)
            if len(hits) > 1:
                raise Unresolved("point_ambiguous", "Several elements cover that pixel without a known order. "
                                 "Use window_tree to read the complete selector context before acting; a clipped "
                                 "label is not an exact selector.", depth=len(nodes), candidates_total=len(hits),
                                 candidates_omitted=max(0, len(hits) - 4),
                                 candidates=[_element_facts(kid.facts) for kid in hits[:4]])
            if not hits:
                break
            nodes.append(hits[0])
        chain = [(node.ref, node is not root, node.facts) for node in nodes]
        # The element that takes the action is the deepest one that offers it itself: a label inside a button hands
        # the press to the button, and the window is never that element. A question about the point (no
        # ``require_action``) describes the leaf-most element instead, and says separately which one would be
        # pressed.
        actions, counts, press_at = {}, {}, None
        for index in range(len(chain) - 1, 0, -1):
            budget("actions")
            names, err = ax.action_names(chain[index][0])
            if err not in (0,) + _AX_ABSENT:
                raise Unresolved("point_unresolved", "The application did not say which actions the element under "
                                 "this point performs.", actions_error=ax_error(err), depth=index)
            names = [n for n in names if isinstance(n, str)]
            actions[index], counts[index] = names[:12], len(names)
            if press_at is None and PRESS_ACTION in names:  # the deepest element that presses, not a parent
                press_at = index
                if require_action is not None:
                    break
        path = [f["role"] for _ref, _owned, f in chain]
        if require_action is None:
            index = len(chain) - 1
        else:
            if press_at is None:
                raise Unresolved("no_press_action", "The element the image shows at that pixel does not offer a "
                                 "press of its own; use act or element_act for this one.", path=path)
            index = press_at
            facts = chain[index][2]
            disabled = semantics.enabled_refusal(facts["enabled"], facts["unread"])
            if disabled:
                unread = disabled == "element_unread"
                raise Unresolved("element_unread" if unread else "target_disabled",
                                 "The element's enabled state could not be read." if unread else
                                 "The element at that pixel says it is disabled.", path=path,
                                 element=_element_facts(facts),
                                 **({"unread": {"AXEnabled": facts["unread"]["AXEnabled"]}} if unread else {}))
            if semantics.value_matters("press", facts["role"]) and facts["value"] is None:
                raise Unresolved("element_unread", "The toggle's state could not be read; nothing was pressed.",
                                 path=path, element=_element_facts(facts),
                                 unread={"AXValue": facts["unread"].get("AXValue", "state_not_reported")})
            if semantics.role_key(facts["role"]) == "link" and "AXURL" in facts["unread"]:
                raise Unresolved("element_unread", "The link's destination could not be read; nothing was pressed.",
                                 path=path, element=_element_facts(facts), unread={"AXURL": facts["unread"]["AXURL"]})
        facts = chain[index][2]
        context = None
        if issued is not None:
            def check():
                budget("row_context")

            def context_at(n):
                return observations.landmarks(nodes[n], children, issued.tree.bounds, n + 1, check)
            problem, context, incomplete = issued.tree.compare(ax, chain, index, point, context_at, signature,
                                                               contains, PRESS_ACTION, check=check)
            if problem:
                raise Unresolved(problem, "The element or its containing item could not be matched to this image's "
                                 "accessibility observation. Request a fresh frame or use window_tree and act.",
                                 element=_element_facts(facts), identity="cfequal", issued_incomplete=incomplete)
        budget("identity")
        menu = "" if require_action is None else semantics.menu_risk(
            "press", facts["role"], semantics.holds_menu(kid.facts["role"] for kid in nodes[index].children))
        if refusal := semantics.menu_refusal(menu, modal_tracking):
            raise Unresolved(**refusal, path=path, element=_element_facts(facts))
        ref = ax.CFRetain(chain[index][0])
        return {"ref": ref, "facts": facts, "signature": signature(facts), "path": path, "depth": index,
                "levels": [f for _ref, _owned, f in chain], "context_frame": context,
                "actions": actions.get(index, []), "actions_omitted": max(0, counts.get(index, 0) - 12),
                "press_depth": press_at, "nodes_read": read, "unplaced": unplaced, "menu_tracking": menu}
    finally:
        for ref in owned:
            ax.CFRelease(ref)


class WindowInput:
    def __init__(self, bridge, process_birth, pointer: Callable[[], Any], ids, birth, content_size, store, clock,
                 front_pid: Callable[[], Any], *, ax_window: Callable[[float, Callable[[], bool]], Any] | None = None,
                 still: Callable[[Callable[[Any, Any], None]], None] | None = None,
                 permission: Callable[[], str]):
        self.bridge, self.process_birth, self.pointer = bridge, process_birth, pointer
        self.permission = permission
        self.window_id, self.pid = ids
        self.store, self.clock, self.front_pid, self.birth = store, clock, front_pid, birth
        self.bounds, self.ax_window, self.still = bridge.input_bounds(*ids), ax_window, still
        self.evidence = observations.FrameEvidence()
        self.image = self.sample = None
        self.problem = ""
        if self.birth is None or not self.same_process() or self.bounds is None or self.bounds[2:] != content_size:
            self.problem = "input_geometry_unavailable"

    def live_geometry(self):
        try:
            return self.bridge.input_bounds(self.window_id, self.pid) == self.bounds and self.same_process()
        except Exception:  # noqa: BLE001 - unconfirmed geometry is changed geometry
            return False

    def same_process(self):
        return self.process_birth(self.pid) == self.birth


    def front_fact(self):
        """Which application is in front, as a fact beside a semantic press: it neither gates nor changes it."""
        try:
            pid = self.front_pid()
        except Exception:  # noqa: BLE001
            return None
        return pid if isinstance(pid, int) and not isinstance(pid, bool) else None

    def consistent(self, image):
        # Call with the store locked. Ordinary complete frames can advance seq;
        # discards and changed mappings break the observation even after recovery.
        seq, discards, rect, size, epoch, _token = image
        current = self.store.frame
        return (self.store.stop is None and self.store.discards == discards and current is not None
                and current["seq"] >= seq and current["mapping_epoch"] == epoch and (current["width"], current["height"]) == size
                and pixel_rect(current, self.bounds) == rect)

    def valid(self, image):
        """Whether THIS served observation is still the held one and the stream still carries it. Another
        observation with the same geometry -- a later frame served its own token -- is not this one, and the token
        it was served under is compared as well, so a rebuilt tuple cannot stand in for it. Locks the store itself:
        no native call is made under that lock."""
        with self.store.cond:
            held = self.image
            return (held is not None and held is image and isinstance(held[-1], str) and isinstance(image[-1], str)
                    and secrets.compare_digest(held[-1], image[-1]) and self.consistent(image))

    def consume(self, image, seq=None):
        """Take this observation out of the session for good -> whether this call took it.

        One short locked step with no native call in it: the token is single-use (two calls cannot both take it),
        the stream must still carry this very observation, and -- when the caller proved something against one
        named live frame -- no newer frame may have arrived since that proof. An action is committed here or not
        at all."""
        with self.store.cond:
            if self.image is image and self.consistent(image) and (seq is None or self.store.seq == seq):
                self.image, self.sample = None, None
                return True
            return False

    def prune(self):
        self.evidence.prune_store(self.store, self.clock())

    def prepare(self, cancelled, frame=None):
        """Arm a survey for the held sample about to be served (None: the stream's first)."""
        if self.problem or cancelled():
            return
        if not self.evidence.needs_survey(frame):
            return
        with self.store.cond:
            if self.store.stop is not None:
                return
            seq, discards = self.store.seq, self.store.discards
        deadline = self.clock() + AX_BUDGET_S
        bound, refusal = self._accessibility(deadline, cancelled)
        if refusal or not callable(getattr(bound[0], "same_element", None)):
            return
        ax, window = bound
        try:
            tree = observations.read_tree(ax, window, self.bounds, read_element, _AX_ABSENT,
                                          AX_MAX_NODES, AX_MAX_CHILDREN, AX_MAX_DEPTH,
                                          lambda: cancelled() or self.clock() >= deadline)
        except Exception:  # noqa: BLE001 - an unanswered AX read leaves capture available without new input evidence
            return
        try:
            display_boundary = self.bridge.host_now()
            with self.store.cond:
                usable = self.store.stop is None and self.store.discards == discards
            if not usable or cancelled() or not math.isfinite(display_boundary) or tree.root.facts is None:
                return
            self.evidence.arm(tree, seq, discards, display_boundary, self.clock())
            tree = None
        except Exception:  # noqa: BLE001 - without a comparable display clock the sample cannot be paired
            return
        finally:
            if tree is not None:
                tree.close()

    def pair(self, cancelled, wait):
        """Settle evidence before serving. The stream may vouch, or one extra sample may confirm a still image."""
        settled = lambda: not self.evidence.waiting(observations.held(self.store))  # noqa: E731
        for _ in range(PAIR_SURVEYS):
            self.prune()
            frame = observations.held(self.store)
            if frame is None or self.evidence.vouched(frame):
                break
            self.prepare(cancelled, frame)
            if cancelled() or self.evidence.pending is None:
                break
            if not wait(settled, observations.STILL_AFTER_S) and self.still is not None and not cancelled():
                observations.confirm_still(self.store, self.still, self.bridge.crop_rgb, self.bridge.host_now,
                                           lambda held: pixel_rect(held, self.bounds), self.evidence.pending,
                                           wait, settled, cancelled)
            wait(settled, observations.PAIR_S - observations.STILL_AFTER_S)
            frame = observations.held(self.store)
            if cancelled() or frame is None or not self.evidence.replaced(frame):
                break

    def serve(self, frame, discards, png, *, cancelled=lambda: False):
        if self.problem:
            return {"window_input": self.problem}
        self.prune()
        size = frame["width"], frame["height"]
        rect = pixel_rect(frame, self.bounds)
        if rect is None or tuple(int.from_bytes(png[i:i + 4], "big") for i in (16, 20)) != size:
            self.invalidate()
            return {"window_input": "mapping_unavailable"}
        image = frame["seq"], discards, rect, size, frame["mapping_epoch"], secrets.token_urlsafe(24)
        facts = {"window_input": "ready", "click_frame": image[-1], "click_content_rect": list(rect),
                 "click_mode": "semantic_ax"}
        sample = None
        if not cancelled():  # a cancelled call copies no pixels and asks for no element
            sample = observations.sample_pixels(self.bridge.crop_rgb, frame, rect)  # a missing AX binding does not withhold the PNG or its RGB copy
        if sample is not None and not cancelled():
            bound, refusal = self._accessibility(self.clock() + AX_BUDGET_S, cancelled)
            if refusal:
                binding, state = None, refusal[0]
            elif not callable(getattr(bound[0], "same_element", None)):
                binding, state = None, "identity_unavailable"
            else:
                binding = self.evidence.select(frame, image, sample, *bound)
                state = "ax_observed" if binding is not None else "ax_frame_unproven"
            if binding is not None:
                sample["binding"] = binding
                facts["click_basis_seq"] = binding.key[0]
                if binding.tree.partial():
                    facts["click_coverage"] = "partial"  # apart from identity and timing: only its gaps are refused
            facts.update(click_anchor=sample.get("problem", "served_pixels"),
                         click_binding=state)
            grant = mac_input.with_refusal({"reason": state}).get("refusal")
            if grant:
                facts["refusal"] = grant
        if cancelled():  # nothing is served, and nothing about the window was learnt: its evidence stays
            self.spend()
            return {"window_input": "cancelled"}
        if self.live_geometry():
            with self.store.cond:
                if self.consistent(image):
                    self.image, self.sample = image, sample
                    return facts
        self.invalidate()
        return {"window_input": "stale_geometry"}

    def _approach(self, point, cancelled):
        """The pointer's facts for this click, or None when the call was cancelled during its motion. Whatever the
        pointer raises, from its lookup or from its motion, leaves it ``unavailable`` and the click goes on."""
        try:
            pointer = self.pointer()
            if pointer is None:
                return {"status": "unavailable"}
            return pointer.approach(self.window_id, point, cancelled, APPROACH_BUDGET_S)
        except Exception as exc:  # noqa: BLE001 - no pointer; the click goes on
            return {"status": "unavailable", "problem": f"{type(exc).__name__}: {exc}"}

    def _visual(self, method, **options):
        try:
            pointer = self.pointer()
            if pointer is not None:
                getattr(pointer, method)(**options)
        except Exception:  # noqa: BLE001 - the press colour is decoration of the action, never part of it
            pass

    def _target(self, raw):
        """(image, its served pixels, the point in the window's own points, the point in served pixels, the point in
        the window's own local points) for a request, or a refusal tuple. The observation and the sample it was
        served with are taken together, so a frame served meanwhile cannot pair one with the other."""
        with self.store.cond:
            image, sample = self.image, self.sample
        token = raw.get("click_frame")
        if image is None or not isinstance(token, str) or not token.isascii() or not isinstance(image[-1], str) \
                or not secrets.compare_digest(token, image[-1]):  # a token is this session's own ASCII string
            return None, ("stale_click_frame", "Request a new window frame before clicking.")
        px, py = raw["x"], raw["y"]
        sx, sy, sw, sh = image[2]
        width, height = image[3]
        if not (0 <= px < width and 0 <= py < height and sx <= px < sx + sw and sy <= py < sy + sh):
            return None, ("point_outside_image", "Choose a point within the window content in the served PNG.")
        ox, oy, w, h = self.bounds
        local = (px - sx) * w / sw, (py - sy) * h / sh
        return (image, sample, (ox + local[0], oy + local[1]), (px, py), local), None

    def _accessibility(self, deadline, cancelled):
        """(ax, the borrowed window element) from the session's accessor, or a refusal tuple.

        The accessor owns the retain and the binding between this stream's window and that accessibility element;
        it is asked again immediately before the press and nothing is cached across it."""
        if self.ax_window is None:
            return None, ("ax_window_unavailable", "This session has no bound Accessibility window.")
        try:
            got = self.ax_window(deadline, cancelled)
        except AccessibilityUnavailable as exc:
            self.invalidate()
            return None, (exc.reason, ACCESSIBILITY_ERRORS[exc.reason])
        except Exception as exc:  # noqa: BLE001
            return None, ("ax_window_unavailable",
                          f"This window's accessibility element could not be read: {type(exc).__name__}: {exc}")
        if got is None:
            return None, ("ax_window_unavailable", "This stream's own window could not be bound to an accessibility "
                          "element, so nothing was pressed.")
        ax, window = got
        if reason := _grant_reason(ax):
            self.invalidate()
            return None, (reason, ACCESSIBILITY_ERRORS[reason])
        return (ax, window), None

    def _prove(self, image, box, served, sample, scope=None, tries=ANCHOR_TRIES, *, context=None):
        """Whether the window still shows, in ``box``, the pixels that were served there -> (ok, facts).

        The proof is about ONE live frame, named in ``live_seq``. A frame that replaces it while its pixels are
        being copied voids that copy; the copy is then taken again, up to ``tries`` times, because nothing has
        acted yet. The caller commits against the same ``live_seq``. ``scope`` says how much of the element that
        box covers, and is carried into the receipt."""
        ok, anchor = False, {"box": list(box), "anchor": "no_live_frame"}
        for _attempt in range(max(1, tries)):
            ok, anchor = observations.live_pixels(self.store, self.bridge.crop_rgb, image, box, served, sample,
                                                  context, lambda frame: pixel_rect(frame, self.bounds))
            if ok or anchor.get("anchor") != "unsettled":
                break
        anchor["anchor_scope"] = scope
        return ok, anchor

    def _anchor_refusal(self, image, box, anchor):
        """Which refusal an unproven view is: a spent observation, a missing anchor, a changed picture, or a
        picture this call could not settle."""
        if not (self.valid(image) and self.live_geometry()):
            return "stale_click_frame", STALE
        if box is None:
            return "visual_anchor_unavailable", ("The served pixels of this image are not available for that "
                                                 "element, so what it shows cannot be proved. Ask for a frame "
                                                 "again.")
        if anchor.get("anchor") == "changed":
            return "view_changed", ("What the window shows at that pixel is no longer what was served there. "
                                    "Observe the window again.")
        return "view_unproven", ("What the window shows at that pixel could not be compared with the served image "
                                 "in this call. Ask for a frame again.")

    def locate(self, raw, cancelled=lambda: False):
        """What the served image shows at one pixel: role, label, identifier, rectangle, the actions the element
        offers and which element of the chain a click would press. Reads only -- the click token stays usable, and
        nothing on screen changes.

        The answer is ``ok`` only while the served observation still holds and the element's own pixels are still
        the ones that were served; otherwise the proof is withheld and the reading is returned as
        ``unproven_element``, with the reason beside it."""
        if self.problem:
            return {"ok": False, "reason": self.problem, "error": UNAVAILABLE[self.problem]}
        found, refusal = self._target(raw)
        if refusal:
            return {"ok": False, "reason": refusal[0], "error": refusal[1]}
        image, sample, point, point_px, _local = found
        bound, refusal = self._accessibility(self.clock() + AX_BUDGET_S, cancelled)
        if refusal:
            return mac_input.with_refusal({"ok": False, "reason": refusal[0], "error": refusal[1]})
        ax, window = bound
        try:
            hit = resolve_point(ax, window, point, deadline=self.clock() + AX_BUDGET_S, cancelled=cancelled,
                                now=self.clock, require_action=None)
        except Unresolved as unresolved:
            return {"ok": False, "reason": unresolved.reason, "error": unresolved.error, **unresolved.facts,
                    "window_point": [round(v, 3) for v in point], "click_frame": "kept"}
        try:
            facts = hit["facts"]
            element = {**_element_facts(facts), "enabled": facts["enabled"],
                       "actions": hit["actions"], "pressable": hit["press_depth"] == hit["depth"],
                       "press_depth": hit["press_depth"], "path": hit["path"], "depth": hit["depth"]}
            if hit["actions_omitted"]:
                element["actions_omitted"] = hit["actions_omitted"]
            answer = {"window_id": self.window_id, "pid": self.pid, "seq": image[0],
                      "window_point": [round(v, 3) for v in point], "point": list(point_px),
                      "read": {"nodes": hit["nodes_read"], "unplaced": hit["unplaced"]}, "click_frame": "kept"}
            served = observations.served_pixels(sample)
            found = observations.anchor_box(self.bounds, image, point_px, facts["frame"], sample) if served and facts["frame"] else None
            box, scope = found if found else (None, None)
            proven, anchor = (False, {"anchor": (sample or {}).get("problem", "unavailable")}) if box is None else \
                self._prove(image, box, served, sample, scope)
            answer["anchor"] = anchor
            if not proven or not (self.valid(image) and self.live_geometry()):
                reason, error = self._anchor_refusal(image, box, anchor)
                return {"ok": False, "reason": reason, "error": error, "unproven_element": element, **answer}
            return {"ok": True, "element": element, **answer}
        finally:
            ax.CFRelease(hit["ref"])

    def click(self, raw, cancelled, step=None):
        """One click at a served pixel. ``step`` is the calling tools/call's host Stop check (``window_stop``),
        asked once the click is otherwise admitted, with the last proofs taken after its answer; without one nothing
        is sent."""
        def refused(reason, error, **extra):
            return {"ok": False, "reason": reason, "error": error, "dispatch": "not_sent", **extra}

        if self.problem:
            return refused(self.problem, UNAVAILABLE[self.problem])
        step = stops.refusing(stops.UNSUPPORTED) if step is None else step
        if unavailable := stops.unavailable(step):
            return refused(unavailable, _stop_error(unavailable), stop_check=unavailable)
        found, refusal = self._target(raw)
        if refusal:
            return refused(refusal[0], refusal[1])
        image, sample, point, point_px, _ = found
        if cancelled():
            return refused("cancelled", "The call ended before input was sent.")
        return self._press(image, sample, point, point_px, cancelled, step, raw.get("modal_tracking"))

    def _press_hit(self, image, sample, point, cancelled, deadline, modal_tracking):
        if cancelled():
            raise Unresolved("cancelled", "The call ended before the press was made.")
        bound, refusal = self._accessibility(deadline, cancelled)
        if refusal:
            raise Unresolved(*refusal)
        ax, window = bound
        if not callable(getattr(ax, "same_element", None)):
            raise Unresolved("identity_unavailable", "This build cannot compare the element's identity. The point "
                             "can still be read without acting.")
        if not (self.valid(image) and self.live_geometry()):
            raise Unresolved("stale_click_frame", STALE)
        if not sample or "blob" not in sample:
            raise Unresolved("visual_anchor_unavailable", "The image's pixels were not kept. Request a new frame.",
                             anchor=(sample or {}).get("problem", "unavailable"))
        issued = sample.get("binding")
        if issued is None or issued.key != image[:5] or issued.tree.closed or self.clock() >= issued.until:
            raise Unresolved("ax_frame_unproven", "No Accessibility observation could be paired with "
                             "this image. Request a fresh frame or act by a selector from window_tree.")
        if not issued.tree.same_window(ax, window):
            raise Unresolved("ax_window_changed", "The held window changed its Accessibility element.")
        hit = resolve_point(ax, window, point, deadline=deadline, cancelled=cancelled, now=self.clock, issued=issued,
                            modal_tracking=modal_tracking)
        return ax, hit

    def _fresh(self, image, sample, served, areas, cancelled, receipt):
        """What shows the window after the host's Stop answer -> (evidence, the moment it must be later than, the
        sample it witnessed); otherwise raises.

        The pixels already held may be the very sample that was served, so alone they say nothing new. Either the
        capture stream displayed the held picture (or reported it unchanged) after the answer, or one more sample asked
        after it shows the served pixels. One budget, one request, no Accessibility read."""
        def unconfirmed(reason, error, **facts):
            receipt.pop("live_seq", None)  # the earlier comparison is not this click's last word
            return Unresolved(reason, error, **{"anchor": "unconfirmed", **facts})

        def dead():
            with self.store.cond:
                return self.store.stop is not None or self.store.discards != image[1]

        def told():
            return observations.shown_since(observations.held(self.store), after)

        def pump(seconds):
            self.bridge.pump(seconds)
            self._visual("tick")  # a pointer under way keeps moving

        def wait(ready, seconds):
            return lifetime.wait_until(ready, min(until, self.clock() + seconds), pump=pump, clock=self.clock,
                                       cancelled=cancelled)

        verdict, part, witnessed = "unanswered", None, 0
        try:
            after = self.bridge.host_now()
            if isinstance(after, bool) or not math.isfinite(after):
                raise ValueError("no numeric host time")
            until = self.clock() + FRESH_BUDGET_S
            wait(lambda: told() or dead(), observations.STILL_AFTER_S)
            if self.still is not None and not (told() or dead() or cancelled()) and self.clock() < until:
                at_ask = observations.held(self.store)
                witnessed = at_ask["seq"] if at_ask else 0  # the sample held as the still is asked
                verdict, part = observations.still_pixels(
                    self.still, self.bridge.crop_rgb, self.bridge.host_now, after, image[3], areas, served, sample,
                    wait, lambda: told() or dead(), cancelled)
        except Exception as exc:  # noqa: BLE001 - without its clock or run loop nothing can be called later
            raise unconfirmed("view_unproven", "Nothing could show the window after the Stop check "
                              f"({type(exc).__name__}: {exc}).") from None
        with self.store.cond:
            stop = self.store.stop
        if stop is not None and stop["reason"] == "screen_recording_denied":
            raise unconfirmed(stop["reason"], "Screen Recording was refused before the window could be compared again.")
        if cancelled():
            raise Unresolved("cancelled", "The call ended before the press was made.")
        if dead():
            return "none", after, 0  # the proof that follows refuses this spent observation
        if verdict == "changed":
            raise unconfirmed("view_changed", "The window no longer shows what was served there. Observe it again.",
                              anchor="changed", anchor_part=part, fresh_evidence="still")
        final = observations.held(self.store)  # one read names both the kind of evidence and its sample
        reported = final is not None and observations.shown_since(final, after)
        if self.clock() >= until or not (reported or verdict == "unchanged"):
            raise unconfirmed("view_unproven", "Nothing showed the window after the Stop check in time. Ask for a "
                              "frame again.")
        return ("stream", after, final["seq"]) if reported else ("still", after, witnessed)

    def _press(self, image, sample, point, point_px, cancelled, step, modal_tracking):
        """One Stop answer, then fresh evidence of the window (``_fresh``), then the last pixel and Accessibility proof
        before the one local commit."""
        receipt = {"action": PRESS_ACTION, "route": "accessibility", "window_id": self.window_id,
                   "pid": self.pid, "seq": image[0]}
        glided, attempted, error, err = False, False, None, None
        try:
            ax, first = self._press_hit(image, sample, point, cancelled, self.clock() + AX_BUDGET_S, modal_tracking)
            try:
                facts = first["facts"]
                receipt.update(element={**_element_facts(facts), "enabled": facts["enabled"],
                                        "path": first["path"], "depth": first["depth"]}, identity="cfequal")
                found = observations.anchor_box(self.bounds, image, point_px, facts["frame"], sample)
                if found is None:
                    raise Unresolved("visual_anchor_unavailable", "The control has no pixels in the served content.")
                box, scope = found
                row = first["context_frame"]
                context = None
                if row is not None:
                    anchored = observations.anchor_box(self.bounds, image, point_px, row, sample)
                    if anchored is None or anchored[1] != "element":
                        raise Unresolved("visual_anchor_unavailable", "The containing item has no full visible pixel "
                                         "anchor in the served content.", anchor_part="context")
                    context = anchored[0]
            finally:
                ax.CFRelease(first["ref"])
            issued = sample["binding"]
            served = observations.served_pixels(sample)
            def prove(tries):
                ok, anchor = self._prove(image, box, served, sample, scope, tries, context=context)
                receipt.update(anchor)
                if not ok or not (self.valid(image) and self.live_geometry()):
                    raise Unresolved(*self._anchor_refusal(image, box, anchor))

            prove(ANCHOR_TRIES)
            if cancelled():
                raise Unresolved("cancelled", "The call ended before the press was made.")
            glided = True
            pointer = self._approach(point, cancelled)
            if pointer is None:
                raise Unresolved("cancelled", "The call ended before the press was made.")
            receipt.update(pointer=pointer, front_before=self.front_fact(), click_basis_seq=issued.key[0])
            if cancelled():
                raise Unresolved("cancelled", "The call ended before the press was made.")
            if not self.valid(image):
                raise Unresolved("stale_click_frame", STALE)
            if answer := step():
                self._invalidate_if(image)
                raise Unresolved(answer, _stop_error(answer), stop_check=answer)
            if cancelled():
                raise Unresolved("cancelled", "The call ended before the press was made.")
            areas = [("element", box)] + ([("context", context)] if context is not None and context != box else [])
            receipt["fresh_evidence"], shown_after, witnessed = self._fresh(
                image, sample, served, areas, cancelled, receipt)
            deadline = self.clock() + AX_BUDGET_S
            for _ in range(ANCHOR_TRIES):
                prove(ANCHOR_TRIES)
                ax, last = self._press_hit(image, sample, point, cancelled, deadline, modal_tracking)
                try:
                    if reason := _grant_reason(ax):
                        self.invalidate()
                        raise Unresolved(reason, ACCESSIBILITY_ERRORS[reason])
                    if receipt["live_seq"] != witnessed:  # newer than the evidence: it needs its own clock
                        newer = observations.held(self.store)
                        if newer is None or newer["seq"] != receipt["live_seq"]:
                            continue
                        if not observations.shown_since(newer, shown_after):
                            receipt.pop("live_seq", None)
                            receipt["anchor"] = "unconfirmed"
                            raise Unresolved("view_unproven", "A newer picture arrived that nothing shows to be later "
                                             "than the Stop check. Ask for a frame again.")
                        receipt["fresh_evidence"] = "stream"
                    refused = self.permission()
                    if refused:
                        receipt.pop("live_seq", None)
                        raise Unresolved(refused, "Screen Recording does not allow using this picture now.")
                    if self.clock() >= deadline:
                        raise Unresolved("view_unproven", "The final comparison ran out of time.")
                    if not self.consume(image, seq=receipt["live_seq"]):
                        if not self.valid(image):
                            raise Unresolved("stale_click_frame", STALE)
                        continue
                    if cancelled():
                        raise Unresolved("cancelled", "The call ended before the press was made.")
                    attempted = True
                    try:
                        err = int(ax.perform(last["ref"], PRESS_ACTION))
                    except Exception as exc:  # noqa: BLE001 - the native call may have crossed its transport
                        error = f"{type(exc).__name__}: {exc}"
                    break
                finally:
                    ax.CFRelease(last["ref"])
            if not attempted:
                raise Unresolved("view_unproven", "A new frame arrived before each press could be committed.")
        except Unresolved as exc:
            if exc.issued_incomplete or exc.reason in _RESURVEY:
                self.evidence.forget((sample or {}).get("binding"))
                self._invalidate_if(image)
            elif exc.reason == "stale_click_frame":
                self._invalidate_if(image)
            return mac_input.with_refusal({**receipt, **exc.facts, "ok": False, "reason": exc.reason,
                                           "error": exc.error, "dispatch": "not_sent"})
        finally:
            if attempted:
                self._visual("press", beat=False)
                self._visual("release")
            elif glided:
                self._visual("hide")
        with self.store.cond:
            frames_since_served = self.store.seq - image[0]
        front_after = self.front_fact()
        receipt.update(frames_since_served=frames_since_served, front_after=front_after,
                       target_in_front=None if front_after is None else front_after == self.pid)
        menu = last["menu_tracking"]
        if menu:
            receipt.update(menu_tracking=menu, note=semantics.MENU_OPEN)
        if err is None:
            how = f"raised {error}"
        elif semantics.call_outcome(err) == "completed":
            return {"ok": True, "dispatch": "performed", "outcome": "completed", **receipt}
        else:
            receipt["ax_error"] = ax_error(err)
            how = f"answered {receipt['ax_error']}"
        # Neither shows whether the control acted, and a raised call not even whether the press was sent. Nothing is
        # tried again: a second press could act twice.
        return {**receipt, "ok": False, "reason": "press_unknown", "dispatch": "unknown", "outcome": "unknown",
                "error": f"The press call {how}, which does not show whether the control acted. Observe the window "
                         "before acting again; this press is not repeated."}

    def _invalidate_if(self, image):
        with self.store.cond:
            if self.image is image:
                self.image, self.sample = None, None

    def spend(self):
        """Spend the input token; every survey stays (a request that served nothing learnt nothing new)."""
        with self.store.cond:
            self.image, self.sample = None, None

    def started(self):
        """The native stream answered its start (``FrameEvidence.started``)."""
        try:
            self.evidence.started(self.bridge.host_now())
        except Exception:  # noqa: BLE001 - without the display clock the survey keeps its own bound
            pass

    def invalidate(self):
        """What was read may no longer describe the window (an action, lost access or geometry): keep none of it."""
        self.spend()
        self.evidence.close()  # release AX references outside the stream lock

    def retains(self):
        """Whether a token, served pixels or a survey is held; asked on the session thread, the one that sets them."""
        return self.image is not None or self.sample is not None or self.evidence.holds()

    @staticmethod
    def click_args(raw):
        if (not isinstance(raw, dict) or set(raw) - {"modal_tracking"} != {"click_frame", "x", "y"}
                or semantics.tracking_error("press", raw.get("modal_tracking"))):
            return False
        if not isinstance(raw["click_frame"], str) or len(raw["click_frame"]) != 32 or not raw["click_frame"].isascii():
            return False
        return all(type(n) in (int, float) and -2**31 < n < 2**31 for n in (raw["x"], raw["y"]))
