"""Reading and acting on a window a session already holds: trees, one semantic action, one click, a bounded program.

``ActionMixin`` is the half of ``macos_stream.WindowSessions`` that touches an application. The other half owns the
sessions: which one a call names (``_usable``), that its window is still the bound one in the same run of its application
(``_binding``, asked before every read and again beside every effect), its pictures and its end. An action goes
through the element's own Accessibility interface (``macos_native``, over the window number, or ``ax_window``, over the
held element) or through the click controller (``macos_window_input``); neither falls back to the other, to the
focused window or to a global event. Cancellation is read before each effect and last before the dispatch.

Each effect is also checked against the host's Stop for exactly the tools/call that asked for it (``window_stop``:
the ``step`` each acting call receives): once per effect, after proving the target, never during an ordinary read,
a poll or the glide. Its answer can take a quarter second, so after it act proves again the bound window, the
process's grants and the session, walks the window again for the selector's match and reads the retained element;
only local facts are read between the last of those reads and dispatch. Preserve the host's refusal verbatim.
Without usable Stop authority, no input or pointer motion begins.

The pointer (``macos_cursor``) starts toward the action point before dispatch and takes its press colour only after
an attempt. Its facts stand beside the action's own. A watched region is sampled from the session's own stream
around the action, without a second capture.

The person watching a window (``window_preview``) sees where each action lands, and may take the window over: from
that moment every check before an effect for it refuses (``input_held``), an action already past its last check is
the last one, and a program stops at its next step. A call is admitted under the latest take's number, and a take
since then ends it for good, even one given back before its next check; a call admitted after the give acts.
``preview_locate`` names, for that person, the control under one pixel of the frame they were shown; it reads and
never acts.
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import pathlib
import secrets
import time
from typing import Any

ACT_OPTIONS = ("session_id", "do", "select", "text", "watch", "modal_tracking")
ACT_SELECT = ("role", "label", "identifier", "nth", "include_web")  # the window is the session's own
MAX_NODES = 2000  # of one tree read or one action's search
LOCATE_S = 3.2  # one viewer locate on the main thread: binding, descent and pixel proof together
PROOF_S = 1.0  # of that, at most this long for a live frame that shows the control as the viewer saw it
PROOF_FRAMES = 6  # live frames compared before the control is called changed (a caret inside it blinks)
_LOCATE_TEXT = {"role": 64, "label": 160, "identifier": 128}
_PROOF_REASONS = {"changed": "view_changed", "mapping_changed": "mapping_changed", "no_live_frame": "stream_unavailable"}


def load_capture(file: str = "macos_capture.py") -> Any:
    """A module beside this file, by its path (``-I`` keeps this folder off ``sys.path``)."""
    path = pathlib.Path(__file__).resolve().with_name(file)
    spec = importlib.util.spec_from_file_location("_unix_computer_use_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


frames = load_capture("window_samples.py")
semantic = load_capture("ax_semantics.py")
mac_input = load_capture("mac_input.py")
program = load_capture("window_program.py")
stops = load_capture("window_stop.py")


def _stop_check(step: Any) -> Any:
    """The call's host Stop check: with none given, every effect is refused (``window_stop.UNSUPPORTED``)."""
    return stops.refusing(stops.UNSUPPORTED) if step is None else step


def _stop_refusal(reason: str, **extra: Any) -> dict[str, Any]:
    """The receipt of an effect the host's Stop check refused: nothing was made and nothing is to be replayed."""
    return _refusal(reason, stops.ERRORS.get(reason, "The host's Stop check refused this effect, so it was not made."),
                    stop_check=reason, **extra)


def _refusal(reason: str, error: str, **extra: Any) -> dict[str, Any]:
    return mac_input.with_refusal({"ok": False, "reason": reason, "error": error, **extra})


def _unknown(raw: Any, known: tuple[str, ...]) -> str:
    """The problem of a call's arguments before any is read: not an object, or a name this call does not know."""
    if not isinstance(raw, dict):
        return "arguments must be an object"
    unknown = sorted(set(raw) - set(known))
    return f"unknown argument(s) {unknown}; known: {list(known)}" if unknown else ""


def parse_act(raw: Any) -> tuple[dict[str, Any], str]:
    """``act``'s arguments -> ({do, select}, error), the selector in ``macos_native.parse_selector``'s shape without
    a window (the session's own window is added by the caller); nothing is resolved here."""
    if error := _unknown(raw, ACT_OPTIONS):
        return {}, error
    do, select, text = raw.get("do"), raw.get("select"), raw.get("text")
    if 'watch' in raw and not frames.region(raw['watch']):
        return {}, 'watch needs x, y, width (1..320), height (1..200), wait_ms (0..2000)'
    if do not in program.AX_ACTIONS:
        return {}, f"do must be one of {', '.join(program.AX_ACTIONS)}"
    if not isinstance(select, dict):
        return {}, "select must be an object naming the element by role, label and/or identifier (nth, include_web)"
    select = {"include_web": True, **select}  # same walk scope as window_tree unless explicitly narrowed
    if type(select["include_web"]) is not bool:
        return {}, "select.include_web must be a boolean"
    extra = sorted(set(select) - set(ACT_SELECT))
    if extra:
        return {}, f"select: unknown field(s) {extra}; known: {list(ACT_SELECT)} (the window is the session's own)"
    if do == "set_value" and not isinstance(text, str):
        return {}, "set_value needs text as a string: pass an empty string to clear the field"
    if do != "set_value" and text is not None:
        return {}, "text belongs to set_value only"
    if error := semantic.tracking_error(do, raw.get("modal_tracking")):
        return {}, error
    return {"do": do, "select": {**select, **({"text": text} if do == "set_value" else {})}}, ""


def _action_label(spec: dict[str, Any], element: dict[str, Any]) -> str:
    """What the person watching reads beside an action's mark: the action and the element's own name. A value being
    set is never shown."""
    select = spec["select"]
    name = next((value for value in (element.get("label"), select.get("label"), select.get("identifier"),
                                     element.get("role"), select.get("role")) if isinstance(value, str) and value), "")
    return " ".join(part for part in (spec["do"].replace("_", " "), name) if part)


def _watch_fits(frame, rect):
    x, y, width, height = rect
    return frame is not None and x + width <= frame['width'] and y + height <= frame['height']


class ActionMixin:
    """The acting half of ``macos_stream.WindowSessions`` (the module docstring's contract)."""

    preview_hold = None  # the person's hold and its takes (window_preview.Preview.handoff)
    preview_action = None  # where an action lands, for that person (window_preview.Preview.action)

    # -- the pointer ----------------------------------------------------------------------------------------------

    def _get_pointer(self) -> Any:
        """The process's one pointer, made on first use; its native panel is built when it is first shown."""
        if self._pointer is None:
            cursor = load_capture("macos_cursor.py")
            self._pointer = cursor.native_pointer(self._bridge.quartz, self._clock, self._bridge.pump)
        return self._pointer

    def _pointer_for(self, session) -> Any:
        self._pointer_session = session['session_id']
        return self._get_pointer()

    def _front_pid(self) -> int | None:
        front = self._native.front_app()
        return front.get("pid") if isinstance(front, dict) else None

    def _hide_pointer(self) -> None:
        self._pointer_session = ""
        if self._pointer is not None:
            try:
                self._pointer.hide()
            except Exception:  # noqa: BLE001 - nothing of a session waits on the pointer
                pass

    def _shown(self) -> bool:
        return self._pointer is not None and self._pointer.visible

    # -- the person's hold -------------------------------------------------------------------------------------------

    @staticmethod
    def _hold_key(session: dict[str, Any]) -> tuple:
        """Hold all windows with this PID in this worker, even if one binding could not read the process birth.

        A reused PID conservatively keeps the hold until Give. The actual window binding still checks its own
        process identity before acting; this key is not evidence that a window or application stayed the same.
        """
        return "app", int(session["app"]["pid"])

    def preview_take(self, key: tuple) -> bool:
        """The person took this application run over. Main thread, so between two effects: whatever was being sent to
        it has gone or stopped at its last check, and every later check refuses by the hold. Here its pointer goes and
        its click tokens are void, so nothing served before the person's own input is acted on after it."""
        for session in list(self._sessions.values()):
            if self._hold_key(session) != key:
                continue
            if session["controller"] is not None:
                session["controller"].invalidate()
            if self._pointer_session == session["session_id"]:
                self._hide_pointer()
        return True

    def _handoff(self, session: dict[str, Any]) -> tuple[bool, Any]:
        """(whether the person watching holds this session's application run, the number of its latest take) from one
        read. An answer that cannot be read is a hold without a number: nothing acts on it."""
        hold = self.preview_hold
        if hold is None:
            return False, 0
        try:
            held, taken = hold(self._hold_key(session))
        except Exception:  # noqa: BLE001 - when the hold cannot be read, nothing acts
            return True, None
        if type(taken) is not int or not isinstance(held, bool):
            return True, None
        return held, taken

    def _admit(self, raw: Any, **extra: Any) -> tuple[Any, dict[str, Any] | None, Any]:
        """Admit an acting call under the take's number read with the hold; every later check compares this number."""
        session, refusal = self._usable(raw, **extra)
        if refusal is not None:
            return session, refusal, None
        if not session["input"]:
            return session, _refusal("input_disabled", "this session only watches and reads: begin one with input:true to act", **extra), None
        held, handoff = self._handoff(session)
        return session, self._handed_over(**extra) if held else None, handoff

    def _held(self, session: dict[str, Any]) -> bool:
        """Whether the person watching has taken this session's window over. An unreadable answer is a hold."""
        return self._handoff(session)[0]

    @staticmethod
    def _handed_over(*, held: bool = True, **extra: Any) -> dict[str, Any]:
        """The refusal of an effect because the person watching took the window over; ``held`` false when they have
        given it back since, before this call's next check: what was planned before their input is not sent."""
        if held:
            return _refusal("input_held", "the person watching this window took it over: nothing is sent to it until "
                            "they give it back; read it with frame or window_tree meanwhile. Give back is in this "
                            "task's Window view; if there is none, a new session of this application with a picture "
                            "offers one. Where no view can open, as without Screen Recording permission, the hold ends "
                            "with this tool loop at the latest; starting the application again may end it sooner, but "
                            "need not", input_held=True, **extra)
        return _refusal("input_held", "the person watching this window took it over during this call and has given it "
                        "back: the rest of this call, planned before their input, was not sent; look at the window "
                        "again before acting", input_held=False, **extra)

    def _window_input(self) -> Any:
        if self._wim is None:
            self._wim = load_capture("macos_window_input.py")
        return self._wim

    def _mark(self, session: dict[str, Any], label: str, *, point_pt=None, target_seq=None, pixel=None, image=None) -> Any:
        """Tell the person watching where this action lands -> the mark, or None. ``seq`` names the very frame its
        ``x``, ``y`` are pixels of: for a click, the image its token was served with (whatever the stream holds now);
        for a point in window points, the frame held before dispatch, if still current after the attempt (a
        window covered by others is placed all the same, by its own stream). A place that cannot be proved so is not
        guessed: ``seq``, ``x`` and ``y`` are None and the person reads the label alone. The place is worked out only
        for a window someone watches, and nothing here may fail the action."""
        tell, store = self.preview_action, session["store"]
        if tell is None or store is None:
            return None
        unplaced = {"seq": None, "x": None, "y": None, "label": label}

        def place() -> dict[str, Any]:
            if pixel is not None:  # a pixel of the served image itself, in that image's own pixels
                if image is None:
                    return unplaced
                seq, size = image[0], tuple(image[3])
                x, y = pixel
            else:
                with store.cond:
                    frame = store.frame
                    if frame is None or store.stop is not None or frame["seq"] != target_seq:
                        return unplaced
                    seq, size, reported = frame["seq"], (frame["width"], frame["height"]), dict(frame["reported"])
                    del frame
                try:
                    bounds = self._bridge.input_bounds(*self._ids(session))
                    rect = None if bounds is None or point_pt is None else self._window_input().pixel_rect(
                        {"reported": reported, "width": size[0], "height": size[1]}, bounds)
                    if rect is None:
                        return unplaced
                    (sx, sy, sw, sh), (ox, oy, w, h) = rect, bounds
                    x, y = sx + (point_pt[0] - ox) * sw / w, sy + (point_pt[1] - oy) * sh / h
                except Exception:  # noqa: BLE001 - a window that cannot be placed is shown by its label
                    return unplaced
            if not (type(seq) is int and type(x) in (int, float) and type(y) in (int, float)
                    and math.isfinite(x) and math.isfinite(y)):
                return unplaced
            x, y = math.floor(x), math.floor(y)
            if not (0 <= x < size[0] and 0 <= y < size[1]):
                return unplaced
            return {"seq": seq, "x": int(x), "y": int(y), "label": label}

        try:
            return tell(session["session_id"], place)
        except Exception:  # noqa: BLE001 - the mark is the person's view of the action, never part of it
            return None

    def _halted(self, session, cancelled, seen: dict[str, Any], handoff):
        """The check before an effect: the call's own end, or the person watching having taken the window over since
        the call was admitted under ``handoff`` (then ``seen['held']`` says so). The call's own end is read first, so a
        Stop keeps its own reason. A take ends the call's effects for good, even one given back before this check
        read it: the remainder was planned before the person's own input."""
        def halted() -> bool:
            if cancelled():
                return True
            if not seen.get("held"):
                held, taken = self._handoff(session)
                if not held and taken == handoff:
                    return False
                seen["held"] = True
            return True
        return halted

    def _after_hold(self, session, cancelled, seen: dict[str, Any], receipt: dict[str, Any], *, refused: bool) -> None:
        """A receipt as the person watching reads it. An action refused because
        the person took the window over says ``input_held`` (a Stop of the call keeps ``cancelled``), with
        ``input_held`` false when they have given it back since; one that left while the window was being taken over
        says that it is held now."""
        if refused:
            if seen.get("held") and receipt.get("reason") in ("cancelled", "input_held") and not cancelled():
                handed = self._handed_over(held=self._held(session))
                receipt.update(reason=handed["reason"], error=handed["error"], input_held=handed["input_held"])
        elif self._held(session):
            receipt["input_held"] = True

    # -- acting on the held window (begin(input=true)) --------------------------------------------------------------

    def _retire_images(self, session) -> None:
        """An action that was or may have been sent can change any window of its application: each one's next click
        needs a frame served after it and proved by a survey read after it (``WindowInput.pair``)."""
        for other in self._sessions.values():
            if other["controller"] is not None and other["app"]["pid"] == session["app"]["pid"]:
                other["controller"].invalidate()

    def _lapsed(self, session, cancelled, deadline, watching=None, epoch=None) -> str:
        """'' while the local facts an effect rests on still hold, else the first that ended: the call, the
        session or its stream, its input permission, a watch's baseline, its time. Asks no other process."""
        store = session['store']
        if cancelled():
            return 'cancelled'
        if self._sessions.get(session['session_id']) is not session or self._over(session):
            return 'session_ended' if store is None else 'stream_unavailable'
        if not session['input']:
            return 'input_disabled'
        if watching:
            with store.cond:
                if store.watch.problem or store.mapping_epoch != epoch:
                    return 'watch_baseline_unavailable'
        return 'budget_exhausted' if self._clock() >= deadline else ''

    def _revoked(self, session) -> str:
        """'' while this process positively holds each grant the session uses now, else the one it cannot."""
        trusted = self._trusted()
        if trusted is not True:
            return 'accessibility_untrusted' if trusted is False else 'accessibility_unavailable'
        return self._picture_permission(session)

    def _admitted(self, session, cancelled, deadline, watching, epoch) -> str:
        """After the host's answer, which can take long, prove the window and the grants again before the
        second walk. Both questions can block too, so the local facts are read on each side of them."""
        if problem := self._lapsed(session, cancelled, deadline, watching, epoch):
            return problem
        problem = self._binding(session, cancelled, deadline)
        self._pump(0)  # a stream's end or a lost watch baseline queued meanwhile
        problem = self._revoked(session) or problem
        return problem or self._lapsed(session, cancelled, deadline, watching, epoch)

    def act(self, raw, cancelled=lambda: False, *, deadline=None, check=None, handoff=None, step=None, context_evidence=None):
        """One semantic action of one element of the session's window through its own Accessibility interface, the
        pointer setting off to it first. The receipt is ``macos_native.op_act``'s, with ``route`` and ``pointer``
        beside it. ``check`` sees the native action's last whole walk and admits it with an empty string. ``step`` is
        the host's Stop check for this tools/call: the window, the grants, a second walk, the retained element reads
        and the local dispatch check follow its answer; without it no action is made. A program's ``handoff`` also
        binds the action to the number of the take it was admitted under."""
        session, refusal, admitted = self._admit(raw, dispatched=False)
        if refusal:
            return refusal, None
        if handoff is not None and admitted != handoff:  # a program's step, after the person took over and gave back
            return self._handed_over(held=False, dispatched=False), None
        handoff = admitted if handoff is None else handoff
        spec, error = parse_act(raw)
        if error:
            return _refusal("bad_option", error, dispatched=False), None
        store, watching, pid = session['store'], raw.get('watch'), int(session['app']['pid'])
        rect, epoch = frames.region(watching), None
        if rect is not None:
            if store is None:
                return self._no_pictures(dispatched=False), None
            with store.cond:
                if not _watch_fits(store.frame, rect):
                    return _refusal('bad_option', 'Get a frame first and choose a region inside it.', dispatched=False), None
                epoch = store.mapping_epoch
        step = _stop_check(step)
        if reason := stops.unavailable(step):  # before anything moves: not even the pointer sets off
            return _stop_refusal(reason, dispatched=False), None
        if deadline is None:
            deadline = self._clock() + 6.0
        # Even instant native input must fit both normal AX settle and the extra watch in the outer budget.
        watch_latest_dispatch = deadline - ((semantic.AX_SETTLE_MS + watching['wait_ms']) / 1000 if watching else 0.0)
        seen: dict[str, Any] = {}
        halted = self._halted(session, cancelled, seen, handoff)

        def glide(element: dict[str, Any], seconds_left: float) -> bool:
            if halted():
                return False
            if store is None:
                seen["pointer"] = {"status": "unavailable", "reason": "no_window_number"}
                return True
            seen["label"] = _action_label(spec, element)
            if not all(isinstance(element.get(k), (int, float)) for k in ("x", "y", "w", "h")):
                self._hide_pointer()
                seen["pointer"] = {"status": "hidden", "reason": "element_bounds_unread"}
                return True
            point = (element["x"] + element["w"] / 2, element["y"] + element["h"] / 2)
            seen["target"] = point
            try:
                pointer = self._pointer_for(session)
                facts = pointer.approach(self._ids(session)[0], point, halted, seconds_left)
            except Exception as exc:  # noqa: BLE001 - the action goes on without its pointer
                seen["pointer"] = {"status": "unavailable", "problem": f"{type(exc).__name__}: {exc}"}
                return True
            if facts is None:
                return False
            seen.update(pointer=facts, aimed=pointer)
            return not halted()

        def on_dispatch():
            if 'label' in seen:
                self._mark(session, seen['label'], point_pt=seen.get('target'), target_seq=seen.get('target_seq'))
            pointer = seen.get('aimed')
            if pointer is not None:
                try:
                    pointer.press()
                    pointer.release()
                except Exception:  # noqa: BLE001 - the native attempt already stands
                    pass

        def guard():
            problem = self._binding(session, cancelled, deadline)
            if problem:
                return problem
            if store is not None:
                with store.cond:
                    if store.stop:  # a withheld picture alone stops only a watch, which needs a held frame
                        return 'stream_unavailable'
                    if watching:
                        if self._clock() >= watch_latest_dispatch:
                            return 'watch_budget_exhausted'
                        if store.mapping_epoch != epoch or not _watch_fits(store.frame, rect):
                            return 'watch_baseline_unavailable'
                        store.watch = frames.Watch(self._bridge, rect, store.frame)
            if self._clock() >= deadline:
                return 'budget_exhausted'
            if cancelled():
                return 'cancelled'
            if halted():
                return 'input_held'
            return ''

        def hold_reason():
            if halted():
                return 'cancelled' if cancelled() else 'input_held'
            return ''

        def admit():
            if problem := self._lapsed(session, cancelled, effect_deadline, watching, epoch) or hold_reason():
                return problem
            answer = step(deadline=time.monotonic() + max(0.0, effect_deadline - self._clock()))
            if answer != '':
                seen['stop'] = answer
                return answer
            return self._admitted(session, cancelled, effect_deadline, watching, epoch) or hold_reason()

        def dispatch_guard():
            # Local facts only: a call into another process here would come after the element's last read.
            if problem := self._lapsed(session, cancelled, effect_deadline, watching, epoch) or hold_reason():
                return problem
            # Samples queued during host admission or the retained-element read are still before dispatch.
            if watching:
                if self._clock() >= watch_latest_dispatch:
                    return 'watch_budget_exhausted'
                store.watch.boundary = self._bridge.host_now()
            if self.preview_action is not None and store is not None:
                # Keep the label after a repaint; put a ring only on the frame present at dispatch.
                with store.cond:
                    seen['target_seq'] = store.seq
            seen['at_dispatch'] = True
            return ''

        self._pump(0)
        problem = self._binding(session, cancelled, deadline)
        problem = self._revoked(session) or problem
        if problem:
            return _refusal(problem, 'Window action not admitted.', dispatched=False), None
        gates = {'before_action': glide, 'guard': guard, 'admit': admit, 'dispatch_guard': dispatch_guard,
                 'on_dispatch': on_dispatch, 'cancelled': halted, 'strict_walk': check is not None,
                 **({'check_context': check} if check is not None else {})}
        if context_evidence is not None:
            gates['context_evidence'] = context_evidence
        if raw.get('modal_tracking'):  # this call's own word; the native action judges the element it is about to act on
            gates['modal_tracking'] = raw['modal_tracking']
        now = self._clock()
        effect_deadline = min(deadline, now + 3.0)
        left = effect_deadline - now
        receipt: dict[str, Any] = {}
        try:
            try:
                if store is None:
                    receipt = session['held'].act(spec['do'], spec['select'], max_nodes=MAX_NODES,
                                                  deadline=effect_deadline, now=self._clock, **gates)
                else:
                    receipt = self._native.op_act(pid, spec['do'], {**spec['select'], 'window': self._ids(session)[0]},
                                                  max_nodes=MAX_NODES, timeout_ms=int(left * 1000), ax=self._accessibility(),
                                                  **gates)
            except Exception as exc:  # after the final local check an exception cannot prove that AX did not act
                at_dispatch = seen.get('at_dispatch')
                receipt = _refusal('native_error', str(exc), dispatched=None if at_dispatch else False,
                                   action_outcome='unknown' if at_dispatch else 'not_sent')
            receipt = {'route': 'accessibility', **mac_input.with_refusal(receipt)}
            if seen.get('stop') and receipt.get('dispatched') is False and receipt.get('reason') == seen['stop']:
                receipt.update(_stop_refusal(seen['stop'], dispatched=False), route='accessibility')
            if 'pointer' in seen:
                receipt['pointer'] = seen['pointer']
            receipt['ok'] = receipt.get('ok') is True
            self._after_hold(session, cancelled, seen, receipt, refused=receipt.get('dispatched') is False)
            if not watching or receipt.get('dispatched') is False:
                return receipt, None
            try:
                evidence, data = self._finish_watch(session, watching, cancelled, deadline)
            except Exception as exc:  # never lose the dispatch receipt to an observation failure
                evidence, data = {'reason': 'watch_failed', 'error': str(exc)}, None
            return {**receipt, 'watch': evidence, 'image': data is not None}, data
        finally:
            if store is not None:
                with store.cond:
                    store.watch = None
            if receipt.get('dispatched') is not False:  # sent, or nothing proves that it was not
                self._retire_images(session)
            elif 'aimed' in seen:
                self._hide_pointer()  # only the approach was shown

    def _finish_watch(self, session, watching, cancelled, deadline):
        store, bridge = session['store'], self._bridge
        returned = bridge.host_now()
        until = min(deadline, self._clock() + watching['wait_ms'] / 1000)
        while not cancelled() and not store.stop and not store.watch.problem:
            left = until - self._clock()
            if left <= 0:
                break
            self._pump(min(0.05, left))
        with store.cond:
            watch, store.watch = store.watch, None
            cutoff = bridge.host_now()
        if cancelled():
            return {'reason': 'cancelled'}, None
        evidence, data = watch.render(returned, cutoff)
        bridge.pump(0)
        problem = self._binding(session, cancelled, deadline)
        # A picture leaves only under the grants held now. Both questions can block: local facts are read last.
        bridge.pump(0)
        problem = self._revoked(session) or problem
        problem = problem or self._lapsed(session, cancelled, deadline)
        with store.cond:
            if problem or store.stop or store.withheld or watch.epoch != store.mapping_epoch:
                return {'reason': problem or 'stream_or_geometry_changed'}, None
        return evidence, data

    def click(self, raw, cancelled=lambda: False, *, step=None):
        session, refusal, handoff = self._admit(raw, dispatch="not_sent")
        if refusal:
            return refusal, None
        controller = session["controller"]
        if controller is None:
            return self._no_pictures(dispatch="not_sent"), None
        args = {key: value for key, value in raw.items() if key != "session_id"}
        if not controller.click_args(args):
            return _refusal("bad_option", "Use session_id, click_frame from its frame, numeric x and y in that PNG and, if needed, "
                            "modal_tracking 'never' or 'allow'.", dispatch="not_sent"), None
        step = _stop_check(step)
        if reason := stops.unavailable(step):  # before anything moves: not even the pointer sets off
            return _stop_refusal(reason, dispatch="not_sent"), None
        self._pump(0)
        seen: dict[str, Any] = {}
        image = None
        if self.preview_action is not None:
            with session["store"].cond:
                image = controller.image
        facts: dict[str, Any] = {}
        try:
            facts = controller.click(args, self._halted(session, cancelled, seen, handoff), step)
        finally:
            if facts.get("dispatch") != "not_sent":  # sent, or nothing proves that it was not
                self._retire_images(session)
        if facts.get("dispatch") != "not_sent":
            if image is not None and isinstance(image[-1], str) and secrets.compare_digest(image[-1], args["click_frame"]):
                self._mark(session, "click", pixel=(args["x"], args["y"]), image=image)
        self._after_hold(session, cancelled, seen, facts, refused=facts.get("dispatch") == "not_sent")
        return mac_input.with_refusal(facts), None

    @staticmethod
    def _no_pictures(**extra: Any) -> dict[str, Any]:
        return _refusal("capture_disabled", "this session was begun with capture='none' and holds no picture of its window: "
                        "read it with window_tree, or begin one with capture='image'", **extra)

    # -- reading the held window's Accessibility tree ---------------------------------------------------------------

    def _tree(self, session, cancelled, deadline, *, text_limit=semantic.WINDOW_TEXT_LIMIT, clipped_text=None):
        self._pump(0)
        problem = self._binding(session, cancelled, deadline)
        if problem:
            return _refusal(problem, 'No live target for this read.')
        left, same = min(3.0, deadline - self._clock()), True
        private = {'clipped_text': clipped_text} if clipped_text is not None else {}
        if session['capture'] == 'none':
            tree = session['held'].read(max_nodes=MAX_NODES, text_limit=text_limit,
                                        deadline=self._clock() + left, now=self._clock, **private)
        else:
            window_id, pid = self._ids(session)
            tree = self._native.op_tree(pid, window=window_id, max_nodes=MAX_NODES, include_web=True, text_limit=text_limit,
                                        timeout_ms=int(left * 1000), ax=self._accessibility(), **private)
            same = not tree.get('ok') or (tree.get('pid'), tree.get('window_id')) == (pid, window_id)
        problem = self._binding(session, cancelled, deadline)
        if problem in ('', 'budget_exhausted'):  # the window is confirmed: a late read stands, its caller judges time
            problem = '' if same else 'wrong_window'
        if problem:
            return _refusal(problem, 'Cannot confirm the same window after this read.')
        return mac_input.with_refusal(tree)

    def _view(self, session, tree, base):
        if 'history' not in session:
            session['history'] = load_capture('window_changes.py').TreeHistory()
        return session['history'].present(tree, base=base,
                                          shape=(session['session_id'], MAX_NODES, True, semantic.WINDOW_TEXT_LIMIT))

    def window_tree(self, raw, cancelled=lambda: False):
        if _unknown(raw, ('session_id', 'base')) or not isinstance(raw.get('base', ''), str):
            return _refusal('bad_option', 'Use session_id and optionally the last revision as base.'), None
        session, refusal = self._usable(raw)
        if refusal:
            return refusal, None
        tree = self._tree(session, cancelled, self._clock() + 4)
        if not tree.get('ok'):
            return tree, None
        view = self._view(session, tree, raw.get('base', ''))
        return {**view, 'session_id': session['session_id'], 'ok': True}, None

    def computer_execute(self, raw, cancelled=lambda: False, *, step=None):
        """A bounded program of reads and actions; each action's effect is checked against ``step`` (this tools/call's
        host Stop check) just before it is made, and a program that acts is refused whole when the call has none."""
        if (_unknown(raw, ('session_id', 'steps', 'timeout_ms', 'base', 'watch_step', 'watch'))
                or not isinstance(raw.get('base', ''), str)):
            return _refusal('bad_option', 'Expected a window program.'), None
        session, refusal = self._usable(raw)
        if refusal:
            return refusal, None
        budget, steps, watched = raw.get('timeout_ms', 8000), raw.get('steps'), raw.get('watch_step')
        actions = [i for i, item in enumerate(steps) if isinstance(item, dict) and item.get('op') in program.AX_ACTIONS
                   ] if isinstance(steps, list) else []
        if type(budget) is not int or not 100 <= budget <= 15000:
            return _refusal('bad_option', 'timeout_ms must be 100..15000.'), None
        if actions and not session['input']:
            return _refusal('input_disabled', 'this session only reads: begin one with input:true for a program that acts'), None
        held, handoff = self._handoff(session) if actions else (False, None)  # one look: the program's admission
        if held:
            return self._handed_over(), None
        store = session['store']
        if 'watch' in raw or 'watch_step' in raw:
            if store is None:
                return self._no_pictures(), None
            if not (frames.region(raw.get('watch')) and type(watched) is int and watched in actions):
                return _refusal('bad_option', 'watch_step must index an action, with a valid watch region.'), None
            if semantic.AX_SETTLE_MS + raw['watch']['wait_ms'] >= budget:
                return _refusal('bad_option', 'Leave time for the AX action and readback before the extra watch wait.'), None
            with store.cond:
                if not _watch_fits(store.frame, frames.region(raw['watch'])):
                    return _refusal('bad_option', 'Get a frame first and choose a region inside it.'), None
        step = _stop_check(step)
        if actions and (reason := stops.unavailable(step)):  # a program that acts runs whole or not at all
            return _stop_refusal(reason), None
        deadline = self._clock() + budget / 1000

        def picture():  # which run of unbroken pictures a watch belongs to
            return (store.discards, store.mapping_epoch) if store else None

        began, image, receipts, prior, rechecks = picture(), None, [], None, 0
        prior_clipped = {} if actions else None
        seen: dict[str, Any] = {}
        # A program that acts stops at its next step once the person watching takes the window over, and never resumes,
        # even when they give it back before that step; one that only reads goes on, since nothing of it reaches the
        # window.
        stop = self._halted(session, cancelled, seen, handoff) if actions else cancelled

        def read():
            nonlocal prior
            if prior_clipped is not None:
                prior_clipped.clear()
            prior = self._tree(session, cancelled, deadline, text_limit=semantic.PROGRAM_TEXT_LIMIT,
                               clipped_text=prior_clipped)
            return prior

        def act(index, action):
            nonlocal image
            if index == watched:
                if picture() != began:
                    return _refusal('watch_baseline_changed', 'Observe the resized or replaced frame.', dispatched=False)
                action = {**action, 'watch': raw['watch']}

            spec = steps[index]
            evidence = {'clipped_text': {}}

            def recheck(frame):
                nonlocal rechecks
                rechecks += 1
                return program.recheck(spec, prior, frame, evidence=evidence, prior_clipped=prior_clipped)

            # The action reads the hold itself under the program's admission (and says input_held); a hold this
            # program saw earlier ends it too.
            receipt, data = self.act({**action, 'session_id': session['session_id']},
                                     lambda: cancelled() or bool(seen.get('held')), deadline=deadline, check=recheck,
                                     handoff=handoff, step=step, context_evidence=evidence)
            receipts.append(receipt)
            if receipt.get('reason') == 'input_held' and receipt.get('dispatched') is False:
                seen['held'] = True
            if data is not None:
                image = data
            return receipt

        try:
            result, tree = program.run(
                steps, read=read, act=act, cancelled=stop, deadline=deadline, pump=self._pump)
            if seen.get('held') and result.get('reason') in ('cancelled', 'action_refused') and not cancelled():
                handed = self._handed_over(held=self._held(session))
                result.update(reason='input_held', error=handed['error'], input_held=handed['input_held'])
                last = result['receipts'][-1] if result.get('receipts') else {}
                if last.get('reason') == 'cancelled' and last.get('native', {}).get('dispatched') is False:
                    last['reason'] = 'input_held'
            elif actions and self._held(session):
                result['input_held'] = True
            result['rechecks'] = rechecks
            if tree and tree.get('ok') and 'base' in raw and not cancelled():
                result['view'] = self._view(session, semantic.public_window_tree(tree), raw['base'])
            if image is not None:
                changed = self._binding(session, cancelled, deadline)
                self._pump(0)
                revoked = self._revoked(session)
                ended = self._lapsed(session, cancelled, deadline)  # the permission read can block too
                if revoked or changed or ended or store.stop or picture() != began:
                    image = None
                    result['image_withheld'] = revoked or ended or 'window_or_stream_changed_or_budget_ended'
            return {**result, 'session_id': session['session_id'], 'image': image is not None}, image
        except Exception as exc:  # even a failed projection cannot erase the action receipts
            return _refusal('program_error', str(exc), actions=receipts), None

    # -- what the person watching points at -------------------------------------------------------------------------

    def preview_locate(self, session_id, record, shown, rgb, point, cancelled=lambda: False):
        """The control the viewer's shown frame has at ``point`` (that frame's pixels) -> an answer. Main thread; it
        reads only, and leaves the session's click token, pointer and input as they were.

        Compare the selected frame and a settled live frame at the control and its containing item. A preceding AX
        observation can bind that match to the selected frame. Otherwise only a current observation can be named:
        the picture and the point stay the ones the viewer chose."""
        wim = self._window_input()
        until = self._clock() + LOCATE_S
        session = self._sessions.get(session_id)
        if session is None or session is not record or session["store"] is None or self._over(session):
            return {"ok": False, "reason": "session_ended"}
        if cancelled():
            return {"ok": False, "reason": "cancelled"}
        mapping, problem = self._shown_mapping(session, shown)
        if problem:
            return {"ok": False, "reason": problem}
        sx, sy, sw, sh = mapping[0]
        px, py = point
        if not (sx <= px < sx + sw and sy <= py < sy + sh):
            return {"ok": False, "reason": "point_outside_content"}
        observations = wim.observations
        at = observations.pixel_point(point, *mapping)  # where a click on this pixel would press
        controller = session['controller']
        basis = getattr(getattr(controller, 'evidence', None), 'issued', None)
        # The issued tree describes one immutable sample, even after its click token is spent.
        # Preview supplies that session's unambiguous shown PNG; an equal-looking sample is still another frame.
        key = (shown.seq, shown.discards, mapping[0], tuple(shown.size), shown.epoch)
        if (basis is not None and (basis.tree.closed or self._clock() >= basis.until
                or controller.bounds != mapping[1] or basis.key != key)):
            basis = None

        def read_point(deadline):
            if cancelled() or self._clock() >= deadline:
                raise wim.Unresolved('cancelled' if cancelled() else 'view_unproven', '')
            try:
                bound = self._element(session, deadline, cancelled)
            except (session.get('ax_refusal') or ()) as exc:
                raise wim.Unresolved(exc.reason, '') from None
            if cancelled():
                raise wim.Unresolved('cancelled', '')
            if bound is None:
                trust = self._trusted()
                reason = ('accessibility_untrusted' if trust is False else
                          'accessibility_unavailable' if trust is None else 'ax_window_unavailable')
                raise wim.Unresolved(reason, '')
            ax, window = bound
            if reason := wim._grant_reason(ax):
                raise wim.Unresolved(reason, '')
            if basis is not None and (self._clock() >= basis.until or not basis.tree.same_window(ax, window)):
                raise wim.Unresolved('ax_frame_unproven', '')
            hit = wim.resolve_point(ax, window, at, deadline=deadline, cancelled=cancelled, now=self._clock,
                                    require_action=None, issued=basis, prefer_press=True)
            return ax, hit

        def same_mapping():
            again, problem = self._shown_mapping(session, shown)
            if problem or again != mapping:
                raise wim.Unresolved(problem or 'mapping_changed', '')

        try:
            ax, hit = read_point(min(until - PROOF_S, self._clock() + wim.AX_BUDGET_S))
            try:
                facts = hit['facts']
                control = self._shown_control(facts, facts['frame'], mapping, shown.size) if hit['depth'] else None
                if hit['depth'] and control is None:
                    raise wim.Unresolved('view_unproven', '')
                box, scope = (tuple(control['bounds']), 'element') if control else ((px, py, 1, 1), 'pixel')
                row = hit['context_frame']
                context = self._shown_control({}, row, mapping, shown.size) if row is not None else None
                if row is not None and context is None:
                    raise wim.Unresolved('view_unproven', '')
                context_box = tuple(context['bounds']) if context is not None else None
                same_mapping()
                proven, anchor = self._shown_proof(session, shown, rgb, box, until, cancelled, context=context_box)
                evidence = {**anchor, 'scope': scope, 'box': list(box), 'pressable': hit['press_depth'] is not None,
                            'path': [str(role)[:64] for role in hit['path'][-12:]]}
                if not proven:
                    reason = 'cancelled' if cancelled() else _PROOF_REASONS.get(anchor.get('anchor'), 'view_unproven')
                    raise wim.Unresolved(reason, '', evidence=evidence)
                last_ax, last = read_point(min(until, self._clock() + wim.AX_BUDGET_S))
                try:
                    if (not observations.equal(last_ax, hit['ref'], last['ref'])
                            or hit['press_depth'] != last['press_depth'] or hit['row_context'] != last['row_context']
                            or [wim.signature(f) for f in hit['levels']] != [wim.signature(f) for f in last['levels']]):
                        raise wim.Unresolved('target_changed', '')
                    same_mapping()
                    if reason := wim._grant_reason(last_ax):
                        raise wim.Unresolved(reason, '')
                    observed_at_ms = time.time_ns() // 1_000_000
                finally:
                    last_ax.CFRelease(last['ref'])
                store = session['store']
                with store.cond:
                    settled = (store.stop is None and store.frame is not None and store.discards == shown.discards
                               and store.seq == anchor['live_seq'] and store.frame['seq'] == store.seq)
                if cancelled() or not settled or self._clock() >= until:
                    raise wim.Unresolved('cancelled' if cancelled() else 'view_unproven', '')
                if basis is not None:
                    return {'ok': True, 'control': control, 'evidence': {**evidence, 'basis_seq': basis.key[0]}}
                observation = {'control': control, 'observed_at_ms': observed_at_ms, 'live_seq': anchor['live_seq']}
                if context_box is not None:
                    observation['context_bounds'] = list(context_box)
                return {'ok': True, 'control': None, 'observation': observation, 'evidence': evidence}
            finally:
                ax.CFRelease(hit['ref'])
        except wim.Unresolved as unresolved:
            answer = {'ok': False, 'reason': unresolved.reason}
            if 'evidence' in unresolved.facts:
                answer['evidence'] = unresolved.facts['evidence']
            if unresolved.reason == 'point_ambiguous':
                named = (self._shown_control(cand, cand.get('rect_pt'), mapping, shown.size)
                         for cand in unresolved.facts.get('candidates') or [] if isinstance(cand, dict))
                answer['candidates'] = [cand for cand in named if cand is not None]
            return answer

    def _shown_mapping(self, session, shown):
        """((content rect in the shown frame's pixels, the window's live bounds), '') while the live stream still maps
        its pixels as the shown frame did; else (None, why not)."""
        store = session["store"]
        with store.cond:
            frame = store.frame
            if store.stop is not None or frame is None:
                return None, "stream_unavailable"
            live = (store.discards, frame["mapping_epoch"], (frame["width"], frame["height"]))
            reported = dict(frame["reported"])
            del frame
        if live != (shown.discards, shown.epoch, tuple(shown.size)):
            return None, "mapping_changed"
        try:
            bounds = self._bridge.input_bounds(*self._ids(session))
        except Exception:  # noqa: BLE001 - a window that cannot be placed has no point to name
            bounds = None
        if bounds is None or len(bounds) != 4 or not (bounds[2] > 0 and bounds[3] > 0):
            return None, "window_geometry_unavailable"
        wim, (width, height) = self._window_input(), shown.size
        then = wim.pixel_rect({"reported": shown.reported, "width": width, "height": height}, bounds)
        now = wim.pixel_rect({"reported": reported, "width": width, "height": height}, bounds)
        if then is None or now is None:
            return None, "window_geometry_unavailable"
        if then != now:
            return None, "mapping_changed"
        return (then, tuple(bounds)), ""

    @staticmethod
    def _shown_control(facts, frame_pt, mapping, size):
        """An element as the viewer is told it: its names and its rectangle in the shown frame's pixels, clipped to the
        window's content there -> {role, label, identifier, bounds: [x, y, w, h]}, or None when none of it shows."""
        if not (isinstance(frame_pt, (list, tuple)) and len(frame_pt) == 4):
            return None
        try:
            fx, fy, fw, fh = (float(value) for value in frame_pt)
        except (TypeError, ValueError):
            return None
        (sx, sy, sw, sh), (ox, oy, w, h) = mapping
        x0, y0 = sx + (fx - ox) * sw / w, sy + (fy - oy) * sh / h
        x1, y1 = x0 + fw * sw / w, y0 + fh * sh / h
        x0, y0, x1, y1 = max(x0, sx, 0.0), max(y0, sy, 0.0), min(x1, sx + sw, size[0]), min(y1, sy + sh, size[1])
        if not all(math.isfinite(value) for value in (x0, y0, x1, y1)):
            return None
        left, top, right, bottom = math.floor(x0), math.floor(y0), math.ceil(x1), math.ceil(y1)
        if right <= left or bottom <= top:
            return None
        raw = facts.get('raw')
        label = (raw[2] or raw[3]) if raw is not None else (None if facts.get('label_chars') else facts.get('label'))
        names = {'role': facts.get('role'), 'label': label, 'identifier': facts.get('identifier')}
        text = {key: value if isinstance(value, str) and 0 < len(value) <= _LOCATE_TEXT[key]
                and value.isprintable() else None for key, value in names.items()}
        return {**text, "bounds": [int(left), int(top), int(right - left), int(bottom - top)]}

    def _shown_proof(self, session, shown, rgb, box, until, cancelled, *, context=None):
        """Whether one settled live frame of the shown frame's mapping shows, in ``box``, the pixels the viewer was
        served there -> (ok, facts). The newest frame is compared first; while it differs, the frames after it are, up
        to ``PROOF_FRAMES`` of them and ``PROOF_S`` long, so a caret blinking inside the control does not hide it. A
        frame replaced while its pixels are copied proves nothing, and the newer one is compared instead."""
        store, bridge = session["store"], self._bridge
        width, height = shown.size
        areas = [('element', box)] + ([('context', context)] if context is not None and context != box else [])
        pixels = self._window_input().observations
        want = {part: pixels.crop_bytes(area, rgb, {'box': (0, 0, width, height)}) for part, area in areas}
        if any(want[part] is None or len(want[part]) != 3 * area[2] * area[3] for part, area in areas):
            return False, {'anchor': 'short_copy'}
        mapping = (shown.discards, shown.epoch, tuple(shown.size))
        pool = getattr(bridge, "pool", None)
        compared: set[int] = set()
        last: dict[str, Any] = {"anchor": "no_live_frame"}
        give_up = min(until, self._clock() + PROOF_S)
        while True:
            with store.cond:
                frame = dict(store.frame) if store.frame else None
                stopped, discards, seq = store.stop is not None, store.discards, store.seq
            if stopped or frame is None:
                return False, {"anchor": "no_live_frame"}
            if (discards, frame["mapping_epoch"], (frame["width"], frame["height"])) != mapping:
                return False, {"anchor": "mapping_changed"}
            if frame["seq"] == seq and seq not in compared:
                try:
                    with pool() if pool is not None else contextlib.nullcontext():
                        live = {part: bridge.crop_rgb(frame['buffer'], area) for part, area in areas}
                except Exception as exc:  # noqa: BLE001 - pixels that cannot be copied prove nothing
                    return False, {"anchor": "copy_failed", "problem": type(exc).__name__}
                frame = None
                with store.cond:  # what the stream did while the pixels were copied
                    settled = (store.stop is None and store.discards == discards and store.seq == seq
                               and store.frame is not None and store.frame["seq"] == seq)
                if settled:
                    compared.add(seq)
                    mismatch = next((part for part, _area in areas if live[part] != want[part]), None)
                    if mismatch is None:
                        return True, {"anchor": "unchanged", "live_seq": seq, "frames_compared": len(compared)}
                    last = {"anchor": "changed", "anchor_part": mismatch, "live_seq": seq, "frames_compared": len(compared)}
                    if len(compared) >= PROOF_FRAMES:
                        return False, last
                elif last.get("anchor") != "changed":
                    last = {"anchor": "unsettled", "live_seq": seq}
                live = None
            frame = None
            if cancelled() or self._clock() >= give_up:
                return False, last
            bridge.pump(min(0.02, max(0.0, give_up - self._clock())))  # the stream's own end on this thread
            with store.cond:
                if store.stop is None and store.seq == seq:
                    store.cond.wait(min(0.03, max(0.0, give_up - self._clock())))
