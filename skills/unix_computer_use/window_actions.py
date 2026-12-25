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
"""

from __future__ import annotations

import importlib.util
import pathlib
import time
from typing import Any

ACT_OPTIONS = ("session_id", "do", "select", "text", "watch", "modal_tracking")
ACT_SELECT = ("role", "label", "identifier", "nth", "include_web")  # the window is the session's own
MAX_NODES = 2000  # of one tree read or one action's search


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


def _watch_fits(frame, rect):
    x, y, width, height = rect
    return frame is not None and x + width <= frame['width'] and y + height <= frame['height']


class ActionMixin:
    """The acting half of ``macos_stream.WindowSessions`` (the module docstring's contract)."""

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
        self._pump(0)  # process queued stream events before the final grant read
        problem = self._revoked(session) or problem
        return problem or self._lapsed(session, cancelled, deadline, watching, epoch)

    def act(self, raw, cancelled=lambda: False, *, deadline=None, check=None, step=None, context_evidence=None):
        """One semantic action of one element of the session's window through its own Accessibility interface, the
        pointer setting off to it first. The receipt is ``macos_native.op_act``'s, with ``route`` and ``pointer``
        beside it. ``check`` sees the native action's last whole walk and admits it with an empty string. ``step`` is
        the host's Stop check for this tools/call: the window, the grants, a second walk, the retained element reads
        and the local dispatch check follow its answer; without it no action is made."""
        session, refusal = self._usable(raw, acting=True, dispatched=False)
        if refusal:
            return refusal, None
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

        def glide(element: dict[str, Any], seconds_left: float) -> bool:
            if cancelled():
                return False
            if store is None:
                seen["pointer"] = {"status": "unavailable", "reason": "no_window_number"}
                return True
            if not all(isinstance(element.get(k), (int, float)) for k in ("x", "y", "w", "h")):
                self._hide_pointer()
                seen["pointer"] = {"status": "hidden", "reason": "element_bounds_unread"}
                return True
            point = (element["x"] + element["w"] / 2, element["y"] + element["h"] / 2)
            try:
                pointer = self._pointer_for(session)
                facts = pointer.approach(self._ids(session)[0], point, cancelled, seconds_left)
            except Exception as exc:  # noqa: BLE001 - the action goes on without its pointer
                seen["pointer"] = {"status": "unavailable", "problem": f"{type(exc).__name__}: {exc}"}
                return True
            if facts is None:
                return False
            seen.update(pointer=facts, aimed=pointer)
            return not cancelled()

        def on_dispatch():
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
            return 'cancelled' if cancelled() else ''

        def admit():
            if problem := self._lapsed(session, cancelled, effect_deadline, watching, epoch):
                return problem
            answer = step(deadline=time.monotonic() + max(0.0, effect_deadline - self._clock()))
            if answer != '':
                seen['stop'] = answer
                return answer
            return self._admitted(session, cancelled, effect_deadline, watching, epoch)

        def dispatch_guard():
            # Local facts only: a call into another process here would come after the element's last read.
            if problem := self._lapsed(session, cancelled, effect_deadline, watching, epoch):
                return problem
            # Samples queued during host admission or the retained-element read are still before dispatch.
            if watching:
                if self._clock() >= watch_latest_dispatch:
                    return 'watch_budget_exhausted'
                store.watch.boundary = self._bridge.host_now()
            seen['at_dispatch'] = True
            return ''

        self._pump(0)
        problem = self._binding(session, cancelled, deadline)
        problem = self._revoked(session) or problem
        if problem:
            return _refusal(problem, 'Window action not admitted.', dispatched=False), None
        gates = {'before_action': glide, 'guard': guard, 'admit': admit, 'dispatch_guard': dispatch_guard,
                 'on_dispatch': on_dispatch, 'strict_walk': check is not None, 'cancelled': cancelled,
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
        bridge.pump(0)
        # A picture leaves only under the grants held now. Both questions can block: local facts are read last.
        problem = self._revoked(session) or problem
        problem = problem or self._lapsed(session, cancelled, deadline)
        with store.cond:
            if problem or store.stop or store.withheld or watch.epoch != store.mapping_epoch:
                return {'reason': problem or 'stream_or_geometry_changed'}, None
        return evidence, data

    def click(self, raw, cancelled=lambda: False, *, step=None):
        """Perform at most one Accessibility press on the control shown by a served image."""
        session, refusal = self._usable(raw, acting=True, dispatch="not_sent")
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
        facts: dict[str, Any] = {}
        try:
            facts = controller.click(args, cancelled, step)
        finally:
            if facts.get("dispatch") != "not_sent":  # sent, or nothing proves that it was not
                self._retire_images(session)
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

            receipt, data = self.act({**action, 'session_id': session['session_id']}, cancelled, deadline=deadline,
                                     check=recheck, step=step, context_evidence=evidence)
            receipts.append(receipt)
            if data is not None:
                image = data
            return receipt

        try:
            result, tree = program.run(
                steps, read=read, act=act, cancelled=cancelled, deadline=deadline, pump=self._pump)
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
