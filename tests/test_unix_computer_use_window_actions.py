"""A held macOS window acted on through its own Accessibility interface: address, target and Stop at dispatch.

The shipped path runs for real: the server's ``dispatch``, ``WindowSessions``, ``HeldWindow``, ``act_in_window``, the
skill's per-call Stop check (``window_stop``) and the host's own loopback listener (``BrowserGuard``). Stand-ins: the
ctypes Accessibility surface (``FakeAX`` over two synthetic windows) and, outside the recorded-Stop tests, the task's
Stop state. Nothing here reads the desktop, asks for a permission, captures, starts a stream or sends input. A real
``AXUIElement``, an open native menu and ScreenCaptureKit itself stay with the native check.
"""
from __future__ import annotations

import contextlib
import functools
import json
import threading
import time
from types import SimpleNamespace

import pytest

from ouroboros import cancel_intents, mcp_browser_guard, mcp_task_session
from ouroboros.cancel_stop_observation import live_stop_reason
from ouroboros.task_results import write_task_result
from ouroboros.tools.registry import ToolContext
from tests._unix_window_fakes import SKILL, TIMEOUT, FakeAX, _load

SAVE = {"identifier": "save"}
PRESS_SAVE = {"op": "press", "select": SAVE, "expect": {"select": {"label": "Saved"}, "state": "present"}}
PRESS_COUNT = {"op": "press", "select": {"identifier": "count"}, "expect": {"select": {"label": "Counted"}, "state": "present"}}
OPEN_FORMAT = {"op": "press", "select": {"role": "PopUpButton", "label": "Format"},
               "expect": {"select": {"label": "Bold"}, "state": "present"}}
NOW, WRAP_UP = cancel_intents.STOP_POLICY_IMMEDIATE, cancel_intents.STOP_POLICY_FINALIZE
CASCADE, SINGLE = cancel_intents.SCOPE_CASCADE, cancel_intents.SCOPE_SINGLE


def notes() -> dict:
    """Two windows of one application with the same controls: only the address tells them apart."""
    nodes = {}
    for window, title in (("draft", "Draft"), ("archive", "Archive")):
        controls = {
            "save": {"role": "AXButton", "title": "Save", "actions": ["AXPress", "AXShowMenu"], "after_press": {"title": "Saved"}},
            "format": {"role": "AXPopUpButton", "title": "Format", "actions": ["AXPress", "AXShowMenu"]},
            "count": {"role": "AXMenuItem", "title": "Word Count", "actions": ["AXPress"], "after_press": {"title": "Counted"}},
            "name": {"role": "AXTextField", "title": "Name", "value": "old", "settable": True},
        }
        nodes[window] = {"role": "AXWindow", "title": title, "children": [f"{window}.{key}" for key in controls]}
        nodes.update({f"{window}.{key}": {"identifier": key, "enabled": True, **node} for key, node in controls.items()})
    return nodes


def family(root) -> ToolContext:
    """Running tasks ``root`` > ``parent`` > ``child`` beside ``sibling``, and the child's own context."""
    for task_id, parent in (("root", ""), ("parent", "root"), ("child", "parent"), ("sibling", "root")):
        under = {"parent_task_id": parent, "delegation_role": "subagent"} if parent else {}
        write_task_result(root, task_id, "running", root_task_id="root", **under)
    ctx = ToolContext(repo_dir=root, drive_root=root)
    ctx.task_id, ctx.root_task_id = "child", "root"
    return ctx


class WindowAX(FakeAX):
    """``FakeAX`` plus what a held window also asks: whether two references are one element. ``on_read`` runs before
    each read of an element's attributes, so a test can change the world between two reads of one action."""

    def __init__(self, nodes, **kwargs):
        super().__init__(nodes, **kwargs)
        self.on_read = lambda el: None
        self.takes_selection = True

    def same_element(self, left, right):
        return left == right

    def select_item(self, el):
        self.sets.append((el, "AXSelected"))
        if self.takes_selection:
            self.nodes[el]["selected"] = True
        return 0

    def multi(self, el, names):
        self.on_read(el)
        return super().multi(el, names)

    @property
    def sent(self) -> list:
        """Every native effect asked of the application."""
        return [*self.performed, *self.sets]


@pytest.fixture(scope="module")
def server():
    return _load("unix_window_actions_server", SKILL / "window_session_server.py")


@pytest.fixture
def host():
    """The host's own Stop listener as a connected skill's session has it: no browser policy, one Stop question."""
    state = SimpleNamespace(stop=lambda: "")
    state.guard = mcp_browser_guard.BrowserGuard(None, browser_policy=False, step_stop=lambda: state.stop())
    yield state
    state.guard.close()


@contextlib.contextmanager
def _windows(server, monkeypatch):
    """One task's sessions over the two windows. ``answer`` is the task's Stop state and ``asked`` keeps how many
    effects had been sent each time ``ask`` read it; the fixture adds ``call``, which gives each call its ``step``."""
    stream = server.load_stream()
    native = stream.capture.load_native()
    ax = WindowAX(notes(), windows=["draft", "archive"], focused="archive")
    for name, value in {"_AX": lambda: ax, "front_app": lambda: {"pid": 99}, "_SETTLE_S": 0,
                        "resolve_target": lambda query: ({"app": query, "pid": 11, "app_id": "test.notes"}, None)}.items():
        monkeypatch.setattr(native, name, value)
    sessions = stream.WindowSessions(native=native, platform="darwin")
    sessions._process_identity = SimpleNamespace(process_birth=lambda pid: ("birth", pid))  # no kernel read
    state = SimpleNamespace(ax=ax, sessions=sessions, asked=[], answer=lambda: "",
                            cancelled=threading.Event(), frames=stream.frames)

    def ask():
        state.asked.append(len(ax.sent))
        return state.answer()

    def begin(**options):
        facts = state.call("begin", **{"app": "Notes", "window": "Draft", "capture": "none", "input": True, **options})
        assert facts["ok"] is True, facts
        return facts["session_id"]

    state.ask, state.begin = ask, begin
    yield state
    sessions.shutdown()
    assert ax.balanced(), f"every reference is released once: {ax.retained}"


@pytest.fixture
def desk(server, host, monkeypatch):
    """Each call's ``step`` is the shipped one, asking the host's own loopback listener."""
    with _windows(server, monkeypatch) as state:
        for name, value in host.guard.environment().items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(server.stops, "_WAIT_S", 5.0)  # a loaded runner must not read as an unreadable Stop

        def call(name, **arguments):
            with host.guard.bind_step_call() as meta:
                step = server.stops.step_stop(meta)
                return server.dispatch(state.sessions, name, arguments, state.cancelled.is_set, step)[0]

        monkeypatch.setattr(host, "stop", state.ask)
        state.guard, state.call = host.guard, call
        yield state


@pytest.fixture
def local(server, monkeypatch):
    """The same windows with each call's ``step`` answered here: no listener, no socket."""
    with _windows(server, monkeypatch) as state:
        def step(*, deadline=None):
            return state.ask()

        state.call = lambda name, **arguments: server.dispatch(
            state.sessions, name, arguments, state.cancelled.is_set, step)[0]
        yield state


# --- address -----------------------------------------------------------------------------------------------------


def test_an_action_reaches_the_bound_window_whatever_its_title_or_order_became(desk):
    session = desk.begin()
    desk.ax.nodes["draft"]["title"], desk.ax.nodes["archive"]["title"] = "Draft 2", "Draft"  # the old name moved on
    desk.ax.windows.reverse()
    facts = desk.call("act", session_id=session, do="press", select=SAVE)
    assert (facts["ok"], facts["dispatched"], facts["action_outcome"]) == (True, True, "completed"), facts
    assert desk.ax.sent == [("draft.save", "AXPress")] and desk.asked == [0], "one press, asked for just before it"


def test_a_closed_window_is_not_replaced_by_another_that_took_its_title(desk):
    session = desk.begin()
    desk.ax.windows.remove("draft")
    del desk.ax.nodes["draft"]
    desk.ax.nodes["archive"]["title"] = "Draft"
    answers = [desk.call("act", session_id=session, do="press", select=SAVE) for _ in range(2)]
    assert [(facts["reason"], facts["dispatched"]) for facts in answers] == [("window_gone", False), ("session_ended", False)]
    assert desk.ax.sent == [] and desk.asked == []


def test_a_call_names_its_own_session(desk):
    desk.begin()
    archive = desk.begin(window="Archive")
    for named, reason in (({}, "session_required"), ({"session_id": "0" * 32}, "session_mismatch")):
        facts = desk.call("act", **named, do="press", select=SAVE)
        assert (facts["reason"], facts["dispatched"]) == (reason, False), facts
    assert desk.ax.sent == []
    assert desk.call("act", session_id=archive, do="press", select=SAVE)["ok"] is True
    assert desk.ax.sent == [("archive.save", "AXPress")]


# --- target ------------------------------------------------------------------------------------------------------


def test_a_control_that_changed_while_the_host_answered_is_not_pressed(desk):
    session = desk.begin()

    def changed_meanwhile():
        desk.ax.nodes["draft.save"]["title"] = "Delete"
        return ""

    desk.answer = changed_meanwhile
    facts = desk.call("act", session_id=session, do="press", select=SAVE)
    assert (facts["reason"], facts["dispatched"]) == ("element_changed", False), facts
    assert desk.asked == [0] and desk.ax.sent == []


# --- Stop at the effect ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("answer", ["cancelled", "task_cancelled", "operation_already_returned", "stop_unreadable"])
def test_a_stop_at_the_boundary_sends_nothing_and_keeps_the_hosts_reason(desk, answer):
    session = desk.begin()
    desk.answer = lambda: answer
    facts = desk.call("act", session_id=session, do="press", select=SAVE)
    assert facts["reason"] == facts["stop_check"] == answer and facts["dispatched"] is False, facts
    assert desk.asked == [0] and desk.ax.sent == []


def test_a_call_cancelled_after_the_hosts_go_still_sends_nothing(desk):
    session = desk.begin()
    desk.ax.on_read = lambda el: desk.cancelled.set() if desk.asked else None  # during the control's last read
    facts = desk.call("act", session_id=session, do="press", select=SAVE)
    assert facts["reason"] == "cancelled" and "stop_check" not in facts and facts["dispatched"] is False, facts
    assert desk.asked == [0] and desk.ax.sent == []


def test_without_the_hosts_stop_channel_a_window_is_read_and_nothing_acts(desk, monkeypatch):
    session = desk.begin()
    for name in mcp_browser_guard.STOP_ENV_NAMES:
        monkeypatch.delenv(name)
    facts = desk.call("act", session_id=session, do="press", select=SAVE)
    assert facts["reason"] == facts["stop_check"] == "stop_check_unsupported" and facts["dispatched"] is False, facts
    assert desk.call("window_tree", session_id=session)["ok"] is True
    assert desk.asked == [] and desk.ax.sent == []


def test_a_session_begun_without_input_reads_and_does_not_act(desk):
    session = desk.begin(input=False)
    facts = desk.call("act", session_id=session, do="press", select=SAVE)
    assert (facts["reason"], facts["dispatched"]) == ("input_disabled", False), facts
    assert desk.call("window_tree", session_id=session)["ok"] is True
    assert desk.asked == [] and desk.ax.sent == []


def test_the_stop_question_carries_the_authority_of_this_very_tools_call(desk, server):
    """Through the MCP SDK, as the host's client sends it: the live call acts once; the same authority after its call
    ended, or a call without any, makes no effect."""
    import anyio
    from mcp.shared.memory import create_connected_server_and_client_session

    press = {"session_id": desk.begin(), "do": "press", "select": SAVE}

    def call(name, arguments, cancelled, step):
        return server.dispatch(desk.sessions, name, arguments, cancelled.is_set, step)

    async def talk():
        async with create_connected_server_and_client_session(server.build_server(call)) as client:
            with desk.guard.bind_step_call() as meta:
                live = await client.call_tool("act", press, meta=meta)
            return live, await client.call_tool("act", press, meta=meta), await client.call_tool("act", press)

    results = anyio.run(talk)
    facts = [json.loads(result.content[0].text) for result in results]
    assert [result.isError for result in results] == [False, True, True], facts
    assert facts[0]["action_outcome"] == "completed" and desk.ax.sent == [("draft.save", "AXPress")]
    assert [(row["stop_check"], row["dispatched"]) for row in facts[1:]] == [
        ("operation_already_returned", False), ("stop_unreadable", False)]


@pytest.mark.parametrize(("stopped", "scope", "policy", "sent"), [
    ("root", CASCADE, NOW, 0), ("parent", CASCADE, NOW, 0), ("child", SINGLE, NOW, 0),
    ("parent", SINGLE, NOW, 1), ("root", CASCADE, WRAP_UP, 1), ("sibling", CASCADE, NOW, 1)])
def test_only_an_immediate_stop_of_the_task_or_over_its_ancestors_withholds_the_effect(
        desk, tmp_path, stopped, scope, policy, sent):
    """The owner's recorded Stop, read by the host's real callback at the very effect of a grandchild's call."""
    desk.answer = mcp_task_session._step_stop_callback(family(tmp_path), SimpleNamespace(closed=False), lambda: None)
    session = desk.begin()
    cancel_intents.request_cancel(tmp_path, stopped, reason="owner Stop", source="test", scope=scope,
                                  requested_stop_policy=policy)
    facts = desk.call("act", session_id=session, do="press", select=SAVE)
    assert (len(desk.ax.sent), facts["dispatched"], facts.get("stop_check", "")) == (
        sent, bool(sent), "" if sent else "cancelled"), facts


def test_the_host_refuses_a_task_settled_between_its_two_reads_an_absent_task_and_an_answered_call(tmp_path, monkeypatch):
    ctx, real = family(tmp_path), cancel_intents.read_active_intents
    assert mcp_task_session._step_stop_reason(ctx) == ""
    answered = SimpleNamespace(mcp_call_answered=True)
    late = mcp_task_session._step_stop_callback(ctx, SimpleNamespace(closed=False), lambda: answered)
    assert late() == "operation_already_returned"

    def settles_meanwhile(root, **kwargs):
        monkeypatch.setattr(cancel_intents, "read_active_intents", real)
        projection = real(root, **kwargs)
        write_task_result(tmp_path, "child", "cancelled", result="stopped")
        return projection

    monkeypatch.setattr(cancel_intents, "read_active_intents", settles_meanwhile)
    assert live_stop_reason(tmp_path, "child", tree_root_id="root") == "task_cancelled"  # its row is read last
    assert live_stop_reason(tmp_path, "absent", tree_root_id="root") == "stop_unreadable"


# --- native menus ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(("do", "named", "risk"), [
    ("press", "format", "menu_control"), ("show_menu", "save", "show_menu"), ("press", "count", "submenu")])
def test_an_action_that_may_open_a_native_menu_needs_that_very_calls_permission(desk, do, named, risk):
    if risk == "submenu":
        desk.ax.nodes["draft.count"]["children"] = ["styles"]
        desk.ax.nodes["styles"] = {"role": "AXMenu"}
    act = {"session_id": desk.begin(), "do": do, "select": {"identifier": named}}
    refused = desk.call("act", **act)
    assert (refused["reason"], refused["menu_tracking"], refused["dispatched"]) == (
        "modal_menu_tracking_refused", risk, False), refused
    assert desk.asked == [] and desk.ax.sent == [], "refused before the host is asked"
    assert desk.call("act", **act, modal_tracking="allow")["ok"] is True and len(desk.ax.sent) == 1
    assert desk.call("act", **act)["reason"] == "modal_menu_tracking_refused" and len(desk.ax.sent) == 1, "never carried over"


def test_a_menu_item_without_a_submenu_is_pressed_by_default(desk):
    facts = desk.call("act", session_id=desk.begin(), do="press", select={"role": "MenuItem", "label": "Word Count"})
    assert facts["action_outcome"] == "completed" and desk.ax.sent == [("draft.count", "AXPress")], facts


def test_a_program_naming_a_menu_control_later_does_not_start(desk):
    facts = desk.call("computer_execute", session_id=desk.begin(), steps=[PRESS_SAVE, OPEN_FORMAT])
    assert (facts["ok"], facts["reason"], facts["step"], facts["receipts"]) == (
        False, "modal_menu_tracking_refused", 1, []), facts
    assert desk.asked == [] and desk.ax.sent == []


# --- outcome -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("code", [TIMEOUT, -25200])
def test_an_error_after_the_native_call_is_unknown_and_never_repeated(desk, code):
    session = desk.begin()
    desk.ax.perform_rule = lambda el, action: code
    facts = desk.call("act", session_id=session, do="press", select=SAVE)
    assert (facts["ok"], facts["dispatched"], facts["action_outcome"], facts["reason"]) == (
        False, True, "unknown", "outcome_unknown"), facts
    assert desk.ax.sent == [("draft.save", "AXPress")] and desk.asked == [0]


def test_a_native_call_that_raises_is_unknown_never_not_sent(desk):
    session = desk.begin()

    def broken(el, action):
        raise RuntimeError("the interface went away")

    desk.ax.perform_rule = broken
    facts = desk.call("act", session_id=session, do="press", select=SAVE)
    assert (facts["reason"], facts["dispatched"], facts["action_outcome"]) == ("native_error", None, "unknown"), facts
    assert desk.ax.sent == [("draft.save", "AXPress")]


def test_a_program_stops_at_an_unknown_outcome(desk):
    session = desk.begin()
    desk.ax.perform_rule = lambda el, action: TIMEOUT
    facts = desk.call("computer_execute", session_id=session, steps=[PRESS_SAVE, PRESS_COUNT])
    assert facts["ok"] is False and facts["reason"] == "action_unknown", facts
    assert desk.ax.sent == [("draft.save", "AXPress")] and desk.asked == [0]


def test_a_program_asks_before_each_effect(desk):
    session = desk.begin()
    answers = iter(["", "cancelled"])
    desk.answer = lambda: next(answers)
    facts = desk.call("computer_execute", session_id=session, steps=[PRESS_SAVE, PRESS_COUNT])
    assert facts["ok"] is False and facts["reason"] == "cancelled", facts
    assert desk.asked == [0, 1] and desk.ax.sent == [("draft.save", "AXPress")], "the first stands, the second was never sent"


# --- an ordinary permitted write ---------------------------------------------------------------------------------


def test_a_fields_text_is_written_through_its_own_interface_and_read_back(desk):
    facts = desk.call("act", session_id=desk.begin(), do="set_value", select={"role": "TextField", "label": "Name"}, text="new")
    assert facts["ok"] is True and facts["verified"] is True and desk.ax.sent == [("draft.name", "new")], facts


# --- the wait for the host ---------------------------------------------------------------------------------------

TWIN = {"role": "AXButton", "title": "Save", "identifier": "save", "enabled": True, "actions": ["AXPress"]}
NAME = {"identifier": "name"}
ROW = {"identifier": "row"}
ROW_NODE = {"role": "AXRow", "title": "Row", "identifier": "row", "enabled": True, "selected": False, "settable": True}
WATCH = {"x": 0, "y": 0, "width": 8, "height": 8, "wait_ms": 0}


def meanwhile(change):
    """A Stop answer that lets the effect through after the world changed while the host was asked."""
    def answer():
        change()
        return ""
    return answer


def under_draft(local, name, node, at=None):
    local.ax.nodes[name] = dict(node)
    children = local.ax.nodes["draft"]["children"]
    children.insert(len(children) if at is None else at, name)


def test_a_selector_matching_twice_from_the_start_is_refused_without_asking_the_host(local):
    session = local.begin()
    under_draft(local, "draft.twin", TWIN)
    facts = local.call("act", session_id=session, do="press", select=SAVE)
    assert (facts["reason"], facts["dispatched"]) == ("element_ambiguous", False), facts
    assert local.asked == [] and local.ax.sent == []


@pytest.mark.parametrize("nth", [None, 1])
def test_a_selector_is_proved_again_after_the_host_answered(local, nth):
    session = local.begin()
    local.answer = meanwhile(lambda: under_draft(local, "draft.new", TWIN, at=0))
    select = {**SAVE, **({"nth": nth} if nth else {})}
    facts = local.call("act", session_id=session, do="press", select=select)
    assert (facts["reason"], facts["dispatched"]) == ("element_changed", False), facts
    assert local.asked == [0] and local.ax.sent == []


def test_a_match_added_after_the_named_ordinal_does_not_move_it(local):
    session = local.begin()
    local.answer = meanwhile(lambda: under_draft(local, "draft.new", TWIN))
    facts = local.call("act", session_id=session, do="press", select={**SAVE, "nth": 1})
    assert facts["action_outcome"] == "completed" and local.ax.sent == [("draft.save", "AXPress")], facts


@pytest.mark.parametrize(("selected", "takes", "outcome", "written"), [
    (False, True, (True, None, True), [("draft.row", "AXSelected")]),
    (True, True, (True, "already_selected", True), []),
    (False, False, (False, "selection_mismatch", False), [("draft.row", "AXSelected")])])
def test_select_item_writes_once_and_reports_what_reads_back(local, selected, takes, outcome, written):
    session = local.begin()
    under_draft(local, "draft.row", {**ROW_NODE, "selected": selected})
    local.ax.takes_selection = takes
    facts = local.call("act", session_id=session, do="select_item", select=ROW)
    assert (facts["ok"], facts.get("reason"), facts["verified"]) == outcome, facts
    assert local.ax.sent == written


def test_a_read_and_a_receipt_name_the_observed_title_beside_the_one_held_since_begin(local):
    session = local.begin()
    local.ax.nodes["draft"]["title"] = "Draft 2"
    assert local.call("window_tree", session_id=session)["window"] == "Draft 2"
    facts = local.call("act", session_id=session, do="press", select=SAVE)
    assert facts["window"] == {"from": "AXWindows", "title": "Draft 2"}, facts
    assert local.call("release", session_id=session)["window"]["title_at_begin"] == "Draft"


@pytest.mark.parametrize(("change", "reason"), [
    (lambda local: local.cancelled.set(), "cancelled"),
    (lambda local: local.sessions._session.__setitem__("input", False), "input_disabled"),
    (lambda local: local.sessions._close(local.sessions._session, "released"), "session_ended"),
    (lambda local: local.ax.windows.remove("draft"), "window_unlisted"),
    (lambda local: (local.ax.windows.remove("draft"), local.ax.nodes.pop("draft")), "window_gone"),
    (lambda local: setattr(local.sessions, "_process_identity", SimpleNamespace(process_birth=lambda pid: ("later", pid))),
     "process_changed_or_unknown")])
def test_what_ended_while_the_host_answered_is_named_and_nothing_is_sent(local, change, reason):
    session = local.begin()
    local.answer = meanwhile(lambda: change(local))
    facts = local.call("act", session_id=session, do="press", select=SAVE)
    assert (facts["reason"], facts["dispatched"]) == (reason, False), facts
    assert local.asked == [0] and local.ax.sent == [] and "stop_check" not in facts


def test_time_spent_waiting_for_the_host_is_not_a_cancellation(local, monkeypatch):
    late = [0.0]
    monkeypatch.setattr(local.sessions, "_clock", lambda: time.monotonic() + late[0])
    session = local.begin()
    local.answer = meanwhile(lambda: late.__setitem__(0, 10.0))
    facts = local.call("act", session_id=session, do="press", select=SAVE)
    assert (facts["reason"], facts["dispatched"]) == ("budget_exhausted", False), facts
    assert local.ax.sent == []


@pytest.mark.parametrize("program", [False, True])
def test_a_second_walk_cut_by_the_calls_end_is_named_by_time_not_by_the_tree(local, monkeypatch, program):
    late = [0.0]
    monkeypatch.setattr(local.sessions, "_clock", lambda: time.monotonic() + late[0])
    session = local.begin()
    local.ax.on_read = lambda el: late.__setitem__(0, 10.0) if local.asked else None
    if program:
        facts = local.call("computer_execute", session_id=session, steps=[PRESS_SAVE])["receipts"][0]["native"]
    else:
        facts = local.call("act", session_id=session, do="press", select=SAVE)
    assert (facts["reason"], facts["dispatched"]) == ("budget_exhausted", False), facts
    assert "timeout" in facts["effect_search"]["truncated_by"] and local.ax.sent == []


def at_last_read(local, name, change):
    """Run ``change`` before the element's third read after the host answered: second walk, re-read, last read."""
    reads = []

    def on_read(el):
        if el == name and local.asked:
            reads.append(el)
            if len(reads) == 3:
                change()

    local.ax.on_read = on_read


@pytest.mark.parametrize(("name", "step", "field", "becomes", "attribute"), [
    ("draft.link", {"op": "press", "select": {"identifier": "open"},
                    "expect": {"select": {"label": "Opened"}, "state": "present"}},
     "url", "https://example.test/b", "AXURL"),
    ("draft.name", {"op": "set_value", "select": NAME, "text": "new",
                    "expect": {"select": NAME, "state": "value", "value": "new"}},
     "value", "typed meanwhile", "AXValue"),
    ("draft.row", {"op": "select_item", "select": ROW, "expect": {"select": ROW, "state": "selected"}},
     "selected", True, "AXSelected")])
def test_the_last_read_still_holds_the_destination_and_the_predicate(local, name, step, field, becomes, attribute):
    session = local.begin()
    under_draft(local, "draft.link", {"role": "AXLink", "title": "Open", "identifier": "open", "enabled": True,
                                     "actions": ["AXPress"], "url": "https://example.test/a"})
    under_draft(local, "draft.row", ROW_NODE)
    at_last_read(local, name, lambda: local.ax.nodes[name].__setitem__(field, becomes))
    native = local.call("computer_execute", session_id=session, steps=[step])["receipts"][0]["native"]
    assert (native["reason"], native["dispatched"]) == ("element_changed", False), native
    assert attribute in native["error"] and local.ax.sent == []


LONG = "r" * 5000  # past PROGRAM_TEXT_LIMIT: only the walk's private evidence tells two tails apart


@pytest.mark.parametrize(("label", "later", "sent"), [
    ("Invoice 1", "Invoice 2", 0), (LONG, LONG[:-1] + "s", 0), (LONG, LONG, 1)], ids=["renamed", "tail", "same"])
def test_a_program_compares_the_whole_label_of_the_record_it_acts_in(local, label, later, sent):
    session = local.begin()
    under_draft(local, "draft.record", {"role": "AXRow", "children": ["record.label", "record.open"]})
    local.ax.nodes["record.label"] = {"role": "AXStaticText", "value": label}
    local.ax.nodes["record.open"] = {"role": "AXButton", "title": "Open", "identifier": "open", "enabled": True,
                                    "actions": ["AXPress"], "after_press": {"title": "Opened"}}
    local.answer = meanwhile(lambda: local.ax.nodes["record.label"].__setitem__("value", later))
    step = {"op": "press", "select": {"identifier": "open"}, "expect": {"select": {"label": "Opened"}, "state": "present"}}
    native = local.call("computer_execute", session_id=session, steps=[step])["receipts"][0]["native"]
    assert (len(local.ax.sent), native.get("reason", "")) == (sent, "" if sent else "element_changed"), native


def test_a_change_that_never_appears_is_a_timeout_and_the_press_is_not_repeated(local):
    step = {**PRESS_SAVE, "timeout_ms": 1, "expect": {"select": {"label": "Never"}, "state": "present"}}
    facts = local.call("computer_execute", session_id=local.begin(), steps=[step])
    assert (facts["ok"], facts["reason"]) == (False, "postcondition_timeout"), facts
    assert local.ax.sent == [("draft.save", "AXPress")] and local.asked == [0]


# --- the picture and the grants ----------------------------------------------------------------------------------


@pytest.fixture
def pictured(local, monkeypatch):
    """An image session on the same synthetic window: the shipped ``op_act``, ``op_tree`` and ``FrameStore`` beside a
    fake bridge that holds no stream and captures nothing."""
    native = local.sessions._native
    monkeypatch.setattr(native, "op_act", functools.partial(native.op_act, front=lambda: {"pid": 99}))
    local.ax.nodes["draft"]["window_id"], local.ax.nodes["archive"]["window_id"] = 7, 8
    world = SimpleNamespace(grant="granted", listed=True, crop_fails=False)

    def crop_rgb(buffer, rect):
        if world.crop_fails:
            raise OSError("synthetic crop failure")
        return bytes(3 * rect[2] * rect[3])

    def screen_recording():
        if world.grant is None:
            raise OSError("synthetic permission read failure")
        return world.grant

    bridge = SimpleNamespace(pump=lambda seconds: None, host_now=time.monotonic, crop_rgb=crop_rgb,
                             screen_recording=screen_recording, window_listed=lambda window_id, pid: world.listed)
    local.sessions._bridge = bridge
    store = local.frames.FrameStore(bridge.host_now)
    store.accept("complete", buffer="synthetic", width=64, height=64)
    session = local.sessions._new({"capture": "image", "input": True}, {"app": "Notes", "pid": 11, "app_id": "test.notes"},
                                 {"window_id": 7, "title": "Draft"}, local.sessions._process(11), store=store)
    session["begun"] = True
    local.sessions._sessions[session["session_id"]] = session
    return SimpleNamespace(id=session["session_id"], world=world, store=store)


def lose_grant(local, picture, reason):
    """Make the one grant ``reason`` names unprovable, as the process would read it."""
    if reason.startswith("accessibility"):
        local.ax.trusted = False if reason == "accessibility_untrusted" else None
    else:
        picture.world.grant = "denied" if reason == "screen_recording_denied" else None


@pytest.mark.parametrize("during_host", [False, True])
@pytest.mark.parametrize(("capture", "reason"), [
    ("none", "accessibility_untrusted"), ("none", "accessibility_unavailable"),
    ("image", "accessibility_untrusted"), ("image", "accessibility_unavailable"),
    ("image", "screen_recording_denied"), ("image", "screen_recording_unavailable")])
def test_a_grant_missing_before_or_after_the_host_answered_sends_nothing(request, local, capture, reason, during_host):
    picture = request.getfixturevalue("pictured") if capture == "image" else None
    session = picture.id if picture else local.begin()
    if during_host:
        local.answer = meanwhile(lambda: lose_grant(local, picture, reason))
    else:
        lose_grant(local, picture, reason)
    facts = local.call("act", session_id=session, do="press", select=SAVE)
    assert (facts["reason"], facts["dispatched"]) == (reason, False), facts
    assert local.asked == ([0] if during_host else []) and local.ax.sent == []


def blank(picture):
    picture.store.accept("blank")


def lose_crop(picture):
    picture.world.crop_fails = True
    picture.store.accept("complete", buffer="synthetic", width=64, height=64)  # the same mapping, no sample of it


def resize(picture):
    picture.store.accept("complete", buffer="synthetic", width=32, height=32)


@pytest.mark.parametrize(("change", "watched", "reason"), [
    (None, True, ""),
    (blank, False, ""),  # a withheld picture alone does not stop an unwatched action
    (blank, True, "watch_baseline_unavailable"),
    (lose_crop, True, "watch_baseline_unavailable"),
    (resize, True, "watch_baseline_unavailable"),
    (lambda picture: picture.store.end("stopped", by="stream"), False, "stream_unavailable"),
    (lambda picture: setattr(picture.world, "listed", False), False, "window_gone")])
def test_a_picture_lost_while_the_host_answered(local, pictured, change, watched, reason):
    if change:
        local.answer = meanwhile(lambda: change(pictured))
    watch = {"watch": WATCH} if watched else {}
    facts = local.call("act", session_id=pictured.id, do="press", select=SAVE, **watch)
    assert (facts.get("reason", ""), facts["dispatched"]) == (reason, not reason), facts
    assert local.ax.sent == ([] if reason else [("draft.save", "AXPress")])
    assert facts.get("image", False) is (watched and not reason)


@pytest.mark.parametrize("reason", ["accessibility_untrusted", "screen_recording_denied"])
def test_a_grant_lost_after_dispatch_releases_no_watched_picture(local, pictured, reason):
    local.ax.perform_rule = lambda el, action: lose_grant(local, pictured, reason) or 0
    facts = local.call("act", session_id=pictured.id, do="press", select=SAVE, watch=WATCH)
    assert (facts["dispatched"], facts["image"], facts["watch"]) == (True, False, {"reason": reason}), facts


def test_a_program_drops_its_watched_picture_once_a_grant_is_gone(local, pictured, monkeypatch):
    finish = local.sessions._finish_watch

    def then_revoked(*args):
        evidence = finish(*args)
        pictured.world.grant = "denied"
        return evidence

    monkeypatch.setattr(local.sessions, "_finish_watch", then_revoked)
    facts = local.call("computer_execute", session_id=pictured.id, steps=[PRESS_SAVE], watch_step=0, watch=WATCH)
    assert (facts["ok"], facts["image"], facts["image_withheld"]) == (True, False, "screen_recording_denied"), facts


@pytest.mark.parametrize("consumer", ["admission", "watch", "program"])
@pytest.mark.parametrize("reason", ["screen_recording_denied", "screen_recording_unavailable"])
def test_a_grant_change_in_the_final_event_turn(local, pictured, monkeypatch, consumer, reason):
    sessions = local.sessions
    binding = sessions._binding
    gate = {"admission": "_admitted", "watch": "_finish_watch", "program": "_view"}[consumer]
    original = getattr(sessions, gate)
    armed = pending = fired = False

    def mark_boundary(*args, **kwargs):
        nonlocal armed
        if consumer != "program":
            armed = True
        result = original(*args, **kwargs)
        if consumer == "program":  # optional tree projection immediately before the final image decision
            armed = True
        return result

    def bind(*args, **kwargs):
        nonlocal armed, pending
        problem = binding(*args, **kwargs)
        if armed and not problem:
            armed, pending = False, True
        return problem

    def pump(seconds):
        nonlocal pending, fired
        if pending:
            pending, fired = False, True
            lose_grant(local, pictured, reason)

    monkeypatch.setattr(sessions, gate, mark_boundary)
    monkeypatch.setattr(sessions, "_binding", bind)
    monkeypatch.setattr(sessions._bridge, "pump", pump)
    if consumer == "program":
        facts = local.call("computer_execute", session_id=pictured.id, steps=[PRESS_SAVE], watch_step=0,
                           watch=WATCH, base="prior")
        assert facts["receipts"][0]["native"]["dispatched"] is True, facts
        assert (facts["image"], facts["image_withheld"]) == (False, reason), facts
    else:
        watch = {"watch": WATCH} if consumer == "watch" else {}
        facts = local.call("act", session_id=pictured.id, do="press", select=SAVE, **watch)
        if consumer == "watch":
            assert (facts["dispatched"], facts["image"], facts["watch"]) == (True, False, {"reason": reason}), facts
        else:
            assert (facts["dispatched"], facts["reason"]) == (False, reason), facts
    assert fired and local.ax.sent == ([] if consumer == "admission" else [("draft.save", "AXPress")]), facts


@pytest.mark.parametrize(("during_read", "reason"), [
    (lambda local, picture: local.cancelled.set(), "cancelled"),
    (lambda local, picture: local.sessions._sessions[picture.id].__setitem__("input", False), "input_disabled")])
def test_what_ends_during_the_last_permission_read_releases_no_picture(local, pictured, monkeypatch, during_read, reason):
    finish, read = local.sessions._finish_watch, local.sessions._picture_permission

    def then_ends(session):
        during_read(local, pictured)
        return read(session)

    def finish_then_arm(*args):
        evidence = finish(*args)
        monkeypatch.setattr(local.sessions, "_picture_permission", then_ends)
        return evidence

    monkeypatch.setattr(local.sessions, "_finish_watch", finish_then_arm)
    facts = local.call("computer_execute", session_id=pictured.id, steps=[PRESS_SAVE], watch_step=0, watch=WATCH)
    assert (facts["image"], facts["image_withheld"]) == (False, reason), facts


def test_a_wait_that_leaves_no_time_for_the_watch_is_named(local, pictured, monkeypatch):
    late = [0.0]
    monkeypatch.setattr(local.sessions, "_clock", lambda: time.monotonic() + late[0])
    local.answer = meanwhile(lambda: late.__setitem__(0, 1.5))
    facts = local.call("computer_execute", session_id=pictured.id, steps=[PRESS_SAVE], timeout_ms=3000,
                      watch_step=0, watch={**WATCH, "wait_ms": 2000})
    assert facts["receipts"][0]["native"]["reason"] == "watch_budget_exhausted" and local.ax.sent == [], facts


def rebuild(nodes, changes):
    """The full read a ``changes`` view describes, from the base read's rows, by ``window_changes``' own rule."""
    rows = {("was", row["id"]): {k: v for k, v in row.items() if k not in ("id", "depth", "parent_id")} for row in nodes}
    kids = {key: [] for key in rows}
    for row in nodes[1:]:
        kids["was", row["parent_id"]].append(("was", row["id"]))
    gone = {("was", entry["was"]) for entry in changes if entry["op"] in ("remove", "move")}
    kids = {key: [kid for kid in below if kid not in gone] for key, below in kids.items()}
    for entry in changes:
        if entry["op"] in ("update", "move"):
            row = rows["was", entry["was"]]
            row.update(entry.get("set", {}))
            for field in entry.get("unset", ()):
                row.pop(field)
    for entry in sorted((e for e in changes if e["op"] in ("move", "add")), key=lambda e: e["id"]):
        if entry["op"] == "add":
            key = ("id", entry["id"])
            rows[key] = {k: v for k, v in entry.items() if k not in ("op", "id", "under", "index", "one_of")}
            kids[key] = []
        else:
            key = ("was", entry["was"])
        (kind, number), = entry["under"].items()
        kids[kind, number].insert(entry["index"], key)
    out, queue = [], [(("was", 1), None, 0)]
    for key, parent, depth in queue:
        out.append({**rows[key], "id": len(out) + 1, "depth": depth, **({} if parent is None else {"parent_id": parent})})
        queue.extend((kid, len(out), depth + 1) for kid in kids[key])
    return out


def test_a_delta_after_a_partial_read_rebuilds_the_full_read_from_the_last_complete_base(local):
    session = local.begin()
    first = local.call("window_tree", session_id=session)
    assert first["view"] == "full" and first["revision"], first
    local.ax.nodes["draft.name"]["busy"] = True
    partial = local.call("window_tree", session_id=session, base=first["revision"])
    assert (partial["view"], partial["full_because"]) == ("full", "partial") and "revision" not in partial, partial
    del local.ax.nodes["draft.name"]["busy"]
    local.ax.nodes["draft.name"]["value"] = "new"
    controls = local.ax.nodes["draft"]["children"]
    controls[0], controls[1] = controls[1], controls[0]
    delta = local.call("window_tree", session_id=session, base=first["revision"])
    assert delta["view"] == "changes", delta
    assert sorted(change["op"] for change in delta["changes"]) == ["move", "update"], delta
    assert rebuild(first["nodes"], delta["changes"]) == local.call("window_tree", session_id=session)["nodes"]
