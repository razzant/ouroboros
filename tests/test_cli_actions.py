"""Existing terminal Actions and wire against addressed, synthetic work receipts (no core launch)."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from prompt_toolkit.application import create_app_session
from prompt_toolkit.input import DummyInput
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.utils import get_cwidth

from ouroboros.cli_interactive import RoomView, Session
from ouroboros.cli_interactive_wire import Gateway as Client
from ouroboros.cli_interactive_wire import WrongProfile
from ouroboros.cli_rooms import Room
from ouroboros.project_dialogue import project_question_pointer
from tests._terminal_gateway import Gateway


def offer(action, target, **fields):
    return dict(action=action, target=target, **fields)


def work(*controls, task="current", work_id="work"):
    return {"work_id": work_id, "name": "Draft", "room": 1, "episode": {"task_id": task, "live": True},
            "controls": list(controls)}


def posts(server):
    return [(path, body) for method, path, body in server.requests if method == "POST"]


class Owner:
    """Read the offered menu even when the empty prefix declines the prompt."""

    def __init__(self, session, prefix, confirm=lambda: "y"):
        self.lines = []
        self.ending = False
        self.prefix, self.confirm = prefix, confirm
        session.term = self

    def say(self, text, _style=None):
        self.lines.append(text)

    def refresh(self):
        pass

    async def ask(self, prompt, *, context=()):
        self.lines.extend(text for text, _ in context)
        self.say(prompt)
        if prompt.endswith("[y/N] "):
            return self.confirm()
        if not self.prefix:
            return None
        return next(line.split(".", 1)[0].strip() for line in self.lines if f". {self.prefix}:" in line)

    @property
    def text(self):
        return "\n".join(self.lines)


def session_for(client):
    with create_app_session(input=DummyInput(), output=DummyOutput()):
        s = Session(client, "")
    s.view, s.ws, s.online, s.ready = RoomView(Room()), object(), True, True
    return s


async def act(s, label, confirm=lambda: "y"):
    owner = Owner(s, label, confirm)
    await s.actions("")
    if s.state_task:
        await s.state_task
    return owner.text


@pytest.mark.parametrize("retry", [False, True], ids=["new-pause", "earlier-pause-unconfirmed"])
def test_changed_binding_before_pause_preserves_only_the_earlier_request(retry):
    s = session_for(Client("http://127.0.0.1:1", local=True))
    state = {"works": [work(offer("pause", "current"))]}
    earlier = {"current": "lost-receipt"} if retry else {}
    s.work_actions.pauses.update(earlier)
    s.gateway.call = AsyncMock(side_effect=[state, state, WrongProfile("Address changed")])
    text = asyncio.run(act(s, "Retry Pause" if retry else "Pause"))
    assert s.gateway.call.await_args.args[:2] == ("POST", "/api/tasks/current/pause")
    assert not s.ready and not s.online and s.ws is None
    assert s.work_actions.pauses == earlier
    assert "not sent" in text and "Use Retry Pause" not in text and "outcome unconfirmed" not in text


@pytest.mark.parametrize("reconnected", [False, True], ids=["same-socket", "new-socket"])
def test_profile_loss_mid_stop_keeps_receipts_and_skips_remaining_targets(reconnected):
    s = session_for(Client("http://127.0.0.1:1", local=True))
    state = {"works": [work(*(offer("stop", task, scope="cascade") for task in ("current", "prior", "last")))]}
    replacement = object()
    requests = []

    async def call(method, path, body=None):
        requests.append((method, path))
        if method == "GET":
            return state
        if path == "/api/tasks/current/cancel":
            return {"ok": True}
        if reconnected:
            s.ws = replacement
        raise WrongProfile("Address changed")

    s.gateway.call = call
    text = asyncio.run(act(s, "Stop"))
    assert requests[2:] == [("POST", "/api/tasks/current/cancel"), ("POST", "/api/tasks/prior/cancel")]
    assert "current — stopped" in text and "prior — not sent" in text and "last — not sent" in text
    assert "1 of 3 task trees confirmed stopped" in text
    assert s.ready is reconnected and s.ws is (replacement if reconnected else None)


@pytest.mark.parametrize("earlier_only", [False, True], ids=["all-roots", "earlier-subset"])
def test_terminal_groups_server_order_and_reports_each_stop_receipt(earlier_only):
    with Gateway() as server:
        targets = ["current", "retry-root", "old-b", "old-a", "old-c"]
        server.state["works"] = [work(*(offer("stop", target, scope="cascade") for target in targets),
                                      *(offer("stop_earlier", target, scope="cascade") for target in targets[2:]))]
        receipts = [(200, {"ok": True}), (202, {"ok": True, "cancel_state": "pending"}),
                    (503, {"error": "reply missing"}), (404, {"error": "task not found or not active"}),
                    (200, {"ok": True})]
        for target, receipt in zip(targets, receipts):
            server.replies["POST", f"/api/tasks/{target}/cancel"] = receipt

        async def run():
            async with Client(server.url) as client:
                return await act(session_for(client), "Stop earlier work" if earlier_only else "Stop")

        text = asyncio.run(run())
        expected = targets[2:] if earlier_only else targets
        assert "all 5 offered task trees" in text
        assert "3 earlier task trees; the current attempt is excluded" in text
        assert ", ".join(expected) in text
        assert [path for path, _ in posts(server)] == [f"/api/tasks/{target}/cancel" for target in expected]
        assert all(set(body) == {"cascade", "stop_action_id"} and body["cascade"] for _, body in posts(server))
        assert len({body["stop_action_id"] for _, body in posts(server)}) == len(expected)
        assert "old-b — outcome unconfirmed" in text and "old-a — nothing to stop" in text and "old-c — stopped" in text
        if not earlier_only:
            assert "retry-root — requested; still stopping" in text
        assert ("1 of 3" if earlier_only else "2 of 5") + " task trees confirmed stopped" in text


def test_terminal_stop_confirms_the_only_offered_tree_even_if_it_is_earlier():
    with Gateway() as server:
        server.state["works"] = [{**work(offer("stop", "prior", scope="cascade")), "name": "Delivery estimate"}]
        path = "/api/tasks/prior/cancel"
        server.replies["POST", path] = 200, {"ok": True}

        async def run():
            async with Client(server.url) as client:
                return await act(session_for(client), "Stop")

        text = asyncio.run(run())
        label = next(line for line in text.splitlines() if line.startswith("  1. Stop:"))
        assert "Delivery estimate" in label and "task tree" in label and get_cwidth(label) <= 44
        assert any("task tree: prior" in line for line in text.splitlines())
        [(sent_path, body)] = posts(server)
        assert sent_path == path and body["cascade"] is True


@pytest.mark.parametrize("accept", [False, True], ids=["owner-declined", "order-changed"])
def test_terminal_stop_needs_confirmation_of_the_same_ordered_targets(accept):
    with Gateway() as server:
        first, second = (offer("stop", task, scope="cascade") for task in ("current", "prior"))
        server.state["works"] = [work(first, second)]

        def confirm():
            assert posts(server) == []
            server.state["works"] = [work(second, first)]
            return "y" if accept else ""

        async def run():
            async with Client(server.url) as client:
                return await act(session_for(client), "Stop", confirm)

        assert ("no longer confirmed" in asyncio.run(run())) is accept
        assert posts(server) == []


@pytest.mark.parametrize("first_status, first_receipt", [
    (503, {"reason_code": "pause_record_unwritable", "error": "queue snapshot unavailable"}),
    (202, {"ok": True, "state": "requested", "latch_pending": True}),
], ids=["lost-after-fence", "latch-pending"])
def test_terminal_pause_replays_after_desktop_resume_but_only_for_its_exact_target(first_status, first_receipt):
    with Gateway() as server:
        selected = work(offer("pause", "current"))
        other = work(offer("pause", "different"), task="different", work_id="another-work")
        server.state["works"] = [selected]
        control_path = "/api/tasks/current/pause"
        server.replies["POST", control_path] = first_status, first_receipt

        async def run():
            async with Client(server.url) as client:
                s = session_for(client)
                assert "Use Retry Pause in Actions" in await act(s, "Pause")
                [(path, first)] = posts(server)  # no automatic follow-up, even for latch_pending
                assert path == control_path and first["actor"] == "owner"

                # A same-named different task never receives the earlier request id.
                server.state["works"] = [other]
                server.replies["POST", "/api/tasks/different/pause"] = 200, {"ok": True, "state": "paused"}
                assert "task tree paused" in await act(s, "Pause")
                assert posts(server)[-1][1]["request_id"] != first["request_id"]

                server.state["works"] = [selected]
                server.replies["POST", control_path] = 404, {"error": "task not live"}
                assert "earlier Pause is still unresolved" in await act(s, "Retry Pause")
                assert posts(server)[-1] == (control_path, first)

                # Model the actual same-key Pause replay after an independent Resume. A fresh key would fence again.
                def after_resume(body):
                    state = "released" if body == first else "paused"
                    return 200, {"ok": True, "state": state}

                server.replies["POST", control_path] = after_resume
                assert "no new Pause was requested" in await act(s, "Retry Pause")
                assert posts(server)[-1] == (control_path, first)
                assert "task tree paused" in await act(s, "Pause")
                assert posts(server)[-1][1]["request_id"] != first["request_id"]

        asyncio.run(run())


@pytest.mark.parametrize("action, suffix, status, receipt, words", [
    ("resume", "resume", 200, {"ok": True, "held": True, "message": "Resume accepted. Still blocked by A.",
                              "project_admission_hold": {"explanation": "Still blocked by A."},
                              "blockers": [{"kind": "running_member", "task_id": "prior"}]},
     ("Resume accepted. Still blocked by A.", "task prior is still running")),
    ("resume", "resume", 409, {"error": "task_not_budget_paused", "message": "This is no longer paused.",
                              "project_admission_hold": {"explanation": "The Project is on hold."}},
     ("not accepted: This is no longer paused.", "The Project is on hold.")),
    ("resume", "resume", 503, {"resume_refused": True, "message": "The custody record could not be read."},
     ("not accepted: The custody record could not be read.",)),
    ("resume", "resume", 503, {"error": "response missing"}, ("outcome unconfirmed",)),
    ("hurry", "hurry", 200, {"ok": True, "duplicate": True, "state": "applied"}, ("Hurry up applied",)),
    ("wrap_up", "cancel", 202, {"ok": True, "cancel_state": "pending", "stop_policy": "immediate"},
     ("immediate Stop already stands; still stopping",)),
    ("close", "cancel", 202, {"ok": True, "cancel_state": "pending"}, ("still checking the saved work",)),
    ("close", "cancel", 200, {"ok": True, "reason_code": "result_kept"}, ("the saved result was kept",)),
    ("close", "cancel", 409, {"reason_code": "expired_park_partly_closed"},
     ("partly closed; changed work was left alone",)),
    ("model", "model", 200, {}, ("click the model on the card for Draft (task current)",)),
])
def test_terminal_keeps_individual_control_bodies_and_outcomes(action, suffix, status, receipt, words):
    labels = {"resume": "Resume", "hurry": "Hurry up", "wrap_up": "Wrap up, then stop", "close": "Close",
              "model": "Change this task’s model in the app"}
    with Gateway() as server:
        target = "helper" if action in {"resume", "close"} else "current"
        token = "a" * 64
        fields = {"scope": "single"} if target == "helper" else {}
        if action == "close":
            fields["close_expired"] = token
        path = f"/api/tasks/{target}/{suffix}"
        server.replies["POST", path] = status, receipt
        server.state["works"] = [work(offer(action, target, **fields), offer("stop", "current", scope="cascade"))]

        async def run():
            async with Client(server.url) as client:
                return await act(session_for(client), labels[action])

        text = asyncio.run(run())
        assert all(word in text for word in words)
        if action == "model":
            assert posts(server) == []
            assert f"Open {server.url}/" in text
            return
        [(actual, body)] = posts(server)
        assert actual == path
        if action == "close":
            assert body == {"stop_policy": "close_expired", "close_expired": token}
        elif action == "wrap_up":
            assert body.get("stop_policy") == "finalize_then_cancel" and body.get("cascade") is True
        elif action == "resume":
            assert body == {}
        elif action == "hurry":
            assert set(body) == {"request_id"} and body["request_id"]


@pytest.mark.parametrize("action, target, scope, affected", [
    ("close", "current", "cascade", "frozen subagents"),
    ("close", "helper", "single", "only"),
    ("wrap_up", "current", "", "and its subagents"),
    ("stop", "helper", "single", "only"),
])
def test_terminal_explains_exact_cancel_scope_before_owner_confirms(action, target, scope, affected):
    labels = {"close": "Close", "wrap_up": "Wrap up, then stop", "stop": "Stop"}
    with Gateway() as server:
        server.state["works"] = [work(offer(action, target, scope=scope, close_expired="a" * 64))]

        async def run():
            async with Client(server.url) as client:
                s = session_for(client)

                def decline():
                    lines = s.term.lines
                    assert affected in lines[1] and affected in lines[-2]
                    assert target in lines[-2] and posts(server) == []
                    return ""

                await act(s, labels[action], decline)

        asyncio.run(run())
        assert posts(server) == []


def test_resume_refusal_shows_each_affected_request_without_accepting_it():
    with Gateway() as server:
        blockers = [dict(kind="delegated_run", task_id=t, invocation_id=f"lost-{i}",
                         choice_id=f"opaque-{i}", stop_outcome="pending_invocation_unbound",
                         **({"read_only": True} if i % 2 == 0 else {}))
                    for i, t in enumerate(["current"] * 3 + ["helper"] * 2)]
        server.state["works"] = [work(offer("resume", "current"))]
        path = "/api/tasks/current/resume"
        server.replies["POST", path] = 409, {"message": "An earlier start is unconfirmed.", "blockers": blockers,
                                             "acceptable_unknown": [b["choice_id"] for b in blockers]}

        async def run():
            async with Client(server.url) as client:
                return await act(session_for(client), "Resume")

        text = asyncio.run(run())
        assert all(any(b["task_id"] in ln and b["invocation_id"] in ln and b["choice_id"] in ln
                       and ("read-only" in ln) == b.get("read_only", False) for ln in text.splitlines()) for b in blockers)
        assert "may still" in text and "spend" in text
        assert f"{server.url}/" in text and "Main" in text and "Resume anyway" in text
        assert posts(server) == [(path, {})]


def test_actions_explains_addressed_model_sign_in_without_another_write():
    with Gateway() as server:
        action = {"kind": "action", "code": "model_access", "task_id": "helper", "wait_id": "wait-1"}
        wait = {"wait_id": "wait-1", "state": "waiting", "requires_owner_action": True, "access_reason": "auth",
                "model": "Example model", "credential_harness": "example", "credential_profile_id": "profile-7"}
        server.state.update(rooms={"1": {"turn": [action, {**action, "task_id": "missing-details"}]}},
                            main_attention=[{"task_id": "helper", "chat_id": 1, "task_name": "Review draft",
                                             "model_waits": {"wait-1": wait}},
                                            {"task_id": "elsewhere", "chat_id": 7, "task_name": "Other room task",
                                             "model_waits": {"wait-1": wait}}])

        async def run():
            async with Client(server.url) as client:
                s = session_for(client)
                owner = Owner(s, "")
                await s.actions("")
                return owner.text

        text = asyncio.run(run())
        assert "Switch rooms" in text  # the offered menu was read, not skipped
        assert "Review draft" in text and "helper" in text and "Example model" in text
        assert "Sign in again" in text and "example" in text and "profile-7" in text
        assert "missing-details" in text and "Other room task" not in text and f"{server.url}/" in text
        assert posts(server) == []


@pytest.mark.parametrize("matching_offer", [True, False], ids=["nearer-resume", "no-matching-room"])
def test_room_action_finds_the_nested_subagents_app_door_without_the_roots_controls(matching_offer):
    # The shape in test_work_owner_turn.py: the root is in Outer, its held subagent needs the owner in Nearer.
    outer = {**work(offer("stop", "atlas-root", scope="cascade"), task="atlas-root", work_id="atlas-root"),
             "room": 52, "name": "Outer analysis", "live": True, "turn": []}
    placed = {"task_id": "atlas-helper", "activity_id": "atlas-helper", "root_task_id": "atlas-root",
              "parent_task_id": "atlas-parent", "delegation_role": "subagent", "task_name": "Validate sources",
              "phase": "budget_paused", "can_resume": True, "attention_reason": "restart", "model_waits": {}}
    with Gateway() as server:
        other_room = {**placed, "chat_id": 52, "project_id": "outer-room", "project_name": "Outer room",
                      "task_name": "Unrelated placement"}
        nearer = {**placed, "chat_id": 53, "project_id": "nearer-room", "project_name": "Nearer room"}
        server.state.update(
            works=[outer],
            rooms={"52": {"turn": [], "amber": False}, "53": {"amber": True, "turn": [
                {"kind": "action", "task_id": "atlas-helper", "code": "owner_restart_hold"}]}},
            main_attention=[nearer, other_room] if matching_offer else [other_room],
        )

        async def run():
            async with Client(server.url) as client:
                s = session_for(client)
                s.view = RoomView(Room(53, "nearer-room", "Nearer room"))
                owner = Owner(s, "")
                await s.actions("")
                return owner.text

        text = asyncio.run(run())
        assert "Switch rooms" in text and "Leave the terminal" in text  # the offered menu was read, not skipped
        if matching_offer:
            assert "Resume Validate sources (subagent atlas-helper)" in text
            assert f"open Main at {server.url}/" in text and "for Nearer room under work waiting for you" in text
        else:
            assert "Action details for task atlas-helper are not confirmed." in text
            assert "open Main" not in text
        assert "Outer" not in text and "Unrelated placement" not in text
        assert posts(server) == []


@pytest.mark.parametrize("chat", [1, 53, 54], ids=["main", "project", "unrelated-project"])
def test_actions_names_off_page_unknown_answer_and_the_existing_app_door(chat):
    question = "Which backup?"
    pointer = project_question_pointer({"task_id": "storage", "quiz_id": "backup"}, {
        "quiz_id": "backup", "question": question, "state": "answered", "options": ["Local", "Shared"],
        "delivery": {"kind": "answer", "state": "owed", "reason_code": "late_answer_delivery_unknown"},
    }, {"id": "planning", "chat_id": 53, "name": "Planning"})
    s = session_for(Client("https://terminal.invalid"))
    s.view = RoomView(Room() if chat == 1 else Room(chat, "planning" if chat == 53 else "other", "Project"))
    turn = {"kind": "open_question", "code": "delivery_unknown", "task_id": "storage", "quiz_id": "backup"}
    s.gateway.call = AsyncMock(return_value={"works": [], "current_questions": [pointer], "current_questions_complete": True,
                                           "rooms": {"53": {"turn": [turn]}}})
    owner = Owner(s, "")
    asyncio.run(s.actions(""))
    assert "Switch rooms" in owner.text  # the offered menu was read, not skipped
    if chat == 54:
        assert question not in owner.text and "Remove from pending" not in owner.text
    else:
        assert f"{question} [storage/backup]" in owner.text and "Project Planning" in owner.text
        assert "Do not resend. Open Main" in owner.text and "Remove from pending" in owner.text
    assert "Answer a question" not in owner.text and not s.view.questions
    s.gateway.call.assert_awaited_once_with("GET", "/api/state?view=compact")
