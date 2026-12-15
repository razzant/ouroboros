"""Existing terminal Actions and wire against addressed, synthetic work receipts (no core launch)."""

import asyncio

import pytest

from ouroboros.cli_interactive import RoomView, Session
from ouroboros.cli_interactive_wire import Gateway as Client
from ouroboros.cli_rooms import Room
from tests._terminal_gateway import Gateway


def offer(action, target, **fields):
    return dict(action=action, target=target, **fields)


def work(*controls, task="current", work_id="work"):
    return {"work_id": work_id, "name": "Draft", "room": 1, "episode": {"task_id": task, "live": True},
            "controls": list(controls)}


def posts(server):
    return [(path, body) for method, path, body in server.requests if method == "POST"]


class Owner:
    """Drive the existing picker via the editor seam and read what the terminal says."""

    def __init__(self, session, prefix, confirm=lambda: "y"):
        self.lines = []
        self.ending = False
        self.prefix, self.confirm = prefix, confirm
        session.term = self

    def say(self, text, _style=None):
        self.lines.append(text)

    def refresh(self):
        pass

    async def ask(self, prompt):
        self.say(prompt)
        if prompt.endswith("[y/N] "):
            return self.confirm()
        return next(line.split(".", 1)[0].strip() for line in self.lines if f". {self.prefix}:" in line)

    @property
    def text(self):
        return "\n".join(self.lines)


def session_for(client):
    s = Session(client, "")
    s.view, s.ws, s.online, s.ready = RoomView(Room()), object(), True, True
    return s


async def act(s, label, confirm=lambda: "y"):
    owner = Owner(s, label, confirm)
    await s.actions("")
    if s.state_task:
        await s.state_task
    return owner.text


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
        server.state["works"] = [work(offer("stop", "prior", scope="cascade"))]
        path = "/api/tasks/prior/cancel"
        server.replies["POST", path] = 200, {"ok": True}

        async def run():
            async with Client(server.url) as client:
                return await act(session_for(client), "Stop")

        text = asyncio.run(run())
        assert "Stop: Draft (this task tree)" in text
        assert "Stop: Draft · this task tree: prior" in text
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
