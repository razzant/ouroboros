"""Controlled room transport and navigation helpers for browser tests."""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qs, urlparse

from ouroboros.consciousness_view import describe_consciousness_state
from tests._shared import answer_projects
from tests._subscription_browser_shared import PREVIEW_SCOPE
from tests._work_projection_shared import work_fields

_SETTLE_FRAMES = "() => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)))"

# The header of the one held read `Transport.release(task_id, tagged=route)` answers marked, its value the task id.
HELD_READ = "x-test-held-read"

_CLIPBOARD = """(() => {
    window.__copied = [];
    const clipboard = { writeText: async (text) => { window.__copied.push(String(text)); } };
    try { Object.defineProperty(navigator, 'clipboard', { configurable: true, get: () => clipboard }); } catch {}
})();"""

def settle_frames(page):
    page.evaluate(_SETTLE_FRAMES)

class Transport:
    """Census, history, task detail and the WebSocket of one page, answered from these fields."""

    def __init__(self, page, *, activities=(), history=None, details=None, projects=()):
        self.page = page
        self.activities = list(activities)
        self.complete = True
        # The server always says whether it read every current question (gateway/state.py); a page carries an
        # unanswered question across a read that says it could not (question_presentation.carryOpenQuestions).
        self.questions_complete = True
        self.history = history or {1: []}
        self.details = dict(details or {})
        self.projects = list(projects)
        # What the projection reads besides the census rows: queue facts, results, owner fences and Resume attempts.
        self.raw: dict = {}
        self.results: dict = {}
        self.fences: dict = {}
        self.attempts: dict = {}
        self.hold = set()
        self.held: list = []
        # Consciousness's next wake (an ISO instant); None projects one an hour ahead of each read. Its switch and an
        # Evolution campaign change the chip's word to Off or Evolving.
        self.next_wake: str | None = None
        self.consciousness_on = True
        self.evolving = False
        self.sockets: list = []
        self.state_reads = 0
        self.requests: list = []
        self.posts: list = []
        self.around_reads: list = []  # presses on rows whose card is not loaded (``around=task:<id>``)
        self.console: list = []
        page.on("request", lambda request: self.requests.append((request.method, urlparse(request.url).path))
                if "/api/" in request.url else None)
        page.on("console", lambda msg: self.console.append(f"{msg.type}: {msg.text}")
                if msg.type in {"error", "warning"} else None)
        page.route_web_socket("**/ws", self._connect)
        page.route("**/api/state*", self._state)
        page.route("**/api/projects*", lambda route: answer_projects(route, self.projects))
        page.route("**/api/chat/history*", self._history)
        page.route("**/api/tasks/**", self._tasks)
        page.route("**/api/decisions*", self._decision)

    # -- transport
    def _connect(self, ws):
        self.sockets.append(ws)
        ws.send(json.dumps({"type": "connection_profile", "profile_scope": PREVIEW_SCOPE}))
        ws.send(json.dumps({"type": "heartbeat"}))

    def body(self, *, ready=True):
        """The ``/api/state`` body for the current census, with the server's own work projection of the same rows."""
        rows = json.loads(json.dumps(self.activities))
        raw, fences = dict(self.raw), dict(self.fences)
        # A phase alone grants no Resume and proves no execution. Supply the
        # queue observation and current fence that the real census reads.
        for item in rows:
            if item.get("pause_cause") == "owner" and item["phase"] in {"budget_pausing", "budget_paused"}:
                task_id = item["activity_id"]
                pausing = item["phase"] == "budget_pausing"
                raw[task_id] = {"running": pausing, **raw.get(task_id, {})}
                fences.setdefault(item.get("root_task_id") or task_id, {
                    "state": "requested" if pausing else "paused", "parked_members": [] if pausing else [task_id]})
        # Consciousness facts show each bar's chip: one more neighbour no word may move (DESIGN bible 6).
        next_wake = self.next_wake or (datetime.now(timezone.utc) + timedelta(hours=1)).isoformat()
        return {"sha": "room-work-fixture", "supervisor_ready": ready, "active_chat_activities": rows,
                "bg_consciousness_enabled": self.consciousness_on, **({"evolution_enabled": True} if self.evolving else {}),
                "bg_consciousness_state": describe_consciousness_state({"next_wake_at": next_wake}, self.consciousness_on),
                "active_chat_activities_complete": self.complete, "projects": self.projects,
                "current_questions_complete": self.questions_complete,
                "project_chat_ids": [p["chat_id"] for p in self.projects],
                **work_fields(rows, raw, results=self.results, fences=fences, attempts=self.attempts,
                              complete=self.complete)}

    def _state(self, route):
        self.state_reads += 1
        route.fulfill(json=self.body())

    def _history(self, route):
        query = parse_qs(urlparse(route.request.url).query)
        chat_id, around = int(query.get("chat_id", ["1"])[0]), query.get("around", [""])[0]
        if around:  # these rooms' saved history holds no message of the census-only work (gateway: ``absent``)
            self.around_reads.append(around)
            route.fulfill(json={"profile_scope": PREVIEW_SCOPE, "messages": [], "has_more": False,
                                "next_cursor": None, "page_cursor": None,
                                "window": {"complete": False, "truncated_by": ["page"]},
                                "anchor": {"state": "absent", "task_id": around.partition(":")[2]}})
            return
        messages = self.history.get(chat_id, [])
        source = f"chat:room-{chat_id}"
        route.fulfill(json={"profile_scope": PREVIEW_SCOPE, "messages": messages, "progress": [],
                            "has_more": False, "next_cursor": None, "page_cursor": f"page:{chat_id}",
                            "window": {"complete": True, "truncated_by": []},
                            "coverage": {"v": 1, "view": source, "upper": {"chat": len(messages), "progress": 0},
                                         "spans": {"chat": {"from": 0, "to": len(messages), "chain": source, "gaps": []},
                                                   "progress": None}}})

    def _tasks(self, route):
        request = route.request
        path = urlparse(request.url).path
        parts = path.split("/")
        task_id, action = parts[3], (parts[4] if len(parts) > 4 else "")
        if request.method == "POST":
            self.posts.append((path, request.post_data_json or {}))
            states = {"pause": "pausing", "resume": "resumed", "hurry": "requested"}
            route.fulfill(json={"ok": True, "task_id": task_id, "state": states.get(action, "pending"),
                                "cancel_state": "pending", "request_id": (request.post_data_json or {}).get("request_id", "")})
            return
        if task_id in self.hold:
            self.held.append((task_id, route))
            return
        self._detail(route, task_id)

    def _detail(self, route, task_id, headers=None):
        detail = self.details.get(task_id)
        if detail is None:
            route.fulfill(status=404, json={"error": "task not found"}, headers=headers)
        else:
            route.fulfill(json=detail, headers=headers)

    def _decision(self, route):
        self.posts.append((urlparse(route.request.url).path, route.request.post_data_json or {}))
        route.fulfill(json={"ok": True, "state": "answered"})

    # -- driving
    def release(self, task_id, tagged=None):
        """Answer the held reads of `task_id`; the one held by the route `tagged` answers marked HELD_READ."""
        for held_id, route in [item for item in self.held if item[0] == task_id]:
            self.held.remove((held_id, route))
            if route is tagged:
                self._detail(route, held_id, headers={HELD_READ: held_id})
            else:
                self._detail(route, held_id)

    def send(self, frame):
        self.sockets[-1].send(json.dumps(frame))

    def refresh(self):
        """Force one page-wide census read (the app's own `projects_changed` path) and let it paint."""
        before = self.state_reads
        self.send({"type": "projects_changed"})
        deadline = time.monotonic() + 15
        while self.state_reads <= before and time.monotonic() < deadline:
            self.page.wait_for_timeout(40)
        assert self.state_reads > before, "the census read never happened"
        self.page.wait_for_timeout(150)
        settle_frames(self.page)

    def disconnect(self, *, hold_reconnect=False):
        count = len(self.sockets)
        if hold_reconnect:
            # Let the real close handler run, but don't let a retry open before the test has seen the outage.
            self.page.evaluate("() => { window.__ouroWs.connect = () => {}; }")
        self.sockets[-1].close()
        return count

    def await_reconnect(self, count, timeout=20, *, release_held=False):
        if release_held:
            self.page.evaluate("() => { const ws = window.__ouroWs; delete ws.connect; ws.connect(); }")
        deadline = time.monotonic() + timeout
        while len(self.sockets) <= count and time.monotonic() < deadline:
            self.page.wait_for_timeout(100)
        assert len(self.sockets) > count, "the page never reconnected"
        self.page.wait_for_function("scope => window.__ouroWs.isConnected() && window.__ouroWs.servingProfileScope() === scope",
                                    arg=PREVIEW_SCOPE, timeout=max(1, (deadline - time.monotonic()) * 1000))

    def set(self, task_id, **fields):
        row = next(row for row in self.activities if row["activity_id"] == task_id)
        row.update(fields)
        for key in [key for key, value in fields.items() if value is None]:
            row.pop(key)

    def drop(self, task_id):
        self.activities = [row for row in self.activities if row["activity_id"] != task_id]

    def decision_posts(self):
        return [post for post in self.posts if "/api/decisions" in post[0]]

def open_app(ui, transport, *, theme="dark", viewport=None):
    page = ui["page"]
    if viewport:
        page.set_viewport_size(viewport)
    origin = urlparse(ui["url"]).netloc
    page.route("**/*", lambda route: route.fallback() if urlparse(route.request.url).netloc == origin else route.abort())
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)})")
    page.add_init_script(_CLIPBOARD)
    page.goto(ui["url"] + "/")
    page.wait_for_selector("#page-chat .rw-trigger", state="attached")
    deadline = time.monotonic() + 15
    while not transport.sockets and time.monotonic() < deadline:
        page.wait_for_timeout(50)
    assert transport.sockets, "the page never opened its socket"
    transport.refresh()
    return page


def open_project(page, project):
    page.evaluate("p => window.dispatchEvent(new CustomEvent('ouro:open-project', {detail: {project: p}}))", project)
    page.wait_for_selector(f"#panel-pchat-{project['id']}", state="attached")
    page.wait_for_function("() => !document.getElementById('project-panel').hidden")
    page.wait_for_selector("#project-panel .project-panel-bar .rw-trigger", state="attached")
    # Docked the panel comes in from the window's edge once its room has painted: geometry is read where it rests.
    page.wait_for_function("() => { const panel = document.getElementById('project-panel'); return panel.classList.contains('open')"
                           " && !panel.getAnimations().some((a) => a.playState === 'running'); }")
    settle_frames(page)
