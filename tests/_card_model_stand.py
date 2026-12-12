"""The server's side of a work card on the real page: one stand for the tests that walk the cards.

``Stand`` answers ``/api/state`` (the census rows with the published ``lead``, ``processing`` and ``model`` control), the chat
history, the catalog and the writes in the published shapes (CLIENT_CONTRACT §5 and §9); ``_serve`` routes a page to it,
``_open`` opens the real page with its cards up and sizes a desk viewport until the transcript is as wide as asked, and
``_show`` brings a card to the middle of the view, ``_launch`` starts the engine. A shared fixture module, never a test: a test imports it from here, not
from another test (docs/development/02-naming-and-boundaries.md).
"""
from __future__ import annotations

import copy
import datetime
import json
import re

import pytest

from tests._work_projection_shared import with_work_fields

ASTRA, GLM, OPUS = "claudexor::codex=gpt-6-astra", "z-ai/glm-5.3", "anthropic::claude-opus-5.5"
KIMI = "moonshotai/kimi-k3-thinking-preview"  # a long name, as real ones are
COGNITION = {"context_mode": "max", "subagents_mode": "auto", "effort_range": {"min": "low", "recommended": "high", "max": "max"}}
# (viewport tag, the transcript width it is sized to or None for a phone's own width, phone)
LAYOUTS = [("desk581", 581, False), ("desk282", 282, False), ("phone390", None, True)]


def _route(model: str) -> dict:
    return {"model": model, "use_local": False}


def _lead(model: str, basis: str, **extra) -> dict:
    return {**_route(model), "basis": basis, **extra}


class Stand:
    """The server's side of the look: Main, each work's published fact, the rooms, and every write it was sent."""

    TASKS = [  # task id, name, census phase, whether the server offers its `model` control
        ("t-follow", "Compare the two parsers", "working", True),
        ("t-own", "Draft the release letter", "working", True),
        ("t-queued", "Sort the inbox", "queued", True),
        ("t-fallback", "Read last night's logs", "working", True),
        ("t-plain", "Summarise the week", "working", False),
        ("t-old", "An older record", "working", False),
    ]

    def __init__(self) -> None:
        # The server dates a departure as an ISO instant in UTC; the page says it in the viewer's clock.
        since = datetime.datetime.now().replace(hour=2, minute=14, second=0, microsecond=0).astimezone(datetime.timezone.utc).isoformat()
        self.main = _route(ASTRA)
        self.leads = {
            "t-follow": _lead(ASTRA, "main"),
            "t-own": _lead(KIMI, "owner"),
            "t-queued": _lead(ASTRA, "main"),
            "t-fallback": _lead(OPUS, "fallback", role="fallback:0", primary=_lead(ASTRA, "main"), since=since,
                                cause="subscription_window_exhausted"),
            "t-plain": _lead(GLM, "mind", since=since, cause="switch_model"),
        }  # t-old publishes no fact: its card keeps today's line
        self.room = {"id": "p7", "name": "Research", "chat_id": 7, "pinned": False, "lifecycle": "active",
                     "cognition": COGNITION, "model_choice": {"kind": "model", **_route(KIMI)}}
        self.writes: list = []
        # The works' published processing facts, as a newer state body carries them (works[].processing: the work's
        # tier and its last call's receipt, what fills the sheet's held line while the sheet is open).
        self.processing: dict = {}
        self.recents = [_route(GLM), _route(KIMI)]  # the owner's recent model routes, as the preferences read gives them
        rows = [{"activity_id": task, "kind": "managed_task", "chat_id": 1, "phase": phase, "task_name": name}
                for task, name, phase, _ in self.TASKS]
        self.census = with_work_fields({"active_chat_activities": rows, "active_chat_activities_complete": True})
        self.history = [{"task_id": task, "chat_id": 1, "role": "assistant", "is_progress": True, "narration": True,
                         "content": f"{name}: reading what is there.", "text": f"{name}: reading what is there.",
                         "suggested_name": name, "model": "gpt-6-astra", "ts": "2026-11-11T02:00:00Z"}
                        for task, name, _, _ in self.TASKS]

    def state(self, real: dict) -> dict:
        body = {**real, **copy.deepcopy(self.census), "supervisor_ready": True, "main_route": self.main,
                "projects": [*real.get("projects", []), self.room]}
        offered = {task for task, _, _, control in self.TASKS if control}
        names = {task: name for task, name, _, _ in self.TASKS}
        for work in body["works"]:
            task = work["episode"]["task_id"]
            work["name"] = names.get(task, work.get("name", ""))  # the server names a work from its stored record; this stand has none, and a work a test adds keeps its own name
            if task in self.leads:
                work["lead"] = self.leads[task]
            if task in self.processing:
                work["processing"] = copy.deepcopy(self.processing[task])
            if task in offered:
                work["controls"] = [*work["controls"], {"action": "model", "target": task}]
        return body

    def queued(self, task: str) -> bool:
        return next(phase for name, _, phase, _ in self.TASKS if name == task) == "queued"

    def task_model(self, task: str, body: dict) -> dict:
        """CLIENT_CONTRACT §5: one act on a work's model; the answer says when it applies and carries the work's fact."""
        assert body.get("request_id"), body
        act = {key: value for key, value in body.items() if key != "request_id"}
        self.writes.append(("task", task, act))
        now, queued = self.leads[task], self.queued(task)
        acting = _route(now["model"])
        if act["action"] == "set":
            wanted = _route(act["model"])
            lead = _lead(wanted["model"], "owner") if queued else _lead(acting["model"], "owner", pending=wanted)
        elif act["action"] == "follow":
            lead = _lead(self.main["model"], "main") if queued or acting == self.main else _lead(acting["model"], "main", pending=self.main)
        elif act["action"] == "keep":
            lead = _lead(acting["model"], "owner")
        else:  # return, wait: back to what it left
            primary = now["primary"]
            lead = _lead(acting["model"], primary["basis"], pending=_route(primary["model"]))
        self.leads[task] = lead
        return {"ok": True, "task_id": task, "applied": "at_start" if queued else "next_step", "lead": lead}

    def chat_model(self, body: dict) -> dict:
        """CLIENT_CONTRACT §9: the model new work starts on in a room or in the Main chat; never Main the role."""
        choice = {key: value for key, value in body.items() if key not in ("project_id", "scope")}
        if body.get("project_id"):
            self.writes.append(("room", body["project_id"], choice))
            previous, self.room["model_choice"] = self.room["model_choice"], {"kind": "main"}
            return {"ok": True, "project_id": body["project_id"], "model_choice": {"kind": "main"}, "previous_model_choice": previous,
                    "choice_token": "stand-room"}
        self.writes.append(("main-chat", "", choice))
        return {"ok": True, "project_id": "", "model_choice": choice, "previous_model_choice": {"kind": "main"}, "choice_token": "stand-main"}

    def main_changed(self, model: str) -> None:
        """Main the role moved (Settings › Models' write): a running follower then has a pending route."""
        self.main = _route(model)
        for task, lead in self.leads.items():
            if lead["basis"] == "main" and not self.queued(task):
                acting = _route(lead["model"])
                self.leads[task] = _lead(acting["model"], "main", **({} if acting == self.main else {"pending": self.main}))
            elif lead["basis"] == "main":
                self.leads[task] = _lead(self.main["model"], "main")


def _catalog() -> dict:
    codex = lambda model: {"provider_id": "claudexor", "provider": "Codex", "source_id": "codex", "id": model, "name": model,  # noqa: E731
                           "value": f"claudexor::codex={model}", "credential_profile_id": "home", "availability": "available"}
    api = lambda provider, label, model, value: {"provider_id": provider, "provider": label, "id": model, "name": model, "value": value}  # noqa: E731
    return {"model_sources": [{"id": "codex", "label": "Codex", "credentialHarness": "codex"}], "errors": [],
            "items": [codex("gpt-6-astra"), codex("gpt-6.1-sol"), api("openrouter", "OpenRouter", GLM, GLM),
                      api("openrouter", "OpenRouter", KIMI, KIMI), api("anthropic", "Anthropic", "claude-opus-5.5", OPUS)]}


def _serve(page, stand: Stand) -> None:
    def state(route):
        route.fulfill(json=stand.state(route.fetch().json()))

    def history(route):
        main = "chat_id=1" in route.request.url or "chat_id" not in route.request.url
        # The page reads only the history of the data profile its document proves: the stand's rows carry the real
        # answer's own claim.
        route.fulfill(json={"profile_scope": route.fetch().json().get("profile_scope"),
                            "messages": stand.history if main else [], "window": {"complete": True}, "page_cursor": "fixture",
                            "next_cursor": None, "has_more": False, "coverage": {"v": 1, "view": "fixture", "upper": {"chat": 1}, "spans": {
                                "chat": {"chain": "fixture", "from": 0, "to": 1, "gaps": []}, "progress": None}}})

    def preferences(route):
        if route.request.method != "GET":
            return route.continue_()
        route.fulfill(json={**route.fetch().json(), "model_recents": stand.recents})

    def task(route):
        task_id = route.request.url.rstrip("/").split("/")[-2]
        route.fulfill(json=stand.task_model(task_id, json.loads(route.request.post_data or "{}")))

    page.route(re.compile(r"/api/state(\?.*)?$"), state)  # the first read, and every later one that names what it holds
    page.route("**/api/chat/history*", history)
    page.route("**/api/ui/preferences", preferences)
    page.route("**/api/model-catalog*", lambda route: route.fulfill(json=_catalog()))
    page.route("**/api/tasks/*/model", task)
    page.route("**/api/owner/chat-model", lambda route: route.fulfill(json=stand.chat_model(json.loads(route.request.post_data or "{}"))))

    def settings(route):  # the real document and its tokens, Main as this stand has it: a change of Main is read on it
        if route.request.method != "GET":
            return route.continue_()
        document = route.fetch().json()
        # The stand's catalog lists OpenRouter and Anthropic models, so the keys they go through can send: a
        # connection the real document holds without its key would say "(no key)" once the page adopts it.
        meta = document.setdefault("_meta", {})
        meta["connections"] = [{**entry, "configured": True} if entry.get("id") in ("openrouter", "anthropic") else entry
                               for entry in meta.get("connections", [])]
        route.fulfill(json={**document, "OUROBOROS_MODEL": stand.main["model"], "USE_LOCAL_MAIN": False})

    page.route(re.compile(r"/api/settings$"), settings)


def _show(page, task: str) -> None:
    """The card in the middle of the transcript, clear of the room's bar and the composer."""
    page.evaluate("(task) => document.querySelector(`.chat-live-card[data-task-id=\"${task}\"]`).scrollIntoView({ block: 'center' })", task)
    page.wait_for_timeout(250)


def _open(page, url: str, tag: str, transcript: int | None) -> None:
    """The real page with its cards up; a desk viewport is then sized until the transcript is as wide as asked."""
    page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    page.wait_for_selector("#chat-input", timeout=30_000)
    # The cards first: they bring the transcript its scrollbar, whose 6 px are taken from the width sized below.
    page.wait_for_function("() => document.querySelectorAll('.chat-live-card .card-model').length >= 5", timeout=30_000)
    for _ in range(4 if transcript else 0):
        page.wait_for_timeout(200)
        now = page.evaluate("() => document.querySelector('#chat-messages').clientWidth")
        if now == transcript:
            break
        size = page.viewport_size
        page.set_viewport_size({"width": size["width"] + transcript - now, "height": size["height"]})
    page.wait_for_timeout(400)
    if transcript:
        assert page.evaluate("() => document.querySelector('#chat-messages').clientWidth") == transcript, tag


def _launch(pw, engine: str, **context):
    """The engine's browser and a page of `context` (a viewport, a phone); the test is skipped where the engine is not installed."""
    from playwright.sync_api import Error as PlaywrightError

    try:
        browser = getattr(pw, engine).launch(headless=True)
    except PlaywrightError as exc:
        pytest.skip(f"{engine} is not installed: {exc}")
    return browser, browser.new_page(**context)
