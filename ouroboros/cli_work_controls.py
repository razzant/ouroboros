"""Terminal work offers, confirmations and receipts; the gateway owns authority and effects.

A work's cascade Stop is an ordered choice of roots; the individual endpoint reports each separately.
A Pause with no settled receipt keeps only its exact request identity in this terminal session (§8 client contract).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterator

from ouroboros import cli_interactive_wire as wire
from ouroboros.cli_interactive_view import one, work_label

LABELS = {"stop": "Stop", "stop_earlier": "Stop earlier work", "wrap_up": "Wrap up, then stop",
          "pause": "Pause", "resume": "Resume", "hurry": "Hurry up", "close": "Close",
          "model": "Change this task’s model in the app"}
STOPS = {"stop", "stop_earlier"}
NOT_SENT = "not sent; the room connection changed"
UNCONFIRMED = "outcome unconfirmed"
STOPPED = "stopped"
RETRY_PAUSE = "Use Retry Pause in Actions when offered to check this same request."


@dataclass(frozen=True)
class Control:
    work_id: str
    episode: str
    action: str
    targets: tuple[str, ...]
    scope: str
    token: str
    unbound_start: bool = False

    def scope_words(self) -> str:
        if self.action in STOPS and self.scope != "single":
            count = len(self.targets)
            if self.action == "stop" and count == 1:
                return "task tree"
            trees = "task tree" if count == 1 else "task trees"
            return (f"{count} earlier {trees}; the current attempt is excluded" if self.action == "stop_earlier"
                    else f"all {count} offered {trees}")
        if self.action == "close" and self.scope == "cascade":
            return "task and its frozen subagents"
        if self.action == "wrap_up" and self.scope != "single":
            return "task and its subagents"
        if self.action in STOPS | {"wrap_up", "close"} and self.scope == "single":
            return f"task {one(self.targets[0])} only"
        if self.scope == "single" or self.targets[0] != self.episode:
            return f"task {one(self.targets[0])}"
        return ""

    def request(self, target: str, nonce: str) -> tuple[str, dict]:
        path = wire.task_path(target)
        if self.action == "close":
            return path + "/cancel", {"stop_policy": "close_expired", "close_expired": self.token}
        if self.action in STOPS | {"wrap_up"}:
            body = {"cascade": self.scope != "single", "stop_action_id": nonce}
            if self.action == "wrap_up":
                body["stop_policy"] = "finalize_then_cancel"
            return path + "/cancel", body
        if self.action == "pause":
            return path + "/pause", {"request_id": nonce, "actor": "owner"}
        return path + "/" + self.action, {"request_id": nonce} if self.action == "hurry" else {}


def controls(work: dict) -> list[Control]:
    work_id = work.get("work_id")
    if not isinstance(work_id, str) or not work_id:
        return []
    episode = wire.mapping(work.get("episode")).get("task_id", "")
    targets: dict[tuple, list[str]] = {}
    for item in wire.rows(work.get("controls")):
        action, task, scope = item.get("action"), item.get("target"), item.get("scope", "")
        token = item.get("close_expired") if action == "close" else ""
        if (not isinstance(action, str) or action not in LABELS or not isinstance(task, str) or not task.strip()
                or task == "active" or scope not in ("", "single", "cascade", "work")):
            continue
        if action == "close" and (not isinstance(token, str) or not token):
            continue
        if action == "model" and work.get("confirmed") is False:
            continue
        # Cascade Stop rows form one ordered offer. Other actions keep their exact target, scope and token.
        key = (action, "cascade", "", "") if action in STOPS and scope != "single" else (action, scope, token, task)
        group = targets.setdefault(key, [])
        if task not in group:
            group.append(task)
    return [Control(work_id, episode, action, tuple(group), scope, token,
                    action == "stop" and scope == "cascade" and work.get("unbound_start") is True)
            for (action, scope, token, _), group in targets.items()]


def reply_items(works: list[dict]) -> list[tuple[str, tuple[str, str, bool]]]:
    """The current episode can be addressed even while it does not execute."""
    targets = []
    for work in works:
        episode = wire.mapping(work.get("episode"))
        task = episode.get("task_id")
        if episode.get("live") is not True or not isinstance(task, str) or not task:
            continue
        members = wire.mapping(wire.mapping(work.get("members")).get("states"))
        state = wire.mapping(members.get(task)) or work
        pause = "Pausing" if state.get("transition") == "pausing" else (
            "Paused" if state.get("activity") == "paused" else "")
        targets.append((one(work.get("name") or "Current work"), task, pause))
    names = [name for name, _, _ in targets]
    items = []
    for name, task, pause in targets:
        name = work_label(name, task, names)
        items.append((f"{name} · {pause}" if pause else name, (task, name, bool(pause))))
    return items


def _resume_words(body: dict) -> str:
    words = one(body.get("message"))
    hold = wire.mapping(body.get("project_admission_hold"))
    explanation = one(hold.get("explanation") or hold.get("label"))
    if explanation and explanation not in words:
        words = f"{words} {explanation}".strip()
    if body.get("held") is True:
        blockers = []
        for b in wire.rows(body.get("blockers")):
            if b.get("kind") == "running_member" and b.get("task_id"):
                blockers.append(f"task {one(b['task_id'])} is still running")
            elif b.get("kind") == "dispatchable_member" and b.get("task_id"):
                blockers.append(f"task {one(b['task_id'])} is queued")
        reason = "; ".join(dict.fromkeys(blockers))
        waiting = f"Still waiting for earlier work: {reason}." if reason else "Still waiting for earlier work."
        return f"{words or 'Resume accepted.'} {waiting}"
    return words


def _resume_choice_words(body: dict, target: str, room: str, origin: str) -> str:
    ids = body.get("acceptable_unknown")
    if not isinstance(ids, list) or not ids:
        return ""
    lines, shown = [], set()
    for blocker in wire.rows(body.get("blockers")):
        choice = one(blocker.get("choice_id") or blocker.get("operation_id") or blocker.get("attempt_id")
                     or blocker.get("receipt_id"))
        request = one(blocker.get("invocation_id") or blocker.get("run_id"))
        evidence = ("; read-only" if blocker.get("read_only") is True
                    else "; changes to files are not ruled out" if blocker.get("invocation_id") else "")
        lines.append(f"  Task {one(blocker.get('task_id')) or 'unknown'}"
                     + (f" · start request {request}" if request else "")
                     + (f" · decision ID {choice}" if choice else "") + evidence)
        shown.add(choice)
    lines.extend(f"  Decision ID {one(key)} · request details unavailable" for key in ids if one(key) not in shown)
    return "\n".join([
        "Resume without these results is a separate choice. An unconfirmed start may still run or spend money.",
        *lines,
        f"In {room} at {origin}/, find the card for task {one(target)}. Open Stop… → Resume and review Resume anyway if offered.",
    ])


def _accepted(action: str, receipt: dict) -> str:
    if receipt.get("ok") is not True:
        return UNCONFIRMED
    pending = receipt.get("cancel_state") == "pending"
    if action in STOPS:
        return "requested; still stopping" if pending else STOPPED
    if action == "wrap_up":
        if pending and receipt.get("stop_policy") == "immediate":
            return "immediate Stop already stands; still stopping"
        return "wrap-up requested; still stopping" if pending else STOPPED
    if action == "close":
        if pending:
            return "close requested; still checking the saved work"
        return "the saved result was kept" if receipt.get("reason_code") == "result_kept" else "closed"
    if action == "pause":
        if receipt.get("latch_pending") is True:
            return "pause recorded; still taking hold"
        return {"released": "this Pause was already released; no new Pause was requested", "paused": "task tree paused",
                "requested": "pause recorded; still pausing"}.get(one(receipt.get("state")), UNCONFIRMED)
    if action == "hurry":
        if receipt.get("state") == "not_applied_before_terminal":
            return "task ended before Hurry up took effect"
        if receipt.get("state") == "applied":
            return "Hurry up applied"
        return "already requested" if receipt.get("duplicate") is True else "requested for the next work boundary"
    words = _resume_words(receipt)
    if words and (receipt.get("message") or receipt.get("held") is True):
        return words
    if receipt.get("tree_only") is True:
        return "resumed; choose which subagents continue"
    return f"Resume accepted. {words}".strip()


def _failed(action: str, exc: wire.WireError) -> tuple[str, bool]:
    body, status = exc.payload, exc.status
    code = body.get("reason_code")
    if action in STOPS | {"wrap_up"} and status == 404:
        return "nothing to stop; no active target was found", False
    if action == "close" and code == "expired_park_partly_closed":
        return "partly closed; changed work was left alone", False
    refused = (300 <= status < 500 or (action == "resume" and status == 503 and body.get("resume_refused") is True)
               or (status == 503 and (code == "cancel_intent_write_failed"
                                     or (code == "cancel_intent_projection_corrupt" and not body.get("request_id")))))
    if not refused:
        # A generic 5xx is not a no-effect receipt. Pause's "pause_record_unwritable" can follow a durable fence.
        return f"{UNCONFIRMED}: {one(exc)}", True
    details = (_resume_words(body) if action == "resume" else "") or one(exc)
    return f"not accepted: {details}", False


class WorkActions:
    """Work actions for one installation session; moving a task between rooms does not change its address."""

    def __init__(self, new_id: Callable[[], str]):
        self.new_id = new_id
        self.pauses: dict[str, str] = {}

    def label(self, choice: Control) -> str:
        return "Retry Pause" if choice.action == "pause" and choice.targets[0] in self.pauses else LABELS[choice.action]

    @staticmethod
    def attention(state: dict, chat: int, room: str, origin: str) -> Iterator[str]:
        """Name the existing app door for a placed owner action, even when its work lives elsewhere."""
        current = wire.mapping(wire.mapping(state.get("rooms")).get(str(chat)))
        attention = {row["task_id"]: row for row in wire.rows(state.get("main_attention"))
                     if isinstance(row.get("task_id"), str) and wire.chat_id(row.get("chat_id")) == chat}
        for item in wire.rows(current.get("turn")):
            task = item.get("task_id")
            if item.get("kind") != "action" or not isinstance(task, str) or not task:
                continue
            row = attention.get(task, {})
            name = one(row.get("suggested_name") or row.get("task_name") or row.get("title"))
            kind = "subagent" if row.get("delegation_role") == "subagent" else "task"
            subject = f"{name} ({kind} {one(task)})" if name else f"{kind} {one(task)}"
            if item.get("code") != "model_access" and not item.get("wait_id") and row.get("can_resume") is True:
                project = one(row.get("project_name"))
                place = f" for {project}" if project else (f" for {room}" if chat != 1 else "")
                yield f"Resume {subject}: open Main at {origin}/ and find its action{place} under work waiting for you."
                continue
            wait_id = item.get("wait_id")
            wait = (wire.mapping(wire.mapping(row.get("model_waits")).get(wait_id))
                    if isinstance(wait_id, str) else {})
            if item.get("code") != "model_access" or not wait:
                yield f"Action details for {subject} are not confirmed."
                continue
            model = f" · {one(wait['model'])}" if wait.get("model") else ""
            address = f"the model wait for {subject} in {room} at {origin}/"
            if (wait.get("access_reason", wait.get("reason")) == "auth"
                    and wait.get("availability_observation") != "unavailable"):
                account = (f" for {one(wait['credential_harness'])} account {one(wait['credential_profile_id'])}"
                           if wait.get("credential_harness") and wait.get("credential_profile_id") else "")
                yield f"Sign in again{account}{model}: open {address}."
            else:
                yield f"Model access needed{model}: open {address}."

    def items(self, works: list[dict]) -> list[tuple[str, tuple[Control, str]]]:
        names = [one(work.get("name") or "Current work") for work in works]
        items = []
        for work, name in zip(works, names):
            for choice in controls(work):
                named = work_label(name, one(choice.episode or choice.work_id), names)
                scope = choice.scope_words()
                text = f"{self.label(choice)}: {named}" + (f" · {scope}" if scope else "")
                items.append((text, (choice, named)))
        return items

    async def run(self, session: Any, view: Any, ws: Any, choice: Control, name: str) -> None:
        action = choice.action
        label = f"{self.label(choice)}: {name}"
        term = session.term
        if action in STOPS | {"wrap_up", "close"}:
            scope = choice.scope_words() or "the current attempt"
            context = ((f"{label} · {scope}: {', '.join(one(task) for task in choice.targets)}", ""),)
            if choice.unbound_start:
                context += (("Stop cannot reach a delegated start whose outcome is still unknown.", "system"),)
            if (await term.ask(f"{label}? [y/N] ", context=context) or "").strip().casefold() not in {"y", "yes"}:
                return
        state = await session.read_state()
        if not session.same(view, ws) or not any(choice in controls(work) for work in session.works(state)):
            term.say("This exact action is no longer confirmed. Open Actions again.", "system")
            return
        if action == "model":
            term.say(f"Open {session.gateway.base_url}/ in the app or browser. In {one(view.room.title)}, click the "
                     f"model on the card for {name} (task {one(choice.targets[0])}).")
            return
        if len(choice.targets) > 1:
            term.say(f"{label} · {len(choice.targets)} task trees:")
        stopped = 0
        for target in choice.targets:
            # Preserve the confirmed order (held Continue first). Never add new roots or replay a POST in this loop.
            words = await self._post(session, view, ws, choice, target)
            subject = f"  {one(target)}" if len(choice.targets) > 1 else label
            if len(choice.targets) == 1:
                subject += f" (task {one(target)})"
            term.say(f"{subject} — {words}", "system")
            stopped += words == STOPPED
        if len(choice.targets) > 1:
            term.say(f"{stopped} of {len(choice.targets)} task trees confirmed stopped.")
        if session.same(view, ws):
            session.refresh_state()

    async def _post(self, session: Any, view: Any, ws: Any, choice: Control, target: str) -> str:
        if not session.same(view, ws):
            return NOT_SENT
        gateway, room = session.gateway, one(view.room.title)
        action = choice.action
        previous = self.pauses.get(target) if action == "pause" else None
        nonce = previous or self.new_id()
        path, body = choice.request(target, nonce)
        try:
            receipt = await gateway.call("POST", path, body)
        except wire.WireError as exc:
            if session.profile_lost(exc, view, ws):
                return NOT_SENT
            words, unknown = _failed(action, exc)
            if action == "resume" and exc.status == 409 and (
                choice_words := _resume_choice_words(exc.payload, target, room, gateway.base_url)
            ):
                return f"{words}\n{choice_words}"
            if action != "pause":
                return f"{words} · Check the task in the app before acting again." if unknown else words
            if previous and not unknown:
                return f"{words} The earlier Pause is still unresolved. {RETRY_PAUSE}"
            if unknown:
                self.pauses[target] = nonce
                return f"{words} {RETRY_PAUSE}"
            return words
        words = _accepted(action, receipt)
        if action == "pause":
            if words == UNCONFIRMED or receipt.get("latch_pending") is True:
                self.pauses[target] = nonce
                return f"{words}. {RETRY_PAUSE}"
            self.pauses.pop(target, None)
        return words
