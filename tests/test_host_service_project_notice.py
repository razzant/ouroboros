"""A synthetic mailbox delivers queued notices through the real Host Service."""

import asyncio
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import httpx
from starlette.applications import Starlette

from ouroboros import dialogue_store
from ouroboros.gateway.extensions import skill_setup_routes
from ouroboros.gateway.history import _assemble_history_response
from ouroboros.gateway.host_service import create_host_service_app
from ouroboros.projects_registry import create_project, update_project
from ouroboros.skill_loader import find_skill
from supervisor import message_bus
from tests.test_host_service_api import _seed_token


class LostReply(Exception):
    pass


def _post(app, path, **kwargs):
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.post(path, **kwargs)

    return asyncio.run(request())


class SyntheticMailbox:
    """The skill owns a queued delivery and retains it until the host confirms."""

    def __init__(self, project_id):
        self.pending = {"project_id": project_id, "delivery_key": "mailbox:42", "text": "A parcel is ready for pickup."}

    def deliver(self, app, *, acknowledge=True):
        response = _post(app, "/project-notice", headers={"X-Skill-Token": "mailbox-token"}, json=self.pending)
        if acknowledge and response.status_code == 200:
            self.pending = None
        return response


@pytest.fixture
def mailbox(tmp_path, monkeypatch):
    _seed_token(tmp_path, skill="synthetic-mailbox", token="mailbox-token",
                manifest_permissions=["project_notice", "notify_owner"], permissions=["notify_owner"])
    monkeypatch.setenv("TELEGRAM_MIRROR_MODE", "all")
    frames, published, replies = [], [], []
    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = frames.append
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
    monkeypatch.setattr(message_bus, "publish_event", lambda topic, data: published.append((topic, data)))

    def unexpected(*args, **kwargs):
        pytest.fail("A Project notice started conversation work")

    monkeypatch.setattr(bridge, "enqueue_local_message", unexpected)
    p = create_project(tmp_path, "mail")
    other = create_project(tmp_path, "other")
    bridge.subscribe_response(p["chat_id"], replies.append)
    owner_app = Starlette(routes=skill_setup_routes())
    owner_app.state.drive_root = tmp_path
    owner_app.state.repo_dir = tmp_path / "repo"
    return SimpleNamespace(root=tmp_path, project=p, other=other, host=create_host_service_app(tmp_path),
                           owner=owner_app, frames=frames, published=published, replies=replies)


def _grant(mailbox, allowed=True):
    skill = find_skill(mailbox.root, "synthetic-mailbox")
    response = _post(mailbox.owner, "/api/skills/synthetic-mailbox/grants",
                                  json={"expected_content_hash": skill.content_hash,
                                        "project_notice": {"project_id": "mail", "allowed": allowed}})
    assert response.status_code == 200, response.text
    assert response.json()["project_notice"]["allowed"] is allowed
    # Owner-side lifecycle updates are outside the skill delivery under test.
    mailbox.frames.clear()
    mailbox.published.clear()


def _history(mailbox, chat_id):
    return json.loads(_assemble_history_response(mailbox.root, chat_id, 50, 50))["messages"]


def test_mailbox_replays_committed_reply_in_a_fresh_host_process(mailbox):
    _grant(mailbox)
    skill = SyntheticMailbox("mail")
    sent = {}

    async def lose_reply(scope, receive, send):
        async def drop(message):
            if message["type"] == "http.response.body":
                sent.update(json.loads(message["body"]))
                raise LostReply
        await mailbox.host(scope, receive, drop)

    with pytest.raises(LostReply):
        skill.deliver(lose_reply)
    assert sent["ok"] is True and skill.pending
    run = subprocess.run([sys.executable, "-c", """
import json, pathlib, sys
from ouroboros.gateway.host_service import create_host_service_app
from supervisor import message_bus
from tests.test_host_service_project_notice import _post

root = pathlib.Path(sys.argv[1])
message_bus.DATA_DIR = root
message_bus._BRIDGE = message_bus.LocalChatBridge({})
body = json.loads(sys.argv[2])
headers = {"X-Skill-Token": "mailbox-token"}
app = create_host_service_app(root)
replay = _post(app, "/project-notice", headers=headers, json=body)
conflict = _post(app, "/project-notice", headers=headers, json={**body, "text": "Different text."})
print(json.dumps([replay.status_code, replay.json(), conflict.status_code]))
""", str(mailbox.root), json.dumps(skill.pending)], check=True, capture_output=True, text=True, timeout=20)
    assert json.loads(run.stdout) == [200, sent, 409]

    [row] = _history(mailbox, mailbox.project["chat_id"])
    assert (row["source"], row["system_type"], row["role"], row["text"]) == (
        "synthetic-mailbox", "project_notice", "system", "Notice · synthetic-mailbox\nA parcel is ready for pickup.")
    assert row["ts"] == sent["ts"]
    assert not row.get("task_id") and not row.get("attachments") and not row.get("reply_to")
    assert _history(mailbox, 1) == _history(mailbox, mailbox.other["chat_id"]) == []
    [frame] = [f for f in mailbox.frames if f.get("system_type") == "project_notice"]
    assert frame["chat_id"] == mailbox.project["chat_id"] and frame["project_thread"] is True
    assert not mailbox.published and not mailbox.replies
    update_project(mailbox.root, "mail", closed={"at": row["ts"], "by": "owner", "note": "Mailbox closed."})
    assert SyntheticMailbox("mail").deliver(mailbox.host).status_code == 403
    update_project(mailbox.root, "mail", closed=None)
    [reopened] = _history(mailbox, mailbox.project["chat_id"])
    assert (reopened["ts"], reopened["text"]) == (row["ts"], row["text"])


def test_scope_and_text_only(mailbox):
    assert SyntheticMailbox("mail").deliver(mailbox.host).status_code == 403
    _grant(mailbox)
    assert SyntheticMailbox("other").deliver(mailbox.host).status_code == 403
    skill = SyntheticMailbox("mail")
    skill.pending["attachments"] = []
    assert skill.deliver(mailbox.host).status_code == 400
    assert _history(mailbox, mailbox.project["chat_id"]) == []


def test_denied_destination_has_one_public_response(mailbox):
    for project_id in ("mail", "other", "not-created"):
        denial = SyntheticMailbox(project_id).deliver(mailbox.host)
        assert denial.status_code == 403
        assert denial.json()["error"] == "Project notice access is unavailable"
    assert _history(mailbox, mailbox.project["chat_id"]) == []
    assert _history(mailbox, mailbox.other["chat_id"]) == []


def test_concurrent_retries_publish_once(mailbox):
    _grant(mailbox)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = [
            pool.submit(SyntheticMailbox("mail").deliver, mailbox.host)
            for _ in range(2)
        ]
        responses = [call.result(timeout=10) for call in (first, second)]
    assert [response.status_code for response in responses] == [200, 200]
    assert responses[0].json() == responses[1].json()
    assert len(_history(mailbox, mailbox.project["chat_id"])) == 1
    assert len([frame for frame in mailbox.frames if frame.get("system_type") == "project_notice"]) == 1


def test_revocation_while_delivery_queued(mailbox, monkeypatch):
    from ouroboros.gateway import host_project_notice

    _grant(mailbox)
    reached, resume = threading.Event(), threading.Event()
    original = dialogue_store.append

    def append(*args, **kwargs):
        if kwargs.get("project_notice_guard") is not None:
            reached.set()
            assert resume.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(host_project_notice.dialogue_store, "append", append)
    with ThreadPoolExecutor(max_workers=1) as pool:
        delivery = pool.submit(SyntheticMailbox("mail").deliver, mailbox.host)
        try:
            assert reached.wait(5)
            _grant(mailbox, False)
        finally:
            resume.set()
        assert delivery.result(timeout=5).status_code == 403
    assert _history(mailbox, mailbox.project["chat_id"]) == []
    assert not mailbox.published and not mailbox.replies


def test_project_close_and_delivery_have_one_commit_order(mailbox, monkeypatch):
    from ouroboros.gateway import host_project_notice

    _grant(mailbox)
    checked, resume = threading.Event(), threading.Event()
    original = host_project_notice.project_notice_grant

    @contextmanager
    def hold_after_project_check(*args, **kwargs):
        with original(*args, **kwargs) as granted:
            checked.set()
            assert resume.wait(5)
            yield granted

    monkeypatch.setattr(host_project_notice, "project_notice_grant", hold_after_project_check)
    close = {"at": "2026-01-01T00:00:00+00:00", "by": "owner", "note": "Close synthetic Project"}
    with ThreadPoolExecutor(max_workers=1) as pool:
        delivery = pool.submit(SyntheticMailbox("mail").deliver, mailbox.host)
        try:
            assert checked.wait(5)
            with pytest.raises(TimeoutError):
                update_project(mailbox.root, "mail", closed=close, lock_wait_sec=0.1)
        finally:
            resume.set()
        assert delivery.result(timeout=5).status_code == 200
    assert update_project(mailbox.root, "mail", closed=close)["closed"] == close
    assert SyntheticMailbox("mail").deliver(mailbox.host).status_code == 403
    assert len(_history(mailbox, mailbox.project["chat_id"])) == 1


def test_sync_delivery_uses_current_grant_and_original_row(mailbox):
    from ouroboros.dialogue_store import ProjectNoticeConflict
    from ouroboros.gateway.host_project_notice import _deliver
    from ouroboros.gateway.host_service import HostServiceAuthError
    from ouroboros.skill_grant_follow import set_project_notice_grant

    ctx = mailbox.host.state.host_service_context
    name, token = ctx.authenticate_token_payload("mailbox-token")
    skill = find_skill(mailbox.root, name)
    set_project_notice_grant(mailbox.root, skill, "mail", True)

    def deliver(project="mail", text="A parcel is ready for pickup."):
        return _deliver(ctx, name, token, project, "mailbox:42", text)

    with pytest.raises(HostServiceAuthError):
        deliver("other")
    barrier = threading.Barrier(2)

    def simultaneous_delivery():
        barrier.wait(timeout=5)
        return deliver()

    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(simultaneous_delivery)
        two = pool.submit(simultaneous_delivery)
        assert one.result(timeout=10) == two.result(timeout=10)
    with pytest.raises(ProjectNoticeConflict):
        deliver(text="Different text.")
    set_project_notice_grant(mailbox.root, skill, "mail", False)
    with pytest.raises(HostServiceAuthError):
        deliver()
    assert len(_history(mailbox, mailbox.project["chat_id"])) == 1
    assert _history(mailbox, 1) == []
    assert len([frame for frame in mailbox.frames if frame.get("system_type") == "project_notice"]) == 1
    assert not mailbox.published and not mailbox.replies
