"""A synthetic mailbox leaves notes in Projects through the real Host Service under one ordinary grant."""

import asyncio
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import httpx
from starlette.applications import Starlette

from ouroboros import task_store, usage_store
from ouroboros.gateway.extensions import skill_setup_routes
# Bind the notice handler to the real host_service._authenticated at collection: a lazy first
# import inside a Places test that temporarily replaces it would keep that stub after teardown.
from ouroboros.gateway import host_project_notice
from ouroboros.gateway.host_service import create_host_service_app
from ouroboros.gateway.router import _room_reading_routes
from ouroboros.projects_registry import create_project, update_project
from ouroboros.skill_loader import find_skill
from supervisor import message_bus
from tests._host_service_shared import _seed_token


class LostReply(Exception):
    pass


def _request(app, method, path, **kwargs):
    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://testserver") as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(request())


def _post(app, path, **kwargs):
    return _request(app, "POST", path, **kwargs)


class SyntheticMailbox:
    """The skill owns a queued delivery and retains it until the host confirms."""

    def __init__(self, project_id):
        self.pending = {"project_id": project_id, "delivery_key": "mailbox:42", "text": "A parcel is ready for pickup."}

    def deliver(self, app, *, acknowledge=True, token="mailbox-token"):
        response = _post(app, "/project-notice", headers={"X-Skill-Token": token}, json=self.pending)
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
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 7})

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


def _grant(mailbox, token=None):
    """The owner's ordinary Grant access for the skill's current files (the card's button)."""
    skill = find_skill(mailbox.root, "synthetic-mailbox")
    response = _post(mailbox.owner, "/api/skills/synthetic-mailbox/grants",
                     json={"expected_content_hash": skill.content_hash, "items": ["project_notice"]})
    assert response.status_code == 200, response.text
    assert "project_notice" in response.json()["granted_permissions"]
    # Owner-side lifecycle updates are outside the skill delivery under test.
    mailbox.frames.clear()
    mailbox.published.clear()


def _read_history(root, chat_id):
    app = Starlette(routes=_room_reading_routes(root))
    response = _request(app, "GET", "/api/chat/history", params={"chat_id": chat_id, "reason": "open"})
    assert response.status_code == 200, response.text
    return response.json()["messages"]


def _history(mailbox, chat_id):
    return _read_history(mailbox.root, chat_id)


def test_mailbox_replays_committed_reply_in_a_fresh_host_process(mailbox):
    _grant(mailbox)
    skill = SyntheticMailbox("mail")
    sent = {}
    assert task_store.task_ids(mailbox.root) == usage_store.read_usage_records(mailbox.root) == []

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
from tests.test_host_service_project_notice import _post, _read_history

root = pathlib.Path(sys.argv[1])
message_bus.DATA_DIR = root
message_bus._BRIDGE = message_bus.LocalChatBridge({})
body = json.loads(sys.argv[2])
headers = {"X-Skill-Token": "mailbox-token"}
app = create_host_service_app(root)
cold_history = _read_history(root, int(sys.argv[3]))
replay = _post(app, "/project-notice", headers=headers, json=body)
conflict = _post(app, "/project-notice", headers=headers, json={**body, "text": "Different text."})
print(json.dumps([replay.status_code, replay.json(), conflict.status_code, cold_history]))
""", str(mailbox.root), json.dumps(skill.pending), str(mailbox.project["chat_id"])],
        check=True, capture_output=True, text=True, timeout=20)
    status, replay, conflict, cold_history = json.loads(run.stdout)
    assert (status, replay, conflict) == (200, sent, 409)

    [row] = cold_history
    assert (row["source"], row["system_type"], row["role"], row["text"]) == (
        "synthetic-mailbox", "project_notice", "system", "Notice · synthetic-mailbox\nA parcel is ready for pickup.")
    assert row["ts"] == sent["ts"]
    assert not row.get("task_id") and not row.get("attachments") and not row.get("reply_to")
    assert _history(mailbox, mailbox.project["chat_id"]) == cold_history
    assert _history(mailbox, 1) == _history(mailbox, mailbox.other["chat_id"]) == []
    [frame] = [f for f in mailbox.frames if f.get("system_type") == "project_notice"]
    assert frame["chat_id"] == mailbox.project["chat_id"] and frame["project_thread"] is True
    assert not mailbox.published and not mailbox.replies
    assert task_store.task_ids(mailbox.root) == usage_store.read_usage_records(mailbox.root) == []
    update_project(mailbox.root, "mail", closed={"at": row["ts"], "by": "owner", "note": "Mailbox closed."})
    assert SyntheticMailbox("mail").deliver(mailbox.host).status_code == 403
    update_project(mailbox.root, "mail", closed=None)
    [reopened] = _history(mailbox, mailbox.project["chat_id"])
    assert (reopened["ts"], reopened["text"]) == (row["ts"], row["text"])


def test_scope_and_text_only(mailbox):
    assert SyntheticMailbox("mail").deliver(mailbox.host).status_code == 403
    _grant(mailbox)
    skill = SyntheticMailbox("mail")
    skill.pending["attachments"] = []
    assert skill.deliver(mailbox.host).status_code == 400
    for text in ("Two\nlines", "", "x" * 401):
        assert _post(mailbox.host, "/project-notice", headers={"X-Skill-Token": "mailbox-token"},
                     json={"project_id": "mail", "delivery_key": "mailbox:9", "text": text}).status_code == 400
    assert _history(mailbox, mailbox.project["chat_id"]) == []


def test_old_notify_grant_or_enabling_gives_no_project_notice(mailbox):
    from ouroboros.skill_loader import grant_status_for_skill

    skill = find_skill(mailbox.root, "synthetic-mailbox")
    status = grant_status_for_skill(mailbox.root, skill)
    assert skill.enabled and status["granted_permissions"] == ["notify_owner"]
    assert status["missing_permissions"] == ["project_notice"]
    refused = SyntheticMailbox("mail").deliver(mailbox.host)
    assert refused.status_code == 403 and "project_notice" in refused.json()["error"]
    assert _history(mailbox, mailbox.project["chat_id"]) == []


@pytest.mark.parametrize("auto", [True, False])
def test_reviewed_auto_grant_or_the_grant_access_button(mailbox, monkeypatch, auto):
    from ouroboros.skill_loader import auto_grant_if_enabled

    monkeypatch.setattr("ouroboros.config.get_auto_grant_enabled", lambda: auto)
    outcome = auto_grant_if_enabled(mailbox.root, find_skill(mailbox.root, "synthetic-mailbox"))
    assert ("project_notice" in outcome.granted_permissions) is auto
    response = SyntheticMailbox("mail").deliver(mailbox.host)
    assert response.status_code == (200 if auto else 403), response.text
    if not auto:
        _grant(mailbox)
        assert SyntheticMailbox("mail").deliver(mailbox.host).status_code == 200
    assert len(_history(mailbox, mailbox.project["chat_id"])) == 1


def test_one_grant_covers_every_open_project_including_a_later_one(mailbox):
    _grant(mailbox)
    rows = {}
    later = create_project(mailbox.root, "later")
    for project in (mailbox.project, mailbox.other, later):
        response = SyntheticMailbox(project["id"]).deliver(mailbox.host)  # the same key in each Project
        assert response.status_code == 200, response.text
        assert response.json()["chat_id"] == project["chat_id"]
        [rows[project["id"]]] = _history(mailbox, project["chat_id"])
    assert {row["text"] for row in rows.values()} == {"Notice · synthetic-mailbox\nA parcel is ready for pickup."}
    assert _history(mailbox, 1) == []


def test_no_open_project_is_never_main(mailbox):
    _grant(mailbox)
    update_project(mailbox.root, "other", closed={"at": "2026-01-01T00:00:00+00:00", "by": "owner", "note": "Closed."})
    for address in ("main", "missing", "other"):
        refused = SyntheticMailbox(address).deliver(mailbox.host)
        assert refused.status_code == 403 and "open Project" in refused.json()["error"], address
    for address in ("1", "Mail", "../mail"):
        assert SyntheticMailbox(address).deliver(mailbox.host).status_code in {400, 403}, address
    assert _history(mailbox, 1) == _history(mailbox, mailbox.other["chat_id"]) == []
    assert _history(mailbox, mailbox.project["chat_id"]) == []
    assert not mailbox.frames and not mailbox.published


def test_a_line_addressed_before_a_close_is_not_taken_by_the_reopened_project(mailbox, monkeypatch):
    """``expected_incarnation`` names the room a line was written for, as a work's placement gives it. Closed and
    reopened since, the Project is open again and is not that room: the old address writes nothing, not even the
    replay of a row it once wrote, while the room's identity now and a request without the field are taken as
    before. An identity that cannot be proved is not a refusal: the line is asked again."""
    from ouroboros.project_closure import return_identity
    from ouroboros.projects_registry import PROJECT_ACTIVE, get_reserved_project

    _grant(mailbox)

    def identity():
        return return_identity(get_reserved_project(mailbox.root, "mail", strict=True), "mail", PROJECT_ACTIVE)

    def deliver(key, project_id="mail", **more):
        return _post(mailbox.host, "/project-notice", headers={"X-Skill-Token": "mailbox-token"},
                     json={"project_id": project_id, "delivery_key": key, "text": "A parcel is ready.", **more})

    before = identity()
    assert before and deliver("mailbox:1", expected_incarnation=before).status_code == 200
    update_project(mailbox.root, "mail", closed={"at": "2026-01-01T00:00:00+00:00", "by": "owner", "note": "Closed."})
    assert deliver("mailbox:2", expected_incarnation=before).status_code == 403
    update_project(mailbox.root, "mail", closed=None)
    after = identity()
    assert after and after != before
    for key in ("mailbox:1", "mailbox:2"):  # the row written before the close, and a line never written
        stale = deliver(key, expected_incarnation=before)
        assert stale.status_code == 403 and "addressed to" in stale.json()["error"], key
    assert len(_history(mailbox, mailbox.project["chat_id"])) == 1
    assert deliver("mailbox:2", expected_incarnation=after).status_code == 200
    assert deliver("mailbox:3").status_code == 200  # the three fields alone, as every earlier caller sends them
    assert len(_history(mailbox, mailbox.project["chat_id"])) == 3
    for value in ("", 7, None, [after]):
        assert deliver("mailbox:4", expected_incarnation=value).status_code == 400, value
    assert deliver("mailbox:4", project_id=None, expected_incarnation=after).status_code == 400  # Main has none
    monkeypatch.setattr(host_project_notice, "return_identity", lambda *_: None)
    unproved = deliver("mailbox:4", expected_incarnation=after)
    assert unproved.status_code == 503 and unproved.json() == {"ok": False, "status": "not_confirmed"}
    assert len(_history(mailbox, mailbox.project["chat_id"])) == 3 and _history(mailbox, 1) == []


def test_a_skill_without_the_permission_or_switched_off_is_refused(mailbox):
    from ouroboros.skill_loader import save_enabled

    _seed_token(mailbox.root, skill="plain-notifier", token="plain-token",
                manifest_permissions=["notify_owner"], permissions=["notify_owner"])
    plain = SyntheticMailbox("mail").deliver(mailbox.host, token="plain-token")
    assert plain.status_code == 403 and "project_notice" in plain.json()["error"]
    _grant(mailbox)
    save_enabled(mailbox.root, "synthetic-mailbox", False)
    off = SyntheticMailbox("mail").deliver(mailbox.host)
    assert off.status_code == 403 and "disabled" in off.json()["error"]
    assert _history(mailbox, mailbox.project["chat_id"]) == []


@pytest.mark.parametrize("change", ["off", "new_bytes"])
def test_a_change_while_the_body_is_read_refuses_the_write(mailbox, monkeypatch, change):
    """The deciding admission sits after the body, beside the write: a request begun before Off or new bytes fails."""
    from ouroboros.skill_loader import save_enabled

    _grant(mailbox)
    real = host_project_notice.sanitize_project_id

    def change_mid_request(value):
        if change == "off":
            save_enabled(mailbox.root, "synthetic-mailbox", False)
        else:
            plugin = mailbox.root / "skills" / "external" / "synthetic-mailbox" / "plugin.py"
            plugin.write_text(plugin.read_text(encoding="utf-8") + "# in flight\n", encoding="utf-8")
        return real(value)

    monkeypatch.setattr(host_project_notice, "sanitize_project_id", change_mid_request)
    response = SyntheticMailbox("mail").deliver(mailbox.host)
    assert response.status_code == 403, response.text
    assert _history(mailbox, mailbox.project["chat_id"]) == [] and not mailbox.frames


def test_new_bytes_need_their_own_grant_and_old_keys_replay(mailbox):
    from ouroboros.extension_plugin_api import mint_skill_token
    from ouroboros.skill_loader import SkillReviewState, save_review_state

    _grant(mailbox)
    first = SyntheticMailbox("mail")
    original_text = first.pending["text"]
    sent = first.deliver(mailbox.host)
    assert sent.status_code == 200, sent.text
    original = find_skill(mailbox.root, "synthetic-mailbox")
    payload_dir = mailbox.root / "skills" / "external" / original.name
    plugin = payload_dir / "plugin.py"
    plugin.write_text(plugin.read_text(encoding="utf-8") + "# new routing\n", encoding="utf-8")  # version unchanged
    updated = find_skill(mailbox.root, original.name)
    assert updated.content_hash != original.content_hash and updated.manifest.version == original.manifest.version
    # Seed the fixture's new review verdict; token rotation and the owner's grant call are real.
    save_review_state(mailbox.root, updated.name, SkillReviewState(status="pass", content_hash=updated.content_hash))
    token = mint_skill_token(mailbox.root / "state" / "skills" / updated.name, updated.name, payload_dir)
    assert token != "mailbox-token"
    assert SyntheticMailbox("mail").deliver(mailbox.host).status_code == 403  # the old token is stale
    identity = _request(mailbox.host, "GET", "/identity", headers={"X-Skill-Token": token})
    assert identity.status_code == 200 and identity.json()["project_notice_version"] == 2
    retry = SyntheticMailbox("mail")
    refused = retry.deliver(mailbox.host, token=token)
    assert refused.status_code == 403 and "project_notice" in refused.json()["error"]
    _grant(mailbox)
    replay = retry.deliver(mailbox.host, token=token)
    assert (replay.status_code, replay.json()) == (200, sent.json())
    conflict = SyntheticMailbox("mail")
    conflict.pending["text"] = "Pickup moved to Friday."
    assert conflict.deliver(mailbox.host, token=token).status_code == 409
    fresh = SyntheticMailbox("mail")
    fresh.pending.update(delivery_key="mailbox:43", text="Pickup moved to Friday.")
    accepted = fresh.deliver(mailbox.host, token=token)
    assert accepted.status_code == 200, accepted.text
    first_row, second_row = _history(mailbox, mailbox.project["chat_id"])
    assert first_row["text"].endswith(original_text) and second_row["text"].endswith("Pickup moved to Friday.")
    assert len([frame for frame in mailbox.frames if frame.get("system_type") == "project_notice"]) == 1


def test_notify_owner_is_unchanged_beside_project_notices(mailbox):
    _grant(mailbox)
    response = _post(mailbox.host, "/notify", headers={"X-Skill-Token": "mailbox-token"},
                     json={"text": "A parcel is ready for pickup."})
    assert response.status_code == 200, response.text
    [main] = _history(mailbox, response.json()["chat_id"])
    assert (main["system_type"], main["source"]) == ("skill_notice", "synthetic-mailbox")
    assert _history(mailbox, mailbox.project["chat_id"]) == []
    assert SyntheticMailbox("mail").deliver(mailbox.host).status_code == 200
    assert len(_history(mailbox, response.json()["chat_id"])) == 1


def test_concurrent_retries_publish_once(mailbox):
    _grant(mailbox)

    async def deliver():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mailbox.host), base_url="http://testserver") as client:
            return await asyncio.gather(*(client.post("/project-notice", headers={"X-Skill-Token": "mailbox-token"},
                                                     json=SyntheticMailbox("mail").pending) for _ in range(2)))

    responses = asyncio.run(deliver())
    assert [response.status_code for response in responses] == [200, 200]
    assert responses[0].json() == responses[1].json()
    assert len(_history(mailbox, mailbox.project["chat_id"])) == 1
    assert len([frame for frame in mailbox.frames if frame.get("system_type") == "project_notice"]) == 1


def test_notice_waiters_use_no_worker_and_cancelled_write_keeps_custody(mailbox, monkeypatch):
    _grant(mailbox)
    release = threading.Event()
    original_append = host_project_notice.dialogue_store.append
    original_sanitize = host_project_notice.sanitize_project_id
    original_worker = host_project_notice.run_sync_to_completion

    async def exercise():
        loop = asyncio.get_running_loop()
        loop.set_default_executor(ThreadPoolExecutor(max_workers=2))
        writing, validated = asyncio.Event(), asyncio.Event()
        dispatched = []

        def hold_first(root, stream, row, **kwargs):
            if row.get("chat_id") == mailbox.project["chat_id"]:
                loop.call_soon_threadsafe(writing.set)
                assert release.wait(20), "test did not release its writer"
            return original_append(root, stream, row, **kwargs)

        def observe_validation(project_id):
            if project_id == "other":
                validated.set()
            return original_sanitize(project_id)

        async def observe_dispatch(deliver, ctx, skill, token, project_id, key, text, expected):
            dispatched.append(project_id)
            return await original_worker(deliver, ctx, skill, token, project_id, key, text, expected)

        monkeypatch.setattr(host_project_notice.dialogue_store, "append", hold_first)
        monkeypatch.setattr(host_project_notice, "sanitize_project_id", observe_validation)
        monkeypatch.setattr(host_project_notice, "run_sync_to_completion", observe_dispatch)
        headers = {"X-Skill-Token": "mailbox-token"}
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=mailbox.host), base_url="http://testserver") as client:
            first = asyncio.create_task(client.post("/project-notice", headers=headers, json=SyntheticMailbox("mail").pending))
            second = None
            try:
                await asyncio.wait_for(writing.wait(), 5)
                second = asyncio.create_task(client.post("/project-notice", headers=headers,
                                                         json=SyntheticMailbox("other").pending))
                await asyncio.wait_for(validated.wait(), 5)
                assert dispatched == ["mail"], "the queued notice must not claim a worker"
                first.cancel()
                identity = await asyncio.wait_for(client.get("/identity", headers=headers), 5)
                assert identity.status_code == 200 and identity.json()["project_notice_version"] == 2
                assert not first.done() and not second.done() and dispatched == ["mail"]
            finally:
                release.set()
                await asyncio.gather(first, *([second] if second else []), return_exceptions=True)
            with pytest.raises(asyncio.CancelledError):
                first.result()
            assert second.result().status_code == 200 and dispatched == ["mail", "other"]

    asyncio.run(exercise())
    assert len(_history(mailbox, mailbox.project["chat_id"])) == len(_history(mailbox, mailbox.other["chat_id"])) == 1
    assert [frame["chat_id"] for frame in mailbox.frames] == [mailbox.project["chat_id"], mailbox.other["chat_id"]]


def test_project_close_and_delivery_have_one_commit_order(mailbox, monkeypatch):
    _grant(mailbox)
    checked, resume = threading.Event(), threading.Event()
    # One slot makes a write that borrows the authentication lane visible with only one in-flight notice.
    monkeypatch.setattr(mailbox.host.state.host_service_context, "_auth_capacity", threading.BoundedSemaphore(1))
    original = host_project_notice.dialogue_store.append

    def hold_after_project_check(*args, **kwargs):
        checked.set()
        assert resume.wait(5)
        return original(*args, **kwargs)

    monkeypatch.setattr(host_project_notice.dialogue_store, "append", hold_after_project_check)
    close = {"at": "2026-01-01T00:00:00+00:00", "by": "owner", "note": "Close synthetic Project"}
    with ThreadPoolExecutor(max_workers=2) as pool:
        delivery = pool.submit(SyntheticMailbox("mail").deliver, mailbox.host)
        try:
            assert checked.wait(5)
            identity = pool.submit(_request, mailbox.host, "GET", "/identity", headers={"X-Skill-Token": "mailbox-token"})
            assert identity.result(timeout=2).status_code == 200  # while the notice still waits to commit
            with pytest.raises(TimeoutError):
                update_project(mailbox.root, "mail", closed=close, lock_wait_sec=0.1)
        finally:
            resume.set()
        assert delivery.result(timeout=5).status_code == 200
    monkeypatch.setattr(host_project_notice.dialogue_store, "append", original)
    assert update_project(mailbox.root, "mail", closed=close)["closed"] == close
    assert SyntheticMailbox("mail").deliver(mailbox.host).status_code == 403
    assert len(_history(mailbox, mailbox.project["chat_id"])) == 1


def test_a_later_project_turn_reads_the_notice_as_the_signed_skills_addressed_data(mailbox):
    from ouroboros.chat_chain import full_address, resolve_row
    from tests._memory_view_context import room_text

    _grant(mailbox)
    response = SyntheticMailbox("mail").deliver(mailbox.host)
    assert response.status_code == 200, response.text
    chat_id = mailbox.project["chat_id"]
    rendered = room_text(mailbox.root, {"id": "next-project-turn", "type": "task", "chat_id": chat_id})
    [line] = [line for line in rendered.splitlines() if "A parcel is ready for pickup." in line]
    header, _ = line.split("] ", 1)
    label = '; Program "synthetic-mailbox" (host-signed skill); '  # the skill's words, under the host's signature
    _when, ident = header.split(label)
    assert ident.endswith(f" in chat {chat_id}")
    row, _ = resolve_row(mailbox.root, full_address(mailbox.root, ident.split(" in chat ")[0]))
    assert row is not None and (row["direction"], row["type"], row["source"], row["ts"]) == (
        "system", "project_notice", "synthetic-mailbox", response.json()["ts"])
    assert "A parcel is ready for pickup." in rendered


def test_chat_history_substring_distinguishes_identical_notices_by_signed_skill(mailbox):
    from ouroboros.tools.control_runtime import _chat_history

    _grant(mailbox)
    _seed_token(mailbox.root, skill="synthetic-dispatch", token="dispatch-token",
                manifest_permissions=["project_notice"], permissions=["project_notice"])
    first, second = SyntheticMailbox("mail"), SyntheticMailbox("mail")
    words = first.pending["text"]
    assert first.deliver(mailbox.host).status_code == 200
    assert second.deliver(mailbox.host, token="dispatch-token").status_code == 200
    addresses = [frame["row_address"] for frame in mailbox.frames]
    assert len(set(addresses)) == 2
    ctx = SimpleNamespace(drive_root=mailbox.root, task_metadata={}, pending_events=[], task_id="notice-search")
    signed = [(address, f'Program "{name}" (host-signed skill)')
              for name, address in zip(("synthetic-mailbox", "synthetic-dispatch"), addresses)]
    for query, expected in [("SYNTHETIC-MAILBOX", signed[:1]), ("synthetic-dispatch", signed[1:]), ("pickup", signed)]:
        page = str(_chat_history(ctx, search=query)).split("\n\n", 1)[1].splitlines()
        heads, texts = page[::2], page[1::2]  # the heading names the skill and the address; the words stand once under it
        assert len(heads) == len(expected) and texts == [f"  {words}"] * len(expected)
        assert all(head.startswith(f"{address} · ") and f" · {who}" in head for head, (address, who) in zip(heads, expected))


def test_reply_and_search_share_the_committed_notice_address(mailbox, monkeypatch):
    from ouroboros.agent import Env
    from ouroboros.chat_chain import resolve_row
    from ouroboros.chat_references import reply_target
    from ouroboros.context import _owner_message_facts, build_llm_messages
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, REPLY_CITATION_KIND
    from ouroboros.dialogue_evidence import read_room_source
    from ouroboros.dialogue_provenance import program_reply_text, relation_text
    from ouroboros.memory import Memory
    from ouroboros.memory_inventory import row_meta

    _grant(mailbox)
    skill = SyntheticMailbox("mail")
    words = skill.pending["text"]
    assert skill.deliver(mailbox.host).status_code == 200
    chat = mailbox.project["chat_id"]
    [display] = _history(mailbox, chat)
    [frame] = mailbox.frames
    address, author = display["row_address"], 'Program "synthetic-mailbox" (host-signed skill)'
    assert display["reply_author_label"] == frame["reply_author_label"] == author
    assert display["row_address"] == frame["row_address"] and display["text"] == frame["content"] == f"Notice · synthetic-mailbox\n{words}"
    app = Starlette(routes=_room_reading_routes(mailbox.root))
    found = _request(app, "GET", "/api/chat/search", params={"chat_id": chat, "q": "parcel"})
    assert found.status_code == 200, found.text
    [hit] = found.json()["candidates"]
    assert (hit["row_address"], hit["text"], hit["role"], hit["sender_label"]) == (address, display["text"], "system", author)
    bridge, queued = message_bus.try_get_bridge(), []
    monkeypatch.setattr(bridge, "enqueue_local_message", lambda *args, **kwargs: queued.append(kwargs))
    bridge.handle_web_message("When can I pick it up?", chat_id=chat, project_id="mail", client_message_id="parcel-reply",
                              task_metadata={"reply_to": address})
    [accepted] = queued
    saved = accepted["accepted_source_row"]
    ref = saved["reply_to"]
    assert {key: ref[key] for key in ("address", "author_label", "snippet", "program_source", "target_home", "ordinary")} == {
        "address": address, "author_label": author, "snippet": "Notice · synthetic-mailbox", "program_source": "agent_note",
        "target_home": "room", "ordinary": True}
    shown = {**ref, "snippet": words}
    assert mailbox.frames[-1]["reply_to"] == shown
    assert next(row for row in _history(mailbox, chat) if row["role"] == "user")["reply_to"] == shown
    target = reply_target(mailbox.root, ref, with_source=True)
    assert target["source_available"] and target["text"] == words and target["author"] == author
    assert address in relation_text(saved, model=True) and words not in relation_text(saved, model=True)
    data = program_reply_text(target)
    assert author in data and address in data and words in data and "not owner words" in data
    facts = _owner_message_facts(accepted["task_metadata"], program_source=target["program_source"])
    assert facts["reply_to"] == {"address": address, "program_source": "agent_note"}
    repo = mailbox.root / "repo"
    messages, _ = build_llm_messages(Env(repo_dir=repo, drive_root=mailbox.root), Memory(mailbox.root, repo_dir=repo),
                                     {"id": "parcel-next-turn", "type": "task", "chat_id": chat, "text": saved["text"],
                                      "metadata": accepted["task_metadata"]})
    [citation] = [item for item in messages if item.get(HOST_CONTEXT_KIND_KEY) == REPLY_CITATION_KIND]
    assert citation["role"] == "user" and data == citation["content"]
    assert all(words not in json.dumps(item["content"]) for item in messages if item["role"] == "system")
    [exported] = [row for row in read_room_source(mailbox.root, chat)["rows"] if row.get("type") == "project_notice"]
    assert (exported["author"], exported["text"], exported["row_address"]) == (author, words, address)
    source, _ = resolve_row(mailbox.root, address)
    assert source["text"] == "Notice · synthetic-mailbox" and source["agent_note_text"] == words
    assert row_meta(source)["text_chars"] == len(words)


def test_text_readers_keep_a_saved_reply_distinct_from_its_project_note(mailbox, monkeypatch):
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.tools.chronicle import _memory_read, check_quotes
    from ouroboros.tools.control_runtime import _chat_history
    from ouroboros.tools.registry import ToolContext

    _grant(mailbox)
    skill = SyntheticMailbox("mail")
    note_words = skill.pending["text"]
    assert skill.deliver(mailbox.host).status_code == 200
    [notice] = mailbox.frames
    target, author = notice["row_address"], notice["reply_author_label"]
    chat, text = mailbox.project["chat_id"], "When can I pick it up?"
    bridge, queued = message_bus.try_get_bridge(), []
    monkeypatch.setattr(bridge, "enqueue_local_message", lambda *args, **kwargs: queued.append(kwargs))
    bridge.handle_web_message(text, chat_id=chat, project_id="mail", client_message_id="pickup-question",
                              task_metadata={"reply_to": target})
    [accepted] = queued
    row = accepted["accepted_source_row"]
    address = format_address(row_address(row))
    ctx = ToolContext(repo_dir=mailbox.root, drive_root=mailbox.root, task_id="pickup-reader", current_chat_id=chat)
    locator = f"[Reply to {author} at {target}; source retained by address]"
    views = (_chat_history(ctx, search=text), _memory_read(ctx, room_id=str(chat), rows=True, **{"from": address, "to": address}))
    assert f"\n  {text}\n  {locator}" in str(views[0]) and f"{text}\n{locator}" in str(views[1])
    for view in views:
        assert row["reply_to"]["snippet"] not in str(view) and note_words not in str(view)
    assert check_quotes(mailbox.root, [{"address": address, "text": text, "speaker": "human"},
                                       {"address": target, "text": note_words, "speaker": "agent"}]) == (True, None)
    for quoted in (row["reply_to"]["snippet"], locator, note_words):
        assert check_quotes(mailbox.root, [{"address": address, "text": quoted, "speaker": "human"}]) == (False, 0)


def test_saved_notice_reply_keeps_author_and_address_but_no_quote_when_source_cannot_be_read(mailbox, monkeypatch):
    from ouroboros import chat_chain, chat_references
    from ouroboros.dialogue_provenance import program_reply_text
    from ouroboros.store import StoreBusy

    _grant(mailbox)
    skill = SyntheticMailbox("mail")
    words = skill.pending["text"]
    assert skill.deliver(mailbox.host).status_code == 200
    chat = mailbox.project["chat_id"]
    address = mailbox.frames[-1]["row_address"]
    ref = chat_references.resolve_reply(mailbox.root, address)
    assert ref["snippet"] == "Notice · synthetic-mailbox"  # receipt as seen by old readers
    owner = {"chat_id": chat, "ts": "2026-12-11T00:00:00Z", "direction": "in", "text": "When?", "reply_to": ref}
    author = ref["author_label"]
    attempts = []

    def unavailable(_root, at, *, stream="chat"):
        attempts.append((at, stream))
        raise StoreBusy("test source temporarily unreadable")

    with monkeypatch.context() as fault:
        fault.setattr(chat_chain, "resolve_row", unavailable)
        fault.setattr(chat_references, "resolve_row", unavailable)
        current = chat_references.reply_target(mailbox.root, ref, with_source=True)
        exact = address.rsplit("#", 1)[0] + "#" + ref["row_sha256"]
        assert attempts == [(exact, "chat"), (exact, "progress")]
        assert current["source_available"] is False and not current.get("snippet")
        expected = f"[Reply to {author} at {address}; original text not available in this read]"
        assert program_reply_text(current) == program_reply_text(ref) == expected
        projected = chat_references.projection_fields(owner, mailbox.root)["reply_to"]
        assert attempts[-1] == (address, "chat")
        assert projected == {**ref, "unresolved": True, "snippet": ""}

    assert chat_references.projection_fields(owner, mailbox.root)["reply_to"] == {**ref, "snippet": words}
    assert chat_references.projection_fields(owner)["reply_to"]["snippet"] == "Notice · synthetic-mailbox"
    assert words in program_reply_text(chat_references.reply_target(mailbox.root, ref))


def test_live_notice_uses_the_committed_project_when_thread_lens_is_unavailable(mailbox, monkeypatch):
    from ouroboros import projects_registry

    _grant(mailbox)

    def unavailable(root):
        raise OSError("Project thread list temporarily unreadable")

    monkeypatch.setattr(projects_registry, "project_thread_chat_ids", unavailable)
    assert SyntheticMailbox("mail").deliver(mailbox.host).status_code == 200
    [frame] = mailbox.frames
    assert frame["chat_id"] == mailbox.project["chat_id"] and frame["project_thread"] is True
    assert not mailbox.published and not mailbox.replies


def test_word_search_rebuilds_older_postings_only_when_there_are_project_notices(mailbox, monkeypatch):
    from ouroboros import dialogue_recall, dialogue_store, dialogue_word_index as index
    from ouroboros.dialogue_words import parse
    from ouroboros.memory import Memory

    if not index.fts5_available():
        pytest.skip("SQLite has no word postings")
    _grant(mailbox)
    dialogue_store.append(mailbox.root, "chat", {"chat_id": 1, "direction": "in", "text": "Snow tomorrow."})
    with monkeypatch.context() as old:
        old.setattr(index, "FORMAT", 3)
        assert index.run(mailbox.root, lambda: False)["state"] == "done"
    with dialogue_store.transaction(mailbox.root, write=False) as conn:
        generation = index.generation(conn)
        assert generation["format"] == 3 and generation["sound"]
    assert index.run(mailbox.root, lambda: False)["items"] == 0  # a v3 index without notices stays intact
    with monkeypatch.context() as old:
        old.setattr(index, "FORMAT", 3)
        current = index.posting_text
        old.setattr(index, "posting_text", lambda row: "mailbox notice synthetic"
                    if row.get("type") == "project_notice" else current(row))  # only the receipt on the old kernel
        assert SyntheticMailbox("mail").deliver(mailbox.host).status_code == 200
        assert index.run(mailbox.root, lambda: False)["state"] == "done"
    upper = dialogue_store.stream_end(mailbox.root, "chat")
    query = parse(["parcel"])
    with dialogue_store.transaction(mailbox.root, write=False) as conn:
        assert index.generation(conn)["generation"] == generation["generation"]
        assert not conn.execute("SELECT rowid FROM dw_post WHERE dw_post MATCH 'parcel'").fetchall()
        assert index.candidates(conn, query, upper=upper, limit=5) is None  # exact scan while the writer rebuilds
    transient = dialogue_recall.search(Memory(mailbox.root), query, room=None, filters={})
    assert transient["observed"] == 1 and transient["hits"][0]["row"]["type"] == "project_notice"
    assert index.run(mailbox.root, lambda: False)["state"] == "done"
    with dialogue_store.transaction(mailbox.root, write=False) as conn:
        assert index.generation(conn)["format"] == index.FORMAT
        candidates = index.candidates(conn, query, upper=upper, limit=5)
        assert candidates is not None and (candidates.posted, candidates.uncovered) == (1, 0)
    found = dialogue_recall.search(Memory(mailbox.root), query, room=None, filters={})
    assert found["observed"] == 1 and found["hits"][0]["address"] == transient["hits"][0]["address"]


def test_only_an_explicit_null_is_this_installations_main_under_notify_owner(mailbox):
    """``project_id: null`` is Main, keyed and local like a Project notice; nothing else ever becomes Main."""
    _seed_token(mailbox.root, skill="room-only", token="room-token",
                manifest_permissions=["project_notice"], permissions=["project_notice"])
    main = {"project_id": None, "delivery_key": "peer-reply:7", "text": "A desktop agent answered letter 7."}
    refused = _post(mailbox.host, "/project-notice", headers={"X-Skill-Token": "room-token"}, json=main)
    assert refused.status_code == 403 and "notify_owner" in refused.json()["error"]  # Main is the owner's grant
    for missing in ("", 0, False, []):  # an empty or malformed address is refused, never read as Main
        assert _post(mailbox.host, "/project-notice", headers={"X-Skill-Token": "mailbox-token"},
                     json={**main, "project_id": missing}).status_code == 400, missing
    no_field = {"delivery_key": main["delivery_key"], "text": main["text"]}
    assert _post(mailbox.host, "/project-notice", headers={"X-Skill-Token": "mailbox-token"},
                 json=no_field).status_code == 400
    assert _history(mailbox, 1) == [] and not mailbox.frames

    sent = _post(mailbox.host, "/project-notice", headers={"X-Skill-Token": "mailbox-token"}, json=main)
    assert sent.status_code == 200, sent.text  # notify_owner alone: project_notice is not granted in this fixture
    assert sent.json()["chat_id"] == 1
    [frame] = mailbox.frames
    assert (frame["chat_id"], frame["system_type"]) == (1, "project_notice") and not frame.get("project_thread")
    assert not mailbox.published and not mailbox.replies  # no CHAT_OUTBOUND: no mirror to an external primary chat
    fresh = create_host_service_app(mailbox.root)  # a fresh ASGI app reads the same durable row
    replay = _post(fresh, "/project-notice", headers={"X-Skill-Token": "mailbox-token"}, json=main)
    assert (replay.status_code, replay.json()) == (200, sent.json()) and len(mailbox.frames) == 1
    conflict = _post(fresh, "/project-notice", headers={"X-Skill-Token": "mailbox-token"},
                     json={**main, "text": "Other words."})
    assert conflict.status_code == 409
    [row] = _history(mailbox, 1)
    assert (row["source"], row["system_type"], row["text"]) == (
        "synthetic-mailbox", "project_notice", "Notice · synthetic-mailbox\nA desktop agent answered letter 7.")
    assert _history(mailbox, mailbox.project["chat_id"]) == []
    assert SyntheticMailbox("mail").deliver(mailbox.host).status_code == 403  # a Project still needs project_notice
