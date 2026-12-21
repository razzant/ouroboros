"""A whole Reply reads the exact stored progress row, with context but without passage authority."""
from __future__ import annotations

import pytest

from ouroboros import chat_chain, chat_references as refs, dialogue_store
from ouroboros.chat_chain import format_address, row_address
from ouroboros.delegated_owner_projection import AUTHORED_SOURCE
from ouroboros.reply_source import reply_source_text, session_target


STAMP = "2026-10-01T12:00:00Z"
SOURCE = "The brass ring is aligned.\n" + "  Check both bearings before closing.\n" * 5 + "End of log: α–17."


def _save(root, *, stream="progress", text=SOURCE, **facts):
    row = dialogue_store.append(root, stream, {
        "chat_id": 1, "ts": STAMP, "direction": "out", "role": "assistant", "text": text,
        **({"is_progress": True} if stream == "progress" else {}), **facts,
    }).row
    return format_address(row_address(row))


def _history_page(root, room=1):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.history import make_chat_history_endpoint

    with TestClient(Starlette(routes=[Route("/api/chat/history", make_chat_history_endpoint(root))])) as client:
        response = client.get("/api/chat/history", params={"chat_id": room})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.parametrize(("facts", "author"), [
    ({"delegation_role": "root", "task_id": "atlas"}, "Ouroboros (task atlas)"),
    ({"role": "system", "task_id": "atlas"}, "host"),
    ({"delegation_role": "subagent", "task_id": "survey", "parent_task_id": "atlas",
      "root_task_id": "atlas", "subagent_role": "mapper"}, "child survey (mapper) of atlas"),
], ids=["work", "host", "child"])
def test_whole_progress_reply_uses_its_row_and_author(tmp_path, facts, author):
    _save(tmp_path, stream="chat", text="A separate observation at the same clock time.")
    address = _save(tmp_path, **facts)
    reference = refs.ingress_reply(tmp_path, {"reply_to": address}, route_work=True)
    assert not reference.get("unresolved") and "End of log" not in reference["snippet"]
    assert reference["address"] == address and "text" not in reference

    native = refs.reply_target(tmp_path, reference, with_source=True)
    assert native == {"address": address, "author": author, "text": SOURCE, "source_available": True,
                      "row_sha256": reference["row_sha256"]}
    assert reply_source_text(native) == f"[Reply source from {author} at {address}]\n{SOURCE}"

    session = session_target(reference, tmp_path)
    assert (session["text"], session["author"], session["source_available"]) == (SOURCE, author, True)
    assert AUTHORED_SOURCE not in session and "excerpt" not in session


def test_progress_source_stays_whole_row_context_instead_of_a_selectable_passage(tmp_path):
    progress = _save(tmp_path, delegation_role="root")
    chat = _save(tmp_path, stream="chat", delegation_role="root")
    passage = {"text": "brass ring", "start_utf16": 4}
    with pytest.raises((refs.ReplyExcerptUnavailable, refs.ReplyExcerptNotAuthored)):
        refs.ingress_reply(tmp_path, {"reply_to": progress, "reply_excerpt": passage})
    reread = refs.reply_target(tmp_path, {"address": progress, "excerpt": passage}, with_source=True)
    assert reread["source_available"] is False and reread["text"] == "" and AUTHORED_SOURCE not in reread

    reference = refs.ingress_reply(tmp_path, {"reply_to": chat, "reply_excerpt": passage})
    for root in (tmp_path, None):  # exact authored chat or the held source acceptance captured by value
        selected = refs.reply_target(root, reference, with_source=True)
        assert selected["text"] == SOURCE and selected["excerpt"] == passage
        assert selected["source_available"] is True and AUTHORED_SOURCE in selected


def test_whole_reply_leaves_an_ambiguous_address_unread(tmp_path, monkeypatch):
    address = _save(tmp_path, stream="chat", delegation_role="root")
    accepted = refs.ingress_reply(tmp_path, {"reply_to": address}, route_work=True)
    # Simulate the store reporting uncertainty about this old short address; the chat match itself is real.
    resolve = chat_chain.resolve_row
    reads = []

    def read(root, requested, *, stream="chat"):
        reads.append((stream, requested))
        if stream == "progress" and requested == address:
            return None, {"status": "row_ambiguous"}
        return resolve(root, requested, stream=stream)

    monkeypatch.setattr(chat_chain, "resolve_row", read)
    for route_work in (False, True):
        assert refs.ingress_reply(tmp_path, {"reply_to": address}, route_work=route_work) == {
            "address": address, "unresolved": True}
    target = refs.reply_target(tmp_path, {"address": address}, with_source=True)
    assert target["text"] == "" and target["source_available"] is False and AUTHORED_SOURCE not in target
    reads.clear()
    known = refs.reply_target(tmp_path, accepted, with_source=True)
    assert known["text"] == SOURCE and known["source_available"] is True
    assert known["address"] == address and reads == [("chat", address.rsplit("#", 1)[0] + "#" + accepted["row_sha256"])]


def test_whole_reply_keeps_every_digest_digit_accepted_for_its_source(tmp_path):
    address = _save(tmp_path, stream="chat", delegation_role="root")
    accepted = refs.ingress_reply(tmp_path, {"reply_to": address})
    digest = accepted["row_sha256"]
    inconsistent = {**accepted, "row_sha256": digest[:-1] + ("0" if digest[-1] != "0" else "1")}
    target = refs.reply_target(tmp_path, inconsistent, with_source=True)
    assert target["text"] == "" and target["source_available"] is False


def test_a_reference_does_not_supply_words_in_a_different_store(tmp_path):
    here, there = tmp_path / "writer", tmp_path / "reader"
    address = _save(here, delegation_role="root")
    _save(there, text="Another observation at the same clock time.", delegation_role="root")
    ref = refs.ingress_reply(here, {"reply_to": address})
    assert ref["snippet"]
    target = refs.reply_target(there, ref, with_source=True)
    assert target == {"address": address, "author": ref["author_label"], "text": "", "source_available": False}
    assert reply_source_text(target) == ""
    assert session_target(ref, there)["source_available"] is False


def test_hidden_progress_needs_a_confirmed_owner_visible_home(tmp_path):
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    target_id = "atlas"
    address = _save(tmp_path, chat_id=HIDDEN_CHAT_ID, task_id=target_id, delegation_role="root")
    ref = {"address": address}
    hidden = refs.reply_target(tmp_path, ref, with_source=True)
    assert hidden["text"] == "" and hidden["source_available"] is False
    frame = session_target({**ref, "unresolved": True}, tmp_path)
    assert not frame.get("text") and frame["source_available"] is False

    project = create_project(tmp_path, "atlas-room", name="The observatory")
    bind_task_to_project(tmp_path, target_id, project["id"], project["chat_id"], origin={"absent": "system"})
    shown = refs.reply_target(tmp_path, ref, with_source=True)
    accepted = refs.resolve_reply(tmp_path, address, strict_transient=True)
    assert accepted["snippet"] and accepted["address"] == address
    assert shown == {"address": address, "author": "Ouroboros (task atlas)", "row_sha256": accepted["row_sha256"],
                     "text": SOURCE, "source_available": True}


def test_progress_position_never_enters_the_chat_lineage_epoch(tmp_path, monkeypatch):
    from ouroboros import dialogue_recall
    from tests import _dialogue

    # The old JSONL producer kept content and its task address, but no speaker lineage.
    original = {"type": "send_message", "chat_id": 1, "ts": STAMP, "task_id": "legacy-atlas", "content": SOURCE}
    _dialogue.seed(tmp_path, archives={"progress_20261001T000000.jsonl": [original]})
    _dialogue.import_all(tmp_path)
    address = format_address(row_address(original))
    monkeypatch.setattr(dialogue_recall, "label_authors", lambda *_: pytest.fail("progress seq is not a chat position"))
    source = refs.reply_target(tmp_path, {"address": address}, with_source=True)
    assert source["text"] == SOURCE and source["author"] == refs.LINEAGE_UNREAD_AUTHOR
    assert source["source_available"] is True and AUTHORED_SOURCE not in source


@pytest.mark.parametrize("chronological", [False, True], ids=["stored-order", "reading-order"])
def test_legacy_progress_reply_label_matches_history_in_both_orders(tmp_path, chronological):
    from tests import _dialogue

    _dialogue.confirm_first_use(tmp_path)
    room = 42
    imported = {"type": "send_message", "chat_id": room, "ts": STAMP, "content": SOURCE}
    system = {**imported, "content": "One host notice", "role": "system"}
    _dialogue.seed(tmp_path, archives={"progress_20261001T000000.jsonl": [imported, system]})
    _dialogue.import_all(tmp_path)
    chat = {"chat_id": room, "ts": STAMP, "direction": "in", "text": "Earlier greeting"}
    if chronological:
        chat.update(type="place_arrival", historical_import={"version": 1, "authorship": "participant"})
    dialogue_store.append(tmp_path, "chat", chat)

    page = _history_page(tmp_path, room)
    assert page["coverage"]["spans"]["chat"]["chain"].startswith("dialog-chrono-") is chronological
    for old, role, label in ((imported, "assistant", "Ouroboros"), (system, "system", "System")):
        address = format_address(row_address(old))
        view = next(row for row in page["messages"] if row.get("row_address") == address)
        quote = refs.resolve_reply(tmp_path, address)
        assert view["role"] == quote["role"] == role
        assert view["reply_author_label"] == quote["author_label"] == label
        assert view["reply_author_default"] is quote["author_default"] is True


@pytest.mark.parametrize("fault", [dialogue_store.StoreBusy("busy", reason="contention"),
                                   dialogue_store.StoreMigrating("importing"), OSError("unreadable")],
                         ids=["busy", "importing", "unreadable"])
def test_nonwork_reply_tries_readable_progress_before_disposing_of_chat_error(tmp_path, monkeypatch, fault):
    address = _save(tmp_path, delegation_role="root")
    missing = address.rsplit("#", 1)[0] + "#000000000000"
    resolve = chat_chain.resolve_row

    def read(root, requested, *, stream="chat"):
        if stream == "chat":
            raise fault
        return resolve(root, requested, stream=stream)

    monkeypatch.setattr(chat_chain, "resolve_row", read)
    for strict in (False, True):
        accepted = refs.ingress_reply(tmp_path, {"reply_to": address}, strict_transient=strict)
        assert accepted["snippet"].startswith("The brass ring is aligned.")
        assert accepted["address"] == address and "work_task_id" not in accepted
    if isinstance(fault, OSError):
        assert refs.resolve_reply(tmp_path, missing, strict_transient=True)["unresolved"]
    else:
        with pytest.raises(type(fault)):
            refs.resolve_reply(tmp_path, missing, strict_transient=True)
    assert refs.resolve_reply(tmp_path, missing)["unresolved"]


def test_hidden_progress_preview_waits_for_readable_visibility(tmp_path, monkeypatch):
    from ouroboros import project_admission
    from ouroboros.contracts.chat_id_policy import HIDDEN_CHAT_ID
    from tests._dialogue import confirm_first_use

    confirm_first_use(tmp_path)
    address = _save(tmp_path, chat_id=HIDDEN_CHAT_ID, task_id="atlas", delegation_role="root")
    unresolved = {"address": address, "unresolved": True}
    assert refs.resolve_reply(tmp_path, address, strict_transient=True) == unresolved
    assert refs.ingress_reply(tmp_path, {"reply_to": address}, route_work=True) == unresolved

    def busy(_root):
        raise dialogue_store.StoreBusy("registry read busy", reason="contention")

    monkeypatch.setattr(project_admission, "reserved_rooms", busy)
    with pytest.raises(dialogue_store.StoreBusy):
        refs.resolve_reply(tmp_path, address, strict_transient=True)
    assert refs.resolve_reply(tmp_path, address) == unresolved
    assert refs.reply_target(tmp_path, {"address": address}, with_source=True)["source_available"] is False


def test_imported_content_only_progress_is_quoted_in_native_opening_but_has_no_owner_authority(tmp_path, monkeypatch):
    from ouroboros.gateway.history import _collect_progress_rows
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.owner_relay import owner_row_address, owner_row_source
    from ouroboros.owner_words import owner_words_contain
    from ouroboros.reply_source import append_opening_reply
    from ouroboros.safety_evidence import held_owner_source
    from ouroboros.tools.tool_context import ToolContext
    from tests import _dialogue
    from tests._web_chat import _web_bridge

    _dialogue.confirm_first_use(tmp_path)
    original = {"type": "send_message", "chat_id": 1, "ts": STAMP, "task_id": "survey", "parent_task_id": "atlas",
                "subagent_task_id": "survey", "subagent_role": "mapper", "content": SOURCE}
    raw = row_address(original)
    address = format_address(raw)
    _dialogue.seed(tmp_path, archives={"progress_20261001T000000.jsonl": [original]})
    _dialogue.import_all(tmp_path)
    [saved] = _dialogue.progress_rows(tmp_path)
    assert saved == original
    history, _ = _collect_progress_rows(tmp_path / "logs" / "progress.jsonl", tmp_path / "archive", 1,
                                       lambda *_: True, selected_entries=[saved])
    assert history[0]["text"] == SOURCE and history[0]["row_address"] == address
    assert history[0]["reply_author_label"] == "Ouroboros" and history[0]["reply_author_default"] is True
    for route_work in (False, True):
        reference = refs.ingress_reply(tmp_path, {"reply_to": address}, route_work=route_work)
        assert reference["role"] == history[0]["role"] == "assistant"
        assert reference["author_label"] == history[0]["reply_author_label"] and reference["author_default"] is True
        assert reference["row_sha256"] == raw["row_sha256"] and reference["address"] == address
        assert reference["snippet"] == " ".join(SOURCE.split())[:159].rstrip() + "…"
        assert reference["chars"] == len(SOURCE) and "text" not in reference
    with pytest.raises(refs.ReplyExcerptUnavailable):
        refs.ingress_reply(tmp_path, {"reply_to": address,
                                     "reply_excerpt": {"text": "brass ring", "start_utf16": 4}})

    bridge, echoes = _web_bridge(tmp_path, monkeypatch)
    bridge.handle_web_message("Which bearing?", client_message_id="which-bearing", task_metadata={"reply_to": address})
    [owner] = _dialogue.chat_rows(tmp_path)
    replay = next(row for row in _history_page(tmp_path)["messages"] if row.get("client_message_id") == "which-bearing")
    assert echoes[-1]["reply_to"] == replay["reply_to"] == owner["reply_to"] == reference
    origin, words = owner_row_source(owner)
    metadata = {"origin_message_ref": origin, "origin_message_text": words, "reply_reference": reference}
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="opening", current_task_type="task",
                      task_metadata=metadata)
    ctx.current_chat_id = 1
    messages = [{"role": "user", "content": words}]
    append_opening_reply(messages, ctx, _initialize_owner_directives(ctx, messages))
    expected = f"[Reply source from child survey (mapper) of atlas at {address}]\n{SOURCE}"
    assert [message["content"] for message in messages].count(expected) == 1
    assert session_target(reference, tmp_path)["author"] == "child survey (mapper) of atlas"
    evidence = held_owner_source(owner_row_address(owner), owner, tmp_path, origin, carried={})
    assert evidence["content"] == words and evidence["reply_to"] == {
        "address": address, "author": "child survey (mapper) of atlas", "text": SOURCE, "row_sha256": raw["row_sha256"]}
    assert owner_words_contain(ctx, words) and not owner_words_contain(ctx, "The brass ring is aligned.")


def test_native_lifecycle_projection_cannot_replace_progress_with_a_short_address_collision(tmp_path, monkeypatch):
    from ouroboros.reply_source import shown_target

    address = _save(tmp_path, delegation_role="root")
    reference = refs.resolve_reply(tmp_path, address)
    target = refs.reply_target(tmp_path, reference)
    lifecycle = {"type": "project_completion_summary", "completion_answer": "The account is complete."}
    collision = reference["row_sha256"][:12] + "0" * 52
    monkeypatch.setattr(chat_chain, "resolve_row", lambda _root, _address: (
        lifecycle, {"address": {"row_sha256": collision}}))
    assert shown_target(target, tmp_path) == target
