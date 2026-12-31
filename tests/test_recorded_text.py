"""A recorded file-name byte never costs another room its memory."""
import dataclasses
import hashlib
import json

import pytest

from ouroboros import chat_chain, context, dialogue_store as ds, memory_inventory, memory_view as mv
from ouroboros import chronicle_heads, context_budget, loop_messages, owner_words
from ouroboros.chronicle_store import ChronicleStore, body_sha256
from ouroboros.llm_messages import project_wire_messages
from ouroboros.memory_view_job import canonical_view, view_sha256
from ouroboros.recorded_text import display_text, recorded_json, sha256_recorded
from ouroboros.request_wire_contract import physical_candidate_bytes
from ouroboros.tools.chronicle import _memory_mark, _memory_read
from ouroboros.tools.tool_context import ToolContext
from tests import _dialogue, _memory_inventory_shared as shared
from tests._memory_view_context import world

WORDS = "x\udce9!"
LITERAL = r'[JSON literal] "x\udce9!"'
STAMP = "2026-09-08T00:01:00+00:00"


def _wire(messages):
    return physical_candidate_bytes({"messages": project_wire_messages(messages)}).decode()


def test_addresses_and_heads_distinguish_original_bytes_from_their_printed_text(tmp_path):
    from ouroboros.utils import json_dumps_utf8, sha256_text

    plain = "Ä中💡\u2028\n" + LITERAL
    assert display_text(plain + "\n" + WORDS) == plain + "\n" + LITERAL
    assert sha256_recorded(plain) == sha256_text(plain)
    with pytest.raises(UnicodeEncodeError):
        sha256_text(WORDS)
    rows = [shared.msg(STAMP, text) for text in (WORDS, LITERAL, r"x\udce9!", "x?!", "x�!", "x\ud800!")]
    assert len(set(map(chat_chain.source_row_id, rows))) == len(rows)
    assert len({sha256_recorded(row["text"]) for row in rows}) == len(rows)
    for row in rows[:-1]:
        before = json_dumps_utf8(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        assert hashlib.sha256(before.encode()).hexdigest() == chat_chain.source_row_id(row)
    meta = {"direction": "in", "source": WORDS}
    assert json.loads(chronicle_heads.head_text(meta, "a" * 64).encode())["source"] == WORDS
    old = rows[-1]
    _dialogue.confirm_first_use(tmp_path)
    _dialogue.seed(tmp_path, archives={"chat_20260909T000000.jsonl": [json.dumps(old) + "\n"]})
    _dialogue.import_all(tmp_path)
    address = chat_chain.format_address(chat_chain.row_address(old))
    assert chat_chain.resolve_row(tmp_path, address)[0]["text"] == old["text"]
    assert json.loads(chat_chain.recorded_context(tmp_path, address)[1])["text"] == old["text"]
    ChronicleStore(tmp_path).ensure_activated()
    assert memory_inventory.fill_tail(tmp_path, lambda: False)["state"] == "done"
    spec = dataclasses.replace(mv.ROLE_DEFAULTS["integrator"], room_id="1")
    archived = mv.capture_memory_view(tmp_path, {}, spec)
    assert archived.active and display_text(old["text"]) in mv.render_room(archived)
    with pytest.raises(UnicodeEncodeError):
        ds.append(tmp_path, "chat", old)


def test_main_and_other_rooms_keep_the_same_open_rows_through_the_tail_and_wire(tmp_path):
    from ouroboros import memory_reading
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import presence_chat_id
    from ouroboros.tools.review_result import _ask

    env, memory, rooms = world(tmp_path)
    root = env.drive_root
    store = ChronicleStore(root)
    store.ensure_activated()
    place = {"provider": "telegram", "account_id": "bot", "conversation_id": "chat",
             "actor": {"display_name": "Pat\udce9", "platform_actor_id": "42", "is_bot": False},
             "conversation": {"title": "Talk\udce9"}}
    chat = presence_chat_id(conversation_key("telegram", "bot", "chat"))
    first = shared.msg(STAMP, WORDS, source="web", client_message_id="half")
    for row in (first, shared.msg(STAMP, LITERAL, client_message_id="paste"),
                shared.msg(STAMP, "after it", chat_id=rooms["alpha"]),
                shared.msg(STAMP, "Done\udcff", direction="system", type="task_summary", task_id="work1",
                           root_task_id="work1", summary_kind="terminal_root_projection", outcome="Ended\udcff", wake_summary=WORDS),
                shared.msg(STAMP, WORDS, chat_id=chat, source="presence:telegram", transport=place),
                shared.msg(STAMP, "other", chat_id=555, source="presence:telegram", transport={**place, "conversation_id": WORDS})):
        ds.append(root, "chat", row)
    assert memory_inventory.fill_tail(root, lambda: False)["state"] == "done"
    ref = build_owner_message_ref(chat_id=1, client_message_id="half", ts=STAMP, text=WORDS)
    ref["row_sha256"] = chat_chain.source_row_id(first)
    metadata = {"origin_message_ref": ref, "origin_message_text": WORDS}
    task = {"id": "turn0001", "type": "task", "chat_id": 1, "metadata": metadata, "text": WORDS,
            **metadata, "task_contract": {"objective": WORDS}, "image_base64": "invalid"}
    for room in (1, chat):
        spec = dataclasses.replace(mv.ROLE_DEFAULTS["integrator"], room_id=str(room))
        view = mv.capture_memory_view(root, task, spec)
        assert view.active and view.story and view.conversations, view.store_status
        assert view_sha256(view) == view_sha256(canonical_view(view))
        assert mv.snapshot_json(view) == mv.snapshot_json(mv.capture_memory_view(root, task, spec, heads=False))
        text = mv.render_room(view)
        assert "after it" in text and LITERAL in text and r"Talk\udce9" in text
        assert f"«{LITERAL}»" in text and (r"Done\udcff" if room == 1 else r"Ended\udcff") in text
        assert mv.room_chars(view) == mv.json_chars(text)
        assert any(group["key"] == "telegram:bot:" + WORDS for group in view.conversations)
        if room == 1:
            raw, pasted = (w for w in view.room["lane1"] if w["ref"] in {"chat 1 / half", "chat 1 / paste"})
            assert raw["text"] == pasted["text"] == LITERAL
            assert raw["text_sha256"] != pasted["text_sha256"] and raw["chars"] == 3
    ctx = ToolContext(repo_dir=env.repo_dir, drive_root=root, task_id=task["id"], task_metadata=metadata)
    messages, info = context.build_llm_messages(env, memory, task, ctx=ctx)
    assert info["context_fit"]["core_sha256"] and ctx.context_fit_plan.core.memory_view.active
    assert "after it" in _wire(messages) and messages[1]["content"][0]["text"] == LITERAL
    memory_reading.note_view(ctx, messages=project_wire_messages(messages))
    assert "work1" in memory_reading.record_of(ctx)["gists"]
    loop_messages._initialize_owner_directives(ctx, messages)
    assert ctx._owner_directives[0]["content"] == WORDS
    assert ctx._owner_directives[0]["copied_owner_words_chars"] == "3"
    assert loop_messages.owner_source_sha256(ctx) and loop_messages.owner_reply_scope(ctx)
    ctx.task_contract = {"objective": WORDS, "context": WORDS}
    assert LITERAL in _ask(ctx).encode().decode()
    assert chat_chain.resolve_row(root, chat_chain.row_address(first))[0] == first
    source = _memory_read(ctx, source_ref=chat_chain.row_address(first))
    assert json.loads(source.split("\n", 2)[-1])["text"] == WORDS
    assert r"Pat\udce9" in _memory_read(ctx, room_id=str(chat), members=True).encode().decode()


def test_a_nano_rescue_retains_the_original_input_behind_its_reader(tmp_path):
    from types import SimpleNamespace
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.context_fit import ContextCore, MinimumViewUnfit
    from ouroboros.context_input_selection import fit_start_input

    task = {"id": "small", "text": WORDS}
    core = ContextCore.captured(stable=[], head=[], dynamic=[], opening=WORDS, supplements=[], base_prompt="",
                                bible_md="", body_map="", development_md="")

    def fit(text, **options):
        if json.loads(text) == LITERAL:
            raise MinimumViewUnfit("full", fixed_tokens=100, memory_tokens=0, reserve_tokens=10, window_tokens=50, ratio=1)
        return {}, "nano"

    _, _, forms = fit_start_input(SimpleNamespace(drive_root=tmp_path), task, core, "nano", fit,
                                  local=None, probe_prices=None, accepted_prices=[])
    source = json.loads(json.loads(forms["nano"]).split("\n")[2])
    assert json.loads(read_actor_source_bytes(tmp_path, task["id"], source)) == WORDS


def test_verified_quotes_keep_original_lengths_and_survive_a_rebuilt_index(tmp_path):
    from ouroboros import memory_fallback

    root = tmp_path
    store = ChronicleStore(root)
    _dialogue.confirm_first_use(root)
    store.ensure_activated()
    row = shared.msg(STAMP, WORDS, client_message_id="file", source="web")
    ds.append(root, "chat", row)
    address = chat_chain.format_address(chat_chain.row_address(row))
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="memory", current_chat_id=1)
    result = json.loads(_memory_mark(ctx, text="Keep", address=address, quote=WORDS[:2]))
    assert result["ok"] and result["my_human_said_there"] == WORDS
    mark_id = result["mark_id"]
    quote = {"address": address, "speaker": "human", "text": WORDS}
    pos = chat_chain.stream_position_of(root, address)
    page = store.publish_page(room_id=1, author=shared.MIND, text="File.", quotes=[quote],
                              quote_resolver=lambda _: (WORDS, "human"), covers={"rows": [chat_chain.source_row_id(row)], "stream_span": [pos, pos]})
    assert page.ok, page
    before = store.log_path.read_bytes()
    assert not json.loads(_memory_mark(ctx, text="Keep", address=address, quote=LITERAL))["ok"]
    with pytest.raises(UnicodeEncodeError):
        store.mark(chat_chain.row_address(row), "Unchecked", shared.MIND, room_id=1, quote=WORDS)
    with pytest.raises(UnicodeEncodeError):
        store.write_note(room_id=1, task_id="t1", author=shared.MIND, text=WORDS)
    with pytest.raises(UnicodeEncodeError):
        store.publish_page(room_id=1, author=shared.MIND, text="Other.", quotes=[{**quote, "text": "\ud800"}],
                           quote_resolver=lambda _: ("\ud800", "human"), covers={"rows": ["other"], "stream_span": [pos, pos]})
    store.index_path.unlink()
    assert store.get(mark_id)["quote"] == WORDS[:2]
    restored = store.get(page.record["id"])
    assert restored["quotes"] == [quote] and body_sha256(restored) == body_sha256(page.record)
    unit, = memory_fallback._narrative_units(store, (restored["id"],))
    draft = memory_fallback.build_writer_input(root, store, unit, budget_tokens=None)
    assert f"quote (human, {address}): {LITERAL}" in draft.prompt
    assert draft.input_sha256 == hashlib.sha256(draft.prompt.encode()).hexdigest()
    for active in (False, True):
        view = mv.capture_memory_view(root, {}, mv.ROLE_DEFAULTS["integrator"], activate=active)
        assert view.active and LITERAL in mv.render_story(view), view.store_status
        assert r"x\udce9" in mv.render_room(view) and "(2 of 3 characters)" in mv.render_room(view)
    assert LITERAL in _memory_read(ctx, node_id=restored["id"])
    assert store.log_path.read_bytes() == before
    assert store.set_mark_view(mark_id, "meaning", shared.MIND, "Hide the quotation").ok
    hidden = mv.capture_memory_view(root, {}, mv.ROLE_DEFAULTS["integrator"])
    assert hidden.active and hidden.marks[0]["quote"] == ""
    assert store.get(mark_id)["quote"] == WORDS[:2]


def test_replay_keeps_an_archived_note_in_another_room_and_its_oversized_mark_readable(tmp_path):
    from ouroboros.tool_capabilities import tool_result_limit

    _dialogue.confirm_first_use(tmp_path)
    store = ChronicleStore(tmp_path)
    store.ensure_activated()
    note = {"kind": "note", "room_id": "73", "id": "old", "task_id": "t1", "ts": STAMP,
            "text": "Archived\ud800. More.", "author": shared.MIND}
    mark = {"kind": "mark", "room_id": "73", "id": "long", "ts": STAMP, "author": shared.MIND,
            "text": "m" * tool_result_limit("memory_read"), "scope": "room", "visibility": "full",
            "target_ref": {"kind": "task_source", "path": WORDS}}
    with store.log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"kind": "transaction", "schema": 1, "records": [note, mark]}) + "\n")
    assert store.get("old")["text"] == note["text"]
    spec = mv.ViewSpec("integrator", room_id="1")
    view = mv.capture_memory_view(tmp_path, {}, spec)
    assert view.active and display_text(note["text"]) in mv.render_room(view).encode().decode()
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="reader")
    stub = _memory_read(ctx, room_id="73", after_seq=store.get("old")["sequence"])
    assert "memory_read(node_id=long)" in stub and r"x\udce9!" in stub.encode().decode()
    found = _memory_read(ctx, room_id="73", members=True, words=["more"]).encode().decode()
    assert r'«[JSON literal] "Archived\ud800."»' in found and display_text(note["text"]) in found
    assert "memory_read(node_id='old')" in found
    assert "0 of 1 listed records match" in _memory_read(ctx, room_id="73", members=True, words=["ud800"])


def test_late_words_wordless_attachments_and_literal_lookalikes(tmp_path):
    from ouroboros import context_compaction, context_images, owner_held_state, owner_relay
    from ouroboros.delegated_owner_projection import row_version
    from ouroboros.llm_messages import _MessageShapingMixin
    from ouroboros.loop_round_limits import _append_owner_mail_input
    from ouroboros.subagent_work_order import work_order_versions

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="here")
    messages = []
    image = {"type": "image_url", "_caption": WORDS, "_source_path": "file/" + WORDS,
             "image_url": {"url": "data:image/png;base64,AA=="}}
    content = [{"type": "text", "text": ""}, {"type": "text", "text": WORDS}, image]
    _append_owner_mail_input(messages, ctx, {}, content, "Arrival\n" + WORDS, wordless=True)
    assert messages[0]["content"][1]["text"] == LITERAL
    assert messages[0]["content"][2]["_source_path"] == image["_source_path"]
    assert context_compaction.context_reclaim_transcript_sha256(messages)
    _wire(messages)
    text_only = _MessageShapingMixin._replace_image_blocks_with_placeholder(messages, "local")
    assert LITERAL in text_only[0]["content"][2]["text"] and _wire(text_only)
    assert messages[0]["content"][2] == image
    messages[0]["content"][2] = context_images.image_placeholder(image)
    _append_owner_mail_input(messages, ctx, {}, WORDS, "")
    assert messages[-1]["content"].endswith(LITERAL)
    source = context_budget.append_reply_citation(messages, WORDS)
    pasted = context_budget.append_reply_citation(messages, LITERAL)
    assert source is not pasted and source["content"] == pasted["content"]
    assert context_budget.append_reply_citation(messages, WORDS) is source
    assert all(context_budget.host_row_intact(row) for row in messages[-2:])
    assert not context_budget.host_row_intact({**source, "content": "changed"})
    citation = context_budget.append_reply_citation(messages, "A selected passage", owner=True)
    owner_held_state.stamp_input(ctx, citation, None, addressed=True, source=source)
    assert context_budget.owner_context_rows(messages[-3:]) == {0, 2}
    assert context_budget.HOST_DISPLAY_SHA_KEY not in _wire(messages)
    raw = {"text": WORDS, "source": "initial_user", "ref": "", "ts": STAMP}
    paste = {**raw, "text": LITERAL}
    assert owner_words.words_block(raw) == owner_words.words_block(paste)
    assert row_version(raw) != row_version(paste)
    order = {"id": "session", "root_task_id": "here", "metadata": {owner_words.FIELD: [raw]}}
    digest, body = next(work_order_versions(order))
    assert LITERAL in body and hashlib.sha256(body.encode()).hexdigest() == digest
    ctx._owner_directives = [{"source": "initial_user", "content": LITERAL, "ts": STAMP}]
    assert owner_relay.words_unseen_in(ctx, owner_words.words_block(raw))
    assert json.loads(recorded_json(image, ensure_ascii=False).encode()) == image


def test_a_pending_file_decision_keeps_the_held_source_across_the_scheduling_cut(tmp_path):
    from ouroboros import owner_held_state as held
    from tests._store_shared import seed_result

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="here")
    seed_result(tmp_path, ctx.task_id, {"status": "running"})
    rows = [shared.msg(STAMP, "", client_message_id=key, attachments=[{"name": WORDS, "mime": "image/png", "size": 1}])
            for key in ("before", "after")]
    entries = [ds.append(tmp_path, "chat", row) for row in rows]
    ctx.task_metadata = {held.ATTACHMENT_SELECTION_UPPER: entries[-1].seq}
    ctx._held_owner_messages = {chat_chain.format_address(chat_chain.row_address(row)):
                                {**row, "carried": {held.FILES_UNDECIDED: True}} for row in rows}
    ctx.task_contract = {"inherited_attachment_paths": []}
    messages = []
    assert held.settle_carried_files(ctx, messages)
    assert r"x\udce9!" in messages[0]["content"] and "[Host attachment delivery]" in messages[1]["content"]
    assert _wire(messages) and not held.settle_carried_files(ctx, messages)
    saved = held.read_held_state(ctx)["held_owner_messages"]
    assert len(saved) == 2
    for address, row in saved.items():
        assert not held.files_undecided(row) and row["attachments"][0]["name"] == WORDS
        assert chat_chain.format_address(held.owner_row_identity(row)) == address


def test_a_view_keeps_corrections_and_protects_only_the_governing_original():
    from ouroboros.memory_forms import mark_reply_protection
    from ouroboros.memory_view_work import present_view

    item = {"text": WORDS + "\n\nCorrection.", "own_chars": len(WORDS)}
    view = mv.MemoryViewSnapshot(mv.ViewSpec("integrator"), {"state": "active"}, {}, story=(item,))
    assert mv._own_words(present_view(view).story[0]) == (LITERAL, "Correction.")
    assert mv._own_words(item) == (WORDS, "Correction.")
    rows = [{"address": str(i), "pos": i, "owner_side": True, "kind": "human",
             "text_sha256": sha256_recorded(text)} for i, text in enumerate([WORDS, LITERAL])]
    mark_reply_protection(rows, {"governing_owner_words": [{"source": "initial_user", "text": WORDS}]}, replied=9)
    assert [word["immune"] for word in rows] == [True, False]


def test_program_passage_validates_the_selected_units_in_the_original(tmp_path):
    from ouroboros.dialogue_provenance import program_reply_text, recorded_author

    row = shared.msg(STAMP, "😀\udce9OK", declared_author=recorded_author("Note"), late_report_sha256="a" * 64)
    ds.append(tmp_path, "chat", row)
    target = {"program_source": "late_result", "address": chat_chain.format_address(chat_chain.row_address(row)),
              "row_sha256": chat_chain.source_row_id(row)}

    def passage(at, text):
        ref = {**target, "excerpt": {"start_utf16": at, "text": text}}
        return program_reply_text(target, root=tmp_path, room=1, owner_row={"chat_id": 1, "reply_to": ref})

    assert '"OK"' in passage(3, "OK")
    assert passage(1, "OK") == passage(2, "\udce9") == program_reply_text(target)
