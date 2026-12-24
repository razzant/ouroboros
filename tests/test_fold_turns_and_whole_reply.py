"""What a fold counts, what its receipt row says, and the row a Reply answers beside my human's words.

``fold_last_n`` counts tool turns, one model turn with all its calls and results. A count meant as calls, clamped to
the turns there were, would fold them all, the read of a row my human had answered among them, while the receipt
said only how many bodies left; a row known by its Reply's one-line preview alone could then only be recalled, never
checked. So a count above the turns is refused (``tests/test_context_view_tool.py``), the receipt counts what left and
names its sources, and every Reply brings the row it answers through one reading (``reply_source``): whole up to 8,192
characters, else its two ends and its exact read, once, then a short reference bound to it. My human's stand through
folds beside their words; the Safety check reads their corpus, never these rows.
"""
from __future__ import annotations

import copy
import json
import queue
from types import SimpleNamespace

import pytest

from ouroboros import dialogue_store
from ouroboros.chat_chain import format_address, row_address
from ouroboros.context_budget import (
    HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY, OWNER_REPLY_CITATION_KEY, OWNER_WORDS_KIND, QUOTE_HANDLES_KIND,
    REPLY_CITATION_KIND, REPLY_SOURCE_SHA_KEY, bound_host_row, owner_context_rows,
)
from ouroboros.reply_source import append_opening_reply, append_reply_source, reply_source_text, source_reader
from ouroboros.tools.compact_context import _compact_context, get_tools, record_context_view
from tests._context_view_fold import _calls, _context, _fold, _own_call, _receipt, _source, _tool_units, _turn

# A programme note longer than a Reply's 160-character preview, with a non-ASCII letter in it.
NOTE = ("The winter calendar lists the night tour of the East Gallery on Thursday at 19:00; the guides propose "
        "Friday at 18:30, after the café closes. Which time goes into the printed programme?")
LONG_NOTE = "N" * 2_994 + "FINAL!"  # several thousand characters, under WHOLE_REPLY_CHARS: brought whole
LARGE = "H" * 2_048 + "M" * 24_576 + "T" * 4_096  # 30,720 characters: its two ends, its size and its read
ANSWER = "Thursday stays, print it."
ADDRESS = "row:1@2026-11-04T09:12:00+00:00#4e8a1c7b2d90"
OWNER = SimpleNamespace(_owner_directives=[], current_chat_id=1)  # my human's words are a corpus here


def _two_turns():
    """A view before a fold: the turn that read the note my human answered, then a turn of four calls."""
    return [*_source()[:2], *_turn("note", "call_tool:memory_read"),
            *_turn("four", "read_file", "read_file", "search_code", "call_tool:memory_read")]


def _citations(messages):
    return [row for row in messages if row.get(HOST_CONTEXT_KIND_KEY) == REPLY_CITATION_KIND]


def _addr(row):
    return format_address(row_address(row))


def _proposal(root, text=NOTE, client_message_id="proposal"):
    """My earlier row ``text`` in Main, stored; the reference a Reply to it carries."""
    return {"address": _addr(dialogue_store.append(root, "chat", {
        "ts": "2026-11-04T09:00:00+00:00", "direction": "out", "chat_id": 1, "text": text,
        "client_message_id": client_message_id, "delegation_role": "root"}).row)}


def _door(tmp_path, text=NOTE):
    """A run my human's Reply to my earlier row ``text`` opened."""
    from ouroboros.tools.registry import ToolContext

    (tmp_path / "repo").mkdir(exist_ok=True)
    (tmp_path / "data").mkdir(exist_ok=True)
    ctx = ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path / "data", task_id="root-1", task_metadata={
        "root_task_id": "root-1", "delegation_role": "root", "origin_message_text": ANSWER,
        "origin_message_ref": {"chat_id": 1, "client_message_id": "replying-owner"}},
        task_contract={"objective": "x", "delegation_role": "root"})
    ctx.task_metadata["reply_reference"] = _proposal(ctx.drive_root, text)
    return ctx


def _opening(ctx):
    """The opening words as the loop starts on them (``loop.run_llm_loop``): their corpus, then the row they answer."""
    from ouroboros.loop_messages import _initialize_owner_directives

    messages = [{"role": "system", "content": "Identity"}, {"role": "user", "content": ANSWER}]
    append_opening_reply(messages, ctx, _initialize_owner_directives(ctx, messages))
    return messages


def _read_whole(ctx, reader):
    """The words of the read a source row names, as its model makes it: ``memory_read`` page after page, a row larger
    than a page by its character windows (``tools/chronicle._read_rows``)."""
    import re

    from ouroboros.tools.chronicle import _memory_read

    room, address = reader
    words, start, fingerprint = "", 0, ""
    while True:
        page = _memory_read(ctx, room_id=room, rows=True, start=start, fingerprint=fingerprint,
                            **{"from": address, "to": address})
        if (window := re.search(r"\(chars \d+–\d+ of \d+\) ", page)) is None:
            return page  # the row fits one page
        words += page[window.end():]
        if (more := re.search(r"next: from=\S+ start=(\d+) fingerprint=(\S+)", page)) is None:
            return words
        start, fingerprint = int(more.group(1)), more.group(2)


def _active(root):
    """The chronicle as a running work's request leaves it (``memory_view.capture_memory_view``): ``memory_read`` reads
    rows only from an active one, so only then may a long source name that read (``reply_source._read_row``)."""
    from ouroboros.chronicle_store import ChronicleStore

    assert ChronicleStore(root).ensure_activated()["kind"] == "activation"


def _reader(tmp_path, chat_id=1, *, active=True):
    """A work whose model reads its own store (``memory_read`` is its call; ``active``: ``_active``) and holds my
    human's corpus."""
    if active:
        _active(tmp_path)
    return SimpleNamespace(task_id="reader", drive_root=tmp_path, budget_drive_root=tmp_path, current_chat_id=chat_id,
                           task_metadata={}, pending_events=[], event_queue=None, _owner_directives=[],
                           drive_logs=lambda: tmp_path / "logs")


# --- what fold_last_n counts and what its receipt says --------------------------------------------------------------

def test_keep_last_n_bounds_zero_short_history_and_keep_unit_ids_precedence(tmp_path, monkeypatch):
    view = _two_turns()
    note, _four = _tool_units(view)
    for bad in (21, -1, True, None):
        ctx = SimpleNamespace(active_context_mode="low", _active_builtin_tool_result=None)
        record_context_view(ctx, view, [])
        reply = _compact_context(ctx, working_note="Keep note.", keep_last_n=bad)
        assert ctx._active_builtin_tool_result.code == "TOOL_ARG_ERROR", bad
        assert "0 to 20" in reply and getattr(ctx, "_pending_compaction", None) is None
    # keep_last_n=0 folds all eligible tool turns; keep_last_n=4 is valid and keeps short history raw.
    zero_ctx = SimpleNamespace(active_context_mode="low")
    folded_all = _fold(tmp_path, monkeypatch, zero_ctx, view, "k0", keep_last_n=0)
    assert not {"note-0", "four-0"} & _calls(folded_all)
    one_turn = [*_source()[:2], *_turn("only", "read_file")]
    short_ctx = SimpleNamespace(active_context_mode="low")
    kept_short = _fold(tmp_path, monkeypatch, short_ctx, one_turn, "k4", keep_last_n=4)
    assert "only-0" in _calls(kept_short)
    # Explicit keep_unit_ids keeps priority over keep_last_n.
    prio_ctx = SimpleNamespace(active_context_mode="low")
    kept_explicit = _fold(tmp_path, monkeypatch, prio_ctx, view, "k-prio", keep_last_n=0, keep_unit_ids=[note.unit_id])
    assert "note-0" in _calls(kept_explicit) and "four-0" not in _calls(kept_explicit)


def test_fold_last_n_schema_explains_one_model_turn_with_all_calls_and_results():
    desc = get_tools()[0].schema["parameters"]["properties"]["fold_last_n"]["description"].lower()
    assert "one model turn" in desc and "calls and results" in desc


def test_a_refusal_names_at_most_the_newest_eight_turns():
    view = [*_source()[:2], *(row for i in range(12) for row in _turn(f"t{i}", "read_file"))]
    units = _tool_units(view)
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, view, [])
    refused = _compact_context(ctx, working_note="All of it.", fold_last_n=13)
    assert "has 12 foldable tool turns with 12 calls, the newest 8, oldest first: " in refused
    assert refused.count("read_file×1") == 8 and "fold_last_n=12 folds them all" in refused
    assert units[3].unit_id not in refused and units[4].unit_id in refused and len(refused) < 1_200


def test_a_refused_fold_leaves_the_memory_forms_it_named_unselected(monkeypatch):
    """A request naming memory forms used to select them before its later refusals were checked, so a refused
    request still changed the next request's memory view. Only the accepted request selects them."""
    from ouroboros import memory_floor, section_floor

    selected = []
    monkeypatch.setattr(memory_floor, "select_view", lambda plan, mode, forms, **_: selected.append(list(forms)))
    monkeypatch.setattr(section_floor, "shown_core", lambda plan, mode: "")
    for view, count, outcome in (([*_source()[:2]], 1, "found no completed tool unit"),
                                 (_two_turns(), 3, "counts tool turns"), (_two_turns(), 2, "requested")):
        ctx = SimpleNamespace(active_context_mode="low")
        record_context_view(ctx, view, [])
        ctx.context_fit_plan = SimpleNamespace()
        reply = _compact_context(ctx, working_note="Keep the note.", fold_last_n=count, view_address=["F5:page-000"])
        assert outcome in reply, reply
        assert selected == ([["F5:page-000"]] if outcome == "requested" else []), outcome


def _facts_view(messages):
    """The round-facts reader's view of ``messages`` (the shape tests/test_low_mode_and_facts_delta.py builds)."""
    tool_ctx = SimpleNamespace(task_started_at=1_700_000_000.0, last_model_reply_at=None, model_choice_citation="")
    return SimpleNamespace(
        round_idx=1, active_context_mode="low", active_model="openai/gpt-5.4", messages=messages,
        tool_schemas=[{"type": "function", "function": {"name": "compact_context"}}],
        tools=SimpleNamespace(_ctx=tool_ctx, available_tools=lambda: ["compact_context"]),
        context_fit_plan=SimpleNamespace(provider="openrouter", rendered_mode="low", preferred_mode="low"),
        accumulated_usage={"_context_profile": "owner_low", "_context_prompt_estimate": 20_000,
                           "_context_reply_allowance_tokens": 65_536, "_context_response_reserve_tokens": 65_536,
                           "_context_capacity_total_tokens": 1_000_000, "_context_target_total_tokens": 250_000,
                           "_context_target_input_tokens": 250_000})


def test_inspect_and_the_round_facts_show_what_fold_last_n_counts():
    """Inspect gives each tool unit its calls and tools; the round facts count the foldable tool turns, as a fold does."""
    from ouroboros.loop_messages import _build_context_facts

    view = _two_turns()
    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, view, [])
    units = json.loads(_compact_context(ctx, inspect=True))["units"]
    assert [(unit["calls"], unit["tools"]) for unit in units if unit["kind"] == "tool"] == [
        (1, "memory_read×1"), (4, "read_file×2, search_code×1, memory_read×1")]
    line, _ = _build_context_facts(_facts_view(view), now=1_700_000_060.0)
    assert "own notes in view 0 | foldable tool turns 2" in line


def test_round_facts_exclude_standing_fold_turns_and_distinguish_observed_tool_results(tmp_path, monkeypatch):
    from ouroboros.loop_messages import _build_context_facts

    ctx = SimpleNamespace(active_context_mode="low")
    after_full = _fold(tmp_path, monkeypatch, ctx, _source(), "standing-fold", keep_unit_ids=[])
    # Append two new foldable tool turns (5 calls total) after the standing full-fold call.
    extended = [*after_full, *_turn("t1", "call_tool:memory_read"),
                *_turn("t2", "read_file", "read_file", "search_code", "read_file")]
    facts_ctx = _facts_view(extended)
    facts_ctx.accumulated_usage["_pacing_tool_activity"] = {"read_file": {"calls": 5, "error_calls": 0}}
    line, _ = _build_context_facts(facts_ctx, now=1_700_000_060.0)
    assert "own notes in view 1 | foldable tool turns 2" in line
    assert "observed tool results 5 (0 errored)" in line


def _called(call_id, *calls):
    """One model turn of ``(tool, arguments)`` calls with their results."""
    return [{"role": "assistant", "content": "", "tool_calls": [
        {"id": f"{call_id}-{n}", "type": "function", "function": {
            "name": name, "arguments": arguments if isinstance(arguments, str) else json.dumps(arguments)}}
        for n, (name, arguments) in enumerate(calls)]},
        *({"role": "tool", "tool_call_id": f"{call_id}-{n}", "content": f"body {n} " * 30} for n in range(len(calls)))]


def test_a_receipt_row_counts_what_left_and_names_each_source_once_the_latest_first(tmp_path, monkeypatch):
    """The receipt row counts the folded turns, calls and other rows (``at_source``) and names every folded call by its
    tool and argument values, the latest first: equal calls once, calls that differ in their root or in a nested
    argument each, a gateway's or an unknown tool's call too, and one without values, or whose arguments are no JSON,
    by its tool alone. The lone fold call is no kept turn. Native review writes the same facts; a receipt that could
    not be stored carries its lists instead; a tight fit drops the names first and says how many."""
    from ouroboros.loop_round_limits import _run_round_compaction
    from ouroboros.tools.compact_context import fold_facts_view

    long = "/data/" + "x" * 200
    view = [*_source()[:2],
            *_called("one", ("read_file", {"root": "system_repo", "path": "src/a.py"}), ("tree_read", {}),
                     ("run_command", {"cwd": "/work", "cmd": ["git", "log", "--oneline"]})),
            *_called("two", ("call_tool", {"name": "ext_5_board_read", "arguments": {"board": "B-7", "limit": 5}}),
                     ("read_file", {"root": "active_workspace", "path": "src/a.py"}), ("search_code", "{not json"),
                     ("read_file", {"path": long})),
            *_called("three", ("edit_batch", {"edits": [{"path": "src/c.py", "old_str": "x"}], "root": "active_workspace"}),
                     ("read_file", {"root": "system_repo", "path": "src/a.py"})),
            *({"role": "assistant", "content": f"Interim note {i}."} for i in range(3))]

    def fold(name, fit=lambda rows, schemas: {"accepted": True}):
        ctx = SimpleNamespace(active_context_mode="low")
        record_context_view(ctx, view, [])
        arguments = {"working_note": "Three turns and three remarks.", "keep_unit_ids": []}
        current = [*copy.deepcopy(view), _own_call("cc", arguments),
                   {"role": "tool", "tool_call_id": "cc", "content": _compact_context(ctx, **arguments)}]
        folded = _run_round_compaction(current, _context(tmp_path / name, ctx, [], monkeypatch, fit))
        assert ctx._context_view_receipt["status"] == "applied"
        return ctx._context_view_receipt, _receipt(folded)[0]

    receipt, notice = fold("normal")
    assert notice["at_source"] == {"bodies_removed": 6, "tool_turns": 3, "tool_calls": 9, "other_rows": 3, "notes_kept": 1}
    assert notice["folded_sources"] == [
        "read_file system_repo src/a.py", "edit_batch src/c.py x active_workspace", f"read_file {long[:160]}…",
        "search_code", "read_file active_workspace src/a.py", "ext_5_board_read B-7 5",
        "run_command /work git log --oneline", "tree_read"]
    assert "older_folded_sources" not in notice and notice["receipt_source"] != "unavailable"
    assert not {"restore_checkpoint", "bodies_removed"} & set(notice) and "tool" not in notice["residue"]

    native = fold_facts_view(receipt, view, stored=True)
    assert (native["at_source"], native["folded_sources"]) == (notice["at_source"], notice["folded_sources"])
    unstored = fold_facts_view(receipt, view, stored=False)
    assert (unstored["tool_turns"], unstored["tool_calls"], unstored["other_rows"]) == (3, 9, 3)
    assert {"bodies_removed", "restore_checkpoint"} <= set(unstored) and "folded_sources" not in unstored

    _, tight = fold("tight", lambda rows, schemas: {"accepted": '"folded_sources"' not in str(rows[-1].get("content"))})
    assert "folded_sources" not in tight and tight["folded_sources_omitted"] == 8
    assert tight["at_source"] == notice["at_source"]


@pytest.mark.parametrize("name", ["search_code", "call_tool"])
def test_a_folded_call_that_escaped_half_a_surrogate_pair_leaves_a_view_that_encodes(tmp_path, monkeypatch, name):
    """A model may escape half a surrogate pair in an argument, called directly or through the gateway. Its fold applies
    like any other and its name reads "?" there: a row or a stored receipt that cannot encode ended the work."""
    from ouroboros.context_compaction import context_reclaim_transcript_sha256

    arguments = '{"query": "broken \\ud83d escape"}'
    if name == "call_tool":
        arguments = f'{{"name": "search_code", "arguments": {arguments}}}'
    ctx = SimpleNamespace(active_context_mode="low")
    folded = _fold(tmp_path, monkeypatch, ctx, [*_source()[:2], *_called("odd", (name, arguments))], "fold", keep_unit_ids=[])
    assert _receipt(folded)[0]["folded_sources"] == ["search_code broken ? escape"]
    assert context_reclaim_transcript_sha256(folded)


def _noted(tmp_path, monkeypatch, ctx):
    """A full fold's note with its standing rows, then two reads: the view, its units, the id that fold's receipt row
    printed for the note and the note's unit id."""
    from ouroboros.context_compaction import context_units, unit_kind

    first = _fold(tmp_path, monkeypatch, ctx, [*_source()[:2], *_called("a", ("read_file", {"path": "first.py"}))],
                  "fold-1", keep_unit_ids=[])
    view = [*first, *_called("b", ("read_file", {"path": "shown.py"})), *_called("c", ("read_file", {"path": "unshown.py"}))]
    units = context_units(view, scope="dialogue")
    return view, units, _receipt(first)[0]["note"], next(u.unit_id for u in units if unit_kind(view, u) == "capsule")


def _note_texts(rows):
    from ouroboros.context_compaction import _capsule_metadata

    return [row["content"][0]["text"].partition("\n")[2] for row in rows if _capsule_metadata(row)[1]]


def test_a_receipt_names_only_what_left_beside_standing_rows_an_earlier_note_and_a_read_not_shown(tmp_path, monkeypatch):
    """A fold of every turn in a view that holds an earlier note, that fold's standing call and a read its send did not
    show whole takes the shown read alone, and its receipt names that one: never the call that stands, the note or the
    read that stayed."""
    from ouroboros.loop_round_limits import _run_round_compaction

    ctx = SimpleNamespace(active_context_mode="low")
    view, units, _printed, _note = _noted(tmp_path, monkeypatch, ctx)
    record_context_view(ctx, view, [])
    ctx._last_context_observation["exposed_units"] = [
        {"unit_id": unit.unit_id, "raw_sha256": unit.raw_sha256} for unit in units[:-1]]
    assert "requested" in _compact_context(ctx, working_note="The shown read is understood.", keep_last_n=0)
    folded = _run_round_compaction(copy.deepcopy(view), _context(tmp_path, ctx, [], monkeypatch))
    notice = json.loads([row["content"] for row in folded if str(row.get("content")).startswith(
        "[Context view receipt]")][-1].split("\n", 1)[1])
    assert notice["folded_sources"] == ["read_file shown.py"]
    assert notice["at_source"] == {"bodies_removed": 1, "tool_turns": 1, "tool_calls": 1, "notes_kept": 2}
    assert _calls(folded) == {"fold-1", "c-0"}
    assert _note_texts(folded) == ["Note written by fold-1.", "The shown read is understood."]


def test_a_note_is_replaced_by_the_id_its_receipt_printed(tmp_path, monkeypatch):
    """``view:``, the one id a fold's receipt row prints for its note, replaces that note as its unit id does: the note
    leaves with its own fold's standing rows, whose ``compact_context`` call is no source that left. Both ids together
    name one note. A note both kept and replaced, whichever ids name it, and a ``view:`` id of no note in view are
    refused and queue nothing."""
    ctx = SimpleNamespace(active_context_mode="low", _active_builtin_tool_result=None)
    view, _units, printed, note = _noted(tmp_path, monkeypatch, ctx)
    assert printed.startswith("view:") and note.startswith("unit:")
    record_context_view(ctx, view, [])
    for words, selector in (("both name", {"keep_unit_ids": [note], "replace_note_ids": [printed]}),
                            ("both name", {"keep_unit_ids": [printed], "replace_note_ids": [printed]}),
                            ("these are not: ['view:0000", {"replace_note_ids": ["view:" + "0" * 64]})):
        assert words in _compact_context(ctx, working_note="Merged.", **selector)
        assert ctx._active_builtin_tool_result.code == "TOOL_ARG_ERROR" and ctx._pending_compaction is None
    for n, ids in enumerate(([note], [printed], [printed, note])):
        merged = _fold(tmp_path, monkeypatch, ctx, view, f"merge-{n}", keep_last_n=0, replace_note_ids=ids)
        receipt = ctx._context_view_receipt
        assert [replaced["unit_id"] for replaced in receipt["replaced_notes"]["notes"]] == [note]
        assert _calls(merged) == {f"merge-{n}"} and _note_texts(merged) == [f"Note written by merge-{n}."]
        assert _receipt(merged)[0]["folded_sources"] == ["read_file unshown.py", "read_file shown.py"]


def test_the_residue_counts_no_lone_fold_call_as_a_kept_turn():
    """The view's own newest call, when it is a lone compact_context call, is no turn a fold kept; an earlier lone call
    is one, also where a native lane holds the applying call out of its units (``native_tool_unit_active``)."""
    from ouroboros.context_budget import NATIVE_TOOL_FOLD_HOLD_KEY
    from ouroboros.tools.compact_context import residue_by_kind

    own = _turn("own", "compact_context")
    assert "tool" not in residue_by_kind([*_source()[:2], *own])
    assert residue_by_kind([*_source(), *own])["tool"]["units"] == 1  # the earlier read is a turn it kept
    assert residue_by_kind([*_source()[:2], *_turn("both", "compact_context", "read_file")])["tool"]["units"] == 1
    applying = _turn("applying", "compact_context")
    applying[0][NATIVE_TOOL_FOLD_HOLD_KEY] = True
    assert residue_by_kind([*_source()[:2], *own, *applying])["tool"]["units"] == 1


# --- the row a Reply answers: one reading ----------------------------------------------------------------------------

def test_a_replied_row_is_its_words_up_to_8192_characters_else_its_two_ends_its_size_and_its_read():
    """``reply_source_text``: a row whole up to 8,192 characters, else, where this model can make a read that returns
    the middle (``source_reader``), its first 2,048 and last 4,096 with its size and that read, and without one the
    row whole; a passage's full source; the files the row names, with a lost one's outcome. Nothing for a program's
    message, a card, a row without words or files, or a target without an address."""
    exact = "y" * 8_192
    assert reply_source_text({"address": ADDRESS, "author": "Ouroboros", "text": exact}) == (
        f"[Reply source from Ouroboros at {ADDRESS}]\n{exact}")
    text = "".join(f"{i:05d} " for i in range(2_000))  # 12,000 characters
    assert reply_source_text({"address": ADDRESS, "author": "Ouroboros", "text": text}) == (
        f"[Reply source from Ouroboros at {ADDRESS}]\n{text}"), "no read this model can make: the row whole"
    answer_row = "row:7@2026-11-04T09:20:00+00:00#0123456789ab"
    for reader in (("1", ADDRESS), ("7", answer_row)):
        target = {"address": ADDRESS, "author": "Ouroboros", "text": text}
        head, body = reply_source_text(target, reader=reader).split("\n", 1)
        assert body == f"{text[:2048]}\n[…]\n{text[-4096:]}"
        assert head == (f"[Reply source from Ouroboros at {ADDRESS}; 12000 chars, its middle 5856 omitted here, whole: "
                        f"memory_read(room_id='{reader[0]}', rows=true, from='{reader[1]}', to='{reader[1]}')]")
    files = [{"name": "map.pdf", "mime": "application/pdf", "size": 55}, {"name": "report.pdf", "unavailable": "too_large"}]
    assert reply_source_text({"address": ADDRESS, "author": "Ouroboros", "text": "A short row.", "attachments": files}) == (
        f"[Reply source from Ouroboros at {ADDRESS}]\nA short row.\n[Host-retained attachments: map.pdf (application/pdf, "
        "55 bytes)]\n[Host fact: attachment delivery; not the owner's words]\n[ATTACHMENTS]\n"
        "- report.pdf: not received (reason=too_large, ordinal=1)\n[END_ATTACHMENTS]")
    assert reply_source_text({"address": ADDRESS, "text": "", "excerpt": {"text": "x", "start_utf16": 0}}) == (
        f"[Full source from author not recorded at {ADDRESS}]\n(source unavailable)")
    for target in ({"address": ADDRESS, "text": text, "program_source": "agent_note"},
                   {"address": "quiz q1 of task t1", "text": text}, {"address": ADDRESS, "text": " \n\t "},
                   {"address": ADDRESS, "text": None}, {"text": text}):
        assert reply_source_text(target) == "", target


def test_a_run_opened_by_a_reply_sees_the_row_it_answers_whole_once_its_words_are_the_corpus(tmp_path):
    ctx = _door(tmp_path)
    messages = [{"role": "system", "content": "Identity"}, {"role": "user", "content": ANSWER}]
    append_opening_reply(messages, ctx)  # no corpus yet, where the Safety check reads every user row: no row
    assert len(messages) == 2
    messages = _opening(ctx)
    append_opening_reply(messages, ctx)  # once however often the start reads it
    [row] = _citations(messages)
    address = ctx.task_metadata["reply_reference"]["address"]
    assert row["content"] == f"[Reply source from Ouroboros at {address}]\n{NOTE}" and messages[-1] is row
    assert row[OWNER_REPLY_CITATION_KEY] is True and len(ctx._owner_directives) == 1  # context, never their words


def test_a_letter_question_opens_with_its_peer_words_once_and_separate_from_the_owners(tmp_path):
    from ouroboros.chat_references import ingress_reply, reply_target
    from tests._dialogue import confirm_first_use
    from tests._peer_letter_reply import _row, _selection

    ctx = _door(tmp_path)
    confirm_first_use(ctx.drive_root)
    card = _row(ctx.drive_root, to="Velm", state="needs_input", question={"question_id": "q", "text": NOTE})
    reference = ctx.task_metadata["reply_reference"] = ingress_reply(
        ctx.drive_root, _selection(card, "question"), web_chat_id=1)
    messages = _opening(ctx)
    append_opening_reply(messages, ctx)
    [source] = _citations(messages)
    assert source["content"] == f"[Reply source from Velm (peer; MultiBrain question; {_addr(card)}); local Reply to Ouroboros]\n> {NOTE}"
    assert source[OWNER_REPLY_CITATION_KEY] is True
    assert [row["content"] for row in ctx._owner_directives] == [ANSWER]
    append_reply_source(messages, ctx, reply_target(ctx.drive_root, reference), ctx.drive_root, owner=True)
    kept, link = _citations(messages)  # a later Reply to that part names the quoted source still in view
    assert kept is source and link[REPLY_SOURCE_SHA_KEY] == source[HOST_TEXT_SHA_KEY] and NOTE not in link["content"]


@pytest.mark.parametrize("text", ["A short row.", "Thursday:\n  19:00 East Gallery\n  21:00 café closes"])
def test_a_short_row_a_reply_preview_shows_or_reflows_rides_as_written_too(tmp_path, text):
    """A Reply's one-line preview is no reading of the row it answers, however short: the row rides as written."""
    [row] = _citations(_opening(_door(tmp_path, text)))
    assert row["content"].split("\n", 1)[1] == text and row[OWNER_REPLY_CITATION_KEY] is True


@pytest.mark.parametrize("case", ["scheduled", "scheduled_with_origin", "ui_control", "task", "continuation",
                                  "admission"])
def test_no_row_where_no_message_of_my_human_opened_the_run(tmp_path, case):
    ctx = _door(tmp_path)
    if case == "scheduled":
        del ctx.task_metadata["origin_message_ref"]
    elif case == "scheduled_with_origin":
        ctx.task_metadata["schedule_id"] = "sched-1"
    elif case == "admission":
        from ouroboros.dialogue_provenance import admission_note, recorded_author

        ctx._admission_author = admission_note({"admission_author": {
            "author": recorded_author("peer"), "row_address": "row:1@2026-12-16T10:00:00+00:00#abcdef012345"}})
    else:
        ctx.task_metadata["objective_author"] = {"kind": case}
    assert not _citations(_opening(ctx))


def test_a_programs_note_opens_the_run_as_its_declared_author_and_seeds_no_owner_row(tmp_path):
    """The admission's own record (``dialogue_provenance.admission_note``): the machine's opening words reach Safety
    under the declared author, and the owner corpus a Continue reads stays empty of them."""
    from ouroboros import safety
    from ouroboros.context import build_user_content
    from ouroboros.loop_messages import _initialize_owner_directives, _record_owner_directive
    from ouroboros.safety_evidence import program_opening_source

    ctx = _door(tmp_path)
    ctx._admission_author = {"author": {"kind": "agent", "label": "Build agent", "basis": "self_declared"},
                             "row_address": "row:1@2026-12-16T10:00:00+00:00#abcdef012345", "origin": {}}
    content = build_user_content({"text": ANSWER, "admission_author": ctx._admission_author})
    _initialize_owner_directives(ctx, [{"role": "user", "content": content}])

    assert getattr(ctx, "_owner_directives", None) in (None, []), "a program's words never enter the owner corpus"
    [row] = program_opening_source(ctx)
    assert row["msg_id"].endswith("#abcdef012345") and row["content"].endswith(ANSWER)
    _record_owner_directive(ctx, source="owner_mailbox", content="Keep the note private.", origin={"mail_kind": "owner_text"})
    evidence = {}
    safety._build_check_prompt("run_command", {"cmd": ["echo", "demo"]}, ctx=ctx, evidence=evidence)
    [owner, program] = evidence["capture"][1]["occasion"]["sources"]
    assert owner["content"] == "Keep the note private." and owner["author"].startswith("the owner:")
    assert program["author"] == 'agent "Build agent" (declared, not verified)'
    assert program["content"].endswith(ANSWER) and "host framing" in program["content_view"]
    # A run without the retained words names the row; nothing is rebuilt from its address.
    ctx._program_opening = None
    [named] = program_opening_source(ctx)
    assert "content" not in named and named["content_status"] and named["program_author"] == row["program_author"]
    assert program_opening_source(SimpleNamespace()) == []


def test_a_run_opened_by_a_passage_reply_sees_its_full_source_and_selection_and_a_fold_keeps_both(
        tmp_path, monkeypatch):
    from ouroboros.chat_references import ingress_reply

    ctx = _door(tmp_path)
    address = ctx.task_metadata["reply_reference"]["address"]
    ctx.task_metadata["reply_reference"] = ingress_reply(ctx.drive_root, {"reply_to": address, "reply_excerpt": {
        "text": "East Gallery", "start_utf16": NOTE.index("East Gallery")}})
    view = [*_opening(ctx), *_turn("one", "read_file"), *_turn("two", "read_file")]
    source, selection = _citations(view)
    assert source["content"] == f"[Full source from Ouroboros at {address}]\n{NOTE}" and "East Gallery" in selection["content"]
    assert selection[REPLY_SOURCE_SHA_KEY] == source[HOST_TEXT_SHA_KEY]
    assert source[OWNER_REPLY_CITATION_KEY] is True and selection[OWNER_REPLY_CITATION_KEY] is True
    one, _two = _tool_units(view)
    folded = _fold(tmp_path, monkeypatch, SimpleNamespace(active_context_mode="low"), view, "f", keep_unit_ids=[one.unit_id])
    assert source in folded and selection in folded and "two-0" not in _calls(folded)


def test_the_openings_own_row_for_a_lost_file_is_the_one_source_a_later_reply_names(tmp_path):
    """A row whose file was lost already rides in the opening's own row (``context.build_runtime_section``): the loop's
    opening adds nothing beside it, and a later Reply to it names it by a reference bound to it. An agent note's Reply
    to such a row brings it too, marked not my human's."""
    target = {"address": ADDRESS, "author": "Ouroboros", "text": NOTE,
              "attachments": [{"name": "report.pdf", "unavailable": "too_large"}]}
    opening = bound_host_row(REPLY_CITATION_KIND, reply_source_text(target), extra={OWNER_REPLY_CITATION_KEY: True})
    messages = [{"role": "user", "content": ANSWER}, opening]
    assert append_reply_source(messages, OWNER, target, owner=True, opening=True) is opening and len(messages) == 2
    append_reply_source(messages, OWNER, target, owner=True)
    assert messages[-1][REPLY_SOURCE_SHA_KEY] == opening[HOST_TEXT_SHA_KEY] and "report.pdf" in opening["content"]
    note_view = []
    append_reply_source(note_view, SimpleNamespace(), target)  # an agent note's Reply: no corpus, its file lost
    [note] = note_view
    assert note["content"] == opening["content"] and note[OWNER_REPLY_CITATION_KEY] is False


@pytest.mark.parametrize("passage_first", [False, True])
def test_a_reply_to_all_of_a_row_and_one_to_its_passage_share_its_one_source_row(passage_first):
    """One row's words ride once whichever Reply comes first; each keeps its own link bound to that row: a passage its
    citation, the whole row its short reference."""
    from ouroboros.dialogue_provenance import excerpt_citation
    from ouroboros.reply_source import _reference

    whole = {"address": ADDRESS, "author": "Ouroboros", "text": NOTE}
    passage = {**whole, "excerpt": {"text": "East Gallery", "start_utf16": NOTE.index("East Gallery")}}
    messages = []
    for target in (passage, whole) if passage_first else (whole, passage):
        append_reply_source(messages, OWNER, target, owner=True)
    source, *links = messages
    head = "[Full source " if passage_first else "[Reply source "
    assert source["content"].startswith(head) and NOTE in source["content"] and source[OWNER_REPLY_CITATION_KEY]
    assert [row["content"] for row in links] == [excerpt_citation(passage), *[_reference(whole)] * passage_first]
    assert {row[REPLY_SOURCE_SHA_KEY] for row in links} == {source[HOST_TEXT_SHA_KEY]}


def test_direct_replies_to_a_b_a_bring_each_row_once_and_name_a_again_by_a_reference(tmp_path):
    """Direct input replying to A, B, then A again: each row rides once, before the words that cite it; the second
    Reply to A is named by a short reference bound to A's row. Safety reads the owner's three replies and their
    targets from the work's sources, never from the transcript. Only a caller without a work context supplies
    quoted input directly."""
    from ouroboros.loop_round_limits import _append_direct_input
    from ouroboros.safety_evidence import checked_call_evidence

    a, b = _proposal(tmp_path, NOTE, "note-a"), _proposal(tmp_path, "The café closes at 18:00.\nGuides know.", "note-b")
    ctx = SimpleNamespace(task_id="direct", drive_root=tmp_path, budget_drive_root=tmp_path, current_chat_id=1,
                          task_metadata={}, pending_events=[], event_queue=None, _owner_directives=[])
    messages = []
    for n, ref in enumerate((a, b, a)):
        _append_direct_input(messages, ctx, tmp_path, "direct", {"text": f"Words {n}.", "client_message_id": f"d-{n}",
                                                                 "reply_reference": ref})
    assert [row.get(HOST_CONTEXT_KIND_KEY) for row in messages] == [REPLY_CITATION_KIND, OWNER_WORDS_KIND] * 3
    assert messages[0]["content"] == f"[Reply source from Ouroboros at {a['address']}]\n{NOTE}"
    assert messages[4]["content"] == (f"[My human's words below reply to Ouroboros at {a['address']}; its words stand "
                                      "in the Reply source row above] " + json.dumps(NOTE[:159] + "…", ensure_ascii=False))
    assert messages[4][REPLY_SOURCE_SHA_KEY] == messages[0][HOST_TEXT_SHA_KEY] and owner_context_rows(messages) == {0, 2, 4}
    without = [row for row in messages if row.get(HOST_CONTEXT_KIND_KEY) != REPLY_CITATION_KIND]
    evidence = checked_call_evidence(ctx, messages, None, tool_name="send_message")
    assert evidence == checked_call_evidence(ctx, without, None, tool_name="send_message")
    assert [(row["content"], row["reply_to"]["address"]) for row in evidence[0]] == [
        (f"Words {n}.", ref["address"]) for n, ref in enumerate((a, b, a))]
    assert evidence[0][0]["reply_to"]["text"] == NOTE
    assert checked_call_evidence(SimpleNamespace(), messages, None)[0] == []
    [quoted] = checked_call_evidence(None, [messages[0]], None)[0]
    assert quoted == {"role": "user", "content": messages[0]["content"]}


def _server(tmp_path, task):
    """The host's routing state with ``task`` running (the shape tests/test_project_routing_v664.py builds)."""
    def no_bubble(*_a, **_k):
        raise AssertionError("routing receipts must not create assistant bubbles")

    quiet = SimpleNamespace(inject_observation=lambda _text: None, pause=lambda: None, resume=lambda: None)
    return SimpleNamespace(DRIVE_ROOT=tmp_path, PENDING=[], RUNNING={task["id"]: {"task": task}},
                           load_state=lambda: {"owner_id": 1, "owner_chat_id": 1},
                           update_state=lambda fn: fn({"owner_id": 1, "owner_chat_id": 1}), consciousness=quiet,
                           get_chat_agent=lambda: SimpleNamespace(_busy=False),
                           handle_chat_direct=lambda *_a, **_k: None, send_with_budget=no_bubble)


def _mail(tmp_path, messages, *texts, note=NOTE, passage=False):
    """My human's mail into a running Project work, each replying to my earlier row ``note`` in Main (``passage``:
    selecting a passage of it), drained into ``messages``; the reader and the reference."""
    from ouroboros.chat_references import ingress_reply
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.projects_registry import create_project
    from ouroboros.server_owner_routing import _route_project_chat_to_running_task

    tmp_path.mkdir(exist_ok=True)
    chat_id = int(create_project(tmp_path, "reply-room")["chat_id"])
    task = {"id": "work-root", "chat_id": chat_id, "root_task_id": "work-root", "delegation_role": "root",
            "drive_root": str(tmp_path)}
    reference = _proposal(tmp_path, note)
    if passage:
        reference = ingress_reply(tmp_path, {"reply_to": reference["address"], "reply_excerpt": {
            "text": "East Gallery", "start_utf16": note.index("East Gallery")}})
    for n, text in enumerate(texts):
        assert _route_project_chat_to_running_task(_server(tmp_path, task), chat_id, text, f"owner-{n}",
                                                   task_metadata={"reply_reference": reference}) == "work-root"
    reader = SimpleNamespace(task_id="work-root", drive_root=tmp_path, budget_drive_root=tmp_path, current_chat_id=chat_id,
                             task_metadata={}, pending_events=[], event_queue=None, drive_logs=lambda: tmp_path / "logs")
    _active(tmp_path)
    _drain_incoming_messages(messages, queue.Queue(), tmp_path, "work-root", None, set(), owner_ctx=reader)
    return reader, reference


def test_mail_replying_twice_to_one_row_brings_it_once_then_a_reference_and_reads_a_long_one_where_it_is(tmp_path):
    """Two mails replying to my row in Main: the row once, before the first words that cite it, then a reference to
    it before the second. A row past the cap names the read that returns it: the Project room the Reply was written in
    does not hold my row in Main, so the read is in Main, the room its address names."""
    messages = []
    reader, reference = _mail(tmp_path, messages, ANSWER, "And tell the guides.")
    assert [row.get(HOST_CONTEXT_KIND_KEY) for row in messages] == [REPLY_CITATION_KIND, OWNER_WORDS_KIND] * 2
    assert messages[0]["content"] == f"[Reply source from Ouroboros at {reference['address']}]\n{NOTE}"
    assert messages[2][REPLY_SOURCE_SHA_KEY] == messages[0][HOST_TEXT_SHA_KEY] and NOTE not in messages[2]["content"]
    assert [r["reply_to"]["text"] for r in reader._owner_directives] == [NOTE, NOTE]
    long = []
    reader, reference = _mail(tmp_path / "long", long, ANSWER, note=LARGE)
    address = reference["address"]
    assert reader.current_chat_id != 1 and len(long[0]["content"]) < 6_500
    assert (f"30720 chars, its middle 24576 omitted here, whole: memory_read(room_id='1', rows=true, from='{address}', "
            f"to='{address}')]") in long[0]["content"]
    assert LARGE[2048:-4096] in _read_whole(reader, ("1", address))
    assert LARGE[2048:-4096] not in _read_whole(reader, (str(reader.current_chat_id), address))


@pytest.mark.parametrize("reply", ["whole", "passage"])
@pytest.mark.parametrize("selector", ["omitted", "named"])
def test_a_fold_keeps_what_my_humans_words_cite_beside_them(tmp_path, monkeypatch, reply, selector):
    """keep_unit_ids [] and an explicit list that does not name them both keep the rows a Reply cites beside my
    human's words (the whole row, or a selected passage and its source), as they keep the words; the reads fold."""
    view = [*_source()[:2], *_turn("one", "read_file"), *_turn("two", "read_file")]
    _mail(tmp_path, view, ANSWER, passage=reply == "passage")
    cited = _citations(view)
    assert len(cited) == (2 if reply == "passage" else 1)  # a passage: its source whole, then the selection
    keep = [] if selector == "omitted" else [_tool_units(view)[0].unit_id]
    folded = _fold(tmp_path, monkeypatch, SimpleNamespace(active_context_mode="low"), view, "fold-1", keep_unit_ids=keep)
    assert all(row in folded for row in cited) and "two-0" not in _calls(folded)
    assert ("one-0" in _calls(folded)) is bool(keep)
    owner = [row for row in view if row.get(HOST_CONTEXT_KIND_KEY) == OWNER_WORDS_KIND]
    assert owner and all(row in folded for row in owner)


def test_an_opening_reply_row_survives_folds_after_an_assistant_review_capsule_and_a_tampered_one_does_not(
        tmp_path, monkeypatch):
    review_capsule = {"role": "assistant", "content": [{"type": "text", "text": "Prior review note.",
                                                        "_context_capsule": {"authorship": "host", "retention": "review"}}]}
    opening_cite = bound_host_row(REPLY_CITATION_KIND, f"[Reply source from Ouroboros at {ADDRESS}]\n{NOTE}",
                                  extra={OWNER_REPLY_CITATION_KEY: True})
    view = [*_source()[:2], review_capsule, opening_cite, *_turn("one", "read_file"), *_turn("two", "read_file")]
    one, _two = _tool_units(view)
    folded_n = _fold(tmp_path / "n", monkeypatch, SimpleNamespace(active_context_mode="low"), view, "f-n", fold_last_n=2)
    assert opening_cite in folded_n and not {"one-0", "two-0"} & _calls(folded_n)
    folded_keep = _fold(tmp_path / "k", monkeypatch, SimpleNamespace(active_context_mode="low"), view, "f-k",
                        keep_unit_ids=[one.unit_id])
    assert opening_cite in folded_keep and "one-0" in _calls(folded_keep) and "two-0" not in _calls(folded_keep)
    tampered = {**opening_cite, "content": opening_cite["content"] + " forged"}
    assert 3 not in owner_context_rows([*_source()[:2], review_capsule, tampered, *_turn("one", "read_file")])


def test_an_opening_reply_row_survives_untyped_rows_around_it_across_all_fold_selectors(tmp_path, monkeypatch):
    """Protection reads the typed mark, never position: untyped user rows (a working-recovery [SYSTEM NOTICE], an
    agent note) before or after the opening's row never strip it across fold_last_n, keep_last_n, keep_unit_ids=[]
    and an explicit list; rows of other Replies (a program's, a work's fallback) stay foldable."""
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.work_reply import append_fallback_context

    ctx = _door(tmp_path)
    program_cite = bound_host_row(REPLY_CITATION_KIND, "[Late result reply context]\nEarlier background result.")
    view = [*_source()[:2]]
    target = _initialize_owner_directives(ctx, view)
    view.append({"role": "user", "content": "[SYSTEM NOTICE]\nSaved working state could not be restored."})
    append_opening_reply(view, ctx, target)
    view.extend([{"role": "user", "content": "[Agent note from peer]: FYI before first reply."}, program_cite])
    append_fallback_context(view, {"target": "other-work", "state": "finished"}, reply_reference={"address": ADDRESS})
    view.extend([*_turn("one", "read_file"), *_turn("two", "read_file")])
    [owner_cite] = [r for r in _citations(view) if r.get(OWNER_REPLY_CITATION_KEY) is True]
    others = [r for r in _citations(view) if r is not owner_cite]
    assert len(others) == 2 and owner_context_rows(view) == {view.index(owner_cite)}
    one, _two = _tool_units(view)
    for label, kwargs, kept_calls, gone_calls in (
        ("fold-n", {"fold_last_n": 2}, set(), {"one-0", "two-0"}),
        ("keep-0", {"keep_last_n": 0}, set(), {"one-0", "two-0"}),
        ("keep-1", {"keep_last_n": 1}, {"two-0"}, {"one-0"}),
        ("keep-empty", {"keep_unit_ids": []}, set(), {"one-0", "two-0"}),
        ("keep-explicit", {"keep_unit_ids": [one.unit_id]}, {"one-0"}, {"two-0"}),
    ):
        folded = _fold(tmp_path / label, monkeypatch, SimpleNamespace(active_context_mode="low"), view, label, **kwargs)
        assert owner_cite in folded, label
        assert kept_calls <= _calls(folded) and not (gone_calls & _calls(folded)), label
        if label == "keep-explicit":  # explicit non-empty keep_unit_ids bypasses start standing_rows
            assert not any(r in folded for r in others), label


@pytest.mark.parametrize("work_reply", [True, False], ids=["work_reply", "tell_task"])
def test_a_relayed_reply_brings_its_row_once_beside_a_quote_naming_it_without_its_words(tmp_path, monkeypatch, work_reply):
    """work_reply and tell_task relays (``owner_relay.inject_relay``): the row the quoted Reply answers rides once in
    its own row before the quote, which names it without repeating its words; a second relayed Reply to it adds no
    row of it; folds keep it; the Safety check reads the same evidence without it. A row past the cap names its read
    in the room the Reply was written in, not the receiver's."""
    from ouroboros.owner_relay import inject_relay, owner_quote, relay_envelope
    from ouroboros.safety_evidence import checked_call_evidence

    reference = _proposal(tmp_path, LONG_NOTE)
    owner_row = {"chat_id": 1, "direction": "in", "ts": "2026-11-04T09:13:00Z", "text": "Print exactly that note.",
                 "client_message_id": "relay-approve-1", "reply_to": reference}

    def relayed(row, relay_id):
        quote = owner_quote(tmp_path, row)
        return {"kind": "relay_entry", "text": "My human answered the note.", "owner_rows": [quote["owner_row"]],
                "source_task_id": "teller", "relay": relay_envelope(relay_id, [quote], chat_id=1),
                "relay_canonical_root": str(tmp_path), **({"work_reply": True} if work_reply else {})}

    receiver = SimpleNamespace(task_id="receiver-work", drive_root=tmp_path, budget_drive_root=tmp_path, current_chat_id=7,
                               task_metadata={}, pending_events=[], event_queue=None, drive_logs=lambda: tmp_path / "logs")
    _active(tmp_path)
    messages = [*_source()[:2], *_turn("one", "read_file"), *_turn("two", "read_file")]
    inject_relay(receiver, relayed(owner_row, "r-note"), messages)
    [cite] = _citations(messages)
    words = next(row for row in messages if row.get(HOST_CONTEXT_KIND_KEY) == OWNER_WORDS_KIND)
    assert messages.index(cite) < messages.index(words) and cite[OWNER_REPLY_CITATION_KEY] is True
    assert cite["content"] == f"[Reply source from Ouroboros at {reference['address']}]\n{LONG_NOTE}"
    assert "its words stand in its Reply source row above" in words["content"] and LONG_NOTE not in words["content"]
    inject_relay(receiver, relayed({**owner_row, "client_message_id": "relay-approve-2", "text": "Tell the guides."},
                                   "r-note-2"), messages)
    assert _citations(messages) == [cite]
    without = [row for row in messages if row is not cite]
    assert checked_call_evidence(receiver, messages, None, tool_name="send_message") == checked_call_evidence(
        receiver, without, None, tool_name="send_message")
    one, _two = _tool_units(messages)
    for label, kwargs in (("rf-n", {"fold_last_n": 2}), ("rf-k0", {"keep_last_n": 0}),
                          ("rf-empty", {"keep_unit_ids": []}), ("rf-exp", {"keep_unit_ids": [one.unit_id]})):
        folded = _fold(tmp_path / label, monkeypatch, SimpleNamespace(active_context_mode="low"), messages, label, **kwargs)
        assert cite in folded and "two-0" not in _calls(folded), label
    large = _proposal(tmp_path, LARGE, "proposal-large")
    inject_relay(receiver, relayed({**owner_row, "client_message_id": "relay-large", "reply_to": large}, "r-large"),
                 messages)
    large_cite = _citations(messages)[-1]
    assert len(large_cite["content"]) < 6_500 and f"{LARGE[:2048]}\n[…]\n{LARGE[-4096:]}" in large_cite["content"]
    assert (f"30720 chars, its middle 24576 omitted here, whole: memory_read(room_id='1', rows=true, "
            f"from='{large['address']}', to='{large['address']}')]") in large_cite["content"]
    assert LARGE[2048:-4096] in _read_whole(receiver, ("1", large["address"]))


def test_an_addressed_carriage_to_a_running_child_brings_the_row_once_and_a_passive_one_none(tmp_path, monkeypatch):
    """A running child receiving my human's Reply the host carried to it (carry:<address>) gets the row it answers once
    before the words, on fresh injection and on promotion from passive context, never again on a repeat or a second
    Reply to it; passive carriage, and a context without my human's corpus, get none. The Safety check reads the
    whole target from the held quote and the same evidence without the row."""
    from ouroboros import owner_held_state
    from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message
    from ouroboros.owner_relay import inject_relay, owner_quote, relay_envelope
    from ouroboros.safety_evidence import checked_call_evidence
    from ouroboros.tools import control
    from tests._helper_owner_words_shared import _api_row, _child, _drain, _root, _schedule, _settings

    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row()))
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")
    reference = _proposal(tmp_path, LONG_NOTE)
    root = _root(tmp_path)
    _ev, _st, payload = _schedule(root)
    child = _child(tmp_path, payload)
    before_directives = copy.deepcopy(child._owner_directives)
    owner_row = {"chat_id": 1, "direction": "in", "ts": "2026-11-04T09:13:00+00:00",
                 "text": "Print exactly that note.", "client_message_id": "carry-approve-1", "reply_to": reference}
    dialogue_store.append(tmp_path, "chat", owner_row)
    address = _addr(owner_row)
    write_owner_message(tmp_path, owner_row["text"], "root", msg_id="mail-carry-approve-1",
                        client_message_id=owner_row["client_message_id"], reply_reference=reference)
    _drain(root)
    carried_mail = drain_owner_entries(child.drive_root, child.task_id, include_acknowledged=True)
    assert [e["msg_id"] for e in carried_mail] == [f"relay:carry:{address}:{child.task_id}"]
    child_messages = [{"role": "user", "content": payload["text"]}]
    _drain(child, child_messages)
    assert child._owner_directives == before_directives  # a carried row never enters the child's own corpus
    [cite] = _citations(child_messages)
    words = next(i for i, m in enumerate(child_messages) if m.get(HOST_CONTEXT_KIND_KEY) == OWNER_WORDS_KIND)
    assert child_messages.index(cite) < words and cite[OWNER_REPLY_CITATION_KEY] is True
    assert cite["content"] == f"[Reply source from Ouroboros at {reference['address']}]\n{LONG_NOTE}"
    safety = checked_call_evidence(child, child_messages, None, tool_name="send_message")
    assert any((row.get("reply_to") or {}).get("text") == LONG_NOTE for row in safety[0])
    assert checked_call_evidence(child, [m for m in child_messages if m is not cite], None,
                                 tool_name="send_message") == safety

    def carriage(ctx, quote, mode, fact, ts="2026-11-04T09:14:00+00:00"):
        source = quote["source"]["address"]
        return {"kind": "relay_entry", "msg_id": f"relay:{mode}:{source}:{ctx.task_id}", "ts": ts, "text": "",
                "source_task_id": "root", "relay": relay_envelope(f"{mode}:{source}", [quote], chat_id=1),
                "owner_rows": [quote["owner_row"]], "relay_canonical_root": str(tmp_path), "host_carried": fact}

    before = len(child_messages)
    inject_relay(child, carried_mail[0], child_messages)
    second = owner_quote(tmp_path, {**owner_row, "client_message_id": "carry-approve-2", "text": "Tell the guides."})
    inject_relay(child, carriage(child, second, "carry", {"went_to": ""}), child_messages)
    assert _citations(child_messages) == [cite] and len(child_messages) > before
    _ev2, _st2, payload2 = _schedule(root, objective="Passive observer")
    passive = _child(tmp_path, payload2)
    passive_messages = [{"role": "user", "content": payload2["text"]}]
    for tag, fact in (("went", {"went_to": "other-work"}), ("ctx-only", {"went_to": "", "context_only": True}),
                      ("src-room", {"went_to": "", "handled_by_source_room": True})):
        quote = owner_quote(tmp_path, {**owner_row, "client_message_id": f"passive-{tag}"})
        inject_relay(passive, carriage(passive, quote, "carry-context", fact), passive_messages)
    assert _citations(passive_messages) == []
    # Promotion from passive context in a restored transcript: the row once, before the Host fact that names it.
    quote = owner_quote(tmp_path, owner_row, address=address)
    promoted = [{"role": "user", "content": payload2["text"]}]
    inject_relay(passive, carriage(passive, quote, "carry-context", {"went_to": "other-work"}), promoted)
    assert _citations(promoted) == []
    passive._restore_accepted_owner_mail = True
    passive._restored_owner_inputs = owner_held_state.input_standings(promoted)
    addressed = carriage(passive, quote, "carry", {"went_to": ""}, ts="2026-11-04T09:15:00+00:00")
    inject_relay(passive, addressed, promoted)
    [promo] = _citations(promoted)
    notice = next(i for i, m in enumerate(promoted) if "was addressed to this work" in str(m.get("content") or ""))
    assert promoted.index(promo) < notice and promo["content"] == cite["content"] and promo[OWNER_REPLY_CITATION_KEY]
    passive._restore_accepted_owner_mail, passive._restored_owner_inputs = False, None
    inject_relay(passive, addressed, promoted)
    assert _citations(promoted) == [promo]
    bare, bare_messages = SimpleNamespace(task_id="bare", drive_root=tmp_path, budget_drive_root=tmp_path,
                                          task_metadata={}), []
    inject_relay(bare, addressed, bare_messages)
    assert _citations(bare_messages) == []


def test_a_passage_source_is_bounded_like_a_row_and_an_agent_notes_source_becomes_my_humans_when_they_cite_it(
        tmp_path, monkeypatch):
    """A passage's full source shares the row's bound (8,192 whole, else 2,048 + 4,096, its size and the read that
    returns it) and stands through a fold beside its selection. An agent note's rows are marked not my human's; my
    human's later selection of the same source marks that one source theirs, with no second copy."""
    exact = "E" * 8_180 + "EXACT_END!!!"
    rows = []
    append_reply_source(rows, OWNER, {"address": ADDRESS, "author": "Ouroboros", "text": exact,
                                      "excerpt": {"text": "EXACT_END!!!", "start_utf16": 8_180}}, owner=True)
    assert rows[0]["content"] == f"[Full source from Ouroboros at {ADDRESS}]\n{exact}"
    assert rows[0][OWNER_REPLY_CITATION_KEY] is True and rows[1][OWNER_REPLY_CITATION_KEY] is True
    view, reader = [*_source()[:2], *_turn("one", "read_file")], _reader(tmp_path / "store")
    large = _proposal(reader.drive_root, LARGE, "proposal-large")["address"]
    append_reply_source(view, reader, {"address": large, "author": "Ouroboros", "text": LARGE, "excerpt": {
        "text": "HHHH", "start_utf16": 0}, "attachments": [{"name": "spec.pdf", "mime": "application/pdf", "size": 99}]},
                        owner=True)
    full, selection = _citations(view)
    head, rest = full["content"].split("\n", 1)
    assert head == (f"[Full source from Ouroboros at {large}; 30720 chars, its middle 24576 omitted here, whole: "
                    f"memory_read(room_id='1', rows=true, from='{large}', to='{large}')]")
    assert rest.startswith(f"{LARGE[:2048]}\n[…]\n{LARGE[-4096:]}\n") and "spec.pdf" in rest and len(full["content"]) < 6_500
    assert LARGE[2048:-4096] in _read_whole(reader, ("1", large))
    folded = _fold(tmp_path, monkeypatch, SimpleNamespace(active_context_mode="low"), view, "f-large", keep_unit_ids=[])
    assert full in folded and selection in folded and "one-0" not in _calls(folded)
    target = {"address": ADDRESS, "author": "Gallery coordinator", "text": LARGE,
              "excerpt": {"text": "HHHH", "start_utf16": 0}}
    upgraded = [*_source()[:2], *_turn("one", "read_file")]
    append_reply_source(upgraded, SimpleNamespace(), target)  # an agent note's: its own context, a fold may take it
    assert [row[OWNER_REPLY_CITATION_KEY] for row in _citations(upgraded)] == [False, False]
    append_reply_source(upgraded, OWNER, {**target, "excerpt": {"text": "TTTT", "start_utf16": 30_716}}, owner=True)
    assert [row[OWNER_REPLY_CITATION_KEY] for row in _citations(upgraded)] == [True, False, True]
    assert len([row for row in _citations(upgraded) if REPLY_SOURCE_SHA_KEY not in row]) == 1


def test_selections_an_earlier_version_saved_unmarked_still_stand_and_an_agent_notes_rows_fold(tmp_path, monkeypatch):
    """A selection an earlier version saved names its source but not whose Reply it served: it and that source stand
    through folds as they did. An agent note's rows are marked not my human's, and a fold takes them."""
    target = {"address": ADDRESS, "author": "Ouroboros", "text": NOTE,
              "excerpt": {"text": "East Gallery", "start_utf16": NOTE.index("East Gallery")}}
    legacy, agent = [*_source()[:2], *_turn("one", "read_file")], [*_source()[:2], *_turn("one", "read_file")]
    append_reply_source(legacy, OWNER, target, owner=True)
    legacy[4:6] = [{key: value for key, value in row.items() if key != OWNER_REPLY_CITATION_KEY} for row in legacy[4:6]]
    append_reply_source(agent, SimpleNamespace(), target)
    for view in (legacy, agent):
        view.extend(_turn("two", "read_file"))
    assert owner_context_rows(legacy) == {4, 5} and not owner_context_rows(agent)
    kept = _fold(tmp_path / "legacy", monkeypatch, SimpleNamespace(active_context_mode="low"), legacy, "f-l",
                 keep_unit_ids=[])
    assert legacy[4] in kept and legacy[5] in kept and "two-0" not in _calls(kept)
    gone = _fold(tmp_path / "agent", monkeypatch, SimpleNamespace(active_context_mode="low"), agent, "f-a",
                 keep_unit_ids=[])
    assert not any(row in gone for row in _citations(agent))


def test_a_reply_to_a_project_notice_brings_the_answer_my_human_saw_under_ouroboros(tmp_path):
    """My human sees a Project lifecycle notice as its authored answer (``chat_references.project_answer_text``): a
    Reply to it brings that answer, from Ouroboros; the target keeps the stored notice the checks read."""
    from ouroboros.chat_references import reply_target

    answer = "The East Gallery tour stays on Thursday; the printed programme is updated."
    notice = dialogue_store.append(tmp_path, "chat", {
        "ts": "2026-11-04T09:05:00+00:00", "direction": "system", "chat_id": 1, "type": "project_completion_summary",
        "text": "Project completed", "completion_answer": answer}).row
    target = reply_target(tmp_path, {"address": _addr(notice)})
    assert target["text"] == "Project completed"
    messages = []
    append_reply_source(messages, OWNER, target, tmp_path, owner=True)
    assert messages == [bound_host_row(REPLY_CITATION_KIND, f"[Reply source from Ouroboros at {_addr(notice)}]\n{answer}",
                                       extra={OWNER_REPLY_CITATION_KEY: True})]


@pytest.mark.parametrize("case", ["reads", "other-room", "disabled", "session", "elsewhere", "refused", "not-imported"])
def test_a_long_source_leaves_its_middle_out_only_where_this_model_reads_it_back_else_rides_whole(
        tmp_path, monkeypatch, case):
    """``source_reader``: a row past the cap leaves its middle out only where ``memory_read`` is this model's call and,
    from its own store, returns that row's words (in the room the Reply was written in, else the room its address
    names). A contract withholding the call, an external agent session, a store without the row, or a chronicle not
    active, where that read refuses though the room's table holds the row (its one-time import refused, or not run:
    bringing a source never runs it): the row whole."""
    from ouroboros import chronicle_import
    from ouroboros.chat_chain import iter_room_rows
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.tools.chronicle import _memory_read

    address = _proposal(tmp_path, LARGE, "proposal-large")["address"]
    if case == "refused":
        monkeypatch.setattr(chronicle_import, "_import", lambda store: {
            "kind": "import_refused", "reason": "invalid", "detail": "a synthetic refusal"})
    reader = _reader(tmp_path / "elsewhere" if case == "elsewhere" else tmp_path, 9 if case == "other-room" else 1,
                     active=case not in {"refused", "not-imported"})
    if case == "disabled":
        reader.task_contract = {"disabled_tools": ["memory_read"]}
    elif case == "session":
        reader._configured_subagent_route_kind = "agent_session"
    target, messages = {"address": address, "author": "Ouroboros", "text": LARGE}, []
    append_reply_source(messages, reader, target, owner=True)
    [row] = _citations(messages)
    if case in {"reads", "other-room"}:
        assert source_reader(reader, target, reader.current_chat_id) == ("1", address) and len(row["content"]) < 6_500
        assert LARGE[2048:-4096] in _read_whole(reader, ("1", address))
    else:
        assert source_reader(reader, target, reader.current_chat_id) is None
        assert row["content"] == f"[Reply source from Ouroboros at {address}]\n{LARGE}"
    if case in {"refused", "not-imported"}:
        assert not ChronicleStore(tmp_path).log_path.exists()  # nothing was imported to bring the source
        assert [format_address(found) for found, _, _ in iter_room_rows(tmp_path, "1", from_addr=address,
                                                                        to_addr=address)] == [address]
    if case == "refused":
        refused = json.loads(_memory_read(reader, room_id="1", rows=True, **{"from": address, "to": address}))
        assert refused["reason"] == "memory_not_activated" and "import_refused" in refused["detail"]


@pytest.mark.parametrize("linked", [True, False], ids=["answer-row", "copy-only"])
def test_a_long_project_answer_names_the_read_of_its_answer_row_else_rides_whole(tmp_path, linked):
    """My human sees a Project completion as its answer, while the read of the notice itself returns its stored notice:
    past the cap its source names the read of the answer row its copy keeps (``project_row_address``), which returns
    the omitted middle; a copy naming no such row rides whole."""
    from ouroboros.chat_references import reply_target
    from ouroboros.projects_registry import create_project

    chat_id = str(create_project(tmp_path, "answer-room")["chat_id"])
    answer = _addr(dialogue_store.append(tmp_path, "chat", {
        "ts": "2026-11-04T09:04:00+00:00", "direction": "out", "chat_id": int(chat_id), "text": LARGE,
        "client_message_id": "project-answer"}).row)
    notice = _addr(dialogue_store.append(tmp_path, "chat", {
        "ts": "2026-11-04T09:05:00+00:00", "direction": "system", "chat_id": 1, "type": "project_completion_summary",
        "text": "Project completed", "completion_answer": LARGE,
        **({"project_row_address": answer} if linked else {})}).row)
    reader, messages = _reader(tmp_path), []
    append_reply_source(messages, reader, reply_target(tmp_path, {"address": notice}), tmp_path, owner=True)
    [row] = _citations(messages)
    assert LARGE[2048:-4096] not in _read_whole(reader, ("1", notice))
    if linked:
        assert row["content"].split("\n", 1)[0] == (
            f"[Reply source from Ouroboros at {notice}; 30720 chars, its middle 24576 omitted here, whole: "
            f"memory_read(room_id='{chat_id}', rows=true, from='{answer}', to='{answer}')]")
        assert LARGE[2048:-4096] in _read_whole(reader, (chat_id, answer))
    else:
        assert row["content"] == f"[Reply source from Ouroboros at {notice}]\n{LARGE}"


def _relay_entry(root, tag, n, reference, fact=None):
    """My human's row ``Words n.`` replying to ``reference``, relayed by a teller (``owner_relay.inject_relay``): as a
    work reply, or carried by the host under ``fact`` (``went_to``: this work when empty, else context)."""
    from ouroboros.owner_relay import owner_quote, relay_envelope

    row = {"chat_id": 1, "direction": "in", "ts": f"2026-11-04T09:1{n}:00+00:00", "text": f"Words {n}.",
           "client_message_id": f"relay-{n}", "reply_to": reference}
    quote = owner_quote(root, row)
    return {"kind": "relay_entry", "msg_id": f"relay:{tag}", "ts": row["ts"], "text": "My human answered.",
            "owner_rows": [quote["owner_row"]], "source_task_id": "teller", "relay_canonical_root": str(root),
            "relay": relay_envelope(f"r-{tag}", [quote], chat_id=1),
            **({"host_carried": fact} if fact else {"work_reply": True})}


def _relayed_twice(tmp_path):
    """A work that heard my human's relayed Replies to A (6,000 characters), then B: ``(receiver, messages, A's
    source row)``."""
    from ouroboros.owner_relay import inject_relay

    a, b = _proposal(tmp_path, "A" * 6_000, "note-a"), _proposal(tmp_path, "B" * 8_000, "note-b")
    receiver = _reader(tmp_path)
    messages = [{"role": "system", "content": "Identity"}, {"role": "user", "content": "Assignment."}]
    for n, reference in enumerate((a, b)):
        inject_relay(receiver, _relay_entry(tmp_path, f"r{n}", n, reference), messages)
        messages.append({"role": "assistant", "content": f"Answer {n}."})
    return receiver, messages, _citations(messages)[0], a


def _promote(tmp_path, receiver, messages, a):
    """My human's row replying to A carried here as context, then addressed to this work (``inject_carried``'s
    promotion, read back from a restored transcript): the row that holds its words, and the transcript before."""
    from ouroboros import owner_held_state
    from ouroboros.owner_relay import inject_relay

    inject_relay(receiver, _relay_entry(tmp_path, "context", 2, a, {"went_to": "other-work"}), messages)
    words, before = messages[-1], copy.deepcopy(messages)
    assert words.get(HOST_CONTEXT_KIND_KEY) == OWNER_WORDS_KIND and REPLY_SOURCE_SHA_KEY not in words
    receiver._restore_accepted_owner_mail = True
    receiver._restored_owner_inputs = owner_held_state.input_standings(messages)
    inject_relay(receiver, _relay_entry(tmp_path, "addressed", 2, a, {"went_to": ""}), messages)
    assert "was addressed to this work" in messages[-1]["content"]
    return words, before


def _cut_keeps(tmp_path, messages, source, label):
    """``(rows, kept)`` of a physical cut that must spend about half of ``source`` (``physical_window_cut``)."""
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.context_renewal import physical_window_cut

    usable = estimate_context_prompt_tokens(messages) - estimate_context_prompt_tokens([source]) // 2
    kept, receipt = physical_window_cut(messages, drive_root=tmp_path, task_id=f"cut-{label}",
                                       measure=estimate_context_prompt_tokens, usable=usable)
    assert receipt, label
    return kept


@pytest.mark.parametrize("mode", ["relays", "carried", "promotion"])
def test_a_relayed_or_promoted_reply_names_the_source_row_it_reuses_so_a_physical_cut_keeps_it(tmp_path, mode):
    """Relayed Replies to A, B, then A again (``owner_relay.inject_relay``), the last one carried to this work
    addressed to it, or carried as context, then addressed to it (``inject_carried``'s promotion): the newest words, or
    its Host fact, reuse A's source row delivered turns ago and name it as a direct Reply's reference does
    (``REPLY_SOURCE_SHA_KEY``, row-only, never sent), so a physical cut keeps that row while they stand; unnamed, the
    cut would take it first."""
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.owner_relay import inject_relay

    receiver, messages, source, a = _relayed_twice(tmp_path)
    if mode == "relays":
        inject_relay(receiver, _relay_entry(tmp_path, "again", 2, a), messages)
    elif mode == "carried":
        inject_relay(receiver, _relay_entry(tmp_path, "carried", 2, a, {"went_to": ""}), messages)
    else:
        _promote(tmp_path, receiver, messages, a)
    assert len(_citations(messages)) == 2 and source["content"].endswith("A" * 6_000)
    at = max(i for i, row in enumerate(messages) if row.get(REPLY_SOURCE_SHA_KEY) == source[HOST_TEXT_SHA_KEY])
    assert at >= len(messages) - 2 and REPLY_SOURCE_SHA_KEY not in project_wire_messages([messages[at]])[0]
    for named in (True, False):
        rows = copy.deepcopy(messages)
        if not named:
            del rows[at][REPLY_SOURCE_SHA_KEY]
        kept = _cut_keeps(tmp_path, rows, source, f"{mode}-{named}")
        assert (source in kept) is named and rows[at] in kept, named


@pytest.mark.parametrize("cut", ["physical", "fold"])
def test_a_promoted_reply_keeps_its_source_after_the_next_tool_turn_beside_the_words_it_names(tmp_path, monkeypatch, cut):
    """A promotion's Host fact names A's source and, in its stamp, the row digest of the words it addressed here. The
    next tool turn takes that fact out of the newest exchange, yet those words stand: a physical cut protects them as
    the newest owner turn, so it keeps the source the fact names for them; a fold of the turn keeps it too. No row
    delivered before the fact changes. Unnamed, the cut takes that source first."""
    from ouroboros.context_budget import OWNER_INPUT_STAMP_KEY

    receiver, messages, source, a = _relayed_twice(tmp_path)
    words, before = _promote(tmp_path, receiver, messages, a)
    fact, at = messages[-1], len(before) - 1
    assert messages[:len(before)] == before and messages[at] is words  # what was sent stays as it was
    assert fact[REPLY_SOURCE_SHA_KEY] == source[HOST_TEXT_SHA_KEY] and fact[OWNER_INPUT_STAMP_KEY] == [
        words[OWNER_INPUT_STAMP_KEY][0], True]
    messages += _turn("next", "read_file")
    if cut == "fold":
        folded = _fold(tmp_path / "fold", monkeypatch, SimpleNamespace(active_context_mode="low"), messages, "f-next",
                       fold_last_n=1)
        assert "next-0" not in _calls(folded) and source in folded and words in folded
        return
    for named in (True, False):
        rows = copy.deepcopy(messages)
        if not named:
            del rows[messages.index(fact)][REPLY_SOURCE_SHA_KEY]
        kept = _cut_keeps(tmp_path, rows, source, f"next-{named}")
        assert (source in kept) is named and rows[at] in kept, named


@pytest.mark.parametrize("proven", [True, False], ids=["in-system-slot", "not-proven-there"])
def test_a_reply_in_a_helpers_starting_words_keeps_its_source_and_binding_while_those_words_stand(
        tmp_path, monkeypatch, proven):
    """My human's Reply to A stood in a helper's starting words as background (its system slot, as its pin proves) and
    now reaches it addressed (``owner_relay.inject_carried``): A's source rides in, then the Host fact binding it to
    those words. The next tool turn ages that fact, yet the words stand in the system slot, which no cut takes: the
    physical cut after a size refusal, told so by the reader that proves them there (``renew_after_refusal`` reads
    ``context_input_selection.helper_owner_rows_in_system``), keeps the fact and the source and spends a newer row.
    Where that reader proves nothing, the source is still the oldest of the last rows to leave. Kept rows stay as sent."""
    from ouroboros import context_input_selection
    from ouroboros.context_budget import OWNER_INPUT_STAMP_KEY
    from ouroboros.context_fit import estimate_context_prompt_tokens
    from ouroboros.context_renewal import renew_after_refusal
    from ouroboros.owner_relay import inject_relay, owner_row_identity

    a = _proposal(tmp_path, "A" * 6_000, "note-a")
    entry = _relay_entry(tmp_path, "addressed", 2, a, {"went_to": ""})
    digest = owner_row_identity(entry["owner_rows"][0])["row_sha256"]
    helper = _reader(tmp_path)
    helper.task_metadata = {"delegation_role": "subagent"}
    helper._historical_author_inputs = {"version": 1, "task_id": helper.task_id, "anchors": [
        {"position": "first", "status": "captured", "physical_source_status": "observed_projection",
         "source_ref": "context_checkpoints/historical-author-input", "helper_owner_rows": {digest: "context"}}]}
    messages = [{"role": "system", "content": "Identity. My human's words in this room: Words 2."},
                {"role": "user", "content": "Assignment."}]
    inject_relay(helper, entry, messages)
    [source], fact = _citations(messages), messages[-1]
    assert fact["content"].endswith("in your starting words was addressed to this work]")
    assert fact[REPLY_SOURCE_SHA_KEY] == source[HOST_TEXT_SHA_KEY] and fact[OWNER_INPUT_STAMP_KEY] == [digest, True]
    later = {"role": "user", "content": "[Host notice]\n" + "L" * 8_000}  # newer, among the last rows to leave too
    messages += [{"role": "assistant", "content": "Answer."}, later, *_turn("next", "read_file")]
    sent = copy.deepcopy(messages)
    shown = [sent[messages.index(row)] for row in (source, fact, later)]
    monkeypatch.setattr(context_input_selection, "helper_owner_rows_in_system",
                        lambda ctx, rows, *_a: {digest: "context"} if proven and ctx is helper else {})
    capacity = estimate_context_prompt_tokens(messages) - estimate_context_prompt_tokens([source]) // 2 + 1_000
    limit = SimpleNamespace(messages=messages, drive_root=tmp_path, drive_logs=tmp_path / "logs", task_id="helper-cut",
                            round_idx=3, event_queue=None, tool_schemas=[], accumulated_usage={
                                "_context_refusal_round": 3, "_context_capacity_total_tokens": capacity,
                                "_context_response_reserve_tokens": 1_000})
    assert renew_after_refusal(limit, SimpleNamespace(_ctx=helper))
    [record] = [row for row in messages if "window's physical cut" in str(row.get("content"))]
    kept = [{key: value for key, value in row.items() if key != "cache_control"} for row in messages if row is not record]
    assert kept == [row for row in sent if row in kept]  # in order and as sent: publication only seals cache marks
    assert [row in kept for row in shown] == [proven, True, not proven]  # A's source, its Host fact, the newer row


def test_tight_nano_first_request_still_fits_with_an_8kb_opening_reply_row(tmp_path, monkeypatch):
    """The opening's row is appended after _initialize_owner_directives (outside ContextFitPlan's build estimate,
    keeping the Safety evidence) and stays bounded, fitting a deliberately tight Nano window on round 1 beside the
    round's context facts."""
    from ouroboros import context, context_fit, loop, loop_messages
    from ouroboros.context_measurement import measure_main_fit
    from ouroboros.memory import Memory
    from ouroboros.safety_evidence import checked_call_evidence
    from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    (tmp_path / "memory").mkdir(parents=True, exist_ok=True)
    (tmp_path / "memory" / "identity.md").write_text("I am Ouroboros.\n", encoding="utf-8")
    (tmp_path / "memory" / "scratchpad.md").write_text("Active notes.\n", encoding="utf-8")
    (tmp_path / "memory" / "WORLD.md").write_text("# World\nLocal workstation.\n", encoding="utf-8")
    repo_dir = context.pathlib.Path(context.__file__).resolve().parent.parent
    monkeypatch.setattr(context, "get_git_info", lambda *_a, **_kw: ("ouroboros", "0" * 40))
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)

    note_8k = ("A" * 8_180) + "APPROVED_END"
    env = SimpleNamespace(repo_dir=repo_dir, drive_root=tmp_path,
                          repo_path=lambda p: repo_dir / p, drive_path=lambda p: tmp_path / p)
    reg = ToolRegistry(repo_dir=repo_dir, drive_root=tmp_path)
    ctx = ToolContext(repo_dir=repo_dir, drive_root=tmp_path, task_id="nano-reply-task")
    reg.set_context(ctx)
    memory = Memory(drive_root=tmp_path, repo_dir=repo_dir)
    task_meta = {"origin_message_ref": {"chat_id": 1, "client_message_id": "nano-approve"},
                 "origin_message_text": ANSWER, "reply_reference": _proposal(tmp_path, note_8k)}
    ctx.task_metadata = dict(task_meta)
    task = {"id": "nano-reply-task", "type": "task", "text": ANSWER, "chat_id": 1,
            "created_at": "2026-11-04T09:15:00Z", "metadata": task_meta}
    tight_window = 65_536  # total tokens, with an 8,192 reply reserve

    def route_resolver(*_a, **_kw):
        return ({"model": "local/nano-model", "provider": "openrouter"},
                SimpleNamespace(route_fp="tight-nano-route", status="asserted", stale=False,
                                window_tokens=tight_window, response_limit={"max_output_tokens": 8_192}))
    snapshot = task_settings_snapshot(
        {"OUROBOROS_RUNTIME_MODE": "light", "OUROBOROS_CONTEXT_MODE": "nano",
         "OUROBOROS_SUBAGENTS": {"enabled": True, "items": []}}, {})
    with task_settings_scope(snapshot):
        schemas = initial_tool_schemas(reg, context_mode="nano")
        messages, _cap = context.build_llm_messages(
            env=env, memory=memory, task=task, ctx=ctx, tool_schemas=schemas,
            tool_registry=reg, route_resolver=route_resolver)
        plan = ctx.context_fit_plan
        assert plan.initial_mode == "nano"
        target = loop_messages._initialize_owner_directives(ctx, messages)
        before_safety = checked_call_evidence(ctx, messages, None, tool_name="send_message")
        append_opening_reply(messages, ctx, target)
        [cite] = _citations(messages)
        assert cite["content"].endswith("]\n" + note_8k) and cite[OWNER_REPLY_CITATION_KEY] is True
        assert checked_call_evidence(ctx, messages, None, tool_name="send_message") == before_safety
        disp = measure_main_fit(plan, messages, schemas, profile="owner_nano",
                                rendered_mode="nano", round_id="nano-reply:round:1")
        facts_ctx = SimpleNamespace(
            round_idx=1, active_context_mode="nano", active_model="local/nano-model",
            active_effort="medium", messages=messages, context_fit_plan=plan,
            tools=reg, tool_schemas=schemas, accumulated_usage={})
        loop._remember_main_fit(facts_ctx, disp)
        facts_line = loop_messages.context_facts_line(
            facts_ctx, money={"wallet": None, "tree": None, "cost_ceiling": None},
            measured=True, focus_fact="", subagents_fact=loop_messages.subagents_fact_line(), now=1_767_225_600.0)
        final_disp = measure_main_fit(plan, [*messages, {"role": "user", "content": facts_line}], schemas,
                                      profile="owner_nano", rendered_mode="nano", round_id="nano-reply:round:1")
        assert final_disp.predicted_capacity_miss is False
        assert final_disp.measurement.estimated_input_tokens + final_disp.measurement.response_reserve_tokens <= tight_window


def test_a_restored_continuation_keeps_its_reply_rows_once_and_names_a_row_again_by_reference(tmp_path, monkeypatch):
    """Saving and restoring continuation state and re-entering the loop never brings a second copy of the opening's
    or a mid-task Reply's row: the opening is left as it stands, a later direct Reply to the mid-task row is named by
    a reference, a relayed one by its quote. All stay my human's and stand through a fold after the restore."""
    from ouroboros import owner_wait
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.loop_round_limits import _append_direct_input
    from ouroboros.owner_relay import inject_relay, owner_quote, relay_envelope

    ctx = _door(tmp_path)
    mid_ref = _proposal(tmp_path, "A second, longer programme note " + ("Z" * 240))
    messages = [*_opening(ctx), *_turn("one", "read_file")]
    _append_direct_input(messages, ctx, tmp_path, ctx.task_id, {"text": "Also print the second note.",
                                                               "client_message_id": "mid-1", "reply_reference": mid_ref})
    assert len(_citations(messages)) == 2
    saved = owner_wait.continuation_state(ctx, messages, {"reasoning_notes": [], "tool_calls": []}, {}, 1, [], set())
    fresh = _door(tmp_path)
    fresh.task_id = ctx.task_id
    reentered = _opening(fresh)
    owner_wait.restore_continuation_state(SimpleNamespace(_ctx=fresh), saved, reentered, {}, {}, set())
    assert _citations(reentered) == _citations(messages)
    append_opening_reply(reentered, fresh, _initialize_owner_directives(fresh, reentered))
    _append_direct_input(reentered, fresh, tmp_path, fresh.task_id, {"text": "A reminder about the second note.",
                                                                    "client_message_id": "mid-2", "reply_reference": mid_ref})
    quote = owner_quote(tmp_path, {"chat_id": 1, "direction": "in", "ts": "2026-11-04T09:16:00Z", "text": "Relayed.",
                                   "client_message_id": "mid-3", "reply_to": mid_ref})
    inject_relay(fresh, {"kind": "relay_entry", "text": "Relay note.", "owner_rows": [quote["owner_row"]],
                         "source_task_id": "teller", "relay": relay_envelope("r-cont", [quote], chat_id=1),
                         "relay_canonical_root": str(tmp_path), "work_reply": True}, reentered)
    cites = _citations(reentered)
    assert len(cites) == 3 and cites[2][REPLY_SOURCE_SHA_KEY] == cites[1][HOST_TEXT_SHA_KEY]
    assert all(c[OWNER_REPLY_CITATION_KEY] is True for c in cites)
    reentered.extend(_turn("two", "read_file"))
    folded = _fold(tmp_path / "cont", monkeypatch, SimpleNamespace(active_context_mode="low"),
                   reentered, "f-cont", keep_unit_ids=[])
    assert all(c in folded for c in cites) and "two-0" not in _calls(folded)


def test_a_continuation_saved_before_its_openings_row_rode_in_it_gains_that_row_on_resume(tmp_path, monkeypatch):
    """A working checkpoint an earlier version saved holds the opening words without the row their Reply answers:
    the resume brings it once (``loop._resume_continuation``); a transcript that holds it is left as it was."""
    from ouroboros import loop, working_checkpoint
    from ouroboros.loop_messages import _initialize_owner_directives

    ctx = _door(tmp_path)
    _initialize_owner_directives(ctx, [{"role": "user", "content": ANSWER}])

    def restore(_tools, state, messages, _trace, _usage, _seen):
        messages[:] = copy.deepcopy(state["messages"])
        return "model", "medium", False, "low", 3, None, False

    monkeypatch.setattr(working_checkpoint, "resume_from_working", restore)
    monkeypatch.setattr(loop, "_resolve_task_cost_ceiling", lambda *_a, **_k: None)

    def resumed(saved):
        messages = []
        loop._resume_continuation(SimpleNamespace(_ctx=ctx), (None, None, {
            "working": {"boundary": "post_batch"}, "messages": saved}), messages, {}, {}, set(),
            ("model", "medium", False, "low", 1, None), None, None)
        return messages

    legacy = [{"role": "system", "content": "Identity"}, {"role": "user", "content": ANSWER},
              {"role": "assistant", "content": "Checking the programme."}]
    current = resumed(legacy)
    address = ctx.task_metadata["reply_reference"]["address"]
    assert current[:3] == legacy and [row["content"] for row in current[3:]] == [
        f"[Reply source from Ouroboros at {address}]\n{NOTE}"]
    assert resumed(current) == current


@pytest.mark.parametrize("start", ["read", "unread"])
def test_a_resume_that_cannot_read_the_openings_row_brings_only_the_target_its_opening_saved_for_it(
        tmp_path, monkeypatch, start):
    """While the store cannot answer the resume's read of the opening's Reply target (it is importing its history),
    the opening's own entry still holds the target read at the start (``read``): that row is brought from there. A
    start that could not read it either saved no words (``unread``): nothing is brought, never the words of another
    row another entry saved (here a later mail replying to a neighbouring row)."""
    from ouroboros import chat_chain, loop, working_checkpoint
    from ouroboros.chat_references import reply_target
    from ouroboros.loop_messages import _initialize_owner_directives, _record_owner_directive
    from ouroboros.store import StoreMigrating

    ctx = _door(tmp_path)
    neighbour = reply_target(ctx.drive_root, _proposal(ctx.drive_root, "A neighbouring row.", "neighbour"))

    def importing(*_a, **_k):
        raise StoreMigrating("dialogue history importing")

    def restore(_tools, state, messages, *_rest):
        messages[:] = copy.deepcopy(state["messages"])
        return "model", "medium", False, "low", 3, None, False

    if start == "unread":
        monkeypatch.setattr(chat_chain, "resolve_row", importing)
    _initialize_owner_directives(ctx, [{"role": "user", "content": ANSWER}])
    _record_owner_directive(ctx, source="owner_mailbox", content="And this one.", msg_id="later-mail",
                            reply_to=neighbour)
    monkeypatch.setattr(chat_chain, "resolve_row", importing)
    monkeypatch.setattr(working_checkpoint, "resume_from_working", restore)
    monkeypatch.setattr(loop, "_resolve_task_cost_ceiling", lambda *_a, **_k: None)
    legacy = [{"role": "system", "content": "Identity"}, {"role": "user", "content": ANSWER}]
    messages = []
    loop._resume_continuation(SimpleNamespace(_ctx=ctx), (None, None, {"working": {"boundary": "post_batch"},
                              "messages": legacy}), messages, {}, {}, set(), ("model", "medium", False, "low", 1, None),
                              None, None)
    address = ctx.task_metadata["reply_reference"]["address"]
    assert messages[:2] == legacy and "A neighbouring row." not in json.dumps(messages)
    assert [row["content"] for row in messages[2:]] == (
        [f"[Reply source from Ouroboros at {address}]\n{NOTE}"] if start == "read" else [])


@pytest.mark.parametrize("case", ["read-at-resume", "read-at-start", "no-row"])
def test_an_opening_reply_its_acceptance_could_not_read_rides_in_once_the_store_reads_that_row(
        tmp_path, monkeypatch, case):
    """Acceptance saved the opening's Reply as its exact address alone (``unresolved``: the store could not answer
    then). While the store still cannot, nothing is brought; once it reads (at the start or a later resume), that very
    row is read anew and brought once. An exact address no stored row answers brings nothing, never another row. The
    corpus entry the start recorded for my human's words stays as it was."""
    from ouroboros import chat_chain, loop, working_checkpoint
    from ouroboros.store import StoreMigrating

    ctx = _door(tmp_path)
    _proposal(ctx.drive_root, "A neighbouring row.", "neighbour")
    address = ctx.task_metadata["reply_reference"]["address"]
    address = address[:-12] + "0" * 12 if case == "no-row" else address
    ctx.task_metadata["reply_reference"] = {"address": address, "unresolved": True}
    reads = chat_chain.resolve_row

    def importing(*_a, **_k):
        raise StoreMigrating("dialogue history importing")

    def restore(_tools, state, messages, *_rest):
        messages[:] = copy.deepcopy(state["messages"])
        return "model", "medium", False, "low", 3, None, False

    if case != "read-at-start":
        monkeypatch.setattr(chat_chain, "resolve_row", importing)
    started = _opening(ctx)
    corpus = copy.deepcopy(ctx._owner_directives)
    monkeypatch.setattr(chat_chain, "resolve_row", reads)
    monkeypatch.setattr(working_checkpoint, "resume_from_working", restore)
    monkeypatch.setattr(loop, "_resolve_task_cost_ceiling", lambda *_a, **_k: None)
    resumed = []
    loop._resume_continuation(SimpleNamespace(_ctx=ctx), (None, None, {"working": {"boundary": "post_batch"},
                              "messages": started}), resumed, {}, {}, set(), ("model", "medium", False, "low", 1, None),
                              None, None)
    source = [f"[Reply source from Ouroboros at {address}]\n{NOTE}"] if case != "no-row" else []
    assert [row["content"] for row in started[2:]] == (source if case == "read-at-start" else [])
    assert resumed[:2] == started[:2] and [row["content"] for row in resumed[2:]] == source
    assert "A neighbouring row." not in json.dumps(resumed) and ctx._owner_directives == corpus


def test_the_held_quote_handles_show_again_only_when_the_list_changed_or_its_row_left(tmp_path, monkeypatch):
    """The handles row is shown again only when the newest one does not hold this turn's list: unchanged, nothing is
    added; a new list stands in a new row, and a fold keeps only the newest; a row a fold or a cut took is shown
    again. A helper has no verb that takes a handle: no list for it."""
    from ouroboros import transcript_prefix
    from ouroboros.loop_round_limits import _show_held_quote_handles

    monkeypatch.setattr(transcript_prefix, "unsent_in_previous_send", lambda _slot, _row: True)
    ctx = SimpleNamespace(_held_owner_messages={"row:4": {}}, task_metadata={})
    view = [*_source()[:2], {"role": "user", "content": "[SYSTEM NOTICE] Not yet sent."}]
    _show_held_quote_handles(ctx, view)
    first = view[-1]
    assert first[HOST_CONTEXT_KIND_KEY] == QUOTE_HANDLES_KIND and view[-2]["content"] == "[SYSTEM NOTICE] Not yet sent."
    _show_held_quote_handles(ctx, view)
    assert view[-1] is first
    view.extend(_turn("one", "read_file"))
    ctx._held_owner_messages["row:5"] = {}
    _show_held_quote_handles(ctx, view)
    second = view[-1]
    assert second is not first and '"row:5"' in second["content"] and owner_context_rows(view) == {len(view) - 1}
    view.extend(_turn("two", "read_file"))
    one, _two = _tool_units(view)
    folded = _fold(tmp_path, monkeypatch, SimpleNamespace(active_context_mode="low"), view, "f-handles",
                   keep_unit_ids=[one.unit_id])
    assert second in folded and first not in folded and "two-0" not in _calls(folded)
    left = [row for row in view if row is not second]
    _show_held_quote_handles(ctx, left)
    assert left[-1]["content"] == second["content"] and left[-1] is not second
    helper = SimpleNamespace(_held_owner_messages={"row:4": {}}, task_metadata={"delegation_role": "subagent"})
    alone = [*_source()[:2]]
    _show_held_quote_handles(helper, alone)
    assert alone == _source()[:2]


# --- the reply my human's opening answers stays whole in the memory view --------------------------------------------

def test_a_later_row_of_mine_keeps_the_row_my_humans_opening_reply_answers_whole(tmp_path):
    """The opening message replies to my note; my later progress row is now my last reply. The note stays a
    protected reply by the opening's identity, the opening stays whole; an older exchange the work does not cite is
    not held."""
    from ouroboros import memory_view as mv
    from tests import _memory_inventory_shared as shared

    shared.world(tmp_path)
    old = shared.msg("2026-11-04T09:10:00+00:00", "An older answer.", direction="out", task_id="old-task")
    asked = shared.msg("2026-11-04T09:11:00+00:00", "About that older answer.", reply_to={"address": _addr(old)},
                       client_message_id="owner-old")
    note = shared.msg("2026-11-04T09:12:00+00:00", NOTE, direction="out", task_id="note-task")
    approve = shared.msg("2026-11-04T09:13:00+00:00", ANSWER, reply_to={"address": _addr(note)},
                         client_message_id="approve-1")
    progress = shared.msg("2026-11-04T09:14:00+00:00", "Printing it now.", direction="out", task_id="print-task")
    shared.append(tmp_path / "logs" / "chat.jsonl", old, asked, note, approve, progress)
    task = {"id": "print-task", "chat_id": 1, "_is_direct_chat": True,
            "origin_message_ref": {"chat_id": 1, "client_message_id": "approve-1"}}
    snap = mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path))
    lane = {row["address"]: row for row in snap.room["lane1"]}
    assert {address for address, row in lane.items() if row.get("protected_reply")} == {_addr(note), _addr(progress)}
    assert lane[_addr(approve)]["immune"] and not lane[_addr(asked)]["immune"]
    # Keep the existing protected_replies tier in memory_forms.
    from ouroboros import memory_forms
    assert memory_forms.stage_of(snap, "F2", _addr(note)) == "protected_replies"
    assert memory_forms.stage_of(snap, "F2", _addr(old)) == "room_emergency"

    # Also survives via admitted_opening_ref (metadata or top-level), origin ref without client_message_id, and governing_owner_words.
    from ouroboros.owner_words import FIELD, REPLY_TARGET
    from ouroboros.task_carrier import ADMITTED_OPENING_REF
    for variant in (
        {"id": "t2", "chat_id": 1, "_is_direct_chat": True,
         ADMITTED_OPENING_REF: {"chat_id": 1, "client_message_id": "approve-1"}},
        {"id": "t3", "chat_id": 1, "_is_direct_chat": True,
         "metadata": {ADMITTED_OPENING_REF: {"chat_id": 1, "client_message_id": "approve-1"}}},
        {"id": "t4", "chat_id": 1, "_is_direct_chat": True,
         "origin_message_ref": {"chat_id": 1, "ts": approve["ts"], "row_sha256": _addr(approve).split("#", 1)[1]}},
        {"id": "t5", "chat_id": 1, "_is_direct_chat": True,
         FIELD: [{"source": REPLY_TARGET, "ref": _addr(note), "text": NOTE, "carrier": "room"}]},
    ):
        s = mv.capture_memory_view(tmp_path, variant, mv.view_spec_for_task(variant, tmp_path))
        by_addr = {row["address"]: row for row in s.room["lane1"]}
        assert by_addr[_addr(note)]["protected_reply"], variant["id"]
