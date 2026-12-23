"""When my human's words for a place reach the author of a letter there (``place_words``)."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import place_words
from ouroboros.places import NoteEntry, Place
from ouroboros.tools.tool_result import ToolResult
from tests.test_place_guard import _own_turn, places as _places, published_tool as _published_tool

places, published_tool = _places, _published_tool
DONE = ToolResult(status="ok", code="OK", text="done")
NOTED = "your human's notes for this place: "
STAND = "your human's words for this place stand above, unchanged"


@pytest.fixture
def work(places, published_tool):
    """A work's own steps: each call answers the text its result gained, which the next step holds."""
    rows, ctx = places
    ctx.messages, steps = [], iter(range(1, 99))

    def step(*calls):
        number = next(steps)
        ctx.messages.append({"role": "assistant", "content": None, "tool_calls": [{"id": f"step-{number}"}]})
        said = []
        for effect, *rooms in calls:
            name, tool = published_tool(effect, target="room", conversation="room")  # its latest publication counts
            result = place_words.with_destination_facts(ctx, name, {"room": list(rooms), "text": "hi"}, DONE, ext_tool=tool)
            assert result.producer_text in (None, "done") and result.text.startswith("done")
            said.append((result.text, result.text.partition("\n\n")[2]))
        ctx.messages += [{"role": "tool", "content": text} for text, _ in said]
        return said[0][1] if len(said) == 1 else [note for _, note in said]

    def notes(place_id, *texts):
        at = next(index for index, row in enumerate(rows) if row.place_id == place_id)
        rows[at] = replace(rows[at], notes=tuple(NoteEntry(text, "owner") for text in texts))

    notes("quiet", "Write briefly")
    return SimpleNamespace(step=step, notes=notes, ctx=ctx, rows=rows)


def test_my_humans_words_come_before_the_first_letter_once_and_again_when_they_changed(work):
    """21 December: a work wrote to sixteen people; «Пиши очень коротко» came with the receipt of its first letter and
    fifteen times more. The first call that names the place gives the words, a read included. A letter always names
    where it landed. What my human changed or took back is news, however much of it the transcript already shows."""
    assert work.step(("read", "C1")) == f'[PLACE NOTES] Quiet: {NOTED}"Write briefly"'
    assert work.step(("read", "C1")) == "" and work.step(("read", "C2")) == ""  # nothing new; nothing to say
    assert work.step(("message", "C1")) == f"[DESTINATION] Quiet: {STAND}"
    work.notes("quiet", "Write briefly", "Jokes are fine with Nina")
    assert work.step(("message", "C1")) == f'[DESTINATION] Quiet: {NOTED}"Write briefly"; "Jokes are fine with Nina"'
    work.notes("quiet", "Write briefly")  # the leave is withdrawn: the older, longer line still shows these very words
    assert work.step(("read", "C1")) == f'[PLACE NOTES] Quiet: {NOTED}"Write briefly"'
    work.notes("quiet")
    assert work.step(("read", "C1")) == f"[PLACE NOTES] Quiet: {NOTED}none" and work.step(("read", "C1")) == ""
    assert work.step(("message", "C1")) == f"[DESTINATION] Quiet: {NOTED}none"


def test_words_folded_out_of_view_come_again_whatever_the_transcripts_length(work):
    assert "Write briefly" in work.step(("message", "C1"))
    work.ctx.messages[:] = [{"role": "user", "content": [{"type": "text", "text": "folded"}]}] * len(work.ctx.messages)
    assert work.step(("message", "C1")) == f'[DESTINATION] Quiet: {NOTED}"Write briefly"'


def test_the_letters_of_one_step_give_the_words_once_and_each_names_its_place(work):
    assert work.step(("message", "C1"), ("message", "C1")) == [
        f'[DESTINATION] Quiet: {NOTED}"Write briefly"', f"[DESTINATION] Quiet: {STAND}"]


def test_two_places_under_one_label_are_two_places(work):
    work.rows[1] = replace(work.rows[1], label="Quiet", notes=work.rows[0].notes)
    assert work.step(("read", "C1")) == work.step(("read", "C2")) != ""


def test_a_turns_own_place_is_said_by_its_frame_until_my_human_changes_it_and_a_helper_has_no_frame(work):
    work.ctx.task_metadata = _own_turn("quiet", "Write briefly")
    assert work.step(("read", "C1")) == work.step(("message", "C1")) == ""
    work.notes("quiet", "Write in English")
    assert work.step(("message", "C1")) == f'[DESTINATION] Quiet: {NOTED}"Write in English"' and work.step(("message", "C1")) == ""
    work.notes("quiet", "Write briefly")
    assert work.step(("read", "C1")) == f'[PLACE NOTES] Quiet: {NOTED}"Write briefly"'
    helper = {"focus": {"place_id": "quiet"}}  # what work it hands off inherits (``consciousness_authority``)
    work.ctx.task_metadata, work.ctx.messages, work.ctx._place_words_told = helper, [], None
    assert work.step(("read", "C1")) == f'[PLACE NOTES] Quiet: {NOTED}"Write briefly"'


def _opening(ctx, name):
    ctx._schemas_opened = {"": {name, "read_file"}}  # the names this very call opened (``tool_discovery._note_opened``)
    said = place_words.with_destination_facts(ctx, "enable_tools", {"tools": name}, DONE).text.partition("\n\n")[2]
    ctx.messages.append({"role": "tool", "content": said})
    return said


def test_opening_a_sending_tool_gives_the_account_words_and_names_the_chats_that_have_their_own(work, published_tool):
    """A direct message falls under the account-wide place, whose words nothing else would show before a letter to
    someone never read. Chats with words of their own are named, never printed: one connector may hold dozens."""
    work.rows += [Place("all", "connector", "service", "account", "", "Everyone", "active", notes=(NoteEntry("Be brief", "owner"),)),
                  Place("art", "connector", "service", "account", "C3", "Art", "active", notes=(NoteEntry("No memes", "owner"),))]
    for effect in ("read", "write", "gesture"):
        assert _opening(work.ctx, published_tool(effect, target="room", conversation="room")[0]) == ""
    name, _tool = published_tool("message", target="room", conversation="room")
    assert _opening(work.ctx, name) == (
        f'[PLACE NOTES] Everyone (any connector chat without a place of its own): {NOTED}"Be brief"\n'
        '[PLACE NOTES] Chats of connector with words of their own, shown by the first call that names one (by a letter '
        'only after it has gone): "Art", "Quiet"')
    assert _opening(work.ctx, name) == ""
    work.ctx.task_metadata, work.ctx._place_words_told = _own_turn("quiet", "Write briefly"), None
    assert _opening(work.ctx, name) == ""  # a turn that answers in its own chat is not given the rules of the others


def test_opening_the_sending_tool_of_a_connector_with_one_chat_gives_that_chats_words(work, published_tool):
    del work.rows[1]
    name, _tool = published_tool("message", target="room", conversation="room")
    assert _opening(work.ctx, name) == f'[PLACE NOTES] Quiet: {NOTED}"Write briefly"'


def test_a_tool_that_reads_unless_told_to_send_is_a_sending_tool(monkeypatch):
    from ouroboros import tool_effects

    rows = {"reader": {"effect": "read"}, "both": {"effect": "read", "sends": {"when": {"action": "post"}}},
            "sender": {"effect": "message"}, "undeclared": {}}
    monkeypatch.setattr(tool_effects, "_published_declaration", lambda name, _tool: (rows[name], "2.5"))
    assert [name for name in rows if tool_effects.delivers_words(name)] == ["both", "sender"]


def test_a_cut_result_shows_each_host_note_once():
    """A large history read keeps its head and tail: the note its tail still shows is not added again, a lost one is."""
    from ouroboros.tool_result_delivery import with_producer_source

    note = f'[PLACE NOTES] Quiet: {NOTED}"Write briefly"'
    row = {"result": f"{'x' * 100}\n\n{note}",
           "tool_result": SimpleNamespace(producer_text="x" * 100, host_annotations=(note,))}
    for view in (f"xx […] xx\n\n{note}", "xx […]"):
        assert with_producer_source(row, view).count(note) == 1
