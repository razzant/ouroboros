"""The helper's early trigger (owner 27.10, 2A): with consciousness off, a root whose own start memory lowered to Low
while everything else fit the window makes the late phase's one Light call fold one room's oldest run of pages into a
signed part."""
from __future__ import annotations

import pytest

from ouroboros import memory_inventory as mi
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory_fold_receipt import CLOSE, UNMARKED
from tests import _memory_inventory_shared as shared
from tests.test_memory_fallback import _consciousness, _drafts, _Light, _mind_page, _run, light_route

PART = '{"text": "Ouroboros and the owner worked through the morning.", "quotes": []}'


@pytest.fixture
def light(monkeypatch):
    return light_route(monkeypatch)


def _crowded(*, cause="crowded", zero_need=400_000, window=1_000_000):
    """The root's own view fact as its trace keeps it: the start's settled Max room."""
    return {mi.VIEW_TRACE_KEY: {"role": "integrator", "room_id": "1", "max_room": {
        "cause": cause, "zero_need": zero_need, "window": window, "need": zero_need + 700_000}}}


def _main_pages(root):
    return [_mind_page(root, "1", 10, 11)["id"], _mind_page(root, "1", 12, 12)["id"]]


def test_a_start_memory_crowded_folds_one_rooms_oldest_pages_mine_included(tmp_path, monkeypatch, light):
    shared.world(tmp_path)
    _consciousness(monkeypatch, False)
    pages = _main_pages(tmp_path)
    llm = _Light(PART)
    run = _run(tmp_path, llm, direct=True, trace=_crowded())
    assert run.outcome == "published" and run.unit.key == f"max:1:{pages[0]}" and len(llm.prompts) == 1
    [part] = _drafts(tmp_path)
    assert part["kind"] == "part" and part["covers"]["member_ids"] == pages and part["room_id"] == "1"
    assert part["author"]["writer"] == "fallback_part" and part["author"]["attribution"] == "helper draft, not lived"
    assert run.effect.startswith("a helper draft folded 2 records by room: 1 (2)\nthe part's own words: ")
    assert "; its 2 members' own words: " in run.effect and run.effect.endswith(
        " tokens; 2 of 2 carry no lead mark\n" + UNMARKED + "\n" + CLOSE)  # the members' lead facts, then the part's own
    assert not [r for r in ChronicleStore(tmp_path).records(kinds=("account",))]  # never an account across rooms


@pytest.mark.parametrize("start", [{"zero_need": 1_100_000}, {"cause": "route"}, None])
def test_no_trigger_when_schemas_tip_it_the_start_held_or_no_fact_exists(tmp_path, monkeypatch, light, start):
    shared.world(tmp_path)
    _consciousness(monkeypatch, False)
    _main_pages(tmp_path)
    llm = _Light(PART)
    trace = _crowded(**start) if start is not None else {}
    assert _run(tmp_path, llm, direct=True, trace=trace).outcome == "nothing"  # the old selection: no shortage after a direct turn
    assert llm.prompts == [] and _drafts(tmp_path) == []


def test_with_consciousness_on_a_crowded_start_drafts_no_acting_part(tmp_path, monkeypatch, light):
    shared.world(tmp_path)
    _consciousness(monkeypatch, True)
    _main_pages(tmp_path)
    llm = _Light(PART)
    assert _run(tmp_path, llm, direct=True, trace=_crowded()).outcome == "consciousness_on"
    assert llm.prompts == [] and _drafts(tmp_path) == []


def _shown_account(root, pages, *, shown=True):
    store = ChronicleStore(root)
    account = store.publish_account(room_id="1", text="MY ACCOUNT", sources=pages, author=shared.MIND)
    assert account.ok, account
    assert store.select_account(account.record["id"], replaces=pages, author=shared.MIND, reason="it says it",
                                shown=shown).ok


@pytest.mark.parametrize("told,folded", [(2, None), (1, 1)])
def test_pages_a_shown_account_tells_are_not_folded_again(tmp_path, monkeypatch, light, told, folded):
    shared.world(tmp_path)
    _consciousness(monkeypatch, False)
    pages = _main_pages(tmp_path)
    _shown_account(tmp_path, pages[:told])
    llm = _Light(PART)
    run = _run(tmp_path, llm, direct=True, trace=_crowded())
    if folded is None:  # every page is told already: nothing to fold, no Light call
        assert run.outcome == "nothing" and llm.prompts == [] and _drafts(tmp_path) == []
    else:  # the told page starts the room's run; the rest still folds
        assert run.outcome == "published" and _drafts(tmp_path)[0]["covers"]["member_ids"] == pages[folded:]


def test_withdrawing_the_account_lets_its_pages_fold(tmp_path, monkeypatch, light):
    shared.world(tmp_path)
    _consciousness(monkeypatch, False)
    pages = _main_pages(tmp_path)
    _shown_account(tmp_path, pages, shown=False)
    assert _run(tmp_path, _Light(PART), direct=True, trace=_crowded()).outcome == "published"
    assert _drafts(tmp_path)[0]["covers"]["member_ids"] == pages


def test_one_page_is_a_run_light_judges(tmp_path, monkeypatch, light):
    shared.world(tmp_path)
    _consciousness(monkeypatch, False)
    page = _mind_page(tmp_path, "1", 10, 12)["id"]
    llm = _Light(PART)
    assert _run(tmp_path, llm, direct=True, trace=_crowded()).outcome == "published" and len(llm.prompts) == 1
    assert _drafts(tmp_path)[0]["covers"]["member_ids"] == [page]


def test_a_run_light_kept_leaves_the_next_run_of_the_room_in_turn(tmp_path, monkeypatch, light):
    shared.world(tmp_path)
    _consciousness(monkeypatch, False)
    first, told, last = (_mind_page(tmp_path, "1", n, n)["id"] for n in (10, 11, 12))
    _shown_account(tmp_path, [told])
    kept = _run(tmp_path, _Light('{"keep_original": true, "reason": "Already short."}'), direct=True, trace=_crowded())
    assert kept.outcome == "kept_original" and kept.unit.member_ids == (first,)
    assert _run(tmp_path, _Light(PART), direct=True, trace=_crowded()).outcome == "published"
    assert _drafts(tmp_path)[0]["covers"]["member_ids"] == [last]  # the told page stays the account's


# --- a room that holds tellings: Light keeps today's reach, around them -------------------------------------------

def _telling_over(root, page, row_pos):
    """A telling of mine over one page of Main and one of its open rows, written through the store."""
    from tests.test_memory_fallback import _addresses

    store = ChronicleStore(root)
    told = store.publish_telling(room_id="1", text="MY TELLING", author=shared.MIND, tellings=[page],
                                 rooms={"1": [_addresses(root)[row_pos]["row_sha256"]]})
    assert told.ok, told
    return told.record["id"]


def test_light_folds_the_rooms_pages_around_a_telling_and_takes_neither_it_nor_what_it_holds(tmp_path, monkeypatch, light):
    from ouroboros import memory_view as mv

    shared.world(tmp_path)
    _consciousness(monkeypatch, False)
    first, held, last = (_mind_page(tmp_path, "1", n, n)["id"] for n in (10, 11, 12))
    telling = _telling_over(tmp_path, held, 13)
    store = ChronicleStore(tmp_path)
    llm = _Light(PART)
    run = _run(tmp_path, llm, direct=True, trace=_crowded())
    # The pages on either side of the held one are adjacent in the room's order: one run, one part, no refusal.
    assert run.outcome == "published" and run.unit.key == f"max:1:{first}" and len(llm.prompts) == 1, run
    [part] = _drafts(tmp_path)
    assert part["kind"] == "part" and part["covers"]["member_ids"] == [first, last]
    assert "MY TELLING" not in llm.prompts[0] and f"page {11}-{11}" not in llm.prompts[0]  # neither was its input
    assert (store.holder_of(held), store.holder_of(telling)) == (telling, None)
    assert [store.holder_of(page) for page in (first, last)] == [part["id"], part["id"]]
    # The view is consistent: the part and the telling stand at the top, each over its own, and no entry is lost.
    snapshot = mv.capture_memory_view(tmp_path, {"id": "after", "chat_id": 1}, mv.ViewSpec("integrator", room_id="1"))
    story = {entry["id"]: entry for entry in snapshot.story if entry["kind"] != "legacy"}
    assert {ident for ident, entry in story.items() if not entry.get("told_by")} == {part["id"], telling}
    assert story[held]["told_by"] == telling and first not in story and last not in story
    assert all(store.holder_of(ident) == entry.get("told_by") for ident, entry in story.items())
    text = mv.render_story(snapshot)
    assert "MY TELLING" in text and "page 11-11" not in text and mv.render_room(snapshot)
    # Nothing is left for a second pass: the telling and its page are no unit.
    again = _Light(PART)
    assert _run(tmp_path, again, direct=True, trace=_crowded()).outcome == "nothing" and again.prompts == []


def test_a_room_whose_pages_a_telling_holds_gives_light_nothing_and_a_withdrawn_telling_gives_them_back(
        tmp_path, monkeypatch, light):
    shared.world(tmp_path)
    _consciousness(monkeypatch, False)
    page = _mind_page(tmp_path, "1", 10, 11)["id"]
    telling = _telling_over(tmp_path, page, 12)
    llm = _Light(PART)
    assert _run(tmp_path, llm, direct=True, trace=_crowded()).outcome == "nothing"
    assert llm.prompts == [] and _drafts(tmp_path) == []
    # A shortage that names the telling and its page by address folds neither: no unit, no call, no refusal.
    named = {mi.VIEW_TRACE_KEY: {"role": "integrator", "room_id": "1", "floor": {
        "steps": {"F5": 2}, "window_tokens": 272_000, "mode": "max", "by_budget": 0,
        "newest_addressed_row": None, "pointer_records": [telling, page]}}}
    assert _run(tmp_path, llm, direct=True, trace=named).outcome == "nothing" and llm.prompts == []
    # Withdrawn, the telling lets go and the page is the room's to fold again, as before it.
    assert ChronicleStore(tmp_path).decide(telling, False, shared.MIND, "told wrongly").ok
    assert _run(tmp_path, llm, direct=True, trace=_crowded()).outcome == "published"
    assert _drafts(tmp_path)[0]["covers"]["member_ids"] == [page]


def test_a_telling_homed_elsewhere_that_takes_a_page_during_lights_call_is_a_conflict_and_leaves_no_refusal(
        tmp_path, monkeypatch, light):
    """Light folds Main's pages while another focus publishes a telling homed in another room over one of them:
    Main's head does not move, so the part passes its head check and is refused ``already_held``. Someone held the
    page first: a conflict, as a seal or a fold in flight is, never a refusal of Light's input. So once the telling
    is withdrawn the same unchanged pages are folded; a real refusal of the same input still stays refused."""
    from tests.test_memory_fallback import _receipts

    rooms = shared.world(tmp_path)
    _consciousness(monkeypatch, False)
    store = ChronicleStore(tmp_path)
    pages = _main_pages(tmp_path)
    taken = []

    def meanwhile():
        head = store.room_head("1")
        told = store.publish_telling(room_id=str(rooms["alpha"]), text="Told from alpha.", author=shared.MIND,
                                     tellings=[pages[0]])
        assert told.ok and store.room_head("1") == head  # the page's own room did not move
        taken.append(told.record["id"])

    run = _run(tmp_path, _Light(PART, during=meanwhile), direct=True, trace=_crowded())
    assert (run.outcome, run.kind) == ("conflict", "already_held")
    assert _drafts(tmp_path) == [] and _receipts(tmp_path) == {}
    assert store.decide(taken[0], False, shared.MIND, "told wrongly").ok
    again = _run(tmp_path, _Light(PART), direct=True, trace=_crowded())
    assert again.outcome == "published" and _drafts(tmp_path)[0]["covers"]["member_ids"] == pages
    # The other direction is the module's own: a refusal of the input leaves its receipt
    # (tests/test_memory_fallback.py::test_a_refusal_leaves_a_receipt_that_skips_the_same_input_on_the_same_route).


def test_a_retold_section_under_a_telling_is_folded_and_out_of_lights_reach_until_the_telling_is_withdrawn(
        tmp_path, monkeypatch, light):
    from ouroboros import memory_fallback as mf

    rooms = shared.world(tmp_path)
    _consciousness(monkeypatch, False)
    store = ChronicleStore(tmp_path)
    section, other = f"legacy-b01-r{rooms['alpha']}", f"legacy-b01-r{rooms['beta']}"

    def verdicts():
        return {unit.record_id: unit.folded for unit in mi.legacy_units(store, tmp_path)}

    def reach():
        return [unit.record_id for unit in mf.candidate_units(tmp_path, store, None, allow_legacy=True)]

    assert verdicts()[section] is False and reach()[0] == section  # the oldest old period Light would draft
    told = store.publish_telling(room_id="1", text="MY TELLING OF ALPHA'S OLD DAYS", author=shared.MIND, tellings=[section])
    assert told.ok, told
    # Held by an acting telling it is folded, exactly as a part's member is; no other unit's verdict moved.
    after = verdicts()
    assert after[section] is True and {ident for ident, folded in after.items() if folded} == {section}
    assert section not in reach() and reach()[0] == other
    llm = _Light()
    run = _run(tmp_path, llm)
    assert run.outcome == "published" and run.unit.record_id == other and "Alpha worked." not in llm.prompts[0]
    # Withdrawn, the telling lets go: the section is unfolded again and the first unit in Light's reach.
    assert store.decide(told.record["id"], False, shared.MIND, "told wrongly").ok
    assert verdicts()[section] is False and reach()[0] == section
    again = _run(tmp_path, _Light())
    assert again.outcome == "published" and again.unit.record_id == section


def test_light_drafts_a_page_and_folds_the_minds_pages_without_any_reading_record(tmp_path, monkeypatch, light):
    """Capability kept, pinned before a read floor reached the older chronicle kinds: the fallback writer carries no
    reading record (it is no tool call of a focus), and its page over the rows it was given whole and its part over
    a room's pages, the mind's included, are published all the same."""
    from tests.test_memory_fallback import _mind_page

    rooms = shared.world(tmp_path)
    _consciousness(monkeypatch, False)
    pages = [_mind_page(tmp_path, "1", 10, 11)["id"], _mind_page(tmp_path, "1", 12, 12)["id"]]
    folded = _run(tmp_path, _Light(PART), direct=True, trace=_crowded())  # a crowded start: the mind's pages, one part
    assert folded.outcome == "published", folded
    [part] = _drafts(tmp_path)
    assert part["covers"]["member_ids"] == pages and part["author"]["writer"] == "fallback_part"
    drafted = _run(tmp_path, _Light())  # an old period's open rows: a page
    assert drafted.outcome == "published" and drafted.unit.kind == "legacy", drafted
    page = next(record for record in _drafts(tmp_path) if record["kind"] == "page")
    assert page["room_id"] == str(rooms["alpha"]) and len(page["covers"]["rows"]) == 2
