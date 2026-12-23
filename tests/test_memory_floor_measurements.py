"""Count complete measurements, not just the rendered size of a small fixture."""
from ouroboros.memory_view_job import canonical_view
import dataclasses
import json
import random
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import context_fit as cf, memory_floor as mf, memory_view as mv
from ouroboros import memory_view_conversations as conversations
from ouroboros.section_floor import HostSection
from ouroboros.context_timing import measured_sections, section_spans
from ouroboros.context_view_facts import memory_facts
from tests import _memory_scale_fixture as scale, _memory_view_synthetic as syn


def test_cold_reply_protection_does_not_load_the_context_floor(tmp_path):
    """Capture can protect replies in a fresh worker without loading section pricing or the reference books."""
    script = """
import sys
sys.path.insert(0, sys.argv[1])
from ouroboros.memory_forms import mark_reply_protection

rows = [{"kind": "ouroboros", "pos": 1, "address": "row:reply"}]
mark_reply_protection(rows, {})
assert rows[0]["protected_reply"]
loaded = {"ouroboros.section_floor", "ouroboros.context_layout", "ouroboros.reference_books"} & sys.modules.keys()
assert not loaded, sorted(loaded)
"""
    checkout = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-I", "-B", "-c", script, str(checkout)], cwd=tmp_path,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("groups", [100, 1000])
def test_returning_from_global_unread_count_does_not_measure_every_conversation(groups):
    rooms = [syn.conversation(i, words=3, word_chars=500) for i in range(groups)]
    for group in rooms:
        for word in group["rooms"][0]["words"]:
            word.update(text="Unread question.\n" + "More details. " * 30, author="Ann")
    snapshot = syn.snapshot(conversations=rooms)
    bound, calls = groups * 30, 0
    def price(level):
        nonlocal calls
        calls += 1
        return mf.tokens_of(mv.story_chars(snapshot, level)) + mf.tokens_of(mv.room_chars(snapshot, level))
    level = mf.fit_memory_view(snapshot, {"margin": bound, "physical": 10**9}, measure=price)
    measured = calls
    counted = set(dict(level.addressed)["F6a"])
    assert "unread" in counted
    kept = [g["key"] for g in rooms if g["key"] in counted]
    assert 0 < len(kept) < groups - 5
    assert kept == [g["key"] for g in rooms[:len(kept)]]  # an unbroken older prefix
    assert price(level) <= bound
    next_level = mv.FloorLevel(tuple((s, tuple(i for i in ids if s != "F6a" or i != kept[-1]))
                                     for s, ids in level.addressed))
    assert price(next_level) > bound  # the nearest still-counted conversation cannot return
    assert measured <= 32, f"{groups} conversations needed {measured} complete measurements"


@pytest.mark.parametrize("pages", [100, 1000])
def test_pages_come_back_from_their_count_by_their_first_sentence_without_a_measure_a_page(pages):
    """A story long enough to stand as one count while the window still has room: that room brings the newest pages back
    to their first sentence. The count hid their addresses, so a page costs more than its own saving says and the first
    batch never fits; a whole measure for each page of it made such a start's cost grow with my whole life story."""
    snapshot, calls = syn.snapshot(story=syn.placed_pages(pages, 900)), []

    def price(level):
        calls.append(level)
        return mf.tokens_of(mv.story_chars(snapshot, level)) + mf.tokens_of(mv.room_chars(snapshot, level))

    ids = tuple(page["id"] for page in snapshot.story)
    led, counted = price(mv.FloorLevel((("F5l", ids),))), price(mv.FloorLevel((("F5", ids), ("F5a", ("story",)))))
    bound = (led + counted) // 2
    calls.clear()
    level = mf.fit_memory_view(snapshot, {"margin": bound, "physical": 10**9}, measure=price)
    measured, shown = len(calls), dict(level.addressed)
    back = len(shown["F5l"])
    assert shown["F5a"] == ("story",) and pages // 4 < back < pages and (*shown["F5"], *shown["F5l"]) == ids  # the newest came back
    more = mv.FloorLevel((("F5l", ids[-back - 1:]), ("F5", ids[:-back - 1]), ("F5a", ("story",))))
    assert price(level) <= bound < price(more)  # and not one more page fits
    assert measured <= 10 + pages.bit_length(), f"{pages} pages took {measured} complete measurements"


@pytest.mark.parametrize("rows", [100, 1000])
def test_the_window_takes_my_humans_oldest_open_rows_without_a_measure_a_row(rows):
    """A long-lived Main whose every other form is already taken: this room's range stands and the window still needs
    some of my human's open words. A whole measure for each row made the start's cost grow with every word they ever
    left open there."""
    mine = [syn.spoken(i, "ouroboros", 600) for i in range(12)]
    theirs = [{**syn.spoken(12 + i, "human", 40 + (i * 271) % 900), "owner_side": True} for i in range(rows)]
    snapshot, calls = syn.snapshot(room_facts=syn.room(lane1=[*mine, *theirs])), []

    def price(level):
        calls.append(level)
        return mf.tokens_of(mv.story_chars(snapshot, level)) + mf.tokens_of(mv.room_chars(snapshot, level))

    held = mf.fit_memory_view(snapshot, {"margin": 0, "physical": 10**9}, measure=price)
    assert "F7a" in dict(held.steps) and "F7" not in dict(held.steps)  # the range stands, their words are whole
    walk, bound = len(calls), price(held) * 2 // 3
    calls.clear()
    level = mf.fit_memory_view(snapshot, {"margin": 0, "physical": bound}, measure=price)
    measured, shown = len(calls), dict(level.addressed)["F7"]
    assert rows // 10 < len(shown) < rows and shown == tuple(row["address"] for row in theirs[:len(shown)])  # oldest first
    fewer = mv.FloorLevel(tuple((step, ids[:-1] if step == "F7" else ids) for step, ids in level.addressed))
    assert price(level) <= bound < price(fewer)  # and one row fewer does not fit
    assert measured <= walk + 2 + rows.bit_length(), f"{rows} rows took {measured - walk} measures beyond the walk"


@pytest.mark.parametrize("rows", [100, 1000])
def test_rows_a_range_hides_are_not_given_back_one_by_one(rows):
    """Once this room's range stands, whether a row of mine under it had come to its opening or to its address reads alike.
    A start that then fits undid the address of each such row with a whole measure of its own, and no word came back. A row
    that has only the address form still comes back whole for the room there is."""
    long, brief = ([syn.spoken(i, "ouroboros", size) for i in range(*span)] for size, span in ((600, (0, rows)), (20, (rows, rows + 9))))
    snapshot, calls = syn.snapshot(room_facts=syn.room(lane1=[*long, *brief, syn.spoken(rows + 9, "ouroboros", 600)])), []

    def price(level):
        calls.append(level)
        return mf.tokens_of(mv.story_chars(snapshot, level)) + mf.tokens_of(mv.room_chars(snapshot, level))

    least = mf.fit_memory_view(snapshot, {"margin": 0, "physical": 10**9}, measure=price)
    held = set(dict(least.addressed)["F2"])
    assert "F7a" in dict(least.steps) and {f"bare:{row['address']}" for row in (*long, *brief)} <= held
    bound = price(least) + mf.view_tokens(brief[-1]["line"]) + 8  # room for the newest brief reply, not for one more
    calls.clear()
    level = mf.fit_memory_view(snapshot, {"margin": bound, "physical": 10**9}, measure=price)
    assert held - set(dict(level.addressed)["F2"]) == {f"bare:{brief[-1]['address']}"} and price(level) <= bound
    assert brief[-1]["line"] in mv.render_room(snapshot, level) and brief[-2]["line"] not in mv.render_room(snapshot, level)
    assert len(calls) <= 24, f"{rows} hidden rows took {len(calls)} complete measurements"


def test_a_row_an_import_kept_twice_is_one_choice_of_the_window():
    """Two equal lines of an imported log share one address. The window takes that row once and no newer row with it."""
    mine = [syn.spoken(i, "ouroboros", 600) for i in range(12)]
    twice, newer = ({**syn.spoken(12 + i, "human", size), "owner_side": True} for i, size in enumerate((400, 80)))
    snapshot = syn.snapshot(room_facts=syn.room(lane1=[*mine, twice, newer, dict(twice)]))

    def price(level):
        return mf.tokens_of(mv.story_chars(snapshot, level)) + mf.tokens_of(mv.room_chars(snapshot, level))

    everything = mf.fit_memory_view(snapshot, {"margin": 0, "physical": 0}, measure=price)
    assert set(dict(everything.addressed)["F7"]) == {twice["address"], newer["address"]}
    one = price(mv.FloorLevel(tuple((step, (twice["address"],) if step == "F7" else ids) for step, ids in everything.addressed)))
    assert price(everything) < one
    level = mf.fit_memory_view(snapshot, {"margin": 0, "physical": one}, measure=price)
    assert dict(level.addressed)["F7"] == (twice["address"],)


def test_a_floor_walk_prices_from_pieces_and_chooses_as_a_drawn_view_would():
    """Owner shape under a zero bound: the walk prices every level from the snapshot's pieces, so no form of the view is
    drawn whole (a piece's text is built to be measured), no piece is made twice, and the level is exactly the one a
    walk that draws each form chooses."""
    snapshot = scale.snapshot()

    def drawn(level):
        return mf.view_tokens(mv.render_story(snapshot, level)) + mf.view_tokens(mv.render_room(snapshot, level))

    with measured_sections():
        level = mf.fit_memory_view(snapshot, {'margin': 0, 'physical': 0})
        work = section_spans()['work']
    assert not work.get('view_renders') and not work.get('view_pieces_again')
    assert level == mf.fit_memory_view(snapshot, {'margin': 0, 'physical': 0}, measure=drawn)


def test_no_note_measurement_without_a_physical_bound():
    calls = []
    mf.fit_memory_view(scale.snapshot(), {'margin': None, 'physical': None},
                       measure=lambda level: calls.append(level.addressed) or 100)
    assert len(set(calls)) == 1, f'unpressured view: one form measured, got {set(calls)}'


def test_complete_measurements_do_not_grow_with_finished_works(monkeypatch):
    """The same crowded frame at 50/300 works: probe bounds, never each work's replies."""
    from ouroboros import memory_view_work as work

    counts = {}
    original = mf.fit_memory_view
    def counted(snapshot, allowances, **kwargs):
        measure = kwargs['measure']
        def price(level):
            counts[n] += 1
            return measure(level)
        return original(snapshot, allowances, **{**kwargs, 'measure': price})
    monkeypatch.setattr(mf, 'fit_memory_view', counted)
    for n in (50, 300):
        rows, tasks, summaries = [], [], {}
        for w in range(n):
            rows.extend(dict(syn.spoken(i, 'ouroboros', 1500), task_id=f'w{w}') for i in (2*w, 2*w+1))
            gist = {'summary': f'Work {w} settled its thing.', 'ts': rows[-1]['ts'],
                    'address': rows[-1]['address'], 'room_id': '1'}
            task = syn.task_line(w)
            task.update(task=f'w{w}', line=task['line'] + ' — summary: «' + gist['summary'] + '»')
            tasks.append(task)
            summaries[f'w{w}'] = gist
        room = {**syn.room(lane1=rows), 'lane2': tasks}
        groups = [syn.conversation(g+1, words=6, word_chars=800) for g in range(60)]
        work.bind(room, groups, summaries)
        snap = syn.snapshot(room_facts=room, conversations=groups, story=syn.pages(10, 3000))
        full = mf.tokens_of(mv.story_chars(snap)) + mf.tokens_of(mv.room_chars(snap))
        counts[n] = 0
        shown = mf.render_view_for_mode(snap, mode='low', owner_mode='max', window_tokens=1_000_000,
            known_window=True, output_reserve=65536, ratio=1,
            non_memory_tokens=1_000_000 - 65536 - int(full * .4) - 120_000)
        assert dict(shown.level.steps).get('F2'), 'the crowded view actually folds finished works'
    print('WORK_MEASUREMENTS', counts)
    assert counts[300] <= counts[50] + 8, counts


@pytest.mark.parametrize("overheard", [False, True])
def test_returning_many_small_conversation_lines_batches_complete_measurements(monkeypatch, overheard):
    original, calls = mf.fit_memory_view, []
    def counted(snapshot, allowances, **kwargs):
        measure = kwargs['measure']
        def price(level):
            calls.append(level)
            return measure(level)
        return original(snapshot, allowances, **{**kwargs, 'measure': price})
    monkeypatch.setattr(mf, 'fit_memory_view', counted)
    snapshot = syn.live_scale()
    if overheard:
        from ouroboros.memory_view_events import locate_catalogue
        groups = [{**g, 'rooms': [r for other in snapshot.conversations[i:i+4] for r in other['rooms']]}
                  for i, g in enumerate(snapshot.conversations) if i % 4 == 0]
        for g in groups:
            for room in g['rooms']:
                room['overheard'] = True
        locate_catalogue(groups)
        snapshot = dataclasses.replace(snapshot, conversations=groups)
    shown = mf.render_view_for_mode(snapshot, mode='low', owner_mode='max', window_tokens=200_000,
        known_window=True, output_reserve=10_000, ratio=1, non_memory_tokens=100_000)
    groups = dict(shown.level.steps).get('F6g', 0)
    assert 0 < groups < 500, 'the spare room returns many of the 520 conversation blocks'
    assert len(calls) <= 24, len(calls)
    if overheard:
        assert shown.facts['floor']['forms']['host']["unread in rooms without my human's word or my reply"]['sources'] > 0


def test_a_start_s_request_is_serialized_once_per_form_at_every_row_count(tmp_path, monkeypatch):
    """Serializations equal the request's forms and do not follow the rows: a form is a frame's shape, never a probe."""
    seen = {}
    for rows in (158, 300, 600):
        root = tmp_path / str(rows)
        root.mkdir()
        with measured_sections():
            plan = scale.build(root, monkeypatch, snap=scale.snapshot(rows=rows))
            work = section_spans()['work']
        assert plan.initial_mode == 'nano'
        assert work['request_serializations'] == work['request_forms']
        seen[rows] = work['request_serializations']
    assert len(set(seen.values())) == 1, seen


def test_a_start_s_request_forms_do_not_follow_the_size_of_its_assignment(tmp_path, monkeypatch):
    """Assignment size does not multiply frame serializations, including a physical refusal.

    The 50k assignment no longer fits beside Nano's standing read_file schema. Keep its full bytes and the
    92k window: the refusal is honest, and its walk still serializes each frame only once.
    """
    seen = {}
    for size in (5_000, 50_000):
        root = tmp_path / str(size)
        root.mkdir()
        captured = dataclasses.replace(scale.core(root), user_content_json=json.dumps('Assignment line. ' * (size // 17)))
        with measured_sections():
            if size == 50_000:
                with pytest.raises(cf.MinimumViewUnfit) as caught:
                    scale.build(root, monkeypatch, captured=captured)
                refusal = caught.value
                assert refusal.physical and refusal.window_tokens == 92000
                assert refusal.estimated_input_tokens + refusal.response_reserve_tokens > refusal.window_tokens
            else:
                plan = scale.build(root, monkeypatch, captured=captured)
                assert plan.initial_mode == 'nano'
            work = section_spans()['work']
        assert work['request_serializations'] == work['request_forms']
        seen[size] = work['request_serializations']
    # A refusal exits before the accepted projections are built; it must do no more serializations.
    assert seen[50_000] <= seen[5_000], seen


def _drawn_prices(monkeypatch):
    """The control of every price: story and room characters read from the drawn text, what the pieces must sum to."""
    monkeypatch.setattr(mv, 'story_chars', lambda snapshot, level=mv.FULL_VIEW: mv.json_chars(mv.render_story(snapshot, level)))
    monkeypatch.setattr(mv, 'room_chars', lambda snapshot, level=mv.FULL_VIEW, *, floor_note='': mv.json_chars(
        mv.render_room(snapshot, level, floor_note=floor_note)))


def test_one_start_lists_a_snapshot_s_floor_elements_once(tmp_path, monkeypatch):
    """Live scale (520 other conversations, ~17,000 words of people, no owner text): every walk, level, receipt and
    Max-room measure of one start reads one listing of the snapshot's elements; a changed snapshot lists its own. The
    frame walks its shortest view once and re-prices that level beside each later host form; the walk draws nothing, so
    the one full room render is the view this start delivers."""
    listed, probes, renders = [], [], []
    original, render, room = mf._list_elements, mf.render_view_for_mode, mv.render_room
    monkeypatch.setattr(mf, '_list_elements', lambda snapshot: listed.append(snapshot) or original(snapshot))
    monkeypatch.setattr(mv, 'render_room', lambda *args, **kwargs: renders.append(1) or room(*args, **kwargs))

    def recorded(*args, **kwargs):
        if kwargs.get('shortest') or kwargs.get('level') is not None:
            probes.append('walk' if kwargs.get('level') is None else 're-price')
        return render(*args, **kwargs)
    monkeypatch.setattr(mf, 'render_view_for_mode', recorded)
    snap = syn.live_scale()
    plan = scale.build(tmp_path, monkeypatch, snap=snap, window=600_000)
    facts = plan.projection(plan.initial_mode).memory_facts
    print('LIVE_SCALE_START ' + json.dumps({'mode': plan.initial_mode, 'steps': facts['floor']['steps'],
                                            'probes': probes, 'renders': len(renders)}))
    assert plan.initial_mode == 'max' and facts['floor']['steps'].get('F6w')  # the walk ran at this scale
    assert len(listed) == 1, f'one listing per snapshot object, got {len(listed)}'
    assert probes[0] == 'walk' and probes.count('walk') == 1, probes  # one Max frame, one walk
    assert probes.count('re-price') <= len(facts['host_sections_addressed']) + 1 and len(renders) == 1
    fewer = dataclasses.replace(snap, conversations=snap.conversations[:1])
    assert len(mf.degradable_elements(fewer)) < len(mf.degradable_elements(listed[0])) and len(listed) == 2
    assert mf.floor_elements(listed[0]) and len(listed) == 3  # the table keeps no texts: a reader of them draws again


def test_a_snapshot_s_element_table_is_never_read_under_a_different_ladder(monkeypatch):
    """The table lives on the snapshot object, which every reader of a plan shares: one listed under a narrowed
    ``LADDER`` (a measurement's monkeypatch) is not read once the ladder differs; the next reader lists anew."""
    forms = {'F7a', 'F5a', 'F8', 'F8a'}
    snap = syn.live_scale()
    with monkeypatch.context() as narrowed:
        narrowed.setattr(mf, 'LADDER', tuple(step for step in mf.LADDER if step not in forms))
        assert not forms & {step for step, *_ in mf.floor_elements(snap)}
    assert mf.floor_elements(snap) == mf.floor_elements(dataclasses.replace(snap))  # a fresh object's own listing
    assert forms & {step for step, *_ in mf.floor_elements(snap)}


def _near_even_plan(root, monkeypatch, window, tail=61, owner=5199, pad=2, shift=1, identity=0, skills=None):
    """A small real start whose note's label sits within a token of its receipt clause, so each host step's own bytes
    can change whether the label saves: the whole request rounds differently beside every new address. ``identity``
    pads the core and ``skills`` sizes that host section (by default its form saves about 300 tokens)."""
    lane = [syn.spoken(i, 'ouroboros', 300) for i in range(2)]
    lane.append({**syn.spoken(90, 'human', owner), 'owner_side': True, 'carried': False})
    room = syn.room('1', lane1=lane)
    room['notes'] = [{'id': 'note-here-0', 'date': '2026-09-02', 'role': 'root', 'text': 'Where this stands. ' + 'x' * tail}]
    snap = syn.snapshot(room_facts=room, story=syn.pages(2, 300), other_conversations=False)
    runtime = HostSection('runtime', '## runtime\n\n' + 'o' * (1600 + pad), '## runtime\n\nOperative.' + 'q' * shift)
    skills = HostSection('installed_skills', '## skills\n\n' + 's' * (1200 + pad if skills is None else skills),
                         '## skills\n\nPurpose.')
    index = HostSection('knowledge_index', '## knowledge\n\n' + 'k' * 2400, '## knowledge\n\nOutline.')
    captured = cf.ContextCore(base_prompt='SYSTEM', bible_md='BIBLE', body_map='# Architecture', development_md='',
        semi_stable_text='IDENTITY' + 'i' * identity, dynamic_text='\n\n'.join((runtime, skills)),
        dynamic_head_text=index, dynamic_sections=(runtime, skills), dynamic_head_sections=(index,),
        user_content_json=json.dumps('Continue.'), section_root=str(root), section_task_id='task-1',
        memory_view=canonical_view(snap))
    monkeypatch.setattr(cf, '_route_calibration_ratio', lambda *a, **kw: 1.0)
    monkeypatch.setattr(cf, 'main_output_reserve_tokens', lambda **kw: 2000)
    evidence = SimpleNamespace(route_fp='synthetic-route', status='confirmed', stale=False, window_tokens=window, source='synthetic')
    return cf.build_context_fit_plan(SimpleNamespace(drive_root=root), captured, {'id': 'task-1', '_is_direct_chat': True},
        preferred_mode='low', route_resolver=lambda *a, **kw: ({'provider': 'test', 'model': 'synthetic'}, evidence))


def _hosts(plan):
    return [(row['section_id'], row.get('start_room', False))
            for row in plan.projection(plan.initial_mode).memory_facts.get('host_sections_addressed', ())]


@pytest.mark.parametrize('window,shape,hosts,probes_count,walk_forms', [
    # Version 2's receipt and physical forms move the old break-even windows.
    (4765, {}, [('runtime', False), ('installed_skills', False)], 4, 1),
    (5002, {}, [('runtime', False), ('installed_skills', True)], 3, 1),
    # The resident Body Map (26.11.2026) renders this core's '# Architecture' shorter than the old book block did: the
    # same break-even moved from 4045 to the 3,680-3,914 band.
    (3800, {'tail': 63, 'owner': 1600, 'pad': 0, 'shift': 0},
     [('runtime', False), ('installed_skills', False)], 4, 1),
])
def test_each_host_address_walks_its_own_shortest_forms(tmp_path, monkeypatch, window, shape, hosts, probes_count, walk_forms):
    """A real start, near the label's break-even: which forms are shortest changes between one frame's host steps. The
    frame walks once, then re-prices that level beside each new host form: a re-price that misses the window walks
    again, beside its own host forms, and chooses other forms; one that fits (the index stays whole) walks no more. A tie
    within a token takes the whole request's two measures, and a walk that measures every optional form whole chooses
    exactly the same at every probe."""
    render, probes = mf.render_view_for_mode, []

    def recorded(*args, **kwargs):
        result = render(*args, **kwargs)
        if kwargs.get('shortest') or kwargs.get('level') is not None:
            probes.append(('walk' if kwargs.get('level') is None else 're-price', kwargs['mode'],
                           mf.kept_level(args[0], result.facts).addressed, result.room))
        return result

    monkeypatch.setattr(mf, 'render_view_for_mode', recorded)
    settled = _near_even_plan(tmp_path / 'settled', monkeypatch, window, **shape)
    assert _hosts(settled) == hosts
    assert settled.projection(settled.initial_mode).memory_facts['floor']['steps'] == {
        'F2': 2, 'F5': 2, 'F5a': 1}
    walks = {str(forms) for kind, _mode, forms, _room in probes if kind == 'walk'}
    assert [kind for kind, *_ in probes] == (['walk', 're-price', 'walk', 're-price'] if probes_count == 4
                                            else ['walk', 're-price', 're-price'])
    assert len(walks) == walk_forms  # each repeated walk prices its own host frame
    chosen, probes[:] = list(probes), []
    _drawn_prices(monkeypatch)  # the control: every level priced by drawing it
    measured = _near_even_plan(tmp_path / 'measured', monkeypatch, window, **shape)
    assert probes == chosen and measured.initial_mode == settled.initial_mode
    for mode in mf.MODES:
        assert measured.projection(mode).system_content_json == settled.projection(mode).system_content_json
        assert measured.projection(mode).memory_facts == settled.projection(mode).memory_facts


@pytest.mark.parametrize('window,probes,hosts', [
    # This boundary crosses the receipt's owner-only clause after host reduction:
    # the longer receipt needs another walk, then the index must outline too.
    # (11,394 before the resident Body Map shortened this core's governance block: the band now ends at 11,232.)
    (11_220, ['walk', 're-price', 'walk', 're-price', 'walk'],
     [('runtime', False), ('installed_skills', False), ('knowledge_index', False)]),
    # With this larger window the second re-price fits and the index stays whole.
    (11_444, ['walk', 're-price', 're-price'], [('runtime', False), ('installed_skills', True)]),
])
def test_a_host_step_that_grows_the_receipt_walks_the_shortest_view_again(tmp_path, monkeypatch, window, probes, hosts):
    """Astra's counterexample (R2 11(i)) on a real start: a fit proven beside one host form is proven again beside the
    next. After the runtime step the walk's level fits under its receipt; when the next step makes that receipt longer
    the re-price misses, the frame walks again and the index outlines for the physical window. Kept as proven, the fit
    would leave the index whole beside a request the window cannot hold."""
    render, seen = mf.render_view_for_mode, []

    def recorded(*args, **kwargs):
        if kwargs.get('shortest') or kwargs.get('level') is not None:
            seen.append('walk' if kwargs.get('level') is None else 're-price')
        return render(*args, **kwargs)
    monkeypatch.setattr(mf, 'render_view_for_mode', recorded)
    plan = _near_even_plan(tmp_path, monkeypatch, window, identity=26_680, skills=290)
    assert seen == probes and _hosts(plan) == hosts


def test_a_shortest_walk_walks_again_only_when_its_level_no_longer_fits(tmp_path, monkeypatch):
    """Owner shape at 92K: Max and Low cannot hold even their least request, so neither walks (Max prices its ordinary
    memory and, for the gate's need it prints, its shortest telling; in Low the Map steps unpriced like every form
    there); Nano walks once, then at each of its next host forms re-prices that level, misses the window (even its
    shortest view does not fit) and walks again. The Body Map takes its own test in its place among them (BIBLE P1):
    my tellings priced twice beside it, with the work's room and against the window alone; neither fits, so it steps
    to its parts before the index outlines, without a walk of its own. Every host form still ends addressed."""
    render, probes = mf.render_view_for_mode, []

    def recorded(*args, **kwargs):
        if kwargs.get('shortest') or kwargs.get('level') is not None:
            probes.append(('walk' if kwargs.get('level') is None else 're-price', kwargs['mode']))
        return render(*args, **kwargs)

    monkeypatch.setattr(mf, 'render_view_for_mode', recorded)
    plan = scale.build(tmp_path, monkeypatch)
    assert plan.initial_mode == 'nano'
    again = [('re-price', 'nano'), ('walk', 'nano')]
    assert probes == [('re-price', 'max')] * 2 + [('walk', 'nano')] + again * 3 + [('re-price', 'nano')] * 2 + again, (
        ' '.join(f"{a}:{m}" for a, m in probes))
    assert [row['section_id'] for row in plan.projection('nano').memory_facts['host_sections_addressed']] == [
        'runtime', 'installed_skills', 'subagents', 'body_map', 'knowledge_index']


@pytest.mark.parametrize("step, target, outlined", [
    ("floor", 12_500, []), ("floor", 25_000, ["knowledge_index"]),  # slack alone / a measured excess
    ("floor", None, []), ("memory_rest", None, ["knowledge_index"]),  # unknown: first pass / after a further refusal
])
def test_the_slack_alone_never_outlines_the_knowledge_index(tmp_path, monkeypatch, step, target, outlined):
    """BIBLE P1, both directions, on the real floor (review 06.11): when the measured excess is paid and only the
    return-after-fold slack remains, memory and ordinary host forms pay it and the index stays whole; a measured
    excess the host forms cannot pay outlines it. Against an unknown target the first pass outlines nothing; memory's
    rest after a further refusal may."""
    from ouroboros import loop, loop_model_call as lmc

    index = HostSection("knowledge_index", "## knowledge\n\n" + "k" * 10000, "## knowledge\n\nOutline.")
    core = cf.ContextCore(base_prompt="SYSTEM", bible_md="BIBLE",
        body_map="# Architecture", development_md="", semi_stable_text="IDENTITY", dynamic_text="", dynamic_head_text=index,
        dynamic_sections=(), dynamic_head_sections=(index,),
        user_content_json=json.dumps("Continue."), section_root=str(tmp_path), section_task_id="slack-probe")
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *a, **kw: 1.0)
    monkeypatch.setattr(cf, "main_output_reserve_tokens", lambda **kw: 2000)
    evidence = SimpleNamespace(route_fp="probe", status="confirmed", stale=False, window_tokens=100000, source="synthetic")
    plan = cf.build_context_fit_plan(SimpleNamespace(drive_root=tmp_path), core,
        {"id": "slack-probe", "_is_direct_chat": True}, preferred_mode="max",
        route_resolver=lambda *a, **kw: ({"provider": "test", "model": "synthetic"}, evidence))
    initial = plan.projection(plan.initial_mode)
    assert not initial.memory_facts.get("host_sections_addressed")
    # The reply reserve this plan holds and no required book: the fields the retry's bound reads once a Main clock row
    # is pending (#4818), as the real measurement of this view states them.
    fit = SimpleNamespace(measurement=SimpleNamespace(capacity_total_tokens=100000, measurement_density=1.0,
        reprojection_input_tokens=None, estimated_input_tokens=initial.calibrated_tokens,
        capacity_deficit_tokens=0, route_fp="probe", response_reserve_tokens=2000, required_book_tokens=0))
    ctx = SimpleNamespace(context_fit_plan=plan, active_context_mode=plan.initial_mode,
        tools=SimpleNamespace(_ctx=SimpleNamespace()), tool_schemas=[], accumulated_usage={},
        messages=[initial.system_message(), {"role": "user", "content": "Continue."}],
        task_id="slack-probe", event_queue=None, drive_logs=tmp_path, round_idx=1)
    monkeypatch.setattr(loop, "_measure_round_main_fit", lambda *a, **kw: fit)
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *a, **kw: None)
    # The floor prices the candidate's refreshed facts row before it spends the slack; at this constant measure it is free.
    monkeypatch.setattr("ouroboros.loop_messages.append_context_facts",
                        lambda call, **_kw: call.messages.append({"role": "user", "content": "Facts."}) or True)
    lmc._apply_refusal_step(ctx, step, fit, target, 12_500)  # a known target holds the 12,500 slack
    hosts = ctx.context_fit_plan.projection(ctx.active_context_mode).memory_facts.get("host_sections_addressed", [])
    assert [row["section_id"] for row in hosts] == outlined


def test_a_lower_mode_names_its_cause_from_the_plans_own_start_facts(tmp_path, monkeypatch):
    """``context_measurement.mode_cause`` reads why a candidate renders below the owner's mode from the plan alone:
    a start the window lowered because memory crowded its Max room is ``memory``; a Max start renders no cause; a
    lower mode the task took after a Max start is ``after_start``. The physical context carries both facts."""
    from ouroboros.context_measurement import measure_main_fit, mode_cause

    def plan_at(window):
        return scale.build(tmp_path, monkeypatch, window=window)

    held, crowded = plan_at(1_000_000), None
    for window in (300_000, 200_000, 150_000, 120_000, 100_000, 92_000):
        candidate = plan_at(window)
        if candidate.initial_mode == 'low' and mf.crowded_by_memory(
                candidate.projection('low').memory_facts.get('max_room')):
            crowded = candidate
            break
    assert held.initial_mode == 'max' and crowded is not None
    assert mode_cause(crowded, 'low') == 'memory' and mode_cause(held, 'max') == ''
    assert mode_cause(held, 'low') == 'after_start' and mode_cause(crowded, 'nano') == 'after_start'
    # A Max start whose window was not known (``unmeasured``) lowered nothing: it is no cause the usage ledger accepts,
    # even beside an owner's mode that differs from the start's (a carried plan), and a lower mode after it is after_start.
    unmeasured = dataclasses.replace(held, start=('max', 'unmeasured'))
    assert mode_cause(unmeasured, 'max') == '' and mode_cause(unmeasured, 'low') == 'after_start'
    assert mode_cause(dataclasses.replace(unmeasured, preferred_mode='low'), 'max') == 'after_start'
    disposition = measure_main_fit(crowded, crowded.messages_for('low'), scale.tools(), profile='task_local_low',
                                   rendered_mode='low', round_id='e:round:1')
    physical = cf._physical_context_for_fit(disposition)
    assert (physical.preferred_mode, physical.rendered_mode, physical.mode_cause) == ('max', 'low', 'memory')
    # The start is its own fact (``ContextFitPlan.start``): a route rebind that lowers a Max start for a smaller
    # window (``initial_mode`` follows that selection) is a lower mode taken after the start; a Low start narrowed
    # again keeps its start's cause.
    assert held.start == ('max', '') and crowded.start == ('low', 'memory')
    # Owner shape: the rebind keeps Max down to about 141K and Low holds only a few thousand tokens below it, now that
    # the Map's parts save little (whole books beside chapter maps once gave Low a wide band); walk down to it.
    for window in range(150_000, 100_000, -1_000):  # as ``loop_model_call`` rebinds: the new record
        record = plan_at(window).window_record
        rebound = dataclasses.replace(held, window_record=record, window_tokens=record.total_equivalent).reproject_for_route(
            window_tokens=record.total_equivalent, known_window=True, ratio=1.0, output_reserve=held.output_reserve_tokens,
            tool_schemas=scale.tools(), start_mode='max', current_messages=held.messages_for('max'))
        if rebound.initial_mode == 'low':
            break
    assert rebound.initial_mode == 'low' and rebound.start == held.start
    assert (rebound.projection('low').memory_facts.get('floor') or {}).get('mode_switch')  # the rebind's own switch
    assert mode_cause(rebound, 'low') == 'after_start'
    narrowed = crowded.reproject_for_route(
        window_tokens=crowded.window_tokens, known_window=True, ratio=1.0, output_reserve=crowded.output_reserve_tokens,
        tool_schemas=scale.tools(), start_mode='low', refused_tokens=2_000, current_messages=crowded.messages_for('low'))
    assert narrowed.initial_mode == 'low' and mode_cause(narrowed, 'low') == 'memory'


def _a_childs_views(sent=3):
    """A parent's view of twelve placed pages whose first ``sent`` it shows by pointer, and the default child it
    schedules, holding that level of my story (``story_floor_of``); the pages carry no lead rule, so a cut of the
    child's own walk is an opening, an emergency. The last record is an account of the first page: the child's view
    is also given as a selection's capture tells that page by the account."""
    story = syn.placed_pages(12, 3_000)
    for page in story:
        page.pop('lead_rule')
    story[-1].update(kind='account', selection='selection-001', signer='root', written='2026-09-01',
                     sources=[{'id': story[0]['id'], 'revision': story[0]['id'], 'revision_known': True}])
    parent = syn.snapshot(story=story)
    level = mf._elements(parent).level({('F5', page['id']) for page in story[:sent]})
    child = dataclasses.replace(syn.snapshot(role='child', story=story),
                                story_floor=mf.carried_story_floor(mf.story_floor_of(syn.held_plan(parent, level), 'max')))
    told = dataclasses.replace(child, story=[{**entry, 'told_by': story[-1]['id']} if entry['id'] == story[0]['id']
                                             else entry for entry in child.story])
    return parent, child, told


def _reduced_forms(plan):
    """The reduced forms its floor note names, as a plan's start sends them."""
    text = '\n\n'.join(block['text'] for block in plan.messages_for(plan.initial_mode)[0]['content'])
    return next(line for line in text.splitlines() if 'Reduced forms — ' in line)


def test_a_childs_floor_note_names_its_parents_forms_apart_and_its_floor_fact_keeps_that_count(tmp_path, monkeypatch):
    """Astra W3-A1: a default child's floor note names the forms its parent sent apart and files none of them as an
    emergency of its own. Its floor fact counts the lines its view shows (``forms``, by kind as for every view) and
    keeps the note's own count beside them (``note_forms``): the parent's forms in a bin of their own and, for a child
    with no cut of its own, no emergency."""
    _parent, child, _told = _a_childs_views()
    roomy = scale.build(tmp_path, monkeypatch, window=1_000_000, snap=child)
    assert ('Reduced forms — sent by my parent: story pointers: 3 lines/3 sources; my telling: none; host facts: none; '
            'emergency without my telling: none.') in _reduced_forms(roomy)
    floor = roomy.projection(roomy.initial_mode).memory_facts['floor']  # the fact counts the lines the view shows
    assert floor['forms']['emergency'] == {'story pointers': {'lines': 3, 'sources': 3}} and 'sent' not in floor['forms']
    assert floor['note_forms']['sent'] == floor['forms']['emergency'] and floor['note_forms']['emergency'] == {}


def test_a_childs_own_cut_reads_the_same_in_its_floor_note_and_its_floor_fact(tmp_path, monkeypatch):
    """Beside the forms its parent sent, a cut the child's own walk takes (the window's opening of a page here) is an
    emergency of its own: the floor note of each start, the child's and the one a selection telling a page its parent
    sent gives, files exactly it under "emergency without my telling", with the same numbers as that start's floor
    fact keeps beside its visible count (``note_forms``), and the parent's pointers apart."""
    from ouroboros.memory_form_facts import forms_text

    _parent, child, told = _a_childs_views()
    starts = {name: scale.build(tmp_path, monkeypatch, window=100_000, snap=view)
              for name, view in (('now', child), ('with this selection', told))}
    for name, start in starts.items():
        floor = start.projection(start.initial_mode).memory_facts['floor']
        note, own = _reduced_forms(start), forms_text(floor['note_forms'], ('emergency',))
        assert 'story openings' in own and 'story pointers' not in own, (name, own)
        assert f'{own}. Read sources' in note and 'sent by my parent: story pointers: ' in note, (name, own, note)


def test_an_integrating_views_floor_fact_counts_the_level_its_start_holds_as_before(tmp_path, monkeypatch):
    """A view no parent's level started (here the integrating parent of the same story, under the same window) keeps
    its floor fact on the level its start holds, counted whole (``form_counts``) as before, with no ``note_forms``."""
    parent, _child, _told = _a_childs_views()
    plain = scale.build(tmp_path, monkeypatch, window=100_000, snap=parent)
    shown = plain.projection(plain.initial_mode).memory_facts
    forms = shown['floor']['forms']
    assert forms['emergency'] and forms == mf.form_counts(parent, mf.kept_level(parent, shown))
    assert 'note_forms' not in shown['floor']


def test_a_childs_floor_fact_counts_the_lines_its_view_shows_beside_its_floor_notes_count(tmp_path, monkeypatch):
    """Astra W4-A1: where the child's own walk lists pages its parent sent by pointer, its view shows one list holding
    all of them and no pointer line. The floor fact's ``forms`` counts those visible lines and sources, as for every
    view (``form_counts`` of the level its start holds); the floor note's count, its parent's forms apart, stands
    beside it as ``note_forms`` (``floor_forms``, the count the note prints)."""
    _parent, child, _told = _a_childs_views()
    start = scale.build(tmp_path, monkeypatch, window=90_000, snap=child)
    shown = start.projection(start.initial_mode).memory_facts
    floor, level = shown['floor'], mf.kept_level(child, shown)
    assert floor['forms'] == mf.form_counts(child, level) and floor['note_forms'] == mf.floor_forms(child, level)[1]
    opening = {'story openings': {'lines': 2, 'sources': 1}}  # my account, which goes no lower than its opening
    assert floor['forms']['emergency'] == {'story lists': {'lines': 1, 'sources': 11}, **opening}, floor['forms']
    assert floor['note_forms']['sent'] == {'story pointers': {'lines': 3, 'sources': 3}}, floor['note_forms']
    assert floor['note_forms']['emergency'] == {'story lists': {'lines': 1, 'sources': 8}, **opening}, floor['note_forms']


# ---- pieces of the view: each local form priced once, only the price stays, and a level costs what its text costs ------


def _snapshot() -> mv.MemoryViewSnapshot:
    lane = []
    for i in range(40):
        kind = "human" if i % 5 == 0 else "ouroboros"
        lane.append({**syn.spoken(i, kind, 200 + i), "owner_side": kind == "human", "carried": bool(i % 10)})
    room = syn.room("1", lane1=lane, lane2=12, notes=3, under=2)
    groups = [syn.conversation(i, notes=i % 3 == 0, words=4 if i % 4 else 2, word_chars=80, owner=i % 7 == 0)
              for i in range(12)]
    return syn.snapshot(room_facts=room, conversations=groups, story=syn.pages(12, 300) + syn.pointers(4, 3), mark_count=2)


def _levels(snapshot: mv.MemoryViewSnapshot, count: int = 25) -> list:
    table, rnd = mf._elements(snapshot), random.Random(11)
    pairs = [(step, ident) for step, ids in table.ids.items() for ident in ids]
    levels = [mv.FULL_VIEW]
    for _ in range(count):
        taken = set(rnd.sample(pairs, rnd.randint(1, len(pairs))))
        taken -= {("F5l", i) for i in table.ids.get("F5l", ()) if ("F5", i) in taken}
        for form, priors in mf._LIST_FORMS.items():
            if not any(step in priors for step, _ in taken):
                taken -= {(form, i) for i in table.ids.get(form, ())}
        levels.append(table.level(taken))
    return levels


def _priced(snapshot: mv.MemoryViewSnapshot, gone, piece=None) -> list:
    """Each part of ``## Other conversations`` at ``gone`` through the snapshot's pieces, or through another ``piece``."""
    return conversations.pieces(list(snapshot.conversations), gone, piece or snapshot.piece)


def _costs_as_drawn(snapshot: mv.MemoryViewSnapshot, gone) -> bool:
    prices = _priced(snapshot, gone)
    text = syn.conversations_text(dataclasses.replace(snapshot).conversations, gone)
    return sum(prices) + 4 * (len(prices) - 1) == mv.json_chars(text)  # JSON spells the blank line in four characters


def test_conversation_pieces_price_the_drawn_text_at_every_level():
    """The price of ``## Other conversations`` by its pieces is what its text costs, at any level: a group's key that
    forgets something its form reads would answer another level's price here."""
    snapshot = _snapshot()
    for level in _levels(snapshot):
        assert _costs_as_drawn(snapshot, dict(level.addressed))


def test_a_repeated_level_makes_no_new_piece_and_a_new_form_makes_only_its_own():
    """Inside a measured window a group's form is rendered once per key: pricing the same level again adds no piece,
    a level that changes one group's form makes only that group's new piece, and nothing repeats."""
    snapshot, level_gone = _snapshot(), {"F6w": []}
    with measured_sections():
        _priced(snapshot, level_gone)
        first = section_spans()["work"]["view_pieces"]
        _priced(snapshot, level_gone)
        assert section_spans()["work"]["view_pieces"] == first
        word = snapshot.conversations[0]["rooms"][0]["words"][0]["id"]
        _priced(snapshot, {"F6w": [word]})
        work = section_spans()["work"]
    assert work["view_pieces"] == first + 1 and not work.get("view_pieces_again")


def test_without_the_memo_the_counter_names_the_repeat():
    """The guard's other direction: pricing the same forms through a piece that keeps nothing counts them again."""
    from ouroboros.context_timing import counted

    snapshot = _snapshot()

    def unkept(key, make):
        counted("view_pieces", key=(id(snapshot), key))
        return mv.json_chars(make())

    with measured_sections():
        _priced(snapshot, {}, unkept)
        _priced(snapshot, {}, unkept)
        work = section_spans()["work"]
    assert work["view_pieces_again"] == work["view_pieces"] / 2


def test_pieces_never_reach_the_snapshot_s_canonical_form():
    """The memo is a non-field attribute: the snapshot's JSON and equality do not see it, a replaced snapshot has its own."""
    snapshot = _snapshot()
    before = mv.snapshot_json(snapshot)
    _priced(snapshot, {})
    assert mv.snapshot_json(snapshot) == before and "_pieces" in snapshot.__dict__
    assert "_pieces" not in dataclasses.replace(snapshot).__dict__


def test_a_snapshot_keeps_the_price_of_a_form_and_no_text():
    """After a level is walked and delivered the snapshot holds a number per form it priced: no text of a form the
    floor priced and left (the walk prices far more forms than it delivers) outlives its price."""
    snapshot = _snapshot()
    level = mf.fit_memory_view(snapshot, {"margin": 0, "physical": 0, "budget": None})
    fit = mf.ViewFit(snapshot, level, "", {})
    assert fit.story and fit.room
    held = snapshot.__dict__["_pieces"]
    assert len(held) > 2 and all(isinstance(price, int) for price in held.values()), held


@pytest.mark.parametrize("lined, counted", [(0, False), (1, False), (2, True)])
def test_the_counted_rung_and_the_group_lines_cost_their_drawn_text(lined, counted):
    """The last rung's block and the group lines are pieces too: their prices are the drawn text's."""
    snapshot = _snapshot()
    keys = [group["key"] for group in snapshot.conversations][:lined]
    assert _costs_as_drawn(snapshot, {**({"F6g": keys} if keys else {}), **({"F6a": ["conversations"]} if counted else {})})


@pytest.mark.parametrize("note", ["", "### Physical floor\nThis view keeps \"quotes\" and a \\ backslash."])
def test_a_level_is_priced_by_its_pieces_exactly_as_its_drawn_text(note):
    """The price of a level is the sum of its pieces and the separators that join them: at any level, with or without the
    floor note, ``story_chars`` and ``room_chars`` are the JSON characters of the texts a snapshot without pieces draws.
    A piece whose key forgets a step its text reads answers another level's price here."""
    snapshot = _snapshot()
    fresh = dataclasses.replace(snapshot)
    for level in _levels(snapshot):
        assert mv.story_chars(snapshot, level) == mv.json_chars(mv.render_story(fresh, level))
        assert mv.room_chars(snapshot, level, floor_note=note) == mv.json_chars(mv.render_room(fresh, level, floor_note=note))


def _story_level(**steps) -> mv.FloorLevel:
    return mv.FloorLevel(tuple((step, tuple(ids)) for step, ids in steps.items() if ids))


def _quoted_pages():
    pages = syn.placed_pages(6, 1200)
    pages[1].pop("lead_rule")
    for i, page in enumerate(pages):
        page["quotes"] = [
            {"speaker": speaker, "address": syn.spoken(i * 3 + n, speaker, 50)["address"],
             "text": f'Quote {i}/{n}: "Keep this"\n\tКириллица 😀\\path' + "!" * (i + n)}
            for n, speaker in enumerate(("human", "ouroboros", "human"))
        ]
    return pages


def test_partial_story_fit_does_not_rebuild_unchanged_records(monkeypatch):
    """A real fit keeps some pages whole. Pricing its successive levels must not draw those pages again."""
    from collections import Counter

    pages = _quoted_pages()
    snapshot = syn.snapshot(story=pages)
    control = dataclasses.replace(snapshot)
    leads = _story_level(F5l=[page["id"] for page in pages if "lead_rule" in page])

    def drawing_price(level):
        return mf.view_tokens(mv.render_story(control, level)) + mf.view_tokens(mv.render_room(control, level))

    bound = (drawing_price(mv.FULL_VIEW) + drawing_price(leads)) // 2
    allowances = {"physical": bound}
    expected = mf.fit_memory_view(control, allowances, measure=drawing_price)
    assert 0 < len(dict(expected.addressed)["F5l"]) < len(dict(leads.addressed)["F5l"])
    assert drawing_price(expected) <= bound < drawing_price(mv.FULL_VIEW)

    # Listing prices the alternative forms once. Count only the work the walk adds to that listing.
    mf.degradable_elements(snapshot)
    pages_drawn, levels_drawn = Counter(), []
    record, story = mv._page_lines, mv._story_text

    def counted_record(entry, *args, **kwargs):
        pages_drawn[entry["id"]] += 1
        return record(entry, *args, **kwargs)

    def counted_story(*args, **kwargs):
        levels_drawn.append(args[1])
        return story(*args, **kwargs)

    monkeypatch.setattr(mv, "_page_lines", counted_record)
    monkeypatch.setattr(mv, "_story_text", counted_story)
    assert mf.fit_memory_view(snapshot, allowances) == expected
    assert pages_drawn == Counter(page["id"] for page in pages), pages_drawn
    assert not levels_drawn, "pricing drew an entire story level"
    assert mv.render_story(snapshot, expected) == mv.render_story(control, expected)
    assert len(levels_drawn) == 2  # the spy also sees real delivery, on both snapshots


def _quoted_levels(pages):
    whole, opening, lead, addressed, listed, _ = [p["id"] for p in pages]
    return (mv.FULL_VIEW,
            _story_level(F7=(f"quote:{whole}:0",)),
            _story_level(F5l=(opening, lead), F5=(addressed,)),
            _story_level(F5l=(opening, lead), F5=(addressed, listed), F5a=("story",),
                         F7=(f"quote:{whole}:2", f"quote:{listed}:0")),
            _story_level(F5=(listed,), F5a=("story",), F7=(f"quote:{listed}:2",)),
            mv.FULL_VIEW)


def test_story_holding_prices_the_rendered_records_and_list_without_headings():
    from ouroboros.memory_form_facts import holding_room

    pages = _quoted_pages()
    snapshot = syn.snapshot(story=pages)
    for level in _quoted_levels(pages):
        per_page, listed = [], []

        def part(lines, kind="framing", sources=(), form="whole", room_id=None):
            if kind == "story_record":
                per_page.append(lines if form == "whole" else lines[1:])
            elif kind == "story_records":
                listed.extend(lines[2:])  # the count line, not the heading that introduces it
            elif kind == "story_quotes":
                listed.extend(lines)
            return lines

        rendered = mv.render_story(dataclasses.replace(snapshot), level, part=part)
        assert mv.story_chars(snapshot, level) == mv.json_chars(rendered)
        # A holding receipt rounds each ungrouped record and the entire list independently of the block.
        expected = [sum((mv.json_chars("\n".join(lines)) + 5) // 4 for lines in units)
                    for units in (per_page, [listed] if listed else [])]
        totals = holding_room(snapshot, level)["tokens"]
        assert [totals.get(kind, 0) for kind in ("pages without part", "story lists")] == expected, level


@pytest.mark.parametrize("holding_first", [False, True], ids=["story", "holding"])
def test_cold_whole_story_formats_and_escapes_each_selected_quote_once(monkeypatch, holding_first):
    from collections import Counter

    from ouroboros import memory_view_account, memory_view_parts
    from ouroboros.memory_form_facts import holding_room

    page = _quoted_pages()[0]
    snapshot = syn.snapshot(story=[page])
    omit = f"quote:{page['id']}:0"
    cases = [(_story_level(F7=(omit,)), {omit}, page["quotes"][1:]), (mv.FULL_VIEW, set(), page["quotes"])]
    quote_line, escape = mv.quote_line, mv.json_chars
    quote_lines = {quote_line(quote) for quote in page["quotes"]}
    oracles = [(level, escape(mv.render_story(snapshot, level)), mf.view_tokens("\n".join(mv._page_lines(page, gone))),
                Counter(map(quote_line, selected))) for level, gone, selected in cases]
    formatted, escaped = Counter(), Counter()

    def format_quote(quote):
        line = quote_line(quote)
        formatted[line] += 1
        return line

    def escape_text(text):
        if text in quote_lines:
            escaped[text] += 1
        return escape(text)

    monkeypatch.setattr(memory_view_account, "quote_line", format_quote)
    monkeypatch.setattr(memory_view_parts, "quote_line", format_quote)
    monkeypatch.setattr(mv, "json_chars", escape_text)
    for level, chars, held, expected in oracles:
        checks = ((lambda: mv.story_chars(snapshot, level), chars),
                  (lambda: holding_room(snapshot, level)["tokens"]["pages without part"], held))
        for price, value in reversed(checks) if holding_first else checks:
            assert price() == value
            assert formatted == escaped == expected


def test_story_runs_price_draws_with_accounts_tellings_and_retold_rooms():
    """Simultaneous changes in grouped records and quotes leave the other runs' prices exact."""
    snapshot = _composition_snapshot()
    quoted = _quoted_pages()
    pages = {entry["id"]: entry for entry in snapshot.story}
    for page in quoted:
        pages[page["id"]]["quotes"] = page["quotes"]
    pages["page-004"].update(kind="part")
    pages["page-005"].update(kind="telling", scope="conversation")
    fresh = dataclasses.replace(snapshot)
    old_room = next(entry["room_id"] for entry in snapshot.story if entry["kind"] == "legacy")
    for level in _quoted_levels(quoted):
        for variant in (level, mv.FloorLevel((("F3", (old_room,)), *level.addressed))):
            assert mv.story_chars(snapshot, variant) == mv.json_chars(mv.render_story(fresh, variant)), variant
    inactive = dataclasses.replace(snapshot, store_status={"state": "importing", "reason": 'Waiting for "archive".\n'})
    assert mv.story_chars(inactive) == mv.json_chars(mv.render_story(inactive))


def test_holding_receipt_prices_partial_unread_conversation_as_drawn(monkeypatch):
    """An F6w cut replaces only its unread words. Round the remaining whole rows as one joined unit."""
    from collections import Counter

    from ouroboros.memory_form_facts import holding_room

    group = syn.conversation(1, words=3)
    remote = group["rooms"][0]
    words = remote["words"]
    for n, (word, size) in enumerate(zip(words, (400, 104, 104))):
        prefix = f'{word["head"]} "{n}" \\path '
        line = prefix + "x" * (size - mv.json_chars(prefix))
        word.update(line=line, text=line.removeprefix(word["head"] + " "), author="Sasha")
        word["chars"] = len(word["text"])
        assert mv.json_chars(line) == size
    remote["facts"].update(mine=0, task_facts=0, chars=sum(word["chars"] for word in words))
    snapshot = syn.snapshot(conversations=[group])
    before = mv.snapshot_json(snapshot)
    oracle = {}
    whole_kind, folded_kind = "unread words in other conversations", "unread host facts"

    # The first folded row also introduces a shared reader in the room header. Price legal views, not the fit walk.
    for cut, whole_tokens in ((0, 154), (1, 53), (3, 0)):
        folded, whole = words[:cut], words[cut:]
        level = mv.FloorLevel((("F6w", tuple(word["id"] for word in folded)),)) if folded else mv.FULL_VIEW
        emitted = {"conversation_row": [], "conversation_unread": []}
        addresses = {kind: [] for kind in emitted}

        def part(lines, kind="framing", sources=(), form="whole", room_id=None):
            if kind in emitted:
                assert room_id == remote["room_id"]
                assert form == ("whole" if kind == "conversation_row" else "host_fact")
                emitted[kind].extend(lines)
                addresses[kind].extend(word["address"] for word in sources)
            return lines

        room = mv.render_room(snapshot, level, part=part)
        assert emitted["conversation_row"] == [word["line"] for word in whole]
        # Two 104-character escaped lines cost 53 together; rounding separately or appending LF costs 54.
        assert mf.view_tokens("\n".join(emitted["conversation_row"])) == whole_tokens
        assert len(emitted["conversation_unread"]) == bool(folded)
        totals, readers = {}, {}
        for kind, members, drawn in ((whole_kind, whole, "conversation_row"),
                                     (folded_kind, folded, "conversation_unread")):
            assert addresses[drawn] == [word["address"] for word in members]
            if members:
                reader = (f"memory_read(room_id='{remote['room_id']}', rows=true, "
                          f"from='{members[0]['address']}', to='{members[-1]['address']}')")
                text = "\n".join(emitted[drawn])
                assert text in room
                totals[kind] = mf.view_tokens(text)
                readers[f"{kind}, {group['label']}: {reader}"] = totals[kind]
        oracle[cut] = level, totals, readers

    escaped, json_chars = Counter(), mv.json_chars
    row_lines = [word["line"] for word in words]

    def counted(text):
        if text in row_lines:
            escaped[text] += 1
        return json_chars(text)

    monkeypatch.setattr(mv, "json_chars", counted)
    # Price only the two survivors first; the all-folded view adds no raw scans, and the full view adds one.
    for step, cut in enumerate((1, 3, 0, 1)):
        level, totals, readers = oracle[cut]
        held = holding_room(snapshot, level)
        assert held["tokens"] == totals
        assert len(held["largest"]) == len(readers)
        assert {reader: tokens for tokens, reader in held["largest"]} == readers
        assert escaped == Counter(row_lines[1:] if step < 2 else row_lines)
    assert mv.snapshot_json(snapshot) == before


@pytest.mark.parametrize("first", [0, 1, 2], ids=["full-first", "F6g-first", "F6a-first"])
def test_holding_receipt_reuses_whole_untold_lengths_across_conversation_forms(monkeypatch, first):
    from ouroboros.memory_form_facts import holding_room

    group = syn.place(1, [("human", "Sasha", "", 1)] * 2)
    primary = group["rooms"][0]
    blank, secondary, other_blank, newline_only = [syn.conversation(i, words=n)["rooms"][0]
                                                  for i, n in ((2, 1), (3, 1), (4, 1), (5, 2))]
    group["rooms"] = [primary, blank, secondary, other_blank, newline_only]
    for room, sizes in ((primary, (113, 116)), (secondary, (115,)), (blank, (0,)),
                        (other_blank, (0,)), (newline_only, (0, 0))):
        for word, size in zip(room["words"], sizes):
            prefix = f'{word["head"]} "цитата" \\path\n\0'
            line = prefix + "x" * (size - mv.json_chars(prefix)) if size else ""
            text = line.removeprefix(word["head"] + " ")
            word.update(rank=1, line=line, text=text, chars=len(text))
            assert mv.json_chars(line) == size
    # A receipt's bounds are by captured position even when presentation order differs.
    primary["words"].reverse()
    snapshot = syn.snapshot(conversations=[group])
    before = mv.snapshot_json(snapshot)
    priced_rooms = (primary, secondary, newline_only)
    joined = ["\n".join(word["line"] for word in room["words"]) for room in priced_rooms]
    prefixes = [mf.view_tokens("\n".join(joined[:n])) for n in (1, 2, 3)]
    # 231, 348, 352 escaped chars: dropping LFs or rounding each room alone gives different prices.
    assert prefixes == [59, 88, 89]
    kind = "untold in other conversations"
    largest = []
    for room, price, previous in zip(priced_rooms, prefixes, (0, *prefixes[:-1])):
        ordered = sorted(room["words"], key=lambda w: w["pos"])
        largest.append([price - previous, f"{kind}, {group['label']}: memory_read(room_id='{room['room_id']}', "
                        f"rows=true, from='{ordered[0]['address']}', to='{ordered[-1]['address']}')"])

    json_chars, scans = mv.json_chars, []

    def counted(text):
        if text in joined:
            scans.append(text)
        return json_chars(text)

    monkeypatch.setattr(mv, "json_chars", counted)
    levels = [mv.FULL_VIEW, mv.FloorLevel((("F6g", ("all:" + group["key"],)),)),
              mv.FloorLevel((("F6a", (group["key"],)),))]
    for current in (first, (first + 1) % 3, (first + 2) % 3, first):
        held = holding_room(snapshot, levels[current])
        assert held == {"tokens": {kind: prefixes[-1]}, "without_lead": {}, "largest": largest,
                        "counts": {kind: {"conversations": 1, "counted_rows": 7 if current else 0}}}
        assert scans == joined  # The former path re-escapes all three pieces on the next form.
    assert mv.snapshot_json(snapshot) == before
    assert holding_room(dataclasses.replace(snapshot), levels[first]) == holding_room(snapshot, levels[first])
    assert scans == joined * 2


def test_holding_receipt_reuses_whole_host_and_owner_lengths_but_prices_f7_pointer(monkeypatch):
    from ouroboros.memory_form_facts import holding_room

    group = syn.place(1, [("host", "System", "", 1)] * 2 + [("human", "Owner", "", 1)] * 2)
    room = group["rooms"][0]
    words = room["words"]
    for i, word in enumerate(words):
        text = f'Keep "example {i}" \\path\nnext line.'
        word.update(owner_side=i >= 2, line=f'{word["head"]} {text}', chars=len(text))
    snapshot = syn.snapshot(conversations=[group])
    shortened = ("F6g", (group["key"],))
    levels = (mv.FULL_VIEW, mv.FloorLevel((shortened,)),
              mv.FloorLevel((shortened, ("F7", (words[2]["id"],)))))
    before = mv.snapshot_json(snapshot)
    full = [word["line"] for word in words]
    pointer = f'{words[2]["head"]} (words, {words[2]["chars"]} chars)'
    host_kind, owner_kind = "host notices in other conversations", "owner words in other rooms"
    oracle = []
    for level, lines in zip(levels, (full, full, [*full[:2], pointer, full[3]])):
        shown = []

        def part(text, kind="framing", sources=(), form="whole", room_id=None):
            if kind == "conversation_row":
                assert room_id == room["room_id"]
                shown.extend(zip(text, (word["address"] for word in sources), [form] * len(text)))
            return text

        mv.render_room(snapshot, level, part=part)
        assert shown == [(line, word["address"], "address" if line == pointer else "whole")
                         for line, word in zip(lines, words)]
        totals, readers = {}, {}
        for kind, left in ((host_kind, 0), (owner_kind, 2)):
            totals[kind] = mf.view_tokens("\n".join(lines[left:left + 2]))
            reader = (f"memory_read(room_id='{room['room_id']}', rows=true, "
                      f"from='{words[left]['address']}', to='{words[left + 1]['address']}')")
            readers[f"{kind}, {group['label']}: {reader}"] = totals[kind]
        oracle.append((totals, readers))

    joined = ["\n".join(full[:2]), "\n".join(full[2:]), "\n".join((pointer, full[3]))]
    json_chars, scans = mv.json_chars, []

    def counted(text):
        if text in joined:
            scans.append(text)
        return json_chars(text)

    monkeypatch.setattr(mv, "json_chars", counted)
    for i, (level, (totals, readers)) in enumerate(zip(levels, oracle)):
        held = holding_room(snapshot, level)
        assert held["tokens"] == totals
        assert held["counts"] == {owner_kind: {"conversations": 1}}
        assert len(held["largest"]) == len(readers)
        assert {reader: tokens for tokens, reader in held["largest"]} == readers
        assert scans == (joined[:2] if i < 2 else joined)
    assert mv.snapshot_json(snapshot) == before


def test_a_level_names_a_whole_story_exactly_when_it_names_no_story_step():
    """``story_is_whole`` reads the level alone, as ``render_story`` does: of F7 its story quotes count, a room row's
    address and a note's do not. A level it calls whole draws the whole story's text; no text is drawn to learn it."""
    snapshot = _snapshot()
    table = mf._elements(snapshot)
    story_step = next(step for step in mv.STORY_STEPS if table.ids.get(step))
    named = table.level({(story_step, table.ids[story_step][0])})
    rows = mv.FloorLevel(addressed=(("F7", ("a-room-row",)), ("F8", ("a-note",))))
    with measured_sections():
        assert mv.story_is_whole(mv.FULL_VIEW) and mv.story_is_whole(rows) and not mv.story_is_whole(named)
        assert not mv.story_is_whole(mv.FloorLevel(addressed=(("F7", ("quote:1",)),)))
        assert not section_spans()["work"].get("view_renders")
    assert mv.render_story(snapshot, rows) == mv.render_story(snapshot) != mv.render_story(snapshot, named)


def test_an_unactivated_snapshot_is_priced_without_the_floor_note():
    """Before activation the room is one line and the note is not added: the price says the same as the text."""
    snapshot = _snapshot()
    inactive = dataclasses.replace(snapshot, store_status={"state": "importing", "reason": "not yet"})
    assert mv.room_chars(inactive, mv.FULL_VIEW, floor_note="### Physical floor") == mv.json_chars(
        mv.render_room(inactive, mv.FULL_VIEW, floor_note="### Physical floor"))
    assert "### Physical floor" not in mv.render_room(inactive, mv.FULL_VIEW, floor_note="### Physical floor")


def test_a_view_fit_is_drawn_only_when_read():
    """A frame the fit walks away from is priced by its pieces, never drawn whole: ``ViewFit`` draws its texts on the
    first read."""
    snapshot = _snapshot()
    fit = mf.ViewFit(snapshot, mv.FULL_VIEW, "", {})
    with measured_sections():
        assert fit.story_chars and fit.room_chars
        assert not section_spans()["work"].get("view_renders")
        story, room = fit.story, fit.room
        assert section_spans()["work"]["view_renders"] == 2
    assert (story, room) == (mv.render_story(snapshot), mv.render_room(snapshot)) and fit.facts == {}


def _fact_of(plan):
    return plan.projection(plan.initial_mode).memory_facts.get("max_room") or {}


def test_a_start_builds_a_story_or_room_text_only_as_a_counted_piece_or_render(tmp_path, monkeypatch):
    """Price both blocks from runs; draw each once for delivery and once for the cached facts composition."""
    from collections import Counter

    built, rendered = Counter(), Counter()

    def spy(name, counts, block):
        draw = getattr(mv, name)

        def record(*args, **kwargs):
            counts[block] += 1
            return draw(*args, **kwargs)

        monkeypatch.setattr(mv, name, record)

    for block in ("story", "room"):
        spy(f"_{block}_text", built, block)
        spy(f"render_{block}", rendered, block)

    snapshot = scale.snapshot()  # each build holds a fresh instance of it: no piece priced by an earlier test
    with measured_sections():
        plan = scale.build(tmp_path, monkeypatch, snap=snapshot)
        work = section_spans()["work"]
        assert work["view_renders"] == rendered.total() == 2
        assert not work.get("view_pieces_again")
        assert built == rendered == {"story": 1, "room": 1}, built
        # The first facts row draws the gate's telling once as a counted composition; a real rebind over the same
        # captured core and a second row draw nothing again.
        assert _fact_of(plan).get("telling") and memory_facts(plan, plan.initial_mode)
        rebound = plan.reproject_for_route(window_tokens=plan.window_tokens - 2_000, known_window=True, ratio=1.0,
                                           output_reserve=plan.output_reserve_tokens, tool_schemas=None)
        assert memory_facts(rebound, rebound.initial_mode) and memory_facts(plan, plan.initial_mode)
        work = section_spans()["work"]
        assert work["view_compositions"] == 1 and not work.get("view_compositions_again")
        assert work["view_renders"] == rendered.total()
        assert built == rendered + Counter(story=1, room=1), (built, rendered)
        before = work["view_renders"] + 2 * work["view_compositions"]
        mv._story_text(snapshot, {})  # a draw that no delivery or composition requested
        assert built.total() == before + 1 and section_spans()["work"] == work


def test_a_walk_measures_each_level_once_but_a_new_frame_prices_it_again():
    from collections import Counter

    snapshot = syn.snapshot(story=syn.pages(3, 1200))
    readings = []
    for frame_tokens in (0, 1000):
        calls = Counter()
        def price(level):
            calls[level] += 1
            return frame_tokens + mf.tokens_of(mv.story_chars(snapshot, level)) + mf.tokens_of(mv.room_chars(snapshot, level))
        result = mf.fit_memory_view(snapshot, {"margin": 700 + frame_tokens}, measure=price)
        assert max(calls.values()) == 1
        assert len(calls) > 1 and calls[mv.FULL_VIEW] == 1
        readings.append((result, price(mv.FULL_VIEW)))
    assert readings[0][0] == readings[1][0]
    assert readings[1][1] - readings[0][1] == 1000


def test_receipts_reuse_the_story_quote_index():
    from ouroboros import memory_form_facts as facts
    from tests import _memory_view_synthetic as syn

    reads = []
    class Quote(dict):
        def get(self, key, default=None):
            reads.append(key)
            return super().get(key, default)
    page = syn.pages(1, 100)[0]
    page["quotes"] = [Quote(speaker="human", address=syn.spoken(0, "human", 50)["address"], text="The source stays.")]
    snapshot = syn.snapshot(story=[page])
    before = mv.snapshot_json(snapshot)
    mf.floor_elements(snapshot)  # build the owner-stage source index once
    reads.clear()
    for level in (mv.FULL_VIEW, mv.FloorLevel((("F7", ("quote:page-000:0",)),))):
        mf.owner_rows(snapshot)
        count = facts.form_counts(snapshot, level)["emergency"].get("story quotes", {}).get("sources", 0)
        assert count == bool(level.addressed)
    assert reads == []
    assert mv.snapshot_json(snapshot) == before


def test_physical_floor_reuses_equal_rungs_without_retaining_copies():
    from ouroboros import memory_form_facts as facts

    scans = []

    class SourceId(str):
        def startswith(self, *args):
            scans.append(str(self))
            return super().startswith(*args)

    snapshot = syn.snapshot()
    for _ in range(100):
        level = mv.FloorLevel((("F6w", tuple(SourceId(i) for i in ("word-1", "word-2"))),))
        assert not facts.physical_floor(snapshot, level, "low")
    assert scans == ["word-1", "word-2"]
    assert len(snapshot.__dict__["_physical_rungs"]) == 1
    physical = mv.FloorLevel((("F6w", tuple(SourceId(i) for i in ("word-1", "bare:word-2"))),))
    assert facts.physical_floor(snapshot, physical, "low")
    assert not facts.physical_floor(snapshot, level, "low")
    assert len(snapshot.__dict__["_physical_rungs"]) == 2


def _composition_snapshot():
    """All ordinary contributors, including ones with no degradation address."""
    snap = _snapshot()
    body = 'BODY_ONLY Кириллица 😀\n"quotation"\\path\tend'
    own = {**snap.room, "legacy": syn.room(legacy=1, legacy_chars=200)["legacy"],
           "origins": [{"ts": "2026-11-17", "ref": "origin:one", "text": body}],
           "project_words": [{"address": "row:1@origin#one", "line": body, "short": "origin reader"},
                             {"line": "A captured gap.", "short": "Gap reader."}],
           "sealed_by": [{"id": "sealed-page", "label": "Main"}]}
    own["lane1"][0]["immune"] = True
    gist = {"summary": body, "address": "row:7@gist#one", "room_id": "7", "ts": "2026-11-16"}
    for row in own["lane1"][1:3]:
        row.update(task_id="composed-work", work_id="composed-work", gist=gist)
    own["lane2"][0].update(task="composed-work", gist=gist)
    own["notes"][0].update(text=body, lead_rule=1)
    story = list(snap.story)
    story[0].update(text=body, lead_rule=1)
    story[1].update(text=body, quotes=[{"speaker": "human", "address": "row:1@quote#one", "text": body}])
    account = {**story[0], "id": "account-selected", "kind": "account", "selection": "selection-1", "signer": "me",
               "sources": [{"id": story[2]["id"], "kind": "page", "revision": "v1", "revision_known": True,
                            "status": "final", "status_now": "final", "text": body}]}
    story[2]["told_by"] = account["id"]
    late = {"id": "late-mark", "room": "Main", "date": "2026-11-17", "text": body,
            "late_review": {"own_room": True, "sha256": "a" * 64, "source": "retained review reader"}}
    own["told"] = [{"room_id": "1", "accounts": [account["id"]], "count": 1, "span": {}}]
    return dataclasses.replace(snap, room=own, story=tuple([account, *story]), marks=(*snap.marks, late),
                               owner_words=body, legacy_blocks={**snap.legacy_blocks, "accounts": 1, "accounts_shown": 1})


def test_composition_matches_the_renderer_at_ordinary_and_every_selected_form():
    from ouroboros.memory_form_facts import memory_composition, ordinary_composition

    snapshot = _composition_snapshot()
    before = mv.snapshot_json(snapshot)
    for level in [mf.ordinary_level(snapshot), *_levels(snapshot)]:
        emitted = []
        def part(lines, *_args):
            emitted.extend(lines)
            return lines
        traced = mv._story_text(snapshot, dict(mv._story_key(level)), part=part)
        assert traced == "\n".join(emitted) == mv.render_story(snapshot, level)
        pieces = mv._room_parts(snapshot, dict(level.addressed), lambda _key, make: make(), part=part)
        assert "\n\n".join(p for p in pieces if p) == mv.render_room(snapshot, level)
        result = memory_composition(snapshot, level)
        for name, rendered in (("story", mv.render_story(snapshot, level)), ("room", mv.render_room(snapshot, level))):
            block = result["blocks"][name]
            assert block["json_chars"] == mv.json_chars(rendered)
            assert block["estimated_tokens"] == mf.tokens_of(mv.json_chars(rendered))
            cursor = 0
            for part in block["parts"]:
                assert part["json_chars"] == part["text_json_chars"] + part["separator_json_chars"]
                assert part["span"] == [cursor, cursor + part["json_chars"]]
                cursor = part["span"][1]
                if part["kind"] != "separator":
                    assert 0 <= part["piece"] < len(block["pieces"])
            assert cursor == block["json_chars"]
        assert result["estimated_tokens"] == sum(b["estimated_tokens"] for b in result["blocks"].values())
        assert "BODY_ONLY" not in json.dumps(result, ensure_ascii=False)
    ordinary = ordinary_composition(snapshot)
    assert ordinary["ordinary_addressed"] == json.loads(json.dumps(mf.ordinary_level(snapshot).addressed))
    parts = [p for block in ordinary["blocks"].values() for p in block["parts"]]
    assert {"account", "mark", "late_review", "owner_words", "origin", "project_words", "room_row", "work",
            "task_facts", "room_facts", "story_status", "framing", "separator"} <= {p["kind"] for p in parts}
    assert any(p["kind"] == "room_row" and p["form"] == "whole" and p["sources"][0].get("immune") for p in parts)
    represented = ordinary["represented_story_records"]
    assert [(p["id"], p["told_by"]) for p in represented] == [("page-002", "account-selected")]
    assert not any(s.get("id") == "page-002" for p in parts for s in p.get("sources", ()))
    assert mv.snapshot_json(snapshot) == before


def test_composition_draws_each_block_once_on_a_fresh_snapshot(monkeypatch):
    from ouroboros.memory_form_facts import memory_composition

    snapshot = _composition_snapshot()
    calls = []
    def counted(draw):
        def render(*args, **kwargs):
            calls.append(draw.__name__)
            return draw(*args, **kwargs)
        return render
    monkeypatch.setattr(mv, "_story_text", counted(mv._story_text))
    monkeypatch.setattr(mv, "_room_parts", counted(mv._room_parts))
    memory_composition(snapshot, mv.FULL_VIEW)
    assert calls == ["_story_text", "_room_parts"]


def test_composition_counts_swallowed_conversations_and_work_replies_once():
    from ouroboros.memory_form_facts import memory_composition

    snapshot = _composition_snapshot()
    group = snapshot.conversations[0]
    level = mv.FloorLevel((("F6a", (group["key"],)), ("F6g", (group["key"], "last:" + group["key"])),
                          ("F6w", tuple(w["id"] for r in group["rooms"] for w in r["words"])),
                          ("F2", ("work:composed-work:progress", "work:composed-work:final"))))
    result = memory_composition(snapshot, level)
    parts = result["blocks"]["room"]["parts"]
    containing = [p for p in parts if any(s.get("key") == group["key"] for s in p.get("sources", ()))]
    assert len(containing) == 1 and containing[0]["form"] == "count"
    work = [p for p in parts if p["kind"] == "work"]
    assert len(work) == 1
    assert [s["address"] for s in work[0]["sources"]] == [r["address"] for r in snapshot.room["lane1"][1:3]]
    hidden = {s["address"] for s in work[0]["sources"]}
    assert not any(s.get("address") in hidden for p in parts if p["kind"] == "room_row" for s in p["sources"])
    assert result["blocks"]["room"]["json_chars"] == mv.json_chars(mv.render_room(snapshot, level))


def test_composition_empty_blocks_and_two_rounding_boundaries():
    from ouroboros.memory_form_facts import memory_composition

    empty = syn.snapshot(role="nanny")
    empty = dataclasses.replace(empty, spec=dataclasses.replace(empty.spec, story=False), marks=(), room=None)
    result = memory_composition(empty, mv.FULL_VIEW)
    assert result["estimated_tokens"] == 0
    assert all(b == {"json_chars": 0, "estimated_tokens": 0, "pieces": [], "parts": []} for b in result["blocks"].values())
    rounded_differently = False
    for count in range(9):
        snapshot = syn.snapshot(owner_words="x" * count)
        result = memory_composition(snapshot, mv.FULL_VIEW)
        story, room = (result["blocks"][name]["json_chars"] for name in ("story", "room"))
        assert result["estimated_tokens"] == mf.tokens_of(story) + mf.tokens_of(room)
        rounded_differently |= result["estimated_tokens"] != mf.tokens_of(story + room)
        assert room == count
    assert rounded_differently
    inactive = dataclasses.replace(syn.snapshot(room_facts=syn.room()), store_status={"state": "waiting", "reason": "test"})
    result = memory_composition(inactive, mv.FULL_VIEW)
    assert result["blocks"]["story"]["json_chars"] == mv.json_chars(mv.render_story(inactive))
    assert result["blocks"]["room"]["json_chars"] == mv.json_chars(mv.render_room(inactive, floor_note="NOT INCLUDED"))


def _mixed_composition_group():
    group = syn.place(1, [("ouroboros", "Ouroboros", "BODY_ONLY untold reply", 1),
                          ("human", "Owner", "BODY_ONLY owner words", 1),
                          ("human", "Reader", "BODY_ONLY unread question", 2)])
    first = group["rooms"][0]
    first["words"][1]["owner_side"] = True
    first["notes"] = [{"id": "mixed-note", "role": "root", "date": "2026-11-17", "text": "BODY_ONLY note.", "lead_rule": 1}]
    first["folded"] = {"from": "row:1@fold-first#one", "to": "row:1@fold-last#two",
                       "task": "folded-work", "count": 3, "sentence": "BODY_ONLY fold."}
    gist = {"address": "row:1@gist#one", "room_id": "7", "ts": "2026-11-17", "summary": "BODY_ONLY gist."}
    first["tasks"] = [{**syn.task_line(1), "task": "work-with-gist", "gist": gist}]
    second = syn.conversation(2, words=1)["rooms"][0]
    second["words"][0].update(kind="ouroboros", rank=1, task_id="work-with-gist", gist=gist)
    # A migrated row retains the written chat in its address, but reads through
    # this captured room's membership, not that chat.
    second["words"][0].update(address="row:1@moved#one", id=second["room_id"] + ":row:1@moved#one")
    second["tasks"] = [{**syn.task_line(2), "task": "no-gist"}]
    overheard = syn.conversation(3, words=1)["rooms"][0]
    overheard["overheard"] = True
    event = syn.conversation(4, engaged=False)["rooms"][0]
    sample = {"address": "row:events@first#one", "pos": 1, "ts": "2026-11-17", "author": "bot",
              "opening": "BODY_ONLY event opening"}
    event["events"] = {"count": 2, "unknown_count": 0, "unknown_chars": 0, "unknown_last": "",
                       "first": sample, "last": sample, "unknown_first": None}
    first["running_tasks"] = ["live-work"]
    group.update(rooms=[first, second, overheard, event],
                 running=["get_task_result(task_id='live-work'): BODY_ONLY authored focus (now)"], catalogue_start=0)
    return group


def test_composition_other_conversations_names_each_actual_contributor_and_its_form():
    from ouroboros.memory_form_facts import memory_composition

    group = _mixed_composition_group()
    snapshot = syn.snapshot(conversations=[group])
    whole = memory_composition(snapshot, mv.FULL_VIEW)["blocks"]["room"]
    rows = [p for p in whole["parts"] if p["kind"] == "conversation_row"]
    assert len(rows) == 5 and all(p["form"] == "whole" for p in rows)
    assert {s["address"] for p in rows for s in p["sources"]} == {
        w["address"] for room in group["rooms"] for w in room["words"]}
    moved = next(p for p in rows if p["sources"][0]["address"] == "row:1@moved#one")
    assert moved["sources"][0]["read"]["arguments"] == {
        "room_id": group["rooms"][1]["room_id"], "rows": True, "from": "row:1@moved#one", "to": "row:1@moved#one"}
    note = next(p for p in whole["parts"] if p["kind"] == "conversation_note")
    assert note["sources"][0]["navigation"]["arguments"] == {"node_id": "mixed-note"}
    assert "read" not in note["sources"][0] and "revision" in note["sources"][0]["read_gap"]
    fold = next(p for p in whole["parts"] if p["kind"] == "conversation_fold")
    legacy_fold = fold["sources"][0]
    assert legacy_fold["from"] == "row:1@fold-first#one" and legacy_fold["to"] == "row:1@fold-last#two"
    assert "range_read" not in legacy_fold and "navigation only" in legacy_fold["row_membership_gap"]
    assert legacy_fold["gist_source"]["read_gap"] and "read" not in legacy_fold["gist_source"]
    task = next(p for p in whole["parts"] if p["kind"] == "conversation_task" and p["sources"][0]["task"] == "work-with-gist")
    assert task["sources"][0]["gist_source"]["read"]["arguments"]["room_id"] == "7"
    for selector, expected in ((group["key"], "lead"), ("all:" + group["key"], None), ("last:" + group["key"], None)):
        result = memory_composition(snapshot, mv.FloorLevel((("F6g", (selector,)),)))
        parts = result["blocks"]["room"]["parts"]
        notes = [p for p in parts if p["kind"] == "conversation_note"]
        assert [p["form"] for p in notes] == ([expected] if expected else [])
        gist = next(p for p in parts if p["kind"] == "conversation_gist")
        assert gist["form"] == "gist"
        assert gist["sources"][0]["gist_source"]["address"] == "row:1@gist#one"
        assert any(s.get("address") == "row:1@moved#one" for s in gist["sources"])
        assert result["blocks"]["room"]["json_chars"] == mv.json_chars(mv.render_room(snapshot, mv.FloorLevel((("F6g", (selector,)),))))
        assert "BODY_ONLY" not in json.dumps(result)
    # Captured membership remains in the saved map after the current room grows.
    retained = json.loads(json.dumps(whole))
    group["rooms"][0]["words"].append({"address": "new row not captured"})
    assert "new row not captured" not in json.dumps(retained)


def test_counted_composition_keeps_exact_members_without_focus_or_false_origin_readers():
    from ouroboros.memory_form_facts import memory_composition

    group = _mixed_composition_group()
    snapshot = syn.snapshot(conversations=[group], room_facts=syn.room(origins=1), owner_words="BODY_ONLY governing")
    level = mv.FloorLevel((("F6a", (group["key"], "unread")),))
    result = memory_composition(snapshot, level)
    parts = result["blocks"]["room"]["parts"]
    count = next(p for p in parts if p["kind"] == "conversation_count")
    rooms = count["sources"][0]["rooms"]
    assert [w["address"] for room in rooms for w in room["words"]] == [
        w["address"] for room in group["rooms"] for w in room["words"]]
    assert rooms[0]["running_tasks"] == ["live-work"]
    assert rooms[-1]["events"]["samples"]["first"]["address"] == "row:events@first#one"
    assert rooms[-1]["events"]["membership_gap"]
    assert next(p for p in parts if p["kind"] == "owner_words")["source_gap"]
    origin = next(p for p in parts if p["kind"] == "origin")["sources"][0]
    assert "read" not in origin and origin["read_gap"] and origin["ref"] == "chat 1 / origin-a"
    assert "BODY_ONLY" not in json.dumps(result)
    assert result["blocks"]["room"]["json_chars"] == mv.json_chars(mv.render_room(snapshot, level))
