"""Source-bound actor notes shorten complete review representations, not authority.

The plan-family histories are earlier-schema records the retired plan-review engine left,
recorded from its real flows (``tests/fixtures/legacy_plan_dispute``); the commit/change
family runs its real producers with only reviewer dispatch stubbed.
"""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from ouroboros import review_history_view as view
from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.task_store import read_document
from ouroboros.tools.compact_context import _compact_context, record_context_view
from tests import _legacy_plan_shared as legacy
from tests._plan_tool_calls import plan_with_open_and_withdrawn_objections
from tests._tool_result_delivery_shared import review_menu_entries
from tests.test_plan_dispute_history import _state
from tests.test_review_view_integration import _apply, _capture, _index, harness as _harness, staged_body as _staged_body
from tests.test_review_history_view import record_view

harness, staged_body = _harness, _staged_body

LONG = ('The existing route covers every requirement exactly. ' * 1000)[:41600]
NOTE = 'The recorded decisions remain; I retain their concise reasons and exact sources.'


def text_paths(value, needle, path=()):
    if isinstance(value, dict):
        return [p for key, item in value.items() for p in text_paths(item, needle, (*path, key))]
    if isinstance(value, list):
        return [p for i, item in enumerate(value) for p in text_paths(item, needle, (*path, i))]
    if isinstance(value, str) and needle in value:
        for raw in (value, value.partition('\n')[2]):
            try:
                parsed = json.loads(raw)
            except (ValueError, TypeError):
                continue
            if not isinstance(parsed, str):
                return text_paths(parsed, needle, (*path, 'json'))
        return [path]
    return []


def notes_for(ctx, *, kind=None, reason='The tested route already covers the requirement.'):
    options = view.review_note_options(ctx)
    return [{'bound_decision': e['bound_decision'], 'remark': 'Keep the exact source route.', 'reason': reason}
            for e in options['entries'] if e['bound_decision'] and (kind is None or e['decision_kind'] == kind)]


def first_plan(harness):
    """The retired engine's one closed round whose single s1 note ('Consider a duplicate cache')
    the author rejected with LONG, as recorded (``first_plan``). Returns the context."""
    legacy.plant_recorded(harness.drive, 'first_plan', workspace=harness.workspace)
    return harness.make_ctx()


def test_long_plan_reason_shortens_in_actual_messages_and_cold_view(harness):
    ctx = first_plan(harness)
    sub = harness.install({})
    before_state = deepcopy(_state(harness))
    history, operative = view.current_plan_history(ctx)
    original = _capture(ctx)
    assert LONG in str(original)
    record_context_view(ctx, original, [])
    inspected = json.loads(_compact_context(ctx, inspect=True))
    assert inspected['review_decisions']['entries']
    notes = notes_for(ctx)
    after, receipt, _ = _apply(ctx, original, note=NOTE, review_notes=notes)
    assert receipt['status'] == 'applied', receipt
    assert receipt['review_notes']['applied'] and not receipt['review_notes']['unshortened']
    assert LONG not in json.dumps(after) and notes[-1]['reason'] in json.dumps(after)
    assert _state(harness) == before_state and sub.calls == []
    assert _index(after)[-1]['operative_subject']['spec'] == operative['spec']
    old = json.loads(read_actor_source_bytes(ctx.drive_root, ctx.task_id, receipt['checkpoint_ref']))
    assert LONG in str(old['messages'])
    assert LONG not in str(_capture(harness.make_ctx()))
    assert view.current_plan_history(ctx)[0]['rounds'][0]['source'] == history['rounds'][0]['source']


def test_absent_and_stale_notes_keep_only_the_unselected_entries_full(harness):
    ctx = first_plan(harness)
    history, operative = view.current_plan_history(ctx)
    entries = view.decision_entries(history)
    assert len(entries) >= 2
    note = notes_for(ctx)[-1]
    projected, applied, missing = view.project_decision_notes(history, [note])
    assert len(applied) == 1 and len(missing) == len(entries) - 1
    assert LONG not in str(projected)
    untouched = [e for e in entries if e['bound_decision'] != note['bound_decision']]
    assert all(projected['decision_rows'][e['index']] == e['row'] for e in untouched)
    stale = deepcopy(note)
    stale['bound_decision']['content_sha256'] = '0' * 64
    full, applied, missing = view.project_decision_notes(history, [stale])
    assert full == history and not applied
    assert any(e['reason'] == 'stale_or_unknown_decision' for e in missing)
    # The invalid entry does not stop generic own-note compaction or source retention.
    after, receipt, _ = _apply(ctx, _capture(ctx), review_notes=[stale])
    assert receipt['status'] == 'applied' and LONG in str(after)
    assert any(e['reason'] == 'stale_or_unknown_decision' for e in receipt['review_notes']['unshortened'])


@pytest.mark.parametrize('surface', ['commit', 'change'])
def test_real_commit_and_change_notes_keep_sources_status_and_next_packet(staged_body, tmp_path, monkeypatch, surface):
    from ouroboros import capability_evidence, reviewer_window, review_substrate, review_ledger
    from ouroboros.review_history import review_dispute_history
    from ouroboros.tools.registry import ToolContext
    from tests.test_review_cold_history import _run, _dispatch, TASK
    from tests.test_review_change_end_to_end import _brief_text
    from tests import _contributor_packet_shared as shared

    monkeypatch.setattr(capability_evidence, 'probe', lambda *a, **k: None)
    monkeypatch.setattr(reviewer_window, 'reviewer_context_window', lambda *a, **k: 1_000_000)
    root, drive = Path(staged_body['repo']), tmp_path / 'history-data'
    briefs = []
    monkeypatch.setattr(review_substrate, 'run_review_request', _dispatch(briefs, 'Recorded critic recommendation.'))
    ctx = ToolContext(repo_dir=root, drive_root=drive, task_id=TASK)
    rid = _run(ctx, surface, '')
    review_ledger.note_author_decision(drive, rid, {'disposition': 'rejected', 'rationale': LONG})
    canonical = deepcopy(review_ledger.load_record(drive, rid))
    notes = notes_for(ctx)
    after, receipt, _ = _apply(ctx, _capture(ctx), review_notes=notes)
    assert receipt['status'] == 'applied', receipt
    assert LONG not in str(after) and notes[-1]['reason'] in str(after)
    assert review_ledger.load_record(drive, rid) == canonical
    original = review_dispute_history(drive_root=drive, repo_root=root, task_id=TASK)
    source = original['rounds'][0]['author_decisions'][-1]['source_ref']
    assert LONG in review_ledger.read_source(drive, TASK, source).decode()
    assert LONG not in str(_capture(ToolContext(repo_dir=root, drive_root=drive, task_id=TASK)))
    (root / 'ouroboros/tools/review.py').write_text("RULES = 'new independent version'\n", encoding='utf-8')
    shared.git(root, 'add', '-A')
    briefs.clear()
    _run(ToolContext(repo_dir=root, drive_root=drive, task_id=TASK), surface, '')
    assert briefs and all(LONG not in _brief_text(b) and notes[-1]['reason'] in _brief_text(b) for b in briefs)
    assert review_ledger.load_record(drive, rid) == canonical


def test_selected_author_reason_and_runtime_authority_mirrors_are_views_only(harness):
    from ouroboros.task_results import plan_review_authority_core
    # first_plan, then the author's recorded selection over that round with the reason below.
    legacy.plant_recorded(harness.drive, 'first_plan_author_selected', workspace=harness.workspace)
    ctx = harness.make_ctx()
    sub = harness.install({})
    reason = ('This selected author reason covers the exact prior concern. ' * 100).strip()
    canonical = deepcopy(_state(harness))
    original = _capture(ctx)
    assert reason in str(original) and LONG in str(original)
    # Real continuation authority copies retain the same immutable source binding.
    prefix = json.loads(original[0]['content'])
    core = plan_review_authority_core(canonical, source_ref={'task_id': ctx.task_id})
    prefix['predecessor_authority'] = {'plan_review_state': core}
    prefix['task_contract'] = {'predecessor_authority': {'plan_review_state': deepcopy(core)}}
    raw_prefix = deepcopy(prefix)
    prefix, _ = view.capture_review_history_messages({**prefix, 'plan_review_authority': {
        **prefix['plan_review_authority'], 'dispute_history': view.current_plan_history(ctx)[0],
        'operative_subject': view.current_plan_history(ctx)[1]}}, task_id=ctx.task_id, drive_root=ctx.drive_root)
    assert prefix != raw_prefix and core == raw_prefix['predecessor_authority']['plan_review_state']
    original[0]['content'] = json.dumps(prefix)
    after, receipt, _ = _apply(ctx, original, review_notes=notes_for(ctx))
    assert receipt['status'] == 'applied', receipt
    assert reason not in str(after) and LONG not in str(after)
    assert _state(harness) == canonical and sub.calls == []
    assert _index(after)[-1]['operative_subject']['spec'] == view.current_plan_history(ctx)[1]['spec']
    assert reason not in str(_capture(harness.make_ctx()))
    selected = json.loads(read_actor_source_bytes(ctx.drive_root, ctx.task_id, canonical['author_history_head']))
    assert selected['author_disposition']['rationale'] == reason


@pytest.mark.parametrize('surface,severity', [('commit', 'advisory'), ('change', 'advisory'), ('change', 'critical')])
def test_structured_critic_answer_shrinks_known_mirrors_but_keeps_typed_ids(staged_body, tmp_path, monkeypatch, surface, severity):
    from ouroboros import capability_evidence, reviewer_window, review_substrate, review_ledger
    from ouroboros.tools.registry import ToolContext
    from tests.test_review_cold_history import _run, _dispatch, TASK
    monkeypatch.setattr(capability_evidence, 'probe', lambda *a, **k: None)
    monkeypatch.setattr(reviewer_window, 'reviewer_context_window', lambda *a, **k: 1_000_000)
    dispatch = _dispatch([], LONG)
    def advisory(request, **kwargs):
        result = dispatch(request, **kwargs)
        for actor in result.actors:
            value = json.loads(actor['raw_text'])
            change = value if isinstance(value, list) else value['change']
            if change:
                change[0].update(verdict='FAIL', severity=severity)
            actor['raw_text'] = json.dumps(value)
        return result
    monkeypatch.setattr(review_substrate, 'run_review_request', advisory)
    ctx = ToolContext(repo_dir=Path(staged_body['repo']), drive_root=tmp_path / 'data', task_id=TASK)
    rid = _run(ctx, surface, '', handed_back=True)  # its finding is material: the outcome returns to the author
    canonical = deepcopy(review_ledger.load_record(ctx.drive_root, rid))
    from ouroboros.review_history import review_dispute_history
    history = review_dispute_history(drive_root=ctx.drive_root, repo_root=ctx.repo_dir, task_id=TASK)
    assert LONG in str(history['decision_rows']) and LONG in str(history['rounds'][0]['reviewers'])
    after, receipt, _ = _apply(ctx, _capture(ctx), review_notes=notes_for(ctx))
    assert receipt['status'] == 'applied'
    assert LONG not in str(after), text_paths(after, LONG)
    assert review_ledger.load_record(ctx.drive_root, rid) == canonical
    assert LONG not in str(_capture(ctx))
    assert canonical['verdict']['aggregate'] == ('FAIL' if severity == 'critical' else 'PASS')
    assert any(LONG in review_ledger.read_source(ctx.drive_root, TASK, seat['response']['source']).decode('utf-8')
               for seat in history['rounds'][0]['reviewers'] if seat.get('response'))
    shown = record_view(after, rid)
    # The record's exact answers and verdict mirrors are behind its one address; each seat's part keeps its
    # typed identity and recorded statuses in its decision row beside the actor's note.
    (entry,) = [e for e in shown['addresses'].values() if e['read'].get('tool') == 'query_data']
    assert entry['read']['arguments']['ids'] == [rid] and 'rounds' not in shown
    assert f"aggregate verdict {history['rounds'][0]['verdict']['aggregate']}" in entry['what']
    for old in history['rounds'][0]['reviewers']:
        for part, answer in old['answers'].items():
            (row,) = [r for r in shown['decision_rows'] if r.get('decision_kind') == 'review_part'
                      and r.get('seat_id') == old['seat_id'] and r.get('part') == part]
            assert row['status'] == {'recorded_verdict': answer['verdict'], 'response_status': answer['status']}
            assert row['authored_view']['authorship'] == 'actor' and LONG not in json.dumps(row)
            assert shown['addresses'][row['source']]['what'].startswith(f"answer of seat {old['seat_id']}")
    record_context_view(ctx, after, [])
    inspected = json.loads(_compact_context(ctx, inspect=True))
    assert all(e['representation'] == 'actor_review_note' for e in review_menu_entries(ctx, inspected['review_decisions']))


def test_two_decisions_partial_selection_stale_entry_and_new_finding_stay_local(harness):
    # One closed round whose two s1 notes the author rejected with the reasons below, as recorded.
    legacy.plant_recorded(harness.drive, 'two_decisions_rejected', workspace=harness.workspace)
    ctx = harness.make_ctx()
    wave = _state(harness)['waves'][-1]
    reasons = [LONG, 'An independent reason for the second concern. ' * 700]
    canonical = deepcopy(_state(harness))
    notes = notes_for(ctx, kind='plan_finding')
    entries = view.review_note_options(ctx)['entries']
    selected = {json.dumps(e['bound_decision'], sort_keys=True) for e in entries
                if e['finding_id'] == wave['findings'][0]['finding_id']}
    assert len(selected) >= 1
    for note in notes:
        if json.dumps(note['bound_decision'], sort_keys=True) not in selected:
            note['bound_decision']['content_sha256'] = '0' * 64
    after, receipt, _ = _apply(ctx, _capture(ctx), review_notes=notes)
    assert receipt['status'] == 'applied' and len(receipt['review_notes']['applied']) == len(selected)
    assert reasons[0] not in str(after) and reasons[1] in str(after)
    assert _state(harness) == canonical
    assert any(e['reason'] == 'stale_or_unknown_decision' for e in receipt['review_notes']['unshortened'])
    # The next recorded round: one new s1 note, NEW_UNCOVERED_POINT.
    legacy.advance_recorded(ctx.drive_root, 'two_decisions_then_new_point', workspace=harness.workspace)
    cold = _capture(harness.make_ctx())
    assert reasons[0] not in str(cold) and reasons[1] in str(cold) and 'NEW_UNCOVERED_POINT' in str(cold)
    assert any(e['representation'] == 'full' for e in view.review_note_options(ctx)['entries'])


def _replace_hot_wave(root, task_id, wave):
    """Store WAVE in place of the stored wave with its fingerprint and name it the open current
    attempt: the stored state the retired engine's wave writer left for such a replacement
    (compared equal to that writer's result for this test's wave while the writer existed)."""
    state = read_document(root, task_id)['plan_review_state']
    fingerprint = wave['request_fingerprint']
    state = {**state, 'waves': [*[w for w in state['waves'] if w['request_fingerprint'] != fingerprint], wave],
             'current_attempt': {'fingerprint': fingerprint, 'status': 'open', 'reason': ''}}
    legacy.seed_plan_review_state(root, task_id, state)


def test_closure_carried_findings_and_unknown_extension_are_accounted_for(harness):
    from ouroboros.tools import plan_review_artifacts as artifacts
    ctx = first_plan(harness)
    wave = artifacts.authority_wave(ctx.drive_root, ctx.task_id, _state(harness)['waves'][-1])
    wave['closure_notes'] = ['The precise recorded closure rationale. ' * 700]
    wave['actors'][0]['carried_findings'] = deepcopy(wave['findings'])
    wave['reviewer_outputs'][0]['future_review_extension'] = {'reason': 'KEEP_UNKNOWN_EXTENSION_EXACT'}
    wave['wave_artifact'] = legacy.persist_wave(ctx.drive_root, ctx.task_id, wave)
    _replace_hot_wave(ctx.drive_root, ctx.task_id, wave)
    history, _ = view.current_plan_history(ctx)
    canonical = deepcopy(_state(harness))
    notes = notes_for(ctx)
    assert any(e['decision_kind'] == 'plan_closure' for e in view.review_note_options(ctx)['entries'])
    after, receipt, _ = _apply(ctx, _capture(ctx), review_notes=notes)
    assert receipt['status'] == 'applied' and LONG not in str(after)
    assert wave['closure_notes'][0] not in str(after)
    assert any(p['path'][-1] == 'future_review_extension' for p in receipt['review_notes']['preserved_fields'])
    assert _state(harness) == canonical
    # The unknown extension and the carried findings travel by the wave's one address, which resolves exactly.
    shown = _index(after)[-1]
    assert 'KEEP_UNKNOWN_EXTENSION_EXACT' not in str(shown) and 'rounds' not in shown
    identity = {k: wave['wave_artifact'][k] for k in ('kind', 'root', 'path', 'size', 'sha256')}
    entry = next(e for e in shown['addresses'].values() if e.get('source_ref') == identity)
    assert entry['what'].startswith('plan review wave') and entry['read']['arguments']['path'] == identity['path']
    source = json.loads(read_actor_source_bytes(ctx.drive_root, ctx.task_id, entry['source_ref']))
    assert source['reviewer_outputs'][0]['future_review_extension'] == {'reason': 'KEEP_UNKNOWN_EXTENSION_EXACT'}
    old = history['rounds'][-1]['reviewers'][0]['carried_findings'][0]
    assert all(source['actors'][0]['carried_findings'][0][k] == old[k] for k in ('finding_id', 'class', 'breaks'))
    assert source['closure_notes'] == wave['closure_notes']


def test_ordinary_note_discloses_full_decisions_and_lost_selection_restores_them(harness):
    ctx = first_plan(harness)
    sub = harness.install({})
    after, receipt, _ = _apply(ctx, _capture(ctx))
    assert receipt['status'] == 'applied' and LONG in str(after)
    # A fold that names no decision builds no option list (inspect lists them): every decision stays full.
    assert 'review_notes' not in receipt
    assert all(e['representation'] == 'full' for e in view.review_note_options(ctx)['entries'])
    short, receipt, _ = _apply(ctx, after, review_notes=notes_for(ctx))
    assert receipt['status'] == 'applied' and LONG not in str(short)
    ref = receipt['selected_review_history_view']['source_ref']
    # A later ordinary fold carries the earlier notes as written and says so: carried, not revalidated (Astra R13).
    carried, again, _ = _apply(ctx, short)
    assert again['status'] == 'applied' and again['review_notes'] == {
        'carried_without_revalidation': len(notes_for(ctx))} and again['inherited_selections_unapplied'] == 0
    from tests._source_store_helpers import delete_retained_source

    ref = (again.get('selected_review_history_view') or receipt['selected_review_history_view'])['source_ref']
    delete_retained_source(ctx.drive_root, ctx.task_id, ref)
    cold = _capture(harness.make_ctx())
    assert LONG in str(cold) and 'REVIEW_HISTORY_VIEW_SOURCE_UNAVAILABLE' in str(cold)
    assert sub.calls == []


def test_actual_inspect_pair_remains_in_newer_tail_without_echoing_original_reason(harness):
    from types import SimpleNamespace
    from ouroboros.loop_tool_execution import process_tool_results
    from tests._main_loop import call
    ctx = first_plan(harness)
    messages = _capture(ctx)
    ctx.messages, ctx.active_context_mode = messages, 'max'
    record_context_view(ctx, messages, [])
    response = _compact_context(ctx, inspect=True)
    inspection = json.loads(response)
    assert LONG not in response
    assert inspection['review_decisions']['entries']
    messages.append(call('compact_context', {'inspect': True}, 'inspect'))
    process_tool_results([{'fn_name': 'compact_context', 'is_error': False, 'tool_call_id': 'inspect',
        'result': response, 'args_for_log': {'inspect': True}, 'trace_ref': {}}], messages,
        {'tool_calls': []}, lambda _: None, SimpleNamespace(_ctx=ctx), tool_schemas=[],
        fit_candidate=lambda *a: {'accepted': True, 'strict_bound_proven': False})
    inspect_pair = deepcopy(messages[-2:])
    assert inspect_pair[0]['tool_calls'][0]['id'] == 'inspect'
    assert inspect_pair[1]['tool_call_id'] == 'inspect'
    notes = [{'bound_decision': e['decision_ref'], 'remark': 'The source route remains.',
              'reason': 'The original concern is already covered.'}
             for e in review_menu_entries(ctx, inspection['review_decisions']) if e['decision_ref']]
    after, receipt, _ = _apply(ctx, messages, review_notes=notes,
                              expected_view_revision=inspection['view_revision'])
    assert receipt['status'] == 'applied', receipt
    assert all(row in after for row in inspect_pair), 'newer inspector pair was discarded'
    assert LONG not in str(after), text_paths(after, LONG)


@pytest.mark.parametrize('known_renderer, counted', [(True, False), (False, False), (True, True), ('seat_findings', False)])
def test_discarded_answer_uses_exact_producer_mirror_unknown_renderer_stays_full(known_renderer, counted):
    """``counted``: the row that says no weight stands beside a critical finding that did count. The commit gate and the
    record of a change, a result or a skill (``seat_findings``) are the two producers of such a line."""
    import hashlib
    from ouroboros.review_ledger import seat_findings
    item = {'item': 'D01->D02', 'reason': LONG, 'verdict': 'FAIL', 'severity': '' if counted else 'critical', 'model': 'fixture'}
    answer = {'status': 'unanswered', 'verdict': '', 'critical': 0, 'coverage': 'missing',
              'error': 'matrix invalid', 'findings': [], 'discarded': [item]}
    if counted:
        answer.update(status='responded', verdict='FAIL', error='1 FAIL did not say its weight',
                      findings=[{**item, 'severity': 'critical', 'reason': 'Counted.'}], critical=1)
    raw = json.dumps(answer).encode('utf-8')
    source = {'ref': {'kind': 'task_source', 'root': 'artifact_store', 'path': 'source_handles/critic.json',
                      'size': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}}
    mirror = {'severity': 'advisory', 'item': item['item'], 'verdict': 'FAIL', 'model': 'fixture',
              'tag': 'triad' if known_renderer else 'future_renderer',
              'reason': ("not counted (1 FAIL did not say its weight); the seat's unweighted FAIL said: " if counted else
                         "not counted (coupling answer unanswered: matrix invalid); the seat's critical FAIL said: ") + LONG}
    if known_renderer == 'seat_findings':
        [mirror] = seat_findings([{'slot_id': 'seat', 'answers': {'coupling': answer}}], set())[1]
        assert mirror['severity'] == 'advisory' and mirror['reason'].endswith("the seat's critical FAIL said: " + LONG)
    history = {'rounds': [{'review_record_id': 'record', 'verdict': {'aggregate': 'UNANSWERED', 'advisory_findings': [mirror]},
        'reviewers': [{'seat_id': 'seat', 'requested': {'model': 'fixture'}, 'response': {'source': source},
                       'answers': {'coupling': answer}}]}], 'decision_rows': [{
        'decision_kind': 'review_part', 'review_record_id': 'record', 'seat_id': 'seat', 'part': 'coupling',
        'status': {'recorded_verdict': '', 'response_status': 'unanswered'}, 'remark': None,
        'reason': answer, 'source': source}]}
    canonical = deepcopy(history)
    binding = view.decision_entries(history)[0]['bound_decision']
    shown, applied, missing = view.project_decision_notes(history, [
        {'bound_decision': binding, 'remark': 'The matrix is not countable.', 'reason': 'Recorded concerns remain diagnostics.'}])
    assert applied and not missing and history == canonical
    assert shown['rounds'][0]['verdict']['aggregate'] == 'UNANSWERED'
    assert shown['rounds'][0]['reviewers'][0]['answers']['coupling']['critical'] == int(counted)
    if known_renderer:
        assert LONG not in str(shown)
        assert not view.preserved_review_fields(history)
    else:
        assert shown['rounds'][0]['verdict']['advisory_findings'] == [mirror]
        assert any(e['reason'] == 'unbound_verdict_mirror' for e in view.preserved_review_fields(history))


def test_the_organs_objections_take_an_actor_note_and_withdrawn_ones_group_in_the_actual_view(harness):
    """Through the real compaction tool, on a plan the organ recorded: an open objection takes
    the actor's note (the resident index shows the account), a withdrawn one folds into the
    actor's group, an open one is never grouped, and the plan record does not change."""
    from ouroboros import plan_record
    ctx = plan_with_open_and_withdrawn_objections(harness)
    record = deepcopy(plan_record.load_plan_record(harness.drive, ctx.task_id))
    observed = _capture(ctx)
    record_context_view(ctx, observed, [])
    entries = review_menu_entries(ctx, json.loads(_compact_context(ctx, inspect=True))['review_decisions'])
    objections = {e['objection_id']: e for e in entries if e['decision_kind'] == 'plan_objection'}
    assert set(objections) == {'o1', 'o2'} and all(e['bound_decision'] for e in objections.values())
    assert objections['o1']['groupable'] is False and objections['o2']['groupable'] is True
    after, receipt, _ = _apply(ctx, observed, review_notes=[
        {'bound_decision': objections['o1']['bound_decision'], 'remark': 'Export is still open.',
         'reason': 's1 holds it; I answer it in the next revision.'},
        {'bound_decisions': [objections['o2']['bound_decision']], 'remark': 'The withdrawn title objection.',
         'reason': 'Revision 2 added the title slide and s1 withdrew it.'},
        {'bound_decisions': [objections['o1']['bound_decision']], 'remark': 'Do not hide this.',
         'reason': 'An open objection is never grouped.'}])
    assert receipt['status'] == 'applied', receipt
    rows = _index(after)[-1]['decision_rows']
    (shown,) = [r for r in rows if r.get('objection_id') == 'o1']
    assert shown['remark'] == 'Export is still open.' and shown['authored_view']['authorship'] == 'actor'
    assert any(r['decision_kind'] == 'actor_history_group' for r in rows)
    assert not any(r.get('objection_id') == 'o2' for r in rows)
    assert any(g['reason'] == 'current_or_unresolved_decision_stays_explicit' for g in receipt['review_notes']['unshortened'])
    assert plan_record.load_plan_record(harness.drive, ctx.task_id) == record


def test_the_inspector_counts_decisions_by_the_producer_role_not_by_the_author_note(harness):
    """#4470: a large menu counts current/historical/open from the producers' own role.

    The role is the standing the producer wrote on the row; the author's note is a separate
    fact and never changes it, and a row whose producer named no role stays unknown."""
    from collections import Counter

    from ouroboros.review_history import review_dispute_history
    from ouroboros.context_review_menu import bounded_review_menu, review_menu_preview
    ctx = plan_with_open_and_withdrawn_objections(harness)

    plan_history, _ = view.current_plan_history(ctx)
    root = getattr(ctx, 'budget_drive_root', None) or ctx.drive_root
    change_history = review_dispute_history(drive_root=root, repo_root=None, task_id=str(ctx.task_id),
                                            attempts_root=ctx.drive_root, discover=True)
    produced = [row.get('history_role') for row in plan_history['decision_rows']]
    produced += [row.get('history_role') for row in change_history.get('decision_rows') or []]
    assert produced[:2] == ['open', 'historical']  # the plan organ's own roles, before any note
    expected = dict(Counter(role or 'unknown' for role in produced))

    options = view.review_note_options(ctx)
    assert [e['history_role'] for e in options['entries']] == [role or 'unknown' for role in produced]

    source = {'kind': 'task_source', 'root': 'artifact_store', 'path': 'menu.json', 'size': 1, 'sha256': 'a' * 64}
    menu = review_menu_preview(options, 100000, source=source, source_status="retained")
    assert menu['counts']['by_history_role'] == expected
    assert menu['counts']['total'] == len(options['entries'])
    assert all(e['history_role'] in ('current', 'historical', 'open', 'unknown') for e in menu['entries'])
    # The retained large menu keeps the same counts beside its reader.
    bounded = bounded_review_menu(ctx, options, limit=400)
    assert bounded['counts']['by_history_role'] == expected
    assert bounded['counts']['total'] == len(options['entries'])

    # A note changes what the author said, not the decisions' standing.
    noted = next(e for e in options['entries'] if e['decision_kind'] == 'plan_objection' and not e['groupable'])
    after, receipt, _ = _apply(ctx, _capture(ctx), review_notes=[
        {'bound_decision': noted['bound_decision'], 'remark': 'Export is still open.',
         'reason': 's1 holds it; I answer it in the next revision.'}])
    assert receipt['status'] == 'applied', receipt
    again = view.review_note_options(ctx)
    assert [e['history_role'] for e in again['entries']] == [role or 'unknown' for role in produced]
    assert any(e['representation'] == 'actor_review_note' for e in again['entries'])
    assert bounded_review_menu(ctx, again, limit=400)['counts']['by_history_role'] == expected

    # A row whose producer named no role is unknown, never current.
    unknown = review_menu_preview(
        {'entries': [{'decision_ref': 'decision:x', 'decision_kind': 'plan_finding', 'representation': 'full',
                      'reason': 'not_selected', 'groupable': False}]}, 100000, source=source, source_status='retained')
    assert unknown['counts']['by_history_role'] == {'unknown': 1}


@pytest.mark.parametrize(('binding', 'reachable'), [
    ({'start_char': 9000}, False), ({'start_line': 2}, False),
    ({'start_char': 0, 'max_chars': 71}, False), ({'start_line': 1, 'max_chars': 71}, True),
    ({}, True), ({'start_char': 0}, True), ({'start_char': 0, 'max_chars': 9000}, True),
])
def test_review_menu_reader_must_cover_the_json_after_argument_binding(tmp_path, binding, reachable):
    from ouroboros.context_review_menu import bounded_review_menu
    from ouroboros.tools.tool_context import ToolContext
    from tests._tool_result_delivery_shared import read_ceiling, read_menu_json

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="menu-coverage",
                      task_contract={"capability_ceiling": read_ceiling(bindings=binding.items())})
    decisions = {"entries": [{"decision_ref": f"decision:{i}", "label": "file preview"} for i in range(45)]}
    menu = bounded_review_menu(ctx, decisions, 1800)
    assert menu["counts"]["total"] == 45 and menu["remaining_entries"] > 0
    if reachable:
        fixed = 'start_char' in binding
        assert menu['source_status'] == ('retained_fixed_cursor' if fixed else 'retained')
        assert read_menu_json(ctx, menu['source'], multipage=not fixed) == decisions
        if fixed:
            from ouroboros.tool_result_delivery import render_result_view
            from ouroboros.tools.core_file_tools import _read_file

            result = _read_file(ctx, **menu['source']['read']['arguments'])
            assert 'decision:22' in result and 'next start_char=' not in result
            shown, view = render_result_view(result, head_chars=60, tail_chars=60, tool_name='read_file')
            assert view and view['omitted_ranges'] and 'decision:22' not in shown
            assert 'cannot advance' in menu['rule'] and '[Current review decisions]' in menu['rule']
    else:
        assert menu["source_status"] == "reader_unavailable" and "source" not in menu
        assert "[Current review decisions]" in menu["rule"]


@pytest.mark.parametrize('failed_read', [1, 2], ids=['continue-ancestry', 'concluded-records'])
def test_review_dispute_stops_on_one_refused_result_read(tmp_path, monkeypatch, failed_read):
    from ouroboros import task_results
    from ouroboros.review_history import complete_reads, review_dispute_history
    from ouroboros.store_connections import StoreBusy

    busy = StoreBusy('synthetic one-shot task result contention', reason='contention')
    reads = []

    def read_document(root, task_id):
        reads.append(task_id)
        if len(reads) == failed_read:
            raise busy
        return {'task_id': task_id, 'status': 'running'}

    def dispute():
        return review_dispute_history(drive_root=tmp_path, repo_root=None, task_id='synthetic')

    monkeypatch.setattr(task_results, 'read_document', read_document)
    # No callbacks supplied by the test. Both production readers turn this fault
    # into a shorter answer when read alone, and only the selected read fails.
    with pytest.raises(StoreBusy) as refused, complete_reads():
        dispute()
        pytest.fail('the failed dispute returned before the authored selection could stop')
    assert refused.value is busy and reads == ['synthetic'] * failed_read
    reads.clear()
    dispute()  # a fresh, ordinary read keeps its best-effort contract
    assert reads == ['synthetic', 'synthetic']


def test_review_selection_does_not_read_the_next_seat_after_a_storage_gap(tmp_path, monkeypatch):
    from ouroboros import review_ledger
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.review_history import complete_reads, review_dispute_history

    record = {'record_id': 'round', 'task_id': 'synthetic', 'surface': 'change', 'rows': [
        {'seat_id': seat, 'source_refs': [dict(role='response', status='retained', seat_id=seat,
                                             ref={'sha256': c * 64})]}
        for seat, c in [('first', 'a'), ('later', 'b')]]}
    monkeypatch.setattr(review_ledger, 'load_record', lambda *_: record)
    busy = EvidenceUnavailable('synthetic seat source still busy after its fallbacks', reason='busy')
    calls = []

    def read_source(root, task, ref):
        calls.append(ref['seat_id'])
        if ref['seat_id'] == 'first':
            raise busy
        return b'later review'

    def dispute():
        return review_dispute_history(drive_root=tmp_path, repo_root=None, task_id='synthetic', include_records=['round'])

    monkeypatch.setattr(review_ledger, 'read_source', read_source)
    with pytest.raises(EvidenceUnavailable) as refused, complete_reads():
        dispute()
    assert refused.value is busy and calls == ['first']
    assert dispute()['rounds'][0]['reviewers'][1]['response']['text'] == 'later review'
    assert calls == ['first', 'first', 'later']


def test_review_selection_stops_the_plan_walk_before_the_next_wave(harness, monkeypatch):
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.review_history import complete_reads
    from ouroboros.tools import plan_review_artifacts as artifacts

    ctx = harness.make_ctx()
    state = {'waves': [{'wave_artifact': {'path': path}} for path in ('first', 'later')]}
    calls = []
    busy = EvidenceUnavailable('synthetic unresolved plan wave contention', reason='busy')

    def read_wave(root, task, ref):
        calls.append(ref['path'])
        if ref['path'] == 'first':
            raise busy
        raise FileNotFoundError(ref['path'])

    monkeypatch.setattr(artifacts, 'read_wave', read_wave)
    with pytest.raises(EvidenceUnavailable) as refused, complete_reads():
        view.current_plan_history(ctx, state=state)
    assert refused.value is busy and calls == ['first']
    history = artifacts.plan_review_dispute_history(ctx.drive_root, ctx.task_id, state)
    assert history['status'] == 'source_unavailable' and calls == ['first', 'first', 'later']


def test_busy_container_does_not_mask_hard_exact_pack_read_refusal(tmp_path, monkeypatch):
    from ouroboros import evidence_packs as packs, store, task_source_store as tss
    from ouroboros.review_history import complete_reads, read_refusal, read_review_input

    hard = store.StoreBusy('synthetic uninspectable evidence index', reason='uninspectable')
    pack_wait = []

    def refuse_container(*args, **kwargs):
        raise tss.ContainerLockBusy('synthetic busy checkpoint container')

    def refuse_index(*args, **kwargs):
        pack_wait.append(store.bounded_wait(10))
        raise hard

    packs.packs_dir(tmp_path).mkdir(parents=True)
    monkeypatch.setattr(tss, '_ro_conn', refuse_container)
    monkeypatch.setattr(packs, '_own_placements', lambda *a, **kw: ([], [packs.SidecarCorrupt('no verified sidecar')]))
    monkeypatch.setattr(packs, 'open_index', refuse_index)
    path = f'source_handles/context_checkpoints/test-{"0" * 64}.json'
    with pytest.raises(packs.EvidenceUnavailable) as wrapped:
        packs.handle_bytes(tmp_path, 'synthetic', path)
    assert wrapped.value.reason == 'busy' and read_refusal(wrapped.value) is hard
    with pytest.raises(store.StoreBusy) as refused, complete_reads():
        read_review_input(packs.handle_bytes, tmp_path, 'synthetic', path)
    assert refused.value is hard and pack_wait == [0, 0]


def test_a_rejected_notes_words_stay_the_escape_they_came_with_in_the_fold_receipt(harness):
    """#6699: A model may escape half a surrogate pair in a review note's remark or reason, and the fold rejects
    the note (its decision is stale). The receipt copies the note's words as the fold prints them: a receipt
    that could not be encoded ended the work at the round boundary that writes it."""
    ctx = first_plan(harness)
    note = notes_for(ctx)[-1]
    stale = deepcopy(note)
    stale["bound_decision"]["content_sha256"] = "0" * 64  # a decision no longer current
    stale["remark"] = "Half \ud83d a pair."
    after, receipt, _ = _apply(ctx, _capture(ctx), review_notes=[stale])
    assert receipt["status"] == "applied", receipt
    gap = next(gap for gap in receipt["review_notes"]["unshortened"]
               if gap["reason"] == "stale_or_unknown_decision")
    assert gap["selection"]["remark"] == r"Half \ud83d a pair."  # the escape it came with, not the half
    # The fold's own write of the receipt: it must encode.
    written = json.dumps({"stage": "candidate_materialization", "published": False, "receipt": receipt},
                         ensure_ascii=False, sort_keys=True).encode("utf-8")
    assert json.loads(written)["receipt"]["status"] == "applied"
