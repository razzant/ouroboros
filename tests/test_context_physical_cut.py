"""Only physical pressure can move old delivered whole rows to their exact reader."""
import copy
import hashlib
import json
from types import SimpleNamespace

import pytest

from ouroboros.artifacts import read_actor_source_bytes
from ouroboros.context_budget import bound_host_row
from ouroboros.context_fit import estimate_context_prompt_tokens
from ouroboros.context_renewal import physical_window_cut, renew_after_refusal


def conversation():
    return [{'role': 'system', 'content': 'Required core.'}, {'role': 'user', 'content': 'Assignment.'},
            *[bound_host_row(kind, f'{i} Ж e\u0301\r\n' * 2000) for i in range(8)
              for kind in ('owner_words', 'owner_dialogue')],
            bound_host_row('owner_words', 'Newest owner turn.'),
            {'role': 'assistant', 'content': 'Current tail.'}]


def test_physical_cut_keeps_whole_rows_oldest_first_and_exact_checkpoint(tmp_path):
    rows = conversation(); original = copy.deepcopy(rows)
    budget = estimate_context_prompt_tokens(rows) // 2
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='cut',
                                       measure=estimate_context_prompt_tokens, usable=budget)
    assert receipt and estimate_context_prompt_tokens(kept) <= budget
    assert receipt['positions'] == list(range(2, receipt['positions'][-1] + 1))
    exact = json.loads(read_actor_source_bytes(tmp_path, 'cut', receipt['source']))
    assert rows == original == exact
    assert kept[:2] == rows[:2] and kept[-2:] == rows[-2:]
    for i, row in enumerate(rows):
        assert (row not in kept) == (i in receipt['positions'])
    assert "window's physical cut" in kept[2]['content']


def test_fitting_view_and_irreducible_tail_never_cut(tmp_path):
    for usable in (estimate_context_prompt_tokens(conversation()) + 1, 1):
        rows = conversation(); before = copy.deepcopy(rows)
        kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='cut',
                                           measure=estimate_context_prompt_tokens, usable=usable)
        assert receipt is None and kept == rows == before


@pytest.mark.parametrize("reply", ["passage", "whole_row"])
def test_a_fresh_reply_keeps_its_earlier_shared_source_during_a_physical_cut(tmp_path, reply):
    """A fresh selection of an earlier source, or a fresh Reply to a whole row whose words stand above, names that
    source by its digest: a physical cut keeps the source beside it."""
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY, REPLY_SOURCE_SHA_KEY
    from ouroboros.reply_source import append_reply_source

    rows, owner = conversation()[:2], SimpleNamespace(_owner_directives=[])
    source = {"address": "row:1@source#0123456789ab", "author": "Ouroboros", "text": "North trail. South gate.",
              "attachments": [{"name": "map.pdf", "mime": "application/pdf", "size": 55}]}

    def replied(text, start):
        return {**source, "excerpt": {"text": text, "start_utf16": start}} if reply == "passage" else source

    append_reply_source(rows, owner, replied("North trail", 0), owner=True)
    full = rows[2]
    rows.append(bound_host_row("owner_words", "First question."))
    rows.extend(conversation()[2:-2])
    append_reply_source(rows, owner, replied("South gate", 13), owner=True)
    rows.append(bound_host_row("owner_words", "Second question."))
    rows.append({"role": "assistant", "content": "Current tail."})
    assert rows[-3][REPLY_SOURCE_SHA_KEY] == full[HOST_TEXT_SHA_KEY]
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id="shared-source",
                                       measure=estimate_context_prompt_tokens,
                                       usable=estimate_context_prompt_tokens(rows) // 2)
    assert receipt and full in kept and "map.pdf" in full["content"]
    assert kept[-3:] == rows[-3:] and 2 not in receipt["positions"]
    assert json.loads(read_actor_source_bytes(tmp_path, "shared-source", receipt["source"])) == rows


def test_physical_cut_keeps_fresh_reply_citation_and_never_bisects_an_older_reply(tmp_path):
    old_quote = bound_host_row('reply_citation', 'An old citation.' * 800)
    old_words = bound_host_row('owner_words', 'My old reply.' * 100)
    fresh_quote = bound_host_row('reply_citation', 'A fresh citation.' * 800)
    fresh_words = bound_host_row('owner_words', 'My newest reply.')
    facts = bound_host_row('return_facts', 'Facts before my words.')
    rows = [*conversation()[:2], old_quote, facts, old_words, {'role': 'assistant', 'content': 'Earlier answer.'},
            fresh_quote, facts, fresh_words, {'role': 'assistant', 'content': 'Current tail.'}]
    budget = estimate_context_prompt_tokens(rows) - 500
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='cited-cut',
                                       measure=estimate_context_prompt_tokens, usable=budget)
    assert receipt['positions'] == [2, 3, 4, 5]  # the earlier answer first, then the cited pair, never bisected
    assert kept[-4:] == rows[-4:]
    assert json.loads(read_actor_source_bytes(tmp_path, 'cited-cut', receipt['source'])) == rows
    cut, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='cited-cut',
                                      measure=estimate_context_prompt_tokens, usable=1)
    assert cut == rows and receipt is None


def test_physical_cut_takes_an_older_full_source_alone_and_keeps_the_fresh_source_beside_its_selection(tmp_path):
    """A source is its own host row before its selection: an older one leaves alone (its selection and the words stay a
    pair); the newest turn's source, selection and words are one protected run."""
    old_source = bound_host_row('reply_citation', '[Full source from Ouroboros at row:old]\n' + 'An old source.' * 800)
    old_quote = bound_host_row('reply_citation', 'An old selection.')
    old_words = bound_host_row('owner_words', 'My old reply.' * 100)
    fresh_source = bound_host_row('reply_citation', '[Full source from Ouroboros at row:new]\n' + 'A fresh source.' * 800)
    fresh_quote = bound_host_row('reply_citation', 'A fresh selection.')
    fresh_words = bound_host_row('owner_words', 'My newest reply.')
    rows = [*conversation()[:2], old_source, old_quote, old_words, {'role': 'assistant', 'content': 'Earlier answer.'},
            fresh_source, fresh_quote, fresh_words, {'role': 'assistant', 'content': 'Current tail.'}]
    total, source = estimate_context_prompt_tokens(rows), estimate_context_prompt_tokens([old_source])
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='source-cut',
                                       measure=estimate_context_prompt_tokens, usable=total - (source - 400))
    assert receipt['positions'] == [2, 5], 'the earlier answer, then the older source alone'
    assert old_quote in kept and old_words in kept and kept[-4:] == rows[-4:]
    # The departed source stays readable exactly: the surviving cut record names the checkpoint that holds it.
    assert any(json.dumps(receipt['source'], sort_keys=True) in str(row.get('content')) for row in kept)
    assert json.loads(read_actor_source_bytes(tmp_path, 'source-cut', receipt['source']))[2] == old_source
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='source-cut-more',
                                       measure=estimate_context_prompt_tokens, usable=total - (source + 20))
    assert receipt['positions'] == [2, 3, 4, 5], 'the older selection leaves only with its words'
    assert kept[-4:] == rows[-4:], 'the newest source, selection and words never leave'


def test_text_refusal_uses_same_physical_cut_without_changing_round_or_dispatch(tmp_path):
    rows = conversation()
    ctx = SimpleNamespace(messages=rows, accumulated_usage={'_context_refusal_round': 3,
        '_context_capacity_total_tokens': estimate_context_prompt_tokens(rows) // 2 + 1000,
        '_context_response_reserve_tokens': 1000}, drive_root=tmp_path, drive_logs=tmp_path/'logs',
        task_id='text-cut', round_idx=3, event_queue=None, tool_schemas=[])
    tools = SimpleNamespace(_ctx=SimpleNamespace(messages=rows))
    assert renew_after_refusal(ctx, tools)
    assert ctx.round_idx == 3 and ctx.accumulated_usage['_context_refusal_round'] == 3
    assert "window's physical cut" in rows[2]['content']
    assert rows[-1]['content'] == 'Current tail.'


def test_repeated_growth_keeps_one_cut_record_and_its_exact_predecessor_readable(tmp_path):
    original = conversation()
    budget = estimate_context_prompt_tokens(original) // 2
    first, one = physical_window_cut(original, drive_root=tmp_path, task_id='cut',
                                     measure=estimate_context_prompt_tokens, usable=budget)
    old_address = first[2]
    grown = [*first, *conversation()[2:]]
    second, two = physical_window_cut(grown, drive_root=tmp_path, task_id='cut',
                                      measure=estimate_context_prompt_tokens, usable=budget)
    assert two and estimate_context_prompt_tokens(second) <= budget
    assert sum(r.get('_host_context_kind') == 'context_physical_cut' for r in second) == 1
    exact = json.loads(read_actor_source_bytes(tmp_path, 'cut', two['source']))
    assert exact[two['previous_cuts'][0]] == old_address
    assert json.loads(read_actor_source_bytes(tmp_path, 'cut', one['source'])) == original


def _quiet_owner_conversation():
    """C11's shape: early owner words and outward replies, the newest owner turn, then hours of the mind's tool work,
    prose and roster snapshots (each superseding the one before) before the current exchange."""
    rows = [{'role': 'system', 'content': 'Required core.'}, {'role': 'user', 'content': 'Assignment.'}]
    rows += [bound_host_row(kind, f'early {kind} {i} ' * 400) for i in range(3) for kind in ('owner_words', 'owner_dialogue')]
    rows.append(bound_host_row('owner_words', 'Newest owner turn: go on.'))
    for n in range(6):
        rows.append({'role': 'assistant', 'content': '', 'tool_calls': [{'id': f'c{n}', 'type': 'function',
                     'function': {'name': 'read_file', 'arguments': '{}'}}]})
        rows.append({'role': 'tool', 'tool_call_id': f'c{n}', 'content': f'tool result {n} ' * 600})
        rows.append({'role': 'assistant', 'content': f'My reasoning after result {n}. ' * 120})
        rows.append(bound_host_row('ouroboros_roster_snapshot', f'roster change {n} ' * 200))
    rows.append({'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'now', 'type': 'function',
                 'function': {'name': 'read_file', 'arguments': '{}'}}]})
    rows.append({'role': 'tool', 'tool_call_id': 'now', 'content': 'The result the work is acting on.'})
    return rows


def test_a_long_quiet_owner_keeps_his_words_while_later_host_rows_tool_units_and_prose_leave(tmp_path):
    """Owner 29.10 «1. A» lets the oldest rows leave to an exact copy by address and the work go on; CHECKLISTS item 18
    puts the owner's words last: hours of work after the newest owner turn are not protected for their position.
    Superseded host copies go first (the current snapshot stays: its producer would send it again), then tool units,
    then the mind's prose; the owner's earlier words and outward replies stay while anything else can pay, the newest
    owner turn and the newest exchange always stay, and the address record sits at the first removed position."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    rows = _quiet_owner_conversation(); original = copy.deepcopy(rows)
    owner = {i for i, row in enumerate(rows) if row.get(HOST_CONTEXT_KIND_KEY) in ('owner_words', 'owner_dialogue')}
    snapshots = [i for i, row in enumerate(rows) if row.get(HOST_CONTEXT_KIND_KEY) == 'ouroboros_roster_snapshot']
    budget = estimate_context_prompt_tokens(rows) - estimate_context_prompt_tokens([rows[i] for i in snapshots]) // 2
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='quiet',
                                       measure=estimate_context_prompt_tokens, usable=budget)
    assert receipt and estimate_context_prompt_tokens(kept) <= budget
    gone = set(receipt['positions'])
    assert gone and gone <= set(snapshots[:-1]) and rows[snapshots[-1]] in kept
    assert not gone & owner and rows == original
    assert kept[min(gone)][HOST_CONTEXT_KIND_KEY] == 'context_physical_cut' and kept[-2:] == rows[-2:]
    work = estimate_context_prompt_tokens([r for i, r in enumerate(rows) if i > 9 and i < len(rows) - 2
                                           and r.get(HOST_CONTEXT_KIND_KEY) is None])
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='quiet',
                                       measure=estimate_context_prompt_tokens,
                                       usable=estimate_context_prompt_tokens(rows) - work)
    gone = set(receipt['positions'])
    assert not gone & owner, 'tool units and prose leave before any of the owner words'
    assert any(rows[i].get('role') == 'tool' for i in gone) and kept[-2:] == rows[-2:]
    assert any(r.get(HOST_CONTEXT_KIND_KEY) == 'owner_words' and 'Newest owner turn' in r['content'] for r in kept)


def test_when_only_the_owners_dialogue_can_pay_its_oldest_rows_leave_and_the_newest_turn_stays(tmp_path):
    """The other direction: with nothing but dialogue to spend, the cut still fits by the oldest owner rows by exact
    address (the 7026c7119 capability), never the newest owner turn or the current exchange."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    rows = conversation()
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='dialogue',
                                       measure=estimate_context_prompt_tokens,
                                       usable=estimate_context_prompt_tokens(rows) // 2)
    assert receipt and receipt['positions'][0] == 2
    assert all(rows[i].get(HOST_CONTEXT_KIND_KEY) in ('owner_words', 'owner_dialogue') for i in receipt['positions'])
    assert kept[-2:] == rows[-2:]


_ANTHROPIC = {'provider': 'anthropic', 'base_url': 'https://anthropic.example/v1', 'resolved_model': 'test-model'}
_RESPONSES = {'provider': 'openai', 'api_surface': 'responses', 'base_url': 'https://api.openai.com/v1',
              'resolved_model': 'gpt-test'}


def _native_call(transport, ids, thought):
    """The mind's call of ``ids`` with the native continuation its route's own custody retains for replay."""
    from ouroboros.anthropic_native_custody import retain_native_assistant_content
    from ouroboros.openai_responses_custody import retain_items
    from tests.test_context_view_tool import _own_call

    arguments = {'working_note': 'Measured.'}
    row = _own_call(ids[0], arguments)
    row['tool_calls'] += [{**row['tool_calls'][0], 'id': call_id} for call_id in ids[1:]]
    if transport == 'anthropic':
        return retain_native_assistant_content(row, [
            {'type': 'thinking', 'thinking': thought, 'signature': 'synthetic'},
            *({'type': 'tool_use', 'id': call_id, 'name': 'compact_context', 'input': arguments} for call_id in ids)],
            _ANTHROPIC)
    return retain_items(row, [{'type': 'reasoning', 'id': 'rs_1', 'encrypted_content': thought},
        *({'type': 'function_call', 'call_id': call_id, 'name': 'compact_context', 'arguments': json.dumps(arguments)}
          for call_id in ids)], _RESPONSES, 'completed')


def _answered_after(transport, call, text):
    """The mind's next answered reply, which consumed ``call``'s replay (as the routes' own markers record it)."""
    from ouroboros.anthropic_native_custody import ANTHROPIC_CONSUMED_RECEIPTS_KEY, ANTHROPIC_NATIVE_RECEIPT_KEY
    from ouroboros.openai_responses_custody import RESPONSES_CONSUMED_KEY, RESPONSES_RECEIPT_KEY

    if transport == 'anthropic':
        return {'role': 'assistant', 'content': text,
                ANTHROPIC_CONSUMED_RECEIPTS_KEY: [call[ANTHROPIC_NATIVE_RECEIPT_KEY]['content_sha256']]}
    return {'role': 'assistant', 'content': text, RESPONSES_CONSUMED_KEY: [call[RESPONSES_RECEIPT_KEY]['items_sha256']]}


@pytest.mark.parametrize('transport', ['anthropic', 'responses'])
def test_a_call_leaves_only_with_all_its_results_and_never_while_its_native_replay_is_unconsumed(tmp_path, transport):
    """A call and every result after it are one unit, complete or not, with what arrived between them (an image a
    viewing call attached while its batch ran), whether or not the mind may fold them; an exchange whose native
    reasoning the provider must still replay beside its results stays whole wherever it sits (here my human's words
    arrived while its results waited): a cut fitting by dropping such a call would leave its results alone in the next
    request. A consumed older exchange still leaves, call and results together."""
    from ouroboros.anthropic_native_custody import anthropic_tool_unit_active
    from ouroboros.openai_responses_custody import responses_tool_unit_active
    active = anthropic_tool_unit_active if transport == 'anthropic' else responses_tool_unit_active
    price = estimate_context_prompt_tokens

    def call(ids, path):
        return {'role': 'assistant', 'content': '', 'tool_calls': [{'id': i, 'type': 'function', 'function': {
            'name': 'read_file', 'arguments': json.dumps({'path': path})}} for i in ids]}
    caption = '[image: shot.png; original: /original/shot.png]'
    old = _native_call(transport, ['o1', 'o2'], 'Old reasoning.')
    new = _native_call(transport, ['n1', 'n2'], 'Measured privately. ' * 600)
    rows = [{'role': 'system', 'content': 'Required core.'}, {'role': 'user', 'content': 'Assignment.'},
            call(['p1', 'p2'], 'p' * 16000), {'role': 'tool', 'tool_call_id': 'p1', 'content': 'Only one result came.'},
            call(['v1'], 'v' * 16000), {'role': 'user', 'content': [{'type': 'text', 'text': caption}, {
                'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,iVBORw0KGgo='}, '_caption': caption,
                '_source_path': '/original/shot.png'}]}, {'role': 'tool', 'tool_call_id': 'v1', 'content': 'Attached.'},
            old, *({'role': 'tool', 'tool_call_id': i, 'content': f'old result {i} ' * 300} for i in ('o1', 'o2')),
            _answered_after(transport, old, 'Both old results read.'),
            new, *({'role': 'tool', 'tool_call_id': i, 'content': 'accepted'} for i in ('n1', 'n2')),
            bound_host_row('owner_words', 'Newest owner turn.')]
    assert not active(rows, 7, 9) and active(rows, 11, 13)
    before = copy.deepcopy(rows)
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='native', measure=price,
                                       usable=price([*rows[:2], *rows[11:]]))
    assert receipt is None and kept == rows == before, 'only the unconsumed call could pay: no cut'
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='native', measure=price,
                                       usable=price(rows) - price([rows[2]]) // 2)
    assert receipt['positions'] == [2, 3], 'the older incomplete call leaves only with the result it has'
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='native', measure=price,
                                       usable=price(rows) - price(rows[2:4]) - price([rows[4]]) // 2)
    assert receipt['positions'] == [2, 3, 4, 5, 6], 'the viewing call leaves with its image and its result'
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='native', measure=price,
                                       usable=price(rows) - price(rows[2:7]) - price(rows[7:10]) // 2)
    assert receipt['positions'] == list(range(2, 10)) and kept[-4:] == rows[-4:]


@pytest.mark.parametrize('transport', ['anthropic', 'responses'])
def test_the_text_refusal_never_publishes_a_result_without_its_native_call(tmp_path, transport):
    """The ordinary refusal path, where small finished batches make the indexed seed save nothing: the current native
    exchange after my human's newest turn keeps its call beside its result; older batches pay instead."""
    from ouroboros.context_renewal import renewal_view
    price = estimate_context_prompt_tokens
    current = _native_call(transport, ['current'], 'Measured privately. ' * 240)
    result = {'role': 'tool', 'tool_call_id': 'current', 'content': 'OK'}
    for count in (4, 12, 30, 70, 160):
        rows = [{'role': 'system', 'content': 'Core.'}, {'role': 'user', 'content': 'Assignment.'}]
        for i in range(count):
            rows += [{'role': 'assistant', 'content': '', 'tool_calls': [{'id': str(i), 'type': 'function',
                      'function': {'name': 'read_file', 'arguments': '{}'}}]},
                     {'role': 'tool', 'tool_call_id': str(i), 'content': 'OK'}]
        rows += [bound_host_row('owner_words', 'Please verify.'), current, result]
        if renewal_view(rows, observation=None, drive_root=tmp_path, task_id='seed', measure=price)[1] is None:
            break
    else:
        pytest.fail('every indexed seed saved room; the fixture no longer reaches the physical cut')

    def refused(capacity):
        ctx = SimpleNamespace(messages=rows, accumulated_usage={'_context_refusal_round': 1,
            '_context_capacity_total_tokens': capacity, '_context_response_reserve_tokens': 0}, drive_root=tmp_path,
            drive_logs=tmp_path / 'logs', task_id='native-text', round_idx=1, event_queue=None, tool_schemas=[])
        return renew_after_refusal(ctx, SimpleNamespace(_ctx=SimpleNamespace(messages=rows)))

    before = copy.deepcopy(rows)
    assert not refused(600) and rows == before, 'only the current call could pay: no view is published'
    assert refused(price(rows) - price(rows[2:8]))
    assert rows[-2:] == [current, result] and before[2] not in rows


def test_an_arrival_nobody_has_acted_on_stays_until_the_first_act(tmp_path):
    """Before the mind's first act nothing after my human's newest turn has been seen: a child's report delivered
    there stays (the mailbox already gave it up, so no later drain brings it back). Once the mind has acted after it,
    the report is older work like any other and may leave, after the clock that request consumed. A note the mind
    wrote at its own fold is such an act, though the host returns it as its own row (ARCHITECTURE §10 invariant 33);
    the memory floor's account of owner commitments, built the same way (``memory_floor.owner_note_capsule``), is not."""
    from ouroboros import context_compaction as cc
    from ouroboros.send_clock import CLOCK_ROW_NAME
    from tests._working_notes import _note, _request
    price = estimate_context_prompt_tokens
    rows = [{'role': 'system', 'content': 'Core.'}, {'role': 'user', 'content': 'Assignment.'},
            bound_host_row('owner_words', 'Review the measurements the child is sending.'),
            {'role': 'user', 'content': '[Task message from child]: ' + 'Measurement from the child. ' * 1200},
            bound_host_row(CLOCK_ROW_NAME, 'Current time.')]
    before = copy.deepcopy(rows)
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='unseen', measure=price,
                                       usable=price(rows) // 2)
    assert receipt is None and kept == rows == before
    ctx = SimpleNamespace(messages=rows, accumulated_usage={'_context_refusal_round': 1,
        '_context_capacity_total_tokens': price(rows) // 2, '_context_response_reserve_tokens': 0}, drive_root=tmp_path,
        drive_logs=tmp_path / 'logs', task_id='unseen', round_idx=1, event_queue=None, tool_schemas=[])
    assert not renew_after_refusal(ctx, SimpleNamespace(_ctx=SimpleNamespace(messages=rows))) and rows == before
    acted = [*rows, {'role': 'assistant', 'content': 'The measurements in the report agree.'}]
    kept, receipt = physical_window_cut(acted, drive_root=tmp_path, task_id='seen', measure=price,
                                       usable=price(acted) // 2)
    assert receipt['positions'] == [3, 4] and kept[-1] == acted[-1]
    note = _note(tmp_path / 'fold', 'The measurements in the report agree.')
    told = [{'role': 'user', 'content': 'Keep the staging database.'}]
    unit = cc._unit_from_slice(told, 0, 0, trace_refs_by_tool_call_id={}, measurement_density=1.0)
    floor = cc._capsule_message(unit, 'My human asked me to keep the staging database.', [cc._part(
        unit.unit_id, unit.source_text)], {'kind': 'context_checkpoints', 'path': 'owner.json'}, _request(told))[0]
    assert note['role'] == floor['role'] == 'user' and floor['content'][0]['_context_capsule']['authorship'] == 'actor'
    for after, act in ((note, True), (floor, False)):
        later = [*rows, after]
        kept, receipt = physical_window_cut(later, drive_root=tmp_path, task_id='later', measure=price,
                                           usable=price(later) // 2)
        assert (receipt or {}).get('positions') == ([3, 4] if act else None) and kept[-1] == after, act



def test_a_batch_an_outward_message_closed_stays_until_the_mind_answers_after_it(tmp_path):
    """After a batch's results the host appends its review updates and then the record of an outward message (role
    assistant, typed outward dialogue, bound to its text at ``tools/owner_delivery``): no answer to those results, so
    the batch stays with the newest exchange, and a window only it could pay for cuts nothing, also once my human
    answers that message or speaks after a plain batch, until the mind replies after it. Completed speech in a call
    is the same kind without the binding: it is the mind's answer, so the batch it answered pays before my human's
    older instruction, also when a receipt published after that speech closes it, and a call keeps sliding."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.review_history_view import REVIEW_CONTEXT_INDEX_KEY
    from ouroboros.send_clock import CLOCK_ROW_NAME
    price = estimate_context_prompt_tokens

    def call(*named):
        return {'role': 'assistant', 'content': '', 'tool_calls': [{'id': call_id, 'type': 'function', 'function': {
            'name': name, 'arguments': '{}'}} for call_id, name in named]}

    def spoken(text):
        return {'role': 'assistant', HOST_CONTEXT_KIND_KEY: 'owner_dialogue', 'content': text}
    head = [{'role': 'system', 'content': 'Core.'}, {'role': 'user', 'content': 'Assignment.'}]
    batch = [call(('r', 'read_file'), ('s', 'send_user_message')),
             {'role': 'tool', 'tool_call_id': 'r', 'content': 'Unseen result. ' * 400},
             {'role': 'tool', 'tool_call_id': 's', 'content': 'OK: delivered'}]
    def outward(text):  # as ``tools/owner_delivery`` writes it
        return {**bound_host_row('owner_dialogue', '[Owner-directed dialogue; host delivery facts, not owner '
                                 'instructions]\n{}\n[Exact addressed text]\n' + text), 'role': 'assistant'}
    receipt = outward('Done, see the report.')
    review = {'role': 'user', 'content': 'Current review decisions.', REVIEW_CONTEXT_INDEX_KEY: True}
    clock = bound_host_row(CLOCK_ROW_NAME, 'Current time.')
    owner = bound_host_row('owner_words', 'Newest owner turn.')
    for tail in ([receipt, clock], [review, receipt, clock], [receipt, outward('And the log.'), clock],
                 [receipt, bound_host_row('owner_words', 'Thanks.'), clock],
                 [bound_host_row('owner_words', 'Anything else?'), clock]):
        rows = [*head, owner, *batch, *tail]
        before = copy.deepcopy(rows)
        kept, cut = physical_window_cut(rows, drive_root=tmp_path, task_id='closed', measure=price,
                                       usable=price(rows) - price([batch[1]]) // 2)
        assert cut is None and kept == rows == before, 'the batch nobody answered stays'
    answered = [*head, owner, *batch, receipt, clock, {'role': 'assistant', 'content': 'The report says it is green.'}]
    kept, cut = physical_window_cut(answered, drive_root=tmp_path, task_id='answered', measure=price,
                                   usable=price(answered) - price([batch[1]]) // 2)
    assert {3, 4, 5} <= set(cut['positions']), 'answered, the batch is older work'
    older = bound_host_row('owner_words', 'Keep the staging database. ' * 120)
    answer = [*head, older, spoken('Understood.'), bound_host_row('owner_words', 'What does the log say?'),
              call(('l', 'read_file')), {'role': 'tool', 'tool_call_id': 'l', 'content': 'Log entry. ' * 400},
              spoken('The log says the job finished at noon.')]
    kept, cut = physical_window_cut(answer, drive_root=tmp_path, task_id='spoken', measure=price,
                                   usable=price(answer) - price([answer[6]]) // 2)
    assert cut['positions'] == [5, 6] and older in kept, 'the answered batch pays before the older instruction'
    queued = [*answer, outward('The log says the job finished at noon.')]
    kept, cut = physical_window_cut(queued, drive_root=tmp_path, task_id='queued', measure=price,
                                   usable=price(queued) - price([queued[6]]) // 2)
    assert cut['positions'] == [5, 6] and older in kept, 'a receipt after the spoken answer walks back no further'
    meeting = [*head, bound_host_row('owner_words', 'First question.'), spoken('First answer. ' * 300),
               call(('t', 'read_file')), {'role': 'tool', 'tool_call_id': 't', 'content': 'Looked up. ' * 400},
               spoken('Here is what I found. ' * 50), bound_host_row('owner_words', 'Second question.'),
               spoken('Second answer.')]
    kept, cut = physical_window_cut(meeting, drive_root=tmp_path, task_id='call', measure=price,
                                   usable=price(meeting) - price([meeting[5]]) // 2)
    assert cut['positions'] == [4, 5], 'the older batch slides out of the call first'


def test_host_state_its_producer_would_restate_stays_and_a_superseded_copy_really_pays(tmp_path, monkeypatch):
    """The pre-send producers state their current facts again whenever no visible copy does, so cutting the current
    mark changes or roster notes would free nothing for the next request; a roster note every statement of which later
    ones make anew is not stated again and really pays."""
    from ouroboros import peer_roster
    from ouroboros.mark_anchors import append_mark_changes
    from tests.test_mark_anchors import _chronicle_write, _memory_mark, _running, ctx_for, mark
    from tests.test_peer_roster_changes import _roster
    price = estimate_context_prompt_tokens
    head = [{'role': 'system', 'content': 'Core.'}, {'role': 'user', 'content': 'Assignment.'},
            bound_host_row('owner_words', 'Current owner turn.')]
    peer, reader = ctx_for(tmp_path, 'writer'), _running(tmp_path, 'reader')
    assert json.loads(_chronicle_write(peer, kind='note', text='Journal baseline'))['ok']
    for i in range(9):
        made = mark(peer, f'Consider measured case {i}.', {'tool': 'read_file'}, scope='global')
        assert json.loads(_memory_mark(peer, release_ids=[made['mark_id']], reason=f'Case {i} was measured.'))['ok']
    rows = copy.deepcopy(head)
    assert append_mark_changes(reader, rows)
    rows.append({'role': 'assistant', 'content': 'I have assessed these results.'})
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='marks', measure=price,
                                       usable=price(rows) - price([rows[3]]) // 3)
    assert receipt is None and not append_mark_changes(reader, kept)
    state = _roster(32)
    monkeypatch.setattr(peer_roster, 'independent_roots', lambda _root: copy.deepcopy(state))
    observer = SimpleNamespace(task_id='observer', drive_root=tmp_path, task_metadata={})
    rows = copy.deepcopy(head)
    assert peer_roster.maybe_append_roster_note(observer, rows, tmp_path)
    state['roots'][7]['waiting'] = [{'kind': 'owner', 'since': '2026-10-09T13:00:00Z', 'quiz_id': 'q1'}]
    assert peer_roster.maybe_append_roster_note(observer, rows, tmp_path)
    rows.append({'role': 'assistant', 'content': 'Current exchange.'})
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='roster', measure=price,
                                       usable=price(rows) - price([rows[3]]) // 3)
    assert receipt is None and not peer_roster.maybe_append_roster_note(observer, kept, tmp_path)
    for root in state['roots']:
        root['status'] = 'pending'
    restarted = SimpleNamespace(task_id='observer', drive_root=tmp_path, task_metadata={})
    assert peer_roster.maybe_append_roster_note(restarted, rows, tmp_path)  # every root reads otherwise: all is said anew
    rows.append({'role': 'assistant', 'content': 'The roster changed; going on.'})
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='roster', measure=price,
                                       usable=price(rows) - price([rows[3]]) // 3)
    assert receipt['positions'] == [3] and rows[6] in kept
    assert not peer_roster.maybe_append_roster_note(restarted, kept, tmp_path), 'a superseded copy is not restated'


def test_a_row_its_producer_cannot_vouch_for_goes_with_the_dialogue(tmp_path):
    """Only a row whose producer still vouches for its visible text is machine material: a host row bound to its
    text, an address record with valid metadata, a dispute body bound to its review source. A typed row written
    before that binding, one an older merge appended my human's reply to (``test_context_provenance``), an address
    record without valid metadata and an unbound dispute body wait with the dialogue; no text is read."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
    from ouroboros.review_history_view import REVIEW_HISTORY_MESSAGE_KEY
    price = estimate_context_prompt_tokens
    head = [{'role': 'system', 'content': 'Core.'}, {'role': 'user', 'content': 'Assignment.'}]
    tail = [bound_host_row('owner_words', 'Current owner turn.'), {'role': 'assistant', 'content': 'Current exchange.'}]
    words = 'My correction stands. ' * 1100
    merged = bound_host_row(CONTEXT_FACTS_NAME, 'Round facts: measured.')
    merged['content'] += '\n\n---\n\n[Message from my human]: ' + words
    tool = [{'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'c1', 'type': 'function',
             'function': {'name': 'read_file', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'Prior output. ' * 3000}]
    for row, spent in ((bound_host_row('tool_manifest', words), [4]), (merged, [2, 3]),
                       ({'role': 'user', HOST_CONTEXT_KIND_KEY: 'tool_manifest', 'content': words}, [2, 3]),
                       ({'role': 'user', 'content': [{'type': 'text', 'text': words, '_context_capsule': {}}]},
                        [2, 3])):
        rows = [*head, *tool, row, *tail]
        kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='vouch', measure=price,
                                           usable=price(rows) - 1500)
        assert receipt['positions'] == spent and (row in kept) is (spent != [4]), row.get(HOST_CONTEXT_KIND_KEY)
    for bound, spent in ((True, [3]), (False, [2])):
        dispute = {'role': 'user', 'content': words, REVIEW_HISTORY_MESSAGE_KEY: {'version': 1, 'task_id': 'task',
            'visible_sha256': hashlib.sha256(words.encode('utf-8')).hexdigest() if bound else '0' * 64,
            'binding': {'kind': 'review_history_body', 'field': 'finding', 'content_sha256': 'b' * 64,
                        'source_ref': {'path': 'reviews/wave.json', 'size': 10, 'sha256': 'a' * 64}}}}
        rows = [*head, bound_host_row('owner_dialogue', 'Earlier outward reply. ' * 1000), dispute, *tail]
        kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='dispute', measure=price,
                                           usable=price(rows) - 1500)
        assert receipt['positions'] == spent, f'bound={bound}'


def test_a_chosen_read_keeps_its_whole_batch_with_its_image_at_the_cut_and_in_the_seed(tmp_path):
    """A picture a tool attached stands right behind its batch's answers, in a history saved before that between the
    calls and their results. A range the mind asked for keeps its whole batch at the cut and in the renewal seed, the
    picture too; a plain read, and a range whose call never started, leave with their batch."""
    from ouroboros.context_renewal import renewal_seed
    from ouroboros.loop_messages import _append_or_merge_user_content
    from ouroboros.tool_result_record import (TOOL_RESULT_RECORD_KEY, make_not_started_tool_result_record,
                                              make_tool_result_record)
    price = estimate_context_prompt_tokens
    body = 'Reading evidence. ' * 700
    ranged = {'path': 'facts.md', 'start_line': 1, 'max_chars': 8000}
    recorded = make_tool_result_record({'invocation_id': 'read-1', 'tool_call_id': 'r', 'execution_id': 'exec',
                                        'round_id': 'round', 'task_attempt': 1}, body)
    for arguments, record, chosen in ((ranged, recorded, True), ({'path': 'facts.md'}, recorded, False),
                                      (ranged, make_not_started_tool_result_record('r', body), False)):
        rows = [{'role': 'system', 'content': 'Required core.'}, {'role': 'user', 'content': 'Assignment.'},
                bound_host_row('owner_words', 'Read the range and look at the screenshot.'),
                {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'id': 'r', 'type': 'function', 'function': {'name': 'read_file',
                                                                 'arguments': json.dumps(arguments)}},
                    {'id': 'v', 'type': 'function', 'function': {'name': 'view_image',
                                                                 'arguments': '{"path": "shot.png"}'}}]}]
        _append_or_merge_user_content(rows, [{'type': 'text', 'text': '[image: shot.png]'}, {
            'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,iVBORw0KGgo='},
            '_caption': '[image: shot.png]', '_source_path': '/original/shot.png'}])
        result = {'role': 'tool', 'tool_call_id': 'r', 'content': body, TOOL_RESULT_RECORD_KEY: record}
        image = rows.pop()
        answers = [result, {'role': 'tool', 'tool_call_id': 'v', 'content': 'Attached.'}]
        for batch in ([*answers, image], [image, *answers]):
            view = [*rows, *batch, {'role': 'assistant', 'content': 'Working on the next check.'}]
            kept, receipt = physical_window_cut(view, drive_root=tmp_path, task_id='chosen', measure=price,
                                               usable=price(view) - 50)
            if chosen:
                assert receipt is None and kept == view, 'the chosen range keeps its batch'
            else:
                assert receipt['positions'] == [3, 4, 5, 6], arguments
            seed, _left = renewal_seed(view)
            assert [row in seed for row in batch] == [chosen] * 3, arguments



def test_a_call_entry_that_is_no_call_is_no_chosen_read_and_raises_nowhere():
    """A reply's tool-call entry that is not a mapping with a mapping function (a provider may send one) is no chosen
    read: the renewal seed and the cut pass over it as before, and its batch leaves like any other."""
    from ouroboros.context_renewal import _cut_units, renewal_seed
    head = [{'role': 'system', 'content': 'Core.'}, {'role': 'user', 'content': 'Assignment.'},
            bound_host_row('owner_words', 'Turn.')]
    for calls in ([None], ['x'], [{'id': 'a', 'type': 'function', 'function': None}],
                  [{'id': 'a', 'type': 'function', 'function': 'read_file'}]):
        rows = [*head, {'role': 'assistant', 'content': '', 'tool_calls': calls},
                {'role': 'tool', 'tool_call_id': 'a', 'content': 'R'}, {'role': 'assistant', 'content': 'after'}]
        seed, left = renewal_seed(rows)
        assert left['tool_rows'] == 2 and rows[4] not in seed, calls
        assert {3, 4} <= {i for group in _cut_units(rows)[0] for i in group}, calls


def test_a_chosen_read_too_large_for_the_window_leaves_with_its_image_batch_and_a_fitting_one_stays(tmp_path):
    """As at the address rungs, a chosen read stays only while it fits the known usable input alone: one larger than
    the window leaves the renewal seed with its batch and the view is renewed; one that fits stays, and with nothing
    else to spend the refusal keeps the view."""
    from ouroboros.loop_messages import _append_or_merge_user_content
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, make_tool_result_record
    price = estimate_context_prompt_tokens
    for size, oversized in ((4000, True), (300, False)):
        body = 'Reading evidence. ' * size
        record = make_tool_result_record({'invocation_id': 'read-1', 'tool_call_id': 'r', 'execution_id': 'exec',
                                          'round_id': 'round', 'task_attempt': 1}, body)
        rows = [{'role': 'system', 'content': 'Required core.'}, {'role': 'user', 'content': 'Assignment.'},
                bound_host_row('owner_words', 'Read the range and look at the screenshot.'),
                {'role': 'assistant', 'content': '', 'tool_calls': [
                    {'id': 'r', 'type': 'function', 'function': {'name': 'read_file', 'arguments': json.dumps(
                        {'path': 'facts.md', 'start_line': 1, 'max_chars': 80000})}},
                    {'id': 'v', 'type': 'function', 'function': {'name': 'view_image',
                                                                 'arguments': '{"path": "shot.png"}'}}]}]
        _append_or_merge_user_content(rows, [{'type': 'text', 'text': '[image: shot.png]'}, {
            'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,iVBORw0KGgo='},
            '_caption': '[image: shot.png]', '_source_path': '/original/shot.png'}])
        rows += [{'role': 'tool', 'tool_call_id': 'r', 'content': body, TOOL_RESULT_RECORD_KEY: record},
                 {'role': 'tool', 'tool_call_id': 'v', 'content': 'Attached.'}]
        window = price([row for row in rows if row.get('content') != body]) + 1500 if oversized else price(rows) - 200
        ctx = SimpleNamespace(messages=rows, accumulated_usage={'_context_refusal_round': 1,
            '_context_capacity_total_tokens': window, '_context_response_reserve_tokens': 0}, drive_root=tmp_path,
            drive_logs=tmp_path / 'logs', task_id=f'chosen-{size}', round_idx=1, event_queue=None, tool_schemas=[])
        assert renew_after_refusal(ctx, SimpleNamespace(_ctx=SimpleNamespace(messages=rows))) is oversized
        assert any(row.get('content') == body for row in rows) is not oversized


def _recorded(call_id, text):
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, make_tool_result_record
    record = make_tool_result_record({'invocation_id': 'inv-' + call_id, 'tool_call_id': call_id,
                                      'execution_id': 'exec', 'round_id': 'round', 'task_attempt': 1}, text)
    return {'role': 'tool', 'tool_call_id': call_id, 'content': text, TOOL_RESULT_RECORD_KEY: record}


def _viewing_batch(owner, calls):
    """Core, assignment, my human's turn, a batch with a viewing call, and the image that call attached (popped)."""
    from ouroboros.loop_messages import _append_or_merge_user_content
    rows = [{'role': 'system', 'content': 'Required core.'}, {'role': 'user', 'content': 'Assignment.'},
            bound_host_row('owner_words', owner), {'role': 'assistant', 'content': '', 'tool_calls': [
                {'id': call_id, 'type': 'function', 'function': {'name': name, 'arguments': json.dumps(arguments)}}
                for call_id, name, arguments in (*calls, ('v', 'view_image', {'path': 'shot.png'}))]}]
    _append_or_merge_user_content(rows, [{'type': 'text', 'text': '[image: shot.png]'}, {
        'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,iVBORw0KGgo='},
        '_caption': '[image: shot.png]', '_source_path': '/original/shot.png'}])
    return rows, rows.pop()


def test_a_released_image_batch_is_named_in_the_renewal_index_and_takes_the_image_it_attached(tmp_path):
    """When the seed lets an image batch go (its chosen range cannot fit the window), the record's index names each of
    its calls with its typed facts, never shown to me without usable-send evidence, and the image its tool attached
    leaves with it, behind the results or, in an earlier history, before them. The same evidence names a contiguous
    batch shown to me; a batch that fits stays whole."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.context_fit import seal_task_transcript
    from ouroboros.context_renewal import RENEWAL_RECORD_NAME
    from tests._context_source_fixtures import _observation
    price = estimate_context_prompt_tokens
    for place, size, renewed in (('between', 4000, True), ('after', 4000, True), ('between', 300, False)):
        rows, image = _viewing_batch('Read this range and inspect its screenshot.', (
            ('r', 'read_file', {'path': 'facts.md', 'start_line': 1, 'max_chars': 80000}),))
        results = [_recorded('r', 'Reading evidence. ' * size), _recorded('v', 'Image attached.')]
        rows += [*([image] if place == 'between' else []), *results, *([image] if place == 'after' else []),
                 {'role': 'assistant', 'content': 'Now continue.'}]
        seal_task_transcript(rows)  # the refused send put its cache mark on the newest of these rows
        assert ('cache_control' in image) is (place == 'after')
        ctx = SimpleNamespace(messages=rows, accumulated_usage={'_context_refusal_round': 1,
            '_context_capacity_total_tokens': price([row for row in rows if row is not results[0]]) + 1500,
            '_context_response_reserve_tokens': 0}, drive_root=tmp_path, drive_logs=tmp_path / 'logs',
            task_id=f'index-{place}-{size}', round_idx=1, event_queue=None, tool_schemas=[])
        tools = SimpleNamespace(_ctx=SimpleNamespace(messages=rows, _last_context_observation=_observation(rows)))
        assert renew_after_refusal(ctx, tools) is renewed
        record = next((row for row in rows if row.get(HOST_CONTEXT_KIND_KEY) == RENEWAL_RECORD_NAME), {})
        index = str(record.get('content') or '').partition('Tool units since my newest note')[2]
        if renewed:
            assert all(fact in index for fact in ('read_file', 'view_image', 'invocation inv-r', 'invocation inv-v'))
            assert ('never shown to me' in index) is (place == 'between') and 'shown to me' in index, index
        assert (image in rows) is not renewed, 'no image outlives the batch that attached it'
        assert ('view_image path=/original/shot.png' in index) is renewed, 'what left the view opens again'
        assert (results[0] in rows) is not renewed
    from ouroboros.context_compaction import context_units
    from ouroboros.context_renewal import units_since_note
    rows, image = _viewing_batch('Read the page.', (('r', 'read_file', {'path': 'page.html'}),))
    rows += [_recorded('r', '<img src="data:image/png;base64,iVBORw0KGgo=">'), _recorded('v', 'Image attached.')]
    unit, = context_units(rows)
    named = units_since_note(rows, None)
    assert unit.unit_id in named and 'invocation inv-r' in named, 'text that embeds an image is a unit, named by its id'
    rows[-1]['content'] = [{key: value for key, value in image['content'][1].items() if key != '_caption'}]
    assert not context_units(rows) and 'invocation inv-r' in units_since_note(rows, None), (
        'an image without a caption has no unit, yet its batch is named')


def test_from_inside_a_leaving_batch_only_its_viewing_image_leaves_and_a_resume_notice_stays():
    """The seed takes from inside a leaving batch only what its viewing call attached: image blocks, each beside the
    caption block it records itself. Any row with other words stays: the Resume notice quoting my human's reason for
    accepting an uncertain start, which the host writes before it closes the interrupted call
    (``budget_pause._resume_disclosure``), as after a completed batch, and a caption row a reply was merged into.
    The record's index still names the batch."""
    from ouroboros.context_renewal import renewal_seed, units_since_note
    from ouroboros.delegate_resume import risk_words
    from ouroboros.working_checkpoint import close_unanswered_calls
    notice = {'role': 'user', 'content': '[SYSTEM NOTICE]\n' + risk_words({  # as ``_resume_disclosure`` writes it
        'by': {'actor': 'owner'}, 'invocation_id': 'start-1', 'task_id': 'child', 'root_task_id': 'root',
        'resuming_task_id': 'resumed', 'reason': 'It only reads the archive; continue.'})}
    for interrupted in (True, False):
        rows = [{'role': 'system', 'content': 'Core.'}, {'role': 'user', 'content': 'Assignment.'},
                bound_host_row('owner_words', 'Start the archive reader.'), {'role': 'assistant', 'content': '',
                'tool_calls': [{'id': 'c', 'type': 'function', 'function': {'name': 'run_command',
                                                                           'arguments': '{"cmd": ["reader"]}'}}]},
                *([] if interrupted else [_recorded('c', 'Started.')]), copy.deepcopy(notice)]
        close_unanswered_calls(rows, 'Pause')  # an interrupted call's result follows the notice
        rows.append({'role': 'assistant', 'content': 'Checking the reader.'})
        assert notice in renewal_seed(rows)[0] and 'run_command' in units_since_note(rows, None), interrupted
    head, image = _viewing_batch('Look at the screenshot.', ())
    merged = {**image, 'content': [*image['content'], {'type': 'text', 'text': '\n\n---\n\nAlso check the footer.'}]}
    for row, leaves in ((image, True), ({**image, 'content': image['content'][1:]}, True), (merged, False)):
        rows = [*head, row, _recorded('v', 'Attached.'), {'role': 'assistant', 'content': 'Seen.'}]
        assert (row in renewal_seed(rows)[0]) is not leaves and 'view_image' in units_since_note(rows, None)


def test_a_picture_whose_turn_became_an_address_leaves_before_an_older_owner_instruction(tmp_path):
    """The first size pass puts an address in the place of a turn that looked at a picture and leaves the picture. A
    fresh view then lets it go, and a cut spends it as the tool traffic it is, before any words of my human."""
    from ouroboros.context_renewal import _cut_tier, _cut_units, renewal_seed, units_since_note
    from ouroboros.context_source_view import emergency_address_view
    from tests._context_source_fixtures import _observation
    from tests._working_notes import _note, _request
    rows, image = _viewing_batch('Compare only the first table.', (('c', 'run_command', {'cmd': ['report']}),))
    rows += [_recorded('c', 'Ordinary report rows. ' * 400), _recorded('v', 'Image attached.'), image,
             {'role': 'assistant', 'content': 'I looked.'}, bound_host_row('owner_words', 'Now check the caption.')]
    view, receipt = emergency_address_view(rows, _request(rows, goal=1), rung='bodies', observation=_observation(rows),
                                           drive_root=tmp_path, task_id='looked')
    assert receipt.status == 'applied' and image in view and not any(row['role'] == 'tool' for row in view)
    seed, left = renewal_seed(view)
    assert image not in seed and left['tool_rows'] == 1 and rows[2] in seed
    named = '[image evicted: [image: shot.png]; re-view: view_image path=/original/shot.png]'
    assert units_since_note(view, None) == units_since_note([*view, _note(tmp_path, 'I compared it.')], None) == named
    picture, words, order = view.index(image), view.index(rows[2]), _cut_units(view)[0]
    assert order.index((picture,)) < order.index((words,)) and words < picture
    assert (_cut_tier(view, (picture,), ()), _cut_tier(view, (words,), ())) == (2, 5)


def test_floor_placeholder_rows_leave_with_their_batch_and_an_older_owner_instruction_survives(tmp_path):
    """#4472: actually fit both owner instructions by removing only the old view-image batch, its floor rows, which
    stand behind its results or, in an earlier history, before them, and pictures whose exchange left earlier."""
    from ouroboros.context_images import evict_stale_image_blocks
    from ouroboros.context_renewal import _cut_units, renewal_seed, renewal_view
    from ouroboros.loop_messages import _append_or_merge_user_content

    price = estimate_context_prompt_tokens
    for reader_available, behind in ((True, False), (False, False), (True, True)):
        head, original = _viewing_batch('Preserve the earlier constraint: compare only the first table.', (
            ('v1', 'view_image', {'path': 'one.png'}), ('v2', 'view_image', {'path': 'two.png'}),
            ('c', 'run_command', {'cmd': ['example-report-counter']})))
        older = head[2]
        newer = bound_host_row('owner_words', 'Now check that the caption is readable too.')
        image = original['content'][-1]

        def blocks(names):
            return [block for name in names for block in (
                {'type': 'text', 'text': f'[image: {name}]'},
                {**image, '_caption': f'[image: {name}]', '_source_path': f'/original/{name}'})]

        rows = list(head)
        _append_or_merge_user_content(rows, blocks(('one.png', 'two.png', 'shot.png')))
        batch_row = rows.pop()
        answers = [*(_recorded(ident, 'Attached.') for ident in ('v1', 'v2', 'v')),
                   _recorded('c', 'Counts for ordinary report rows. ' * 100)]  # a batch large enough to buy its index
        rows += [*answers, batch_row] if behind else [batch_row, *answers]
        rows += [{'role': 'assistant', 'content': 'I read the table.'}, newer,
                 {'role': 'assistant', 'content': 'I will check the caption.'}]
        _append_or_merge_user_content(rows, blocks(('outside-a.png', 'outside-b.png')))
        left_earlier = rows[-1]
        independent_text = {'role': 'user', 'content': 'Separate note, outside the tool batch.'}
        rows.append(independent_text)
        assert evict_stale_image_blocks(rows, owner_mode='nano', reader_available=reader_available)
        assert sum(bool(block.get('_evicted_image')) for block in batch_row['content']) == 3
        assert sum(block['type'] == 'image_url' for block in left_earlier['content']) == 2
        assert (rows.index(older),) in _cut_units(rows)[0], 'the old instruction is actually eligible to be cut'
        assert any({len(head) - 1, rows.index(batch_row)} <= set(group) for group in _cut_units(rows)[0]), behind

        altered = copy.deepcopy(batch_row)
        altered['content'][-1]['text'] += ' altered'
        mixed = copy.deepcopy(batch_row)
        mixed['content'].append({'type': 'text', 'text': 'Independent note in this row.'})
        for changed in (altered, mixed):
            control = [changed if row is batch_row else row for row in rows]
            assert changed in renewal_seed(control)[0]

        # Price the envelope for the known admissible projection, not for the unit whose removal is under test.
        reference, _ = renewal_view([row for row in rows if row is not batch_row], observation=None,
                                   drive_root=tmp_path, task_id='reference', measure=price)
        usable = price(reference) + 16
        equiv = [altered if row is batch_row else row for row in rows]
        negative, _ = renewal_view(equiv, observation=None, drive_root=tmp_path, task_id='control', measure=price)
        seed, left = renewal_seed(rows, usable_input=usable)
        assert batch_row not in seed, (left, batch_row)
        projected, record = renewal_view(rows, observation=None, drive_root=tmp_path,
                                         task_id=f'floor-{reader_available}-{behind}', measure=price, usable_input=usable)
        assert record and price(projected) <= usable < min(price(rows), price(negative)), (
            price(projected), usable, price(rows), price(negative), left)
        ctx = SimpleNamespace(messages=rows, accumulated_usage={'_context_refusal_round': 1,
            '_context_capacity_total_tokens': usable, '_context_response_reserve_tokens': 0}, drive_root=tmp_path,
            drive_logs=tmp_path / 'logs', task_id=f'floor-{reader_available}-{behind}', round_idx=1, event_queue=None,
            tool_schemas=[])
        assert renew_after_refusal(ctx, SimpleNamespace(_ctx=SimpleNamespace(messages=rows)))
        assert price(rows) <= usable, (price(rows), usable)
        assert all(row in rows for row in (older, newer, independent_text))
        assert batch_row not in rows and left_earlier not in rows


def test_an_obsolete_mark_row_pays_before_the_owners_words_and_the_producer_sends_nothing_more(tmp_path):
    """Another work makes a mark and later releases it: the creation row states nothing the release row does not state
    anew, so the mark producer would not send it again (``mark_anchors.superseded_change_rows``); it is a superseded
    host copy and pays before my human's older instruction. The release row and an independent current mark, each
    the only witness of its mark, stay."""
    from ouroboros.mark_anchors import append_mark_changes
    from tests.test_mark_anchors import _chronicle_write, _memory_mark, _running, ctx_for, mark
    price = estimate_context_prompt_tokens
    older = bound_host_row('owner_words', 'Older owner instruction. ' * 700)
    rows = [{'role': 'system', 'content': 'Core.'}, {'role': 'user', 'content': 'The assignment.'}, older,
            {'role': 'assistant', 'content': 'I read that.'}, bound_host_row('owner_words', 'New owner instruction.')]
    writer, reader = ctx_for(tmp_path, 'writer'), _running(tmp_path, 'reader')
    assert json.loads(_chronicle_write(writer, kind='note', text='Journal baseline'))['ok']
    made = mark(writer, 'Measured evidence. ' * 500, {'tool': 'read_file'}, scope='global')
    assert made['ok'] and append_mark_changes(reader, rows)
    creation = rows[-1]
    rows.append({'role': 'assistant', 'content': 'Noted the mark.'})
    assert json.loads(_memory_mark(writer, release_ids=[made['mark_id']], reason='Measured and released.'))['ok']
    assert append_mark_changes(reader, rows)
    release = rows[-1]
    assert mark(writer, 'Another current mark.', {'tool': 'read_file'}, scope='global')['ok']
    assert append_mark_changes(reader, rows)
    independent = rows[-1]
    rows.append({'role': 'assistant', 'content': 'Current exchange.'})
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='marks', measure=price,
                                       usable=price(rows) - 1000)
    assert receipt['positions'] == [rows.index(creation)] and older in kept
    assert release in kept and independent in kept and not append_mark_changes(reader, kept)


def test_an_earlier_facts_row_and_a_consumed_clock_pay_before_an_owner_direction(tmp_path):
    """The next request writes its own facts row and stamps its own clock, so samples an earlier request consumed free
    their room for good: they pay before my human's older direction, the mind's prose with them."""
    from hashlib import sha256
    from datetime import datetime, timezone
    from ouroboros.artifacts import actor_source_reference
    from ouroboros.context_renewal import physical_cut_record
    from ouroboros.context_view_facts import CONTEXT_FACTS_NAME
    from ouroboros import send_clock
    price = estimate_context_prompt_tokens
    direction = bound_host_row('owner_words', 'Owner specifies what must be verified. ' * 130)
    clock = send_clock.render_clock_note(send_clock.SendClockPolicy('UTC'),
                                         datetime(2026, 11, 27, 6, tzinfo=timezone.utc))
    rows = [{'role': 'system', 'content': 'Core.'}, {'role': 'user', 'content': 'Assignment.'}, direction,
            {'role': 'assistant', 'content': 'Earlier ordinary prose. ' * 65},
            bound_host_row(CONTEXT_FACTS_NAME, '[CONTEXT_FACTS] round 4: window, input, free room. ' * 12),
            bound_host_row(send_clock.CLOCK_ROW_NAME, clock), bound_host_row('owner_words', 'New steering.'),
            {'role': 'assistant', 'content': 'Checked.'}]
    raw = json.dumps(rows, ensure_ascii=False, sort_keys=True, default=str).encode('utf-8')
    source = actor_source_reference(category='context_checkpoints', source_id=sha256(raw).hexdigest(), data=raw,
                                    extension='json')
    usable = price([*rows[:3], physical_cut_record([3, 4, 5], set(), source), *rows[6:]])
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='samples', measure=price, usable=usable)
    assert receipt['positions'] == [3, 4, 5] and direction in kept


def _with_reviews(*, ended=('rec-1',), scale=300):
    """A work whose window holds the owner's earlier instruction, an old tool exchange, the change dispute's rows
    (``test_review_index_row.concluded_history``: the records in ``ended`` concluded, the others still in work, the
    task accounts), a little of the mind's prose, the newest owner turn and the current exchange."""
    from ouroboros import review_history_view as view
    from tests.test_review_index_row import ENDED, concluded_history

    _history, mandatory = concluded_history(scale=scale)
    mandatory = {key: value for key, value in mandatory.items() if key != 'concluded'}
    if ended:
        mandatory['concluded'] = {rid: dict(ENDED) for rid in ended}
    return [{'role': 'system', 'content': 'Required core.'}, {'role': 'user', 'content': 'Assignment.'},
            bound_host_row('owner_words', 'Keep the staging database and ship the parser fix first. ' * 200),
            {'role': 'assistant', 'content': '', 'tool_calls': [{'id': 'r', 'type': 'function', 'function': {
                'name': 'read_file', 'arguments': '{}'}}]},
            {'role': 'tool', 'tool_call_id': 'r', 'content': 'An old tool result. ' * 200},
            *view._change_rows(mandatory, 'cut-task'),
            {'role': 'assistant', 'content': 'My reasoning about the next step. ' * 20},
            bound_host_row('owner_words', 'Newest owner turn: go on.'),
            {'role': 'assistant', 'content': 'Current tail.'}]


def test_a_concluded_reviews_decisions_show_as_their_list_before_the_owners_words_leave(tmp_path):
    """Owner 1A (28.11), CHECKLISTS item 18, both directions at one need: the tool exchange leaves first, then the part
    of the record whose change ended shows in place as its decision list (it does not leave), and the mind's prose and
    the owner's earlier words stay; the part of the record still in work and the accounts stay whole. Without the
    conclusion (the order before 1A) the same need takes the owner's words. The cut record names what it listed, and a
    cut that lists nothing keeps its earlier words."""
    from ouroboros.context_renewal import physical_cut_record
    from ouroboros.review_resident_rows import REVIEW_CONTEXT_INDEX_KEY, _listed_envelope, _review_index_identity
    from ouroboros.review_resident_rows import decision_list_row
    price = estimate_context_prompt_tokens
    rows = _with_reviews()
    at = {_review_index_identity(row): i for i, row in enumerate(rows) if REVIEW_CONTEXT_INDEX_KEY in row}
    rec1, rec2 = at[('commit', 'record:rec-1')], at[('commit', 'record:rec-2')]
    prose, owner = len(rows) - 3, 2
    saving = price([rows[rec1]]) - price([decision_list_row(rows[rec1], source={}, position=rec1)])
    assert saving > 4 * price([rows[prose]]), 'the fixture: the list frees more than the prose holds'
    need = price(rows[3:5]) + saving // 2
    before = copy.deepcopy(rows)
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='listed', measure=price,
                                       usable=price(rows) - need)
    assert receipt['positions'] == [3, 4] and receipt['listed_positions'] == [rec1] and rows == before
    assert rows[owner] in kept and rows[prose] in kept and rows[rec2] in kept and rows[at[('commit', 'accounts')]] in kept
    listed = [row for row in kept if _listed_envelope(row.get(REVIEW_CONTEXT_INDEX_KEY))]
    assert [_review_index_identity(row) for row in listed] == [('commit', 'record:rec-1')] and rows[rec1] not in kept
    assert json.loads(listed[0]['content'].partition('\n')[2])['current']['whole_row'] == {
        'checkpoint': receipt['source'], 'position': rec1}
    assert json.loads(read_actor_source_bytes(tmp_path, 'listed', receipt['source']))[rec1] == rows[rec1]
    words = kept[3]['content']
    assert kept[3]['_host_context_kind'] == 'context_physical_cut' and 'zero-based positions 3-4.' in words
    assert f'show as their decision list at positions {rec1}:' in words and 'still in work stay whole' in words
    plain = _with_reviews(ended=())
    kept, receipt = physical_window_cut(plain, drive_root=tmp_path, task_id='plain', measure=price,
                                       usable=price(plain) - need)
    assert owner in receipt['positions'] and 'listed_positions' not in receipt, 'before 1A the owner pays'
    assert not any(_listed_envelope(row.get(REVIEW_CONTEXT_INDEX_KEY)) for row in kept)
    assert physical_cut_record([3, 4], set(), receipt['source'])['content'] == (
        "[Host record: this window's physical cut, not a summary or an authored fold.] Rows left the view, owner's "
        "words last: zero-based positions 3-4. Newest owner turn, assignment, core, notes and last exchange stay. "
        f"Read the exact original rows in this checkpoint JSON array: {json.dumps(receipt['source'], sort_keys=True)}.")


def test_a_list_never_leaves_and_a_list_that_saves_nothing_is_never_offered(tmp_path, monkeypatch):
    """The other direction: a later cut that needs more than every other unit holds spends the owner's earlier words,
    never the decision list (a list is protected like the review row it stands for) nor the part still in work. A
    list no smaller than its part is not offered: the part stays as it is and the cut goes on in the old order."""
    from ouroboros import review_resident_rows as resident
    from ouroboros.review_resident_rows import REVIEW_CONTEXT_INDEX_KEY, _listed_envelope, _review_index_identity
    price = estimate_context_prompt_tokens
    rows = _with_reviews()
    need = price(rows[3:5]) + 100
    first, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='again', measure=price,
                                        usable=price(rows) - need)
    listed = next(row for row in first if _listed_envelope(row.get(REVIEW_CONTEXT_INDEX_KEY)))
    live = next(row for row in first if _review_index_identity(row) == ('commit', 'record:rec-2'))
    assert resident.concluded_parts(first) == {} and len(resident.concluded_parts(rows)) == 1  # a list is no unit
    second, again = physical_window_cut(first, drive_root=tmp_path, task_id='again', measure=price,
                                        usable=price(first) - price([rows[2]]) // 2 - price([first[-3]]))
    assert again and listed in second and live in second and 'listed_positions' not in again
    assert rows[2] not in second and rows[-2] in second, "the owner's earlier words pay last; the newest turn stays"
    original = resident.decision_list_row
    monkeypatch.setattr(resident, 'decision_list_row', lambda row, **kw: {
        **original(row, **kw), 'content': row['content'] + ' '})
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='unshrinkable', measure=price,
                                       usable=price(rows) - need)
    assert 'listed_positions' not in receipt and not any(_listed_envelope(r.get(REVIEW_CONTEXT_INDEX_KEY)) for r in kept)
    assert all(row in kept for row in rows if REVIEW_CONTEXT_INDEX_KEY in row)


def _checkpoint(rows):
    """The checkpoint address a cut of ``rows`` names (its exact bytes' reader), as the cut computes it."""
    from ouroboros.artifacts import actor_source_reference
    raw = json.dumps(rows, ensure_ascii=False, sort_keys=True, default=str).encode('utf-8')
    return actor_source_reference(category='context_checkpoints', source_id=hashlib.sha256(raw).hexdigest(), data=raw,
                                  extension='json')


def _priced_cut(rows, positions, listed=(), *, lists=None):
    """The view a cut spending exactly ``positions`` and listing ``listed`` publishes, as the cut writes it (``lists``:
    the writer of each list, else the real one with the accounts' own fact)."""
    from ouroboros.context_renewal import physical_cut_record
    from ouroboros.review_resident_rows import concluded_parts, decision_list_row
    source = _checkpoint(rows)
    ended, write, out = concluded_parts(rows), lists or decision_list_row, []
    for i, row in enumerate(rows):
        if i == min([*positions, *listed]):
            out.append(physical_cut_record(list(positions), set(), source, listed=list(listed)))
        if i in listed:
            out.append(write(row, source=source, position=i, concluded=ended[i][1]))
        elif i not in positions:
            out.append(row)
    return out


def test_a_list_that_cannot_pay_its_words_never_costs_a_cheaper_fitting_cut(tmp_path):
    """Carbon F1 / Astra F1 (RQ1), both directions on the product's estimator: a concluded record whose list saves
    fewer characters than the cut record's added sentence costs. Wherever dropping the tool exchange alone fits, that
    cut is taken and the owner's earlier words stay (before the fix bisection jumped over it and took them), also
    with nothing but the tool exchange and the list to spend (before: no cut at all). A list that does pay is still
    spent before the mind's prose and the owner's words (the test above)."""
    price = estimate_context_prompt_tokens
    rows = _with_reviews(scale=24)
    rows[-3]['content'] = 'ok'  # the mind's prose is too small to pay for anything
    cheap, listed = price(_priced_cut(rows, [3, 4])), price(_priced_cut(rows, [3, 4], [5]))
    assert cheap < listed < price(rows), 'the fixture: the list costs more than it saves'
    for usable in (cheap, (cheap + listed) // 2, listed - 1, listed):
        kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='cheap', measure=price, usable=usable)
        assert receipt['positions'] == [3, 4] and 'listed_positions' not in receipt and rows[2] in kept, usable
    two = [row for i, row in enumerate(rows) if i not in (2, 8)]  # the tool exchange and the list alone can pay
    kept, receipt = physical_window_cut(two, drive_root=tmp_path, task_id='two', measure=price,
                                       usable=price(_priced_cut(two, [2, 3])))
    assert receipt and receipt['positions'] == [2, 3] and 'listed_positions' not in receipt


def test_a_list_skipped_before_the_first_paid_the_record_pays_its_own_share_after(tmp_path, monkeypatch):
    """Two concluded records, the older list saving too little to pay the cut record's sentence alone, the newer a
    lot: the newer is listed, then the older pays its own share, so the window fits with both and the owner's earlier
    words stay (with each list priced only once, in order, the older is skipped and the owner's words are spent)."""
    from ouroboros import review_resident_rows as resident
    from ouroboros.review_resident_rows import REVIEW_CONTEXT_INDEX_KEY, _review_index_identity

    def measure(rows):
        return sum(len(row['content']) for row in rows if isinstance(row.get('content'), str))
    rows = _with_reviews(ended=('rec-1', 'rec-2'))
    del rows[3:5]  # no tool exchange: the lists are the first units
    rows[-3]['content'] = 'ok'
    at = {_review_index_identity(row): i for i, row in enumerate(rows) if REVIEW_CONTEXT_INDEX_KEY in row}
    older, newer, original = at[('commit', 'record:rec-1')], at[('commit', 'record:rec-2')], resident.decision_list_row
    saving = {older: 40, newer: 3000}

    def sized(row, **kw):  # the real list, padded so it saves exactly ``saving`` characters of its part
        listed = original(row, **kw)
        return {**listed, 'content': listed['content'] + ' ' * (len(row['content']) - saving[kw['position']]
                                                                  - len(listed['content']))}
    monkeypatch.setattr(resident, 'decision_list_row', sized)
    usable = measure(_priced_cut(rows, [], [older, newer], lists=sized))
    assert usable < measure(_priced_cut(rows, [], [newer], lists=sized)), 'the fixture: the newer list alone is short'
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='two-lists', measure=measure, usable=usable)
    assert receipt['positions'] == [] and receipt['listed_positions'] == [older, newer] and rows[2] in kept


def _stale_accounts(tmp_path, monkeypatch):
    """A running work's rows written before its accounts knew rec-1's change ended (an A2 copy from before
    ``concluded``, or a merge it was not told of), and the producer that now says so."""
    from ouroboros import review_history
    from tests.test_review_index_row import concluded_history

    history, _mandatory = concluded_history(scale=300)
    monkeypatch.setattr(review_history, 'review_dispute_history', lambda *a, **k: copy.deepcopy(history))
    rows = _with_reviews(ended=())
    del rows[3:5]  # no tool exchange: nothing renews, the cut alone can help
    ctx = SimpleNamespace(task_id='cut-task', drive_root=tmp_path, _pending_review_context={}, messages=rows)
    return ctx, rows


def test_a_cut_first_reads_the_task_accounts_again_so_an_older_copy_learns_what_ended(tmp_path, monkeypatch):
    """Carbon F4 / Astra F6 (RQ1), both directions: right before a physical cut the task accounts are read again and
    appended once when the records they name concluded differ, so the cut knows the concluded record and lists it
    instead of spending the owner's words (without the refresh the owner pays); only that row is read in, never a
    record part or a body. Accounts whose other facts alone changed (a gap) wait for the ordinary update; unchanged
    accounts, a window without them and an unread producer append nothing."""
    from ouroboros import review_history
    from ouroboros.context_renewal import current_accounts
    from ouroboros.review_resident_rows import REVIEW_CONTEXT_INDEX_KEY, _review_index_identity
    price = estimate_context_prompt_tokens
    ctx, rows = _stale_accounts(tmp_path, monkeypatch)
    refreshed = current_accounts(ctx, rows)
    assert refreshed[:len(rows)] == rows and [_review_index_identity(row) for row in refreshed[len(rows):]] == [
        ('commit', 'accounts')] and refreshed[-1][REVIEW_CONTEXT_INDEX_KEY]['concluded'] == ['rec-1']
    assert current_accounts(ctx, refreshed) is refreshed
    plain = [row for row in rows if REVIEW_CONTEXT_INDEX_KEY not in row]
    assert current_accounts(ctx, plain) is plain
    need = price(refreshed) - price(rows) + price([rows[2]]) // 2
    kept, receipt = physical_window_cut(refreshed, drive_root=tmp_path, task_id='fresh', measure=price,
                                       usable=price(rows) - need)
    assert receipt['listed_positions'] and rows[2] in kept, 'the refreshed accounts let the list pay'
    _kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='stale', measure=price,
                                        usable=price(rows) - need)
    assert 2 in receipt['positions'] and 'listed_positions' not in receipt, 'the stale accounts: the owner pays'

    from tests.test_review_index_row import concluded_history
    other, _ = concluded_history(scale=300)
    other = {**{k: v for k, v in other.items() if k != 'concluded'}, 'status': 'source_unavailable', 'gaps': [{
        'code': 'REVIEW_HISTORY_SOURCE_UNAVAILABLE', 'reason': 'a record could not be read'}]}
    monkeypatch.setattr(review_history, 'review_dispute_history', lambda *a, **k: copy.deepcopy(other))
    assert current_accounts(ctx, rows) is rows  # news of the accounts but no conclusion: the ordinary update's

    def unread(*_a, **_k):
        raise OSError('the producer cannot be read')
    monkeypatch.setattr(review_history, 'review_dispute_history', unread)
    assert current_accounts(ctx, rows) is rows


def test_the_text_refusal_reads_the_accounts_again_before_its_cut(tmp_path, monkeypatch):
    """The refusal driver, end to end (Carbon F4 / Astra F6): the same stale window and need as above; the published
    view keeps the owner's earlier words and shows the concluded record as its list."""
    from ouroboros.review_resident_rows import REVIEW_CONTEXT_INDEX_KEY, _listed_envelope
    price = estimate_context_prompt_tokens
    ctx, rows = _stale_accounts(tmp_path, monkeypatch)
    owner = rows[2]
    need = price([owner]) // 4
    limit = SimpleNamespace(messages=rows, accumulated_usage={'_context_refusal_round': 3,
        '_context_capacity_total_tokens': price(rows) - need + 1000, '_context_response_reserve_tokens': 1000},
        drive_root=tmp_path, drive_logs=tmp_path / 'logs', task_id='cut-task', round_idx=3, event_queue=None,
        tool_schemas=[])
    assert renew_after_refusal(limit, SimpleNamespace(_ctx=ctx))
    assert owner in rows and any(_listed_envelope(row.get(REVIEW_CONTEXT_INDEX_KEY)) for row in rows)


def test_a_list_is_offered_only_where_this_actor_can_read_its_words_again(tmp_path):
    """Astra F8 (RQ1), both directions: an actor admitted to the checkpoint's or the ledger's reader, or to every listed
    answer's own reader (here a Continue root's answers, ``memory_read``), is shown the list; one whose task contract
    withholds them gets no list, and the cut goes on in the old order (here, the owner's earlier words pay)."""
    from ouroboros.context_renewal import actor_readers
    from ouroboros.review_resident_rows import REVIEW_CONTEXT_INDEX_KEY, _listed_envelope
    price = estimate_context_prompt_tokens
    rows = _with_reviews()
    need = price(rows[3:5]) + price([rows[-3]]) + 100
    for readers, listed in ((frozenset({'read_file'}), True), (frozenset({'query_data'}), True),
                            (frozenset({'memory_read'}), True), (frozenset(), False),
                            (frozenset({'search_files'}), False)):
        kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='readers', measure=price,
                                           usable=price(rows) - need, readers=readers)
        assert any(_listed_envelope(row.get(REVIEW_CONTEXT_INDEX_KEY)) for row in kept) is listed, readers
        assert (rows[2] in kept) is listed, readers
    whole = SimpleNamespace(task_id='t', drive_root=tmp_path, task_constraint={})
    assert {'read_file', 'query_data'} <= actor_readers(whole)


def _sized_lists(monkeypatch, saving):
    """The real decision lists, padded so each saves exactly ``saving[position]`` characters of its part."""
    from ouroboros import review_resident_rows as resident
    original = resident.decision_list_row

    def sized(row, **kw):
        listed = original(row, **kw)
        return {**listed, 'content': listed['content'] + ' ' * (len(row['content']) - saving[kw['position']]
                                                                  - len(listed['content']))}
    monkeypatch.setattr(resident, 'decision_list_row', sized)
    return sized


def _chars(rows):
    return sum(len(row['content']) for row in rows if isinstance(row.get('content'), str))


def test_lists_that_pay_the_cut_records_words_only_together_are_spent_together(tmp_path, monkeypatch):
    """RQ1D (Carbon F1, Astra D1), both directions: two concluded records whose lists each save less than the cut
    record's words, with nothing before them to spend (the seed after a renewal): together they pay, so both are listed
    and the owner's earlier words and the mind's prose stay (one by one, neither paid and the owner's words left); a
    window that needs only one of them takes the first alone."""
    from ouroboros.review_resident_rows import REVIEW_CONTEXT_INDEX_KEY, _review_index_identity
    rows = _with_reviews(ended=('rec-1', 'rec-2'))
    del rows[3:5]
    rows[-3]['content'] = 'ok'
    at = {_review_index_identity(row): i for i, row in enumerate(rows) if REVIEW_CONTEXT_INDEX_KEY in row}
    first, second = at[('commit', 'record:rec-1')], at[('commit', 'record:rec-2')]
    sized = _sized_lists(monkeypatch, {first: 800, second: 800})
    both = _chars(_priced_cut(rows, [], [first, second], lists=sized))
    one = _chars(_priced_cut(rows, [], [first], lists=sized))
    assert one > _chars(rows) > both, 'the fixture: one list alone costs more than it saves, both save'
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='together', measure=_chars, usable=both)
    assert receipt['positions'] == [] and receipt['listed_positions'] == [first, second]
    assert rows[2] in kept and rows[-3] in kept


def test_a_list_that_pays_only_beside_a_later_unit_keeps_the_newer_owner_turn(tmp_path, monkeypatch):
    """RQ1D (Carbon F1 subcase C), both directions: one concluded record whose list saves more than its own clause but
    less than the whole cut record, two earlier owner turns: where the older turn must leave anyway, the list goes with
    it and the newer turn stays (without the list both turns left); where the turns alone fit, no list is spent."""
    from ouroboros.review_resident_rows import REVIEW_CONTEXT_INDEX_KEY, _review_index_identity
    rows = _with_reviews()
    del rows[3:5]
    rows[-3]['content'] = 'ok'
    rows.insert(3, bound_host_row('owner_words', 'Also keep the audit log for the reviewers. ' * 60))
    at = {_review_index_identity(row): i for i, row in enumerate(rows) if REVIEW_CONTEXT_INDEX_KEY in row}
    part, prose, older, newer = at[('commit', 'record:rec-1')], len(rows) - 3, 2, 3
    sized = _sized_lists(monkeypatch, {part: 900})
    assert _chars(_priced_cut(rows, [], [part], lists=sized)) > _chars(rows), 'the fixture: the list alone does not pay'
    usable = _chars(_priced_cut(rows, [older, prose], [part], lists=sized))
    assert usable < _chars(_priced_cut(rows, [older, prose])), 'the fixture: the older turn alone is not enough'
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='beside', measure=_chars, usable=usable)
    assert receipt['positions'] == [older, prose] and receipt['listed_positions'] == [part] and rows[newer] in kept
    usable = _chars(_priced_cut(rows, [older, newer, prose]))
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='turns', measure=_chars, usable=usable)
    assert receipt['positions'] == [older, newer, prose] and 'listed_positions' not in receipt


def _review_window(count=5, concluded=(1, 3, 5), *, clock=False, prose=False, scale=100):
    """Astra's RQ1M / RQ1F windows: the owner's earlier instruction, an old tool exchange (``clock``: an earlier clock
    row instead), ``count`` review records of the change dispute (each ``concluded_history``'s rec-2 part under its own
    id; those in ``concluded`` concluded, the others still in work between them), the task accounts, the mind's prose
    when ``prose``, the newest owner turn and the current exchange."""
    from ouroboros import review_history_view as view
    from ouroboros.review_resident_rows import change_parts
    from ouroboros.send_clock import CLOCK_ROW_NAME
    from tests.test_review_index_row import ENDED, concluded_history

    parts = dict(change_parts(concluded_history(scale=scale, noted=False)[1]))
    records = [view._index_message(json.loads(json.dumps(parts['rec-2']).replace('rec-2', f'rec-{n}')), 'commit',
                                   task_id='cut-task', record=f'rec-{n}') for n in range(1, count + 1)]
    accounts = view._index_message({**parts[''], 'concluded': {f'rec-{n}': dict(ENDED) for n in concluded}}, 'commit',
                                   task_id='cut-task', record='')
    rows = _with_reviews(ended=())
    head = [bound_host_row(CLOCK_ROW_NAME, 'Earlier clock. ' * 400)] if clock else rows[3:5]
    return [*rows[:3], *head, *records, accounts, *rows[-3 if prose else -2:]]


def test_lists_that_stand_in_for_each_other_at_a_token_boundary_keep_one_and_the_owners_words(tmp_path, monkeypatch):
    """Astra RQ1M M1, on the product's estimator: the first concluded record's list pays the cut record's words, the
    other two each free one character more than naming their position costs, so at a token boundary either of them
    beside the first fits and the first alone does not. There the tool exchange leaves, the first list and one of the
    two are spent and the owner's earlier words stay (dropping every list whose removal from all of them changed
    nothing dropped both, and the owner's words left); one token more, the first alone and the other two stay whole;
    one token less, no set of lists fits and the owner's words pay as before."""
    price = estimate_context_prompt_tokens
    rows = _review_window()
    first, third, fifth = 5, 7, 9
    saving = {first: 1000, third: 800, fifth: 800}
    sized = _sized_lists(monkeypatch, saving)

    def chars(listed):
        return price(_priced_cut(rows, [3, 4], listed, lists=sized), chars=True)
    for small in (third, fifth):  # each frees one character more than naming its position costs
        saving[small] += 1 - (chars((first,)) - chars((first, small)))
    for pad in range(4):  # the assignment padded so that the first list alone sits one token above the boundary
        rows[1] = {**rows[1], 'content': 'Assignment.' + ' ' * pad}
        tokens = {listed: price(_priced_cut(rows, [3, 4], listed, lists=sized)) for listed in (
            (), (first,), (first, third), (first, fifth), (third, fifth), (first, third, fifth))}
        if (tokens[(first,)] - 1 == tokens[(first, third)] == tokens[(first, fifth)] == tokens[(first, third, fifth)]
                < min(tokens[()], tokens[(third, fifth)])):
            break
    else:
        raise AssertionError('the fixture: no padding puts either small list beside the first at one token boundary')
    boundary = tokens[(first, third, fifth)]
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='boundary', measure=price, usable=boundary)
    assert receipt['positions'] == [3, 4] and receipt['listed_positions'] in ([first, third], [first, fifth])
    assert rows[2] in kept and rows[6] in kept and rows[8] in kept, "the owner's words and the records in work stay"
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='above', measure=price, usable=boundary + 1)
    assert receipt['positions'] == [3, 4] and receipt['listed_positions'] == [first] and rows[2] in kept
    assert rows[third] in kept and rows[fifth] in kept
    kept, receipt = physical_window_cut(rows, drive_root=tmp_path, task_id='below', measure=price, usable=boundary - 1)
    assert receipt['positions'] == [2, 3, 4] and 'listed_positions' not in receipt


# Astra RQ1F's witnesses: the window, and what naming each later list beside the first costs in characters (its
# position in the cut record, less what its list saves); the pair is the first and the one list that saves a character.
CHARACTER_WITNESSES = {
    'four_records_no_prose': (dict(count=7, concluded=(1, 3, 5, 7)), {7: 5, 9: -1, 11: 7}),  # 8,840 tokens there
    'five_records_with_prose': (dict(count=5, concluded=(1, 3, 5), clock=True, prose=True), {6: 3, 8: -1}),  # 8,455
    'seven_records_no_prose': (dict(count=7, concluded=(1, 3, 5, 7), clock=True), {6: 3, 8: -1, 10: 5}),  # 10,866
}


@pytest.mark.parametrize('witness', sorted(CHARACTER_WITNESSES))
def test_the_lists_that_stay_are_decided_on_characters_so_the_fitting_pair_keeps_the_owners_words(
        tmp_path, monkeypatch, witness):
    """Astra RQ1F F1, through the cut with the estimator's characters as ``fine``: one list saves a single character
    beside the first, the others cost characters, and the window is padded until that pair alone sits on a token
    boundary the first list alone misses by one (with prose, the boundary holds only once the prose leaves, and before
    it leaves the pair and the first alone round to one token). At the boundary the earlier units leave, the pair is
    listed and the owner's earlier words and the records in work stay (deciding on rounded prices dropped the saving
    list on a tie and the owner's words left); one token more, the first list alone; one token less, no set of lists
    fits and the owner's words pay."""
    from itertools import combinations
    price = estimate_context_prompt_tokens
    shape, marginals = CHARACTER_WITNESSES[witness]
    rows = _review_window(**shape)
    head = [3] if shape.get('clock') else [3, 4]
    first = head[-1] + 1
    pair = (first, next(k for k, cost in marginals.items() if cost < 0))
    prose = [len(rows) - 3] if shape.get('prose') else []
    saving = {first: 1000, **{k: 800 for k in marginals}}
    sized = _sized_lists(monkeypatch, saving)
    for later, cost in marginals.items():  # naming ``later`` beside the first then costs exactly ``cost`` characters
        saving[later] += (price(_priced_cut(rows, head, (first, later), lists=sized), chars=True)
                          - price(_priced_cut(rows, head, (first,), lists=sized), chars=True)) - cost
    sets = [s for n in range(len(marginals) + 2) for s in combinations((first, *marginals), n)]  # () too
    original = rows[prose[0]]['content'] if prose else ''
    for pad, more in ((pad, more) for pad in range(4) for more in range(4 if prose else 1)):
        rows[1] = {**rows[1], 'content': 'Assignment.' + ' ' * pad}
        if prose:
            rows[prose[0]] = {**rows[prose[0]], 'content': original + ' ' * more}
        tokens = {s: price(_priced_cut(rows, [*head, *prose], s, lists=sized)) for s in sets}
        before = {s: price(_priced_cut(rows, head, s, lists=sized)) for s in (pair, (first,))}
        if (tokens[(first,)] - 1 == tokens[pair] < min(t for s, t in tokens.items() if s != pair)
                and (not prose or before[pair] == before[(first,)] > tokens[pair])):
            break
    else:
        raise AssertionError('the fixture: no padding puts the pair alone on the boundary')
    boundary, working = tokens[pair], [i for i in range(first, first + shape['count']) if i not in (first, *marginals)]

    def cut(usable):
        return physical_window_cut(rows, drive_root=tmp_path, task_id=f'{witness}-{usable}', measure=price,
                                   usable=usable, fine=lambda view: price(view, chars=True))
    kept, receipt = cut(boundary)
    assert receipt['positions'] == [*head, *prose] and receipt['listed_positions'] == list(pair), receipt
    assert rows[2] in kept and all(rows[i] in kept for i in working), "the owner's words and the records in work stay"
    kept, receipt = cut(boundary + 1)
    assert receipt['positions'] == [*head, *prose] and receipt['listed_positions'] == [first] and rows[2] in kept
    _kept, receipt = cut(boundary - 1)
    assert 2 in receipt['positions'] and 'listed_positions' not in receipt


@pytest.mark.parametrize('groups', [1, 4])
def test_the_record_names_each_listed_position_so_neighbouring_lists_never_cost_the_owners_words(
        tmp_path, monkeypatch, groups):
    """Astra RQ1G G2, through the cut with the estimator's characters as ``fine``: groups of three adjacent concluded
    records (the first one's list saves a lot, its two neighbours' lists save nothing on the wire) and a record in work
    after each group. The record names each listed position on its own, so a neighbour's list costs its position and
    leaves, and the first of each group is kept; the window is padded until that set sits exactly on a token boundary.
    There (with four groups also at the next two tokens) the clock leaves, the first of each group is listed, and the
    owner's earlier words and the records in work stay (with adjacent positions named as one range, removing an
    interior list first lengthened the record, the walk kept neighbours and the owner's words left); one token less,
    no set of lists fits and the owner's words pay."""
    from ouroboros.review_resident_rows import concluded_parts
    price = estimate_context_prompt_tokens
    count = 4 * groups
    rows = _review_window(count=count, concluded=tuple(n for n in range(1, count + 1) if n % 4), clock=True)
    firsts = list(range(4, 4 + count, 4))  # record n stands at 3 + n, after the clock
    neighbours, working = [p for f in firsts for p in (f + 1, f + 2)], [f + 3 for f in firsts]
    saving = {**{f: 1000 for f in firsts}, **{n: 800 for n in neighbours}}
    sized = _sized_lists(monkeypatch, saving)
    source, ended = _checkpoint(rows), concluded_parts(rows)
    for n in neighbours:  # the list then saves nothing of the part's serialized size
        saving[n] -= (price([rows[n]], chars=True)
                      - price([sized(rows[n], source=source, position=n, concluded=ended[n][1])], chars=True))
    for pad in range(4):  # the firsts' set exactly on a token boundary: one more character costs a token
        rows[1] = {**rows[1], 'content': 'Assignment.' + ' ' * pad}
        chars = price(_priced_cut(rows, [3], firsts, lists=sized), chars=True)
        if chars % 4 == 0:
            break
    assert chars % 4 == 0 and all(price(_priced_cut(rows, [3], sorted([*firsts, n]), lists=sized), chars=True) > chars
                                  for n in neighbours), "the fixture: each neighbour's list costs its position"
    boundary = chars // 4

    def cut(usable):
        return physical_window_cut(rows, drive_root=tmp_path, task_id=f'groups-{groups}-{usable}', measure=price,
                                   usable=usable, fine=lambda view: price(view, chars=True))
    for usable in range(boundary, boundary + (1 if groups == 1 else 3)):
        kept, receipt = cut(usable)
        assert receipt['positions'] == [3] and receipt['listed_positions'] == firsts, (usable, receipt)
        assert rows[2] in kept and all(rows[i] in kept for i in working), "the owner's words and the records in work"
    _kept, receipt = cut(boundary - 1)
    assert 2 in receipt['positions'] and 'listed_positions' not in receipt
