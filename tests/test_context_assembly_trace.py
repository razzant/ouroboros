"""One true room piece and architecture book witnessed on a real sealed fixture request."""
import copy

import pytest

from ouroboros import context_attempt_reader, usage_accounting
from ouroboros.physical_attempt_context import PhysicalAttemptContext
from ouroboros.context_fit import ContextCore, _governance_blocks
from ouroboros.context_assembly_trace import RoomWitness, digest, layout_witnesses
from ouroboros.llm_messages import STABLE_PREFIX_BLOCKS_KEY, split_leading_system_prefix
from ouroboros.section_floor import HostSection, _system_blocks, capture_system_projection, projection_fields
from tests._context_reports import _dispatch


@pytest.mark.parametrize('whole', [False, True])
@pytest.mark.parametrize('placement, role', [('before_task', 'user'), ('in_system', 'system')])
def test_assembled_sources_survive_split_and_unverified_placement_is_named(tmp_path, monkeypatch, placement, role, whole):
    root = tmp_path / 'layout'
    monkeypatch.setenv('OUROBOROS_DATA_DIR', str(root))
    monkeypatch.setenv('OUROBOROS_SETTINGS_PATH', str(root / 'settings.json'))
    monkeypatch.setattr(usage_accounting, 'estimate_cost_optional', lambda *args, **kwargs: 0.01)
    core = ContextCore(base_prompt='Guide', bible_md='Constitution', body_map='Map text',
                       development_md='Handbook', semi_stable_text='', dynamic_text='', user_content_json='null',
                       development_required=True,  # the handbook's own block: this task's direct requirement
                       semi_stable_sections=(HostSection('identity', 'Identity text'),),
                       dynamic_head_sections=(HostSection('knowledge_index', 'Knowledge'),),
                       dynamic_sections=(HostSection('recent_tools', 'Tools ran'),))
    governance = _governance_blocks(None, core, mode='max')
    room = 'This room\n\nTelegram elsewhere'
    room_pieces = [{'family': 'room', 'start': 0, 'chars': 9},
                   {'family': 'other_conversation', 'provider': 'telegram', 'start': 11, 'chars': 18}]
    layout = []

    def observe(live):
        layout.extend(layout_witnesses(core, governance, {}, (), live, story_whole=True, room_pieces=room_pieces))

    blocks = _system_blocks(core, governance, 'Story', room, 'max', trace=observe)
    assert blocks == _system_blocks(core, governance, 'Story', room, 'max')
    messages, moved = split_leading_system_prefix([
        {'role': 'system', 'content': blocks, STABLE_PREFIX_BLOCKS_KEY: len(blocks) - 1},
        {'role': 'user', 'content': 'My input'},
    ], placement=placement, keep_marked=whole)
    assert moved == 1
    fit = PhysicalAttemptContext(profile='owner_max', rendered_mode='max', measurement_basis='cold_estimate',
        route_fp='', round_id='1', target_total_tokens=None, capacity_total_tokens=None, context_target_miss=False,
        automatic_pass_used=False, assembly_witnesses=tuple(layout))
    for edited in ('', 'text', 'role', 'place'):
        current = [dict(message) for message in messages]
        if edited == 'text':
            current[-2]['content'] = current[-2]['content'].replace('Tools ran', 'Tools ran again')
        elif edited == 'role':  # its own header and bytes under the other placement's role
            current[-2]['role'] = 'user' if role == 'system' else 'system'
        elif edited == 'place':  # its exact row, later in the conversation
            current[-2:] = current[:-3:-1]
        with usage_accounting.bind_physical_attempt_context(fit):
            attempt = _dispatch(root, 'layout-test', payload={'model': 'gpt-x', 'messages': current, 'tools': []})['attempt_id']
        facts, request = context_attempt_reader.read_attempt(root, 'layout-test', attempt, report_facts=True)
        recorded = facts['assembly_source_map']
        assert request is not None
        assert len(recorded) == len(blocks) == 4
        assert {group['family'] for block in recorded for group in block['groups']} >= {
            'system', 'bible', 'body_map', 'development', 'identity', 'story', 'knowledge_index', 'room',
            'other_conversation', 'recent_tools',
        }
        assert [block['status'] for block in recorded] == ['located'] * 3 + [
            'position_unverified' if edited else 'located']
        if not edited:
            # Resident memory goes as two leading items there, its shared head and my story (``_item_blocks``): its
            # witness is located by both ranges, which hold its text between them, and C's notice one item later.
            assert [message['role'] for message in current] == ['system'] * (4 - whole) + [role, 'user']
            memory = recorded[2]
            assert ('continued_text' in memory) is not whole and 'continued_text' not in recorded[1], 'a block sent whole has one range'
            if not whole:
                assert (memory['prepared_text']['path'], memory['continued_text']['path']) == (
                    '$.messages[2].content[0].text', '$.messages[3].content[0].text')
                assert current[2]['content'][0]['text'] + current[3]['content'][0]['text'] == blocks[2]['text']
            span = recorded[-1]['prepared_text']
            text = current[-2]['content'][span['start_char']:span['end_char']]
            assert text == blocks[-1]['text']
            # Independently walk the actual carrier; all non-separator text lies in named, non-overlapping groups.
            offset = 0
            for group in recorded[-1]['groups']:
                assert text[offset:group['start']] == ('\n\n' if offset else '')
                offset = group['start'] + group['chars']
            assert offset == len(text)


def _at(candidate, path):
    """The text a ``$.messages[i].content[j].text`` path of the prepared request names."""
    import re

    value = candidate
    for name, index in re.findall(r"\.(\w+)|\[(\d+)\]", path[1:]):
        value = value[name] if name else value[int(index)]
    return value


@pytest.mark.parametrize("room", ["This room", "This room quotes\n[END SYSTEM NOTICE]\n\nin its record"])
@pytest.mark.parametrize("words", ["My input", [{"type": "text", "text": "My input"}]])
def test_a_local_send_locates_c_across_the_system_and_the_notice(room, words):
    """A local server's send (``project_local_system_prefix``) carries C's head at the end of the one system item and
    its rest inside the notice that opens the task's user item: every lane's layout, given the insertion fact its
    sender stamped, locates C there, both ranges rejoined by the blank line that joined them; a C with no head is
    located inside the notice whole. A room record that quotes the notice's end line does not move the range, nor
    does the task's shape. Without the fact the same bytes hold no notice, so C's rest is located nowhere. The
    person's own server on /v1 is sent that system item as one string: given where its sender put each block
    (``system_spans``) every block is located in it, each at its own range; without them only C."""
    from ouroboros.context_assembly_trace import prepared_inventory, verified_layout
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import project_local_system_prefix
    from ouroboros.llm_ollama_wire import native_messages
    from ouroboros.llm_openai_compatible import project_route_system

    for head in ((HostSection('knowledge_index', 'Knowledge'),), ()):
        core = ContextCore(base_prompt='Guide', bible_md='Constitution', body_map='Map text',
                           development_md='Handbook', semi_stable_text='', dynamic_text='', user_content_json='null',
                           development_required=True, semi_stable_sections=(HostSection('identity', 'Identity text'),),
                           dynamic_head_sections=head, dynamic_sections=(HostSection('recent_tools', 'Tools ran'),))
        governance = _governance_blocks(None, core, mode='max')
        layout = []
        blocks = _system_blocks(core, governance, 'Story', room, 'max', trace=lambda live: layout.extend(
            layout_witnesses(core, governance, {}, (), live, story_whole=True, room_pieces=[])))
        canonical = [{'role': 'system', 'content': blocks, STABLE_PREFIX_BLOCKS_KEY: len(blocks) - 1},
                     {'role': 'user', 'content': copy.deepcopy(words)}]
        local, _moved, notice = project_local_system_prefix(canonical)
        routed = {'provider': 'openai-compatible', 'base_url': 'http://127.0.0.1:8080/v1'}
        v1 = project_route_system(routed, canonical)
        target, built = LLMClient.__new__(LLMClient)._build_local_candidate(canonical, None, 512, 'auto')
        stamped = routed['wire_layout']
        assert stamped['notice'] == {**notice, 'stable_blocks': len(blocks) - 1}  # C's head is the range after them
        lanes = {'blocks': (local, notice, None), '/v1': (v1, stamped['notice'], stamped['system_spans']),
                 'Ollama': (native_messages(local, notice=notice), notice, None),
                 'built-in': (built['messages'], target['wire_layout']['notice'], None)}
        assert isinstance(v1[0]['content'], str) and v1[1] == local[1]
        for lane, (messages, fact, spans) in lanes.items():
            candidate = {'messages': messages}
            assert verified_layout(candidate, layout, spans=spans)[-1]['status'] == 'position_unverified', lane
            found = verified_layout(candidate, layout, notice=fact, spans=spans)
            assert [block['status'] for block in found][-1] == 'located', (lane, head, found)
            if lane in ('blocks', '/v1'):
                assert [block['status'] for block in found] == ['located'] * 4, found
            if lane == '/v1':  # one string: without where its sender put each block, only C is located in it
                unplaced = verified_layout(candidate, layout, notice=fact)
                assert [block['status'] for block in unplaced] == ['position_unverified'] * 3 + ['located'], unplaced
                placed = [row['prepared_text'] for row in found[:3]]
                assert {span['path'] for span in placed} == {'$.messages[0].content'}, placed
                assert [v1[0]['content'][span['start_char']:span['end_char']] for span in placed] == [
                    block['text'] for block in blocks[:3]]
            span, rest = found[-1]['prepared_text'], found[-1].get('continued_text')
            joined = _at(candidate, span['path'])[span['start_char']:span['end_char']]
            if rest is not None:
                joined += '\n\n' + _at(candidate, rest['path'])[rest['start_char']:rest['end_char']]
            assert joined == blocks[-1]['text'] and (rest is not None) is bool(head), (lane, head)
            assert span['path'].startswith('$.messages[0]' if head else '$.messages[1]'), (lane, span)
            inventory = prepared_inventory(candidate, found)
            assert inventory['fields'][0]['items_with_origin'] == (2 if lane in ('blocks', '/v1') or head else 1), (
                lane, inventory)


@pytest.mark.parametrize("words", ["Where did the attachment go?", [{"type": "text", "text": "Where did the attachment go?"}]])
def test_the_opening_inputs_note_is_located_after_the_local_notice(words):
    """A local server's send opens the task's own user item with the notice (``project_local_system_prefix``): the
    note a producer put on that row (``attachment_manifest/opening_input``) is located at it on every lane, as on the
    canonical layout, the task's part read after the notice its insertion fact describes."""
    from types import SimpleNamespace

    from ouroboros.context_assembly_trace import bind_contribution_input, note_contribution, verified_contributions
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import STABLE_HEAD_KEY, project_local_system_prefix, project_wire_messages
    from ouroboros.llm_ollama_wire import native_messages
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    blocks = [{'type': 'text', 'text': 'Guide', 'cache_control': {'type': 'ephemeral'}},
              {'type': 'text', 'text': 'Knowledge\n\n## This room\n\nrow', STABLE_HEAD_KEY: {'chars': 9}}]
    task = {'role': 'user', 'content': copy.deepcopy(words)}
    canonical = [{'role': 'system', 'content': blocks, STABLE_PREFIX_BLOCKS_KEY: 1}, task]
    slot = SimpleNamespace()
    note_contribution(slot, task, 'attachment_manifest', form='opening_input', observation={'manifest_items': 1})
    fit = PhysicalAttemptContext('owner_max', 'max', 'cold_estimate', '', '', None, None, False, False)
    fit = bind_contribution_input(fit, {'messages': canonical}, canonical, slot)
    local, _moved, notice = project_local_system_prefix(canonical)
    target, built = LLMClient.__new__(LLMClient)._build_local_candidate(canonical, None, 512, 'auto')
    lanes = {'canonical': (project_wire_messages(canonical), None), '/v1': (project_wire_messages(local), notice),
             'Ollama': (native_messages(local, notice=notice), notice),
             'built-in': (built['messages'], target['wire_layout']['notice'])}
    for lane, (messages, fact) in lanes.items():
        entries = verified_contributions({'messages': messages}, fit.contribution_input, notice=fact)['entries']
        note = next(row for row in entries if row['family'] == 'attachment_manifest')
        assert (note['form'], note['status'], note.get('path')) == ('opening_input', 'carrier_located', '$.messages[1]'), lane


def test_an_empty_first_text_before_an_image_stays_the_tasks_own_part():
    """The notice leads the person's first text part even when that part is empty (``"lead"``): the part, then the
    image, is the row a producer noted, located on /v1 as on the canonical layout. Native Ollama, which splits the
    item into rows, and the built-in model, which folds it into one string, leave it unverified."""
    from types import SimpleNamespace

    from ouroboros.context_assembly_trace import bind_contribution_input, note_contribution, verified_contributions
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import project_local_system_prefix, project_wire_messages
    from ouroboros.llm_ollama_wire import native_messages
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,QQ=='}}
    task = {'role': 'user', 'content': [{'type': 'text', 'text': ''}, image]}
    canonical = [{'role': 'system', 'content': [{'type': 'text', 'text': 'Guide'}, {'type': 'text', 'text': '## This room\n\nrow'}],
                  STABLE_PREFIX_BLOCKS_KEY: 1}, task]
    slot = SimpleNamespace()
    note_contribution(slot, task, 'attachment_manifest', form='opening_input', observation={'manifest_items': 1})
    fit = PhysicalAttemptContext('owner_max', 'max', 'cold_estimate', '', '', None, None, False, False)
    fit = bind_contribution_input(fit, {'messages': canonical}, canonical, slot)
    local, _moved, notice = project_local_system_prefix(canonical)
    target, built = LLMClient.__new__(LLMClient)._build_local_candidate(canonical, None, 512, 'auto')
    assert notice['part'] == 'lead' and target['wire_layout']['notice'] == {**notice, 'stable_blocks': 1}
    for lane, messages, fact, status in (('canonical', project_wire_messages(canonical), None, 'carrier_located'),
                                         ('/v1', project_wire_messages(local), notice, 'carrier_located'),
                                         ('Ollama', native_messages(local, notice=notice), notice, 'position_unverified'),
                                         ('built-in', built['messages'], notice, 'position_unverified')):
        entries = verified_contributions({'messages': messages}, fit.contribution_input, notice=fact)['entries']
        note = next(row for row in entries if row['family'] == 'attachment_manifest')
        assert note['status'] == status and note.get('path') == ('$.messages[1]' if status == 'carrier_located' else None), lane


@pytest.mark.parametrize("kept", [False, True])
def test_a_notice_quoted_where_the_host_moved_nothing_is_the_persons_words(kept):
    """No local transfer, so no insertion fact: a first user item that quotes a notice holds the person's words, its
    text after the quote no separate row's. The marked opening input stays at its own row when the send keeps it
    (``kept``) and is located nowhere when the send left that row empty; and a C the quote repeats is located in
    the system item alone."""
    from types import SimpleNamespace

    from ouroboros.context_assembly_trace import bind_contribution_input, note_contribution, verified_contributions
    from ouroboros.context_assembly_trace import verified_layout
    from ouroboros.llm_messages import local_notice, project_wire_messages
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    manifest = 'Attached: figures.csv (2 rows).'
    marked = {'role': 'user', 'content': manifest}
    canonical = [{'role': 'system', 'content': [{'type': 'text', 'text': 'Guide'}]},
                 {'role': 'user', 'content': local_notice('Knowledge\n\n## This room\n\nrow') + '\n\n' + manifest},
                 marked]
    slot = SimpleNamespace()
    note_contribution(slot, marked, 'attachment_manifest', form='opening_input', observation={'manifest_items': 1})
    fit = PhysicalAttemptContext('owner_max', 'max', 'cold_estimate', '', '', None, None, False, False)
    fit = bind_contribution_input(fit, {'messages': canonical}, canonical, slot)
    sent = project_wire_messages(canonical)
    if not kept:
        sent[2]['content'] = ''
    entries = verified_contributions({'messages': sent}, fit.contribution_input)['entries']
    note = next(row for row in entries if row['family'] == 'attachment_manifest')
    assert (note['status'], note.get('path')) == (('carrier_located', '$.messages[2]') if kept else ('position_unverified', None))

    core = ContextCore(base_prompt='Guide', bible_md='Constitution', body_map='Map text',
                       development_md='Handbook', semi_stable_text='', dynamic_text='', user_content_json='null',
                       development_required=True, dynamic_sections=(HostSection('recent_tools', 'Tools ran'),))
    governance = _governance_blocks(None, core, mode='max')
    layout = []
    blocks = _system_blocks(core, governance, 'Story', 'This room', 'max', trace=lambda live: layout.extend(
        layout_witnesses(core, governance, {}, (), live, story_whole=True, room_pieces=[])))
    quoted = [{'role': 'system', 'content': blocks},
              {'role': 'user', 'content': local_notice(blocks[-1]['text']) + '\n\nWhat changed?'}]
    found = verified_layout({'messages': project_wire_messages(quoted)}, layout)
    assert found[-1]['status'] == 'located' and found[-1]['prepared_text']['path'].startswith('$.messages[0]'), found


@pytest.mark.parametrize("lane,reads", [('built-in', 'rest'), ('Ollama', 'rest'), *(
    (lane, reads) for reads in ('whole', 'alone') for lane in ('/v1', 'Ollama', 'built-in'))])
@pytest.mark.parametrize("kept", [False, True])
def test_a_row_reading_like_the_item_the_host_opened_is_located_only_at_its_own(lane, reads, kept):
    """The item a local notice opened holds host text before the task's own part. A later marked row that reads like
    that part once the lane folds the first turn's parts (``rest``), like the opened item whole (``whole``), or like
    the notice the host sent as an item of its own before an answer (``alone``) is located at its own item when the
    send keeps it (``kept``) and nowhere when the send left that row empty: neither the notice's bytes nor the task's
    part after it carry another row."""
    from types import SimpleNamespace

    from ouroboros.context_assembly_trace import bind_contribution_input, note_contribution, verified_contributions
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import project_local_system_prefix, project_wire_messages
    from ouroboros.llm_ollama_wire import native_messages
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    def sent(rows):
        local, _moved, notice = project_local_system_prefix(copy.deepcopy(rows))
        if lane == 'built-in':
            target, built = LLMClient.__new__(LLMClient)._build_local_candidate(copy.deepcopy(rows), None, 512, 'auto')
            return built['messages'], target['wire_layout']['notice']
        return project_wire_messages(local) if lane == '/v1' else native_messages(local, notice=notice), notice

    blocks = [{'type': 'text', 'text': 'Guide'}, {'type': 'text', 'text': '## This room\n\nrow'}]
    system = {'role': 'system', 'content': blocks, STABLE_PREFIX_BLOCKS_KEY: 1}
    first = ({'role': 'assistant', 'content': 'An earlier answer.'} if reads == 'alone'
             else {'role': 'user', 'content': [{'type': 'text', 'text': 'A'}, {'type': 'text', 'text': 'B'}]})
    opened = sent([system, first, {'role': 'user', 'content': 'Later.'}])[0][1]['content']
    folded = 'A\nB' if lane == 'Ollama' else 'A\n\nB'  # the first turn's parts as the lane joins them
    marked = {'role': 'user', 'content': folded if reads == 'rest' else copy.deepcopy(opened)}
    canonical = [system, first, marked]
    slot = SimpleNamespace()
    note_contribution(slot, marked, 'attachment_manifest', form='opening_input', observation={'manifest_items': 1})
    fit = PhysicalAttemptContext('owner_max', 'max', 'cold_estimate', '', '', None, None, False, False)
    fit = bind_contribution_input(fit, {'messages': canonical}, canonical, slot)
    messages, fact = sent(canonical)
    assert fact['part'] == ('alone' if reads == 'alone' else 'lead') and messages[1]['content'] == opened
    if not kept:
        messages[-1]['content'] = ''
    entries = verified_contributions({'messages': messages}, fit.contribution_input, notice=fact)['entries']
    note = next(row for row in entries if row['family'] == 'attachment_manifest')
    assert (note['status'], note.get('path')) == (
        ('carrier_located', f'$.messages[{len(messages) - 1}]') if kept else ('position_unverified', None)), lane


@pytest.mark.parametrize("lane", ["Ollama", "built-in"])
def test_the_opened_row_is_located_nowhere_when_another_item_carries_its_words(lane):
    """Neon r6: the noted first turn the host opened after its local notice reads like a later turn the lane splits
    (native Ollama: a text and an image) or folds (the built-in model: two text parts) into an item of the same words.
    Two items carry that row, so it is located at neither, and never at the other one."""
    from types import SimpleNamespace

    from ouroboros.context_assembly_trace import bind_contribution_input, note_contribution, verified_contributions
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import project_local_system_prefix
    from ouroboros.llm_ollama_wire import native_messages
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,QQ=='}}
    blocks = [{'type': 'text', 'text': 'Guide'}, {'type': 'text', 'text': '## This room\n\nrow'}]
    system = {'role': 'system', 'content': blocks, STABLE_PREFIX_BLOCKS_KEY: 1}
    if lane == 'Ollama':
        marked = {'role': 'user', 'content': 'Look'}
        later = {'role': 'user', 'content': [{'type': 'text', 'text': 'Look'}, image]}
    else:
        marked = {'role': 'user', 'content': 'A\n\nB'}
        later = {'role': 'user', 'content': [{'type': 'text', 'text': 'A'}, {'type': 'text', 'text': 'B'}]}
    canonical = [system, marked, {'role': 'assistant', 'content': 'Ok'}, later]
    slot = SimpleNamespace()
    note_contribution(slot, marked, 'attachment_manifest', form='opening_input', observation={'manifest_items': 1})
    fit = PhysicalAttemptContext('owner_max', 'max', 'cold_estimate', '', '', None, None, False, False)
    fit = bind_contribution_input(fit, {'messages': canonical}, canonical, slot)
    if lane == 'Ollama':
        local, _moved, notice = project_local_system_prefix(copy.deepcopy(canonical))
        messages = native_messages(local, notice=notice)
    else:
        target, built = LLMClient.__new__(LLMClient)._build_local_candidate(copy.deepcopy(canonical), None, 512, 'auto')
        messages, notice = built['messages'], target['wire_layout']['notice']
    assert any(row['content'] == marked['content'] for row in messages[2:]), messages  # the other carrier
    entries = verified_contributions({'messages': messages}, fit.contribution_input, notice=notice)['entries']
    note = next(row for row in entries if row['family'] == 'attachment_manifest')
    assert (note['status'], note.get('path')) == ('position_unverified', None), (lane, note)


@pytest.mark.parametrize("texts, scanned", [(31, True), (32, False)])
def test_the_hosts_own_notice_part_takes_none_of_the_parts_the_report_reads(texts, scanned):
    """Astra r7: before a first turn that opens with an image the host sends its notice as a part of its own
    (``"own"``). That part takes none of the 32 parts the report reads: an image and 31 texts, and the person's later
    words, are located on /v1 as on the canonical layout; 33 parts of the person's leave the scan incomplete on both."""
    from types import SimpleNamespace

    from ouroboros.context_assembly_trace import bind_contribution_input, note_contribution, verified_contributions
    from ouroboros.llm_messages import project_local_system_prefix, project_wire_messages
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    image = {'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,QQ=='}}
    first = {'role': 'user', 'content': [image, *({'type': 'text', 'text': f'Line {n}'} for n in range(texts))]}
    later = {'role': 'user', 'content': 'Use the corrected dates.'}
    system = {'role': 'system', 'content': [{'type': 'text', 'text': 'Guide'}, {'type': 'text', 'text': '## This room\n\nrow'}],
              STABLE_PREFIX_BLOCKS_KEY: 1}
    canonical = [system, first, {'role': 'assistant', 'content': 'Okay.'}, later]
    slot = SimpleNamespace()
    note_contribution(slot, first, 'attachment_manifest', form='opening_input')
    note_contribution(slot, later, 'owner_input')
    fit = PhysicalAttemptContext('owner_max', 'max', 'cold_estimate', '', '', None, None, False, False)
    fit = bind_contribution_input(fit, {'messages': canonical}, canonical, slot)
    local, _moved, notice = project_local_system_prefix(copy.deepcopy(canonical))
    assert notice['part'] == 'own'
    layouts = []
    for messages, fact in ((project_wire_messages(canonical), None), (project_wire_messages(local), notice)):
        trace = verified_contributions({'messages': messages}, fit.contribution_input, notice=fact)
        layouts.append(sorted((row['family'], row['status'], row.get('path')) for row in trace['entries']))
        assert (trace['physical_position_scan'] == 'complete') is scanned, (fact, trace)
    assert layouts[0] == layouts[1], layouts
    assert (('owner_input', 'carrier_located', '$.messages[3]') in layouts[1]) is scanned, layouts[1]


def test_the_sealed_send_carries_its_insertion_fact_to_the_layout(tmp_path, monkeypatch):
    """The local sender's insertion fact rides the per-call target (``wire_layout``) into the attempt's request and the
    sealed manifest (``llm_attempt._candidate_before_dispatch``), where the report locates C's rest inside the notice.
    The same bytes dispatched without that fact report no notice. The person's own server's send, its system item one
    string, carries where each block lies in it (``system_spans``) the same way, and every block is located there;
    without them none is but C."""
    from ouroboros.llm_messages import project_local_system_prefix
    from ouroboros.llm_openai_compatible import project_route_system
    from ouroboros.observability import read_call_manifest_ref
    from tests._context_reports import _target

    root = tmp_path / 'sealed'
    monkeypatch.setenv('OUROBOROS_DATA_DIR', str(root))
    monkeypatch.setenv('OUROBOROS_SETTINGS_PATH', str(root / 'settings.json'))
    monkeypatch.setattr(usage_accounting, 'estimate_cost_optional', lambda *args, **kwargs: 0.01)
    core = ContextCore(base_prompt='Guide', bible_md='Constitution', body_map='Map text',
                       development_md='Handbook', semi_stable_text='', dynamic_text='', user_content_json='null',
                       development_required=True, dynamic_head_sections=(HostSection('knowledge_index', 'Knowledge'),),
                       dynamic_sections=(HostSection('recent_tools', 'Tools ran'),))
    governance = _governance_blocks(None, core, mode='max')
    layout = []
    blocks = _system_blocks(core, governance, 'Story', 'This room', 'max', trace=lambda live: layout.extend(
        layout_witnesses(core, governance, {}, (), live, story_whole=True, room_pieces=[])))
    canonical = [{'role': 'system', 'content': blocks, STABLE_PREFIX_BLOCKS_KEY: len(blocks) - 1},
                 {'role': 'user', 'content': 'My input'}]
    sent, moved, notice = project_local_system_prefix(canonical)
    routed = {'provider': 'openai-compatible', 'base_url': 'http://127.0.0.1:8080/v1'}
    folded = project_route_system(routed, canonical)
    fit = PhysicalAttemptContext(profile='owner_max', rendered_mode='max', measurement_basis='cold_estimate',
        route_fp='', round_id='1', target_total_tokens=None, capacity_total_tokens=None, context_target_miss=False,
        automatic_pass_used=False, assembly_witnesses=tuple(layout))
    for messages, shape in ((sent, {'local_stable_prefix': True, 'moved_blocks': moved, 'notice': notice}),
                            (folded, routed['wire_layout'])):
        for stamped in (True, False):
            target = {**_target(), **({'wire_layout': shape} if stamped else {})}
            with usage_accounting.bind_physical_attempt_context(fit):
                attempt = _dispatch(root, 'sealed-test', target=target,
                                    payload={'model': 'gpt-x', 'messages': copy.deepcopy(messages), 'tools': []})
            facts, _request = context_attempt_reader.read_attempt(root, 'sealed-test', attempt['attempt_id'],
                                                                  report_facts=True)
            manifest = read_call_manifest_ref(root, attempt['candidate_manifest_ref'], task_id='sealed-test')
            assert manifest.get('local_notice') == (shape['notice'] if stamped else None)
            assert manifest.get('system_spans') == (shape.get('system_spans') if stamped else None)
            statuses = [block['status'] for block in facts['assembly_source_map']]
            unplaced = 'position_unverified' if messages is folded else 'located'  # the blocks before C, unstamped
            assert statuses == (['located'] * len(blocks) if stamped
                                else [unplaced] * (len(blocks) - 1) + ['position_unverified']), statuses
            if stamped:
                assert facts['assembly_source_map'][-1]['continued_text']['path'] == '$.messages[1].content'
    assert isinstance(folded[0]['content'], str) and len(routed['wire_layout']['system_spans']) == len(blocks)
    assert routed['wire_layout']['notice'] == {**notice, 'stable_blocks': len(blocks) - 1}


@pytest.mark.parametrize('lane', ['anthropic', 'openrouter-anthropic'])
def test_a_send_laid_out_for_its_cache_keeps_every_block_located(tmp_path, monkeypatch, lane):
    """A send cached by explicit breakpoints cuts resident memory and the changing block in two and puts the latter's
    opening before a narrowed story (``llm_messages._cache_declared_system_context``). The places its sender records
    (``system_parts``) ride the per-call target into the sealed manifest, and the report locates each block by its two
    ranges, which hold its text between them. The same bytes without that record locate only what stayed whole."""
    from ouroboros.observability import read_call_manifest_ref
    from tests._context_reports import _target
    from tests.test_message_cache_boundary import _payload  # the request the lane itself builds

    root = tmp_path / 'laid-out'
    monkeypatch.setenv('OUROBOROS_DATA_DIR', str(root))
    monkeypatch.setenv('OUROBOROS_SETTINGS_PATH', str(root / 'settings.json'))
    monkeypatch.setattr(usage_accounting, 'estimate_cost_optional', lambda *args, **kwargs: 0.01)
    core = ContextCore(base_prompt='Guide', bible_md='Constitution', body_map='Map text', development_md='',
                       semi_stable_text='', dynamic_text='', user_content_json='null',
                       semi_stable_sections=(HostSection('identity', 'Identity text'),),
                       dynamic_head_sections=(HostSection('shared_understanding', 'Overview'),
                                              HostSection('knowledge_index', 'Knowledge'),
                                              HostSection('project_journal', 'Journal')),
                       dynamic_sections=(HostSection('recent_tools', 'Tools ran'),))
    governance = _governance_blocks(None, core, mode='low')
    layout, shape = [], {}
    blocks = _system_blocks(core, governance, 'Story', 'This room', 'low', story_whole=False, trace=lambda live: (
        layout.extend(layout_witnesses(core, governance, {}, (), live, story_whole=False, room_pieces=[]))))
    payload = _payload(lane, [{'role': 'system', 'content': blocks, STABLE_PREFIX_BLOCKS_KEY: len(blocks) - 1},
                              {'role': 'user', 'content': 'My input', 'cache_control': {'type': 'ephemeral'}}],
                       monkeypatch, shape)
    assert shape['system_parts'] == [[0], [1, 3], [2, 4]]
    body = {key: payload[key] for key in ('system', 'messages', 'tools') if key in payload}
    fit = PhysicalAttemptContext(profile='owner_low', rendered_mode='low', measurement_basis='cold_estimate',
        route_fp='', round_id='1', target_total_tokens=None, capacity_total_tokens=None, context_target_miss=False,
        automatic_pass_used=False, assembly_witnesses=tuple(layout))
    for parts in (shape['system_parts'], None, [[0], [1], [2, 4]], [[0], ['1', 3]]):
        target = {**_target(), **({'wire_layout': {'system_parts': parts}} if parts else {})}
        with usage_accounting.bind_physical_attempt_context(fit):
            attempt = _dispatch(root, 'laid-out-test', target=target,
                                payload={'model': 'fixture-model', **copy.deepcopy(body)})
        facts, _request = context_attempt_reader.read_attempt(root, 'laid-out-test', attempt['attempt_id'],
                                                              report_facts=True)
        manifest = read_call_manifest_ref(root, attempt['candidate_manifest_ref'], task_id='laid-out-test')
        assert manifest.get('system_parts') == parts
        found = facts['assembly_source_map']
        placed = {0: True, 1: parts == shape['system_parts'], 2: bool(parts) and len(parts) == 3}  # a record names each
        assert [row['status'] == 'located' for row in found] == list(placed.values()), (parts, found)
        if parts != shape['system_parts']:
            continue
        for row, block in zip(found, blocks):
            spans = [row['prepared_text'], *([row['continued_text']] if 'continued_text' in row else [])]
            assert len(spans) == (1 if row['block'] == 0 else 2)
            assert ''.join(_at(body, span['path'])[span['start_char']:span['end_char']] for span in spans) == block['text']


def _boundary_view(stable, head, common='A'):
    """One start's system rows and witnesses: the governance block ``common``, a stable block ``stable``, and C whose
    head is ``head`` and whose rest is the room (``capture_system_projection``)."""
    core = ContextCore(base_prompt=common, bible_md='', body_map='', development_md='', semi_stable_text='',
                       dynamic_text='', user_content_json='"task"',
                       semi_stable_sections=(HostSection('identity', stable),),
                       dynamic_head_sections=(HostSection('knowledge_index', head),))
    blocks, facts = capture_system_projection(core, (common,), '', 'R', 'max', {}, (), True, shown=None, facts={})
    rows = [{'role': 'system', 'content': blocks, STABLE_PREFIX_BLOCKS_KEY: len(blocks) - 1},
            {'role': 'user', 'content': 'task'}]
    return rows, projection_fields(blocks, facts)['assembly_witnesses']


def _layout_of(messages, witnesses, layout):
    """``verified_layout`` of ``messages`` with the facts their sender stamped (``wire_layout``)."""
    from ouroboros.context_assembly_trace import verified_layout

    return verified_layout({'messages': messages}, witnesses, notice=layout.get('notice'),
                           spans=layout.get('system_spans'))


def _view(*, handbook='', identity='', head='', room='R'):
    """One start's rows and witnesses as Main sends them (``ContextFitProjection.system_message``): the governance
    block ``A``, a required handbook ``handbook`` (D), an identity block ``identity`` (B) and C, whose head is
    ``head`` and whose rest is ``room``; an empty part renders nothing."""
    import json

    from ouroboros.context_fit import ContextFitProjection

    core = ContextCore(base_prompt='A', bible_md='', body_map='', development_md=handbook, semi_stable_text='',
                       dynamic_text='', user_content_json='"task"', development_required=bool(handbook),
                       semi_stable_sections=(HostSection('identity', identity),) if identity else (),
                       dynamic_head_sections=(HostSection('knowledge_index', head),) if head else ())
    blocks, facts = capture_system_projection(core, ('A', handbook), '', room, 'max', {}, (), True, shown=None, facts={})
    projection = ContextFitProjection('max', json.dumps(blocks), 1, 1, 1.0, **projection_fields(blocks, facts))
    return [projection.system_message(), {'role': 'user', 'content': 'task'}], projection.assembly_witnesses


def test_a_view_from_before_a_moved_boundary_claims_none_of_its_neighbours_text(tmp_path, monkeypatch):
    """Between two builds the boundary between the stable block and C's head moved: ``B`` and ``X\\n\\nH`` became
    ``B\\n\\nX`` and ``H``. The person's own server is sent ``A\\n\\nB\\n\\nX\\n\\nH`` with each block's range recorded.
    Sealed against the earlier view's witnesses, C's head is its own block's whole range or nothing: the earlier C is
    not located over the ``X`` this send's stable block holds, where a suffix of the string would place it (Astra,
    sys-r1). Sealed against the current witnesses, every block is located at its own range."""
    from ouroboros.llm_openai_compatible import project_route_system
    from ouroboros.observability import read_call_manifest_ref
    from tests._context_reports import _target

    root = tmp_path / 'moved'
    monkeypatch.setenv('OUROBOROS_DATA_DIR', str(root))
    monkeypatch.setenv('OUROBOROS_SETTINGS_PATH', str(root / 'settings.json'))
    monkeypatch.setattr(usage_accounting, 'estimate_cost_optional', lambda *args, **kwargs: 0.01)
    _earlier_rows, earlier = _boundary_view('B', 'X\n\nH')
    rows, current = _boundary_view('B\n\nX', 'H')
    routed = {'provider': 'openai-compatible', 'base_url': 'http://127.0.0.1:8080/v1'}
    sent = project_route_system(routed, rows)
    assert sent[0]['content'] == 'A\n\nB\n\nX\n\nH'
    assert routed['wire_layout']['system_spans'] == [[0, 1, 'A'], [3, 7, 'B'], [9, 10, 'C']]
    sealed = {}
    for name, witnesses in (('current', current), ('earlier', earlier)):
        fit = PhysicalAttemptContext('owner_max', 'max', 'cold_estimate', '', '', None, None, False, False,
                                     assembly_witnesses=tuple(witnesses))
        with usage_accounting.bind_physical_attempt_context(fit):
            attempt = _dispatch(root, 'moved', target={**_target(), 'wire_layout': routed['wire_layout']},
                                payload={'model': 'gpt-x', 'messages': copy.deepcopy(sent), 'tools': []})
        manifest = read_call_manifest_ref(root, attempt['candidate_manifest_ref'], task_id='moved')
        sealed[name] = manifest['assembly_source_map']
        assert sealed[name] == _layout_of(sent, witnesses, routed['wire_layout'])
    assert [block['status'] for block in sealed['current']] == ['located'] * 3
    assert sealed['current'][-1]['prepared_text'] == {'path': '$.messages[0].content', 'start_char': 9, 'end_char': 10}
    assert [block['status'] for block in sealed['earlier']] == ['located', 'position_unverified', 'position_unverified']


@pytest.mark.parametrize("bad", ["one edge", "text edges", "reversed", "past the end", "missing", "negative", "floats"])
def test_a_malformed_block_range_locates_nothing_and_keeps_the_rest_of_the_map(bad):
    """A recorded range that is not two whole numbers inside the joined string locates its block nowhere: no negative
    positions, and no error that would empty the whole map at the seal; the other blocks keep their ranges (Neon,
    sys-r1)."""
    from ouroboros.llm_openai_compatible import project_route_system

    rows, witnesses = _boundary_view('B', 'H')
    routed = {'provider': 'openai-compatible', 'base_url': 'http://127.0.0.1:8080/v1'}
    sent = project_route_system(routed, rows)
    size = len(sent[0]['content'])
    span = {'one edge': [0], 'text edges': ['0', '1'], 'reversed': [1, 0], 'past the end': [0, size + 1],
            'missing': None, 'negative': [-size, 1 - size], 'floats': [0.0, 1.0]}[bad]
    layout = {**routed['wire_layout'], 'system_spans': [span, *routed['wire_layout']['system_spans'][1:]]}
    found = _layout_of(sent, witnesses, layout)
    assert [block['status'] for block in found] == ['position_unverified', 'located', 'located'], found
    assert all(row['prepared_text']['start_char'] >= 0 for row in found if row['status'] == 'located')


def test_the_first_block_of_the_joined_string_is_located_only_at_its_own_range():
    """The first block of the one string the person's own server is sent lies at its recorded range, as every other
    block does, never at the whole string: a view from before whose first block hashes that whole string locates it
    nowhere and leaves B and C their ranges, and a lone block's malformed range locates it nowhere; the whole string
    as a carrier located both (Astra, sys-r2). The current view locates every block, a lone block at its range."""
    from ouroboros.context_assembly_trace import source_rows
    from ouroboros.llm_messages import BLOCK_ROLE_KEY
    from ouroboros.llm_openai_compatible import project_route_system

    def joined(rows):
        routed = {'provider': 'openai-compatible', 'base_url': 'http://127.0.0.1:8080/v1'}
        return project_route_system(routed, rows), routed['wire_layout']

    rows, current = _boundary_view('B', 'H')
    sent, layout = joined(rows)
    assert sent[0]['content'] == 'A\n\nB\n\nH' and layout['system_spans'] == [[0, 1, 'A'], [3, 4, 'B'], [6, 7, 'C']]
    _earlier_rows, earlier = _boundary_view('B', 'H', common=sent[0]['content'])
    found = {name: [block['status'] for block in _layout_of(sent, witnesses, layout)]
             for name, witnesses in (('current', current), ('earlier', earlier))}
    assert found == {'current': ['located'] * 3, 'earlier': ['position_unverified', 'located', 'located']}, found
    lone, layout = joined([{'role': 'system', 'content': [{'type': 'text', 'text': 'A', BLOCK_ROLE_KEY: 'A'}]},
                           {'role': 'user', 'content': 'task'}])
    witness = [source_rows('A', 0, [{'family': 'governance', 'form': 'rendered', 'start': 0, 'chars': 1}], role='A')]
    found = [_layout_of(lone, witness, {**layout, 'system_spans': spans})[0]
             for spans in ([[0, 1, 'A']], [[-1, 1, 'A']], [[0, 1]])]  # a range with no recorded role locates nothing
    assert layout == {'system_spans': [[0, 1, 'A']]} and [row['status'] for row in found] == [
        'located', 'position_unverified', 'position_unverified'], found


@pytest.mark.parametrize('case', ['changed', 'unchanged', 'all moved'])
def test_c_is_located_only_at_this_sends_own_c(case):
    """C's head lies at this send's own C: after the stable blocks its notice counts (``stable_blocks``), at the end of
    the one string; C moved whole has no head there. A stable block added since an earlier view, reading like that
    view's head, never becomes its C (Astra, sys-r3); the earlier C is located only where this send's C holds its very
    bytes, as when the two sends are byte-identical. The current view locates every block."""
    from ouroboros.llm_openai_compatible import project_route_system

    def joined(rows):
        routed = {'provider': 'openai-compatible', 'base_url': 'http://127.0.0.1:8080/v1'}
        return project_route_system(routed, rows), routed['wire_layout']

    head = {'changed': 'Q', 'unchanged': 'H', 'all moved': ''}[case]
    rows, current = _boundary_view('H', head)
    earlier_rows, earlier = _boundary_view('', 'H', common='A\n\nH' if case == 'unchanged' else 'A')
    sent, layout = joined(rows)
    assert sent[0]['content'] == 'A\n\nH' + (f'\n\n{head}' if head else '')
    if case == 'unchanged':  # the earlier view's send is these very bytes
        assert joined(earlier_rows)[0] == sent
    found = {name: _layout_of(sent, witnesses, layout) for name, witnesses in (('current', current), ('earlier', earlier))}
    assert [block['status'] for block in found['current']] == ['located'] * 3, found['current']
    own = found['current'][-1]['prepared_text']
    assert own['path'] == ('$.messages[1].content' if case == 'all moved' else '$.messages[0].content'), own
    assert found['earlier'][-1].get('prepared_text') == (own if case == 'unchanged' else None), found['earlier']
    assert layout['notice']['stable_blocks'] == 2


def test_a_block_of_an_earlier_view_is_never_located_in_another_blocks_range():
    """In the one string, a stable block lies only before the stable blocks this send's notice counts, never at C's
    head, and C never whole at a stable block's range: an earlier view's stable block reading like this send's head,
    and an earlier C reading like this send's stable block, are located nowhere (sys-r3, the class Astra's case
    belongs to). The current view locates every block."""
    from ouroboros.llm_openai_compatible import project_route_system

    found = {}
    for name, (now, before) in {'stable at the head': (('', 'H'), ('H', 'Q')),
                                'C at a stable block': (('X\n\nR', 'Q'), ('', 'X'))}.items():
        rows, current = _boundary_view(*now)
        _earlier_rows, earlier = _boundary_view(*before)
        routed = {'provider': 'openai-compatible', 'base_url': 'http://127.0.0.1:8080/v1'}
        sent = project_route_system(routed, rows)
        found[name] = [[block['status'] for block in _layout_of(sent, witnesses, routed['wire_layout'])]
                       for witnesses in (current, earlier)]
    assert found == {'stable at the head': [['located'] * 2, ['located', 'position_unverified', 'position_unverified']],
                     'C at a stable block': [['located'] * 3, ['located', 'position_unverified']]}, found


@pytest.mark.parametrize('case', ['repeated', 'tail only'])
def test_the_notice_holds_a_whole_c_only_where_c_moved_whole(case):
    """While C's head still ends the one string (its notice counts fewer stable blocks than the string has ranges),
    the notice holds C's rest alone: an earlier C that reads like that rest is located nowhere, also where a stable
    block repeats it and so left the notice its only candidate (Astra, sys-r4: 257aeb79 then confirmed it). The
    current view locates every block, C across the string and the notice."""
    from ouroboros.llm_openai_compatible import project_route_system

    rows, current = _view(identity='R' if case == 'repeated' else '', head='H')
    _earlier_rows, earlier = _view(head='R', room='')
    routed = {'provider': 'openai-compatible', 'base_url': 'http://127.0.0.1:8080/v1'}
    sent = project_route_system(routed, rows)
    assert sent[0]['content'] == ('A\n\nR\n\nH' if case == 'repeated' else 'A\n\nH')
    found = {name: _layout_of(sent, witnesses, routed['wire_layout'])
             for name, witnesses in (('current', current), ('earlier', earlier))}
    assert [block['status'] for block in found['current']] == ['located'] * len(current), found['current']
    assert found['current'][-1]['continued_text']['path'] == '$.messages[1].content'
    assert found['earlier'][-1]['status'] == 'position_unverified', found['earlier']


@pytest.mark.parametrize('case', ['identity to development', 'development to identity', 'nothing moved'])
def test_a_block_is_located_only_in_the_role_this_send_records_beside_its_range(case):
    """Each range of the one string carries the role its assembler gave the block there (``system_spans``: A, D, B or
    C), and a witness is located at a range only in that same role: an earlier identity block (B) whose bytes and
    index a required handbook (D) now holds, or the reverse, and an earlier C whose index names today's B where
    nothing moved, are located nowhere (Astra, sys-r4). The current view locates every block in its own role."""
    from ouroboros.llm_openai_compatible import project_route_system

    before, now, family, roles = {
        'identity to development': (dict(identity='H', head='C'), dict(handbook='H', head='C'), 'identity', 'ADC'),
        'development to identity': (dict(handbook='H', head='C'), dict(identity='H', head='C'), 'development', 'ABC'),
        'nothing moved': (dict(head='H', room=''), dict(identity='H', room=''), 'knowledge_index', 'ABC')}[case]
    rows, current = _view(**now)
    _earlier_rows, earlier = _view(**before)
    routed = {'provider': 'openai-compatible', 'base_url': 'http://127.0.0.1:8080/v1'}
    sent = project_route_system(routed, rows)
    found = {name: _layout_of(sent, witnesses, routed['wire_layout'])
             for name, witnesses in (('current', current), ('earlier', earlier))}
    assert [block['status'] for block in found['current']] == ['located'] * len(current), found['current']
    old = next(block for block in found['earlier'] if any(group['family'] == family for group in block['groups']))
    assert old['status'] == 'position_unverified', found['earlier']
    assert [span[2] for span in routed['wire_layout']['system_spans']] == list(roles)


@pytest.mark.parametrize('form', ['quoted notice', 'quoted notice as a text part', 'separate system message'])
def test_a_joined_send_holds_its_blocks_only_in_its_string_and_its_declared_notice(form):
    """Where the sender joined the system blocks into one string and recorded their ranges, nothing after that string
    carries one of them but the notice its insertion fact declares: a task that quotes an earlier view's cloud notice,
    as a string or as a text part, and a separate system message after the joined one hold no block. The current view
    keeps B at its range of the string (Astra, sys-r5: the earlier C was located inside the owner's words or in that
    second system message, and the real B lost its range to it)."""
    from ouroboros.llm_openai_compatible import project_route_system

    older_rows, older = _view(head='H', room='')
    rows, current = _view(identity='H', room='')
    if form == 'separate system message':
        rows.insert(1, {'role': 'system', 'content': 'H'})
    else:
        quote = split_leading_system_prefix(older_rows)[0][1]['content']  # the notice an earlier cloud send carried
        rows[1] = {'role': 'user', 'content': quote if form == 'quoted notice' else [{'type': 'text', 'text': quote}]}
    routed = {'provider': 'openai-compatible', 'base_url': 'http://127.0.0.1:8080/v1'}
    sent = project_route_system(routed, rows)
    assert sent[0]['content'] == 'A\n\nH\n\n' and 'notice' not in routed['wire_layout']
    found = {name: _layout_of(sent, witnesses, routed['wire_layout'])
             for name, witnesses in (('current', current), ('earlier', older))}
    assert [block['status'] for block in found['current']] == ['located'] * len(current), found['current']
    assert found['current'][1]['prepared_text'] == {'path': '$.messages[0].content', 'start_char': 3, 'end_char': 4}
    assert [block['status'] for block in found['earlier']] == ['located', 'position_unverified'], found['earlier']


def test_an_alternating_send_locates_no_row_it_joined_and_every_other_row_at_its_own_place():
    """The copy a strict chat template is sent once it refused the turn order (``llm_messages.alternating_turns``)
    joins a user row with the user row after it, the send's clock line with the last user row, and puts a one-space
    answer before a user row that follows a tool round. Its system string and the notice its insertion fact declares
    hold every block where the ordinary copy holds them; a row it joined is located nowhere, the task the notice opened
    too once the first send's clock line joins it; every other row is located at its own place in that copy, never at
    a joined turn or a bridge."""
    from types import SimpleNamespace

    from ouroboros.context_assembly_trace import bind_contribution_input, note_contribution, verified_contributions
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.llm_messages import alternating_turns, project_wire_messages
    from ouroboros.llm_openai_compatible import project_route_system
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from ouroboros.send_clock import MainSendClock, SendClockPolicy, stamp_clock_note

    rows, witnesses = _view(handbook='D', identity='B', head='H', room='R')

    def round_(n, *after):
        call = {'id': f'c{n}', 'type': 'function', 'function': {'name': 'f', 'arguments': '{}'}}
        return [{'role': 'assistant', 'content': None, 'tool_calls': [call]},
                {'role': 'tool', 'tool_call_id': f'c{n}', 'content': f'result {n}'}, *after]

    def typed(kind, text):
        return {'role': 'user', HOST_CONTEXT_KIND_KEY: kind, 'content': text}

    facts = {'role': 'user', 'content': 'round facts'}
    later = [*rows, *round_(1, facts, typed('owner_words', 'the words')), *round_(2, typed('return_facts', 'back')),
             *round_(3, typed('reply_citation', 'cited'))]
    found = {}
    for name, canonical in (('first', rows), ('later', later)):
        slot = SimpleNamespace()  # a bind retires the notes of rows it does not hold
        note_contribution(slot, rows[1], 'attachment_manifest', form='opening_input', observation={'manifest_items': 1})
        note_contribution(slot, facts, 'place_arrival', form='containing_row')
        fit = PhysicalAttemptContext('owner_max', 'max', 'cold_estimate', '', '', None, None, False, False)
        fit = bind_contribution_input(fit, {'messages': canonical}, canonical, slot)
        for strict in (False, True):
            routed = {'provider': 'openai-compatible', 'base_url': 'http://127.0.0.1:8080/v1'}
            sent, fact = project_route_system(routed, canonical), None
            if strict:  # the send copy's turns joined as the route's verdict asks (``_build_remote_kwargs``)
                sent, fact = alternating_turns(sent)
            with MainSendClock(SendClockPolicy()).bound():
                messages = stamp_clock_note({'messages': project_wire_messages(sent)}, alternating=strict)['messages']
            layout = routed['wire_layout']
            entries = verified_contributions({'messages': messages}, fit.contribution_input, notice=layout['notice'])
            found[name, strict] = (fact, _layout_of(messages, witnesses, layout),
                                   [(row['family'], row.get('path', row['status'])) for row in entries['entries']])
    for name in ('first', 'later'):
        assert found[name, True][1] == found[name, False][1], name
        assert [block['status'] for block in found[name, True][1]] == ['located'] * len(witnesses), found[name, True]
    assert [found[name, True][0] for name in ('first', 'later')] == [
        {'user_merges': 0, 'assistant_merges': 0, 'joined': [], 'bridges': []},
        {'user_merges': 1, 'assistant_merges': 0, 'joined': [5], 'bridges': [4, 8, 12]}]
    assert found['first', False][2] == [('attachment_manifest', '$.messages[1]')]
    assert found['first', True][2] == [('attachment_manifest', 'position_unverified')]
    at = [f'$.messages[{i}]' for i in range(14)]
    assert found['later', False][2] == [
        ('attachment_manifest', at[1]), ('tool_result', at[3]), ('place_arrival', at[4]), ('protected_input', at[5]),
        ('tool_result', at[7]), ('return_context', at[8]), ('tool_result', at[10]), ('reply_context', at[11])]
    assert found['later', True][2] == [
        ('attachment_manifest', at[1]), ('tool_result', at[3]), ('place_arrival', 'position_unverified'),
        ('protected_input', 'position_unverified'), ('tool_result', at[7]), ('return_context', at[9]),
        ('tool_result', at[11]), ('reply_context', 'position_unverified')]


def test_projection_witness_is_bound_to_the_selected_blocks_and_declared_append():
    core = ContextCore(base_prompt='Guide', bible_md='Constitution', body_map='Map text',
                       development_md='Handbook', semi_stable_text='', dynamic_text='', user_content_json='null',
                       dynamic_sections=(HostSection('recent_tools', 'Tools ran'),))
    governance = _governance_blocks(None, core, mode='max')
    facts = {'floor': {'steps': {}}}
    system, captured = capture_system_projection(core, governance, 'Story', 'Room', 'max', {}, (), True,
                                                  shown=None, facts=facts)
    appended = [*system[:-1], {**system[-1], 'text': system[-1]['text'] + '\n\nSelected first-contact note'}]
    first_contact = {**captured, 'first_contact_preference': True}
    rendered = projection_fields(system, captured)  # every rendered view: a later rebind may select it unrendered
    assert rendered['memory_facts'] == facts and '_assembly_layout' not in rendered['memory_facts']
    assert [row['carrier_sha256'] for row in rendered['assembly_witnesses']] == [digest(block['text']) for block in system]
    assert projection_fields(appended, captured)['assembly_witnesses'] == ()
    measured = projection_fields(appended, first_contact)
    assert measured['memory_facts'] == {**facts, 'first_contact_preference': True}
    tail = measured['assembly_witnesses'][-1]
    assert tail['carrier_sha256'] == digest(appended[-1]['text'])
    assert tail['groups'][-1]['family'] == 'memory_fit_notes'
    changed_book = [{**appended[0], 'text': 'Different stable text'}, *appended[1:]]
    assert projection_fields(changed_book, first_contact)['assembly_witnesses'] == ()


def test_an_optional_section_this_actor_cannot_read_keeps_the_map_and_names_no_source(tmp_path):
    """``section_floor.address_section`` shortens an optional attachment for an actor with no reader and records
    ``source_ref: None``. That section is still witnessed as shortened, without a retained address; every other
    section keeps its witness. The Body Map's fact names every source of both books it was rendered from, whole
    (``body_map``) or at its parts (``map_parts``); the required handbook's block is the whole book."""
    from ouroboros.section_floor import address_section
    from tests._reference_book_fixtures import booked

    design = HostSection('design_bible', '## Design bible\n\n' + 'Airy rule. ' * 400, operative_view='## Design bible\n\nAiry.')
    core = ContextCore(base_prompt='Guide', bible_md='Constitution', body_map='Map text', development_md='Handbook',
                       semi_stable_text='', dynamic_text='', user_content_json='null', development_required=True,
                       dynamic_sections=(HostSection('recent_tools', 'Tools ran'), design))
    receipts, addressed = [], {}
    assert address_section(design, receipts, addressed, root='', task_id='') > 0
    assert receipts[0]['source_ref'] is None and 'unavailable to this actor' in addressed['design_bible']
    system, captured = capture_system_projection(core, _governance_blocks(None, core, mode='max'), 'Story', 'Room', 'max',
                                                  addressed, receipts, True, shown=None, facts={'floor': {'steps': {}}})
    witnesses = projection_fields(system, captured)['assembly_witnesses']
    assert [row['carrier_sha256'] for row in witnesses] == [digest(block['text']) for block in system]
    groups = {group['family']: group for row in witnesses for group in row['groups']}
    assert {'system', 'bible', 'body_map', 'development', 'recent_tools', 'story'} <= groups.keys()
    shortened = groups['design_bible']
    assert shortened['form'] == 'shorter' and shortened['reason'] == 'physical_window' and 'retained_source' not in shortened
    text = system[shortened.get('block', -1)]['text'] if 'block' in shortened else system[-1]['text']
    assert text[shortened['start']:shortened['start'] + shortened['chars']] == addressed['design_bible']

    books = booked(core, tmp_path)
    governance = _governance_blocks(None, books, mode='low')
    body_map = next(part for part in governance[0] if getattr(part, 'section_id', '') == 'body_map')
    sources = [source.source_path for book in books.reference_books for source in (book.entrypoint, *book.chapters)]
    assert len(sources) == 4 and any(path.startswith('docs/development/') for path in sources)
    for stepped in (False, True):
        receipts, addressed = [], {}
        if stepped:
            assert address_section(body_map, receipts, addressed, root='', task_id='') > 0
        system, captured = capture_system_projection(books, governance, 'Story', 'Room', 'low', addressed, receipts,
                                                      True, shown=None, facts={'floor': {'steps': {}}})
        groups = {group['family']: group for row in projection_fields(system, captured)['assembly_witnesses']
                  for group in row['groups']}
        assert groups['body_map']['form'] == ('map_parts' if stepped else 'body_map')
        assert [source['path'] for source in groups['body_map']['sources']] == sources
        assert groups['development']['form'] == 'whole_book'
        assert [source['path'] for source in groups['development']['sources']] == sources[2:]
        assert not {'architecture', 'architecture_map', 'development_map'} & groups.keys()


def test_a_cold_restore_keeping_low_sends_the_witness_of_its_low_view(tmp_path, monkeypatch):
    """A restored task that ran in Low rebinds this process's fresh Max build to Low (``owner_wait.
    rebind_restored_route``). Where Low already fits, its view is kept, not rendered again; the witness taken when its
    bytes were rendered names each of its blocks, so the send locates all of them with Low's own book forms."""
    import json

    from ouroboros.context_assembly_trace import verified_layout
    from tests._context_fit_fixtures import _built, _rebind

    _core, plan = _built(tmp_path / 'w', monkeypatch)
    fresh = plan(1_000_000, preferred='max', tool_schemas=[])
    messages = fresh.messages_for('max')
    rebound, mode, _event = _rebind(monkeypatch, tmp_path / 'restore', fresh, messages, window=1_000_000, start_mode='low')
    low = rebound.projection('low')
    assert fresh.initial_mode == 'max' and mode == 'low'
    assert low.system_content_json == fresh.projection('low').system_content_json  # kept: no walk, no new render
    blocks = json.loads(low.system_content_json)
    assert [row['carrier_sha256'] for row in low.assembly_witnesses] == [digest(block['text']) for block in blocks]
    layout = verified_layout({'messages': messages}, low.assembly_witnesses)
    assert [block['status'] for block in layout] == ['located'] * len(blocks)
    def forms(rows):
        return {(group['family'], group['form']) for row in rows for group in row['groups']}

    # One resident Body Map in both frames, whole here (the window takes nothing from either): no book's whole text
    # or chapter map is witnessed in either, and the Map names every source of both books it was rendered from.
    max_forms, low_forms = forms(fresh.projection('max').assembly_witnesses), forms(layout)
    assert ('body_map', 'body_map') in max_forms and ('body_map', 'body_map') in low_forms
    assert not {family for family, _form in max_forms | low_forms} & {'architecture', 'development'}
    [body] = [group for row in layout for group in row['groups'] if group['family'] == 'body_map']
    assert [source['path'] for source in body['sources']] == [
        source.source_path for book in _core.reference_books for source in (book.entrypoint, *book.chapters)]


def test_late_contributions_bind_exact_prepared_forms_without_storing_body(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from ouroboros.context_assembly_trace import bind_contribution_input, note_contribution, verified_contributions
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.model_send_seal import persist_physical_candidate
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, make_tool_result_record

    owner = {'role': 'user', HOST_CONTEXT_KIND_KEY: 'owner_words', 'content': 'PRIVATE owner input'}
    peer = {'role': 'user', 'content': 'PRIVATE peer text'}
    prior_media = {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,PRIVATE'}}]}
    from ouroboros.vision_routing import _rewrite

    slot = SimpleNamespace()
    monkeypatch.setattr('ouroboros.model_wait.current_model_wait', lambda: SimpleNamespace(tool_context=slot))
    projected_media, = _rewrite([prior_media], lambda _image: ('PRIVATE image replacement', 'images_off'))
    assert projected_media['content'] == [{'type': 'text', 'text': 'PRIVATE image replacement'}]
    result = {'role': 'tool', 'tool_call_id': 'call_1', 'content': 'PRIVATE result'}
    result[TOOL_RESULT_RECORD_KEY] = make_tool_result_record({'tool_call_id': 'call_1', 'invocation_id': 'PRIVATE-id'},
                                                            result['content'], source_ref={'path': 'PRIVATE'})
    tools = [{'type': 'function', 'function': {'name': 'inspect', 'parameters': {'type': 'object'}}}]
    projected = {'messages': [owner, peer, projected_media, result], 'tools': tools}
    note_contribution(slot, owner, 'owner_input', form='direct_input')
    note_contribution(slot, peer, 'place_arrival', source='PRIVATE place ID', form='containing_row')
    note_contribution(slot, result, 'result_selection', form='partial_retained')
    fit = PhysicalAttemptContext('owner_low', 'low', 'cold_estimate', '', '', None, None, False, False)
    fit = bind_contribution_input(fit, projected, [owner, peer, prior_media, result], slot)
    wire = {'messages': project_wire_messages(projected['messages']), 'tools': tools}
    same = verified_contributions(wire, fit.contribution_input)
    by_family = {row['family']: row for row in same['entries']}
    assert by_family['owner_input']['path'] == '$.messages[0]'
    assert by_family['place_arrival']['path'] == '$.messages[1]'
    assert by_family['attachment_image']['form'] == 'images_off'
    assert prior_media['content'][0]['type'] == 'image_url' and '_image_projection_fact' not in json.dumps(wire)
    assert by_family['tool_result']['form'] == 'result_view'
    assert by_family['result_selection']['form'] == 'partial_retained'
    assert by_family['tool_schema']['path'] == '$.tools[0]'
    assert 'PRIVATE' not in json.dumps(same)

    rewritten = {'input': [wire['messages'][0], wire['messages'][0],
                           {'type': 'function_call_output', 'call_id': 'call_1', 'output': result['content']}],
                 'tools': [{'type': 'function', 'name': 'inspect', 'parameters': {'type': 'array'}}]}
    changed = {row['family']: row for row in verified_contributions(rewritten, fit.contribution_input)['entries']}
    for family in ('owner_input', 'place_arrival', 'attachment_image', 'tool_schema'):
        assert changed[family]['status'] == 'position_unverified' and 'path' not in changed[family]
    assert changed['tool_result']['path'] == '$.input[2]'
    tool_part = {'type': 'tool_result', 'tool_use_id': 'call_1', 'content': result['content']}
    native = {'messages': [{'role': 'user', 'content': [tool_part, *[{'type': 'text', 'text': 'pad'} for _ in range(31)], tool_part]}]}
    bounded = verified_contributions(native, fit.contribution_input)
    assert bounded['uninspected_physical_items'] == 1
    assert all('path' not in row for row in bounded['entries'])

    persisted = persist_physical_candidate(tmp_path, task_id='task', attempt_id='attempt', candidate=wire,
                                           candidate_facts={'contribution_input': fit.contribution_input})
    manifest = json.loads(open(persisted['manifest_ref']['path'], encoding='utf-8').read())
    assert manifest['late_contributions'] == same and 'contribution_input' not in manifest
    assert 'PRIVATE' not in json.dumps(manifest['late_contributions'])
    assert '_host_context_kind' not in json.dumps(wire)

    # An equal but detached text block was not witnessed by the producer.
    detached = {'messages': [{**projected_media, 'content': [dict(projected_media['content'][0])]}]}
    detached_fit = bind_contribution_input(fit, detached, [prior_media], slot)
    assert not verified_contributions(detached, detached_fit.contribution_input)['entries']



def test_attachment_limit_records_its_decisions_and_the_trace_changes_no_input(tmp_path, monkeypatch):
    from ouroboros.context import build_user_content
    from ouroboros.artifacts import task_artifact_dir_path

    monkeypatch.setattr('ouroboros.context_budget.MAX_LIVE_IMAGE_BLOCKS', 1)
    location = task_artifact_dir_path(tmp_path, 'report-task', create=True)
    png = __import__('base64').b64decode(
        'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a1V8AAAAASUVORK5CYII=')
    (location / 'valid.png').write_bytes(png)
    (location / 'untouched.png').write_bytes(png)
    task = {'text': 'Test attachment', 'drive_root': tmp_path, 'id': 'report-task', 'attachment_images': [
        {'is_image': False, 'relpath': 'note.txt'},
        {'is_image': True, 'relpath': 'absent.png'},
        {'is_image': True, 'relpath': 'valid.png'},
        {'is_image': True, 'relpath': 'untouched.png'},
    ]}
    facts = {}
    shown = build_user_content(task, attachment_facts=facts)
    assert shown == build_user_content(task) and '[image not in view, a message shows at most 1 attached pictures: untouched.png' in shown[-1]['text']
    assert [entry['decision'] for entry in facts['attachment_items']] == [
        'not_selected_as_image', 'unreadable_source', 'prepared_pixels', 'image_count_limit']
    assert facts['manifest_pixels'] == 1


def test_a_failed_same_model_trial_leaves_the_restored_send_its_mail_source():
    """A configured route with Main's model on another account sends a deep copy of the acting frame
    (``loop_model_call._fallback_rows``) with its notice appended. Its sends read the originals' producer notes through
    bounded pairs, and until the trial settles none retires an original's notes, not even one its longer frame left
    outside its own window: the restored primary send still names the mail's containing row. An answered trial's
    copies take the notes over; a copy that replaces its original at once (an owner's switch) takes them directly."""
    import copy
    from types import SimpleNamespace

    from ouroboros.context_assembly_trace import (bind_contribution_input, carry_contributions, note_contribution,
                                                  settle_copied_contributions, verified_contributions)
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.loop_model_call import _adopt_fallback_route, _fallback_rows
    from ouroboros.primary_route_observation import tell_failed_attempt

    fit = PhysicalAttemptContext('owner_max', 'max', 'cold_estimate', '', '', None, None, False, False)

    def mail_rows(slot, logical):  # the send seam's reading: each task_mail fact and the row it located
        wire = {'messages': project_wire_messages(logical)}
        bound = bind_contribution_input(fit, wire, logical, slot)
        return [(row.get('path'), row.get('source_id_sha256'), row['form'])
                for row in verified_contributions(wire, bound.contribution_input)['entries'] if row['family'] == 'task_mail']

    def trial(slot, rows):  # a candidate as ``prepare`` makes it: the copy, then its notice
        _plan, copied, _schemas, _mode = _fallback_rows((None, rows, None, 'max', 'model/a'), 'model/a', slot)
        assert copied == rows and not any(new is old for new, old in zip(copied, rows))
        tell_failed_attempt(copied, 'The previous attempt failed.', 'model/a on another account')
        return copied

    slot = SimpleNamespace()
    mail = {'role': 'user', '_host_context_kind': 'owner_words', 'content': '[Message from ancestor task p]\nexact note'}
    rows = [{'role': 'system', 'content': 'view'}, {'role': 'user', 'content': 'go'}, mail]
    note_contribution(slot, mail, 'task_mail', source='mail-1', form='containing_row')
    located = [('$.messages[2]', digest('mail-1'), 'containing_row')]
    failed = trial(slot, rows)
    assert mail_rows(slot, failed) == mail_rows(slot, failed) == located  # each send of the trial names its copy's source
    settle_copied_contributions(slot)  # ``restore_acting_view``: the failed trial's copies go
    assert mail_rows(slot, rows) == located and not slot._context_copies

    edge_slot, edge = SimpleNamespace(), [{'role': 'user', 'content': f'row {i}'} for i in range(256)]
    note_contribution(edge_slot, edge[0], 'task_mail', source='mail-edge', form='containing_row')
    longer = trial(edge_slot, edge)  # its notice leaves the copied mail row outside the trial's 256 rows
    assert mail_rows(edge_slot, longer) == mail_rows(edge_slot, longer) == []
    settle_copied_contributions(edge_slot)
    assert mail_rows(edge_slot, edge) == [('$.messages[0]', digest('mail-edge'), 'containing_row')]

    answered = trial(slot, rows)
    acting = SimpleNamespace(active_model='model/a', active_use_local=False)
    candidate = SimpleNamespace(active_model='model/a', active_use_local=False, messages=answered, tool_schemas=[],
                                context_fit_plan=None, tools=SimpleNamespace(_ctx=slot))
    _adopt_fallback_route(acting, candidate, rows, None, 'max')
    assert rows[2] is answered[2] and mail_rows(slot, rows) == located  # the answered copy carries them now
    assert id(mail) not in slot._context_contributions and not slot._context_copies  # the replaced original is released

    switched = copy.deepcopy(rows)
    carry_contributions(slot, rows, switched, adopt=True)
    assert mail_rows(slot, switched) == located and not slot._context_copies

    many = [{'role': 'user', 'content': f'row {i}'} for i in range(300)]
    for row in many:
        note_contribution(slot, row, 'task_mail', source=row['content'])
    carry_contributions(slot, many, copy.deepcopy(many))
    assert len(slot._context_copies) == 256  # bounded like the notes it reads


def test_merged_row_discloses_dropped_contribution_notes():
    from types import SimpleNamespace

    from ouroboros.context_assembly_trace import (bind_contribution_input, move_contributions,
                                                  note_contribution, verified_contributions)

    slot = SimpleNamespace()
    row = {'role': 'user', 'content': 'initial'}
    for i in range(33):
        note_contribution(slot, row, 'task_mail', source=str(i))
    merged = {'role': 'user', 'content': 'initial and later'}
    move_contributions(slot, row, merged)
    note_contribution(slot, merged, 'task_mail', source='later')
    wire = {'messages': [merged]}
    fit = PhysicalAttemptContext('owner_low', 'low', 'cold_estimate', '', '', None, None, False, False)
    bound = bind_contribution_input(fit, wire, [merged], slot)
    facts = verified_contributions(wire, bound.contribution_input)
    assert facts['row_notes_omitted'] == 2
    assert len(facts['entries']) == 32
    assert all(row['path'] == '$.messages[0]' for row in facts['entries'])


def test_start_selection_carries_schema_origins_outside_copied_wire_dicts():
    from types import SimpleNamespace

    from ouroboros.context_assembly_trace import bind_contribution_input, note_schema_origin, verified_contributions
    from ouroboros.tool_policy import initial_tool_schemas

    slot = SimpleNamespace()
    names = ('ext_like_builtin', 'notification', 'mcp_reader', 'mcp_unloaded', 'unsourced')
    canonical = [{'type': 'function', 'function': {'name': name}} for name in names]

    def schemas():
        for definition, origin in zip(canonical, ('builtin', 'extension', 'mcp', 'mcp')):
            note_schema_origin(slot, definition, origin)
        return canonical

    registry = SimpleNamespace(_ctx=slot, schemas=schemas, on_demand_schema_names=lambda: {'mcp_unloaded'})
    selected = initial_tool_schemas(registry)
    expected = [*canonical[:3], canonical[4]]
    assert selected == expected
    assert all(new is not old for new, old in zip(selected, expected))
    fit = PhysicalAttemptContext('owner_max', 'max', 'cold_estimate', '', '', None, None, False, False)
    request = {'messages': [], 'tools': selected}
    bound = bind_contribution_input(fit, request, [], slot)
    entries = verified_contributions(request, bound.contribution_input)['entries']
    assert [item['path'] for item in entries] == [f'$.tools[{i}]' for i in range(4)]
    assert [item.get('origin') for item in entries] == ['builtin', 'extension', 'mcp', None]
    # Equal bytes from an old serialized or unaffiliated list do not prove its origin.
    detached = {'messages': [], 'tools': [dict(selected[0])]}
    again = bind_contribution_input(fit, detached, [], slot)
    assert 'origin' not in verified_contributions(detached, again.contribution_input)['entries'][0]


def test_oversize_physical_position_scan_counts_every_unread_item():
    from ouroboros.context_assembly_trace import bind_contribution_input, verified_contributions

    fit = PhysicalAttemptContext('owner_low', 'low', 'cold_estimate', '', '', None, None, False, False)
    row = {'role': 'user', 'content': 'synthetic'}
    logical = [row]
    fit = bind_contribution_input(fit, {'messages': logical}, logical)
    for count, omitted in ((264, 0), (265, 265)):
        facts = verified_contributions({'messages': [row] * count}, fit.contribution_input)
        assert facts['uninspected_physical_items'] == omitted


def test_conversation_observer_uses_same_description_for_every_group_key():
    from types import SimpleNamespace

    keys = ('telegram:one', 'slack:two', 'github:three', 'project:four')
    witness = RoomWitness(SimpleNamespace(conversations=[{'key': k, 'rooms': [{'room_id': '42'}]} for k in keys]))
    pieces = [witness.piece_fact(('conversations', 'group', k, '', (), (), 0)) for k in keys]
    assert all(piece == pieces[0] and 'provider' not in piece for piece in pieces)
    assert pieces[0]['family'] == 'other_conversation' and pieces[0]['room_count'] == 1


def test_failing_room_observation_does_not_replace_rendered_text():
    from types import SimpleNamespace

    witness = RoomWitness(SimpleNamespace())
    lines = ['synthetic']
    assert witness.part(lines, None, [{}]) is lines  # malformed optional kind deliberately raises
    assert witness.observe(('late_reviews',), 'reviews') == 'reviews'
    assert witness.pieces[0]['start'] == 0
    assert witness.observe(('room',), 'first') == 'first'  # malformed optional key deliberately raises
    assert witness.observe(('marks',), 'later') == 'later'
    assert not witness.pieces  # no unwitnessed span is promoted to a memory fit note

    core = ContextCore(base_prompt='Guide', bible_md='Constitution', body_map='', development_md='',
                       semi_stable_text='', dynamic_text='', user_content_json='null')
    governance = _governance_blocks(None, core, mode='max')
    room = 'reviews\n\nfirst\n\nlater'
    observed = []

    def trace(live):
        observed.extend(layout_witnesses(core, governance, {}, (), live, story_whole=True, room_pieces=witness.pieces))

    assert _system_blocks(core, governance, '', room, 'max', trace=trace) == _system_blocks(core, governance, '', room, 'max')
    assert observed[-1]['groups'] == [{'family': 'room', 'form': 'rendered', 'start': 0, 'chars': len(room)}]


def test_a_book_map_step_keeps_old_witnesses_off_the_changed_blocks():
    """A map step (``memory_floor.step_book_map``'s yield, taken through ``address_section``) changes a selected
    block's text. The stepped projection carries the witnesses of the bytes the producer actually rendered; the
    sealed request viewer re-checks them, so the changed block's old witness names no position in the stepped
    request while every block whose bytes survived stays located."""
    from ouroboros.context_assembly_trace import verified_layout
    from ouroboros.section_floor import address_section

    design = HostSection('design_bible', '## Design bible\n\n' + 'Airy rule. ' * 400,
                          operative_view='## Design bible\n\nAiry.')
    core = ContextCore(base_prompt='Guide', bible_md='Constitution', body_map='Map text', development_md='Handbook',
                       semi_stable_text='', dynamic_text='', user_content_json='null', dynamic_sections=(HostSection('recent_tools', 'Tools ran'), design))
    governance = _governance_blocks(None, core, mode='low')
    system, captured = capture_system_projection(core, governance, 'Story', 'Room', 'low', {}, (), True,
                                                  shown=None, facts={'floor': {'steps': {}}})
    witnesses = projection_fields(system, captured)['assembly_witnesses']
    receipts, addressed = [], {}
    assert address_section(design, receipts, addressed, root='', task_id='') > 0  # the step's own change
    stepped, _ = capture_system_projection(core, governance, 'Story', 'Room', 'low', addressed, receipts, True,
                                            shown=None, facts={'floor': {'steps': {}}})
    assert stepped[-1]['text'] != system[-1]['text']  # the yield changed the selected head block only
    changed = [i for i in range(len(system)) if stepped[i]['text'] != system[i]['text']]
    assert changed == [len(system) - 1]
    carried = verified_layout({'messages': [{'role': 'system', 'content': stepped}]}, witnesses)
    by_block = {block['block']: block['status'] for block in carried}
    assert by_block[len(system) - 1] == 'position_unverified'  # the old witness names no position in the new text
    assert all(by_block[i] == 'located' for i in range(len(system) - 1))
    fresh = projection_fields(stepped, _)['assembly_witnesses']
    assert [row['carrier_sha256'] for row in fresh] == [digest(block['text']) for block in stepped]


def test_quiz_answer_attachment_observation_avoids_ambient_mail_source(tmp_path, monkeypatch):
    """An ordinary live Reply quiz answer stays a typed owner-words row (``protected_input``, never the
    ``secret_request_outcome`` form) and records genuine attachment_manifest observations on it, without
    forging an owner_input fact, borrowing an earlier mail row's ambient last_owner_delivery source
    address, or logging file bytes."""
    import base64
    import json
    import queue
    from types import SimpleNamespace

    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.context_assembly_trace import bind_contribution_input, verified_contributions
    from ouroboros.llm_messages import project_wire_messages
    from ouroboros.loop_round_limits import _drain_incoming_messages
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER, write_owner_message
    from ouroboros.owner_relay import owner_row_address, owner_row_source
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from supervisor.message_ingress import log_chat

    root = tmp_path / 'quiz-trace'
    monkeypatch.setenv('OUROBOROS_DATA_DIR', str(root))
    task_id = 'quiz-trace-task'
    png = base64.b64decode(
        'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+a1V8AAAAASUVORK5CYII=')
    img_path = tmp_path / 'answer.png'
    img_path.write_bytes(png)
    doc_path = tmp_path / 'secret-note.txt'
    doc_path.write_text('PRIVATE_FILE_BYTES_NEVER_LOGGED', encoding='utf-8')
    staged = stage_task_attachments(root, task_id, [
        {'path': str(img_path), 'label': 'answer.png'},
        {'path': str(doc_path), 'label': 'secret-note.txt'},
    ])

    mail_row = log_chat('in', 1, 1, 'Ordinary mail first', ts='2026-11-25T00:00:00Z',
                        source='web', client_message_id='mail-1', drive_root=root, require_write=True)
    mail_addr = owner_row_address(mail_row)

    incoming = queue.Queue()
    incoming.put({
        'msg_id': 'direct-mail-1', 'client_message_id': 'mail-1', 'text': 'Ordinary mail first',
        'ts': mail_row['ts'], 'origin_message_ref': owner_row_source(mail_row)[0],
    })
    write_owner_message(
        root, '[Owner quiz answer] See attached reply', task_id, msg_id='quiz-reply-1', kind=KIND_QUIZ_ANSWER,
        quiz_delivery={'task_id': task_id, 'quiz_id': 'q-reply', 'canonical_root': str(root), 'answer_snapshot': {
            'quiz_id': 'q-reply', 'question': 'Any files?', 'options': ['A'],
            'comment': 'See attached reply', 'attachments': staged}},
        attachment_manifest=staged,
    )

    ctx = SimpleNamespace(drive_root=root, budget_drive_root=root, task_id=task_id, current_chat_id=1)
    messages = []
    _drain_incoming_messages(messages, incoming, root, task_id, None, set(), owner_ctx=ctx)
    assert len(messages) == 3  # ordinary mail, ordinary file-reply quiz answer, owner_quote_handles
    assert isinstance(messages[1]['content'], list)

    # The producer binds the trace to the rows as it typed them; ``project_wire_messages`` is only the
    # physical candidate, whose host stamps are stripped before the provider sees them. Binding to that
    # copy would lose the typed row family, so the two roles stay separate here as in the send path.
    wire = {'messages': project_wire_messages(messages)}
    assert '_host_context_kind' not in json.dumps(wire)
    fit = PhysicalAttemptContext('owner_max', 'max', 'cold_estimate', '', '', None, None, False, False)
    bound = bind_contribution_input(fit, {'messages': messages}, messages, ctx)
    entries = verified_contributions(wire, bound.contribution_input)['entries']
    assert 'PRIVATE_FILE_BYTES_NEVER_LOGGED' not in json.dumps(entries)

    by_path = {}
    for entry in entries:
        by_path.setdefault(entry.get('path'), []).append(entry)
    assert any(item['family'] == 'owner_input' and item.get('row_address') == mail_addr for item in by_path['$.messages[0]'])

    reply_notes = {item['family']: item for item in by_path['$.messages[1]']}
    assert 'owner_input' not in reply_notes
    assert reply_notes['protected_input']['form'] == 'typed_row'
    assert reply_notes['attachment_image']['form'] == 'pixels'
    assert reply_notes['attachment_image']['count'] == 1
    assert reply_notes['attachment_manifest']['manifest_items'] == 2
    assert reply_notes['attachment_manifest']['manifest_path_only'] == 1
    assert reply_notes['attachment_manifest']['manifest_pixels'] == 1
    assert reply_notes['attachment_manifest']['attachment_items'] == [
        {'number': 1, 'decision': 'prepared_pixels'},
        {'number': 2, 'decision': 'not_selected_as_image'},
    ]
    assert 'row_address' not in reply_notes['attachment_manifest']
    assert 'source_id_sha256' not in reply_notes['attachment_manifest']
