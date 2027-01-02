"""Small source witnesses from actual renderers, checked again on the prepared request.

Positions are Unicode text coordinates, not provider tokens or JSON byte offsets.
No text or guessed provider acceptance is stored by this trace.
"""
from __future__ import annotations

from functools import wraps
from hashlib import sha256
import logging
import re

_ROW_ADDRESS = re.compile(r'row:-?\d+@[-0-9T:.+Z]+#[0-9a-f]{12}')
_MAX_GROUPS_PER_BLOCK = 256


def _optional_observation(result_arg=None):
    """Keep optional diagnostics out of the producer's control path."""
    def decorate(observe):
        @wraps(observe)
        def guarded(*args, **kwargs):
            try:
                return observe(*args, **kwargs)
            except Exception:
                logging.getLogger(__name__).debug('Context observation %s unavailable', observe.__name__, exc_info=True)
                return args[result_arg] if result_arg is not None else None
        return guarded
    return decorate


class AttachmentSelection:
    """Bounded decisions recorded at the existing read/prepare loop, not a second file scan."""

    limit = 32

    def __init__(self, facts):
        self.facts = facts
        self.decisions = {}  # attachment_access consumes all positions; only the diagnostic preview is bounded

    def omit_remaining(self, count):
        if self.facts is not None:
            self.facts['attachment_items_omitted'] = self.facts.get('attachment_items_omitted', 0) + count

    def record(self, ordinal, decision):
        if self.facts is None:
            return
        self.decisions[ordinal + 1] = decision
        if ordinal >= self.limit:
            self.omit_remaining(1)
        else:
            self.facts.setdefault('attachment_items', []).append({'number': ordinal + 1, 'decision': decision})


def digest(text: str) -> str:
    return sha256(text.encode('utf-8', errors='surrogatepass')).hexdigest()


class RoomWitness:
    def __init__(self, snapshot):
        self.snapshot = snapshot
        self.end = 0
        self.pieces = []
        self._pieces_complete = True
        self.groups = {group['key']: group for group in getattr(snapshot, 'conversations', ())}
        self.conversation_chars = {}
        self.forms = {}
        self.refs = []

    def selections(self):
        return {**({'rendered_forms': self.forms} if self.forms else {}),
                **({'sample_row_addresses': self.refs} if self.refs else {})}

    @_optional_observation(1)
    def part(self, lines, kind='framing', sources=(), form='whole', room_id=None):
        """Selected render only. Record counted forms and a bounded sample of canonical addresses."""
        if lines and kind != 'framing' and isinstance(sources, (tuple, list)):
            key = kind + ':' + form
            self.forms[key] = self.forms.get(key, 0) + len(sources)
            for source in sources[:max(0, 6 - len(self.refs))]:
                if not isinstance(source, dict):
                    continue
                for field in ('address', 'first', 'last'):
                    value = source.get(field)
                    if len(self.refs) < 6 and isinstance(value, str) and _ROW_ADDRESS.fullmatch(value):
                        self.refs.append(value)
        return lines

    @_optional_observation(2)
    def observe(self, key, text):
        try:
            if text and self._pieces_complete:
                start = self.end + (2 if self.end else 0)
                self.end = start + len(text)
                fact = {**self.piece_fact(key), **self.selections()}
                self.pieces.append({**fact, 'start': start, 'chars': len(text)})
                if key[0] == 'conversations' and key[1] in ('group', 'counted'):
                    self._weigh_conversation(key, text, fact.get('sample_room'))
        except Exception:
            # An unobserved room piece is not a fit note. Fall back to the whole room.
            self.pieces.clear()
            self.conversation_chars.clear()
            self._pieces_complete = False
            raise
        finally:
            self.forms, self.refs = {}, []
        return text

    def _weigh_conversation(self, key, text, sample_room):
        """The selected system pieces, before the trace's sample limit. Never repeat a title or a route."""
        from ouroboros.memory_view import json_chars

        sizes = self.conversation_chars
        kind = 'combined'
        chars = json_chars(text)
        if key[1] == 'group':
            group = self.groups[key[2]]
            kind = ('Places' if group.get('place') else 'Main' if key[2] == 'main' else
                    'Projects' if key[2].startswith('project:') else 'other')
            # A notice alone can identify a Place without naming its connector and conversation.
            if kind == 'other' and any(room.get('facts', {}).get('place') for room in group['rooms']):
                kind = 'Places'
            if kind == 'Places' and chars > sizes.get('largest', 0):
                sizes.update(largest=chars, sample_room=sample_room)
        sizes[kind] = sizes.get(kind, 0) + chars

    def piece_fact(self, key):
        if key[0] != 'conversations':
            steps = {step: len(ids) for step, ids in key[1] if ids} if key[0] == 'room' else {}
            return {'family': key[0], 'form': 'shorter' if steps else 'rendered', 'choices': steps}
        if key[1] == 'group':
            _, _, group, form, words, owners, events = key
            rooms = self.groups.get(group, {}).get('rooms', ())
            room = str(rooms[0].get('room_id', '')) if rooms else ''
            return {'family': 'other_conversation', 'form': 'summary' if form else 'rendered',
                    'room_count': len(rooms), **({'sample_room': room} if re.fullmatch(r'\d{1,16}', room) else {}),
                    'choices': {'group_form': form, 'words_reduced': len(words),
                                'owner_words_reduced': len(owners), 'events_counted': events}}
        if key[1] == 'counted':
            return {'family': 'other_conversations', 'form': 'count',
                    'choices': {'conversations_counted': len(key[2]), 'owner_words_reduced': len(key[3]),
                                'unread_counted': key[4]}}
        return {'family': 'other_conversations', 'form': 'framing'}


def source_rows(block, index, groups, *, changing=False, role=None):
    """Address groups from the renderer's actual strings; no reread or body in the receipt.

    The carrier digest binds its placement. Child spans refer to the same text,
    not a reconstruction from the current memory or a redacted JSON document.
    ``role``: the block's role as its assembler made it (``llm_messages.BLOCK_ROLE_KEY``).
    """
    if not block or not groups:
        return None
    return {'source_kind': 'system_block', 'block': index, 'carrier_chars': len(block),
            'carrier_sha256': digest(block), 'groups': groups[:_MAX_GROUPS_PER_BLOCK], 'changing': changing,
            'role': role, 'groups_omitted': max(0, len(groups) - _MAX_GROUPS_PER_BLOCK)}


def span_groups(parts):
    """Two newlines separate the same nonempty parts the renderer joins."""
    end = 0
    for fact, text in parts:
        if not text:
            continue
        start = end + (2 if end else 0)
        end = start + len(text)
        yield {**fact, 'start': start, 'chars': len(text)}


def section_fact(part, addressed, receipts, books):
    kind = part.section_id
    family = getattr(part, 'report_family', '') or ('held_note' if kind.startswith('held_note:') else kind)
    fact = {'family': family, 'form': 'shorter' if kind in addressed else 'rendered'}
    receipt = receipts.get(kind, {})
    if receipt:
        fact['reason'] = 'mode_or_start_allowance' if receipt.get('start_room') else 'physical_window'
        ref = receipt.get('source_ref')  # None: an actor with no reader retained nothing, so no address is named
        path = ref.get('path') if isinstance(ref, dict) else None
        if family != 'held_note' and isinstance(path, str) and re.fullmatch(r'source_handles/context_checkpoints/host-[a-zA-Z0-9_.-]+\.md', path):
            fact['retained_source'] = {'path': path, 'sha256': ref.get('sha256')}
    # The resident Body Map names every source it was rendered from; the handbook block is the whole book.
    cited = list(books.values()) if family == 'body_map' else [books[family]] if family in books else []
    if cited:
        fact['form'] = ('map_parts' if kind in addressed else 'body_map') if family == 'body_map' else 'whole_book'
        fact['sources'] = [{'path': source.source_path, 'sha256': source.sha256, 'bytes': len(source.raw)}
                           for book in cited for source in (book.entrypoint, *book.chapters)]
    return fact


def layout_witnesses(core, governance, addressed, receipts, live, *, story_whole, room_pieces, story_selection=None,
                     appendix=''):
    """Coordinates of the renderer's already-joined blocks; group names never come from text."""
    common, handbook, shared, story, head, room, dynamic, stable, (changing, changing_origin) = live
    books = {book.book_id: book for book in core.reference_books}
    receipts = {receipt['section_id']: receipt for receipt in receipts}

    def typed(parts):
        return [(section_fact(part, addressed, receipts, books), addressed.get(part.section_id, part.full_text))
                for part in parts]

    def fragment(groups, family, text, parts):
        if not text:
            return
        prior = groups[-1]['start'] + groups[-1]['chars'] if groups else 0
        offset = prior + (2 if prior else 0)
        subgroups = list(span_groups(parts))
        # The ordinary strings are joined even when a captured section is empty. In that
        # unusual case do not claim fine positions using the nonempty join's geometry.
        if subgroups and subgroups[-1]['start'] + subgroups[-1]['chars'] == len(text):
            groups.extend({**row, 'start': row['start'] + offset} for row in subgroups)
        else:
            groups.append({'family': family, 'form': 'rendered', 'start': offset, 'chars': len(text)})

    def handbook_group():
        part = governance[1]
        if hasattr(part, 'section_id'):
            return section_fact(part, addressed, receipts, books)
        return {'family': 'development', 'form': 'rendered'}

    common_groups, shared_groups, changing_groups = [], [], []
    source_parts = governance[0]
    fragment(common_groups, 'governance', common, () if isinstance(source_parts, str) else typed(source_parts))
    fragment(shared_groups, 'stable_context', shared[0], typed(core.semi_stable_sections))
    fragment(shared_groups, 'connections', shared[1], ())
    story_fact = {'family': 'story', 'form': 'whole_view' if story_whole else 'shorter', **(story_selection or {})}
    fragment(shared_groups, 'story', story, [(story_fact, story)])
    fragment(changing_groups, 'knowledge', head, typed(core.dynamic_head_sections))
    if room:
        room_start = len(head) + 2 if head else 0
        if room_pieces and room_pieces[-1]['start'] + room_pieces[-1]['chars'] <= len(room):
            changing_groups.extend({**row, 'start': row['start'] + room_start} for row in room_pieces)
            start = room_pieces[-1]['start'] + room_pieces[-1]['chars']
            if start < len(room):
                changing_groups.append({'family': 'memory_fit_notes', 'form': 'rendered',
                                        'start': room_start + start, 'chars': len(room) - start})
        else:
            fragment(changing_groups, 'room', room, ())
    fragment(changing_groups, 'runtime', dynamic, typed(core.dynamic_sections))
    if appendix:  # the first-contact selector appends these exact bytes to the changing block
        changing_groups.append({'family': 'memory_fit_notes', 'form': 'rendered',
                                'start': len(changing), 'chars': len(appendix)})
        changing += appendix

    from ouroboros.section_floor import stable_roles

    groups = [common_groups, *([list(span_groups([(handbook_group(), handbook[0])]))] if handbook else ()), shared_groups]
    selected = [(block, parts, role, origin)
                 for (block, origin), parts, role in zip(stable, groups, stable_roles(handbook)) if block.strip()]
    return tuple({**row, 'producer_kind': origin}
                 for i, (block, parts, role, origin) in enumerate(
                     [*selected, (changing, changing_groups, 'C', changing_origin)])
                 if (row := source_rows(block, i, parts, changing=i == len(selected), role=role)) is not None)


def _text_block(content, index, path):
    if isinstance(content, str) and index == 0:
        yield path, content
    elif isinstance(content, list) and 0 <= index < len(content):
        item = content[index]
        if isinstance(item, dict) and isinstance(item.get('text'), str):
            yield f'{path}[{index}].text', item['text']


def _span(spans, index, text):
    """Block ``index``'s ``(start, end)`` in ``text``, the one string its sender joined (``spans``: ``[start, end]``,
    then the block's role where it had one), or None where the record names none: a span whose edges are not two whole
    numbers inside ``text`` locates nothing and never wipes the map."""
    span = spans[index] if isinstance(spans, (list, tuple)) and 0 <= index < len(spans) else None
    if (isinstance(span, (list, tuple)) and len(span) in (2, 3) and all(type(edge) is int for edge in span[:2])
            and 0 <= span[0] <= span[1] <= len(text)):
        return span[0], span[1]
    return None


def _in_own_role(row, notice, spans, index):
    """Whether ``row``'s block may lie at range ``index`` of a system string its sender joined: the role that sender
    recorded beside that range (``spans``, ``llm_messages.BLOCK_ROLE_KEY``) is the witness's own, and a notice C moved
    into (``notice``) counts the stable blocks before C's head. So a block of an earlier view is located nowhere whose
    bytes, even identical, another role now holds there; with no recorded role nothing is."""
    span = spans[index] if isinstance(spans, (list, tuple)) and type(index) is int and 0 <= index < len(spans) else None
    if isinstance(notice, dict) and type(notice.get('stable_blocks')) is not int:
        return False
    return isinstance(span, (list, tuple)) and len(span) == 3 and span[2] is not None and span[2] == row.get('role')


def _sent_blocks(content, index, path, parts):
    """System block ``index`` in a list of blocks: at its own index, or only where the send says it put it (``parts``,
    ``wire_layout["system_parts"]``): one block, or its head and its rest, cut with nothing between them."""
    places = (index,) if parts is None else parts[index] if isinstance(parts, (list, tuple)) and index < len(parts) else ()
    places = places if isinstance(places, (list, tuple)) and all(type(place) is int for place in places) else ()
    found = [held for place in places for held in _text_block(content, place, path)]
    if len(found) == len(places) and len(found) in (1, 2):
        (at, text), rest = found[0], None if len(found) == 1 else (*found[1], 0, len(found[1][1]), '')
        yield at, text, 0, len(text), rest


def _layout_carriers(candidate, row, notice=None, spans=None, parts=None):
    """Only route-owned coordinates: a source repeated later in chat is not a witness. Each carrier is
    ``(path, text, start, end, rest)``: ``text[start:end]``, then ``rest`` (``(path, text, start, end, join)``) when a
    block's head and rest were sent apart. ``spans``: each block's ``[start, end]`` and role in a leading system
    message its sender sent as one string (``wire_layout["system_spans"]``), the only place a block of that string is
    looked for, the first block too (an earlier view's first block can hash the whole string), and only in its own
    role. ``parts``: the blocks a send that cuts or moves some put each one in (``_sent_blocks``)."""
    from ouroboros.llm_messages import (
        HOST_CONTEXT_NOTICE_AFTER_TASK, HOST_CONTEXT_NOTICE_BEFORE_TASK, HOST_CONTEXT_NOTICE_IN_SYSTEM)

    index = row['block']
    for key in ('system', 'instructions'):
        yield from _sent_blocks(candidate.get(key), index, f'$.{key}', parts)
    for key in ('messages', 'input'):
        messages = candidate.get(key)
        if not isinstance(messages, list) or not messages or not isinstance(messages[0], dict):
            continue
        role = ('system', 'developer') if key == 'input' else ('system',)
        if messages[0].get('role') in role:
            content = messages[0].get('content')
            if isinstance(content, str) and spans is not None:
                # whole at its own index, in its own role; a C moved into a notice is placed by head and rest below
                if (not (row['changing'] and isinstance(notice, dict)) and _in_own_role(row, notice, spans, index)
                        and (span := _span(spans, index, content)) is not None):
                    yield (f'$.{key}[0].content', content, *span, None)
            else:
                yield from _sent_blocks(content, index, f'$.{key}[0].content', parts)
            yield from _local_carriers(messages, key, row, notice, spans)
        # A recorded layout's blocks lie where it and the notice its fact declares say, never in a later item
        if spans is not None or parts is not None or not index or index >= len(messages):
            continue
        current = messages[index]
        if not all(isinstance(m, dict) and m.get('role') in role for m in messages[:index]):
            continue
        # An item-end send cuts resident memory at its declared head (``llm_messages._item_blocks``): a block lies in
        # its own item, or its head there and its rest in the next one, nothing between them, and C's notice then
        # stands one item later: before or after the task, or as the last leading item itself (Claude Code's split
        # start). Each carrier is still bound by its witness's digest.
        lead = int(isinstance(current, dict) and current.get('role') in role)  # this place is still a leading item
        if lead:
            later = messages[index + 1] if index + 1 < len(messages) else None
            for path, text in _text_block(current.get('content'), 0, f'$.{key}[{index}].content'):
                yield path, text, 0, len(text), None
                for more, rest in _text_block(later.get('content'), 0, f'$.{key}[{index + 1}].content') if (
                        isinstance(later, dict) and later.get('role') in role) else ():
                    if rest:  # an empty item holds no rest: the block is whole in its own
                        yield path, text, 0, len(text), (more, rest, 0, len(rest), '')
        if row['changing']:
            inside = ((index, 'system', HOST_CONTEXT_NOTICE_IN_SYSTEM), (index + 1, 'system', HOST_CONTEXT_NOTICE_IN_SYSTEM))
            for pos, notice_role, prefix in (*(inside if lead else ()), (index + lead, 'user', HOST_CONTEXT_NOTICE_BEFORE_TASK),
                                             (index + lead + 1, 'developer', HOST_CONTEXT_NOTICE_AFTER_TASK)):
                if pos >= len(messages) or not isinstance(notice := messages[pos], dict) or notice.get('role') != notice_role:
                    continue
                marker = '[SYSTEM NOTICE]\n' + prefix + '\n\n'
                for path, text in _text_block(notice.get('content'), 0, f'$.{key}[{pos}].content'):
                    if text.startswith(marker):
                        yield path, text, len(marker), len(text), None


_HEAD_JOIN = '\n\n'  # what joins C's head to its rest (``section_floor._system_blocks``); a local send keeps neither copy


def _local_carriers(messages, key, row, notice, spans=None):
    """C in a local server's send, where its insertion fact ``notice`` (``llm_messages.project_local_system_prefix``)
    put the notice: whole inside that notice, or its head ending the system item's last text (a block, or a lane's
    fold of them) and its rest inside that notice. Where the sender recorded the blocks of the one string it joined
    (``spans``) and how many stable blocks precede C there (the notice's ``stable_blocks``), C's head is the range
    after them, recorded in C's role and ending the string, whatever index an earlier view gave C; only with no range
    after them did C move whole, so only then does the notice hold all of it. Without the fact no item holds a
    notice: one in text is quoted."""
    from ouroboros.llm_messages import local_notice_body

    if isinstance(notice, dict) and 'pieces' in notice:
        yield from _paged_carriers(messages, key, row, notice, spans)
        return
    index = notice.get('message') if isinstance(notice, dict) else None
    opened = messages[index] if type(index) is int and 0 < index < len(messages) else None
    if not row['changing'] or not isinstance(opened, dict) or opened.get('role') != 'user':
        return
    content, stable = messages[0].get('content'), notice.get('stable_blocks')
    joined = isinstance(content, str) and spans is not None
    # In a joined string's send the notice holds C whole only where C left no head: no range after its stable blocks
    whole = not joined or type(stable) is not int or isinstance(spans, (list, tuple)) and stable == len(spans)
    for rest_path, rest in _text_block(opened.get('content'), 0, f'$.{key}[{index}].content'):
        if (bounds := local_notice_body(rest, notice)) is None:
            continue
        start, end = bounds
        if whole and end - start == row['carrier_chars']:
            yield rest_path, rest, start, end, None
        head_chars = row['carrier_chars'] - len(_HEAD_JOIN) - (end - start)
        if joined:
            head = _span(spans, stable, content) if _in_own_role(row, notice, spans, stable) else None
            if head is not None and head[1] == len(content) and 0 < head_chars == head[1] - head[0]:
                yield f'$.{key}[0].content', content, *head, (rest_path, rest, start, end, _HEAD_JOIN)
            continue
        last = len(content) - 1 if isinstance(content, list) else 0
        for path, text in _text_block(content, last, f'$.{key}[0].content'):
            if 0 < head_chars <= len(text):
                yield path, text, len(text) - head_chars, len(text), (rest_path, rest, start, end, _HEAD_JOIN)


def _paged_carriers(messages, key, row, notice, spans):
    """C in a local server's paged send (``local_request_pages``): its head ending the system item's last text, or the
    range after the stable blocks of a joined string, and its rest in the pieces the insertion fact names, each
    checked against its message's frame (``notice_pieces``), never found in text; one newline joins two pieces."""
    from ouroboros.local_request_pages import notice_pieces

    found = notice_pieces(messages, notice) if row['changing'] else None
    if found is None:
        return
    pieces = []
    for index, start, stop in found['pieces']:
        held = next(_text_block(messages[index].get('content'), 0, f'$.{key}[{index}].content'), None)
        if held is None:
            return
        pieces.append((*held, start, stop))
    rest = ('pieces', tuple(pieces))
    head_chars = row['carrier_chars'] - len(_rest_tail(rest))
    content, stable = messages[0].get('content'), notice.get('stable_blocks')
    if isinstance(content, str) and spans is not None:
        head = _span(spans, stable, content) if _in_own_role(row, notice, spans, stable) else None
        if head is not None and head[1] == len(content) and 0 < head_chars == head[1] - head[0]:
            yield f'$.{key}[0].content', content, *head, rest
        return
    last = len(content) - 1 if isinstance(content, list) else 0
    for path, text in _text_block(content, last, f'$.{key}[0].content'):
        if 0 < head_chars <= len(text):
            yield path, text, len(text) - head_chars, len(text), rest


def _rest_tail(rest):
    """What a carrier's ``rest`` adds after its range: one piece after its join, or a paged send's pieces of C after
    the blank line that joins C's head (one newline between them)."""
    if rest is None:
        return ''
    if rest[0] == 'pieces':
        return _HEAD_JOIN + '\n'.join(text[start:end] for _path, text, start, end in rest[1])
    return rest[4] + rest[1][rest[2]:rest[3]]


def _rest_ranges(rest):
    """``(path, start, end)`` of each piece a carrier's ``rest`` reads, in order."""
    if rest is None:
        return ()
    return tuple((path, start, end) for path, _text, start, end in rest[1]) if rest[0] == 'pieces' else (
        (rest[0], rest[2], rest[3]),)


def verified_layout(candidate, witnesses, *, notice=None, spans=None, parts=None):
    """Report every selected logical block, including an ambiguous/changed layout. ``notice``: the send's local
    insertion fact (``llm_messages.project_local_system_prefix``), the one witness of a notice the host put in.
    ``spans``: where a sender that sent the leading system message as one string put each block, and in what role
    (``llm_openai_compatible.project_route_system``); a range without a recorded role locates nothing. ``parts``: the
    sent blocks holding each one, where a send cached by breakpoints cut or moved some
    (``llm_messages._cache_declared_system_context``). A located block
    binds its range of a carrier, so the blocks of that one string each bind their own; no two blocks share a
    character."""
    blocks, bound, measured = [], set(), {}
    for row in witnesses:
        if row.get('source_kind') != 'system_block':
            continue
        matches = set()
        for path, text, start, end, rest in _layout_carriers(candidate, row, notice, spans, parts):
            tail = _rest_tail(rest)
            if end - start + len(tail) != row['carrier_chars']:
                continue
            key = id(text), start, end, _rest_ranges(rest)
            if key not in measured:
                measured[key] = digest(text[start:end] + tail)
            if measured[key] == row['carrier_sha256']:
                matches.add((path, start, end, _rest_ranges(rest)))
        path, start, end, rest = next(iter(matches)) if len(matches) == 1 else (None, 0, 0, ())
        block = {key: row[key] for key in ('block', 'groups', 'groups_omitted')}
        block['chars'] = row['carrier_chars']
        ranges = () if path is None else ((path, start, end), *rest)
        if ranges and not any(p == q and a < f and e < b for p, a, b in ranges for q, e, f in bound):
            bound.update(ranges)
            block.update(status='located', carrier_sha256=row['carrier_sha256'],
                         prepared_text={'path': path, 'start_char': start, 'end_char': end})
            if len(rest) == 1:  # C's rest inside the local notice, or a cut block's second part
                block['continued_text'] = {'path': rest[0][0], 'start_char': rest[0][1], 'end_char': rest[0][2]}
            elif rest:  # C's rest in a paged send's messages, one newline between them
                block['continued_pieces'] = [{'path': p, 'start_char': a, 'end_char': b} for p, a, b in rest]
        else:
            block['status'] = 'position_unverified'
        blocks.append(block)
    return blocks


def located_text(candidate, block):
    """A located block's (``verified_layout``) own text in ``candidate``: its range, then its rest after what joined
    them, checked against its digest; None for a block not located or not read back whole."""
    if not isinstance(block, dict) or block.get('status') != 'located':
        return None
    pieces, paged = [], 'continued_pieces' in block
    for span in (block.get('prepared_text'), *((block['continued_text'],) if 'continued_text' in block else ()),
                 *block.get('continued_pieces', ())):
        value = candidate
        path = span.get('path') if isinstance(span, dict) else None
        if not isinstance(path, str) or not re.fullmatch(r'\$(?:\.\w+|\[\d+\])+', path):
            return None
        for name, index in re.findall(r'\.(\w+)|\[(\d+)\]', path):
            value = value.get(name) if name and isinstance(value, dict) else (
                value[int(index)] if index and isinstance(value, list) and int(index) < len(value) else None)
        if not isinstance(value, str) or not all(type(span.get(edge)) is int for edge in ('start_char', 'end_char')):
            return None
        pieces.append(value[span['start_char']:span['end_char']])
    joins = {0: '', len(_HEAD_JOIN): _HEAD_JOIN} if len(pieces) == 2 else {0: ''}
    join = None if paged else joins.get(block.get('chars', -1) - sum(map(len, pieces)))
    text = (pieces[0] + _HEAD_JOIN + '\n'.join(pieces[1:])) if paged and len(pieces) > 1 else (
        None if join is None else join.join(pieces))
    return text if text is not None and digest(text) == block.get('carrier_sha256') else None


def prepared_inventory(candidate, layout, contributions=(), *, verified_ranges=()):
    """A bounded shallow census of the prepared request, independent of the logical trace.

    Counts exist even when the body is too large to read. No provider-specific names or
    values enter the record. Only a located anchor credits part of a carrier, never the whole row.
    """
    fields = ('messages', 'input', 'system', 'instructions', 'tools', 'functions')
    roles = ('system', 'developer', 'user', 'assistant', 'tool', 'function')
    paths = [block['prepared_text']['path'] for block in layout if block['status'] == 'located']
    paths.extend(block['continued_text']['path'] for block in layout if 'continued_text' in block)
    paths.extend(piece['path'] for block in layout for piece in block.get('continued_pieces', ()))
    paths.extend(row['prepared_text']['path'] for row in verified_ranges if 'prepared_text' in row)
    paths.extend(row['path'] for row in contributions if row.get('status') == 'located')
    result = {'other_fields': sum(key not in fields for key in candidate), 'fields': []}
    for field in fields:
        if field not in candidate:
            continue
        value = candidate[field]
        items = value if isinstance(value, list) else [value]
        typed = {}
        if field in ('messages', 'input'):
            for item in items[:512]:
                role = item.get('role') if isinstance(item, dict) else None
                kind = role if role in roles else 'other'
                typed[kind] = typed.get(kind, 0) + 1
        prefix = '$.' + field
        anchored = set()
        for path in paths:
            if path == prefix or path.startswith(prefix + '['):
                anchored.add(path[len(prefix):].partition(']')[0])
        result['fields'].append({'field': field, 'items': len(items), 'items_with_origin': len(anchored),
                                 **({'roles': typed, 'uninspected_roles': max(0, len(items) - 512)} if typed else {})})
    return result


# Keep the disclosure bounded even on a very long working transcript. The inventory
# still counts the request itself. A bounded search cannot certify unique positions.
_CONTRIBUTION_ROWS = 256
_CONTRIBUTION_PARTS = 32


@_optional_observation(0)
def bind_contribution_input(context, kwargs, canonical, slot=None):
    from dataclasses import replace

    from ouroboros.media_wire import request_parts
    from ouroboros.vision_routing import _is_image

    # References to this call's existing rows; no copy of the request body. Not a
    # dataclass field, and never in the logical rows or provider payload.
    rows = kwargs.get('messages') or ()
    tail = tuple(rows[-_CONTRIBUTION_ROWS:])
    original = tail if canonical is rows else (
        tuple(canonical[-_CONTRIBUTION_ROWS:]) if canonical is not None and len(canonical) == len(rows) else ())
    observations = getattr(slot, '_context_contributions', {})
    noted, live = _noted_rows(slot, original or tail, observations)
    for retired in observations.keys() - live:
        del observations[retired]
    notes = tuple(observations.get(id(row), (None, (), 0))[1:] for row in noted)
    tools = tuple(kwargs.get('tools') or ())
    schema_notes = getattr(slot, '_context_schema_origins', {})
    origins = tuple(schema_notes.get(id(schema), (None, None))[1] for schema in tools[:_CONTRIBUTION_ROWS])
    projected = getattr(slot, '_context_image_projections', {})
    image_forms = tuple(_image_forms(row, projected) for row in tail)
    from ouroboros.chronicle_lead import lead_fact_rows  # anywhere in the request, not the tail alone: the seal reads them back
    pictures = tuple(part for part in request_parts(rows) if _is_image(part))
    # One accepted attempt can match its resized pixels to this projection only. Keep every occurrence, even
    # outside the tail or without a staged path: equal pixels elsewhere can make the source ambiguous.
    converted_input = pictures if any(part.get('_original_image_url') and part.get('_attachment_image')
                                      for part in pictures) else ()
    return replace(context, contribution_input=(tail, tools, len(rows), notes, origins, image_forms,
                                                lead_fact_rows(rows), converted_input))


def converted_image_input(physical_context):
    """Private parts of the answering attempt's prepared copy; an unbound or original-only copy adds no evidence."""
    captured = getattr(physical_context, 'contribution_input', None)
    return captured[7] if captured and len(captured) > 7 else ()


def _noted_rows(slot, bound, observations):
    """Each bound row, or the original a pending trial's copy reads (``carry_contributions``), and the rows whose
    notes stay: those read, and every original of a pending trial wherever the trial's own window ends, so the frame
    a failed trial restores keeps its notes. Only ``settle_copied_contributions`` ends a trial."""
    pairs = getattr(slot, '_context_copies', None) or {}
    noted = tuple(row if id(row) in observations else pairs.get(id(row), (None, row))[1] for row in bound)
    return noted, {id(row) for row in noted} | {id(original) for _copy, original in pairs.values()}


def _image_forms(row, projected):
    if not projected or not isinstance(row, dict) or not isinstance(content := row.get('content'), list):
        return {}
    return {i: held[1] for i, part in enumerate(content[:_CONTRIBUTION_PARTS])
            if (held := projected.get(id(part))) is not None}


@_optional_observation()
def note_image_projection(block, form):
    """Witness the actual send-copy part, never stamp the message or reattribute a copy."""
    from ouroboros.model_wait import current_model_wait

    slot = getattr(current_model_wait(), 'tool_context', None)
    if slot is None:
        return
    notes = getattr(slot, '_context_image_projections', None)
    if notes is None:
        notes = slot._context_image_projections = {}
    notes[id(block)] = (block, form)  # retain identity until eviction, not just its reusable Python id
    if len(notes) > _CONTRIBUTION_ROWS:
        del notes[next(iter(notes))]


@_optional_observation()
def note_contribution(slot, row, family, *, source='', form='typed_row', observation=None):
    """A producer marks the selected occurrence off transcript, including a containing merged row.

    Only the copy owner links a copy to its notes (``carry_contributions``); recovery does not preserve
    object identity. A missing note is not proof there was no source. Producer IDs remain private;
    persist their hashes only.
    """
    if slot is None:
        return
    notes = getattr(slot, '_context_contributions', None)
    if notes is None:
        notes = slot._context_contributions = {}
    _, prior, omitted = notes.get(id(row), (None, (), 0))
    fact = {'family': family, 'form': form}
    if isinstance(source, str) and _ROW_ADDRESS.fullmatch(source):
        fact['row_address'] = source
    elif isinstance(source, str) and source:
        fact['source_id_sha256'] = digest(source)
    if observation:
        for key in ('listed', 'omitted', 'deferred_to_mail', 'history_gaps',
                    'manifest_items', 'manifest_path_only', 'manifest_pixels', 'attachment_items_omitted'):
            value = observation.get(key)
            if type(value) is int and value >= 0:
                fact[key] = value
        for key in ('mailbox_read', 'manifest_unavailable'):
            if type(value := observation.get(key)) is bool:
                fact[key] = value
        if items := observation.get('attachment_items'):
            fact['attachment_items'] = items[:AttachmentSelection.limit]
        if isinstance(ref := observation.get('presence_reentry_sha256'), str) and re.fullmatch('[0-9a-f]{64}', ref):
            fact['presence_reentry_sha256'] = ref
    notes[id(row)] = (row, (*prior[-(_CONTRIBUTION_PARTS - 1):], fact),
                      omitted + int(len(prior) == _CONTRIBUTION_PARTS))
    if len(notes) > _CONTRIBUTION_ROWS:
        del notes[next(iter(notes))]


@_optional_observation(1)
def note_schema_origin(slot, schema, origin):
    """The registry records its materialized objects, not name or prefix guesses."""
    notes = getattr(slot, '_context_schema_origins', None)
    if notes is None:
        notes = slot._context_schema_origins = {}
    notes[id(schema)] = (schema, origin)
    if len(notes) > 2 * _CONTRIBUTION_ROWS:
        del notes[next(iter(notes))]
    return schema


@_optional_observation()
def carry_schema_origins(slot, originals, copies):
    """The selection owner knows which schema was copied; none is reattributed by name or bytes."""
    notes = getattr(slot, '_context_schema_origins', {})
    observed = [(copy, notes[id(original)][1]) for original, copy in zip(originals, copies) if id(original) in notes]
    for copy, origin in observed:
        note_schema_origin(slot, copy, origin)


@_optional_observation()
def move_contributions(slot, before, after):
    """The append owner just replaced an unsent row with its merged successor."""
    notes = getattr(slot, '_context_contributions', None)
    if notes and (held := notes.pop(id(before), None)) is not None:
        notes[id(after)] = (after, *held[1:])


@_optional_observation()
def carry_contributions(slot, originals, copies, *, adopt=False):
    """The copy owner links each copied row to the notes of the row it copies, by position, never by bytes.

    A route trial's copy reads them through a bounded pair until the trial settles, and its original keeps them
    for the frame a failed trial restores; copies that replace their originals now (``adopt``) take them over.
    Lists of different length link nothing."""
    notes = getattr(slot, '_context_contributions', None)
    if not notes or len(originals) != len(copies):
        return
    pairs = getattr(slot, '_context_copies', None)
    if pairs is None:
        pairs = slot._context_copies = {}
    for original, twin in zip(originals[-_CONTRIBUTION_ROWS:], copies[-_CONTRIBUTION_ROWS:]):
        source = original if id(original) in notes else pairs.get(id(original), (None, None))[1]
        if twin is original or source is None or id(source) not in notes:
            continue
        if adopt:
            move_contributions(slot, source, twin)
            continue
        pairs[id(twin)] = (twin, source)  # references until the pair retires; no body is copied
        if len(pairs) > _CONTRIBUTION_ROWS:
            del pairs[next(iter(pairs))]


@_optional_observation()
def settle_copied_contributions(slot, adopted=()):
    """A route trial ends: copies it leaves as the transcript take their originals' notes, as a merged row does;
    every other pair goes, so the restored frame's next send retires its notes by its own window again."""
    pairs = getattr(slot, '_context_copies', None)
    for row in adopted if pairs else ():
        if (pair := pairs.pop(id(row), None)) is not None:
            move_contributions(slot, pair[1], row)
    if pairs:
        pairs.clear()


def _media(row):
    content = row.get('content')
    if not isinstance(content, list):
        return {}
    return {i: 'pixels' if part.get('type') in ('image', 'image_url', 'input_image') else 'evicted'
            for i, part in enumerate(content[:_CONTRIBUTION_PARTS]) if isinstance(part, dict)
            and (part.get('type') in ('image', 'image_url', 'input_image') or part.get('_evicted_image') is True)}


def _carry(row):
    """Only typed carriers with an exact comparable cell; no parsing of notice, caption or call text."""
    role, content = row.get('role'), row.get('content')
    if role == 'tool' or row.get('type') in {'function_call_output', 'custom_tool_call_output', 'tool_result'}:
        from ouroboros.tool_result_record import logical_tool_result_text

        identity = row.get('tool_call_id', row.get('call_id', row.get('tool_use_id')))
        value = logical_tool_result_text(row.get('output', content))
        return ('tool', identity, value) if isinstance(identity, str) and isinstance(value, str) else None
    if role not in {'user', 'assistant'}:
        return None
    if isinstance(content, str):
        content = ({'type': 'text', 'text': content},)
    if not isinstance(content, (list, tuple)) or not content or len(content) > _CONTRIBUTION_PARTS:
        return None
    parts = []
    for part in content:
        if not isinstance(part, dict):
            return None
        kind = part.get('type')
        if kind in {'text', 'input_text', 'output_text'} and isinstance(part.get('text'), str):
            parts.append(('text', part['text']))
        elif kind in {'image_url', 'input_image'}:
            url = part.get('image_url')
            if isinstance(url, dict):
                url = url.get('url')
            if not isinstance(url, str):
                return None
            parts.append(('image', url))
        else:
            return None
    return (role, *parts)


def _opening_text(row):
    """The text an item opens with: its string, or its first part's text when that part is text."""
    content = row.get('content')
    first = content[0] if isinstance(content, list) and content and isinstance(content[0], dict) else None
    return content if isinstance(content, str) else first.get('text') if first and first.get('type') == 'text' else None


def _holds_local_notice(row, notice):
    """Whether the user item ``row`` opens with the local notice its insertion fact ``notice`` describes."""
    from ouroboros.llm_messages import local_notice_body

    return row.get('role') == 'user' and local_notice_body(_opening_text(row), notice) is not None


def _after_local_notice(row, notice):
    """The user item the host opened with a local notice (``notice``, its insertion fact), as the task's own content
    after the notice and its blank line: the row a producer noted. The fact says how the notice entered: leading the
    first text part, which keeps the rest of its text, even none (``"lead"``), or as a part of its own, dropped
    (``"own"``; a lane that folded or split the item leaves no such row). None for a notice of its own."""
    content, part = row.get('content'), notice.get('part')
    if part not in {'lead', 'own'} or not _holds_local_notice(row, notice):
        return None
    after = _opening_text(row)[notice['chars']:]
    if not after.startswith('\n\n') or isinstance(content, str) and part != 'lead':
        return None
    if isinstance(content, str):
        return {**row, 'content': after[2:]}
    return {**row, 'content': [*([{**content[0], 'text': after[2:]}] if part == 'lead' else []), *content[1:]]}


def _indexed_contributions(candidate, notice=None, joined=()):
    """Each physical item's carriers by key, and ``opened``: where the item a local notice's insertion fact ``notice``
    names holds that notice, ``(index, key, path)`` of the task's own part after it. That item is host text: its bytes
    locate no row, and its rest only the row the host opened (``verified_contributions``), never one reading alike.
    An item at a place a strict template's copy made (``joined``: a joined turn, a bridge, its clock line's) carries
    no row whole, whatever its bytes read like. In a paged send (``local_request_pages``) ``opened`` maps each row the
    turn's last message carries, the person's words and the host rows glued after them, by its index among the
    request's rows, to ``(key, path)`` of that message, read at the spans the insertion fact names."""
    from collections import defaultdict

    field = 'messages' if 'messages' in candidate else 'input'
    rows = candidate.get(field)
    index, opened = defaultdict(list), None
    paged = _paged_rows(rows, notice, joined, field) if isinstance(rows, list) else None
    if not isinstance(rows, list) or len(rows) - (paged[0] - 1 if paged else 0) > _CONTRIBUTION_ROWS + 8:  # pages: no rows
        return index, False, len(rows) if isinstance(rows, list) else None, opened
    omitted_parts = 0
    skip = range(1, paged[0] + 1) if paged is not None else range(0)  # a paged send's host messages carry no row whole
    if paged is not None:
        opened = paged[1]
    for i, row in enumerate(rows):
        if not isinstance(row, dict) or i in skip:
            continue
        if isinstance(notice, dict) and i == notice.get('message') and _holds_local_notice(row, notice):
            if i not in joined and (after := _after_local_notice(row, notice)) is not None and (key := _carry(after)):
                opened = (i, key, f'$.{field}[{i}]')
        elif i not in joined and (key := _carry(row)):
            index[key].append(f'$.{field}[{i}]')
        content = row.get('content')
        if isinstance(content, list):  # the host's own notice part takes none of the task's parts (Astra r7)
            own = int(isinstance(opened, tuple) and opened[0] == i and notice.get('part') == 'own')
            omitted_parts += max(0, len(content) - own - _CONTRIBUTION_PARTS)
            for j, part in enumerate(content[own:own + _CONTRIBUTION_PARTS], start=own):
                if isinstance(part, dict) and part.get('type') == 'tool_result' and (key := _carry(part)):
                    index[key].append(f'$.{field}[{i}].content[{j}]')
    return index, omitted_parts == 0, omitted_parts, opened


def _paged_rows(rows, notice, joined, field):
    """``(index, {row index: (key, path)})`` of a paged send's last message and the rows it carries at the insertion
    fact's spans (the words that opened the turn are the request's row 1, each glued row the next), else None."""
    from ouroboros.local_request_pages import notice_pieces

    found = notice_pieces(rows, notice) if isinstance(notice, dict) and 'pieces' in notice else None
    if found is None or found['task'] is None or found['task'][0] in joined:
        return None
    at = found['task'][0]
    text = _opening_text(rows[at])
    carried = {1 + n: (key, f'$.{field}[{at}]') for n, (start, end) in enumerate(found['glued'])
               if (key := _carry({'role': 'user', 'content': text[start:end]}))}
    return at, carried


def _row_contributions(row, image_forms):
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY
    from ouroboros.tool_result_record import read_tool_result_record

    out = []
    if family := _ROW_FAMILY.get(row.get(HOST_CONTEXT_KIND_KEY)):
        out.append({'family': family, 'form': 'typed_row'})
    if row.get('role') == 'tool':
        record = read_tool_result_record(row)
        state = record['state']
        if state == 'recorded':
            out.append({'family': 'tool_result', 'form': 'result_view',
                        'invocation_sha256': digest(str(record['invocation']['invocation_id'])),
                        'view': 'retained_source' if record.get('source_ref') else 'extent_unknown'})
        else:
            out.append({'family': 'tool_result', 'form': 'not_started' if state == 'not_started' else 'unrecorded'})
    content = row.get('content')
    if isinstance(content, list):
        for part in content[:_CONTRIBUTION_PARTS]:
            capsule = part.get('_context_capsule') if isinstance(part, dict) else None
            if (isinstance(capsule, dict) and isinstance(part.get('text'), str)
                    and capsule.get('visible_sha256') == digest(part['text'])
                    and capsule.get('retention') in {'source_view', 'summarized'}):
                out.append({'family': 'checkpoint', 'form': capsule['retention']})
        media = {**_media(row), **image_forms}
        for form in dict.fromkeys(media.values()):
            out.append({'family': 'attachment_image', 'form': form, 'count': sum(v == form for v in media.values())})
    return out


_ROW_FAMILY = {'owner_words': 'protected_input', 'owner_dialogue': 'outward_reply', 'reply_citation': 'reply_context',
               'return_facts': 'return_context', 'skill_context_snapshot': 'skill_snapshot'}


def _schema_occurrences(tools):
    rows = {}
    for i, schema in enumerate(tools[:_CONTRIBUTION_ROWS]):
        if not isinstance(schema, dict):
            continue
        definition = schema.get('function', schema)
        name = definition.get('name') if isinstance(definition, dict) else None
        if isinstance(name, str):
            rows.setdefault(name, []).append((i, definition))
    return rows


def verified_contributions(candidate, captured, *, notice=None, joined=None):
    """A logical producer observation and a verified prepared location are independent. ``notice``: as
    ``verified_layout`` takes it; the task's own part after the notice in the item it names locates only the row the
    host opened, the one at that index, and only when no other item carries it. ``joined``: the places a strict
    template's copy made (``AttemptRequest.sealed_layout["joined_turns"]``), where no row is located even when the bytes match."""
    from collections import Counter

    rows, tools, total, notes, origins, image_forms = captured[:6]
    physical, inspected, omitted, opened = _indexed_contributions(candidate, notice, frozenset(joined or ()))
    keys = [_carry(row) if isinstance(row, dict) else None for row in rows]
    counts = Counter(key for key in keys if key is not None)
    entries = []
    row_notes_omitted = 0
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        key, facts = keys[i], _row_contributions(row, image_forms[i])
        row_notes, row_omitted = notes[i]
        row_notes_omitted += row_omitted
        if row_notes:
            superseded = {note['family'] for note in row_notes}
            if superseded & {'place_arrival', 'task_mail', 'owner_input'}:
                superseded.add('protected_input')
            facts = [*row_notes, *(fact for fact in facts if fact['family'] not in superseded)]
        matches = physical.get(key, ()) if key and inspected and len(rows) == total else ()
        if isinstance(opened, dict) and inspected and len(rows) == total and key and (opened.get(i) or (None,))[0] == key:
            matches = (opened[i][1], *matches)  # a paged send's last message carries this row
        elif opened and not isinstance(opened, dict) and inspected and len(rows) == total and (i, key) == opened[:2]:
            matches = (opened[2], *matches)  # the opened item carries its row too: another carrier leaves both unverified
        path = matches[0] if len(matches) == 1 and counts[key] == 1 else None
        entries.extend({**fact, **({'path': path} if path else {}), 'status': 'carrier_located' if path else 'position_unverified'}
                       for fact in facts)
    logical_catalog = _schema_occurrences(tools)
    field = 'tools' if 'tools' in candidate else 'functions'
    prepared = candidate.get(field)
    selected = _schema_occurrences(prepared) if isinstance(prepared, list) else {}
    for name, pairs in logical_catalog.items():
        matches = selected.get(name, ())
        path = None
        if len(tools) <= _CONTRIBUTION_ROWS and len(prepared or ()) <= _CONTRIBUTION_ROWS and len(pairs) == len(matches) == 1:
            (i, definition), = matches
            if definition == pairs[0][1]:
                path = f'$.{field}[{i}]'
        entries.append({'family': 'tool_schema', 'form': 'selected_schema',
                        **({'origin': origin} if len(pairs) == 1 and (origin := origins[pairs[0][0]]) else {}),
                        **({'path': path} if path else {}), 'status': 'located' if path else 'position_unverified'})
    return {'entries': entries[:4 * _CONTRIBUTION_ROWS], 'entries_omitted': max(0, len(entries) - 4 * _CONTRIBUTION_ROWS),
            'logical_rows_omitted': max(0, total - len(rows)), 'logical_tools_omitted': max(0, len(tools) - _CONTRIBUTION_ROWS),
            'row_notes_omitted': row_notes_omitted,
            'physical_position_scan': 'complete' if inspected else 'incomplete_or_unsupported',
            'uninspected_physical_items': omitted}


def observe_system_layout(core, governance, addressed, receipts, live, system, *, story_whole, shown):
    """Bind the renderer's captured pieces to its final, selected blocks."""
    rendered = tuple(block['text'] for block in system)

    @_optional_observation()
    def report(final, first_contact):
        # First contact can extend the changing block, not replace any rendered part. The fitter's fact
        # identifies that append; keep no witness for any other change to the selected blocks.
        texts = tuple(block['text'] for block in final)
        if not texts or texts[:-1] != rendered[:-1]:
            return ()
        original, changing = rendered[-1], texts[-1]
        if changing != original and not (first_contact and changing.startswith(original)):
            return ()
        return layout_witnesses(core, governance, addressed, receipts, live[0], story_whole=story_whole,
            appendix=changing[len(original):],
            room_pieces=getattr(shown, 'room_pieces', ()), story_selection=getattr(shown, 'story_selection', None))
    return report
