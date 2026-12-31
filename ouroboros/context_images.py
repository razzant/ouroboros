"""Replaces a request's oldest images by notes above 4 in Nano, 10 in Low or 25 in Max.

Physical image floors and exact-source placeholders; no content judgment."""
from __future__ import annotations

import copy

from ouroboros.recorded_text import display_text

PAST_LIMIT = 'past_limit'  # ``_evicted_image`` of a picture its message never showed; ``True``: one that was in view


def image_placeholder(block, *, reader_available=True):
    """The line in place of a picture's pixels, with the call that opens it where the reader has one."""
    from ouroboros.context_budget import MAX_LIVE_IMAGE_BLOCKS

    caption = str(block.get('_caption') or '').strip()
    source = str(block.get('_source_path') or '').strip()
    why = block.get('_evicted_image') or True
    head, view = ((f'image not in view, a message shows at most {MAX_LIVE_IMAGE_BLOCKS} attached pictures', 'view') if why == PAST_LIMIT
                  else ('image evicted', 're-view'))
    return {'type': 'text', '_evicted_image': why, '_caption': caption, '_source_path': source,
            **({'_admitted_path': block['_admitted_path']} if block.get('_admitted_path') else {}),
            'text': (f'[{head}' + (f': {display_text(caption)}' if caption else '')
            + ((f'; {view}: view_image path={display_text(source)}' if reader_available else f'; path={display_text(source)}')
               if source else '') + ']')}


def admitted_path(messages, path):
    """The file whose bytes ``path`` holds: a retained copy read again stands for the one it was made of."""
    made_of = {block['_admitted_path'] for row in messages or () if isinstance(row.get('content'), list)
               for block in row['content'] if isinstance(block, dict) and block.get('_source_path') == path
               and block.get('_admitted_path')}
    return made_of.pop() if len(made_of) == 1 else path


def render_image_placeholders(rows, *, reader_available=True):
    """Rebind only marked placeholders to the delivering catalog, on a send copy."""
    return [{**row, 'content': [image_placeholder(block, reader_available=reader_available)
             if isinstance(block, dict) and block.get('_evicted_image') else block for block in row['content']]}
            if isinstance(row.get('content'), list) else row for row in rows]


def attached_captions(row):
    """The caption of each picture a tool attached in ``row``; none for any other row."""
    from ouroboros.context_renewal import _image_attachment

    return [block['_caption'] for block in row['content'] if block.get('_caption')] if _image_attachment(row) else []


def image_positions(messages):
    return [(mi, bi) for mi, row in enumerate(messages) if isinstance(row.get('content'), list)
            for bi, block in enumerate(row['content'])
            if isinstance(block, dict) and block.get('type') in {'image_url', 'image'}]


def image_floor(owner_mode='max'):
    """(keep, high water): Nano batches >4 to 2; Low batches >10 to 5; Max batches >25 to 10."""
    from ouroboros.context_budget import (
        LIVE_IMAGE_BLOCKS_HIGH_WATER,
        MAX_LIVE_IMAGE_BLOCKS,
        MAX_MODE_LIVE_IMAGE_BLOCKS,
        MAX_MODE_LIVE_IMAGE_BLOCKS_HIGH_WATER,
        NANO_LIVE_IMAGE_BLOCKS,
        NANO_LIVE_IMAGE_BLOCKS_HIGH_WATER,
    )
    if owner_mode == 'nano':
        return (NANO_LIVE_IMAGE_BLOCKS, NANO_LIVE_IMAGE_BLOCKS_HIGH_WATER)
    if owner_mode == 'low':
        return (MAX_LIVE_IMAGE_BLOCKS, LIVE_IMAGE_BLOCKS_HIGH_WATER)
    return (MAX_MODE_LIVE_IMAGE_BLOCKS, MAX_MODE_LIVE_IMAGE_BLOCKS_HIGH_WATER)


def evict_stale_image_blocks(messages, *, incoming=0, owner_mode='max', readable_only=False,
                             reader_available=True, telemetry=None):
    """Replace images by placeholders down to ``image_floor`` once past its high water, the oldest first. A capture
    source's frames that a newer one supersedes go before any other picture, and no other goes unless the pictures
    without those frames are past the high water too: a screen's repeats never push another picture out."""
    keep, high = image_floor(owner_mode)
    positions = image_positions(messages)
    inc = max(0, int(incoming))
    total = len(positions) + inc
    if total <= high:
        return False
    changed = False
    evicted = 0
    first_changed_mi = None
    newest, repeats = set(), set()
    for mi, bi in reversed(positions):
        block = messages[mi]['content'][bi]
        source = block.get('_capture_source')
        if source and source in newest and (block.get('_source_path') or not readable_only):
            repeats.add((mi, bi))
        newest.add(source)
    gone, others = sorted(repeats)[:total - keep], [place for place in positions if place not in repeats]
    if len(others) + inc > high:
        gone += [(mi, bi) for mi, bi in others if not readable_only or messages[mi]['content'][bi].get('_source_path')
                 ][:total - keep - len(gone)]
    for mi, bi in sorted(gone):
        messages[mi]['content'][bi] = image_placeholder(messages[mi]['content'][bi], reader_available=reader_available)
        if first_changed_mi is None:
            first_changed_mi = mi
        evicted += 1
        changed = True
    if changed and isinstance(telemetry, dict):
        telemetry.update({
            'owner_mode': owner_mode,
            'high_water': high,
            'floor': keep,
            'before_images': len(positions),
            'incoming_images': inc,
            'evicted_count': evicted,
            'remaining_images': len(positions) - evicted + inc,
            'first_changed_message_index': first_changed_mi,
        })
    return changed


def record_image_eviction(slot, facts) -> None:
    """Append one structured `image_eviction` telemetry row to `events.jsonl` when a live slot is bound."""
    if slot is None or not isinstance(facts, dict) or not facts.get('evicted_count'):
        return
    drive_root = getattr(slot, 'drive_root', None)
    task_id = str(getattr(slot, 'task_id', '') or '').strip()
    if not drive_root or not task_id:
        return
    try:
        import pathlib
        from ouroboros.utils import append_jsonl, utc_now_iso

        plan = getattr(slot, 'context_fit_plan', None)
        event = {
            'type': 'image_eviction',
            'ts': utc_now_iso(),
            'task_id': task_id,
            'cause': 'image_eviction',
            **facts,
        }
        if plan is not None:
            model = str(getattr(plan, 'model', '') or '').strip()
            provider = str(getattr(plan, 'provider', '') or '').strip()
            if model:
                event['model'] = model
            if provider:
                event['provider'] = provider
        append_jsonl(pathlib.Path(drive_root) / 'logs' / 'events.jsonl', event)
    except Exception:
        pass


def fresh_call_images(messages, *, owner_mode='max'):
    """A newer stamped delivery replaces only that source's earlier pixels in this send copy.

    No stamp or no exact reader means no supersession. Canonical bytes stay intact.
    Neither filenames nor pixel similarity define a capture source.
    """
    rows, seen = copy.deepcopy(messages), set()
    for mi, bi in reversed(image_positions(rows)):
        block = rows[mi]['content'][bi]
        source = block.get('_capture_source')
        if not source:
            continue
        if source in seen and block.get('_source_path'):
            rows[mi]['content'][bi] = image_placeholder(block)
        seen.add(source)
    evict_stale_image_blocks(rows, owner_mode=owner_mode)
    return rows
