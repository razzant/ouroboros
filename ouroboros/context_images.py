"""Physical image floors and exact-source placeholders; no content judgment."""
from __future__ import annotations

import copy


def image_placeholder(block, *, reader_available=True):
    caption = str(block.get('_caption') or '').strip()
    source = str(block.get('_source_path') or '').strip()
    return {'type': 'text', '_evicted_image': True, '_caption': caption, '_source_path': source,
            'text': ('[image evicted' + (f': {caption}' if caption else '')
            + ((f'; re-view: view_image path={source}' if reader_available else f'; path={source}')
               if source else '') + ']')}


def render_image_placeholders(rows, *, reader_available=True):
    """Rebind only marked placeholders to the delivering catalog, on a send copy."""
    return [{**row, 'content': [image_placeholder(block, reader_available=reader_available)
             if isinstance(block, dict) and block.get('_evicted_image') else block for block in row['content']]}
            if isinstance(row.get('content'), list) else row for row in rows]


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
    """Replace images by placeholders down to ``image_floor`` once past its high water: first a capture source's frames
    that a newer one supersedes, then the oldest, so a screen's repeats never push another picture out."""
    keep, high = image_floor(owner_mode)
    positions = image_positions(messages)
    inc = max(0, int(incoming))
    total = len(positions) + inc
    if total <= high:
        return False
    changed = False
    evicted = 0
    first_changed_mi = None
    newest, repeats = set(), []
    for mi, bi in reversed(positions):
        source = messages[mi]['content'][bi].get('_capture_source')
        if source and source in newest:
            repeats.insert(0, (mi, bi))
        newest.add(source)
    for mi, bi in sorted((repeats + [place for place in positions if place not in repeats])[:total - keep]):
        if readable_only and not messages[mi]['content'][bi].get('_source_path'):
            continue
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
    evict_stale_image_blocks(rows, owner_mode=owner_mode)
    for mi, bi in reversed(image_positions(rows)):
        block = rows[mi]['content'][bi]
        source = block.get('_capture_source')
        if not source:
            continue
        if source in seen and block.get('_source_path'):
            rows[mi]['content'][bi] = image_placeholder(block)
        seen.add(source)
    return rows
