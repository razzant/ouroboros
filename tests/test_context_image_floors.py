"""Owner Nano's image floor and call-only same-source projection are distinct."""
import copy
import pytest

from ouroboros.context_images import evict_stale_image_blocks, image_positions
from ouroboros.realtime_setup import rows_for_engine
from tests._live_world import host_world as host_world


def images(n, source='screen'):
    return [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': f'data:image/png;base64,{i}'},
              '_caption': f'Exact frame {i}', '_source_path': f'/original/{i}.png',
              **({'_capture_source': source} if source else {})}]} for i in range(n)]


@pytest.mark.parametrize('mode,high,keep', [('nano', 4, 2), ('low', 10, 5), ('max', 25, 10)])
def test_mode_image_floors_are_batched_and_keep_exact_readers(mode, high, keep):
    rows = images(high); before = copy.deepcopy(rows)
    assert not evict_stale_image_blocks(rows, owner_mode=mode) and rows == before
    rows += images(1, 'camera')
    assert evict_stale_image_blocks(rows, owner_mode=mode)
    assert len(image_positions(rows)) == keep
    assert all(f'/original/{i}.png' in rows[i]['content'][0]['text'] for i in range(high+1-keep))


def test_only_fresh_call_projection_collapses_stamped_sources_and_never_changes_canonical():
    rows = [*images(3), *images(2, 'camera'), *images(2, '')]
    before = copy.deepcopy(rows)
    assert len(image_positions(rows_for_engine(rows, vision=True))) == 7
    sent = rows_for_engine(rows, vision=True, fresh=True)
    assert len(image_positions(sent)) == 4  # latest screen, latest camera, two unstamped
    assert '/original/0.png' in sent[0]['content'][0]['text']
    assert rows == before
    assert not image_positions(rows_for_engine(rows, vision=False, fresh=True))
    unreadable = images(2)
    unreadable[0]['content'][0].pop('_source_path')
    assert len(image_positions(rows_for_engine(unreadable, vision=True, fresh=True))) == 2


@pytest.mark.parametrize('mode,high', [('nano', 4), ('low', 10), ('max', 25)])
def test_repeated_frames_go_before_another_picture_wherever_the_floor_counts(mode, high):
    """Pictures of their own beside frames of one screen, together past what the mode counts. A fresh call shows every
    picture and the newest frame. The conversation kept after it loses only frames, down to the floor. Frames no reader
    can open again go before any picture too."""
    keep = {'nano': 2, 'low': 5, 'max': 10}[mode]
    for pictures, frames in ((1, high), (high - 1, 2)):
        rows = [*images(pictures, ''), *images(frames, 'screen')]
        before, own = copy.deepcopy(rows), [(index, 0) for index in range(pictures)]
        newest = [(index, 0) for index in range(pictures + frames - max(1, keep - pictures), pictures + frames)]
        assert image_positions(rows_for_engine(rows, vision=True, fresh=True, owner_mode=mode)) == own + newest[-1:]
        kept = copy.deepcopy(rows)
        assert rows == before and evict_stale_image_blocks(kept, owner_mode=mode, readable_only=True)
        assert image_positions(kept) == own + newest
        for row in rows[pictures:]:
            row['content'][0].pop('_source_path')
        assert image_positions(rows_for_engine(rows, vision=True, fresh=True, owner_mode=mode)) == own + newest


@pytest.mark.parametrize('mode,high,keep', [('nano', 4, 2), ('low', 10, 5), ('max', 25, 10)])
def test_a_floor_for_readable_pictures_spends_no_cut_on_one_it_may_not_drop(mode, high, keep):
    """Older pictures no reader can open stand before readable ones: they count, stay, and the readable ones go."""
    rows = [*images(high, ''), *images(keep, '')]
    for row in rows[:high]:
        row['content'][0].pop('_source_path')
    assert evict_stale_image_blocks(rows, owner_mode=mode, readable_only=True)
    assert image_positions(rows) == [(index, 0) for index in range(high)]


def test_auto_attach_stamps_producer_and_declared_target_never_the_filename(monkeypatch):
    import json
    from types import SimpleNamespace
    from ouroboros.loop_tool_execution import _maybe_auto_attach_image
    captured = []
    def attach(ctx, path, **kwargs):
        captured.append(kwargs.get('capture_source'))
        return True, 'attached'
    monkeypatch.setattr('ouroboros.tools.vision.attach_local_image_to_context', attach)
    for path, display in [('/first.png', 0), ('/second.png', 0), ('/third.png', 3), ('/fourth.png', None)]:
        payload = {'auto_attach_image': path, **({'display': {'index': display}} if display is not None else {})}
        _maybe_auto_attach_image({'fn_name': 'ext_desktop_screenshot', 'result': json.dumps(payload)},
                                 SimpleNamespace(_ctx=SimpleNamespace(messages=[])))
    assert captured[0] == captured[1] != captured[2] and captured[3] is None
    assert json.loads(captured[0]) == ['ext_desktop_screenshot', 0]


@pytest.mark.parametrize('owner,expected', [('nano', 2), ('max', 5), ('low', 5)])
def test_text_delivery_uses_owner_mode_not_task_local_nano(owner, expected):
    from types import SimpleNamespace
    from ouroboros.loop_messages import _append_or_merge_user_content
    rows = images(4)
    stamp = SimpleNamespace(context_fit_plan=SimpleNamespace(preferred_mode=owner, initial_mode='nano'))
    _append_or_merge_user_content(rows, images(1, 'camera')[0]['content'], stamp=stamp)
    assert len(image_positions(rows)) == expected


@pytest.mark.parametrize('owner,expected', [('nano', 2), ('max', 5)])
def test_call_requested_pixels_use_the_same_owner_image_floor(host_world, owner, expected):
    import asyncio
    from dataclasses import replace
    host = host_world.host
    host.plan = replace(host.plan, preferred_mode=owner)
    async def deliver():
        for row in images(5, source=""):
            await host.observe_context(row)
    asyncio.run(deliver())
    assert len(image_positions(host.messages)) == 5  # canonical call rows never evict mid-connection
    assert len(image_positions(rows_for_engine(host.messages, vision=True, fresh=True, owner_mode=owner))) == expected


def test_owner_image_numbers_share_the_budget_policy_owner():
    from ouroboros.context_budget import (
        LIVE_IMAGE_BLOCKS_HIGH_WATER,
        MAX_LIVE_IMAGE_BLOCKS,
        MAX_MODE_LIVE_IMAGE_BLOCKS,
        MAX_MODE_LIVE_IMAGE_BLOCKS_HIGH_WATER,
        NANO_LIVE_IMAGE_BLOCKS,
        NANO_LIVE_IMAGE_BLOCKS_HIGH_WATER,
    )
    assert (NANO_LIVE_IMAGE_BLOCKS, NANO_LIVE_IMAGE_BLOCKS_HIGH_WATER) == (2, 4)
    assert (MAX_LIVE_IMAGE_BLOCKS, LIVE_IMAGE_BLOCKS_HIGH_WATER) == (5, 10)
    assert (MAX_MODE_LIVE_IMAGE_BLOCKS, MAX_MODE_LIVE_IMAGE_BLOCKS_HIGH_WATER) == (10, 25)


def test_direct_anthropic_many_image_limit_applies_only_above_20_images(monkeypatch):
    import base64, io
    from PIL import Image
    from ouroboros.llm import LLMClient
    from ouroboros.vision_image_limits import prepare_route_images

    monkeypatch.setattr(LLMClient, "_resolve_remote_target", lambda self, model: (
        {"provider": "anthropic", "base_url": "https://api.anthropic.com/v1"}
        if model == "direct-claude" else {"provider": "openrouter", "base_url": "https://openrouter.ai/api/v1"}
    ))
    buf = io.BytesIO()
    Image.new("RGB", (2400, 1200), (10, 20, 30)).save(buf, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    def _dims(prepared_msgs):
        out = []
        for m in prepared_msgs:
            for b in m["content"]:
                if isinstance(b, dict) and b.get("type") == "image_url":
                    raw = base64.b64decode(b["image_url"]["url"].split(";base64,", 1)[1])
                    out.append(Image.open(io.BytesIO(raw)).size)
        return out

    msgs_20 = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]} for _ in range(20)]
    dims_20 = _dims(prepare_route_images(msgs_20, "direct-claude"))
    assert len(dims_20) == 20 and all(max(sz) == 2400 for sz in dims_20)

    msgs_21 = [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]} for _ in range(21)]
    dims_21 = _dims(prepare_route_images(msgs_21, "direct-claude"))
    assert len(dims_21) == 21 and all(max(sz) <= 2000 for sz in dims_21)
    # Non-direct route leaves pixels untouched even above 20 images
    dims_or = _dims(prepare_route_images(msgs_21, "openrouter-claude"))
    assert len(dims_or) == 21 and all(max(sz) == 2400 for sz in dims_or)


def test_image_eviction_writes_structured_telemetry_to_events_jsonl(tmp_path):
    import json
    from types import SimpleNamespace
    from ouroboros.loop_messages import _append_or_merge_user_content

    slot = SimpleNamespace(
        drive_root=tmp_path,
        task_id="task-evict-telemetry",
        context_fit_plan=SimpleNamespace(preferred_mode="max", model="z-ai/glm-5.4", provider="openrouter"),
    )
    rows = images(25)
    _append_or_merge_user_content(rows, images(1, "camera")[0]["content"], slot=slot)
    events_path = tmp_path / "logs" / "events.jsonl"
    assert events_path.is_file()
    ev = json.loads(events_path.read_text(encoding="utf-8").splitlines()[-1])
    assert ev["type"] == "image_eviction" and ev["owner_mode"] == "max"
    assert ev["high_water"] == 25 and ev["floor"] == 10
    assert ev["before_images"] == 25 and ev["incoming_images"] == 1
    assert ev["evicted_count"] == 16 and ev["remaining_images"] == 10
    assert ev["first_changed_message_index"] == 0 and ev["model"] == "z-ai/glm-5.4"
