"""One real session with a scripted native boundary, no desktop or permission checks."""
import threading
import zlib

import pytest

from tests.test_unix_computer_use_window_input import Native, observe, scene  # noqa: F401
from tests.test_unix_computer_use_window_session import begin, desk, feed, stream  # noqa: F401

WATCH = {'x': 1, 'y': 2, 'width': 3, 'height': 2, 'wait_ms': 350}
PRESS = {'do': 'press', 'select': {'identifier': 'open'}, 'watch': WATCH}


def start(s):
    answer = begin(s.sessions, input=True)
    assert answer['ok']
    s.bridge.crop_rgb = lambda buf, rect: bytes([buf]) * (3 * rect[2] * rect[3])
    s.clock.now += .5
    feed(s.bridge, buffer=1, display_s=s.clock.now - .2)
    return answer


def pixel(png, x, y):
    w = int.from_bytes(png[16:20], 'big')
    data = zlib.decompress(png[41:-16])
    return data[(1 + 3 * w) * y + 1 + 3 * x]


def test_late_flash_while_act_blocked_and_revert_after_readback(scene):  # noqa: F811
    s = scene
    start(s)
    sent, ready = threading.Event(), threading.Event()

    def deliver():
        assert sent.wait(2)
        feed(s.bridge, buffer=99, display_s=s.clock.now - .1)  # delayed pre-action sample
        for color in (2, 3, 4, 85):  # focus, press, spinner, one-sample toast
            s.clock.now += .21
            feed(s.bridge, buffer=color)
        s.bridge.on_pump = lambda: feed(s.bridge, buffer=1)
        ready.set()

    def blocked(*args, **kwargs):
        receipt = Native(s.log)(*args, **kwargs)
        sent.set()
        assert ready.wait(2)
        return receipt

    s.sessions._native.op_act = blocked
    worker = threading.Thread(target=deliver)
    worker.start()
    answer, image = s.sessions.act(PRESS)
    worker.join(2)
    assert answer['ok'] and answer['image'] and s.log.count('perform') == 1
    w = answer['watch']
    assert [cell['phase'] for cell in w['cells']] == ['before'] * 2 + ['during'] * 4 + ['after']
    assert w['omitted'] == 0 and w['post_sampled']
    assert [pixel(image, i % 4 * 3, i // 4 * 2) for i in range(7)] == [1, 99, 2, 3, 4, 85, 1]
    assert s.bridge.stores[0].watch is None and not s.bridge.written and len(s.bridge.stores) == 1


@pytest.mark.parametrize('problem', ['blank', 'stop', 'resize', 'cancel', 'crop', 'gone', 'failure'])
def test_watch_withheld_preserves_dispatch(scene, problem):  # noqa: F811
    s = scene
    start(s)
    store = s.bridge.stores[0]
    stop = []

    def native(*args, **kwargs):
        receipt = Native(s.log)(*args, **kwargs)
        if problem == 'blank':
            feed(s.bridge, 'blank')
        elif problem == 'stop':
            store.end('user_stopped', by='stream')
        elif problem == 'resize':
            feed(s.bridge, buffer=4, size=(25, 20))
        elif problem == 'cancel':
            stop.append(True)
        elif problem == 'gone':
            s.bridge.listed = False
        elif problem == 'failure':
            store.fail(RuntimeError('failed'))
        else:
            store.watch.crop = lambda *_: 1 / 0
        feed(s.bridge, buffer=1)
        return receipt

    s.sessions._native.op_act = native
    result, image = s.sessions.act(PRESS, lambda: bool(stop))
    assert image is None and not result['image'] and result['watch']['reason']
    assert result['action_outcome'] == 'completed' and s.log.count('perform') == 1 and store.watch is None


def test_overflow_and_unknown_producer_times(scene):  # noqa: F811
    s = scene
    start(s)

    def native(*args, **kwargs):
        receipt = Native(s.log)(*args, **kwargs)
        for i in range(22):
            s.clock.now += .201
            feed(s.bridge, buffer=i, display_s=None)
        return receipt

    s.sessions._native.op_act = native
    answer, image = s.sessions.act(PRESS)
    w = answer['watch']
    assert w['omitted'] == 7 and len(w['cells']) == 16 and pixel(image, 9, 6) == 21
    assert not w['post_sampled'] and all(c['phase'] == 'unknown' for c in w['cells'][1:])


def test_idle_and_unsampled_flash_are_not_post_evidence(scene):  # noqa: F811
    s = scene
    start(s)
    s.sessions._native.op_act = Native(s.log)
    answer, image = s.sessions.act(PRESS)
    assert not answer['watch']['post_sampled'] and len(answer['watch']['cells']) == 1
    assert pixel(image, 0, 0) == 1


@pytest.mark.parametrize('bad', [{'x': False}, {'width': 321}, {'height': 0}, {'wait_ms': 2001}, {'y': -1}])
def test_invalid_region_cannot_send(scene, bad):  # noqa: F811
    s = scene
    start(s)
    s.sessions._native.op_act = Native(s.log)
    result, _ = s.sessions.act({**PRESS, 'watch': {**WATCH, **bad}})
    assert not result['dispatched'] and 'perform' not in s.log


def test_process_changes_during_glide_prevent_dispatch(scene):  # noqa: F811
    s = scene
    start(s)
    s.sessions._native.op_act = Native(s.log)
    s.pointer.during = lambda: setattr(s.live, 'birth', (111, 222))
    answer, png = s.sessions.act(PRESS)
    assert not answer['dispatched'] and png is None and 'perform' not in s.log


@pytest.mark.parametrize('when', ['pump', 'glide', 'exception'])
def test_owner_stop_before_dispatch(scene, when):  # noqa: F811
    s = scene
    start(s)
    s.sessions._native.op_act = native = Native(s.log)
    cancelled = threading.Event()

    def stop():
        if when == 'exception':
            cancelled.set()
            raise RuntimeError('pointer unavailable')
        s.bridge.stores[0].end('user_stopped', by='stream')

    if when == 'pump':
        s.bridge.on_pump = stop
    else:
        s.pointer.during = stop
    result, _ = s.sessions.act(PRESS, cancelled.is_set)
    assert not result['dispatched'] and 'perform' not in s.log
    assert len(native.asked) == int(when != 'pump')


def test_sample_during_the_last_target_check_is_before_dispatch(scene):  # noqa: F811
    s = scene
    start(s)

    def slow_read(*args, guard, **kwargs):
        def admit():
            answer = guard()
            s.clock.now += .2
            feed(s.bridge, buffer=80)
            s.clock.now += .1
            return answer
        return Native(s.log)(*args, guard=admit, **kwargs)

    s.sessions._native.op_act = slow_read
    result, image = s.sessions.act(PRESS)
    assert result['ok'] and pixel(image, 3, 0) == 80
    assert [c['phase'] for c in result['watch']['cells']] == ['before', 'before']


def test_stream_stop_during_last_text_read(scene):  # noqa: F811
    s = scene
    start(s)

    def stop_after_guard(*args, guard, **kwargs):
        def admit():
            answer = guard()
            assert not answer
            s.bridge.stores[0].end('user_stopped', by='stream')
            return answer

        return Native(s.log)(*args, guard=admit, **kwargs)

    s.sessions._native.op_act = stop_after_guard
    result, image = s.sessions.act({**PRESS, 'do': 'set_value', 'text': 'Green'})
    assert result['reason'] == 'cancelled' and not result['dispatched'] and image is None and 'perform' not in s.log


def test_preview_does_not_mint_revoke_or_advance_input(scene):  # noqa: F811
    s = scene
    original = start(s)
    point = observe(s.sessions, s.bridge)
    token = s.sessions._input.image
    s.bridge.crop_rgb = lambda buf, rect: b'\x01\x02\x03' * (rect[2] * rect[3])
    before = len(s.bridge.written)
    preview, data = s.sessions.preview_frame()
    assert preview['session_id'] == original['session_id'] and preview['app_id'] == 'e' and pixel(data, 0, 0) == 1
    assert 'click_frame' not in preview and len(s.bridge.written) == before
    assert s.sessions.preview_frame(preview['seq'])[0]['reason'] == 'no_newer_frame'
    assert s.sessions._input.image is token and point['click_frame'] == token[-1]
    s.sessions._native.op_act = Native(s.log)
    assert s.sessions.act({'do': 'press', 'select': {'identifier': 'open'}})[0]['ok']
    assert s.sessions._input.image is None
    s.bridge.listed = False
    assert s.sessions.preview_frame(2**63 - 1)[1] is None and s.bridge.stores[0].stop
