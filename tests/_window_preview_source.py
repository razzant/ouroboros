"""A moving, synthetic application behind the real WindowSessions and MCP stdio entry.

Run only as this test's subprocess. No AppKit, permissions, screen reads or input devices.
"""
import contextlib
import importlib.util
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 800, 420


def _draw(n):
    image = Image.new('RGB', (WIDTH, HEIGHT), '#fbfaf7')
    d = ImageDraw.Draw(image)

    def text(x, y, value, size=22, color='#283842'):
        try:
            font = ImageFont.truetype('Helvetica.ttc', size)
        except OSError:
            font = ImageFont.load_default(size=size)
        d.text((x, y), value, font=font, fill=color)

    d.rectangle((0, 0, WIDTH, 55), fill='#eae8e2')
    for i, color in enumerate(['#ee7061', '#efc459', '#6ab986']):
        d.ellipse((21+i*23, 21, 34+i*23, 34), fill=color)
    text(304, 14, 'Export preview', 21)
    text(45, 86, 'Winter collection', 34)
    text(46, 144, 'Preparing images for the web', 23, '#55636f')
    d.rounded_rectangle((45, 205, 755, 220), radius=7, fill='#e4e8e8')
    d.rounded_rectangle((45, 205, 62 + 693 * (n % 40) // 39, 220), radius=7, fill='#217763')
    text(46, 236, f'Image {n % 40 + 1} of 40', 21)
    text(45, 343, 'PNG  /  1600 px', 21)
    d.rounded_rectangle((554, 319, 755, 390), radius=15, fill='#195c54')
    text(590, 341, 'Show folder', 22, '#ffffff')
    # A content witness that changes without the app ever receiving an input event.
    d.rectangle((0, HEIGHT - 5, 6, HEIGHT - 1), fill=(n % 255, 170, 11))
    return image


class Source:
    def __init__(self):
        self.store = None
        self.tick = -1

    def resolve_target(self, query):
        return {'pid': 11, 'app': 'Export demo', 'app_id': 'test.export'}, None

    def window_want(self, window):
        return native_want(window)

    def pump(self, seconds):
        if seconds:
            time.sleep(seconds)
        tick = int(time.monotonic() * 5)
        if self.store is not None and tick != self.tick:
            self.tick = tick
            self.store.accept('complete', buffer=_draw(tick), width=WIDTH, height=HEIGHT, display_s=time.monotonic())

    def stream(self, content_filter, config, store):
        assert content_filter == 7 and self.store is None
        self.store = store
        return 'only-stream', 'only-sink'

    def write_png(self, buffer, path):
        buffer.save(path)
        return buffer.size

    def crop_rgb(self, buffer, box):
        assert box == (0, 0, WIDTH, HEIGHT)
        return buffer.tobytes()

    def remove_output(self, stream, sink):
        self.store = None

    host_now = staticmethod(time.monotonic)
    pool = staticmethod(contextlib.nullcontext)
    screen_recording = staticmethod(lambda: 'granted')
    load = staticmethod(lambda: '')
    shareable_content = staticmethod(lambda handler: handler('content', None))
    windows = staticmethod(lambda content: [8, 7])
    window_facts = staticmethod(lambda wid: {'window_id': wid, 'pid': 11, 'title': 'Export', 'layer': 0,
                                             'on_screen': True, 'bounds': [0, 0, WIDTH, HEIGHT]})
    window_listed = staticmethod(lambda wid, pid: (wid, pid) == (7, 11))
    content_filter = staticmethod(lambda wid: wid)
    content_size = staticmethod(lambda _: (WIDTH, HEIGHT, 1.0))
    stream_configuration = staticmethod(lambda w, h: ('config', {'width': w, 'height': h}))
    add_output = staticmethod(lambda stream, sink: '')
    start = stop = staticmethod(lambda stream, handler: handler(None))


if __name__ == '__main__':
    entry = Path(sys.argv[1]) / 'window_session_server.py'
    spec = importlib.util.spec_from_file_location('test_cast', entry)
    server = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(server)
    stream = server.load_stream()
    native_want = stream.capture.load_native().window_want
    source = Source()
    sessions = stream.WindowSessions(native=source, bridge_factory=lambda: source,
                                     platform='darwin', mac_version=lambda: 26)
    server.preview.SUPPORTED_APPS = {'test.export'}
    server.load_stream = lambda: SimpleNamespace(WindowSessions=lambda: sessions)
    os._exit(server.main())
