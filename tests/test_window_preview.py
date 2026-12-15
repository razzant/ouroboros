"""Private viewing never uses the MCP image result channel, nor confers an input mapping."""
import base64
import json
import socket
import sys
import time
from dataclasses import replace
from io import BytesIO

import pytest
from PIL import Image

from ouroboros import preview_ticket
from ouroboros import window_preview as ipc
from tests._window_preview_stand import TASK, launcher, source


def test_ticket_bound_to_one_work_and_short_lived(monkeypatch):
    binding = (TASK, 0, 1, 'a' * 32)
    with launcher(8765) as shell:
        ticket = shell.window_preview_ticket(*binding)
        assert len(ticket) == 64
        shell._background.window.get_current_url = lambda: 'https://example.org/'
        assert shell.window_preview_ticket(*binding) == ''
    assert ipc.authorized(ticket, *binding)
    for i, value in enumerate(('other', 1, 2, 'b' * 32)):
        assert not ipc.authorized(ticket, *binding[:i], value, *binding[i+1:])
    end = time.monotonic() + 61
    monkeypatch.setattr(preview_ticket, 'time', type('Clock', (), {'monotonic': lambda: end}))
    assert not ipc.authorized(ticket, *binding)


@pytest.mark.skipif(sys.platform != 'darwin', reason='local Mac task sessions')
def test_real_session_viewer(tmp_path):
    with source(tmp_path) as w:
        binding = (tmp_path, TASK, 1, 1, w.proc.pid)
        assert not ipc.offered(*binding[:-1], 999999)
        assert not ipc.offered(tmp_path, TASK, 0, 1, w.proc.pid)
        assert not ipc.offered(tmp_path, 'other', 1, 1, w.proc.pid)
        assert ipc.offered(tmp_path, TASK, 1, 73, w.proc.pid) == w.session  # room grant changes, transport does not
        w.manager.server_config = lambda _: replace(w.cfg, allowed_tools=['frame', 'begin'])
        assert ipc.offered(*binding) == w.session
        w.manager.server_config = lambda _: replace(w.cfg, allowed_tools=['begin'])
        assert not ipc.offered(*binding)
        w.manager.server_config = lambda _: w.cfg
        w.admission.return_value = replace(w.cfg, skill_error='revoked', skill_revision='')
        assert not ipc.offered(*binding)  # lister still has its old config
        w.admission.return_value = w.cfg
        frame, png = w.call('frame')
        assert png and frame['image']
        before = Image.open(BytesIO(base64.b64decode(png)))
        time.sleep(.45)
        latest, image = ipc.pull(*binding, w.session, frame['seq'])
        assert latest['seq'] > frame['seq'] and image, latest
        assert Image.open(BytesIO(image)).getpixel((1, 418)) != before.getpixel((1, 418))
        hint, data = w.call('annotate', action='show', session_id=w.session, seq=frame['seq'], x=650, y=350, label='Here')
        assert data is None and hint['point']['label'] == 'Here'
        ref, image = ipc.pull(*binding, w.session, latest['seq'])
        assert ref['point'] == hint['point'] and image == base64.b64decode(png)
        assert ipc.pull(*binding, w.session, frame['seq'])[1] is None
        w.call('annotate', action='clear', session_id=w.session)
        now, image = ipc.pull(*binding, w.session, frame['seq'])
        assert now['point'] is None and image and now['seq'] > frame['seq']
        w.call('release')
        assert not ipc.offered(*binding)
        assert w.call('begin', app='Export demo', window=7)[0]['session_id'] != w.session
        with pytest.raises(OSError):
            ipc.pull(*binding, w.session, 0)
        w.manager.is_enabled = lambda: False
        assert not ipc.offered(*binding)


@pytest.mark.skipif(sys.platform != 'darwin', reason='local Mac task sessions')
def test_transport_exit_retires_its_socket_only(tmp_path):
    folder = ipc.directory(tmp_path)
    folder.mkdir(mode=0o700)
    try:
        paths = [folder / (letter * 20 + '.' + '2' * 20 + '.' + '3' * 32) for letter in 'ab']
        for path in paths:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as sock:
                sock.bind(str(path))
        ipc.retire({'OUROBOROS_WINDOW_PREVIEW': json.dumps({'prefix': str(paths[0].with_suffix(''))})})
        assert not paths[0].exists() and paths[1].is_socket()
    finally:
        for path in paths:
            path.unlink(missing_ok=True)
        folder.rmdir()
