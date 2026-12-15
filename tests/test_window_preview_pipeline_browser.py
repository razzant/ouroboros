"""Real card → desktop bridge method → private pipe → gateway → task-owned window session.

No display access. Only the unrelated API data, admission, native window and clock-driven
application are stand-ins. The preview GET travels over HTTP, not a Playwright route.
"""
from __future__ import annotations

import os
import socket
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.responses import JSONResponse, Response
from starlette.routing import Route, WebSocketRoute

from ouroboros import server_auth, server_process
from ouroboros.gateway.router import collect_routes
from ouroboros.gateway.work_projection import works_snapshot
from ouroboros.server_web import ServedUI
from ouroboros.task_results import write_task_result
from supervisor import queue, workers
from tests._card_model_stand import Stand, _launch, _serve, _show
from tests._window_preview_stand import TASK, launcher, source

pytestmark = [pytest.mark.ui_browser, pytest.mark.skipif(sys.platform != 'darwin', reason='Mac window sessions')]


@contextmanager
def _web(root, window, monkeypatch):
    running = {'task': window.task, 'attempt': 1, 'worker_id': 7, 'phase_generation': 'fixture'}
    for key, value in {'RUNNING': {TASK: running}, 'BUDGET_ROOT_FENCES': {}, 'RETURNS_NAMED': {},
                       'DRIVE_ROOT': root, 'OWNER_PID': os.getpid(), 'INITIALIZED': True}.items():
        monkeypatch.setattr(queue, key, value)
    monkeypatch.setattr(workers, 'WORKERS', {7: workers.Worker(7, window.proc, None, busy_task_id=TASK)})
    monkeypatch.setattr(server_process, '_applied_restart_settings', {})
    write_task_result(root, TASK, 'running', type='task', chat_id=1, root_task_id=TASK)
    served = ServedUI(Path(__file__).resolve().parents[1])
    preview, = [r for r in collect_routes(data_dir=root) if r.path.endswith('/window-preview')]

    async def other(request):
        if request.url.path == '/api/onboarding':
            return Response(status_code=204)
        return JSONResponse({'profile_scope': served.serving_profile_scope(), 'items': [], 'ok': True})

    async def events(ws):
        await ws.accept()
        while (await ws.receive())['type'] != 'websocket.disconnect':
            pass

    app = Starlette(routes=[Route('/', served.index_page), preview, *served.mounts(), WebSocketRoute('/ws', events),
                            Route('/api/{rest:path}', other, methods=['GET', 'POST'])])
    app.state.drive_root = root
    served.apply(app, {})
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
        gate = server_auth.NetworkAuthGate(app, served_ui=served)
        server = uvicorn.Server(uvicorn.Config(**server_auth.recall_serving_app(gate), lifespan='off',
                                               log_level='error', access_log=False))
        thread = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 5
            while not server.started and time.monotonic() < deadline:
                time.sleep(.02)
            assert server.started
            yield port
        finally:
            server.should_exit = True
            thread.join(5)
            assert not thread.is_alive()


class _Desk(Stand):
    TASKS = [(TASK, 'Export the winter collection', 'working', False)]

    def __init__(self, root):
        super().__init__()
        self.history[0].update(content='Preparing the images. I’ll show you where to find the folder.',
                               text='Preparing the images. I’ll show you where to find the folder.')
        self.root = root

    def state(self, real):
        self.census.update(works_snapshot(self.root, self.census['active_chat_activities'],
                                          {TASK: {'running': True, 'task_attempt': 1}}, complete=True))
        return super().state(real)


@pytest.mark.parametrize('engine,width,theme', [('chromium', 1728, 'light'), ('webkit', 1728, 'dark'),
                                               ('chromium', 390, 'dark'), ('webkit', 390, 'light')])
def test_window_card(tmp_path, monkeypatch, engine, width, theme):
    from playwright.sync_api import sync_playwright

    root = tmp_path.resolve()
    with source(root) as w, _web(root, w, monkeypatch) as port, launcher(port) as shell, sync_playwright() as pw:
        browser, page = _launch(pw, engine, viewport={'width': width, 'height': 1084 if width > 400 else 844},
                                color_scheme=theme, device_scale_factor=2)
        try:
            stand = _Desk(root)
            member = stand.state({})['works'][0]['members']['states'][TASK]
            assert member.get('window_preview') == w.session, member
            _serve(page, stand)
            responses, errors = [], []
            page.on('pageerror', lambda error: errors.append(str(error)))
            page.on('response', lambda r: responses.append(r.status) if '/window-preview?' in r.url else None)
            page.expose_function('grantView', shell.window_preview_ticket)
            page.add_init_script('window.pywebview = {api: {window_preview_ticket: (...args) => window.grantView(...args)}};')
            page.goto(f'http://127.0.0.1:{port}/', wait_until='domcontentloaded')
            page.wait_for_selector('.chat-live-card', timeout=12000)
            card = page.locator(f'.chat-live-card[data-task-id="{TASK}"]')
            toggle = card.locator('[data-window-preview-toggle]')
            point = card.locator('[data-window-preview-point] .chat-live-window-point-ring')
            canvas = card.locator('[data-window-preview-frame]')
            status = card.locator('[data-window-preview-status]')
            assert not responses
            toggle.click(timeout=5000)
            _show(page, TASK)
            check = "() => {const c = document.querySelector('[data-window-preview-frame]'); return c?.width === 800 && c.getContext('2d').getImageData(1,418,1,1).data[1] === 170}"
            page.wait_for_function(check, timeout=6000)
            pixel = "c => c.getContext('2d').getImageData(1,418,1,1).data[0]"
            marker = canvas.evaluate(pixel)
            page.wait_for_timeout(800)
            assert canvas.evaluate(pixel) != marker and responses.count(200) >= 2
            card.screenshot(path=tmp_path / 'live.png')
            ref, _ = w.call('frame')
            page.wait_for_timeout(550)  # content advances between seeing and pointing
            w.call('annotate', action='show', session_id=w.session, seq=ref['seq'], x=650, y=350, label='Show folder')
            point.wait_for(state='visible', timeout=4000)
            fixed = canvas.evaluate(pixel)
            page.wait_for_timeout(640)
            assert canvas.evaluate(pixel) == fixed and 204 in responses
            picture, spot = canvas.bounding_box(), point.bounding_box()
            for axis, extent, ratio in [('x', 'width', 650 / 800), ('y', 'height', 350 / 420)]:
                assert abs(spot[axis] + spot[extent]/2 - picture[axis] - ratio * picture[extent]) < 2
            assert 'Show folder' in card.inner_text() and status.get_attribute('data-state') == 'guide'
            assert 'snapshot' in status.inner_text().lower() and 'ago' in status.inner_text() and not errors
            assert page.evaluate('document.documentElement.scrollWidth <= innerWidth')
            card.screenshot(path=tmp_path / 'guide.png')
            w.call('annotate', action='clear', session_id=w.session)
            point.wait_for(state='hidden', timeout=3000)
            assert canvas.evaluate(pixel) != fixed and status.get_attribute('data-state') == 'live'
            toggle.click()
            page.wait_for_timeout(300)
            count = len(responses)
            page.wait_for_timeout(600)
            assert len(responses) == count and not canvas.is_visible()
            toggle.click()
            page.wait_for_function(check, timeout=4000)
            w.call('release')
            page.wait_for_function('() => !document.querySelector("[data-window-preview-frame]")?.offsetWidth', timeout=4000)
            assert 409 in responses and not errors
        except Exception:
            print('responses:', responses, 'errors:', errors, 'body:', page.locator('body').inner_text()[:800])
            raise
        finally:
            browser.close()
