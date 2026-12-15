"""Exercise the real desktop grant, task-session transport, MCP server and its viewer socket.

Only the window system, task admission and the desktop window object are fixtures.
"""
from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import sys
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from ouroboros import mcp_client, mcp_task_session, model_wait, server_process, skill_mcp, window_preview
from ouroboros.launcher_background import DesktopApi
from ouroboros.task_status import execution_owner_record

TASK = 't-follow'
SKILL = Path(__file__).resolve().parents[1] / 'skills' / 'unix_computer_use'


def _worker(root, task, cfg, connection):
    ctx = SimpleNamespace(task_id=TASK, current_chat_id=1)
    owner = SimpleNamespace(task=task, tool_context=ctx, closed=False, canonical_root=root, task_id=TASK, attempt=1)

    def live(config, register=None):
        if register:
            register()
        return config == cfg

    def launch(config, env):
        # Substitute the native application only at this isolated test process's entry.
        return [config.command, *config.args], str(root), env

    with patch.object(model_wait, 'current_model_wait', return_value=owner), patch.object(skill_mcp, 'work_start', launch):
        try:
            while request := connection.recv():
                result, _ = mcp_task_session.call_tool(cfg, *request, timeout_sec=12, exited=lambda *_: None,
                                                       ctx=ctx, live=live)
                data = result.content
                connection.send((json.loads(data[0].text), data[1].data if len(data) == 2 else None))
        finally:
            mcp_task_session.close_context_sessions(ctx)
            connection.close()


@contextlib.contextmanager
def source(root, skill=SKILL):
    task = {'id': TASK, 'type': 'task', 'chat_id': 1, 'root_task_id': TASK, '_attempt': 1}
    task['_execution_owner'] = execution_owner_record(root, task, 'pooled')
    cfg = mcp_client.MCPServerConfig('mac_window_session', 'Preview', True, 'stdio', '', sys.executable,
                                    ['-I', '-B', str(Path(__file__).with_name('_window_preview_source.py')), str(skill)],
                                    '', '', [], task_session=True, skill='unix_computer_use', skill_revision='test')
    manager = SimpleNamespace(server_config=lambda _: cfg, is_enabled=lambda: True)
    mp = multiprocessing.get_context('spawn')
    control, remote = mp.Pipe()
    proc = mp.Process(target=_worker, args=(root, task, cfg, remote))
    proc.start()
    remote.close()

    def call(name, **args):
        control.send((name, args))
        assert control.poll(20), name
        facts, data = control.recv()
        assert facts['ok'], facts
        return facts, data

    with patch.object(mcp_client, 'get_manager', return_value=manager), patch.object(
            skill_mcp, 'bind_config', return_value=cfg) as admission:
        try:
            begin, data = call('begin', app='Export demo', window=7)
            assert data is None
            session = begin['session_id']
            assert window_preview.offered(root, TASK, 1, 1, proc.pid) == session, begin
            yield SimpleNamespace(task=task, proc=proc, call=call, session=session, manager=manager,
                                  admission=admission, cfg=cfg)
        finally:
            if proc.is_alive():
                control.send(None)
            control.close()
            proc.join(10)
            if proc.is_alive():
                proc.kill()
                proc.join()
                raise AssertionError('test session did not close')
            assert proc.exitcode == 0
            folder = window_preview.directory(root)
            if folder.exists():
                folder.rmdir()  # no socket or image left


@contextlib.contextmanager
def launcher(port):
    read, write = os.pipe()
    seen = []
    shell = DesktopApi()
    shell._background = SimpleNamespace(window=SimpleNamespace(get_current_url=lambda: f'http://127.0.0.1:{port}/'))
    shell._private_pipe = lambda: (port, lambda line: os.write(write, line) == len(line))
    thread = threading.Thread(target=lambda: seen.append(server_process._consume_launcher_pipe(
        os.fdopen(read, 'rb', buffering=0), lambda _: None)), daemon=True)
    thread.start()
    try:
        yield shell
    finally:
        os.write(write, b'quit\n')
        os.close(write)
        thread.join(2)
        assert seen == ['launcher_quit']
