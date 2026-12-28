"""One local run_script's Python client and private, sequential tool channel.

The dispatcher owns permissions, deadlines and the record of every call. This
is not a sandbox: the script can do everything its ordinary process can do.
"""

from __future__ import annotations

import contextlib
import contextvars
import json
import secrets
import socket
import threading
from pathlib import Path
from typing import Callable, Iterator

from ouroboros.tool_capabilities import unique_tool_fields
from ouroboros.utils import json_dumps_utf8, write_text_atomic

_REQUEST = 64 * 1024
_REPLY = 16 * 1024 * 1024  # room for query_data's 8 MiB and the producer's envelope

# Staged beside the program, not imported from the installation. Only the
# spawned process gets the two one-use proofs; neither goes into this file.
_CLIENT = f'_REQUEST, _REPLY = {_REQUEST}, {_REPLY}\n' + r'''
import atexit
import json
import os
import secrets
import socket
import threading


class ToolError(RuntimeError):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code = status, code


def _connect():
    port = int(os.environ.pop('OUROBOROS_SCRIPT_PORT'))
    token = os.environ.pop('OUROBOROS_SCRIPT_TOKEN').encode('ascii')
    sock = socket.create_connection(('127.0.0.1', port))
    reader = sock.makefile('rb')
    try:
        sock.sendall(token[:32] + b'\n')
        if not secrets.compare_digest(reader.readline(33), token[32:] + b'\n'):
            raise ToolError('error', 'SCRIPT_CHANNEL_ERROR', 'Tool channel authentication failed.')
    except BaseException:
        reader.close()
        sock.close()
        raise
    atexit.register(sock.close)
    atexit.register(reader.close)
    return sock, reader


_sock, _reader = _connect()
_lock = threading.Lock()
_pid = os.getpid()
_broken = False


def call(name, /, **kwargs):
    if os.getpid() != _pid:  # After fork the socket is shared, but its lock is not.
        raise ToolError('error', 'SCRIPT_CHANNEL_ERROR', 'Call tools from the script process.')
    try:
        if not isinstance(name, str):
            raise TypeError('Tool name must be a string.')
        line = json.dumps({'name': name, 'args': kwargs}, ensure_ascii=False,
                          allow_nan=False, separators=(',', ':')).encode('utf-8') + b'\n'
        if len(line) > _REQUEST:
            raise ValueError('Request exceeds %d bytes.' % _REQUEST)
    except (TypeError, ValueError, RecursionError) as exc:
        # Report the failure, never the malformed or oversized body.
        _exchange(b'{"client_error":true}\n')
        raise ToolError('error', 'TOOL_ARG_ERROR', str(exc)) from None
    reply = _exchange(line)
    if reply['status'] != 'ok':
        raise ToolError(reply['status'], reply['code'], reply['message'])
    return reply['data']


def _exchange(line):
    global _broken
    with _lock:
        if _broken:
            raise ToolError('error', 'SCRIPT_CHANNEL_ERROR', 'Tool channel closed.')
        # A partial exchange loses framing. Never pair a late answer with the next request,
        # even when the caller catches an interrupt outside the normal socket exceptions.
        _broken = True
        try:
            _sock.sendall(line)
            row = _reader.readline(_REPLY)
            if not row.endswith(b'\n'):
                raise OSError('Incomplete reply')
            reply = json.loads(row.decode('utf-8'))
            _broken = False
            return reply
        except (OSError, ValueError, RecursionError):
            raise ToolError('error', 'SCRIPT_CHANNEL_ERROR', 'Tool reply unavailable.') from None
        finally:
            if _broken:
                try:
                    _sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass  # The host may already have closed the channel.
                _sock.close()
'''


def _encode(value: dict) -> bytes:
    return json_dumps_utf8(value, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8') + b'\n'


def _read(peer: socket.socket, limit: int) -> bytes:
    # One request, then one reply; no pipelining. A makefile here holds an
    # extra socket reference and keeps a blocked recv alive on Windows.
    line = bytearray()
    while len(line) < limit:
        chunk = peer.recv(limit - len(line))
        line.extend(chunk)
        if not chunk or b'\n' in chunk:
            break
    return bytes(line)


def _request(line: bytes) -> tuple[str, dict]:
    if not line.endswith(b'\n'):
        raise ValueError('Missing end of request')
    request = json.loads(line.decode('utf-8'), object_pairs_hook=unique_tool_fields)
    if not (isinstance(request, dict) and request.keys() == {'name', 'args'}
            and isinstance(request['name'], str) and isinstance(request['args'], dict)):
        raise ValueError('Invalid tool request')
    json.dumps(request, ensure_ascii=False, allow_nan=False).encode('utf-8')  # strict on input only
    return request['name'], request['args']


class _Channel:
    def __init__(self, port: int):
        self.env = {'OUROBOROS_SCRIPT_PORT': str(port), 'OUROBOROS_SCRIPT_TOKEN': secrets.token_hex(32)}
        self.closed = threading.Event()
        self.problem = ''
        self.client_errors = 0
        self.delivery_errors = 0
        self.peer: socket.socket | None = None

    def _accept(self, listener: socket.socket) -> socket.socket | None:
        token = self.env['OUROBOROS_SCRIPT_TOKEN'].encode('ascii')
        while not self.closed.is_set():
            try:
                peer, _ = listener.accept()
            except TimeoutError:
                continue
            self.peer = peer
            if self.closed.is_set():
                peer.close()
                return None
            try:
                peer.settimeout(1)
                if secrets.compare_digest(_read(peer, 33), token[:32] + b'\n'):
                    return peer
            except OSError:
                pass  # An unrelated or stalled local connection has no authority.
            peer.close()
        return None

    def serve(self, listener, dispatch, stop):
        stage = 'accept'
        try:
            peer = self._accept(listener)
            if peer is None:
                return
            with peer:
                listener.close()
                peer.settimeout(None)
                peer.sendall(self.env['OUROBOROS_SCRIPT_TOKEN'][32:].encode('ascii') + b'\n')
                while not self.closed.is_set():
                    stage = 'request'
                    line = _read(peer, _REQUEST)
                    if not line:
                        return
                    if line == b'{"client_error":true}\n':
                        self.client_errors += 1
                        peer.sendall(b'{}\n')
                        continue
                    name, args = _request(line)
                    if (stop is not None and stop() is True) or self.closed.is_set():
                        self.problem = 'Stop or channel closure before dispatch; request not run.'
                        return
                    stage = 'dispatch'
                    reply = dispatch(name, args)
                    if reply is None:  # control belongs to the outer loop, not a client exception
                        return
                    if self.closed.is_set():
                        self.problem = self.problem or 'Tool reply pending at script exit.'
                        return
                    stage = 'reply'
                    payload = _encode(reply)
                    if len(payload) > _REPLY:
                        self.delivery_errors += 1
                        self.problem = f'Tool reply exceeds {_REPLY} bytes.'
                        payload = _encode({'status': 'error', 'code': 'SCRIPT_CHANNEL_ERROR', 'message': self.problem})
                    peer.sendall(payload)
                    if reply['status'] == 'timeout':
                        return  # do not accept requests when a previous read may still be running
        except Exception as exc:
            # Never include the request, reply or exception text in diagnostics.
            if not self.closed.is_set() or stage in ('dispatch', 'reply'):
                self.problem = self.problem or f'Script tool {stage} failed ({type(exc).__name__}).'
        finally:
            self.closed.set()
            listener.close()


@contextlib.contextmanager
def script_channel(directory: Path, dispatch: Callable[[str, dict], dict],
                   stop: Callable[[], bool | None] | None = None) -> Iterator[_Channel]:
    """The caller owns the private staging directory and the script process."""
    write_text_atomic(directory / 'ouroboros_tools.py', _CLIENT)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):  # Windows otherwise allows a second binder using SO_REUSEADDR.
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind(('127.0.0.1', 0))
        listener.listen(1)
        listener.settimeout(.1)  # close alone need not interrupt accept on another thread
        channel = _Channel(listener.getsockname()[1])
        from ouroboros.tool_custody import hold_invocation

        def serve():
            try:
                channel.serve(listener, dispatch, stop)
            finally:
                release()

        worker = threading.Thread(target=contextvars.copy_context().run, daemon=True, name='script-tools', args=(serve,))
        release = hold_invocation()  # includes the interval before a nested future is registered
        try:
            worker.start()
        except BaseException:
            release()
            raise
        try:
            yield channel
        finally:
            channel.closed.set()
            listener.close()
            peer = channel.peer
            if peer is not None:
                with contextlib.suppress(OSError):  # already closed by the script or the worker
                    peer.shutdown(socket.SHUT_RDWR)
                peer.close()
            worker.join(.25)
            if worker.is_alive():
                channel.problem = 'Script tool worker still running at channel shutdown.'
