#!/usr/bin/env python3
"""Antigravity sidecar that lets Ouroboros write into an existing chat (registered on first need or explicit connect).

Antigravity launches it; argv[1] is the skill's state directory. It listens on a loopback port with a random secret
of its own launch, both named in ``antigravity_bridge.json`` there with its ``PROTOCOL`` (owner-only, replaced
atomically, removed on exit while it is still this launch's). Every connection is a mutual proof
(``fence.serve_connection``): the sidecar proves the secret before the asker discloses a letter and answers only a
request proved the same way, so a stale file naming a port another program now holds discloses nothing. A request is
``{"op": "send", "conversation_id", "text", "corr_id", "epoch", "title", "protocol"}``, ``{"op": "verify",
"conversation_id", "epoch", "protocol"}`` or ``{"op": "ping"}``, whose answer names this launch's ``PROTOCOL``: an
update replaces this file, never the process Antigravity already runs, so the skill and the watcher refuse a launch
that answers with another protocol until Antigravity starts its sidecars again.

It runs ``agentapi send-message`` as an agent message and never with ``--as-user``, so the chat records it as a system
message, not as its person. It sends only a letter carrying the Ouroboros signature, and only after the running
Ouroboros watcher grants that exact letter (``corr_id``, authority epoch, protocol, once: ``_grant``); with
Ouroboros stopped, after Panic or with the skill off it refuses every request. ``verify`` asks ``agentapi
get-conversation-metadata`` whether one exact id is a root chat this Antigravity knows, on the watcher's grant too:
``root_conversation``, ``not_a_root_chat`` when the metadata names a parent, another root or a depth above 0, else
``root_unconfirmed``. A grant may name this installation's scope marker (``OURO_INSTALL_SCOPE_<32 hex>=1``, no secret
in it), which only the ``agentapi`` launch it permits carries, so Panic ends that launch as it ends the host's other
children. Neither Antigravity nor this sidecar carries it. Where the installation has no marker, or Panic cannot read
one there (Windows, some macOS processes), Panic only refuses the next grant and a running launch ends at its own
timeout.

Antigravity names its own executable in ``ANTIGRAVITY_AGENTAPI_EXE``, which takes ``agentapi`` as its first argument;
the ``agentapi`` wrapper on PATH, or the one Antigravity installs in its folder, adds that word itself. On Windows a
``.cmd`` or ``.bat`` wrapper is never launched (``cmd_wrapper``): ``cmd.exe`` would re-read the letter as commands.
One launch per request, never repeated, and one request at a time: a ping that comes meanwhile waits
(``fence.Silent``). An answer carries only an outcome, a code and the launch's mode, never the program's output, its
arguments or an exception's words. A launch that did not start (``Popen`` refused it or an argument it cannot pass,
such as U+0000) sent nothing; after it started, only a confirmed receipt (``response.sendMessage`` naming the exact
chat and holding the whole letter) is ``accepted``, and any other end (an exit code, a signal, a timeout, an
unreadable or different receipt) is ``unknown``. Stdlib only; the same code on macOS, Linux and Windows.
"""
import contextlib
import json
import os
import pathlib
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fence import ask, serve_connection  # noqa: E402

PROTOCOL = 2  # lib/antigravity.py's SIDECAR_PROTOCOL (a test keeps them equal)
SIGNATURE = "[Message from Ouroboros · room: "
BRIDGE_FILE = "antigravity_bridge.json"
SEND_TIMEOUT_SEC = 25
VERIFY_TIMEOUT_SEC = 15
_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9-]{0,127}")  # an exact chat id, never an option
_SCOPE = re.compile(r"OURO_INSTALL_SCOPE_[0-9a-f]{32}")  # ouroboros/process_census.py's minted installation marker


def _windows():
    return os.name == "nt"


def _wrapper(path):
    """A Windows ``.cmd``/``.bat`` file, which ``cmd.exe`` runs, re-reading its arguments as commands."""
    return _windows() and os.path.splitext(str(path))[1].lower() in (".cmd", ".bat")


def _agentapi():
    """``(argv prefix, mode)`` for one ``agentapi`` subcommand; a wrapper on PATH gives way to the bundled one."""
    named = os.environ.get("ANTIGRAVITY_AGENTAPI_EXE", "").strip()
    if named:
        return [named, "agentapi"], "exe"
    found = shutil.which("agentapi")
    if found and not _wrapper(found):
        return [found], "path"
    bundled = pathlib.Path.home() / ".gemini" / "antigravity" / "bin" / ("agentapi.exe" if _windows() else "agentapi")
    return [str(bundled)], "bundled"


def _grant(state_dir, request):
    """The watcher's grant of ``request`` (``fence.ask``) as the environment entries the launch it permits adds: only
    a well-formed installation marker of the answer, never anything of the request; None when not granted."""
    answer = ask(state_dir, {**request, "op": "grant"})
    if answer.get("ok") is not True:
        return None
    scope = answer.get("scope")
    return {k: v for k, v in scope.items() if _SCOPE.fullmatch(str(k)) and v == "1"} if isinstance(scope, dict) else {}


def _run(argv, timeout, scope):
    """``(code, stdout)``, with ``stdout`` None when nothing started: ``launch_failed`` (``Popen`` refused the launch
    or an argument) or ``cmd_wrapper``. Else ``code`` is ``exit_<n>``, ``signal_<n>``, ``timeout`` or ``unread``: only
    ``Popen`` is the launch, and everything after it is an outcome of a started program, which ends reaped."""
    if _wrapper(argv[0]):
        return "cmd_wrapper", None
    try:
        proc = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                env={**os.environ, **scope})
    except (OSError, ValueError):  # not there, not permitted, or an argument it cannot pass (U+0000): nothing ran
        return "launch_failed", None
    try:
        out, _ = proc.communicate(timeout=timeout)
    except BaseException as exc:  # noqa: BLE001 - its words may hold the letter: only the kind is kept
        with contextlib.suppress(OSError):  # it may have ended meanwhile: it is reaped all the same
            proc.kill()
        with contextlib.suppress(Exception):
            proc.communicate(timeout=5)
        if not isinstance(exc, Exception):  # the sidecar's own end (SIGTERM) goes on after the launch is reaped
            raise
        return ("timeout" if isinstance(exc, subprocess.TimeoutExpired) else "unread"), b""
    return (f"signal_{-proc.returncode}" if proc.returncode < 0 else f"exit_{proc.returncode}"), out or b""


def _response(out, key):
    """Read one complete JSON response, never a matching fragment from mixed output."""
    try:
        body = json.loads(out.decode("utf-8"))
        found = body["response"][key]
    except (ValueError, LookupError, TypeError, RecursionError):
        return {}
    return found if isinstance(found, dict) and not body.get("error") else {}


def _accepted(out, conv, text):
    """The receipt names the exact chat and its ``content`` (a string) holds the whole letter."""
    sent = _response(out, "sendMessage")
    return sent.get("recipientId") == conv and sent.get("content") == text


def _root(out, conv):
    """``root_conversation`` when the metadata in its observed form names ``conv`` as a root chat (its own root, an
    empty parent and the integer depth 0); ``not_a_root_chat`` when it names another root, a parent or a depth above
    0; else ``root_unconfirmed``: an answer that is not that form (missing or differently typed fields, mixed output,
    an error) proves neither."""
    meta = _response(out, "conversationMetadata").get("metadata")
    meta = meta if isinstance(meta, dict) else {}
    root, parent, depth = meta.get("rootConversationId"), meta.get("parentConversationId"), meta.get("nestingDepth")
    if root == conv and parent == "" and type(depth) is int and depth == 0:
        return "root_conversation"
    nested = (type(depth) is int and depth > 0) or any(
        isinstance(value, str) and value != conv and _ID.fullmatch(value) for value in (root, parent))
    return "not_a_root_chat" if nested else "root_unconfirmed"


def handle(request, state_dir):
    op = request.get("op")
    if op == "ping":
        return {"ok": True, "detail": "ready", "protocol": PROTOCOL}
    if op not in ("send", "verify"):
        return {"ok": False, "detail": "unknown op"}
    conv, text = str(request.get("conversation_id") or ""), str(request.get("text") or "")
    corr_id, epoch = str(request.get("corr_id") or ""), str(request.get("epoch") or "")
    refused = {"ok": False, "refused": True, "outcome": "not_started", "code": "refused"}
    if request.get("protocol") != PROTOCOL or not _ID.fullmatch(conv) or not epoch:
        return refused
    prefix, mode = _agentapi()
    if op == "verify":
        scope = _grant(state_dir, {"kind": "verify", "session_id": conv, "epoch": epoch, "protocol": PROTOCOL})
        if scope is None:
            return refused
        code, out = _run(prefix + ["get-conversation-metadata", conv], VERIFY_TIMEOUT_SEC, scope)
        found = _root(out, conv) if code == "exit_0" else code
        return {"ok": found == "root_conversation", "code": found, "mode": mode}
    if not (text.startswith(SIGNATURE) and corr_id and corr_id in text.split("\n", 1)[0]):
        return refused
    scope = _grant(state_dir, {"kind": "sidecar", "session_id": conv, "corr_id": corr_id, "epoch": epoch,
                               "protocol": PROTOCOL})
    if scope is None:
        return refused
    title = str(request.get("title") or "Message from Ouroboros")[:120]
    code, out = _run(prefix + ["send-message", f"--title={title}", conv, text], SEND_TIMEOUT_SEC, scope)
    if out is None:
        return {"ok": False, "outcome": "not_started", "code": code, "mode": mode}
    if code == "exit_0" and _accepted(out, conv, text):
        return {"ok": True, "outcome": "accepted", "code": code, "mode": mode}
    return {"ok": False, "outcome": "unknown", "code": "unconfirmed" if code == "exit_0" else code, "mode": mode}


def publish(state_dir, live):
    """Replace ``antigravity_bridge.json`` atomically with a file private from its creation."""
    tmp = state_dir / f"{BRIDGE_FILE}.{os.getpid()}.{secrets.token_hex(4)}.tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(live, stream)
        os.replace(tmp, state_dir / BRIDGE_FILE)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def withdraw(state_dir, secret):
    """Remove the file only while it still names this launch (a newer launch's file stays)."""
    path = state_dir / BRIDGE_FILE
    try:
        if json.loads(path.read_text(encoding="utf-8")).get("secret") == secret:
            path.unlink()
    except (OSError, ValueError, AttributeError):
        pass


def serve(state_dir):
    state_dir.mkdir(parents=True, exist_ok=True)
    secret = secrets.token_hex(32)
    server = socket.create_server(("127.0.0.1", 0))
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        publish(state_dir, {"port": server.getsockname()[1], "secret": secret, "pid": os.getpid(),
                            "protocol": PROTOCOL})
        while True:
            conn, _ = server.accept()
            with conn:
                try:
                    serve_connection(conn, secret, lambda request: handle(request, state_dir), 30)
                except (OSError, ValueError):
                    pass
    finally:
        withdraw(state_dir, secret)
        server.close()


if __name__ == "__main__":
    serve(pathlib.Path(sys.argv[1]))
