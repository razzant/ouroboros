#!/usr/bin/env python3
"""Antigravity sidecar that lets Ouroboros write into an existing chat (registered on first need or explicit connect).

Antigravity launches it; argv[1] is the skill's state directory. It listens on a loopback port with a random secret
of its own launch, both named in ``antigravity_bridge.json`` there (owner-only, replaced atomically, removed on exit
while it is still this launch's). Every connection is a mutual proof (``fence.serve_connection``): the sidecar
proves the secret before the asker discloses a letter and answers only a request proved the same way, so a stale
file naming a port another program now holds discloses nothing. A request is ``{"op": "send", "conversation_id",
"text", "corr_id", "epoch", "title"}`` or ``{"op": "ping"}``. It runs ``agentapi send-message`` as an agent message
and never with ``--as-user``, so the chat records it as a system message, not as its person. It sends only a letter
carrying the Ouroboros signature, and only after the running Ouroboros watcher grants that exact letter
(``corr_id``, authority epoch, once: ``fence.granted``); with Ouroboros stopped, after Panic or with the skill off
it refuses every request. Stdlib only; the same code on macOS, Linux and Windows.
"""
import json
import os
import pathlib
import secrets
import shutil
import signal
import socket
import subprocess
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from fence import granted, serve_connection  # noqa: E402

SIGNATURE = "[Message from Ouroboros · room: "
BRIDGE_FILE = "antigravity_bridge.json"


def _agentapi():
    """``ANTIGRAVITY_AGENTAPI_EXE``, else ``agentapi`` on PATH, else the copy Antigravity installs in its own folder."""
    named = os.environ.get("ANTIGRAVITY_AGENTAPI_EXE", "").strip()
    if named:
        return named
    bundled = pathlib.Path.home() / ".gemini" / "antigravity" / "bin" / ("agentapi.exe" if os.name == "nt" else
                                                                          "agentapi")
    return shutil.which("agentapi") or str(bundled)


def handle(request, state_dir):
    if request.get("op") == "ping":
        return {"ok": True, "detail": "ready"}
    if request.get("op") != "send":
        return {"ok": False, "detail": "unknown op"}
    conv, text = str(request.get("conversation_id") or ""), str(request.get("text") or "")
    if not conv or conv.startswith("-") or not text.startswith(SIGNATURE):
        return {"ok": False, "detail": "a conversation_id and a signed Ouroboros letter are required"}
    corr_id, epoch = str(request.get("corr_id") or ""), str(request.get("epoch") or "")
    if not (corr_id and epoch and corr_id in text.split("\n", 1)[0]) or not granted(
            state_dir, {"kind": "sidecar", "session_id": conv, "corr_id": corr_id, "epoch": epoch}):
        return {"ok": False, "refused": True,
                "detail": "Ouroboros did not grant this letter (stopped, Panic, skill off or a stale request); "
                          "nothing sent"}
    argv = [_agentapi(), "send-message", f"--title={str(request.get('title') or 'Message from Ouroboros')[:120]}",
            conv, text]
    try:
        done = subprocess.run(argv, input="", capture_output=True, text=True, encoding="utf-8", errors="replace",
                              timeout=25, check=False)
    except subprocess.TimeoutExpired:
        # TimeoutExpired includes argv, and argv contains the entire letter.
        return {"ok": False, "outcome_unknown": True,
                "detail": "agentapi timed out; the letter may have arrived; not resent"}
    except OSError as exc:
        return {"ok": False, "detail": f"agentapi failed: {exc}"}
    detail = (done.stdout + done.stderr).strip()[-600:]
    return {"ok": done.returncode == 0, "detail": detail or f"exit {done.returncode}"}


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
        publish(state_dir, {"port": server.getsockname()[1], "secret": secret, "pid": os.getpid()})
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
