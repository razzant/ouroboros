"""Shared by the hooks, which run outside Ouroboros (stdlib only, copied with them to the state directory).

``ask(state_dir, request)`` is the hooks' only permission to act: one request to the skill's watcher, answered live
by the running Ouroboros server. The watcher listens on a loopback port named, with a random per-epoch secret, in
``authority.json`` (owner-only, in the state directory); the same code works on any platform and for any length of
folder path. It grants one exact letter (its ``corr_id``) of its current authority epoch, only while this
installation runs, its owner has not pressed Panic and the skill is on. No answer within the timeout, no listening
watcher, a stale epoch or secret, or any refusal means the hook does nothing on the skill's behalf; a file's age is
never authority.

Every loopback exchange here (the watcher's, and the Antigravity sidecar's through ``exchange``/``serve_connection``)
is mutual and never carries the secret: the listener first proves it holds the secret over a fresh nonce of the
asker's, and only then does the asker send its request, proved over the listener's nonce and the request's exact
bytes. A file naming a port that another program took over after a restart is answered by nobody who can prove it,
so that program learns nothing and is believed in nothing (``NotDisclosed``); a listener that took the connection
and proved nothing before the timeout is ``Silent`` (the sidecar answers one connection at a time).
"""
import hashlib
import hmac
import json
import pathlib
import re
import secrets
import socket

AUTHORITY_FILE = "authority.json"
ASK_TIMEOUT_SEC = 3.0  # Cursor waits for its stop hook; Ouroboros's Panic never waits for this
MAX_LINE = 262144  # one JSON line: a 16000-character letter, its signature and JSON escapes fit
_NONCE = re.compile(r"[0-9a-f]{32}")
# The same pattern as lib/common.py's _SECRET_RE (a test keeps them equal).
_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_-]{16,}|xox[a-z]-[A-Za-z0-9-]{10,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
    r"|(?i:(?:api[_-]?key|token|secret|password|authorization)\s*[:=]\s*)\S{8,})")


class NotDisclosed(Exception):
    """Nothing of the request left this process: no listener, or one that could not prove the secret."""


class Silent(NotDisclosed):
    """A listener took the connection but proved nothing within the timeout: still busy with an earlier one, or a
    program that never will; nothing of the request left either way."""


def _proof(secret, *parts):
    return hmac.new(str(secret).encode("utf-8"), "|".join(parts).encode("utf-8"), hashlib.sha256).hexdigest()


def _digest(value):
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("ascii")).hexdigest()


def write_line(stream, value):
    stream.write((json.dumps(value, ensure_ascii=True) + "\n").encode("ascii"))
    stream.flush()


def read_line(stream):
    line = stream.readline(MAX_LINE + 1)
    if not line.endswith(b"\n") or len(line) > MAX_LINE:
        raise ValueError("no complete line")
    value = json.loads(line.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError("not a JSON object")
    return value


def prove(secret, hello):
    """The listener's answer to an asker's first line: ``(reply, asker_nonce, listener_nonce)``, or ``None`` for the
    reply when the line is no hello."""
    theirs = str(hello.get("hello") or "") if isinstance(hello, dict) else ""
    if not secret or not _NONCE.fullmatch(theirs):
        return None, "", ""
    mine = secrets.token_hex(16)
    return {"nonce": mine, "proof": _proof(secret, "listener", theirs, mine)}, theirs, mine


def proven_request(secret, asker_nonce, listener_nonce, line):
    """The request the asker proved on this connection, else None."""
    request = line.get("request") if isinstance(line, dict) else None
    if not secret or not isinstance(request, dict) or not hmac.compare_digest(
            str(line.get("proof") or ""), _proof(secret, "asker", asker_nonce, listener_nonce, _digest(request))):
        return None
    return request


def exchange(port, secret, request, timeout):
    """Send one request to the loopback listener on ``port`` once it proved ``secret``; its answer (a dict).
    ``NotDisclosed`` before anything left: no listener, or one that cannot prove it (``Silent``: none in time). After
    the request left, OSError or ValueError mean an unknown outcome."""
    mine = secrets.token_hex(16)
    try:
        if not (type(port) is int and 0 < port < 65536 and secret):
            raise ValueError("no live listener is named")
        conn = socket.create_connection(("127.0.0.1", port), timeout=timeout)
    except (OSError, ValueError) as exc:
        raise NotDisclosed(str(exc)) from None
    with conn:
        conn.settimeout(timeout)
        with conn.makefile("rwb") as stream:
            try:
                write_line(stream, {"hello": mine})
                answer = read_line(stream)
            except socket.timeout:
                raise Silent(f"no proof from port {port} within {timeout:g} s") from None
            except (OSError, ValueError) as exc:
                raise NotDisclosed(f"no proof from port {port}: {exc}") from None
            theirs = str(answer.get("nonce") or "")
            if not _NONCE.fullmatch(theirs) or not hmac.compare_digest(
                    str(answer.get("proof") or ""), _proof(secret, "listener", mine, theirs)):
                raise NotDisclosed(f"the program on port {port} is not this installation's listener")
            write_line(stream, {"request": request, "proof": _proof(secret, "asker", mine, theirs, _digest(request))})
            return read_line(stream)


def serve_connection(conn, secret, handle, timeout):
    """The listener's side of one blocking connection: prove first, then answer one proven request with
    ``handle(request)``; an unproven request is answered with a refusal and never handled."""
    conn.settimeout(timeout)
    with conn.makefile("rwb") as stream:
        reply, theirs, mine = prove(secret, read_line(stream))
        if reply is None:
            return
        write_line(stream, reply)
        request = proven_request(secret, theirs, mine, read_line(stream))
        write_line(stream, handle(request) if request is not None else
                   {"ok": False, "detail": "not this installation's request"})


def ask(state_dir, request, timeout=ASK_TIMEOUT_SEC):
    """The watcher's answer as a dict; ``{"ok": False, ...}`` for no answer, so callers fail closed."""
    try:
        live = json.loads((pathlib.Path(state_dir) / AUTHORITY_FILE).read_text(encoding="utf-8"))
        return exchange(int(live["port"]), str(live["secret"]), request, timeout)
    except (NotDisclosed, OSError, ValueError, KeyError, TypeError) as exc:
        return {"ok": False, "detail": f"the Ouroboros watcher did not answer: {exc}"}


def granted(state_dir, request, timeout=ASK_TIMEOUT_SEC):
    return ask(state_dir, {**request, "op": "grant"}, timeout).get("ok") is True


def redact(text, limit):
    clean = _SECRET_RE.sub("[redacted]", str(text or ""))
    return clean if len(clean) <= limit else clean[:limit] + f" [... {len(clean) - limit} more chars]"
