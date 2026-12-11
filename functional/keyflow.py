"""Pure judges for SSH logins and key files. Standard library only, no network, nothing written.

Used by ``side.py`` (the Linux guest's login check in the transport run) and by ``manual/keycheck.py`` (the manual
personal-key check). Two rules hold everywhere:

* An SSH attempt leaves the process that ran it only as a category (``CATEGORIES``), never as ssh's own text. Only
  ``auth_denied`` (OpenSSH's own public-key refusal) shows that a key is not accepted. A timeout, a network error, a
  host-key problem or anything unrecognised is ``NOT-PROVEN``, never "revoked".
* A key file is a list of lines in file order. Two equal lines are two lines: nothing is compared as a set.

``python3 -I keyflow.py selftest`` runs the judges on synthetic data.
"""
from __future__ import annotations

import base64
import hashlib
import re
import sys

PASS, FAIL, NOT_PROVEN = "PASS", "FAIL", "NOT-PROVEN"
CATEGORIES = ("ok", "auth_denied", "host_key", "network", "timeout", "other")
_NETWORK = ("connection refused", "connection timed out", "no route to host", "network is unreachable",
            "could not resolve hostname", "connection reset", "connection closed", "kex_exchange_identification",
            "broken pipe", "operation timed out")
_HOST_KEY = ("host key verification failed", "remote host identification has changed", "no matching host key",
             "host key is known", "host key for")


def classify_ssh(rc, stdout: str, stderr: str, marker: str, timed_out: bool = False) -> str:
    """One SSH attempt reduced to a category, in the process that ran it. ``ok`` needs exit 0 AND ``marker`` in the
    remote command's output; ``auth_denied`` needs a nonzero exit AND OpenSSH's own "Permission denied (...publickey
    ...)" line."""
    if timed_out or rc is None:
        return "timeout"
    out, err = str(stdout or ""), str(stderr or "").lower()
    if rc == 0:
        return "ok" if marker in out else "other"
    if "permission denied" in err and "publickey" in err:
        return "auth_denied"
    if any(word in err for word in _HOST_KEY):
        return "host_key"
    if "timed out" in err and "connection" in err:
        return "network"
    if any(word in err for word in _NETWORK):
        return "network"
    return "other"


def expect(category, wanted: str, what: str) -> tuple[str, str]:
    """``(status, problem)`` of one login against what the step needs (``ok`` or ``auth_denied``). The opposite
    answer is FAIL; anything else (timeout, network, host key, unrecognised, missing) is NOT-PROVEN."""
    if category not in CATEGORIES:
        return NOT_PROVEN, f"{what}: no recognised result ({category!r})"
    if category == wanted:
        return PASS, ""
    if {category, wanted} == {"ok", "auth_denied"}:
        return FAIL, f"{what}: expected {wanted}, the SSH server answered {category}"
    return NOT_PROVEN, f"{what}: {category}, which shows neither acceptance nor refusal by the key"


def worst(statuses) -> str:
    statuses = list(statuses)
    return FAIL if FAIL in statuses else NOT_PROVEN if NOT_PROVEN in statuses or not statuses else PASS


# -- key files -------------------------------------------------------------------------------------------------------
def key_id(line) -> str:
    """``SHA256:<base64>`` of the key blob in an authorized_keys or .pub line (as ``ssh-keygen -l`` prints it),
    whatever options precede the key type and whatever comment follows it; ``""`` when the line holds no key."""
    parts = str(line or "").split()
    for i, word in enumerate(parts[:-1]):
        if word.startswith(("ssh-", "ecdsa-", "sk-")):
            try:
                blob = base64.b64decode(parts[i + 1], validate=True)
            except ValueError:
                return ""
            return "SHA256:" + base64.b64encode(hashlib.sha256(blob).digest()).decode("ascii").rstrip("=")
    return ""


def snapshot(data: bytes) -> list:
    """Every non-blank line of a key file, in order, as ``{"line": sha256 of the stripped line, "key": key_id}``. No
    key text. A repeated line appears as many times as it is in the file."""
    out = []
    data = data[3:] if data.startswith(b"\xef\xbb\xbf") else data  # a UTF-8 BOM is not part of the first line
    for raw in data.replace(b"\r\n", b"\n").split(b"\n"):
        stripped = raw.strip(b" \t\r\n")
        if stripped:
            out.append({"line": hashlib.sha256(stripped).hexdigest(),
                        "key": key_id(stripped.decode("utf-8", "replace"))})
    return out


def _rows(snap) -> list | None:
    if not isinstance(snap, list) or not all(isinstance(r, dict) and isinstance(r.get("line"), str)
                                             and isinstance(r.get("key"), str) for r in snap):
        return None
    return [(r["line"], r["key"]) for r in snap]


def count(snap, kid: str) -> int:
    return sum(1 for _line, key in (_rows(snap) or []) if key == kid)


def judge_added(before, after, kid: str) -> list:
    """Exactly one line of key ``kid`` was added; every earlier line, repeated ones included, is still there in the same
    order."""
    b, a = _rows(before), _rows(after)
    if b is None or a is None:
        return ["the key file was not read"]
    out = []
    if any(key == kid for _l, key in b):
        out.append("the key was already in the file before it was added")
    mine = [i for i, (_l, key) in enumerate(a) if key == kid]
    if len(mine) != 1:
        out.append(f"the file holds the key {len(mine)} times after it was added, not once")
    rest = [row for i, row in enumerate(a) if i not in mine]
    if rest != b:
        out.append(f"the other lines changed: {len(b)} before, {len(rest)} besides the new key after")
    return out


def judge_removed(before, after, kid: str) -> list:
    """No line of key ``kid`` is left (a second copy of it counts); every other line, repeated ones included, is still
    there in the same order."""
    b, a = _rows(before), _rows(after)
    if b is None or a is None:
        return ["the key file was not read"]
    out = []
    if not any(key == kid for _l, key in b):
        out.append("the key was not in the file before it was removed")
    left = sum(1 for _l, key in a if key == kid)
    if left:
        out.append(f"{left} line(s) of the removed key are still in the file")
    if [row for row in a if row[1] != kid] != [row for row in b if row[1] != kid]:
        out.append("other lines changed while the key was removed")
    return out


def lines_digest(snap) -> str | None:
    """``"<lines>:<16 hex>"``: the count of lines and the first 16 hex digits of SHA-256 over their line hashes, in
    file order, joined by a newline (an empty or missing file is ``0:e3b0c44298fc1c14``). The PowerShell command in
    personal-keys.md prints the same value on Windows from the file itself, before anything changes it."""
    rows = _rows(snap)
    if rows is None:
        return None
    joined = "\n".join(line for line, _key in rows).encode("ascii")
    return f"{len(rows)}:{hashlib.sha256(joined).hexdigest()[:16]}"


def judge_digest(before: str, after, gone: str, once: str) -> list:
    """``after`` is the original file (``before``, a ``lines_digest`` taken before the round) plus exactly one line of
    key ``once`` and no line of key ``gone``: every original line, repeated ones included, unchanged and in order."""
    a = _rows(after)
    if a is None:
        return ["the key file was not read"]
    if not isinstance(before, str) or not re.fullmatch(r"\d+:[0-9a-f]{16}", before):
        return [f"the original file's digest is missing or malformed ({before!r})"]
    if not gone or not once or gone == once:
        return ["keys A and B must be two different key ids"]
    out = []
    if any(key == gone for _l, key in a):
        out.append("a line of the key that should be absent is in the file")
    mine = [i for i, (_l, key) in enumerate(a) if key == once]
    if len(mine) != 1:
        out.append(f"the key is in the file {len(mine)} times, not once")
    rest = [{"line": line, "key": key} for i, (line, key) in enumerate(a) if i not in mine and key != gone]
    if lines_digest(rest) != before:
        out.append(f"the original lines changed, disappeared or were reordered (original {before}, now "
                   f"{lines_digest(rest)} besides the key)")
    return out


def _selftest() -> int:
    def line(n: int, opts: str = "") -> bytes:
        blob = base64.b64encode(bytes([n]) * 51).decode()
        return f"{opts}ssh-ed25519 {blob} c{n}".encode()

    kid = lambda n: key_id(line(n).decode())  # noqa: E731
    base = b"\n".join([line(1), line(2), line(2)]) + b"\n"  # a repeated line counts twice
    s0 = snapshot(base)
    assert len(s0) == 3 and s0[1] == s0[2]
    s_a = snapshot(base + line(7, 'restrict ') + b"\r\n")
    assert judge_added(s0, s_a, kid(7)) == []
    assert judge_added(s0, snapshot(b"\n".join([line(1), line(2), line(7)])), kid(7))  # a duplicate dropped
    assert judge_added(s0, snapshot(base + line(7) + b"\n" + line(7)), kid(7))  # added twice
    s_ab = snapshot(base + line(7) + b"\n" + line(8) + b"\n")
    s_b = snapshot(base + line(8) + b"\n")
    assert judge_removed(s_ab, s_b, kid(7)) == []
    assert judge_removed(snapshot(base + line(7) + b"\n" + line(7) + b"\n"), snapshot(base + line(7)), kid(7))
    assert judge_removed(s_ab, snapshot(line(1) + b"\n" + line(8)), kid(7))  # a duplicate of another line lost
    d0 = lines_digest(s0)  # the original file, taken before anything changes it
    assert d0 == lines_digest(snapshot(b"\xef\xbb\xbf" + base.replace(b"\n", b"\r\n")))  # BOM and CRLF alike
    assert lines_digest(snapshot(b"")) == lines_digest([]) == "0:e3b0c44298fc1c14"  # empty or missing file
    assert judge_digest(d0, s_a, kid(8), kid(7)) == []  # add A: the original plus A once, no B
    lost_dup = snapshot(b"\n".join([line(1), line(2), line(7)]))
    assert judge_digest(d0, lost_dup, kid(8), kid(7))  # an old repeated line vanished at the first add: FAIL
    assert judge_digest(d0, snapshot(base + line(7) + b"\n" + line(7)), kid(8), kid(7))  # A twice
    assert judge_digest(d0, snapshot(line(2) + b"\n" + line(1) + b"\n" + line(2) + b"\n" + line(7)), kid(8), kid(7))
    assert judge_digest(lines_digest([]), snapshot(line(7)), kid(8), kid(7)) == []  # from an empty file
    assert judge_digest(d0, s_b, kid(7), kid(8)) == []  # final: the original plus B once, no A
    assert judge_digest(d0, snapshot(base + line(8) + b"\n" + line(7)), kid(7), kid(8))  # A left behind
    assert judge_digest(d0, snapshot(line(1) + b"\n" + line(2) + b"\n" + line(8)), kid(7), kid(8))
    assert judge_digest(d0, s_b, kid(7), kid(7)) and judge_digest("3:xyz", s_b, kid(7), kid(8))
    denied = "ouro@10.0.2.2: Permission denied (publickey,keyboard-interactive)."
    assert classify_ssh(255, "", denied, "M") == "auth_denied"
    assert classify_ssh(0, "M x", "", "M") == "ok"
    assert classify_ssh(0, "", "", "M") == "other"
    assert classify_ssh(None, "", "", "M", timed_out=True) == "timeout"
    assert classify_ssh(255, "", "ssh: connect to host h port 22: Connection refused", "M") == "network"
    assert classify_ssh(255, "", "kex_exchange_identification: Connection closed by remote host", "M") == "network"
    assert classify_ssh(255, "", "Host key verification failed.", "M") == "host_key"
    assert classify_ssh(1, "", "", "M") == "other"
    assert expect("auth_denied", "auth_denied", "A") == (PASS, "")
    assert expect("ok", "auth_denied", "A")[0] == FAIL
    for cat in ("timeout", "network", "host_key", "other", None, "raw text"):
        assert expect(cat, "auth_denied", "A")[0] == NOT_PROVEN
        assert expect(cat, "ok", "B")[0] == NOT_PROVEN
    assert worst([PASS, NOT_PROVEN]) == NOT_PROVEN and worst([NOT_PROVEN, FAIL]) == FAIL and worst([]) == NOT_PROVEN
    print("keyflow selftest ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(_selftest() if sys.argv[1:] == ["selftest"] else 2)
