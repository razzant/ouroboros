"""Windows hosting: the pasted-key validator and the authorized_keys writer.

The writer runs in Python for the account's own key file and in PowerShell for the administrators' file; both add one
ASCII line with CRLF unless a key with the same type and blob is present, remove exactly the listed lines, keep every
other line as its exact bytes and line end, and refuse a file with bytes UTF-8 text never holds (UTF-16). The
PowerShell half of the comparison runs on Windows only.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import pathlib
import shutil
import struct
import subprocess

import pytest

from ouroboros import win_hosting, win_hosting_script

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "win_hosting"
CLIENT_KEYS = [line for line in (FIXTURES / "client_keys.pub").read_text(encoding="ascii").splitlines() if line]
ED25519 = CLIENT_KEYS[0]


def _ssh_string(value: bytes) -> bytes:
    return struct.pack(">I", len(value)) + value


def _blob(kind: str, *parts: bytes) -> str:
    return base64.b64encode(_ssh_string(kind.encode()) + b"".join(_ssh_string(part) for part in parts)).decode()


def _reason(text: str) -> str:
    with pytest.raises(win_hosting.HostingError) as caught:
        win_hosting.validate_key(text)
    assert caught.value.code == "key_invalid" and caught.value.status == 400
    return caught.value.reason


def test_key_validator_rejects_options_multiline_nul_nonascii_and_type_mismatch():
    kind, blob = ED25519.split()[:2]
    assert _reason(f'command="/bin/sh" {kind} {blob}') == "options_prefix"
    assert _reason(f"restrict {kind} {blob}") == "options_prefix"
    assert _reason(f"from=10.0.0.1 {kind} {blob}") == "options_prefix"
    assert _reason(f"{kind} {blob}\n{kind} {blob}") == "more_than_one_line"
    assert _reason(f"{kind} {blob}\r") == "more_than_one_line"
    assert _reason(f"{kind} {blob}\x00") == "not_printable_ascii"
    assert _reason(f"{kind} {blob[:-4]}éAAA") == "not_printable_ascii"
    assert _reason(f"{kind} {'A' * 17000}") == "too_long"
    assert _reason("") == "empty"
    assert _reason(f"ssh-dss {blob}") == "unsupported_type"
    assert _reason(f"{kind} not-base64!") == "blob_invalid"
    rsa_blob = CLIENT_KEYS[-1].split()[1]
    assert _reason(f"{kind} {rsa_blob}") == "type_mismatch"
    assert _reason(kind) == "blob_missing"


def test_key_validator_accepts_supported_types():
    seen = set()
    for line in CLIENT_KEYS:
        checked = win_hosting.validate_key(line)
        assert checked["line"] == line and checked["comment_dropped"] is False
        seen.add(checked["type"])
    sk_ed = f"sk-ssh-ed25519@openssh.com {_blob('sk-ssh-ed25519@openssh.com', b'k' * 32, b'ssh:')} token"
    sk_ec = f"sk-ecdsa-sha2-nistp256@openssh.com {_blob('sk-ecdsa-sha2-nistp256@openssh.com', b'nistp256', b'q' * 65, b'ssh:')}"
    for line in (sk_ed, sk_ec):
        seen.add(win_hosting.validate_key(line)["type"])
    assert seen == set(win_hosting_script.KEY_TYPES)
    # Surrounding blanks are trimmed; a key without a comment stays one.
    bare = " ".join(ED25519.split()[:2])
    assert win_hosting.validate_key(f"  {bare}  ")["line"] == bare


def test_non_ascii_comment_is_dropped_not_rejected():
    bare = " ".join(ED25519.split()[:2])
    checked = win_hosting.validate_key(f"{bare} ноутбук Антона")
    assert checked == {"line": bare, "type": "ssh-ed25519", "comment_dropped": True}
    kept = win_hosting.validate_key(f"{bare} laptop of A")
    assert kept["line"] == f"{bare} laptop of A" and kept["comment_dropped"] is False


def _crlf(*lines: str) -> bytes:
    return "".join(f"{line}\r\n" for line in lines).encode("ascii")


_OTHERS = ('no-pty,command="echo \\"hi\\"" ' + CLIENT_KEYS[0] + " ноутбук Антона\n\n  \t\r\n# коммент\r\n"
           + CLIENT_KEYS[1] + "  ").encode("utf-8")


def test_writer_keeps_every_other_line_byte_for_byte():
    """RR2 fix 3: options, a non-ASCII comment, blank lines, mixed line ends, a UTF-8 BOM and a last line without a
    line end all stay exactly as they were; the added key follows on its own CRLF line."""
    new = CLIENT_KEYS[2]
    for data in (_OTHERS, b"\xef\xbb\xbf" + _OTHERS, _OTHERS + b"\n", b"\n\n"):
        written = win_hosting.normalise_keys(data, add=new)
        tail = b"" if data.endswith(b"\n") else b"\r\n"
        assert written["changed"] and written["data"] == data + tail + new.encode("ascii") + b"\r\n", data
        assert written["added_sha"] == hashlib.sha256(new.encode("ascii")).hexdigest() and not written["created"]
        back = win_hosting.normalise_keys(written["data"], remove_sha={written["added_sha"]})
        assert back["data"] == data + tail and back["removed"] == 1
    created = win_hosting.normalise_keys(None, add=new)
    assert created["data"] == _crlf(new) and created["created"] is True
    assert win_hosting.key_file_lines(b"a\r\nb\nc") == [b"a\r\n", b"b\n", b"c"]


@pytest.mark.parametrize("data", [b"\xff\xfe" + _crlf(ED25519).decode().encode("utf-16-le"),
                                  b"\xfe\xff" + _crlf(ED25519).decode().encode("utf-16-be"),
                                  _crlf(ED25519).decode().encode("utf-16-le"),
                                  b"\xff\xfe" + "ключ".encode("utf-16-le"), b"x" * ((1 << 20) + 1)],
                         ids=["utf16le-bom", "utf16be-bom", "utf16le-bomless", "utf16-no-nul", "over-limit"])
def test_writer_refuses_a_file_it_could_not_keep(data):
    """RR2 fix 3: a file whose lines cannot be kept as bytes is refused, never re-encoded; the add and the remove
    alike."""
    with pytest.raises(ValueError):
        win_hosting.normalise_keys(data, add=CLIENT_KEYS[2])
    with pytest.raises(ValueError):
        win_hosting.normalise_keys(data, remove_sha={win_hosting.line_sha256(ED25519)})
    with pytest.raises(ValueError):
        win_hosting.normalise_keys(None, add="ssh-ed25519 AAAA ключ")


def test_writer_dedupes_by_type_and_blob_and_removes_only_the_listed_lines():
    kind, blob = CLIENT_KEYS[0].split()[:2]
    existing = f"{kind} {blob} old-label\n".encode("ascii")
    same_key = win_hosting.normalise_keys(existing, add=f"{kind} {blob} new-label")
    assert same_key["changed"] is False and same_key["data"] is None and same_key["added_sha"] == ""
    removal = win_hosting.normalise_keys(_crlf(CLIENT_KEYS[0], CLIENT_KEYS[1]),
                                         remove_sha={win_hosting.line_sha256(CLIENT_KEYS[1])})
    assert removal["changed"] and removal["data"] == _crlf(CLIENT_KEYS[0]) and removal["removed"] == 1
    emptied = win_hosting.normalise_keys(_crlf(CLIENT_KEYS[1]), remove_sha={win_hosting.line_sha256(CLIENT_KEYS[1])})
    assert emptied["data"] == b"" and emptied["changed"] and emptied["empty"]
    # Case matters for the type, as in sshd: an upper-case type is another line.
    upper = win_hosting.normalise_keys(f"SSH-ED25519 {blob}\n".encode("ascii"), add=f"{kind} {blob}")
    assert upper["data"] == f"SSH-ED25519 {blob}\n".encode("ascii") + _crlf(f"{kind} {blob}")


_WRITER_CASES = {
    "others": _OTHERS,
    "utf8_bom_lf": b"\xef\xbb\xbf" + f"{CLIENT_KEYS[0]}\n\n".encode("ascii"),
    "utf16le_bom": b"\xff\xfe" + f"{CLIENT_KEYS[0]}\r\n".encode("utf-16-le"),
    "utf16le_bomless": f"{CLIENT_KEYS[0]}\r\n{CLIENT_KEYS[1]}".encode("utf-16-le"),
    "duplicate": f"{CLIENT_KEYS[2]} label\n".encode("ascii"),
    "absent": None,
}


def _ps_writer(path: pathlib.Path, add: str) -> int:
    exe = win_hosting.windows_paths()["powershell"]
    script = ("$ErrorActionPreference = 'Stop'\n" + win_hosting_script.WRITE_PS + win_hosting_script.KEYS_PS + "\n"
              + f"$r = Update-KeysFile {win_hosting_script.ps_quote(str(path))} {win_hosting_script.ps_quote(add)} @()\n")
    return subprocess.run([exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand",
                           win_hosting_script.ps_encoded(script)], capture_output=True, timeout=60,
                          stdin=subprocess.DEVNULL).returncode


def _python_writer(data: bytes | None, add: str) -> bytes | None:
    """What the Python writer leaves on disk; the file as it was when it refuses."""
    try:
        written = win_hosting.normalise_keys(data, add=add)
    except ValueError:
        return data
    return written["data"] if written["changed"] else data


@pytest.mark.skipif(os.name != "nt", reason="the PowerShell writer runs on Windows only; the Python half runs everywhere")
def test_python_and_ps_writer_agree_on_fixtures(tmp_path):
    for name, data in _WRITER_CASES.items():
        target = tmp_path / name / "authorized_keys"
        target.parent.mkdir()
        if data is not None:
            target.write_bytes(data)
        code = _ps_writer(target, CLIENT_KEYS[2])
        on_disk = target.read_bytes() if target.exists() else None
        assert on_disk == _python_writer(data, CLIENT_KEYS[2]), name
        assert (code != 0) == name.startswith("utf16"), (name, code)
        assert not (target.parent / ".ouroboros-keys.lock").exists(), name  # the lock goes with its holder


@pytest.mark.skipif(os.name != "nt", reason="the PowerShell lock runs on Windows only")
def test_one_key_file_writer_at_a_time_across_python_and_powershell(tmp_path):
    """RR2 fix 3: while another writer holds the lock file beside a key file open, ``Lock-KeysFile`` waits and then
    refuses; once it is free the lock is taken, and the lock file goes when its holder closes it."""
    lock = tmp_path / ".ouroboros-keys.lock"
    take = (win_hosting_script.KEYS_PS + f"\n$l = Lock-KeysFile {win_hosting_script.ps_quote(str(tmp_path / 'authorized_keys'))} 1"
            "\n$l.Dispose()\n[Console]::Out.Write('taken')\n")
    argv = [win_hosting.windows_paths()["powershell"], "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-EncodedCommand", win_hosting_script.ps_encoded(take)]
    with open(lock, "a+b"):  # as the Python writer's lock holds it: shared for reading and writing, never deleting
        busy = subprocess.run(argv, capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
    assert busy.returncode != 0 and b"another Ouroboros" in busy.stderr
    free = subprocess.run(argv, capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
    assert free.returncode == 0 and free.stdout == b"taken" and not lock.exists()


def test_the_python_lock_waits_while_another_writer_holds_its_file(tmp_path, monkeypatch):
    """RR2 fix 3: an open of the lock file refused while PowerShell holds it unshared is waited out like a held lock,
    within the same 30 seconds."""
    from ouroboros import win_hosting_setup as hosting_setup

    real, refused = os.open, []

    def open_(path, *args, **kwargs):
        if str(path).endswith(".ouroboros-keys.lock") and len(refused) < 2:
            refused.append(path)
            raise PermissionError(13, "sharing violation")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(hosting_setup.os, "open", open_)
    with hosting_setup._keys_file_lock({"sid": "S-1-5-21-11-22-33-1104", "profile": str(tmp_path)}):
        held = True
    assert held and len(refused) == 2


def test_python_writer_cases_are_stable():
    # The cases the PowerShell comparison uses, fixed here on every platform.
    outcomes = {name: _python_writer(data, CLIENT_KEYS[2]) for name, data in _WRITER_CASES.items()}
    assert outcomes["duplicate"] == _WRITER_CASES["duplicate"]
    assert outcomes["absent"] == _crlf(CLIENT_KEYS[2])
    assert outcomes["utf16le_bomless"] == _WRITER_CASES["utf16le_bomless"]  # refused, as it was
    assert outcomes["others"] == _OTHERS + b"\r\n" + _crlf(CLIENT_KEYS[2])
    assert json.dumps({name: value is None for name, value in outcomes.items()}, sort_keys=True)


def test_host_key_fingerprints_read_from_pub_files(tmp_path):
    # Expected values are what `ssh-keygen -lf` printed for these fixture files.
    expected = {"ssh_host_ed25519_key.pub": "SHA256:00lGyKOqwgve88gJDAvoyWMEL/J/JvcBziWvCnhilAs",
                "ssh_host_ecdsa_key.pub": "SHA256:rbfviTMI9L6YatIjUmsFI0HUQmqX8HvvwrFfPVadc9A"}
    for name, fingerprint in expected.items():
        assert win_hosting.fingerprint((FIXTURES / name).read_text(encoding="ascii")) == fingerprint
        shutil.copy(FIXTURES / name, tmp_path / name)
    (tmp_path / "ssh_host_rsa_key").write_text("private part is never read", encoding="ascii")
    (tmp_path / "ssh_host_broken_key.pub").write_text("ssh-ed25519 !!!", encoding="ascii")
    found = win_hosting.host_fingerprints(str(tmp_path))
    assert sorted(found) == sorted(expected.values())
    assert win_hosting.host_fingerprints(str(tmp_path / "absent")) is None


_USER, _OTHER = win_hosting.sid_bytes("S-1-5-21-11-22-33-1104"), win_hosting.sid_bytes("S-1-5-21-11-22-33-1105")
_OWNER_RIGHTS, _ADMINS = win_hosting.sid_bytes("S-1-3-4"), win_hosting.sid_bytes("S-1-5-32-544")
_FULL, _WRITE, _READ = 0x1F01FF, 0x120116, 0x1200A9


def _acl(*entries):  # (ACE type, access mask, SID) as Windows lays them out
    body = b"".join(struct.pack("<BBHI", kind, 0, 8 + len(sid), mask) + sid for kind, mask, sid in entries)
    return struct.pack("<BBHHH", 2, 0, 8 + len(body), len(entries), 0) + body


@pytest.mark.parametrize("owner,acl,problem", [
    (_USER, _acl((0, _FULL, _OWNER_RIGHTS)), ""),  # what restrict_to_owner writes: Owner Rights is the owner
    (_ADMINS, _acl((0, _FULL, _OWNER_RIGHTS), (0, _READ, _USER)), ""),
    (_USER, _acl((0, _READ, _OTHER), (0, _FULL, _USER)), ""),  # a read grant is fine
    (_USER, _acl((1, _WRITE, _OTHER), (0, _FULL, _USER)), ""),  # a deny entry only takes access away
    (_USER, _acl((0, _WRITE, _OTHER)), "another account may write"),
    (_OTHER, _acl((0, _FULL, _OWNER_RIGHTS)), "owned by another account"),
    (_USER, _acl((5, _FULL, _USER)), "does not read"),
    (_USER, _acl((0, _READ, _OTHER))[:17], "could not be read"),  # one byte of the SID present
    (_USER, _acl((0, _READ, _OTHER))[:30], "could not be read"),  # an entry running past the list
    (_USER, _acl((0, _READ, _OTHER))[:8] + struct.pack("<BBHI", 0, 0, 4, _READ), "could not be read"),
    (_USER, b"\x02\x00\x08\x00\x01\x00\x00\x00", "could not be read"),  # one entry announced, none present
], ids=["owner-rights", "admins-owner", "other-read", "foreign-deny", "other-write", "foreign-owner", "object-entry",
        "one-sid-byte", "entry-past-list", "short-entry", "missing-entry"])
def test_key_file_custody_reads_bounded_entries_and_owner_rights(owner, acl, problem):
    """Carbon C5: the key file's access list is read by the one bounded reader the private files use; a cut list is
    a stated problem (never an exception or a cut SID compared), and Owner Rights speaks for the trusted owner."""
    found = win_hosting.keys_file_problem(owner, acl, _USER)
    assert (problem in found) if problem else found == ""


def test_one_parser_reads_an_active_entry_for_readiness_and_dedupe():
    """Astra A17: an active entry is options, type, base64 and comment, read by one parser; a line without a
    comment is a key and a commented-out line is not, for readiness and for the writer's duplicate check."""
    kind, blob = ED25519.split()[:2]
    bare = f"{kind} {blob}"
    assert win_hosting.parse_key_entry(bare) == {"options": "", "type": kind, "blob": blob, "comment": ""}
    assert win_hosting.parse_key_entry(f"# {ED25519}") is None and win_hosting.parse_key_entry(" \t") is None
    options = 'from="10.0.0.1, 10.0.0.2",command="echo \\"a b\\""'
    assert win_hosting.parse_key_entry(f"{options} {bare} laptop") == {
        "options": options, "type": kind, "blob": blob, "comment": "laptop"}
    assert win_hosting.parse_key_entry(f'command="unterminated {bare}') is None
    assert win_hosting.parse_key_entry(f"{kind}") is None and win_hosting.parse_key_entry(f"{kind} !!!") is None
    for present in (bare, f"{options} {bare} laptop", f"no-pty {bare}"):
        assert win_hosting.normalise_keys(_crlf(present), add=ED25519)["changed"] is False, present
    commented = win_hosting.normalise_keys(_crlf(f"# {ED25519}"), add=ED25519)
    assert commented["changed"] is True and commented["data"] == _crlf(f"# {ED25519}", ED25519)


_KEY_ID_LINES = [ED25519, " ".join(ED25519.split()[:2]), f"# {ED25519}", "", f'no-pty,from="a b" {ED25519}',
                 f'command="x {ED25519}', f"SSH-ED25519 {ED25519.split()[1]}"]


@pytest.mark.skipif(os.name != "nt", reason="Astra A17: the PowerShell key parser runs on Windows only")
def test_ps_key_id_agrees_with_the_python_parser():
    exe = win_hosting.windows_paths()["powershell"]
    lines = ", ".join(win_hosting_script.ps_quote(line) for line in _KEY_ID_LINES)
    script = (win_hosting_script.KEYS_PS + "\n" + f"$ids = @(@({lines}) | ForEach-Object {{ Get-KeyId $_ }})\n"
              + "[Console]::Out.Write((ConvertTo-Json -InputObject $ids -Compress))\n")
    done = subprocess.run([exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand",
                           win_hosting_script.ps_encoded(script)], check=True, capture_output=True, timeout=60,
                          stdin=subprocess.DEVNULL)
    expected = [f"{entry['type']} {entry['blob']}" if (entry := win_hosting.parse_key_entry(line)) else ""
                for line in _KEY_ID_LINES]
    assert json.loads(done.stdout) == expected


def test_a_key_file_over_the_read_limit_is_refused_not_rewritten(tmp_path):
    """Astra A14: a key file larger than the 1 MiB that is read is never replaced by its first MiB."""
    from ouroboros import win_hosting_setup as hosting_setup

    folder = tmp_path / ".ssh"
    folder.mkdir()
    big = _crlf(CLIENT_KEYS[1]) * ((1 << 20) // len(CLIENT_KEYS[1]) + 2)
    (folder / "authorized_keys").write_bytes(big)
    account = {"sid": "S-1-5-21-11-22-33-1104", "profile": str(tmp_path)}
    assert "error" in win_hosting.read_user_keys(account)
    with pytest.raises(win_hosting.HostingError) as refused:
        hosting_setup._write_user_key(account, ED25519)
    assert refused.value.code == "keys_unreadable" and "1 MiB" in refused.value.message
    assert "1 MiB" in hosting_setup._remove_user_keys(account, [win_hosting.line_sha256(CLIENT_KEYS[1])])
    assert (folder / "authorized_keys").read_bytes() == big


_SYSTEM_SID = win_hosting.sid_bytes("S-1-5-18")


@pytest.mark.parametrize("owner,acl,accepted", [
    (_ADMINS, _acl((0, _FULL, _SYSTEM_SID), (0, _FULL, _ADMINS), (0, _READ, _USER)), True),  # what the bootstrap creates
    (_USER, _acl((0, _FULL, _SYSTEM_SID), (0, _FULL, _ADMINS), (0, _READ, _USER)), False),  # pre-created by the account
    (_OTHER, _acl((0, _FULL, _SYSTEM_SID), (0, _FULL, _ADMINS)), False),
    (_ADMINS, _acl((0, _FULL, _ADMINS), (0, 0x2, _USER)), False),  # the account may write it
    (_ADMINS, _acl((0, _FULL, _ADMINS), (0, 0x4, _USER)), False),  # or append to it
    (_ADMINS, _acl((0, _FULL, _ADMINS), (0, _WRITE, _OTHER)), False),
    (_ADMINS, None, False),  # a null DACL lets every account in
    (_ADMINS, _acl((0, _READ, _USER))[:17], False),
    (_ADMINS, _acl((5, _FULL, _ADMINS)), False),  # an entry type this check does not read
    (_ADMINS, _acl((0, _FULL, _OWNER_RIGHTS), (1, _FULL, _OTHER)), True),
], ids=["bootstrap", "user-owned", "other-owned", "user-write", "user-append", "other-write", "null-dacl", "cut",
        "object-entry", "owner-rights-and-deny"])
def test_result_custody_accepts_only_a_file_an_elevated_process_created(owner, acl, accepted):
    """Astra A2, Neon N2: the elevated result is trusted only when Administrators own it (only an elevated process
    can name them owner) and no one but SYSTEM, Administrators or the owner may change it."""
    from ouroboros import win_hosting_setup as hosting_setup

    found = hosting_setup.result_custody_problem(owner, acl)
    assert (found == "") is accepted, found
