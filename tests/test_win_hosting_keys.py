"""Windows hosting: the pasted-key validator and the normalising authorized_keys writer.

The writer runs in Python for the account's own key file and in PowerShell for the administrators' file; both read
UTF-8 (with or without BOM) and UTF-16 (with or without BOM), drop blank lines, compare keys by (type, blob), append
a missing key, and write ASCII with CRLF line ends and a final newline. The PowerShell half of the comparison runs
on Windows only.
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


def test_normalising_writer_handles_utf8_bom_utf16_bomless_utf16_crlf_lf():
    first, second = CLIENT_KEYS[0], CLIENT_KEYS[1]
    text_lf = f"{first}\n\n{second}\n"
    variants = {
        "utf8_lf": text_lf.encode("ascii"),
        "utf8_crlf": text_lf.replace("\n", "\r\n").encode("ascii"),
        "utf8_bom": b"\xef\xbb\xbf" + text_lf.encode("ascii"),
        "utf16le_bom": b"\xff\xfe" + text_lf.encode("utf-16-le"),
        "utf16be_bom": b"\xfe\xff" + text_lf.encode("utf-16-be"),
        "utf16le_bomless": text_lf.encode("utf-16-le"),
        "no_final_newline": text_lf.rstrip("\n").encode("ascii"),
    }
    for name, data in variants.items():
        assert win_hosting.decode_key_lines(data) == [first, second], name
        written = win_hosting.normalise_keys(data, add=CLIENT_KEYS[2])
        assert written["changed"] and written["data"] == _crlf(first, second, CLIENT_KEYS[2]), name
        assert written["added_sha"] == hashlib.sha256(CLIENT_KEYS[2].encode("ascii")).hexdigest()
        assert written["data"][:1] != b"\x00" and written["data"].endswith(b"\r\n")
    assert win_hosting.decode_key_lines(None) == [] and win_hosting.decode_key_lines(b"") == []
    created = win_hosting.normalise_keys(None, add=first)
    assert created["data"] == _crlf(first) and created["created"] is True


def test_normalising_writer_dedupes_by_type_and_blob_and_ends_with_newline():
    kind, blob = CLIENT_KEYS[0].split()[:2]
    existing = f"{kind} {blob} old-label\n".encode("ascii")
    same_key = win_hosting.normalise_keys(existing, add=f"{kind} {blob} new-label")
    assert same_key["changed"] is False and same_key["data"] is None and same_key["added_sha"] == ""
    # A key already present is not rewritten, whatever its encoding: a foreign file stays byte-identical.
    utf16 = b"\xff\xfe" + f"{kind} {blob}\r\n".encode("utf-16-le")
    assert win_hosting.normalise_keys(utf16, add=f"{kind} {blob}")["data"] is None
    removal = win_hosting.normalise_keys(_crlf(CLIENT_KEYS[0], CLIENT_KEYS[1]),
                                         remove_sha={win_hosting.line_sha256(CLIENT_KEYS[1])})
    assert removal["changed"] and removal["data"] == _crlf(CLIENT_KEYS[0]) and removal["removed"] == 1
    emptied = win_hosting.normalise_keys(_crlf(CLIENT_KEYS[1]), remove_sha={win_hosting.line_sha256(CLIENT_KEYS[1])})
    assert emptied["data"] == b"" and emptied["changed"]
    # Case matters for the type, as in sshd: an upper-case type is another line.
    upper = win_hosting.normalise_keys(f"SSH-ED25519 {blob}\n".encode("ascii"), add=f"{kind} {blob}")
    assert upper["data"] == _crlf(f"SSH-ED25519 {blob}", f"{kind} {blob}")


_WRITER_CASES = {
    "utf8_bom_lf": b"\xef\xbb\xbf" + f"{CLIENT_KEYS[0]}\n\n".encode("ascii"),
    "utf16le_bom": b"\xff\xfe" + f"{CLIENT_KEYS[0]}\r\n".encode("utf-16-le"),
    "utf16le_bomless": f"{CLIENT_KEYS[0]}\r\n{CLIENT_KEYS[1]}".encode("utf-16-le"),
    "duplicate": f"{CLIENT_KEYS[2]} label\n".encode("ascii"),
    "absent": None,
}


def _ps_writer(path: pathlib.Path, add: str) -> None:
    exe = win_hosting.windows_paths()["powershell"]
    script = (win_hosting_script.KEYS_PS + "\n"
              + f"$r = Update-KeysFile {win_hosting_script.ps_quote(str(path))} {win_hosting_script.ps_quote(add)} @()\n")
    subprocess.run([exe, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand",
                    win_hosting_script.ps_encoded(script)], check=True, capture_output=True, timeout=60,
                   stdin=subprocess.DEVNULL)


@pytest.mark.skipif(os.name != "nt", reason="the PowerShell writer runs on Windows only; the Python half runs everywhere")
def test_python_and_ps_writer_agree_on_fixtures(tmp_path):
    for name, data in _WRITER_CASES.items():
        add = CLIENT_KEYS[2]
        expected = win_hosting.normalise_keys(data, add=add)
        target = tmp_path / f"{name}.keys"
        if data is not None:
            target.write_bytes(data)
        _ps_writer(target, add)
        on_disk = target.read_bytes() if target.exists() else None
        assert on_disk == (expected["data"] if expected["changed"] else data), name


def test_python_writer_cases_are_stable():
    # The cases the PowerShell comparison uses, fixed here on every platform.
    outcomes = {name: win_hosting.normalise_keys(data, add=CLIENT_KEYS[2]) for name, data in _WRITER_CASES.items()}
    assert outcomes["duplicate"]["data"] is None
    assert outcomes["absent"]["data"] == _crlf(CLIENT_KEYS[2])
    assert outcomes["utf16le_bomless"]["data"] == _crlf(CLIENT_KEYS[0], CLIENT_KEYS[1], CLIENT_KEYS[2])
    assert json.dumps({name: bool(result["changed"]) for name, result in outcomes.items()}, sort_keys=True)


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
