"""Windows hosting: approval from another device with a passkey, and removing one key from the account's own file.

The owner adds the first passkey with the desktop app's approval; then a browser at the site's https address approves
what the owner chose to manage from there: this standard account's own SSH keys, and the passkeys themselves. The press
uses that approval once, as a desktop one. A software authenticator built from python-fido2's own classes and a
``cryptography`` key stands in for a real one (no new COSE or CBOR code, no real account, device or key file: the
account, its profile folder and the keys are fictitious), and the browser is a plain test client that approves nothing
by itself. The WebAuthn checks themselves are python-fido2's; these tests show the wiring: exact origin, user
verification, the sign counter (an authenticator that always reports 0 included), the remote scope, cancellation,
staleness, and removing passkeys as an approved change that leaves no unused approval of theirs.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import stat

import pytest

from ouroboros import win_hosting, win_hosting_consent, win_hosting_keys, win_hosting_passkeys
from ouroboros.gateway import win_hosting as routes
from tests.test_win_hosting_api import KEYS, PREFIX, _client, _view, host  # noqa: F401 - the host fixture

pytest.importorskip("fido2.server", reason="python-fido2 is a dependency on Python 3.11 or later")

from cryptography.hazmat.primitives import hashes  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402
from fido2.cose import ES256  # noqa: E402
from fido2.webauthn import (  # noqa: E402
    Aaguid,
    AttestationObject,
    AttestedCredentialData,
    AuthenticatorData,
    CollectedClientData,
)

ORIGIN = "https://pc.example.test"
FLAG = AuthenticatorData.FLAG


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(bytes(data)).decode("ascii").rstrip("=")


class SoftAuthenticator:
    """One credential on a made-up authenticator: what a browser's ``toJSON()`` sends for create and get."""

    def __init__(self, *, verified: bool = True):
        self.key = ec.generate_private_key(ec.SECP256R1())
        self.credential_id = os.urandom(32)
        self.counter = 0
        self.verified = verified

    def _flags(self, *extra):
        flags = FLAG.UP | (FLAG.UV if self.verified else 0)
        for flag in extra:
            flags |= flag
        return flags

    def create(self, options: dict, origin: str = ORIGIN) -> dict:
        client = CollectedClientData.create("webauthn.create", options["challenge"], origin)
        data = AttestedCredentialData.create(Aaguid.NONE, self.credential_id,
                                             ES256.from_cryptography_key(self.key.public_key()))
        auth = AuthenticatorData.create(hashlib.sha256(options["rp"]["id"].encode()).digest(), self._flags(FLAG.AT), 0,
                                        data)
        return {"id": _b64(self.credential_id), "rawId": _b64(self.credential_id), "type": "public-key",
                "clientExtensionResults": {},
                "response": {"clientDataJSON": _b64(client),
                             "attestationObject": _b64(AttestationObject.create("none", auth, {}))}}

    def get(self, options: dict, origin: str = ORIGIN, *, counter: int | None = None) -> dict:
        self.counter = self.counter + 1 if counter is None else counter
        client = CollectedClientData.create("webauthn.get", options["challenge"], origin)
        auth = AuthenticatorData.create(hashlib.sha256(options["rpId"].encode()).digest(), self._flags(), self.counter)
        signature = self.key.sign(bytes(auth) + client.hash, ec.ECDSA(hashes.SHA256()))
        return {"id": _b64(self.credential_id), "rawId": _b64(self.credential_id), "type": "public-key",
                "clientExtensionResults": {},
                "response": {"clientDataJSON": _b64(client), "authenticatorData": _b64(auth),
                             "signature": _b64(signature)}}


@pytest.fixture
def remote(host, monkeypatch):  # noqa: F811 -- pytest fixture injection
    """The host fixture with a standard account (its own key file) and fresh in-memory approvals."""
    monkeypatch.setattr(win_hosting_consent, "_PREVIEWS", {})
    monkeypatch.setattr(win_hosting_consent, "_EPOCH", 0)
    monkeypatch.setattr(win_hosting_passkeys, "_PENDING", {})
    monkeypatch.setattr(win_hosting_passkeys, "_CEREMONIES", {})
    monkeypatch.setattr(routes, "linked_computers", lambda root: [{"label": "Example Mac", "link_id": "lnk-example"}])
    host.view = _view("key_authorized", admin=False, ownership="ours")
    return host


def _post(client, path, body, origin=ORIGIN):
    return client.post(f"{PREFIX}/{path}", json=body, headers={"origin": origin} if origin else {})


def _add_passkey(client, authenticator: SoftAuthenticator, *, name="Example phone") -> dict:
    """Bind the passkey as the owner does: made in the remote browser, approved in the desktop app on the PC."""
    begun = _post(client, "passkeys/register/begin", {"name": name})
    assert begun.status_code == 200, begun.json()
    made = _post(client, "passkeys/register/finish",
                 {"token": begun.json()["token"], "credential": authenticator.create(begun.json()["options"])})
    assert made.status_code == 200, made.json()
    pending = made.json()
    preview = client.post(f"{PREFIX}/preview", json={"operation": "add_passkey", "pending": pending["pending_id"]})
    assert preview.status_code == 200 and preview.json()["elevated"] is False
    lines = "\n".join(preview.json()["lines"])
    assert ORIGIN in lines and pending["code"] in lines and pending["fingerprint"] in lines and name in lines
    assert "not a secret" in lines
    win_hosting_consent.receive_pipe_approval(preview.json()["preview_id"], preview.json()["basis"])
    added = client.post(f"{PREFIX}/passkeys/add",
                        json={"pending": pending["pending_id"], "approval": preview.json()["preview_id"]})
    assert added.status_code == 200, added.json()
    return pending


def _desktop(client, operation: str, **fields) -> str:
    """The owner approves one change in the desktop app on the PC: the approved preview's id."""
    preview = client.post(f"{PREFIX}/preview", json={"operation": operation, **fields})
    assert preview.status_code == 200, preview.json()
    win_hosting_consent.receive_pipe_approval(preview.json()["preview_id"], preview.json()["basis"])
    return preview.json()["preview_id"]


def _ids(client) -> list[str]:
    return [entry["id"] for entry in client.get(f"{PREFIX}/passkeys").json()["passkeys"]]


def _approve_remotely(client, authenticator, preview: dict, origin=ORIGIN, **get) -> object:
    begun = _post(client, "passkeys/approve/begin", {"preview_id": preview["preview_id"]}, origin)
    if begun.status_code != 200:
        return begun
    return _post(client, "passkeys/approve/finish",
                 {"token": begun.json()["token"], "credential": authenticator.get(begun.json()["options"], **get)},
                 origin)


def test_two_managed_keys_one_removed_with_a_passkey_the_other_and_earlier_lines_stay(remote):
    """Removing one of two keys with a passkey keeps the other key and the earlier lines byte for byte, and the record
    names only the key that stays. The two keys are added here through ``_OwnerClient``, which stands for pressing
    in the desktop app on the PC; adding them from the browser is the next test."""
    client = _client(remote.root)
    keys_file = remote.root / "profile" / ".ssh" / "authorized_keys"
    keys_file.parent.mkdir(parents=True)
    earlier = f"# kept by hand\r\n{KEYS[2]} someone-else\n".encode("ascii")
    keys_file.write_bytes(earlier)
    for line in KEYS[:2]:
        assert client.post(f"{PREFIX}/authorize-key", json={"key": line}).status_code == 200
    managed = client.get(f"{PREFIX}/status").json()["managed_keys"]
    assert [key["sha"] for key in managed["keys"]] == [win_hosting.line_sha256(line) for line in KEYS[:2]]
    assert managed["keys"][0]["fingerprint"] == win_hosting.fingerprint(KEYS[0])

    phone = SoftAuthenticator()
    _add_passkey(client, phone)
    gone = win_hosting.line_sha256(KEYS[0])
    preview = client.post(f"{PREFIX}/preview", json={"operation": "revoke_key", "sha": gone}).json()
    lines = "\n".join(preview["lines"])
    assert preview["elevated"] is False and win_hosting.fingerprint(KEYS[0]) in lines
    assert "Example Mac" in lines and "Circles" in lines and "SSH sessions already open are unchanged" in lines
    assert "firewall stay as they are" in lines and "1 other key" in lines
    assert "Other ways of signing in and SSH sessions already open are unchanged" in lines
    assert "refused" not in lines and "leaves in the key file" not in lines
    refused = client.post(f"{PREFIX}/revoke-key", json={"sha": gone, "approval": preview["preview_id"]})
    assert refused.status_code == 403 and refused.json()["code"] == "owner_approval_required"
    assert _approve_remotely(client, phone, preview).json() == {"approved": True, "preview_id": preview["preview_id"]}
    removed = client.post(f"{PREFIX}/revoke-key", json={"sha": gone, "approval": preview["preview_id"]})
    assert removed.status_code == 200, removed.json()
    assert removed.json()["removed"] == win_hosting.fingerprint(KEYS[0])
    assert removed.json()["elsewhere"] == [] and removed.json()["keys_error"] == ""
    assert keys_file.read_bytes() == earlier + f"{KEYS[1]}\r\n".encode("ascii")
    receipt = win_hosting.load_state(remote.root)["receipt"]
    assert receipt["key_lines_added"]["user"] == [win_hosting.line_sha256(KEYS[1])]
    assert remote.launches == []  # no administrator step at any point
    # The approval was used once: the same press again, or one for the other key, needs a new approval.
    again = client.post(f"{PREFIX}/revoke-key", json={"sha": gone, "approval": preview["preview_id"]})
    assert again.status_code == 403
    other = win_hosting.line_sha256(KEYS[1])
    assert client.post(f"{PREFIX}/revoke-key", json={"sha": other, "approval": preview["preview_id"]}).status_code == 403
    assert keys_file.read_bytes() == earlier + f"{KEYS[1]}\r\n".encode("ascii")
    # A key Ouroboros did not add is not offered for removal.
    stranger = client.post(f"{PREFIX}/preview", json={"operation": "revoke_key", "sha": win_hosting.line_sha256(KEYS[2])})
    assert stranger.status_code == 409 and stranger.json()["code"] == "key_not_managed"


def test_removing_a_key_takes_out_only_the_line_ouroboros_added_and_says_only_that(remote):
    """Review of 4edd823d, finding 2: Remove takes out the one line the record owns. A byte-identical copy made by
    hand and a line of the same key under other options or comment stay byte for byte; the preview and the answer
    count them (the same edit the removal makes) and promise nothing about sign-ins. A count that changes between
    the preview and the press makes that approval stale; a file that cannot be kept is refused, never written."""
    client = _client(remote.root)
    keys_file = remote.root / "profile" / ".ssh" / "authorized_keys"
    keys_file.parent.mkdir(parents=True)
    kind, blob = KEYS[0].split()[:2]
    earlier = f'from="10.0.0.0/8" {kind} {blob} by-hand\r\n'.encode("ascii")
    keys_file.write_bytes(earlier)
    assert client.post(f"{PREFIX}/authorize-key", json={"key": KEYS[1]}).status_code == 200
    assert client.post(f"{PREFIX}/authorize-key", json={"key": f"{kind} {blob} ouroboros"}).status_code == 200
    ours = f"{KEYS[1]}\r\n".encode("ascii")
    assert keys_file.read_bytes() == earlier + ours  # the same key as a line there: nothing added
    gone = win_hosting.line_sha256(KEYS[1])
    copy = f"{KEYS[1]}\n".encode("ascii")  # the same text by hand, another line end
    other = f"restrict {KEYS[1].split()[0]} {KEYS[1].split()[1]} copy\r\n".encode("ascii")
    keys_file.write_bytes(earlier + ours + copy)
    preview = client.post(f"{PREFIX}/preview", json={"operation": "revoke_key", "sha": gone}).json()
    lines = "\n".join(preview["lines"])
    assert preview["title"] == "Remove this key from your own key file?"
    assert "Ouroboros leaves in the key file 1 other line with the same key." in lines and "refused" not in lines
    win_hosting_consent.receive_pipe_approval(preview["preview_id"], preview["basis"])
    keys_file.write_bytes(earlier + ours + copy + other)  # another line of the key since the preview
    stale = client.post(f"{PREFIX}/revoke-key", json={"sha": gone, "approval": preview["preview_id"]})
    assert (stale.status_code, stale.json()["code"]) == (409, "approval_stale")
    assert keys_file.read_bytes() == earlier + ours + copy + other
    preview = client.post(f"{PREFIX}/preview", json={"operation": "revoke_key", "sha": gone}).json()
    assert "Ouroboros leaves in the key file 2 other lines with the same key." in preview["lines"]
    win_hosting_consent.receive_pipe_approval(preview["preview_id"], preview["basis"])
    removed = client.post(f"{PREFIX}/revoke-key", json={"sha": gone, "approval": preview["preview_id"]})
    assert removed.status_code == 200, removed.json()
    assert removed.json()["elsewhere"] == ["2 other lines with the same key"]
    assert keys_file.read_bytes() == earlier + copy + other  # only the line written as Ouroboros writes one went
    receipt = win_hosting.load_state(remote.root)["receipt"]
    assert gone not in (receipt or {}).get("key_lines_added", {}).get("user", [])
    assert client.get(f"{PREFIX}/status").json()["managed_keys"]["keys"] == []  # the copy is not Ouroboros's
    # A file that cannot be kept byte for byte, or read: refused before any approval, nothing written.
    assert client.post(f"{PREFIX}/authorize-key", json={"key": KEYS[2]}).status_code == 200
    third = win_hosting.line_sha256(KEYS[2])
    before = keys_file.read_bytes()
    keys_file.write_bytes(before + b"\xff\xfe")
    refused = client.post(f"{PREFIX}/preview", json={"operation": "revoke_key", "sha": third})
    assert (refused.status_code, refused.json()["code"]) == (409, "keys_unreadable")
    assert keys_file.read_bytes() == before + b"\xff\xfe"
    keys_file.write_bytes(before)
    approval = _desktop(client, "revoke_key", sha=third)
    keys_file.write_bytes(before + b"\x00")  # unkeepable after the approval
    late = client.post(f"{PREFIX}/revoke-key", json={"sha": third, "approval": approval})
    assert late.status_code == 409 and keys_file.read_bytes() == before + b"\x00"


def test_after_a_removal_a_key_list_that_cannot_be_read_again_is_reported_not_emptied(remote, monkeypatch):
    """Review of 4edd823d, finding 2: the answer says when the list could not be read again (``keys_error``), so an
    empty ``keys`` is not taken for 'none left'."""
    client = _client(remote.root)
    keys_file = remote.root / "profile" / ".ssh" / "authorized_keys"
    keys_file.parent.mkdir(parents=True)
    for line in KEYS[:2]:
        assert client.post(f"{PREFIX}/authorize-key", json={"key": line}).status_code == 200
    gone = win_hosting.line_sha256(KEYS[0])
    approval = _desktop(client, "revoke_key", sha=gone)
    real = win_hosting_keys.managed_keys
    removed_line = KEYS[0].encode("ascii")

    def flaky(root, **kwargs):  # the read after the removal fails
        still = removed_line in keys_file.read_bytes()
        return real(root, **kwargs) if still else {"keys": [], "admin": False, "error": "disk error"}

    monkeypatch.setattr(win_hosting_keys, "managed_keys", flaky)
    removed = client.post(f"{PREFIX}/revoke-key", json={"sha": gone, "approval": approval})
    assert removed.status_code == 200 and removed.json()["keys"] == [] and removed.json()["keys_error"] == "disk error"
    assert keys_file.read_bytes() == f"{KEYS[1]}\r\n".encode("ascii")


def test_the_first_passkey_needs_the_desktop_app_and_an_elevated_change_is_never_approved_remotely(remote):
    client = _client(remote.root)
    phone = SoftAuthenticator()
    begun = _post(client, "passkeys/register/begin", {"name": "Example phone"}).json()
    assert begun["options"]["authenticatorSelection"]["userVerification"] == "required"
    pending = _post(client, "passkeys/register/finish",
                    {"token": begun["token"], "credential": phone.create(begun["options"])}).json()
    preview = client.post(f"{PREFIX}/preview", json={"operation": "add_passkey", "pending": pending["pending_id"]}).json()
    nobody = _approve_remotely(client, phone, preview)
    assert nobody.status_code == 409 and nobody.json()["code"] == "passkey_none"
    assert win_hosting_passkeys.view(remote.root)["passkeys"] == []
    _add_passkey(client, SoftAuthenticator(), name="Example laptop")

    remote.view = _view("service_running_auto", "firewall_rule", admin=False)
    setup = client.post(f"{PREFIX}/preview", json={"operation": "setup"}).json()
    assert setup["elevated"] is True
    refused = _post(client, "passkeys/approve/begin", {"preview_id": setup["preview_id"]})
    assert refused.status_code == 409 and refused.json()["code"] == "elevation_not_delegated"
    assert "administrator" in refused.json()["error"]
    assert win_hosting_consent.approve(setup["preview_id"], setup["basis"], by="passkey:x", remote=True) is False
    assert client.get(f"{PREFIX}/preview/{setup['preview_id']}").json()["state"] == "pending"


def test_plain_http_an_ip_address_and_another_origin_bind_nothing(remote):
    client = _client(remote.root)
    for origin in ("http://pc.example.test", "https://192.0.2.10", "https://[2001:db8::1]", "", "null"):
        refused = _post(client, "passkeys/register/begin", {}, origin)
        assert refused.status_code == 409 and refused.json()["code"] == "passkey_site_unusable", origin
    phone = SoftAuthenticator()
    begun = _post(client, "passkeys/register/begin", {}).json()
    elsewhere = _post(client, "passkeys/register/finish",
                      {"token": begun["token"], "credential": phone.create(begun["options"])}, "https://other.example.test")
    assert elsewhere.status_code == 409
    begun = _post(client, "passkeys/register/begin", {}).json()
    wrong = _post(client, "passkeys/register/finish", {"token": begun["token"],
                                                       "credential": phone.create(begun["options"],
                                                                                  "https://other.example.test")})
    assert wrong.status_code == 400 and wrong.json()["code"] == "passkey_refused"
    assert win_hosting_passkeys.view(remote.root)["pending"] == []


def test_user_verification_is_required_to_bind_and_to_approve(remote):
    client = _client(remote.root)
    unverified = SoftAuthenticator(verified=False)
    begun = _post(client, "passkeys/register/begin", {}).json()
    refused = _post(client, "passkeys/register/finish",
                    {"token": begun["token"], "credential": unverified.create(begun["options"])})
    assert refused.status_code == 400 and "verif" in refused.json()["error"].lower()
    phone = SoftAuthenticator()
    _add_passkey(client, phone)
    preview = client.post(f"{PREFIX}/preview", json={"operation": "authorize_key", "key": KEYS[0]}).json()
    assert preview["remote"] is True
    phone.verified = False
    answer = _approve_remotely(client, phone, preview)
    assert answer.status_code == 400 and answer.json()["code"] == "passkey_refused"
    assert client.get(f"{PREFIX}/preview/{preview['preview_id']}").json()["state"] == "pending"


def test_cancel_stale_and_a_counter_that_goes_back(remote):
    client = _client(remote.root)
    phone = SoftAuthenticator()
    _add_passkey(client, phone)
    browser = _client(remote.root, owner=False)
    # The owner cancels on the phone: nothing comes back, the change stays unapproved and its press is refused.
    preview = client.post(f"{PREFIX}/preview", json={"operation": "authorize_key", "key": KEYS[0]}).json()
    assert _post(client, "passkeys/approve/begin", {"preview_id": preview["preview_id"]}).status_code == 200
    press = browser.post(f"{PREFIX}/authorize-key", json={"key": KEYS[0], "approval": preview["preview_id"]})
    assert press.status_code == 403
    # The computer changed after the passkey was asked: its answer approves nothing.
    begun = _post(client, "passkeys/approve/begin", {"preview_id": preview["preview_id"]}).json()
    assert client.post(f"{PREFIX}/authorize-key", json={"key": KEYS[1]}).status_code == 200  # in the desktop app
    late = _post(client, "passkeys/approve/finish", {"token": begun["token"], "credential": phone.get(begun["options"])})
    assert late.status_code == 409 and late.json()["code"] == "approval_stale"
    # A counter that does not move forward after it moved is refused.
    preview = client.post(f"{PREFIX}/preview", json={"operation": "authorize_key", "key": KEYS[0]}).json()
    copy = _approve_remotely(client, phone, preview, counter=1)
    assert copy.status_code == 409 and copy.json()["code"] == "passkey_counter"
    assert client.get(f"{PREFIX}/preview/{preview['preview_id']}").json()["state"] == "pending"


def test_removing_passkeys_is_approved_and_leaves_no_unused_approval_of_theirs(remote):
    """Removing a passkey, or all of them, is a change the owner approves (in the desktop app or with a passkey). Once
    it is done, nothing the removed passkey approved can be used: neither an approval it gave, nor an answer it was
    still giving. SSH keys are not touched by it."""
    client = _client(remote.root)
    browser = _client(remote.root, owner=False)
    phone, laptop = SoftAuthenticator(), SoftAuthenticator()
    _add_passkey(client, phone, name="Example phone")
    _add_passkey(client, laptop, name="Example laptop")
    phone_id, laptop_id = _ids(client)
    keys_file = remote.root / "profile" / ".ssh" / "authorized_keys"
    # Without an approval nothing is removed.
    refused = browser.post(f"{PREFIX}/passkeys/remove", json={"id": phone_id})
    assert refused.status_code == 403 and refused.json()["code"] == "owner_approval_required"
    refused = browser.post(f"{PREFIX}/passkeys/remove", json={"id": phone_id, "approval": "0" * 32})
    assert refused.status_code == 403 and _ids(client) == [phone_id, laptop_id]
    # The preview names the passkey and keeps SSH keys apart from it.
    preview = browser.post(f"{PREFIX}/preview", json={"operation": "remove_passkey", "id": phone_id}).json()
    lines = "\n".join(preview["lines"])
    assert preview["remote"] is True and preview["elevated"] is False
    assert "Example phone" in lines and "withdrawn" in lines and "SSH keys stay" in lines and "1 other passkey" in lines
    # The phone approved a key change, and is in the middle of answering for another one.
    given = browser.post(f"{PREFIX}/preview", json={"operation": "authorize_key", "key": KEYS[0]}).json()
    assert _approve_remotely(client, phone, given).status_code == 200
    asked = browser.post(f"{PREFIX}/preview", json={"operation": "authorize_key", "key": KEYS[1]}).json()
    begun = _post(client, "passkeys/approve/begin", {"preview_id": asked["preview_id"]}).json()
    # The laptop approves removing the phone; the press removes it.
    assert _approve_remotely(client, laptop, preview).status_code == 200
    removed = browser.post(f"{PREFIX}/passkeys/remove", json={"id": phone_id, "approval": preview["preview_id"]})
    assert removed.status_code == 200 and [entry["id"] for entry in removed.json()["passkeys"]] == [laptop_id]
    assert client.get(f"{PREFIX}/preview/{given['preview_id']}").json()["state"] != "approved"
    unused = browser.post(f"{PREFIX}/authorize-key", json={"key": KEYS[0], "approval": given["preview_id"]})
    assert unused.status_code in (403, 409)
    late = _post(client, "passkeys/approve/finish", {"token": begun["token"], "credential": phone.get(begun["options"])})
    assert late.status_code == 409
    again = browser.post(f"{PREFIX}/preview", json={"operation": "authorize_key", "key": KEYS[1]}).json()
    refused = _approve_remotely(client, phone, again)
    assert refused.status_code == 400 and refused.json()["code"] == "passkey_refused"
    assert not keys_file.exists(), "no key was written by any of it"
    # Turning all of it off is approved too, here with the last passkey itself; a pending one is discarded with it.
    begun = _post(client, "passkeys/register/begin", {"name": "Example tablet"}).json()
    _post(client, "passkeys/register/finish", {"token": begun["token"],
                                                "credential": SoftAuthenticator().create(begun["options"])})
    off = browser.post(f"{PREFIX}/preview", json={"operation": "remove_passkey"}).json()
    lines = "\n".join(off["lines"])
    assert "Remove every passkey" in lines and "Discard 1 new passkey" in lines and "Example laptop" in lines
    assert _approve_remotely(client, laptop, off).status_code == 200
    done = browser.post(f"{PREFIX}/passkeys/remove", json={"approval": off["preview_id"]})
    assert done.status_code == 200 and done.json()["passkeys"] == [] and done.json()["pending"] == []
    gone = _approve_remotely(client, laptop, browser.post(f"{PREFIX}/preview", json={
        "operation": "authorize_key", "key": KEYS[0]}).json())
    assert gone.status_code == 409 and gone.json()["code"] == "passkey_none"
    nothing = browser.post(f"{PREFIX}/preview", json={"operation": "remove_passkey"})
    assert nothing.status_code == 404 and nothing.json()["code"] == "passkey_unknown"


def test_an_answer_is_checked_and_recorded_under_the_lock_a_removal_takes(remote, monkeypatch):
    """No removal can land between a passkey's checked answer and the approval it records."""
    client = _client(remote.root)
    phone = SoftAuthenticator()
    _add_passkey(client, phone)
    held = []
    real = win_hosting_consent.approve

    def approve(*args, **kwargs):
        held.append(win_hosting_passkeys._LOCK._is_owned())
        return real(*args, **kwargs)

    monkeypatch.setattr(win_hosting_consent, "approve", approve)
    preview = client.post(f"{PREFIX}/preview", json={"operation": "authorize_key", "key": KEYS[0]}).json()
    assert _approve_remotely(client, phone, preview).status_code == 200
    assert held == [True]


def test_a_passkey_approves_only_own_keys_and_passkeys(remote):
    """The switch (CLI, start at sign-in), Setup and Undo stay with the desktop app even without an administrator step,
    and a key change the server can no longer read as a standard account's own key file is refused at the press."""
    client = _client(remote.root)
    browser = _client(remote.root, owner=False)
    phone = SoftAuthenticator()
    _add_passkey(client, phone)
    remote.view = _view(admin=False)  # nothing missing: Setup would change nothing and needs no administrator
    assert client.post(f"{PREFIX}/authorize-key", json={"key": KEYS[0]}).status_code == 200  # an Undo to offer
    for change in ({"operation": "enable", "enabled": True}, {"operation": "enable", "enabled": False},
                   {"operation": "setup"}, {"operation": "undo"}):
        preview = browser.post(f"{PREFIX}/preview", json=change).json()
        assert preview["elevated"] is False and preview["remote"] is False, change
        assert "own SSH keys" in preview["local_only"]
        refused = _post(client, "passkeys/approve/begin", {"preview_id": preview["preview_id"]})
        assert refused.status_code == 409 and refused.json()["code"] == "approval_local_only", change
        assert win_hosting_consent.approve(preview["preview_id"], preview["basis"], by="passkey:x", remote=True) is False
        assert client.get(f"{PREFIX}/preview/{preview['preview_id']}").json()["state"] == "pending"
    assert not (remote.root / "state" / "win_hosting.json").exists() or \
        win_hosting.load_state(remote.root)["hosting"] is False
    # Approved with the passkey on a standard account; the account then reads as an administrator: refused.
    preview = browser.post(f"{PREFIX}/preview", json={"operation": "authorize_key", "key": KEYS[1]}).json()
    assert preview["remote"] is True
    assert _approve_remotely(client, phone, preview).status_code == 200
    remote.view = _view(admin=True)
    stale = browser.post(f"{PREFIX}/authorize-key", json={"key": KEYS[1], "approval": preview["preview_id"]})
    assert stale.status_code == 409 and stale.json()["code"] == "approval_stale"
    assert remote.launches == []
    # The same for removing a key when the key source can no longer be read: refused before any change.
    remote.view = _view(admin=False)
    sha = win_hosting.line_sha256(KEYS[0])
    preview = browser.post(f"{PREFIX}/preview", json={"operation": "revoke_key", "sha": sha}).json()
    assert preview["remote"] is True
    assert _approve_remotely(client, phone, preview).status_code == 200
    remote.view = _view(admin=False, key_file="unknown")
    unknown = browser.post(f"{PREFIX}/revoke-key", json={"sha": sha, "approval": preview["preview_id"]})
    assert unknown.status_code == 409 and unknown.json()["code"] == "key_file_unknown"
    assert [key["sha"] for key in win_hosting_keys.managed_keys(remote.root, admin=False)["keys"]] == [sha]
    # The scope is read from the server's own facts: an unknown account or key source is not in it.
    assert win_hosting_consent.remote_scope({"kind": "revoke_key", "scope": {}})
    assert win_hosting_consent.remote_scope({"kind": "revoke_key", "scope": {"sid": "S-1", "is_admin_target": None,
                                                                             "key_file": "own"}})
    assert not win_hosting_consent.remote_scope({"kind": "revoke_key", "scope": {"sid": "S-1", "is_admin_target": False,
                                                                                 "key_file": "own"}})


def test_keys_added_and_one_removed_entirely_from_the_browser_with_passkeys(remote, monkeypatch):
    """Owner choice 10 Dec: after the one-time setup, the owner adds and removes this account's own keys from a
    browser on another device. Only the first passkey is approved in the desktop app (it can come no other way);
    after that no desktop approval is given: both fictitious keys are added and one is removed, each with its own
    passkey approval in a plain browser client. One of the two passkeys always reports the sign counter 0, as
    authenticators without a counter do: 0 after 0 is accepted. The other key and the earlier lines keep their bytes."""
    client = _client(remote.root)
    phone, counterless = SoftAuthenticator(), SoftAuthenticator()
    _add_passkey(client, phone, name="Example phone")
    desktop = []
    real = win_hosting_consent.receive_pipe_approval
    monkeypatch.setattr(win_hosting_consent, "receive_pipe_approval",
                        lambda *words: (desktop.append(words), real(*words))[1])
    browser = _client(remote.root, owner=False)
    begun = _post(browser, "passkeys/register/begin", {"name": "Example key"}).json()
    pending = _post(browser, "passkeys/register/finish",
                    {"token": begun["token"], "credential": counterless.create(begun["options"])}).json()["pending_id"]
    added = browser.post(f"{PREFIX}/preview", json={"operation": "add_passkey", "pending": pending}).json()
    assert _approve_remotely(browser, phone, added).status_code == 200
    listed = browser.post(f"{PREFIX}/passkeys/add", json={"pending": pending, "approval": added["preview_id"]})
    assert listed.status_code == 200 and len(listed.json()["passkeys"]) == 2

    keys_file = remote.root / "profile" / ".ssh" / "authorized_keys"
    keys_file.parent.mkdir(parents=True)
    earlier = f"# kept by hand\r\n{KEYS[2]} someone-else\n".encode("ascii")
    keys_file.write_bytes(earlier)
    for line in KEYS[:2]:  # each with the counterless passkey: 0, then 0 again
        preview = browser.post(f"{PREFIX}/preview", json={"operation": "authorize_key", "key": line}).json()
        assert preview["remote"] is True and preview["elevated"] is False
        refused = browser.post(f"{PREFIX}/authorize-key", json={"key": line, "approval": preview["preview_id"]})
        assert refused.status_code == 403
        assert _approve_remotely(browser, counterless, preview, counter=0).status_code == 200
        written = browser.post(f"{PREFIX}/authorize-key", json={"key": line, "approval": preview["preview_id"]})
        assert written.status_code == 200 and written.json()["written"] is True, written.json()
    assert keys_file.read_bytes() == earlier + f"{KEYS[0]}\r\n{KEYS[1]}\r\n".encode("ascii")
    stored = {entry["name"]: entry["counter"] for entry in json.loads(
        (remote.root / "state" / win_hosting_passkeys.STORE_NAME).read_text(encoding="utf-8"))["passkeys"]}
    assert stored["Example key"] == 0

    gone = win_hosting.line_sha256(KEYS[0])
    preview = browser.post(f"{PREFIX}/preview", json={"operation": "revoke_key", "sha": gone}).json()
    assert _approve_remotely(browser, phone, preview).status_code == 200
    removed = browser.post(f"{PREFIX}/revoke-key", json={"sha": gone, "approval": preview["preview_id"]})
    assert removed.status_code == 200 and removed.json()["removed"] == win_hosting.fingerprint(KEYS[0])
    assert keys_file.read_bytes() == earlier + f"{KEYS[1]}\r\n".encode("ascii")
    assert win_hosting.load_state(remote.root)["receipt"]["key_lines_added"]["user"] == [win_hosting.line_sha256(KEYS[1])]
    assert desktop == [] and remote.launches == []  # no desktop approval and no administrator step after the first


def test_the_list_is_owner_only_and_holds_no_secret(remote):
    client = _client(remote.root)
    _add_passkey(client, SoftAuthenticator())
    path = remote.root / "state" / win_hosting_passkeys.STORE_NAME
    if os.name != "nt":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    stored = json.loads(path.read_text(encoding="utf-8"))["passkeys"][0]
    assert set(stored) == {"id", "data", "origin", "rp_id", "name", "added", "counter", "fingerprint", "last_used"}
    assert stored["origin"] == ORIGIN and stored["rp_id"] == "pc.example.test"
    listed = client.get(f"{PREFIX}/passkeys").json()
    assert listed["available"] is True and "data" not in listed["passkeys"][0]
    approval = _desktop(client, "remove_passkey", id=stored["id"])
    removed = client.post(f"{PREFIX}/passkeys/remove", json={"id": stored["id"], "approval": approval})
    assert removed.status_code == 200 and removed.json()["passkeys"] == []
    assert not any(entry["id"] == stored["id"] for entry in json.loads(path.read_text(encoding="utf-8"))["passkeys"])


def test_without_python_311_or_fido2_the_page_says_why(remote, monkeypatch):
    monkeypatch.setattr(win_hosting_passkeys, "available", lambda: "approval from another device needs Python 3.11")
    client = _client(remote.root)
    listed = client.get(f"{PREFIX}/passkeys").json()
    assert listed["available"] is False and "3.11" in listed["unavailable_reason"]
    refused = _post(client, "passkeys/register/begin", {})
    assert refused.status_code == 501 and refused.json()["code"] == "passkeys_unavailable"


def test_an_administrator_accounts_keys_are_not_offered(remote):
    remote.view = _view("key_authorized", admin=True)
    assert win_hosting_keys.managed_keys(remote.root, admin=True) == {"keys": [], "admin": True, "error": ""}
    client = _client(remote.root)
    assert client.get(f"{PREFIX}/status").json()["managed_keys"]["admin"] is True
    refused = client.post(f"{PREFIX}/preview", json={"operation": "revoke_key", "sha": "ab" * 32})
    assert refused.status_code == 409 and refused.json()["code"] == "elevation_not_delegated"
