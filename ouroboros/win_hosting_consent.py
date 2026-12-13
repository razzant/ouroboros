"""The owner's approval of one exact Windows hosting change (#4963).

Every press that changes this computer's hosting (the switch on or off, a pasted key, removing one, Setup, Undo, adding
or removing a passkey) first opens a preview the server words from its own reading of the computer: the installation, the account,
the operation, the key's fingerprint, the networks and each change, and whether Windows administrator rights are
needed (``elevated``). An approval is one use of exactly that preview: its basis is a hash of this process's nonce, the
approval epoch, the operation, the request and those facts. Only a trusted origin approves. One is the desktop app on
this computer: its native dialog reads the preview over 127.0.0.1, shows these lines and writes ``hosting_approve <id>
<basis>`` to the launcher's private stdin pipe, as the post-Panic start does (supervisor/panic_choice). The other is
a passkey the owner added (``win_hosting_passkeys``), only for what the owner chose to manage from a browser
(``REMOTE``): this standard account's own SSH keys and the passkeys themselves. ``remote_scope`` reads that from the
server's own facts: the key operations need a standard account whose keys sshd reads from its own key file, known, and
no step that needs administrator rights. The switch (with the CLI and start at sign-in it installs), Setup and Undo are
approved only on this computer even when a step needs no administrator. No route, header, cookie, flag or page claim
approves by itself; a browser can open and read a preview.

At the press the handler reads the same subject again after its own reconciliation and calls ``consume`` right before
the first effect: approved, unexpired, the same operation and request, the same facts and epoch, else 403
``owner_approval_required`` or 409 ``approval_stale``. The scope a passkey may approve is part of those facts, so a
change approved remotely is refused when the server no longer reads it as in that scope. A consumed approval moves the
epoch, so every other preview is stale. Unavailable or unreadable never counts as approved. In memory only: a restart forgets every preview.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import secrets
import threading
import time
import urllib.request
from typing import Callable

from ouroboros.win_hosting import HostingError, fingerprint
from ouroboros.win_hosting_script import RULE_NAME

log = logging.getLogger(__name__)

OPERATIONS = ("enable", "setup", "undo", "authorize_key", "revoke_key", "add_passkey", "remove_passkey")
REMOTE = ("authorize_key", "revoke_key", "add_passkey", "remove_passkey")  # what a passkey may approve
_LOCAL_ONLY = ("a passkey approves only adding or removing this account's own SSH keys and adding or removing "
               "passkeys; approve this change in the Ouroboros app on the Windows computer itself")
TTL_SEC = 300.0
MAX_OPEN = 16
HEX32 = re.compile(r"[0-9a-f]{32}")
_PLAN_FACTS = ("actions", "params", "user_key", "key_line", "key_by_hand", "key_file", "manual", "ownership",
               "own_install", "target_sid")
_STEPS = {
    "install_capability": "Install the OpenSSH Server that comes with Windows (from Windows Update).",
    "service": "Start the SSH server service now and whenever Windows starts.",
    "firewall": "Let TCP port 22 in on home and work networks, never on public ones.",
    "network_private": "Mark the chosen networks as home or work networks.",
    "add_585": "Add this account to the OpenSSH Users group.",
    "admin_key": "Let the key sign in to every administrator account on this computer (one shared key list).",
    "password_off": "Turn off password login on the SSH server Ouroboros installs.",
}
TITLES = {"enable": "Change whether this computer accepts connections?", "setup": "Set up connections to this computer?",
          "undo": "Undo the setup by Ouroboros?", "authorize_key": "Let this key sign in to this computer?",
          "revoke_key": "Remove this key from your own key file?",
          "add_passkey": "Let this passkey approve changes from another device?",
          "remove_passkey": "Stop passkey approval from another device?"}

_LOCK = threading.Lock()
_NONCE = secrets.token_hex(16)  # this server run's: an approval never outlives it
_EPOCH = 0  # moved by every consumed approval
_PREVIEWS: dict[str, dict] = {}


def _clock() -> float:
    return time.monotonic()


def elevated(subject: dict) -> bool:
    """Whether the change needs Windows administrator rights: a Setup or key plan with an elevated step, or an Undo
    of server changes."""
    if subject["kind"] in ("setup", "authorize_key"):
        return bool(subject["plan"].get("actions"))
    return bool(subject.get("elevated")) if subject["kind"] == "undo" else False


def remote_scope(subject: dict) -> str:
    """``""`` when a passkey may approve this change, else why only this computer approves it. Read from the server's
    own facts at preview and again at the press: an unknown account or key source is not in scope."""
    kind = subject["kind"]
    if elevated(subject):
        return ("this change needs Windows administrator rights, which a passkey does not give: approve it in the "
                "Ouroboros app on the Windows computer itself, where Windows asks for an administrator")
    if kind not in REMOTE:
        return _LOCAL_ONLY
    if kind in ("authorize_key", "revoke_key"):
        account = subject.get("scope") or (subject.get("view") or {}).get("account") or {}
        if not account.get("sid") or account.get("is_admin_target") is not False or account.get("key_file") != "own":
            return ("a passkey approves a key change only on a standard Windows account whose keys the SSH server "
                    "reads from its own key file, and the computer could not confirm that now; approve it in the "
                    "Ouroboros app on the Windows computer itself")
    return ""


def facts(subject: dict) -> dict:
    """The part of a subject that decides what the press does: the approval is bound to it."""
    kind = subject["kind"]
    bound = {"kind": kind, "installation": str(subject.get("installation", "")),
             "sid": str((subject.get("account") or {}).get("sid", "")), "elevated": elevated(subject),
             "remote": not remote_scope(subject)}
    if kind == "revoke_key":
        bound.update(key=subject["key"]["sha"], links=subject["links"], elsewhere=subject["elsewhere"])
    elif kind == "add_passkey":
        bound["passkey"] = subject["passkey"]
    elif kind == "remove_passkey":
        bound.update(passkeys=[entry["id"] for entry in subject["passkeys"]], all=bool(subject["all"]))
    elif kind == "enable":
        bound.update({name: bool(subject[name]) for name in ("enabled", "force", "hosting")})
    elif kind == "undo":
        bound.update(receipt=subject["receipt"], params=subject["params"], elevated=bool(subject["elevated"]))
    else:
        bound["plan"] = {name: subject["plan"].get(name) for name in _PLAN_FACTS}
    return json.loads(json.dumps(bound, sort_keys=True, default=str))


def summary(subject: dict) -> list[str]:
    """The owner's words for the change, from the server's own reading (one fact a line)."""
    account = subject.get("account") or {}
    lines = [f"Ouroboros installation: {subject.get('installation', '')}",
             f"Windows account: {account.get('name') or 'unknown'} ({account.get('sid') or 'unknown SID'})"]
    kind = subject["kind"]
    if kind == "revoke_key":
        return [*lines, *_revoke_lines(subject)]
    if kind == "add_passkey":
        return [*lines, *_passkey_lines(subject)]
    if kind == "remove_passkey":
        return [*lines, *_remove_passkey_lines(subject)]
    if kind == "enable":
        if not subject["enabled"]:
            return [*lines, "Turn off accepting connections from your other computers. Start at sign-in and keep "
                            "running stay as they are; computers already linked keep connecting until you remove "
                            "them in Circles."]
        cli = ("Install this app's ouroboros command, replacing the different program now named ouroboros."
               if subject["force"] else "Install this app's ouroboros command for this account.")
        return [*lines, cli, "Start Ouroboros when you sign in to Windows and keep it running after its window closes.",
                "Accept connections from your other computers and listen for linked computers."]
    if kind == "undo":
        return [*lines, *_undo_lines(subject["receipt"], subject["elevated"])]
    plan = subject["plan"]
    if plan.get("key_line"):
        lines.append(f"Key: {plan['key_line'].split()[0]} {fingerprint(plan['key_line'])}")
    if plan.get("networks"):
        lines.append("Networks to mark home or work: "
                     + ", ".join(f"“{entry['name']}” ({entry['id']})" for entry in plan["networks"]))
    steps = [_STEPS[name] for name in plan.get("actions") or () if name in _STEPS]
    if plan.get("user_key"):
        steps.append("Add the key to this account's own key file.")
    lines += [f"- {step}" for step in steps] or ["Nothing to change: everything here is already in place."]
    if plan.get("key_by_hand"):
        lines.append("The key is not written: the SSH server reads this account's keys from a file Setup does not "
                     "write.")
    if plan.get("manual"):
        lines.append("Left as they are (set up outside Ouroboros): " + ", ".join(plan["manual"]) + ".")
    if plan.get("actions"):
        lines.append("Windows then asks for administrator approval in a window titled Windows PowerShell.")
    return lines


def _revoke_lines(subject: dict) -> list[str]:
    key, links = subject["key"], subject["links"]
    lines = [f"Key: {key['type']} {key['fingerprint']}" + (f" ({key['comment']})" if key["comment"] else ""),
             "- Remove the line Ouroboros added for this key from this account's own key file. Its other lines, the "
             "SSH server and the firewall stay as they are; no administrator approval is needed."]
    if subject["elsewhere"]:
        lines.append("Ouroboros leaves in the key file " + "; ".join(subject["elsewhere"]) + ".")
    lines.append("Other ways of signing in and SSH sessions already open are unchanged.")
    if subject["others"]:
        lines.append(f"{subject['others']} other key(s) Ouroboros added stay.")
    if links:
        lines.append("Linked computers keep their Circles link until you remove it there (Ouroboros cannot tell which "
                     "of them signs in with this key): " + ", ".join(f"“{link['label'] or link['link_id']}”"
                                                                     for link in links) + ".")
    return lines


def _passkey_lines(subject: dict) -> list[str]:
    passkey = subject["passkey"]
    return [f"Website: {passkey['origin']}", f"Passkey: “{passkey['name']}” ({passkey['fingerprint']})",
            f"Match code: {passkey['code']}. It must match the code that device shows; it is a check, not a secret.",
            "- From a browser at this website, this passkey can approve adding or removing this account's own SSH "
            "keys (on a standard account whose keys are in its own key file) and adding or removing passkeys.",
            "Turning connections on or off, Setup, Undo and every change that needs administrator rights are still "
            "approved only on this computer.",
            "A synced passkey works on every device it syncs to. Remove it to stop that."]


def _remove_passkey_lines(subject: dict) -> list[str]:
    lines = [f"Passkey: “{entry['name']}” ({entry['fingerprint']}) at {entry['origin']}" for entry in subject["passkeys"]]
    if subject["all"]:
        lines.append("- Remove every passkey: approval from other devices is off, and changes are then approved only "
                     "in the Ouroboros app on this computer.")
        if subject["pending"]:
            lines.append(f"- Discard {subject['pending']} new passkey(s) still waiting to be added.")
    else:
        lines.append("- Remove this passkey: it no longer approves changes from another device.")
        if subject["others"]:
            lines.append(f"{subject['others']} other passkey(s) stay.")
    lines += ["Approvals given with it that no change has used yet are withdrawn, and a passkey answer still in "
              "progress is refused.",
              "Your SSH keys stay as they are: a computer that signs in with one keeps signing in until you remove that "
              "key under Keys Ouroboros added."]
    return lines


def _undo_lines(receipt: dict, elevated: bool) -> list[str]:
    keys = receipt["key_lines_added"]
    put_back = [("installed", "Stop and turn off the OpenSSH Server it installed (it stays installed)."),
                ("service_before", "Put the SSH server service's start back as it was."),
                ("rule_created", "Remove the firewall rule it added, unless it changed since."),
                ("rule_before", "Put the firewall rule back as it was, unless it changed since."),
                ("group_added", "Take this account out of the OpenSSH Users group."),
                ("config_lines_added", "Remove the lines it added to the SSH server's settings.")]
    scoped = bool(receipt.get("rule_scope_sha256")) and receipt.get("rule_after") is not None
    lines = [f"- {words}" for name, words in put_back if receipt[name] not in (None, False, [])
             and (scoped or name not in ("rule_created", "rule_before"))]
    rule = receipt["rule_before"]
    if not scoped and (receipt["rule_created"] or rule):
        back = (f"set it back to {'on' if rule['enabled'] else 'off'} for {', '.join(rule['profile'])} networks"
                if rule else "remove it")
        lines.append(f"- Leave the firewall rule {RULE_NAME} (OpenSSH SSH Server) as it is: this record does not hold "
                     f"how Setup left it, so Ouroboros cannot tell it from a rule changed since. To undo it, {back} in "
                     "Windows Defender Firewall yourself.")
    if receipt["network_before"]:
        lines.append("- Mark these networks public again: "
                     + ", ".join(f"“{n['name']}” ({n['id']})" for n in receipt["network_before"]))
    for side, words in (("admin", "the administrators' key list"), ("user", "this account's own key file")):
        if keys[side]:
            lines.append(f"- Remove {len(keys[side])} key line(s) it added to {words}.")
    if receipt.get("keys_set_aside"):
        lines.append("An earlier test version set this account's key file aside as " + ", ".join(
            receipt["keys_set_aside"]) + ". Ouroboros leaves those files where they are; to use a key in one again, "
            "copy its line into .ssh/authorized_keys yourself.")
    lines.append("Other computers may then no longer reach this one.")
    if elevated:
        lines.append("Windows then asks for administrator approval in a window titled Windows PowerShell.")
    return lines


def _basis(preview_id: str, operation: str, request: dict, bound: dict, epoch: int) -> str:
    text = json.dumps({"nonce": _NONCE, "id": preview_id, "epoch": epoch, "operation": operation, "request": request,
                       "facts": bound}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def _prune(now: float) -> None:
    """Forget expired previews; one made stale by a used approval stays until then, so its press is told so."""
    for preview_id in [pid for pid, entry in _PREVIEWS.items() if entry["expires"] <= now]:
        del _PREVIEWS[preview_id]


def _state(entry: dict, now: float) -> str:
    if entry["expires"] <= now or entry["epoch"] != _EPOCH:
        return "stale"
    return "approved" if entry["approved"] else "pending"


def open_preview(operation: str, request: dict, subject: dict) -> dict:
    """Keep one preview of the change ``subject`` describes; nothing on the computer changes."""
    if operation not in OPERATIONS or subject.get("kind") != operation:
        raise HostingError("invalid_request", f'"operation" is one of {", ".join(OPERATIONS)}', 400)
    bound, lines = facts(subject), summary(subject)
    with _LOCK:
        now = _clock()
        _prune(now)
        while len(_PREVIEWS) >= MAX_OPEN:  # the oldest goes first
            del _PREVIEWS[min(_PREVIEWS, key=lambda pid: _PREVIEWS[pid]["expires"])]
        preview_id = secrets.token_hex(16)
        _PREVIEWS[preview_id] = {"operation": operation, "request": json.loads(json.dumps(request)), "facts": bound,
                                 "lines": lines, "epoch": _EPOCH, "expires": now + TTL_SEC, "approved": False,
                                 "elevated": bound["elevated"], "local_only": remote_scope(subject), "by": "",
                                 "remote_approved": False,
                                 "basis": _basis(preview_id, operation, request, bound, _EPOCH)}
        return _view(preview_id, _PREVIEWS[preview_id], now)


def _view(preview_id: str, entry: dict, now: float) -> dict:
    return {"preview_id": preview_id, "operation": entry["operation"], "title": TITLES[entry["operation"]],
            "lines": list(entry["lines"]), "basis": entry["basis"], "state": _state(entry, now),
            "elevated": entry["elevated"], "remote": not entry["local_only"], "local_only": entry["local_only"],
            "expires_in": max(0, int(entry["expires"] - now))}


def read_preview(preview_id: str) -> dict:
    """A preview's words and state (``pending``, ``approved`` or ``stale``); 404 ``preview_unknown``. Passive."""
    with _LOCK:
        entry = _PREVIEWS.get(preview_id) if isinstance(preview_id, str) else None
        if entry is None:
            raise HostingError("preview_unknown", "this approval request is unknown or was already used; open it "
                               "again", 404)
        return _view(preview_id, entry, _clock())


def approve(preview_id: str, basis: str, *, by: str = "desktop", remote: bool = False) -> bool:
    """A trusted origin's approval of the preview it showed: only that unexpired preview at the current epoch; a
    ``remote`` one (a passkey) only a preview in its scope (``remote_scope``). ``by`` names who approved."""
    with _LOCK:
        entry = _PREVIEWS.get(preview_id)
        if entry is None or _state(entry, _clock()) == "stale" or not secrets.compare_digest(entry["basis"], basis) \
                or (remote and (entry["elevated"] or entry["local_only"] or entry["operation"] not in REMOTE)):
            return False
        entry.update(approved=True, by=by, remote_approved=remote)
        return True


def withdraw(approvers: set[str]) -> int:
    """Take back the approvals ``approvers`` gave that no press used yet; how many."""
    with _LOCK:
        taken = [entry for entry in _PREVIEWS.values() if entry["approved"] and entry["by"] in approvers]
        for entry in taken:
            entry.update(approved=False, by="", remote_approved=False)
        return len(taken)


def receive_pipe_approval(*words: str) -> None:
    """The server's half of the desktop dialog: one line read from the launcher's private stdin pipe, its words after
    ``hosting_approve`` (the preview id and the basis). Never raises: the same reader carries the launcher's Quit."""
    preview_id, basis = words if len(words) == 2 else ("", "")
    try:
        if HEX32.fullmatch(preview_id or "") and HEX32.fullmatch(basis or "") and approve(preview_id, basis):
            log.info("Windows hosting change %s approved in the desktop app", preview_id[:8])
        else:
            log.warning("A Windows hosting approval from the desktop app matched no open preview")
    except Exception:
        log.warning("A Windows hosting approval from the desktop app could not be read", exc_info=True)


def _refusal(entry: dict | None, operation: str, request: dict, now: float) -> HostingError | None:
    if entry is None or entry["operation"] != operation or entry["request"] != request:
        return HostingError("owner_approval_required", "approve this change first, in the Ouroboros app on this "
                            "Windows computer or with your passkey", 403)
    if _state(entry, now) == "stale":
        return HostingError("approval_stale", "this approval is no longer current; review the change again", 409)
    if not entry["approved"]:
        return HostingError("owner_approval_required", "this change has not been approved yet, in the Ouroboros app "
                            "on this Windows computer or with your passkey", 403)
    return None


def require(preview_id: str, operation: str, request: dict) -> None:
    """Refuse a press before it reads or changes anything unless its preview is approved; consumes nothing."""
    with _LOCK:
        entry = _PREVIEWS.get(preview_id) if isinstance(preview_id, str) else None
        if (refused := _refusal(entry, operation, request, _clock())) is not None:
            raise refused


def consume(preview_id: str, operation: str, request: dict, subject: dict) -> None:
    """The one use of an approval, right before the first effect: the subject read now must give the approved basis."""
    global _EPOCH
    with _LOCK:
        now = _clock()
        entry = _PREVIEWS.get(preview_id) if isinstance(preview_id, str) else None
        if (refused := _refusal(entry, operation, request, now)) is not None:
            raise refused
        bound = facts(subject)
        if not secrets.compare_digest(entry["basis"], _basis(preview_id, operation, request, bound, _EPOCH)) \
                or (entry["remote_approved"] and not bound["remote"]):
            del _PREVIEWS[preview_id]
            raise HostingError("approval_stale", "this computer changed after the change was approved; review it "
                               "again", 409)
        del _PREVIEWS[preview_id]
        _EPOCH += 1
        _prune(now)


def consumer(preview_id: str, operation: str, request: dict) -> Callable[[dict], None]:
    """The ``consent`` a mutating handler hands its core step."""
    return lambda subject: consume(preview_id, operation, request, subject)


# --- the desktop app's side: native dialog, then the private pipe ------------------------------------------------------

def request_desktop_approval(port: int, preview_id: str, confirm_fn: Callable[[str, str], bool] | None,
                             send_stdin: Callable[[bytes], bool] | None) -> dict:
    """Read the server's preview over 127.0.0.1, ask one native dialog with its lines and write ``hosting_approve
    <id> <basis>`` to the private launcher->server pipe. Reports submission, not the outcome."""
    if not HEX32.fullmatch(preview_id or ""):
        return {"submitted": False, "error": "This approval request is not one the local server opened."}
    if not (port and confirm_fn and send_stdin):
        return {"submitted": False, "error": "This desktop app cannot send an approval to the local server now."}
    try:
        url = f"http://127.0.0.1:{int(port)}/api/windows-hosting/preview/{preview_id}"
        with urllib.request.urlopen(url, timeout=15) as resp:  # noqa: S310 - loopback, fixed path
            preview = json.loads(resp.read().decode("utf-8") or "{}")
    except (OSError, ValueError) as exc:
        return {"submitted": False, "error": f"Could not read the change from the local server: {exc}"}
    lines = preview.get("lines") if isinstance(preview, dict) else None
    basis = str(preview.get("basis") or "") if isinstance(preview, dict) else ""
    if not (isinstance(lines, list) and lines and all(isinstance(line, str) for line in lines)) \
            or not HEX32.fullmatch(basis) or preview.get("state") != "pending":
        return {"submitted": False, "error": "The change could not be read or is no longer waiting; nothing was sent."}
    if not confirm_fn(str(TITLES.get(preview.get("operation"), "Change Windows hosting?")), "\n".join(lines)):
        return {"submitted": False, "cancelled": True}
    if not send_stdin(f"hosting_approve {preview_id} {basis}\n".encode("ascii")):
        return {"submitted": False, "error": "The desktop app could not send the approval to the local server."}
    return {"submitted": True}


class DesktopHostingApproval:
    """The desktop bridge's ``request_windows_hosting_approval``; ``launcher.MainApi`` supplies ``_private_pipe``
    (the live port and the private stdin writer) and ``_native_confirm``. Without them it sends nothing."""

    _private_pipe = None

    def request_windows_hosting_approval(self, preview_id: str = "") -> dict:
        try:
            port, send = self._private_pipe() if self._private_pipe is not None else (0, None)
            return request_desktop_approval(port, str(preview_id or ""), getattr(self, "_native_confirm", None), send)
        except Exception as exc:
            log.warning("Windows hosting native approval failed: %s", exc, exc_info=True)
            return {"submitted": False, "error": f"Native confirmation failed: {exc}"}
