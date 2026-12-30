"""Shared facts of the desktop-agents channel: statuses, the signed header, safe readers.

Stdlib only, but for four facts the host owns: its credential masking (``redact``), the path of its
own command (``signed_text``), its installation's process-scope marker (``child_env``) and the person's home, where
the connections write and the host's uninstall and Reset look (``operator_home``). Every reader here
is passive: SQLite opens read-only (``immutable`` only for a rollback-journal file, never for WAL, whose readers
must see the ``-wal`` file), JSONL tails read bounded byte windows, and nothing in this module writes outside the
skill's state dir.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shlex
import sqlite3
import subprocess
from typing import Any, Callable, Iterable, Optional
from urllib.parse import unquote, urlsplit

from ouroboros.contracts.skill_payload_policy import operator_home

PROGRAMS = ("claude_code", "codex", "cursor", "antigravity")
DISPLAY = {"claude_code": "Claude Code", "codex": "Codex", "cursor": "Cursor", "antigravity": "Antigravity"}
SEND_NOW, NEXT_TURN = "now", "next_turn"

# The typed outcomes of a send or a read (never a fake success, never a silent fallback).
DELIVERED_REPLIED = "delivered_replied"
DELIVERED_WAITING = "delivered_waiting"
DELIVERED_STEERED = "delivered_steered"  # accepted into an existing turn; no separate answer, not proof of reading
OFFERED_CURRENT_TURN = "offered_current_turn"  # a cooperative read is still possible, but none is confirmed
QUEUED_NEXT_TURN = "queued_next_turn"
QUEUED_HELD = "queued_held"
MISSED_NOW = "missed_now"  # deferred, or timely take not confirmed; do not resend the original letter
HELD_BY_RECIPIENT = "held_by_recipient"  # the chat keeps what it was given until its person goes on; nothing sent
SESSION_BUSY = "session_busy"  # the chat works on a turn now; nothing sent
CURRENT_TURN_UNAVAILABLE = "current_turn_unavailable"  # a letter only for the turn running now: no road ensures it
CURRENT_TURN = ("this chat has no proven way to accept the letter into its running turn without starting or "
                "interrupting a turn; nothing was queued or sent")
SESSION_CLOSED = "session_closed"
SESSION_NOT_RUNNING = "session_not_running"
SESSION_NOT_STARTED = "session_not_started"
SESSION_NOT_FOUND = "session_not_found"
ADAPTER_NOT_CONNECTED = "adapter_not_connected"
AUTH_REQUIRED = "auth_required"  # the program's own sign-in is missing, expired or revoked; no other account is tried
ACCESS_REFUSED = "access_refused"  # the recipient refused this sender's rights at send; never routed around
PROTOCOL_UNSUPPORTED = "protocol_unsupported"
UNSUPPORTED = "unsupported"  # this transport cannot run on this platform; nothing was sent
TRANSPORT_UNVERIFIED = "transport_unverified"  # its guard is not yet verified (``reason_code`` names it); nothing sent
REPLY_AMBIGUOUS = "reply_ambiguous"  # the answer could not be tied to our letter; nothing was forwarded
SENT_UNCONFIRMED = "sent_unconfirmed"  # the letter may have arrived, with no receipt: watched, never resent
FAILED = "failed"
WAITING_STATES = frozenset({DELIVERED_WAITING, QUEUED_NEXT_TURN})
# The transport took the letter or may have; any other answer of an adapter is its refusal before anything left.
_LAUNCHED = WAITING_STATES | {QUEUED_HELD, DELIVERED_STEERED, SENT_UNCONFIRMED}
STOPPED = "the task was stopped before sending; nothing was sent"  # the detail of a ``failed`` that proves no effect
QUEUE_DELIVERY = "AGENT_HOST_SEND_DELIVERY_QUEUE"  # the Cursor receipt that can identify an ordinary turn
INTERRUPTED_DELIVERY = "AGENT_HOST_SEND_DELIVERY_INTERRUPTED"  # the previous turn, not this letter's answer

# What a look at a chat says of a letter still owed an answer, as the record's status (``cursor_observed_status``): the
# look is the current state, and the transport's receipt stays history, so yesterday's queue placement is never read
# as where the letter is now.
OBSERVED_STATUS = {"queued": QUEUED_NEXT_TURN, "queued_held": QUEUED_HELD, "running": DELIVERED_WAITING,
                   "held": QUEUED_HELD, "taken": DELIVERED_WAITING, "unconfirmed": SENT_UNCONFIRMED,
                   "replied": DELIVERED_WAITING, "ambiguous": REPLY_AMBIGUOUS, "interrupted": FAILED}
CURSOR_REPLY_PROOF = "cursor_sole_input_v2"
REPLY_PROOFS = {"codex": "codex_sole_input_v2", "cursor": CURSOR_REPLY_PROOF,
                "claude_code": "claude_sole_input_v1", "antigravity": "antigravity_sole_input_v1"}

MAX_MESSAGE_CHARS = 16000
MAX_TURN_CHARS = 4000
MAX_REPLY_CHARS = 32000  # an answer kept for desktop_agent_read; a room note carries at most NOTE_MAX_CHARS of it
NOTE_MAX_CHARS = 8000  # the agent-note door's text limit (owner_mailbox.TASK_MESSAGE_MAX_CHARS)
NOTE_MAX_HOP = 99  # that door takes one or two digits (gateway/agent_note.py); the header and the record count on

REF_RE = re.compile(r"\[Message from Ouroboros · room: .{0,200}? · ref: (dag-[0-9a-f]{12}) · hop: (\d+)\]")
HOP_RE = re.compile(r"·\s*hop:\s*(\d+)\]")
# The same pattern guards hooks/fence.py (stdlib-only, run outside this package); a test keeps the two equal.
_SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_-]{16,}|xox[a-z]-[A-Za-z0-9-]{10,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}"
    r"|(?i:(?:api[_-]?key|token|secret|password|authorization)\s*[:=]\s*)\S{8,})")


# What a program's own CLI inherits from this process, by exact name (Windows names compared upper-case): its path,
# locale, temp folder, the platform's own variables and the network proxy/CA settings. Nothing else passes: no
# Ouroboros host token or service address, no provider key, no engine session variable. A program's own profile
# (``CLAUDE_CONFIG_DIR``, ``CODEX_HOME``, ``XDG_*``) passes only outside an engine's scoped home, and a caller's
# explicit binding always wins.
_INHERITED = frozenset({
    "PATH", "LANG", "LANGUAGE", "TERM", "TZ", "USER", "LOGNAME", "SHELL", "TMPDIR", "TMP", "TEMP",
    "HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY", "SSL_CERT_FILE", "SSL_CERT_DIR", "NODE_EXTRA_CA_CERTS",
    "SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "SYSTEMDRIVE", "HOMEDRIVE", "HOMEPATH", "APPDATA", "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "OS"})
_PERSON_BOUND = frozenset({"CLAUDE_CONFIG_DIR", "CODEX_HOME", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
                           "XDG_CACHE_HOME", "XDG_RUNTIME_DIR"})


def inherited(name: str) -> bool:
    """Whether a program's CLI may inherit this variable of ours (``child_env``)."""
    key = name.upper()
    return key in _INHERITED or key.startswith("LC_") or (key in _PERSON_BOUND and not scoped())


def windows() -> bool:
    """The one platform decision this skill's routes and environment follow (a test may stand in for Windows)."""
    return os.name == "nt"


def local_path(value: Any) -> str:
    """The local folder a workspace value names, as this platform writes it: a ``file:`` URI decoded once (spaces,
    Cyrillic, an encoded drive colon), ``''`` for another scheme or host; on Windows ``/c:/Users/x`` and
    ``c:/Users/x`` become ``c:\\Users\\x``. Any other plain path is returned as given."""
    text = str(value or "")
    if "://" in text:
        parts = urlsplit(text)
        if parts.scheme.lower() != "file" or parts.netloc not in ("", "localhost"):
            return ""
        text = unquote(parts.path)
    if windows() and (drive := re.fullmatch(r"/?([A-Za-z]:)([/\\].*)?", text, re.DOTALL)):
        text = drive.group(1) + (drive.group(2) or "\\").replace("/", "\\")
    return text


def fence() -> Any:
    """``hooks/fence.py``: the one loopback client and listener the hooks, the Antigravity sidecar and this skill share
    (stdlib, loaded by path because the hooks run it outside this package)."""
    if not _FENCE:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "_desktop_agents_fence", pathlib.Path(__file__).resolve().parent.parent / "hooks" / "fence.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _FENCE.append(module)
    return _FENCE[0]


_FENCE: list = []


def scoped() -> bool:
    """True inside an engine's scoped HOME, whose inherited program homes are the engine's, not the person's."""
    return bool(os.environ.get("CLAUDEXOR_OPERATOR_HOME", "").strip())


def program_dir(env_name: str, default: str) -> pathlib.Path:
    """A program's own profile directory (``CLAUDE_CONFIG_DIR``, ``CODEX_HOME``...) for the person."""
    named = os.environ.get(env_name, "").strip()
    return pathlib.Path(named) if named and not scoped() else operator_home() / default


def child_env(**extra: str) -> dict:
    """Environment for a program's own CLI: the allowed inherited variables (``inherited``), the person's home, this
    installation's scope marker (a ``NAME=1`` with no secret in it, the way the host's companions and services keep
    it: Emergency Stop finds the child by it even after the worker that started it is gone), and the caller's explicit
    bindings (its profile, the letter). Task and engine-run markers are not passed: the child is not that work's."""
    from ouroboros.process_scope import installation_scope_entries

    env = {k: v for k, v in os.environ.items() if inherited(k)}
    env.update(installation_scope_entries())
    env["HOME"] = str(operator_home())
    if windows():
        env["USERPROFILE"] = str(operator_home())
    env.update(extra)
    return env


def short_id(session_id: str) -> str:
    return str(session_id or "")[:8]


def header(room: str, corr_id: str, hop: int) -> str:
    return f"[Message from Ouroboros · room: {room} · ref: {corr_id} · hop: {hop}]"


def signed_text(message: str, *, room: str, corr_id: str, hop: int, program: str, session_id: str,
                return_to: dict, installation: str = "") -> str:
    """The non-removable signature every outbound message begins with (the owner's choice: no permission, a signature).
    Its CLI recipe leads to the room that asked (``return_to``; ``room`` is only its name for the reader) and is left
    out where no note can reach that work (``_note_room``). It names this installation's own command by its path,
    since installing an ``ouroboros`` command is optional and the agent's shell has its own PATH; only with no such
    path known does it say ``ouroboros``. It carries the chat's full return address (program, whole session id, this
    ref); the label is only a name, since the short ids of two chats can share their first characters.
    ``installation`` is this Ouroboros's data folder (``--installation``): the command posts only to the server that
    folder proves its own, never to whatever the agent's shell would reach by default (another installation's port,
    ``OUROBOROS_URL``). On Windows that command is a ``.cmd`` file, which ``cmd.exe`` parses again whatever the
    agent's own shell quoted (``&``, ``%``, line breaks, non-ASCII), so that folder goes as the hex of its UTF-8
    (``--installation-hex``: absolute, so an app's older outer command, which says no caller folder, still takes it)
    and the message as UTF-8 on standard input; every word there is plain in every shell (``_windows_recipe``)."""
    from ouroboros.packaged_cli import installed_command

    opening = (f"{header(room, corr_id, hop)}\n"
               "(Sent by Ouroboros, not typed directly by the user. Reply normally in this chat")
    to = _note_room(return_to)
    if to is None:
        return f"{opening}.)\n\n{message}"
    command = installed_command() or ["ouroboros"]
    label = f"{DISPLAY.get(program, program)} ({short_id(session_id)})"
    origin_hop = min(hop, NOTE_MAX_HOP)
    if windows():
        how = _windows_recipe(command[0], label, program, session_id, corr_id, origin_hop, to, installation)
    else:
        where = (f" --installation {_quote(installation)}" if installation else "") + to
        how = (f"run: {shlex.join(command)} chat send --from-agent {_quote(label)}{where} --origin-program {program} "
               f"--origin-session {_quote(session_id)} --correlation-id {corr_id} --origin-hop {origin_hop} "
               '-- "<message>"')
    # An answer mixed into work already under way cannot be proven to be this letter's, so it would not come back.
    return (f"{opening}. If this reached you during work already in progress and needs its own answer, send that "
            "answer once by the command here and do not repeat it in the chat. For that, or to start a new message to "
            f"Ouroboros later, {how})\n\n{message}")


_PLAIN = re.compile(r"[A-Za-z0-9._:-]{1,256}")  # a word no shell (bash, PowerShell, cmd.exe) reads anything into
# A Windows path that means the same in double quotes in all three shells: no ``%``, ``$``, backtick, ``&``, ``^``.
_WINDOWS_PATH = re.compile(r"[A-Za-z]:(?:\\[\w .()+~@'-]+)+")


def _note_room(return_to: dict) -> Optional[str]:
    """The recipe's room words for the address the host gave the sending work: ``--project`` and its Project's id, no
    word for Main (a note with ``--correlation-id`` and no room lands there), None where no note can reach that work.
    Never the recipient's folder: it can belong to another Project, and the one that asked may have none. A Project
    id is one ``_PLAIN`` word by its own grammar; any other value is no id and gets no recipe, not Main's."""
    if project := return_to.get("project_id"):
        return f" --project {project}" if _PLAIN.fullmatch(project) else None
    return "" if return_to.get("chat_id") == 1 else None


def _windows_recipe(command: str, label: str, program: str, session_id: str, corr_id: str, hop: int,
                    to: str, installation: str = "") -> str:
    """The command's path (``_WINDOWS_PATH``, else the bare ``ouroboros``) and one label of letters, spaces and
    parentheses in double quotes, every other word from ``_PLAIN`` or hex: the same meaning in PowerShell (which runs
    a quoted path only after ``&``), Git Bash and ``cmd.exe``; an id that is not plain is left out rather than quoted.
    The message goes in on standard input (``--text-file -``), or from a file in the agent's own scratch folder,
    never one in the person's workspace."""
    path = _WINDOWS_PATH.fullmatch(command)
    name = label if _PLAIN.fullmatch(short_id(session_id)) else DISPLAY.get(program, program)
    session = f" --origin-session {session_id}" if _PLAIN.fullmatch(str(session_id or "")) else ""
    where = (f" --installation-hex {installation.encode('utf-8').hex()}" if installation else "") + to
    return ("run with the message as UTF-8 on standard input: " + (f'"{command}"' if path else "ouroboros")
            + f' chat send --from-agent "{name}"{where} '
            f"--origin-program {program}{session} --correlation-id {corr_id} --origin-hop {hop} --text-file - "
            "(or --text-file with a UTF-8 file in your own scratch folder"
            + ("; PowerShell needs & before the quoted path)" if path else ")"))


def letter_digest(text: str) -> str:
    """The identity of one signed letter's exact text (line ends and outer blank space aside)."""
    return hashlib.sha256(str(text).replace("\r\n", "\n").strip().encode("utf-8")).hexdigest()


def is_our_letter(text: Optional[str], mark: dict) -> bool:
    """Provenance, not quotation: the recorded input is exactly the letter sent (``letter_sha256`` in the send mark).
    A text that only quotes our reference is someone's words; a mark without the digest proves nothing."""
    sha = str(mark.get("letter_sha256") or "")
    return bool(sha) and text is not None and letter_digest(text) == sha


def _quote(value: str) -> str:
    """One POSIX shell word for the recipe (bash and zsh, the agents' shells off Windows)."""
    return "'" + str(value).replace("'", "'\\''") + "'"


def hop_of(text: str) -> int:
    """The hop a quoted Ouroboros header carries, else 0."""
    found = HOP_RE.search(str(text or ""))
    return int(found.group(1)) if found else 0


def redact(text: Any, limit: Optional[int] = MAX_TURN_CHARS) -> str:
    """Another program's words as they may be shown or kept: the host's own credential masking over the whole text (it
    raises rather than pass on what it could not mask), then ``_SECRET_RE`` for the shapes that leaves (a short
    ``password:``, a Slack token), and only then the cut, its omission named; ``limit=None`` keeps all of it. A text
    still to be matched with a letter (``is_our_letter``) is never masked first."""
    from ouroboros.utils import sanitize_tool_result_for_log

    clean = _SECRET_RE.sub("[redacted]", sanitize_tool_result_for_log(str(text or ""), strict=True))
    if limit is None or len(clean) <= limit:
        return clean
    return clean[:limit] + f" [... {len(clean) - limit} more chars]"


def store_gap(exc: Exception) -> dict:
    """A failed lookup says nothing about whether the conversation is closed."""
    return {"state": "unknown", "turns": [{"gap": f"the chat index cannot be read ({type(exc).__name__})"}]}


def held_detail(record: dict, mine: bool, held: str) -> str:
    """Why a send to a chat or thread whose earlier letter may still wait was refused; that letter's id only for the
    room that sent it, which can read it (another room learns only that one waits)."""
    which = f"; it is {record.get('corr_id')}, from this room: read it by that correlation_id" if mine else ""
    return f"{held}{which}; nothing was queued"


def cursor_observed_status(observed: str, taken: bool) -> str:
    """A fresh socket look owns placement. Gaps preserve evidence of a take, never an old queue position."""
    if observed == "steered":
        return DELIVERED_STEERED if taken else SENT_UNCONFIRMED
    if taken and observed in ("unconfirmed", "unread", "unmasked"):
        return DELIVERED_WAITING
    return OBSERVED_STATUS.get(observed, SENT_UNCONFIRMED)


def transport_history(record: dict) -> dict:
    """What the transport said then, separate from a Cursor socket letter's current placement."""
    return {key: record[f"transport_{key}"] for key in ("status", "detail")
            if record.get(f"transport_{key}") not in (None, "")}


def cursor_socket(record: dict) -> bool:
    return record.get("program") == "cursor" and not record.get("via_hook")


def peer_now(record: dict) -> bool:
    """These two live carriers acknowledge submission before the recipient proves a take."""
    return record.get("delivery") == SEND_NOW and record.get("program") in ("claude_code", "antigravity")


_TAKERS = frozenset(PROGRAMS)  # adapters with an independently attested take, not all placements guarantee one


def letter_taken(record: dict, mark: Optional[dict] = None) -> bool:
    """Positive evidence the chat took the letter, independent of model reading and reply attribution."""
    return record.get("program") in _TAKERS and any(
        (position or {}).get("took") is True
        for position in (mark, record.get("pre_send_watermark"), record.get("queue_observation")))


NOT_SENT, UNCONFIRMED, TAKEN, WATCH_ENDED, NOT_DELIVERED = (
    "not_sent", "unconfirmed", "taken", "watch_ended", "not_delivered")
_PLACED = {OFFERED_CURRENT_TURN: "offered", QUEUED_NEXT_TURN: "queued", QUEUED_HELD: "held"}


def letter_fate(record: dict, mark: Optional[dict] = None, *, observed: str = "") -> str:
    """What became of the letter itself, in one word, apart from its timing (``missed_now``) and its answer
    (``reply_status``). A transport's acceptance is ``unconfirmed``, never a take. A watch that ran out without one
    (``watch_ended``) proves no failure either; ``not_sent`` and ``not_delivered`` are known: refused before anything
    left, or accepted here and never handed to the chat."""
    state, status, sent = record.get("state"), record.get("status"), record.get("transport_status")
    # A proven miss of the offered turn, or a letter that needed the watcher's grant and never got one.
    withheld = status == CURRENT_TURN_UNAVAILABLE or (
        record.get("authority_epoch") and not record.get("granted_at") and not record.get("codex_offer"))
    if letter_taken(record, mark) or observed == "replied" or state in ("reply_to_post", "replied"):
        return TAKEN
    if state in ("pending_send", "waiting_reply") and not (observed == "lost" and withheld):
        # A look that saw no place, or failed, leaves no old queue position as if it were known now.
        return _PLACED.get(OBSERVED_STATUS.get(observed, SENT_UNCONFIRMED) if observed else status, UNCONFIRMED)
    if state == FAILED:
        # The first sidecar also reported a nonzero exit as failed. Neither its grant nor sent_at
        # distinguishes that from a launch refusal. Both pre_send_state and delivery came later.
        if (sent == FAILED and record.get("program") == "antigravity" and record.get("granted_at")
                and "delivery" not in record and "pre_send_state" not in (record.get("pre_send_watermark") or {})):
            return WATCH_ENDED
        # Before 1.1.8 a stop between reservation and transport had neither receipt field.
        stopped = (status == FAILED and "transport_status" not in record and "sent_at" not in record
                   and not record.get("authority_epoch") and not record.get("granted_at"))
        if stopped or sent and sent not in _LAUNCHED:
            return NOT_SENT
    return NOT_DELIVERED if withheld else WATCH_ENDED


def turn_facts(record: dict, mark: Optional[dict] = None, *, observed: str = "") -> dict:
    """One projection of the letter's fate, turn effect and separate reply, from the send record and an optional
    passive look.

    A provider's queue delivery mode is not its current placement. An interruption of the prior turn says
    nothing about whether this letter's turn ran. An observed steer needs a take and never implies a reply.
    """
    mark = mark if mark is not None else record.get("pre_send_watermark") or {}
    took = letter_taken(record, mark)
    status = record.get("status")
    native_effect = record.get("turn_effect") or mark.get("turn_effect")
    steered = took and (status == DELIVERED_STEERED or "steered" in (observed, native_effect))
    offer = record.get("codex_offer") is True
    queued = ((record.get("missed_now") and not (offer or peer_now(record))) or record.get("transport_status") == QUEUED_NEXT_TURN
              or status in (QUEUED_NEXT_TURN, QUEUED_HELD) and not took)
    effect = ("steered" if steered else "interrupted" if native_effect == "interrupted" or record.get("interrupted")
              else "separate" if took and native_effect == "separate"
              else "queued" if native_effect == "queued" or queued else "unknown")
    if steered:
        reply = "not_separate"
    elif offer:
        reply = "unavailable"  # the shared turn cannot answer the letter separately, even if the take is not yet known
    elif status == DELIVERED_REPLIED or observed == "replied" or record.get("state") == "reply_to_post":
        reply = "replied"
    elif status == REPLY_AMBIGUOUS or observed == "ambiguous":
        reply = "ambiguous"
    elif observed == "unmasked" or record.get("at_expiry") == "answer_unmasked":
        reply = "withheld"
    elif observed in ("interrupted", "lost") or record.get("state") in ("failed", "expired"):
        reply = "unavailable"
    elif took and record.get("state") in ("pending_send", "waiting_reply"):
        reply = "pending"
    else:  # nothing is owed by a chat that may never have seen the letter
        reply = "unknown"
    turn = (mark.get("steer_turn_id") or mark.get("sent_turn_id")) if steered else None
    offer_status = ("taken" if steered else "pending" if status == OFFERED_CURRENT_TURN else
                    "not_taken" if status in (CURRENT_TURN_UNAVAILABLE, FAILED) else "unknown")
    fate = letter_fate(record, mark, observed=observed)
    hint = (record.get("program") == "claude_code" and fate in (UNCONFIRMED, WATCH_ENDED)
            and mark.get("bypass_seen_before_send") is True)
    return {"letter_fate": fate, **({"bypass_seen_before_send": True} if hint else {}),
            "turn_effect": effect, "reply_status": reply,
            **({"letter_taken": True} if took else {}),
            **({"offer_status": offer_status} if offer else {}),
            **({"turn_id": turn} if turn else {})}


def claude_separate_state(record: dict, mark: Optional[dict] = None) -> str:
    """Before Claude's exact standalone input: a timing observation, not a turn binding."""
    if record.get("program") != "claude_code" or record.get("delivery") != SEND_NOW:
        return ""
    mark = mark if mark is not None else record.get("pre_send_watermark") or {}
    if mark.get("turn_effect") == "separate" and mark.get("took") is True:
        return mark.get("pre_send_state") or "unknown"
    return ""


def missed_now(record: dict, observed: str = "", mark: Optional[dict] = None, *, wait_ended: bool = False) -> bool:
    """A recorded miss survives later takes. A separate start misses a turn already seen busy."""
    if record.get("missed_now") or claude_separate_state(record, mark) in ("busy", "running"):
        return True
    return (record.get("delivery") == SEND_NOW and not letter_taken(record, mark)
            and ((wait_ended and peer_now(record)) or observed in ("queued", "queued_held", QUEUED_NEXT_TURN,
                                                                  QUEUED_HELD)))


def show_placement(out: dict, missed: bool) -> dict:
    """Expose the requested timing and the current or last-known placement as separate facts."""
    if missed:
        out.update(status=MISSED_NOW, missed_now=True, placement_status=out.get("status"))
    return out


def listing_position(after: Any) -> Optional[list]:
    """A listing cursor as ``[program, time..., session_id]``; None for anything else."""
    try:
        found = json.loads(str(after))
    except ValueError:
        return None
    ok = isinstance(found, list) and len(found) in (3, 4) and isinstance(found[0], str) and isinstance(found[-1], str)
    return found if ok and all(isinstance(v, (int, float, str)) and not isinstance(v, bool) for v in found) else None


def listing_selector(keep: Optional[Callable[[dict], bool]], after: Optional[list], limit: int) -> Callable:
    """Select the folder's light rows past one listing position in descending order; one page and its next cursor.
    If needed, obtain each selected row's position from the adapter's ``position`` reader before sorting."""
    def select(rows: list[dict], position: Optional[Callable[[dict], list]] = None) -> tuple[list, Optional[list]]:
        found = [r for r in rows if keep is None or keep(r)]
        for row in found if position else ():
            row["_pos"] = position(row)
        try:
            found = sorted((r for r in found if after is None or r["_pos"] < after), key=lambda r: r["_pos"],
                           reverse=True)
        except TypeError:
            raise ValueError("this position belongs to another listing; list again without after") from None
        return found[:limit], (found[limit - 1]["_pos"] if len(found) > limit else None)
    return select


def within_path(path: Any, base: str) -> bool:
    """``path`` equals or lies within ``base`` by normalized components, including Windows paths and file URIs."""
    import ntpath
    import posixpath
    from pathlib import PurePosixPath, PureWindowsPath
    path, base = local_path(path), local_path(base)
    if not path or not base:
        return False
    flavour, pure = (ntpath, PureWindowsPath) if windows() else (posixpath, PurePosixPath)
    a, b = (pure(flavour.normcase(flavour.normpath(x))) for x in (path, base))
    return a == b or b in a.parents


def readonly_sqlite(path: pathlib.Path) -> sqlite3.Connection:
    """Open another program's database without writing. A WAL database with a live ``-wal`` file opens read-only
    so its newest pages stay visible; anything else opens immutable, which also creates no ``-wal``/``-shm`` files
    beside a database its program is not holding. Raises sqlite3.Error/OSError on anything unreadable."""
    with open(path, "rb") as handle:
        head = handle.read(20)
    wal = len(head) >= 20 and head[18] == 2 and head[19] == 2
    live = wal and file_size(path.with_name(path.name + "-wal")) > 0
    uri = path.resolve().as_uri() + ("?mode=ro" if live else "?mode=ro&immutable=1")
    conn = sqlite3.connect(uri, uri=True, timeout=1.0)
    conn.execute("PRAGMA query_only=1")
    return conn


SCAN_ROWS = 2_000  # chats one listing call reads by id, folder and time while looking for a folder's chats


def keyset_page(fetch: Callable[[Optional[list], int], list], keep: Optional[Callable[[dict], bool]],
                after: Optional[list], limit: int) -> tuple[list[dict], Optional[list], bool]:
    """One listing page of a store read newest first. ``fetch(after, n)`` returns at most ``n`` light rows
    (``session_id``, ``workspace_path``, ``_pos`` = ``[time, id]``) strictly past ``after`` in the store's order
    (time, then id, both descending); ``keep`` is the folder. Returns ``(page, next, stopped)``: at most ``limit``
    rows, and where the next page starts: past the last row shown while more match, past the last row read when
    ``SCAN_ROWS`` rows were read (``stopped``: more may match further back), None at the store's end. Without a
    folder one read of ``limit + 1`` rows serves. A position not of this shape raises ValueError."""
    if after is not None and not (len(after) == 2 and isinstance(after[1], str)):
        raise ValueError("this position belongs to another listing; list again without after")
    page: list[dict] = []
    read = 0
    while True:
        n = limit + 1 if keep is None else min(500, SCAN_ROWS - read)
        batch = fetch(after, n)
        read += len(batch)
        for row in batch:
            if keep is None or keep(row):
                if len(page) == limit:
                    return page, page[-1]["_pos"], False
                page.append(row)
            after = row["_pos"]
        if len(batch) < n:
            return page, None, False
        if read >= SCAN_ROWS:
            return page, after, True


GAP = "__gap__"  # a stand-in row for a record that could not be read: it proves nothing about what it held
OFFSET = "__offset__"  # the byte at which a record read by ``jsonl_window`` begins in its file
TAIL_BYTES = 400_000  # one backward read of a transcript
READ_TEXT_CHARS = 12_000  # the turn text after which a read adds no earlier turn; each turn shown is whole


def is_gap(row: dict) -> bool:
    return GAP in row


def _record(line: bytes) -> dict:
    """One JSONL line as a row, or a ``GAP`` row in its place."""
    try:
        row = json.loads(line.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return {GAP: "a record could not be decoded"}
    return row if isinstance(row, dict) else {GAP: "a record was not an object"}


def jsonl_after(path: pathlib.Path, offset: int, max_bytes: int = 4_000_000) -> tuple[list[dict], int]:
    """Whole JSON lines written after ``offset`` (a partial last line is left for the next read) and the new offset.
    At most ``max_bytes`` are read, from ``offset`` forward (never skipping ahead): a caller resumes from the
    returned offset, so a long turn is read in order across calls. A line that cannot be decoded, a line longer than
    the window, or a file now shorter than ``offset`` (truncated or replaced) appears as a ``GAP`` row in its place,
    so a reader never takes a missing record for the absence of a turn."""
    try:
        size = path.stat().st_size
    except OSError:
        return [], offset
    if size == offset:
        return [], offset
    if size < offset:
        return [{GAP: "the file is shorter than what was read: truncated or replaced"}], 0
    with open(path, "rb") as handle:
        handle.seek(offset)
        return jsonl_lines(handle.read(min(size - offset, max_bytes)), offset, max_bytes)


def jsonl_lines(data: bytes, offset: int, max_bytes: int) -> tuple[list[dict], int]:
    """``jsonl_after``'s rows and new offset for ``data``, the bytes it read at ``offset`` in a window of
    ``max_bytes``; for a reader that opens and checks the file itself."""
    end = data.rfind(b"\n")
    if end < 0:  # one line longer than the window (a huge tool output) is passed over, never waited on forever
        if len(data) >= max_bytes:
            return [{GAP: "a record longer than the read window was passed over"}], offset + len(data)
        return [], offset
    return [_record(line) for line in data[:end].splitlines() if line.strip()], offset + end + 1


def jsonl_window(path: pathlib.Path, before: Optional[int] = None,
                 max_bytes: int = TAIL_BYTES) -> tuple[list[dict], int]:
    """The whole JSON lines that end at ``before`` (a position this function returned; else the file's end, where a
    last line still being written is left out), from one read of at most ``max_bytes``. Each row carries its
    ``OFFSET``; a line that cannot be decoded is a ``GAP`` row in its place. Returns ``(rows, start)``: ``start`` is
    where the first whole line begins (0 at the file's start), the position a later call passes as ``before`` to
    read on toward the beginning. The start of a line that began before the window is never searched for: it is left
    to that later call, and a window with no line beginning inside it (one record longer than the window) is one
    ``GAP`` row at the window's start, so reading goes on before it one window at a time. Raises OSError when the
    file cannot be read, and ValueError for a ``before`` past its end (not a position of this file as it is)."""
    with open(path, "rb") as handle:
        return jsonl_window_on(handle, before, max_bytes)


def jsonl_window_on(handle: Any, before: Optional[int], max_bytes: int) -> tuple[list[dict], int]:
    """The same bounded backward read on an opened file whose caller already checked its identity."""
    size = os.fstat(handle.fileno()).st_size
    if before is not None and int(before) > size:
        raise ValueError("this position lies past the transcript's end, so it is not one a read of this transcript "
                         "returned; read again without before")
    end = size if before is None else max(int(before), 0)
    start = max(0, end - max_bytes)
    handle.seek(max(0, start - 1))
    data = handle.read(end - max(0, start - 1))
    head: Optional[int] = 0 if start == 0 or data[:1] == b"\n" else None  # where the first whole line begins
    data = data[1:] if start else data
    if head is None:
        cut = data.find(b"\n")
        head = cut + 1 if cut >= 0 else None
    if not data:
        return [], start
    if head is None or head == len(data):  # no line begins inside the window: it lies within one record
        return [{GAP: _LONG, OFFSET: start}], start
    tail, rows, at = data.rfind(b"\n") + 1, [], start + head  # from ``tail`` on: a line not ended at ``end``
    for line in data[head:tail].split(b"\n")[:-1]:
        if line.strip():
            rows.append({**_record(line), OFFSET: at})
        at += len(line) + 1
    if tail < len(data):
        if before is None and not rows:  # only a last line still being written: read on before it (once)
            return jsonl_window_on(handle, start + tail, max_bytes)
        if before is not None:  # the start of a record that goes on past ``before``, passed over there
            rows.append({GAP: _LONG, OFFSET: start + tail})
    return rows, start + head


_LONG = "a record longer than one read was passed over"


def jsonl_tail(path: pathlib.Path, max_bytes: int = TAIL_BYTES) -> list[dict]:
    """The readable whole lines of the last ``max_bytes`` (``jsonl_window`` without its gaps); none when the file
    cannot be read (a reader that must tell the two apart uses ``transcript``)."""
    try:
        rows = jsonl_window(path, None, max_bytes)[0]
    except OSError:
        return []
    return [row for row in rows if not is_gap(row)]


def transcript(path: pathlib.Path, turns_of: Callable[[list[dict]], list[dict]], last_n: int,
               before: Optional[int] = None, *, read_window: Optional[Callable] = None) -> dict:
    """``{"earlier"?, "turns"}``: the last ``last_n`` turns ending at ``before`` (``turns_of`` makes turns of the
    window's readable records, each keeping its record's ``OFFSET``), each whole: an earlier turn is added only while
    the text stays within ``READ_TEXT_CHARS`` (the last one always is), and a record's turns go together. Nothing
    before them is dropped silently: ``earlier`` is the position a read with ``before`` goes on from, and every record
    among the shown turns that could not be read stands in its place as ``{"gap": why}`` (consecutive ones as one), as
    does a transcript that cannot be read at all. A ``before`` past the transcript's end raises ValueError.
    A reader that must mask linked records together can supply its own offset-preserving window before gap removal."""
    try:
        rows, start = (read_window or jsonl_window)(path, before)
    except OSError as exc:
        return {"turns": [{"gap": f"the transcript cannot be read ({type(exc).__name__})"}]}
    turns, shown, used = turns_of([r for r in rows if not is_gap(r)]), [], 0
    for turn in reversed(turns):
        same = shown and turn.get(OFFSET) == shown[0].get(OFFSET)  # one record's turns go on one page
        if not same and (len(shown) >= last_n or (shown and used + len(turn.get("text") or "") > READ_TEXT_CHARS)):
            break
        shown.insert(0, turn)
        used += len(turn.get("text") or "")
    begin = shown[0].get(OFFSET, start) if len(shown) < len(turns) else start
    out: list[dict] = []
    for item in sorted([*shown, *(r for r in rows if is_gap(r) and r[OFFSET] >= begin)],
                       key=lambda r: r.get(OFFSET, 0)):
        if not is_gap(item):
            out.append({k: v for k, v in item.items() if k != OFFSET})
        elif not (out and "gap" in out[-1]):
            out.append({"gap": item[GAP]})
    return {**({"earlier": begin} if begin else {}), "turns": out}


def card(questions: Iterable[dict], answer: Any = None, title: str = "") -> dict:
    """One question card a chat put to its person, as one turn: each question (``id``, ``header``, ``question``) with
    its options (``id``, ``label``, ``description``; a plain string is a label) and its ``answer``, then ``answer``
    for the whole card, each as the program recorded it, so an answer naming an option's id reads against it. A card
    with no answer recorded (still open, or dismissed) has no answer line; an answer whose questions were not found
    beside it says so."""
    questions, lines = list(questions), [str(title)] if title else []
    for q in questions:
        name = " ".join(str(x) for x in ("Question", q.get("id"), q.get("header") and f"[{q['header']}]")
                        if x not in (None, ""))
        lines.append(f"{name}: {q.get('question') or ''}")
        for option in q.get("options") or []:
            o = option if isinstance(option, dict) else {"label": option}
            lines.append("- " + (f"{o['id']}: " if o.get("id") not in (None, "") else "") + str(o.get("label") or "")
                         + (f" ({o['description']})" if o.get("description") else ""))
        if q.get("answer") not in (None, ""):
            lines.append(f"Answer: {q['answer']}")
    if not questions and answer not in (None, ""):
        lines.append("Question: asked before this answer, not found beside it")
    if answer not in (None, ""):
        lines.append(f"Answer: {answer}")
    return {"role": "card", "text": redact("\n".join(lines), None)}


def file_size(path: Optional[pathlib.Path]) -> int:
    try:
        return path.stat().st_size if path else 0
    except OSError:
        return 0


def run(argv: list[str], *, timeout: float, cwd: Optional[str] = None,
        env: Optional[dict] = None) -> subprocess.CompletedProcess:
    """One bounded child with no stdin; a timeout raises ``subprocess.TimeoutExpired`` after the child is killed."""
    return subprocess.run(argv, input="", capture_output=True, text=True, encoding="utf-8", errors="replace",
                          timeout=timeout, cwd=cwd, env=env, check=False)


def text_of(content: Any) -> str:
    """Plain text of a transcript ``content`` value (a string or a list of typed parts)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(part.get("text") or "") for part in content
                         if isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text"))
    return ""


def first(items: Iterable[Any], default: Any = None) -> Any:
    return next(iter(items), default)
