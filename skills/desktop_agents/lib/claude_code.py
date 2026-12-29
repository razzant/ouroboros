"""Claude Code: live sessions from ``claude agents --json``, their transcripts, and one letter per send through
Claude Code's own ``$.session.send``.

The carrier is the bundled one-shot mod ``claude_mod`` (``ouroboros-letter``), loaded with ``--plugin-dir`` for one
``claude -p`` run in the recipient's own profile and never installed. The run speaks Claude Code's stream-json control
protocol: it first asks ``initialize`` (answered by the CLI without any model request) and submits the hidden command
``/ouroboros-letter`` only when that answer lists the command, that is, only when the mod is loaded and its hook
registered; otherwise it closes the run without any input, so no turn can start and nothing is sent. The hook answers
the command itself: exactly one ``$.session.send({to: {sessionId}, text})`` with the exact id and signed text this
module put in the run's environment, then the engine's own result as ``ouroboros-letter: {json}``. The run keeps no
session, loads no MCP server, offers only ``SendMessage``, uses ``dontAsk`` and ``--restricted`` (no code-running
tools, managed settings still in force). That mode leaves the profile's own settings unread, so a profile whose person
turned mods or sending off there is refused before any run (``sending_off``).
``isDelivered: true`` means accepted at the recipient's queue; it may be held there. The transcript, not that
receipt, can show absorption into active work or a separate turn. A refusal is final; anything else is uncertain
and never resent, and no other route (``claude --resume``, another profile or account, the screen) is tried.
A Claude chat can also write to Ouroboros itself with ``ouroboros chat send --from-agent``.
"""
from __future__ import annotations

import fnmatch
import hashlib
import json
import os
import pathlib
import queue
import re
import shutil
import subprocess
import threading
import time
from collections import Counter
from itertools import pairwise
from typing import Any, Callable, Optional

from ouroboros.secret_masking import MaskingFailed

from . import common as c
from .claude_turns import (
    _advance, _after_note, _answers, _assistant_groups, _block, _calls, _closes, _compact_summary, _engine_error,
    _fragment, _id, _input, _matched_result, _message, _node, _parts, _program_prompt, _program_source,
    _prompt_id, _result_of,
)

PROGRAM = "claude_code"
REASON_CODE = "claude_mods_unavailable"
TWO_PROFILES = "session_in_two_profiles"  # a first letter to it is refused (``target``)
MIN_VERSION = (2, 1, 321)  # the documented floor for mods; Team and Enterprise need 2.1.326 (``initialize`` settles it)
CARRIER = pathlib.Path(__file__).resolve().parents[1] / "claude_mod"
COMMAND = "ouroboros-letter"
SEND_TIMEOUT_SEC = 60
_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_RESULT = re.compile(r"^ouroboros-letter: (\{.*\})\s*$", re.M)
_PEER_PROMPT = re.compile(r"(?:Another Claude session sent a message:\r?\n)?"
                          r"<cross-session-message(?: [^<>\r\n]*)?>(.*)</cross-session-message>", re.DOTALL)
_WINDOW = 4_000_000  # one forward read or the single look behind a send or old checkpoint
_ANCHOR_BYTES = 512  # digest immediately behind an offset; the file may be rewritten in place
_HISTORY_TEXT = object()  # only _history can set this key, never JSON from the transcript
_INCOMPLETE = "a Claude message could not be read whole for masking"


def carrier_unavailable(run=None) -> str:
    """'' when this Claude Code can load the bundled carrier, else why not (nothing is sent)."""
    exe = binary()
    if not exe:
        return "Claude Code is not installed"
    if not (CARRIER / "hooks" / "register.ts").is_file():
        return "the skill's Claude carrier is missing"
    try:
        done = (run or c.run)([exe, "--version"], timeout=20, env=c.child_env())
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"claude --version failed: {exc}"
    found = re.match(r"\s*(\d+)\.(\d+)\.(\d+)", done.stdout or "")
    version = tuple(int(x) for x in found.groups()) if found else ()
    if done.returncode != 0 or version < MIN_VERSION:
        return (f"Claude Code {'.'.join(map(str, version)) or 'of unknown version'} cannot load mods "
                f"({'.'.join(map(str, MIN_VERSION))} or newer is needed); nothing sent")
    return ""


def sending_off(root: pathlib.Path) -> str:
    """'' when this profile's own settings allow a letter out of it, else why not (nothing is sent). The two documented
    controls: ``disableAllHooks`` (no mods) and a ``permissions`` rule that denies ``SendMessage`` or asks first, which
    no one could answer in the carrier. Settings that cannot be read allow nothing."""
    try:
        text = (pathlib.Path(root) / "settings.json").read_text(encoding="utf-8-sig")
        settings = json.loads(text) if text.strip() else {}
        rules = settings.get("permissions") or {}
        named = [(kind, str(rule).split("(")[0].strip()) for kind in ("deny", "ask") for rule in rules.get(kind) or []]
    except FileNotFoundError:
        return ""
    except (OSError, ValueError, AttributeError, TypeError) as exc:
        return f"this Claude profile's settings.json could not be read ({type(exc).__name__}); nothing sent"
    if settings.get("disableAllHooks"):
        return "this Claude profile's settings turn mods off (disableAllHooks); nothing sent"
    kind = c.first(kind for kind, tool in named if fnmatch.fnmatchcase("SendMessage", tool))
    return f"this Claude profile's settings {kind} SendMessage (permissions.{kind}); nothing sent" if kind else ""


def config_roots() -> list[pathlib.Path]:
    """The person's Claude profiles: ``CLAUDE_CONFIG_DIR`` as this process names it (outside an engine's scoped
    home) and ``~/.claude``. An engine's own account profile is never one."""
    roots = dict.fromkeys((c.program_dir("CLAUDE_CONFIG_DIR", ".claude"), c.operator_home() / ".claude"))
    return [path for path in roots if ("claudexor", "profiles") not in pairwise(path.expanduser().parts)]


def binary() -> str:
    return shutil.which("claude") or ""


def live_sessions(root: pathlib.Path, run=None) -> tuple[list[dict], str]:
    """``(sessions, error)`` from Claude Code's own non-generating registry.
    ``claude agents`` lists, and SendMessage reaches, running sessions of one config dir."""
    exe = binary()
    if not exe:
        return [], "not_installed"
    try:
        done = (run or c.run)([exe, "agents", "--json"], timeout=20, env=c.child_env(CLAUDE_CONFIG_DIR=str(root)))
        rows = json.loads(done.stdout or "") if done.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        return [], f"claude agents --json failed: {exc}"
    if not isinstance(rows, list):
        return [], f"claude agents --json exited {done.returncode}: {c.redact(done.stderr, 300)}"
    return [r for r in rows if isinstance(r, dict) and r.get("sessionId")], ""


def transcript_path(root: pathlib.Path, session_id: str, cwd: str = "") -> Optional[pathlib.Path]:
    """The session's transcript in this profile: at its folder's path, else the one file of that id; ``None`` when
    absent or ambiguous, or when its last rows name another session. Only a full session id names a file: no other
    text reaches a path or a search pattern."""
    if not _UUID.fullmatch(session_id or ""):
        return None
    path = _at_folder(root, session_id, cwd)
    if not (path and path.exists()):
        try:
            matches = list((pathlib.Path(root) / "projects").glob(f"*/{session_id}.jsonl"))
        except OSError:
            return None
        if len(matches) != 1:
            return None
        path = matches[0]
    named = {str(r.get("sessionId")) for r in c.jsonl_tail(path, 200_000) if r.get("sessionId")}
    return path if not named or named == {session_id} else None


def _at_folder(root: pathlib.Path, session_id: str, cwd: str) -> Optional[pathlib.Path]:
    """Where Claude Code keeps a session's transcript for its folder (a full session id only); not looked at."""
    if not (cwd and _UUID.fullmatch(session_id or "")):
        return None
    return pathlib.Path(root) / "projects" / re.sub(r"[^A-Za-z0-9]", "-", cwd) / f"{session_id}.jsonl"


def discover(run=None, select: Optional[Callable[..., tuple[list[dict], Optional[list]]]] = None) -> dict:
    """The live sessions ``select`` picks (a folder, a position, a page), newest first by when the transcript at
    their folder last changed (a live order: running sessions move up). Claude Code's registry names every live
    session; of those, ``select`` keeps the folder's before anything else is looked at, the order costs one ``stat``
    of each kept session's file, and only the page's transcripts are found, checked as its own (``transcript_path``),
    read for a preview and masked. A page's chat whose id another profile also holds, running or by its history, is
    not offered for a first letter, which ``target`` refuses (``_elsewhere``)."""
    light, errors, ready, profiles = [], [], False, _profiles()
    unavailable = carrier_unavailable(run) if binary() else "not installed"
    for root in profiles:
        off = unavailable or sending_off(root)
        ready = ready or not off
        sessions, error = live_sessions(root, run)
        if error:
            errors.append(error)
        light.extend({"session_id": str(row["sessionId"]), "workspace_path": str(row.get("cwd") or ""), "_row": row,
                      "_root": root, "_off": off} for row in sessions)

    def position(item: dict) -> list:
        return [_mtime(_at_folder(item["_root"], item["session_id"], item["workspace_path"])), item["session_id"]]

    page, resume = select(light, position) if select else (light, None)
    out = []
    for item in page:
        path = transcript_path(item["_root"], item["session_id"], item["workspace_path"])
        why = REASON_CODE if item["_off"] else TWO_PROFILES if _elsewhere(item, light, profiles) else ""
        out.append({"program": PROGRAM, "session_id": item["session_id"],
                    "title": c.redact(item["_row"].get("name"), 200), "workspace_path": item["workspace_path"],
                    "live": True, "send_capable": not why, **({"send_unavailable": why} if why else {}),
                    **({"send_unavailable_detail": item["_off"]} if item["_off"] else {}),
                    "transport": "claude_mod", "state": str(item["_row"].get("status") or "unknown"),
                    "profile": str(item["_root"]), "last_active_at": _mtime(path),
                    "preview": _preview(path, item["session_id"]),
                    "_pos": item.get("_pos")})
    error = errors[0] if errors and len(errors) == len(profiles) else ""
    return {"installed": bool(binary()), "bridge_status": ("ready" if ready else "read_only") if binary() and not error else
            ("not_installed" if error == "not_installed" else "connect_required"), "error": error,
            "sessions": out, "next": resume}


def _elsewhere(item: dict, light: list[dict], profiles: list[pathlib.Path]) -> bool:
    """Whether another of the person's profiles holds this listed session's id, as ``_sessions`` finds it: running
    there (its registry was read already) or, where it does not run, a transcript of that id."""
    running = {row["_root"] for row in light if row["session_id"] == item["session_id"]}
    return any(root != item["_root"] and (root in running or transcript_path(root, item["session_id"]) is not None)
               for root in profiles)


def _mtime(path: Optional[pathlib.Path]) -> str:
    from datetime import datetime, timezone
    try:
        return datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(timespec="seconds") if path else ""
    except OSError:
        return ""


def _turns(rows: list[dict], latest: bool = True) -> list[dict]:
    """The chat's words: user and assistant rows, input given while a turn ran (a ``queued_command`` prompt; a
    ``task-notification`` is the chat's own work reporting back), each input by its recorded author (``_author``),
    and each ``AskUserQuestion`` card: answered, where its answer is, with its questions and the answers recorded
    (``toolUseResult``); else, where it was asked, its questions alone. When ``rows`` hold no result for it and do not
    end at the transcript's end (``latest``), its answer may stand on a later page, and the card says so."""
    rows = [row for row in rows if not c.is_gap(row) and not row.get("isSidechain")]  # exclude a subagent's records
    answered = {part.get("tool_use_id") for row in rows if _answers(row) for part in _parts(row)}
    results = {part.get("tool_use_id") for row in rows if row.get("type") == "user" for part in _parts(row)
               if part.get("type") == "tool_result"}
    turns = []
    for row in rows:
        where = {"at": row.get("timestamp", ""), c.OFFSET: row.get(c.OFFSET)}
        queued = row.get("attachment") if row.get("type") == "attachment" else None
        if isinstance(queued, dict) and queued.get("type") == "queued_command" and queued.get(
                "commandMode") == "prompt" and (text := c.text_of(queued.get("prompt"))).strip():
            turns.append({**_author(queued.get("origin"), "unattributed"), "text": c.redact(text, None), **where})
        if row.get("type") not in ("user", "assistant"):
            continue
        masked = _HISTORY_TEXT in row
        text = row[_HISTORY_TEXT] if masked else c.text_of(_message(row).get("content"))
        if text.strip():
            role = "system" if row.get("isMeta") or row.get("isCompactSummary") else "user"
            who = _author(row.get("origin"), role) if row["type"] == "user" else {"role": "assistant"}
            turns.append({**who, "text": text if masked else c.redact(text, None), **where})
        if result := _answers(row):
            answers = result["answers"] if isinstance(result.get("answers"), dict) else {}
            turns.append({**c.card({**q, "answer": answers.get(q.get("question"))} for q in result["questions"]
                                   if isinstance(q, dict)), **where})
        for part in _parts(row) if row["type"] == "assistant" else ():
            if part.get("type") == "tool_use" and part.get("name") == _ASK and part.get("id") not in answered:
                asked = (part.get("input") or {}).get("questions") if isinstance(part.get("input"), dict) else None
                later = "" if latest or part.get("id") in results else _ANSWERED_LATER
                turns.append({**c.card((q for q in (asked if isinstance(asked, list) else []) if isinstance(q, dict)),
                                       title=later), **where})
    return turns


_ASK = "AskUserQuestion"
_ANSWERED_LATER = "Asked here; an answer, if given, is on a later page."


def _author(origin: Any, unknown: str) -> dict:
    """Who gave an input, as Claude Code recorded it (``origin.kind``): the person (``user``), another session's
    letter (``peer``, with its sender's ``from`` when named), another recorded kind by its name, else ``unknown``."""
    kind = origin.get("kind") if isinstance(origin, dict) else None
    name = (origin.get("name") or origin.get("from")) if kind == "peer" else None
    return {"role": {"human": "user"}.get(kind, kind) if kind else unknown, **({"from": str(name)} if name else {})}


def _history(path: pathlib.Path, before: Optional[int], *, session_id: str = "", max_bytes: Optional[int] = None
             ) -> tuple[list[dict], int]:
    """Mask whole assistant messages before history pagination or preview truncation. Anchor one message at its
    first block. An earlier page can look forward one bounded window to complete it, but emits no later turns.
    If an edge, a torn record or an unfinished message prevents a whole read, the fragment stays a gap, not text."""
    limit = c.TAIL_BYTES if max_bytes is None else max_bytes
    with path.open("rb") as handle:
        rows, start = c.jsonl_window_on(handle, before, limit)
        end, size = handle.tell(), os.fstat(handle.fileno()).st_size
        future = []
        if before is not None and rows:
            following, end = _window(handle, end, min(size, end + limit))
            future = [{**(r if r is not None else {c.GAP: "a split record"}), c.OFFSET: at}
                      for r, at, _ in following]
        handle.seek(max(0, end - 1))
        caught_up = end == size and handle.read(1) == b"\n"

    context = [r for r in rows + future if not r.get("isSidechain")
               and (not session_id or r.get("sessionId") in (None, "", session_id))]
    rows = [r for r in context if before is None or r[c.OFFSET] < int(before)]
    groups = list(_assistant_groups(context, start == 0, caught_up))
    counts = Counter(_id(_message(group[0]).get("id")) for group, _ in groups)
    for group, complete in groups:
        first = group[0]
        if before is not None and first[c.OFFSET] >= int(before):
            break  # right-hand context is never emitted or masked on its own
        text = "".join(_fragment(row, kinds=("text", "input_text", "output_text")) for row in group)
        for row in group:
            row[_HISTORY_TEXT] = ""
        if not text:  # keep tool cards and non-outputs as they were
            continue
        if complete and counts[_message(first)["id"]] == 1:
            first[_HISTORY_TEXT] = c.redact(text, None)
        else:
            rows.append({c.GAP: _INCOMPLETE, c.OFFSET: first[c.OFFSET]})
    return rows, start


def _preview(path: Optional[pathlib.Path], session_id: str = "") -> str:
    try:
        rows = _history(path, None, session_id=session_id, max_bytes=200_000)[0] if path else []
    except OSError:
        return ""
    turns = [t for t in _turns(rows) if t["role"] != "card"]
    return c.redact(turns[-1]["text"], 200) if turns else ""


def read(session_id: str, last_n: int, run=None, before: Optional[int] = None, profile: str = "") -> dict:
    """The session's last turns from the one profile that has it, running or by its transcript. Only a full session
    id is looked up, and an id found in more than one profile is read from none of them, never the first found;
    with ``profile`` (the one a letter of ours went to, ``target``) only that profile is looked at. A letter's own
    answer is read where it was sent (``watermark``), whatever this shows."""
    if not _UUID.fullmatch(session_id or ""):
        return {"state": "unknown", "turns": [], "note": "a Claude session is addressed by its full session id"}
    unread = []
    found = _sessions(session_id, profile, run, reading=True, unread=unread)
    if len(found) > 1:
        return {"state": "unknown", "turns": [], "note": "this session id is in more than one profile; none is read"}
    _, row, path = c.first(found, (None, None, None))
    state = str(row.get("status") or "unknown") if row else ("unknown" if unread else "closed")
    info = {"state": state}
    if not row and unread:
        info["registry"] = "unavailable"
    if not path:
        return {**info, "turns": [], "note": "transcript not found"}
    # The file was checked as this session's by its last rows; a row further back that names another session (a
    # copied history) is not this session's turn.
    return {**info, **c.transcript(path, lambda rows: _turns(rows, before is None), last_n, before,
                                   read_window=lambda log, at: _history(log, at, session_id=session_id))}


def _profiles(profile: str = "") -> list[pathlib.Path]:
    """The person's profiles, each folder once under the name it is first given by (two names of one folder are one
    profile); with ``profile``, a folder's real path, that one alone."""
    kept: dict = {}
    for root in config_roots():
        kept.setdefault(os.path.realpath(root), root)
    return [root for real, root in kept.items() if profile in ("", real)]


def can_follow(record: dict) -> bool:
    """One take-only look through the original profile. Older marks named the session only by path."""
    mark, profile, sid = record.get("pre_send_watermark") or {}, record.get("profile"), record["session_id"]
    if (not profile or not mark.get("path") or not mark.get("letter_sha256")
            or type(mark.get("offset")) is not int or mark["offset"] < 0):
        return False
    try:
        path = pathlib.Path(mark["path"]).resolve(strict=True)
        if (path.name == f"{sid}.jsonl" and path.parent.parent == pathlib.Path(profile) / "projects"
                and _profiles(profile)):
            proof = progress({**mark, "path": str(path)}, record["corr_id"], sid, take_only=True)[2]
            return proof.get("took") is True
    except (OSError, RuntimeError, ValueError, TypeError):  # an unreadable transcript proves nothing
        return False
    return False


def _sessions(session_id: str, profile: str, run, *, reading: bool = False,
              unread: Optional[list] = None) -> list[tuple]:
    """Find the id in live registries and, where needed, transcripts. History proves a distinct candidate,
    not a live recipient; looking for an answer never substitutes another profile. ``unread`` collects the
    registries that could not be read: an id missing from the rest is then not known to be closed."""
    found = []
    for root in _profiles(profile):
        sessions, error = live_sessions(root, run)
        if error and unread is not None:
            unread.append(error)
        row = c.first(r for r in sessions if r.get("sessionId") == session_id)
        path = transcript_path(root, session_id, str((row or {}).get("cwd") or "")) if reading or not row else None
        if row or path:
            found.append((root, row, path))
    return found


def target(session_id: str, run=None, profile: str = "") -> tuple[Optional[dict], str, str]:
    """The one live session of this exact id in one of the person's profiles, or why there is none: an id found in
    two profiles is ambiguous, even if only one is live. ``profile`` (``canonical`` of the target the referenced
    letter went to) binds a follow-up to that profile: a session of the same id that is live in
    another one is not that chat, whether or not the first still runs. A follow-up keeps the canonical
    path for both the settings check and the carrier, even when the registry was found through an alias."""
    if not _UUID.fullmatch(session_id or ""):
        return None, c.SESSION_NOT_FOUND, "a Claude session is addressed by its full session id"
    reason = carrier_unavailable(run)
    if reason:
        return None, c.TRANSPORT_UNVERIFIED, reason
    unread: list = []
    found = _sessions(session_id, profile, run, unread=unread)
    if len(found) > 1:
        return None, c.FAILED, "this session id is in more than one profile; nothing sent"
    root, row, _ = c.first(found, (None, None, None))
    if not row and unread:
        return None, c.FAILED, f"Claude Code's list of running sessions could not be read ({unread[0]}); nothing sent"
    if not row:
        return None, c.SESSION_NOT_RUNNING, "Claude Code delivers only to a running session" + (
            " (the one in the profile the earlier letter went to)" if profile else "") + "; nothing sent"
    canonical = os.path.realpath(root)
    if profile:
        if canonical != profile:
            return None, c.FAILED, "the Claude profile changed during lookup; nothing sent"
        root = pathlib.Path(profile)
    if reason := sending_off(root):
        return None, c.TRANSPORT_UNVERIFIED, reason
    return {"sessionId": session_id, "profile": str(root), "canonical": canonical,
            "cwd": str(row.get("cwd") or ""), "title": str(row.get("name") or ""), "status": row.get("status")}, "", ""


def watermark(row: dict) -> dict:
    """The transcript's current end and the registry's last status, which can change before the send."""
    root, sid, cwd = pathlib.Path(row["profile"]), str(row["sessionId"]), str(row.get("cwd") or "")
    path = transcript_path(root, sid, cwd) or (root / "projects" / re.sub(r"[^A-Za-z0-9]", "-", cwd) / f"{sid}.jsonl")
    state = row.get("status")
    mark = {"path": str(path), "offset": 0, "session_id": sid, "prior_prompt": None,
            "pre_send_state": state if isinstance(state, str) and re.fullmatch(r"[a-z_]{1,40}", state) else "unknown"}
    try:
        with path.open("rb") as handle:
            end = os.fstat(handle.fileno()).st_size
            _look_back(handle, end, mark, at_send=True)
            return {**mark, "offset": end, "file": _witness(handle, end)}
    except FileNotFoundError:
        return mark
    except (OSError, ValueError):
        return {**mark, "before_unreadable": True}


def carrier_argv(exe: str) -> list[str]:
    return [exe, "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
            "--plugin-dir", str(CARRIER), "--no-session-persistence", "--strict-mcp-config", "--tools", "SendMessage",
            "--permission-mode", "dontAsk", "--restricted"]


class _Run:
    """One carrier process spoken to line by line (stream-json), read by a thread (pipes are not selectable on
    Windows). Only this process is ever stopped, through its own handle."""

    def __init__(self, argv: list[str], env: dict, cwd: str):
        self.proc = subprocess.Popen(argv, env=env, cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, encoding="utf-8", errors="replace")
        self.lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def write(self, message: dict) -> None:
        self.proc.stdin.write(json.dumps(message) + "\n")
        self.proc.stdin.flush()

    def until(self, wanted, deadline: float) -> Optional[dict]:
        """The first output line ``wanted`` accepts, or ``None`` at the deadline or the end of output."""
        while True:
            try:
                line = self.lines.get(timeout=max(0.0, deadline - time.monotonic()))
            except queue.Empty:
                return None
            if line is None:
                return None
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and wanted(row):
                return row

    def close(self) -> None:
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=15)


def carry(argv: list[str], env: dict, cwd: str, *, timeout: float = SEND_TIMEOUT_SEC, opener=None,
          may_act: Optional[Callable[[], bool]] = None,
          sending_off_now: Optional[Callable[[], str]] = None) -> tuple[str, str]:
    """The gated carrier conversation: ``initialize``; the hidden command only if it is registered, the profile's
    settings (``sending_off_now``) still let a letter out and ``may_act`` still allows it, both asked right before it
    as ``initialize`` can take the whole wait; the receipt. Once the command is being written, anything but Claude's
    own receipt or refusal is ``sent_unconfirmed``: the letter may have gone, so it is watched and never resent."""
    deadline = time.monotonic() + timeout
    try:
        run = (opener or _Run)(argv, env, cwd)
    except OSError as exc:
        return c.FAILED, f"the Claude carrier could not start: {exc}; nothing sent"
    submitted = False
    try:
        run.write({"type": "control_request", "request_id": "ouroboros-init", "request": {"subtype": "initialize"}})
        init = run.until(lambda r: r.get("type") == "control_response"
                         and (r.get("response") or {}).get("request_id") == "ouroboros-init", deadline)
        answer = (init or {}).get("response") or {}
        commands = (answer.get("response") or {}).get("commands") if answer.get("subtype") == "success" else None
        if not isinstance(commands, list) or not any(isinstance(x, dict) and x.get("name") == COMMAND
                                                     for x in commands):
            why = "did not answer initialize" if init is None else "did not load the carrier mod (a managed policy " \
                  "or this build may refuse --plugin-dir mods)"
            return c.TRANSPORT_UNVERIFIED, f"Claude Code {why}; no input was given, nothing sent"
        off = sending_off_now() if sending_off_now is not None else ""
        if off:
            return c.TRANSPORT_UNVERIFIED, f"{off} (changed while Claude Code loaded; no input was given)"
        if may_act is not None and not may_act():
            return c.FAILED, c.STOPPED
        submitted = True  # from the first byte on, Claude may have the command
        run.write({"type": "user", "message": {"role": "user", "content": f"/{COMMAND}"}})
        result = run.until(lambda r: r.get("type") == "result", deadline)
    except (OSError, ValueError) as exc:
        if submitted:
            return c.SENT_UNCONFIRMED, f"the Claude carrier broke off ({exc}); the letter may be delivered; not resent"
        return c.FAILED, f"the Claude carrier broke off before the command ({exc}); nothing sent"
    finally:
        run.close()
    if result is None:
        return c.SENT_UNCONFIRMED, "the Claude carrier gave no result in time; the letter may be delivered; not resent"
    if result.get("modelUsage") or int(result.get("num_turns") or 0) > 0:  # the hook answers with no model turn
        return c.SENT_UNCONFIRMED, ("the Claude carrier ran a model turn; its outcome is not a receipt; uncertain, "
                                    "not resent")
    found = _RESULT.search(str(result.get("result") or ""))
    try:
        receipt = json.loads(found.group(1)) if found else None
    except ValueError:
        receipt = None
    if isinstance(receipt, dict) and receipt.get("isDelivered") is True:
        return c.DELIVERED_WAITING, ("accepted at Claude's recipient queue; the letter may be held, and neither "
                                    "when the chat takes it nor a separate answer is confirmed")
    if isinstance(receipt, dict) and receipt.get("isDelivered") is False \
            and not str(receipt.get("reason") or "").startswith("unknown"):
        why = c.redact(str(receipt.get("reason") or "no reason given"), 300)
        return c.FAILED, f"Claude Code refused the letter: {why}; nothing sent"
    out = c.redact(str(result.get("result") or ""), 400)
    return c.SENT_UNCONFIRMED, f"the Claude carrier ended without a receipt: {out}; uncertain, not resent"


def send(row: dict, text: str, *, cwd: str, opener=None,
         may_act: Optional[Callable[[], bool]] = None) -> tuple[str, str]:
    """Exactly one gated carrier run for the session ``target`` returned. ``delivered_waiting`` only on Claude's own
    ``isDelivered: true``; its ``isDelivered: false`` is a refusal (nothing sent); a carrier that did not load is
    ``transport_unverified`` with no input given, as is a profile whose settings turned sending off while Claude
    loaded; ``may_act`` refusing before the command is ``failed`` with
    ``common.STOPPED`` (nothing sent); anything else is uncertain (never resent, never another route)."""
    sid = str(row["sessionId"])
    if not _UUID.fullmatch(sid) or not text.startswith("[Message from Ouroboros"):
        return c.FAILED, "not a full session id or a signed letter; nothing sent"
    env = c.child_env(CLAUDE_CONFIG_DIR=str(row["profile"]), OUROBOROS_LETTER_SESSION=sid,
                      OUROBOROS_LETTER_TEXT=text)
    return carry(carrier_argv(binary()), env, cwd, opener=opener, may_act=may_act,
                 sending_off_now=lambda: sending_off(pathlib.Path(row["profile"])))


def _peer_letter(origin, mark: dict) -> bool:
    """Only peer provenance identifies our letter. Anybody can quote the visible wrapper."""
    return (isinstance(origin, dict) and origin.get("kind") == "peer" and origin.get("plugin") == COMMAND
            and origin.get("verifiedLocal") is not False and isinstance(origin.get("body"), str)
            and c.is_our_letter(origin["body"], mark))


def _command_key(row: dict, queued: Optional[dict], mark: dict) -> Optional[list]:
    """A verified peer attachment and a native mid-turn receipt must name the same command and exact prompt
    bytes. Either can come first (Desktop, 16 Dec 2026). Keep only their ids and digest."""
    if queued and row.get("isSidechain") is False:
        origin = queued.get("origin")
        pid = origin.get("verifiedPeerPid") if _peer_letter(origin, mark) else None
        if type(pid) is not int or pid <= 0 or queued.get("commandMode") != "prompt":
            return None
        source, delivery, prompt = queued.get("source_uuid"), queued.get("delivery_id"), queued.get("prompt")
    elif (row.get("type") == "queue-operation" and row.get("operation") == "remove"
          and row.get("reason") == "absorbed_mid_turn"):
        source, delivery, prompt = row.get("commandUuid"), row.get("deliveryId"), row.get("content")
    else:
        return None
    if (all(isinstance(key, str) and _UUID.fullmatch(key) for key in (source, delivery))
            and _exact_prompt(prompt, mark)):
        return [source, delivery, _digest(prompt.encode("utf-8"))]
    return None


def _exact_prompt(prompt, mark: dict) -> bool:
    """The whole letter, bare or in Claude's wrapper. Text alone never proves a take."""
    if not isinstance(prompt, str):
        return False
    if c.is_our_letter(prompt, mark):
        return True
    wrapped = _PEER_PROMPT.fullmatch(prompt)
    return bool(wrapped and c.is_our_letter(wrapped[1], mark))


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _witness(handle, offset: int) -> list:
    info = os.fstat(handle.fileno())
    handle.seek(max(0, offset - _ANCHOR_BYTES))
    return [info.st_dev, info.st_ino, _digest(handle.read(min(offset, _ANCHOR_BYTES)))]


def _window(handle, offset: int, size: int) -> tuple[list[tuple], int]:
    """Read complete rows with their byte locations. Leave a torn append for a later look; a skipped row is a gap."""
    handle.seek(max(0, offset - 1))
    split = offset > 0 and handle.read(1) != b"\n"
    data = handle.read(min(_WINDOW, size - offset))
    end = data.rfind(b"\n") + 1
    if not end:
        return ([(None, offset, b"")], offset + len(data)) if len(data) == _WINDOW else ([], offset)
    start = data.find(b"\n") + 1 if split else 0
    rows, at = ([(None, offset, b"")] if split else []), offset + start
    for line in data[start:end].split(b"\n")[:-1]:
        if line.strip():
            rows.append((c._record(line), at, line))
        at += len(line) + 1
    return rows, offset + end


_RIVAL = ("peer_rival", "rival_answer", "rival_leaf", "rival_gap", "rival_chain", "rival_pending", "gap_prompt")
_OPEN = (*_RIVAL, "prior_prompt", "answer", "chain", "peer_command", "peer_absorption", "peer_input_uuid")


def _checkpoint(mark: dict, discard=_OPEN, **facts) -> dict:
    return {**{key: value for key, value in mark.items() if key not in discard}, **facts}


def _ambiguous(mark: dict) -> tuple[str, None, dict]:
    unknown = mark.get("took") and mark.get("turn_effect") != "separate"
    return "ambiguous", None, _checkpoint(mark, **({"turn_effect": "unknown"} if unknown else {}))


def _gap(mark: dict) -> dict:
    """Forget links and unpaired receipts. A known prompt can still rule out a match, never prove a change."""
    prior, rival = mark.get("gap_prompt"), mark.get("peer_rival")
    if rival is not None:
        prior = rival if prior in (None, rival) else ""
    return _checkpoint(mark, (*_RIVAL, "peer_absorption"), rival_gap=True, gap_prompt=prior)


def _excluded(mark: dict, prompt: Optional[str]) -> bool:
    excluded = (mark.get("prior_prompt"), mark.get("gap_prompt"))
    return "" in excluded or bool(prompt and prompt in excluded)


def _has_rival(mark: dict) -> bool:
    # A present but null id means we saw the input and cannot identify its prompt.
    return "peer_rival" in mark or bool(mark.get("rival_gap"))


def _rival_end(mark: dict) -> tuple[dict, list]:
    # Before 1.1.7 only the last terminal leaf was saved.
    leaf = mark.get("rival_leaf")
    final = mark.get("rival_answer") or {"leaf": leaf, "terminal": bool(leaf)}
    return final, mark.get("rival_chain") or [final.get("leaf"), None]


def _separate(mark: dict, row: dict) -> bool:
    sid = mark.get("session_id")
    incoming = _prompt_id(row)
    if (sid and sid != row.get("sessionId")) or incoming == "" or _excluded(mark, incoming):
        return False
    final, chain = _rival_end(mark)
    if not _has_rival(mark) and final.get("stopped") is not False:
        return True
    prompt = mark.get("peer_rival", mark.get("prior_prompt"))
    return _closes(row, sid, final, prompt, True, chain[0], gap=bool(mark.get("rival_gap")))


def _record_prompt(mark: dict, prompt: Optional[str]) -> None:
    """The exact peer row proves a take. Until we can compare a known earlier prompt,
    calling the take separate would permanently report a miss in a busy chat."""
    mark["prompt_id"] = prompt
    if mark.get("session_id") and not mark.get("peer_absorption"):
        mark["turn_effect"] = "unknown" if prompt is None and mark.get("prior_prompt") else "separate"


def _after_result(row: dict, sid: Optional[str], answer: dict) -> Optional[dict]:
    calls = answer.get("calls") or {}
    if call := _matched_result(row, sid, calls):
        return {**answer, "calls": {key: value for key, value in calls.items() if key != call}}
    return None


def _earlier(mark: dict, row: dict, incoming: str) -> None:
    """Read the turn before the letter, on either side of the send. A new input after the send needs
    its own end. A prompt already there can veto a match, but its id alone cannot identify a later queue."""
    sid, parent = mark.get("session_id"), row.get("parentUuid")
    final, chain = _rival_end(mark)
    prior = not _has_rival(mark)
    key = "prior_prompt" if prior else "peer_rival"
    prompt = mark.get(key)
    if incoming:
        # A fresh prompt may replace cancelled work. A card or a queue within a turn keeps its numbering.
        fresh = incoming == "prompt" or (incoming == "queued" and final.get("stopped"))
        anchor = _id(row.get("uuid")) if sid == row.get("sessionId") else None
        mark.pop("rival_pending", None)
        if fresh:
            mark.pop("gap_prompt", None)
        elif (prior and incoming == "queued" and prompt and row.get("promptId") is None
              and chain[0] and parent == chain[0] and (node := _node(row, sid))):
            mark["rival_pending"] = [node, prompt]  # the next block must also name this queue
        linked_card = incoming == "card" and _matched_result(row, sid, final.get("questions", {}))
        previous = prompt if not fresh and (not prior or linked_card) else None
        mark.update(peer_rival=_prompt_id(row, previous), rival_gap=False,
                    rival_leaf=None, rival_chain=[anchor or None, None],
                    rival_answer=None if fresh else {**final, "terminal": False, "stopped": False})
    elif row.get("type") == "assistant":
        block = _block(row, final)
        pending = mark.pop("rival_pending", None)
        if program := _program_prompt(row, sid, final):
            key, prompt = "peer_rival", program
        elif (pending and block and block["id"] and parent == pending[0] and _node(row, sid)
              and (prompt is None or block["id"] != final.get("id"))):
            key, prompt = "peer_rival", pending[1]
        if block and chain[0] and parent == chain[0] and _node(row, sid):
            # A question may hang on the result of an earlier call in this turn.
            previous = final if block["id"] and block["id"] == final.get("id") else {}
            if calls := {**previous.get("calls", {}), **_calls(row)}:
                block["calls"] = calls
            if questions := _calls(row, _ASK):
                block["questions"] = questions
        mark[key] = _prompt_id(row, prompt)
        mark.update(rival_answer=block, rival_leaf=None, rival_chain=[(block or {}).get("leaf"), None])
    elif _result_of(row):
        mark[key] = _prompt_id(row, prompt)
        if mark[key] != "" and (linked := _after_result(row, sid, final)):
            mark.update(rival_answer=linked, rival_chain=[row["uuid"], None])
    else:
        if _closes(row, sid, final, prompt, False, chain[0]):
            mark["rival_answer"] = {**final, "stopped": True}
        elif final.get("terminal"):
            mark["rival_answer"] = _after_note(row, sid, final, prompt, chain[0])
        mark["rival_chain"] = _advance(chain, row, sid, prompt, final["terminal"])


def _follow(mark: dict, row: dict) -> None:
    """Follow our prompt and retire each call only on its own result."""
    if not (chain := mark.get("chain")):
        return
    sid, prompt, answer = mark.get("session_id"), mark.get("prompt_id"), mark.get("answer") or {}
    if prompt and row.get("promptId") == prompt and (linked := _after_result(row, sid, answer)):
        mark["answer"] = linked
        mark["chain"] = [row["uuid"], None]
    else:
        if answer:
            mark["answer"] = _after_note(row, sid, answer, prompt, chain[0])
        mark["chain"] = _advance(chain, row, sid, prompt, bool(answer.get("terminal")))


def _track_answer(mark: dict, row: dict, at: int = 0, line: Optional[bytes] = None) -> bool:
    """Keep offsets for one message. A new one can follow a nonterminal step once every call has its result.
    Only older letters without an id can take unlinked blocks."""
    answer, (tip, _), parent = mark.get("answer") or {}, mark.get("chain") or (None, None), row.get("parentUuid")
    block = _block(row, answer)
    prompt = _prompt_id(row, mark.get("prompt_id"))
    if _excluded(mark, prompt):
        mark["turn_effect"] = "unknown"  # only this block identified the prompt shared across the send
        return False
    if not block or prompt == "":
        return False
    if not block["id"] or block["id"] != answer.get("id"):
        if answer.get("terminal") or answer.get("calls"):
            return False
        answer = {}
    elif (block["full"] and (source := _program_source(row, mark.get("session_id"), answer))
          and source[1] == mark.get("chain")):
        tip = parent  # Follow the named link without changing this message's prompt.
    elif parent != answer.get("leaf") and not (tip and parent == tip):
        return False
    linked = bool(tip and parent and parent in (tip, answer.get("leaf")) and block["id"]
                  and _node(row, mark.get("session_id")))
    if not linked and (tip or parent is not None and parent != answer.get("leaf")):
        return False
    calls = _calls(row) if linked else {}
    part = [[at, len(line), _digest(line)]] if line is not None and _fragment(row) else []
    _record_prompt(mark, prompt)
    mark["answer"] = {**block, "peer_linked": linked, "calls": {**answer.get("calls", {}), **calls},
                      "parts": [*answer.get("parts", []), *part]}
    if linked:
        mark["chain"] = [row["uuid"], None]
    return True


def _look_back(handle, end: int, mark: dict, *, at_send: bool = False) -> bool:
    """Read one bounded prefix at send or at an older watcher's saved offset. Before 1.1.7 a last-prompt
    could erase a rival. With an already observed letter, stop *before* that input to avoid matching itself."""
    rows, start = c.jsonl_window_on(handle, end, _WINDOW)
    sid, cut, letter = mark["session_id"], bool(start), None
    prior = {"session_id": sid, "rival_gap": cut, "prior_prompt": None}
    for i, row in enumerate(rows):
        if c.is_gap(row) or row.get("sessionId") not in (None, "", sid):
            prior = _gap(prior)
            if at_send:
                mark.pop("bypass_seen_before_send", None)
            cut = True
        elif not row.get("isSidechain"):
            # A historical clue only. The live registry names no inbound policy. Never infer one or change the send.
            if at_send and row.get("type") == "user" and "permissionMode" in row:
                if row.get("sessionId") == sid and row["permissionMode"] == "bypassPermissions":
                    mark["bypass_seen_before_send"] = True
                else:
                    mark.pop("bypass_seen_before_send", None)
            incoming = _input(row)
            if mark.get("seen") and incoming == "prompt" and _peer_letter(row.get("origin"), mark):
                letter = row
                break
            _earlier(prior, row, incoming)
            # Only the ordinary prompt already in the chat is our baseline. A queue, another
            # letter or a card still needs its own boundary, even when its prompt id is missing.
            origin = row.get("origin")
            if incoming == "prompt" and not (isinstance(origin, dict) and origin.get("kind") == "peer"):
                candidate = prior["peer_rival"]
                if candidate or candidate is None and not cut:
                    prior["prior_prompt"] = prior.pop("peer_rival")
    mark["prior_prompt"] = prior["prior_prompt"]
    if not mark.get("seen"):
        if not _has_rival(mark):
            mark.update(prior)
        elif "peer_rival" in prior:
            # The old watcher could keep one prompt's id and a later queue's leaf. Keep its
            # link, but the replayed rival can also veto separation, even if its id was lost.
            mark["gap_prompt"] = _gap(prior)["gap_prompt"] if prior["peer_rival"] else ""
        elif "gap_prompt" in prior:
            mark["gap_prompt"] = prior["gap_prompt"]
        return True
    if letter is None or not _separate(prior, letter) or _excluded(prior, mark.get("prompt_id")):
        mark["turn_effect"] = "unknown"
        return False
    prompt = _prompt_id(letter, mark.get("prompt_id"))
    if prompt == "":
        mark["turn_effect"] = "unknown"
        return False
    _record_prompt(mark, prompt)
    if mark.get("answer"):
        # The old offsets name only text. Even a linked, non-text step could identify a shared
        # prompt. Recover that evidence without upgrading the old proof, offsets or open calls.
        check = {"session_id": sid, "prompt_id": prompt, "prior_prompt": prior["prior_prompt"]}
        if anchor := _id(letter.get("uuid")):
            check["chain"] = [anchor, None]
        for part in rows[i + 1:]:
            if part.get("isSidechain"):
                continue
            if c.is_gap(part) or part.get("sessionId") not in (None, "", sid) or _input(part):
                return False
            if part.get("type") == "assistant":
                if not _track_answer(check, part):
                    return False
            else:
                _follow(check, part)
        if not (last := check.get("answer")) or last["leaf"] != mark["answer"].get("leaf"):
            return False
        _record_prompt(mark, check["prompt_id"])
        if last.get("calls"):
            return False  # A proven separate start still counts for timing, even without a returnable reply.
        mark["answer"] = {**mark["answer"], "full": False}
    return True


def _answer(handle, mark: dict) -> tuple[str, Optional[str], dict]:
    """Read the selected parts from the same file and mask a whole answer, including secrets split across blocks."""
    answer = mark["answer"]
    if (mark.get("turn_effect") != "separate" or mark.get("peer_absorption") or not mark.get("session_id")
            or answer.get("calls") or (mark.get("compact_summary_seen") and not answer.get("peer_linked"))):
        return _ambiguous(mark)
    mark = _checkpoint(mark)
    parts = []
    for at, length, digest in answer["parts"]:
        handle.seek(at)
        line = handle.read(length)
        if _digest(line) != digest:
            return _ambiguous(mark)
        parts.append(_fragment(json.loads(line)))
    reply = "".join(parts).strip()
    if not reply:
        return "interrupted", None, {**mark, "closed": "no_text"}
    try:
        return "replied", c.redact(reply, None), mark
    except MaskingFailed:
        return "unmasked", None, mark  # progress verifies the take and rewinds before handing this to Service


def _observe(handle, rows: list[tuple], mark: dict, caught_up: bool, recipient: str, take_only: bool
             ) -> tuple[str, Optional[str], dict]:
    """Replace, never mutate, the links in the previous checkpoint. A pre-1.1.7 anchor restores only the link it proved."""
    sid = mark.get("session_id")
    expected = sid or recipient  # the outer id can veto a foreign take, never upgrade a legacy reply proof
    if "peer_input_uuid" in mark:
        anchor, prior = mark.pop("peer_input_uuid"), mark.get("answer")
        if prior:
            anchor = prior.get("leaf") if prior.get("peer_linked") is True else None
        if not isinstance(anchor, str) or not anchor:
            return _ambiguous(mark)
        mark["chain"] = [anchor, None]
    for row, at, line in rows:
        command, absorption = mark.get("peer_command"), mark.get("peer_absorption")
        answer = mark.get("answer") or {}
        if row and c.is_gap(row) and answer.get("stopped") and caught_up and at == rows[-1][1]:
            break  # an unreadable tail after Stop cannot bridge to any later block
        if row is None or c.is_gap(row) or (expected and row.get("sessionId") not in (None, "", expected)):
            if mark.get("seen") or command:
                return _ambiguous(mark)
            mark = _gap(mark)
            continue
        if row.get("isSidechain"):
            continue
        if _compact_summary(row, sid):
            mark["compact_summary_seen"] = True
        incoming = _input(row)
        queued = row["attachment"] if incoming == "queued" else None
        addressed = bool(expected and row.get("sessionId") == expected)
        if addressed and (key := _command_key(row, queued, mark)):
            if key == (absorption if queued else command):
                return "steered", None, _checkpoint(mark, seen=True, took=True, turn_effect="steered")
            mark["peer_command" if queued else "peer_absorption"] = key
            if queued:
                mark.pop("answer", None)
            continue
        if queued and (mark.get("seen") or _peer_letter(queued.get("origin"), mark)
                       or _exact_prompt(queued.get("prompt"), mark)):
            return _ambiguous(mark)
        ours = incoming == "prompt" and _peer_letter(row.get("origin"), mark)
        if ours and expected and not addressed:
            return _ambiguous(mark)  # An unnamed peer input cannot prove a take by this recipient.
        if ours and take_only:
            return "running", None, {"took": addressed}
        if command and (incoming in ("prompt", "uncertain") or row.get("type") == "assistant"):
            # A card answer stays in the turn where the native receipt may still prove our queued letter's take.
            if ours:
                mark.update(seen=True, took=True)  # exact alternative record, but not a proven standalone reply
            return _ambiguous(mark)
        if not mark.get("seen"):
            if not ours:
                _earlier(mark, row, incoming)
                continue
            mark.update(seen=True, took=True)
            if not _separate(mark, row):
                return _ambiguous(mark)
            _record_prompt(mark, _prompt_id(row))
            mark = _checkpoint(mark, _RIVAL)
            if sid and _id(row.get("uuid")):
                mark["chain"] = [row["uuid"], None]
            continue
        tip = (mark.get("chain") or [None])[0]
        if _closes(row, sid, answer, mark.get("prompt_id"), incoming == "prompt" and not ours, tip):
            return _answer(handle, mark)
        if incoming:  # a competing or unclassified input means the final is not ours
            return _ambiguous(mark)
        if row.get("type") != "assistant":
            _follow(mark, row)
        elif _program_prompt(row, sid, answer):
            return _answer(handle, mark)
        elif _engine_error(row):
            why = str(row.get("error") or "")
            closed = why if re.fullmatch(r"[a-z_]{1,40}", why) else "engine_error"
            return "interrupted", None, _checkpoint(mark, closed=closed)
        elif not _track_answer(mark, row, at, line):
            return _ambiguous(mark)
    # A further block replaces the Stop candidate, even across windows. Read all available rows before taking it.
    if caught_up and (mark.get("answer") or {}).get("stopped"):
        return _answer(handle, mark)
    return ("running" if mark.get("seen") else "queued"), None, mark


def progress(mark: dict, corr_id: str, session_id: str = "", *, take_only: bool = False) -> tuple[str, Optional[str], dict]:
    """Observe the exact recipient. Absorption proves steering. Only a separate prompt can yield a reply, after
    a proven boundary: Claude Code 2.1.348 can mark several blocks of one message ``end_turn``."""
    if mark.get("closed"):
        return "interrupted", None, mark
    if mark.get("turn_effect") == "steered" and mark.get("took") is True:
        return "steered", None, mark
    if not mark.get("path"):
        return "queued", None, mark
    path, start = pathlib.Path(mark["path"]), int(mark.get("offset") or 0)
    if (mark.get("before_unreadable") or (mark.get("seen") and not mark.get("file"))
            or session_id and mark.get("session_id", session_id) != session_id):
        return _ambiguous(dict(mark))
    try:
        with path.open("rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            witness = _witness(handle, start)
            if size < start or (mark.get("file") and mark["file"] != witness):
                return _ambiguous(dict(mark))
            if not take_only and mark.get("session_id") and "prior_prompt" not in mark:
                mark = dict(mark)
                try:
                    restored = _look_back(handle, start, mark)
                except ValueError:  # the file shrank past the saved position after the witness check
                    return _ambiguous(mark)
                if not restored:
                    return _ambiguous(mark)
            rows, offset = _window(handle, start, size)
            after = _witness(handle, offset)
            result = _observe(handle, rows, {**mark, "offset": offset, "file": after}, offset == size, session_id, take_only)
            info = path.stat()
            if [info.st_dev, info.st_ino] != after[:2] or info.st_size < offset or _witness(handle, offset) != after:
                return _ambiguous(dict(mark))
            if result[0] == "unmasked":
                return "unmasked", None, {**mark, "took": True,
                                          "turn_effect": result[2].get("turn_effect") or "unknown"}
            return result
    except OSError:  # do not advance or finalize from an unreadable file
        return ("running" if mark.get("seen") else "queued"), None, mark
