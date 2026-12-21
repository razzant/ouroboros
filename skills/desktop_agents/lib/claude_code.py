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
from typing import Any, Callable, Iterator, Optional

from ouroboros.secret_masking import MaskingFailed

from . import common as c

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
_WINDOW = 4_000_000  # the forward read bound of c.jsonl_after
_ANCHOR_BYTES = 512  # digest immediately behind an offset; the file may be rewritten in place
_HISTORY_TEXT = "__masked_assistant_text__"  # set by _history only, never trusted from a transcript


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
    roots: list[pathlib.Path] = []
    for path in (c.program_dir("CLAUDE_CONFIG_DIR", ".claude"), c.operator_home() / ".claude"):
        if not _engine_profile(path) and path not in roots:
            roots.append(path)
    return roots


def _engine_profile(path: pathlib.Path) -> bool:
    parts = pathlib.Path(path).expanduser().parts
    return any(a == "claudexor" and b == "profiles" for a, b in zip(parts, parts[1:]))


def _env(root: pathlib.Path) -> dict:
    """One Claude profile: ``claude agents`` lists, and SendMessage reaches, sessions of one config dir."""
    return c.child_env(CLAUDE_CONFIG_DIR=str(root))


def binary() -> str:
    return shutil.which("claude") or ""


def live_sessions(root: pathlib.Path, run=None) -> tuple[list[dict], str]:
    """``(sessions, error)`` from Claude Code's own non-generating registry of one profile's running sessions."""
    exe = binary()
    if not exe:
        return [], "not_installed"
    try:
        done = (run or c.run)([exe, "agents", "--json"], timeout=20, env=_env(root))
        rows = json.loads(done.stdout or "[]") if done.returncode == 0 else None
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
    rows = [row for row in rows if not row.get("isSidechain")]  # a subagent's records are not this chat's
    answered = {part.get("tool_use_id") for row in rows if _answers(row) for part in _parts(row)}
    results = {part.get("tool_use_id") for row in rows if row.get("type") == "user" for part in _parts(row)
               if part.get("type") == "tool_result"}
    turns = []
    for row in rows:
        where = {"at": row.get("timestamp", ""), c.OFFSET: row.get(c.OFFSET)}
        queued = row.get("attachment") if row.get("type") == "attachment" else None
        if isinstance(queued, dict) and queued.get("type") == "queued_command" and queued.get(
                "commandMode") == "prompt" and c.text_of(queued.get("prompt")).strip():
            turns.append({**_author(queued.get("origin"), "unattributed"),
                          "text": c.redact(c.text_of(queued["prompt"]), None), **where})
        if row.get("type") not in ("user", "assistant"):
            continue
        message = row.get("message") if isinstance(row.get("message"), dict) else {}
        masked = _HISTORY_TEXT in row
        text = row[_HISTORY_TEXT] if masked else c.text_of(message.get("content"))
        if text.strip():
            who = (_author(row.get("origin"), "system" if row.get("isMeta") or row.get("isCompactSummary") else "user")
                   if row["type"] == "user"
                   else {"role": "assistant"})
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


def _parts(row: dict) -> list:
    content = row.get("message", {}).get("content") if isinstance(row.get("message"), dict) else None
    return [part for part in content if isinstance(part, dict)] if isinstance(content, list) else []


def _answers(row: dict) -> Optional[dict]:
    """The recorded result of an answered question card on its user row (``toolUseResult``), else None."""
    result = row.get("toolUseResult") if row.get("type") == "user" else None
    return result if isinstance(result, dict) and isinstance(result.get("questions"), list) else None


def _assistant_groups(rows: list[dict], left_whole: bool) -> Iterator[tuple[list[dict], bool]]:
    """Claude records blocks of one message separately, sometimes with tool results and other metadata in between.
    A physical gap, a missing initial block, or a skipped block leaves the entire visible group unmaskable."""
    group, whole, message_id, index = [], left_whole, None, None
    for row in rows:
        gap = c.is_gap(row)
        assistant = row.get("type") == "assistant"
        mid = _message(row).get("id") if assistant else None
        if group and (gap or (assistant and mid != message_id)):
            yield group, whole and not gap
            group, message_id, index = [], None, None
        if gap:
            whole = left_whole = False
        elif assistant:
            if not isinstance(mid, str) or not mid:
                left_whole = True
                continue  # an older, self-contained row without a message id
            block = row.get("apiBlockIndex")
            if not group:
                whole = block == 0 if type(block) is int else left_whole
            elif type(index) is int and type(block) is int:
                whole = whole and block == index + 1
            group.append(row)
            message_id, index, left_whole = mid, block, True
        elif group and _boundary(row, "", group[-1].get("uuid"), group[-1].get("promptId"),
                                 _message(group[-1]).get("stop_reason") in ("end_turn", "stop_sequence")
                                 and _prompt_input(row)):
            yield group, whole
            group, message_id, index = [], None, None
    if group:
        yield group, False  # another block can follow even a stop_reason of end_turn


def _history(path: pathlib.Path, before: Optional[int], *, session_id: str = "", max_bytes: Optional[int] = None
             ) -> tuple[list[dict], int]:
    """Mask whole assistant messages before history pagination or preview truncation. Anchor one message at its
    first block. An earlier page can look forward one bounded window to complete it, but emits no later turns.
    If an edge, a torn record or an unfinished message prevents a whole read, the fragment stays a gap, not text."""
    limit = c.TAIL_BYTES if max_bytes is None else max_bytes
    with path.open("rb") as handle:
        rows, start = c.jsonl_window_on(handle, before, limit)
        future = []
        if before is not None and rows:
            end = max(0, int(before))
            following, _ = _window(handle, end, min(os.fstat(handle.fileno()).st_size, end + limit))
            future = [{**(r if r is not None else {c.GAP: "a split record"}), c.OFFSET: at}
                      for r, at, _ in following]

    def relevant(r):
        return not r.get("isSidechain") and (not session_id or r.get("sessionId") in (None, "", session_id))

    rows = [r for r in rows if relevant(r)]
    visible = {r[c.OFFSET] for r in rows}
    for row in rows:
        row.pop(_HISTORY_TEXT, None)
    groups = list(_assistant_groups([*rows, *(r for r in future if relevant(r))], start == 0))
    seen, repeated = set(), set()
    for group, _ in groups:
        mid = _message(group[0])["id"]
        if mid in seen:
            repeated.add(mid)
        seen.add(mid)
    for group, complete in groups:
        first = group[0]
        if first[c.OFFSET] not in visible:
            break  # right-hand context is never emitted or masked on its own
        text = "".join(_fragment(row, kinds=("text", "input_text", "output_text")) for row in group)
        if not text:  # keep tool cards and non-outputs as they were
            continue
        for row in group:
            row[_HISTORY_TEXT] = ""
        if complete and _message(first)["id"] not in repeated:
            first[_HISTORY_TEXT] = c.redact(text, None)
        else:
            rows.append({c.GAP: "a Claude message could not be read whole for masking", c.OFFSET: first[c.OFFSET]})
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
    found = _sessions(session_id, profile, run, reading=True)
    if len(found) > 1:
        return {"state": "unknown", "turns": [], "note": "this session id is in more than one profile; none is read"}
    _, row, path = c.first(found, (None, None, None))
    state = str(row.get("status") or "unknown") if row else "closed"
    if not path:
        return {"state": state, "turns": [], "note": "transcript not found"}
    # The file was checked as this session's by its last rows; a row further back that names another session (a
    # copied history) is not this session's turn.
    return {"state": state, **c.transcript(path, lambda rows: _turns(rows, before is None), last_n, before,
                                          read_window=lambda log, at: _history(log, at, session_id=session_id))}


def _profiles(profile: str = "") -> list[pathlib.Path]:
    """The person's profiles, each folder once under the name it is first given by (two names of one folder are one
    profile); with ``profile``, a folder's real path, that one alone."""
    kept: dict = {}
    for root in config_roots():
        kept.setdefault(os.path.realpath(root), root)
    return [root for real, root in kept.items() if profile in ("", real)]


def _sessions(session_id: str, profile: str, run, *, reading: bool = False) -> list[tuple]:
    """Find the id in live registries and, where needed, transcripts. History proves a distinct candidate,
    not a live recipient; looking for an answer never substitutes another profile."""
    found = []
    for root in _profiles(profile):
        sessions, _ = live_sessions(root, run)
        row = c.first(r for r in sessions if r.get("sessionId") == session_id)
        path = transcript_path(root, session_id, str((row or {}).get("cwd") or "")) if reading or not row else None
        if row or path:
            found.append((root, row, path))
    return found


def target(session_id: str, run=None, profile: str = "") -> tuple[Optional[dict], str, str]:
    """The one live session of this exact id in one of the person's profiles, or why there is none: an id found in
    two profiles is ambiguous, even if only one is live. ``profile`` (``canonical`` of the target the referenced
    letter went to) binds a follow-up to that profile: a session of the same id that is live in
    another one is not that chat, whether or not the first still runs. The target names its profile as the person
    does (``profile``) and by its real path (``canonical``)."""
    if not _UUID.fullmatch(session_id or ""):
        return None, c.SESSION_NOT_FOUND, "a Claude session is addressed by its full session id"
    reason = carrier_unavailable(run)
    if reason:
        return None, c.TRANSPORT_UNVERIFIED, reason
    found = _sessions(session_id, profile, run)
    if len(found) > 1:
        return None, c.FAILED, "this session id is in more than one profile; nothing sent"
    root, row, _ = c.first(found, (None, None, None))
    if not row:
        return None, c.SESSION_NOT_RUNNING, "Claude Code delivers only to a running session" + (
            " (the one in the profile the earlier letter went to)" if profile else "") + "; nothing sent"
    if reason := sending_off(root):
        return None, c.TRANSPORT_UNVERIFIED, reason
    return {"sessionId": session_id, "profile": str(root), "canonical": os.path.realpath(root),
            "cwd": str(row.get("cwd") or ""), "title": str(row.get("name") or ""), "status": row.get("status")}, "", ""


def watermark(row: dict) -> dict:
    """The transcript's current end and the registry's last status, which can change before the send."""
    root, sid, cwd = pathlib.Path(row["profile"]), str(row["sessionId"]), str(row.get("cwd") or "")
    path = transcript_path(root, sid, cwd) or (root / "projects" / re.sub(r"[^A-Za-z0-9]", "-", cwd) / f"{sid}.jsonl")
    state = row.get("status")
    mark = {"path": str(path), "offset": 0, "session_id": sid,
            "pre_send_state": state if isinstance(state, str) and re.fullmatch(r"[a-z_]{1,40}", state) else "unknown"}
    try:
        with path.open("rb") as handle:
            return {**mark, "offset": (end := os.fstat(handle.fileno()).st_size), "file": _witness(handle, end)}
    except FileNotFoundError:
        return mark
    except OSError:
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


def _compact_summary(row: dict, sid: Optional[str]) -> bool:
    """The transcript-only user row Claude writes during compaction, not a prompt or a turn boundary."""
    message = _message(row)
    content = message.get("content")
    return bool(sid and row.get("sessionId") == sid and row.get("type") == "user"
                and row.get("isSidechain") is False and row.get("isCompactSummary") is True
                and row.get("isVisibleInTranscriptOnly") is True and "origin" not in row and "isMeta" not in row
                and "toolUseResult" not in row and message.get("role") == "user"
                and isinstance(content, str) and content.strip())


def _prompt_input(row: dict) -> bool:
    """A person's prompt (including standalone media) or a peer message recorded as a meta row."""
    if row.get("type") != "user" or row.get("isSidechain"):
        return False
    origin = row.get("origin") if isinstance(row.get("origin"), dict) else {}
    if origin.get("kind") == "peer":
        return True
    if row.get("isMeta"):
        return False
    # Media nested inside a tool result is still tool output, not input from the person.
    return bool(c.text_of(_message(row).get("content")).strip()) or any(
        part.get("type") in ("image", "document") for part in _parts(row)
    )


def _queued(row: dict) -> bool:
    """Input Claude took into a turn already running: a ``queued_command`` attachment, not a user row. A
    ``task-notification`` one is the chat's own background work reporting back, so nobody's words."""
    attachment = row.get("attachment") if isinstance(row.get("attachment"), dict) else {}
    return (row.get("type") == "attachment" and attachment.get("type") == "queued_command"
            and attachment.get("commandMode") != "task-notification")


def _ours(row: dict, mark: dict) -> bool:
    """A standalone user row with peer provenance, not the visible wrapper somebody can quote."""
    return row.get("type") == "user" and _peer_letter(row.get("origin"), mark)


def _peer_letter(origin, mark: dict) -> bool:
    return (isinstance(origin, dict) and origin.get("kind") == "peer" and origin.get("plugin") == COMMAND
            and origin.get("verifiedLocal") is not False and isinstance(origin.get("body"), str)
            and c.is_our_letter(origin["body"], mark))


def _command_key(source, delivery, prompt, mark: dict) -> Optional[list]:
    """Keep only the IDs and digest of the exact prompt bytes shared by both transcript rows."""
    if (all(isinstance(key, str) and _UUID.fullmatch(key) for key in (source, delivery))
            and isinstance(prompt, str) and _exact_prompt(prompt, mark)):
        return [source, delivery, _digest(prompt.encode("utf-8"))]
    return None


def _queued_letter(attachment: dict, mark: dict) -> Optional[list]:
    """The attachment supplies peer provenance; only a matching native receipt proves absorption."""
    origin = attachment.get("origin")
    if not _peer_letter(origin, mark) or attachment.get("commandMode") != "prompt":
        return None
    pid = origin.get("verifiedPeerPid")
    return (_command_key(attachment.get("source_uuid"), attachment.get("delivery_id"), attachment.get("prompt"), mark)
            if type(pid) is int and pid > 0 else None)


def _absorption(row: dict, mark: dict) -> Optional[list]:
    """The native mid-turn receipt may precede the attachment (observed in Desktop, 16 Dec 2026)."""
    if (row.get("type") == "queue-operation" and row.get("operation") == "remove"
            and row.get("reason") == "absorbed_mid_turn"):
        return _command_key(row.get("commandUuid"), row.get("deliveryId"), row.get("content"), mark)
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


def _ambiguous(mark: dict) -> tuple[str, None, dict]:
    for key in ("answer", "peer_command", "peer_absorption", "peer_rival", "rival_leaf", "rival_gap"):
        mark.pop(key, None)
    if mark.get("took") and mark.get("turn_effect") != "separate":
        mark["turn_effect"] = "unknown"
    return "ambiguous", None, mark


def _steered(mark: dict) -> tuple[str, None, dict]:
    for key in ("peer_command", "peer_absorption", "peer_rival", "rival_leaf", "rival_gap", "answer"):
        mark.pop(key, None)
    return "steered", None, {**mark, "seen": True, "took": True, "turn_effect": "steered"}


def _message(row: dict) -> dict:
    value = row.get("message")
    return value if isinstance(value, dict) else {}


def _fragment(row: dict, *, kinds: tuple[str, ...] = ("text",)) -> str:
    content = _message(row).get("content")
    if isinstance(content, list):
        return "".join(p["text"] for p in content if isinstance(p, dict) and p.get("type") in kinds
                       and isinstance(p.get("text"), str))
    return content if isinstance(content, str) else ""


def _track_answer(mark: dict, row: dict, at: int, line: bytes) -> bool:
    """Track one assistant message's successive blocks, never their raw text. A tool step can precede the final
    message; a different message after a terminal fragment without a boundary cannot complete that fragment."""
    message = _message(row)
    mid, ref, index = message.get("id"), row.get("requestRef"), row.get("apiBlockIndex")
    parent, leaf = row.get("parentUuid"), row.get("uuid")
    answer = mark.get("answer") or {}
    # For a window with compaction, adjacency alone cannot tie the final to the letter. Carry only links
    # proved by the exact peer row and assistant blocks; no summary UUID can advance this chain.
    anchor = mark.get("peer_input_uuid")
    if answer:
        anchor = answer.get("leaf") if answer.get("peer_linked") else None
    sid = mark.get("session_id")
    linked = bool(anchor and parent == anchor and leaf != anchor and all(isinstance(v, str) and v for v in (mid, leaf))
                  and sid and row.get("sessionId") == sid)
    if not mid or mid != answer.get("id"):
        if answer.get("terminal") or (type(index) is int and index != 0):
            return False
        answer = {"id": mid, "request": ref, "parts": []}
    elif ((ref and answer.get("request") and ref != answer["request"])
          or parent != answer.get("leaf")
          or (type(index) is int and type(answer.get("index")) is int and index != answer["index"] + 1)):
        return False
    answer["index"] = index
    answer["leaf"] = leaf
    answer["peer_linked"] = linked
    answer["terminal"] = message.get("stop_reason") in ("end_turn", "stop_sequence")
    if _fragment(row):
        answer["parts"].append([at, len(line), _digest(line)])
    mark["answer"] = answer
    return True


def _answer(handle, mark: dict) -> tuple[str, Optional[str], dict]:
    """Read the selected parts from the same file and mask a whole answer, including secrets split across blocks."""
    answer = mark.pop("answer")
    if mark.get("compact_summary_seen") and not answer.get("peer_linked"):
        return _ambiguous(mark)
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


def _boundary(row: dict, sid: str, leaf: str, prompt_id: str, new_input: bool) -> bool:
    """Only an explicit close or a new prompt linked to the terminal block separates two inputs."""
    return bool(leaf and ((row.get("type") == "last-prompt" and row.get("leafUuid") == leaf
                           and (not sid or row.get("sessionId") == sid))
                          or (new_input and not row.get("isCompactSummary") and row.get("parentUuid") == leaf
                              and row.get("promptId") and row["promptId"] != prompt_id)))


def _observe(handle, rows: list[tuple], mark: dict) -> tuple[str, Optional[str], dict]:
    sid = mark.get("session_id")
    if answer := mark.get("answer"):
        mark["answer"] = {**answer, "parts": list(answer["parts"])}  # do not mutate the last committed mark
    for row, at, line in rows:
        command = mark.get("peer_command")
        absorption = mark.get("peer_absorption")
        if row is None or c.is_gap(row) or (sid and row.get("sessionId") not in (None, "", sid)):
            if mark.get("seen") or command:
                return _ambiguous(mark)
            mark.pop("peer_absorption", None)  # an unpaired receipt cannot bridge a transcript gap
            mark.pop("peer_rival", None)
            mark.pop("rival_leaf", None)
            mark["rival_gap"] = True  # the missing prefix can contain a competing input
            continue
        if row.get("isSidechain"):
            continue
        if _compact_summary(row, sid):
            mark["compact_summary_seen"] = True
            continue
        if sid and row.get("sessionId") == sid and (receipt := _absorption(row, mark)):
            if receipt == command:
                return _steered(mark)
            mark["peer_absorption"] = receipt
        if _queued(row):
            attachment = row["attachment"]
            if (sid and row.get("sessionId") == sid and row.get("isSidechain") is False
                    and (candidate := _queued_letter(attachment, mark))):
                if candidate == absorption:
                    return _steered(mark)
                mark["peer_command"] = candidate
                mark.pop("answer", None)
            elif (mark.get("seen") or _peer_letter(attachment.get("origin"), mark)
                  or _exact_prompt(attachment.get("prompt"), mark)):
                return _ambiguous(mark)
            continue
        prompt_input = _prompt_input(row)
        answered = _answers(row)  # a person's answer on a question card is their input, not an ordinary tool result
        # A claimed summary with conflicting or missing fields is not the recognized transcript-only row above.
        possible_input = prompt_input or bool(row.get("type") == "user" and row.get("isCompactSummary"))
        if command and (possible_input or row.get("type") == "assistant"):
            # a card's answer is not among these: it keeps the turn a queued letter waits in, where the native
            # receipt may still arrive and prove the take
            if _ours(row, mark):
                mark.update(seen=True, took=True)  # exact alternative record, but not a proven standalone reply
            return _ambiguous(mark)
        if not mark.get("seen"):
            rival = mark.get("peer_rival")
            # After a gap, an apparent change of promptId is not a boundary unless the earlier id was read too.
            new_input = prompt_input and (not mark.get("rival_gap") or bool(rival))
            if _boundary(row, sid, mark.get("rival_leaf"), rival, new_input):
                for key in ("peer_rival", "rival_leaf", "rival_gap"):
                    mark.pop(key, None)
            if _ours(row, mark):
                mark.update(seen=True, took=True, prompt_id=row.get("promptId"))
                if "peer_rival" in mark or mark.get("rival_gap"):
                    return _ambiguous(mark)  # a different or missing prompt id alone is not a boundary
                if sid and row.get("sessionId") == sid and isinstance(row.get("uuid"), str):
                    mark["peer_input_uuid"] = row["uuid"]
                if not absorption and sid:
                    mark["turn_effect"] = "separate"
            elif possible_input or answered:
                mark["peer_rival"] = row.get("promptId")
                mark.pop("rival_leaf", None)
            elif ("peer_rival" in mark or mark.get("rival_gap")) and row.get("type") == "assistant":
                mark["rival_leaf"] = (row.get("uuid") if _message(row).get("stop_reason") in
                                      ("end_turn", "stop_sequence") and not row.get("isApiErrorMessage")
                                      and _message(row).get("model") != "<synthetic>" else None)
            continue
        answer = mark.get("answer") or {}
        if answer.get("terminal") and _boundary(row, sid, answer.get("leaf"), mark.get("prompt_id"),
                                                prompt_input and not _ours(row, mark)):
            return _ambiguous(mark) if absorption or not sid else _answer(handle, mark)
        if possible_input or answered:  # a competing or unclassified input means the final is not ours
            return _ambiguous(mark)
        if row.get("type") == "assistant":
            if row.get("isApiErrorMessage") or _message(row).get("model") == "<synthetic>":
                why = str(row.get("error") or "")
                closed = why if re.fullmatch(r"[a-z_]{1,40}", why) else "engine_error"
                mark.pop("answer", None)
                return "interrupted", None, {**mark, "closed": closed}
            if not _track_answer(mark, row, at, line):
                return _ambiguous(mark)
    return ("running" if mark.get("seen") else "queued"), None, mark


def progress(mark: dict, corr_id: str) -> tuple[str, Optional[str], dict]:
    """Observe the exact recipient transcript. A native absorption proves steering, not a separate response.
    A standalone reply with matching terminal blocks still needs a boundary that names their last node: on
    Claude Code 2.1.348 several consecutive rows of the same message can each say ``end_turn``. Someone else's
    input that shares the prompt our letter takes leaves the take proven but the one final shared, so it is
    withheld; an earlier prompt's input stops competing at a proven turn boundary."""
    if mark.get("closed"):
        return "interrupted", None, mark
    if mark.get("turn_effect") == "steered" and mark.get("took") is True:
        return "steered", None, mark
    if not mark.get("path"):
        return "queued", None, mark
    path, start = pathlib.Path(mark["path"]), int(mark.get("offset") or 0)
    if mark.get("before_unreadable") or (mark.get("seen") and not mark.get("file")):
        return _ambiguous(dict(mark))
    try:
        with path.open("rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            witness = _witness(handle, start)
            if size < start or (mark.get("file") and mark["file"] != witness):
                return _ambiguous(dict(mark))
            rows, offset = _window(handle, start, size)
            after = _witness(handle, offset)
            result = _observe(handle, rows, {**mark, "offset": offset, "file": after})
            info = path.stat()
            if [info.st_dev, info.st_ino] != after[:2] or info.st_size < offset or _witness(handle, offset) != after:
                return _ambiguous(dict(mark))
            if result[0] == "unmasked":
                return "unmasked", None, {**mark, "took": True,
                                          "turn_effect": result[2].get("turn_effect") or "unknown"}
            return result
    except OSError:  # do not advance or finalize from an unreadable file
        return ("running" if mark.get("seen") else "queued"), None, mark
