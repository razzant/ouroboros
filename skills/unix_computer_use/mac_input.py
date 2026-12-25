"""macOS input of unix_computer_use: the operations ``input_events.js`` posts, and how a refusal for a missing grant reads.

One program serves the local Mac (``osascript -l JavaScript input_events.js '<spec>'``) and a Mac over SSH (its source
through that Mac's own ``osascript -e``), so nothing is installed on either. This module builds the program's argv
from operations, names the keys (``kVK_*`` virtual key codes, which do not depend on the keyboard layout), translates
the pyautogui snippets the remote paths emit into the same operations, reads the program's answer, and composes the
one structured field a refusal for a missing macOS grant carries (``permission_refusal``).
"""

from __future__ import annotations

import ast
import json
import pathlib
import re
import shlex
import time
from typing import Any, Iterator

INPUT_EVENTS_JS = pathlib.Path(__file__).with_name("input_events.js")
EVENT_TAG = 0x4F55524F  # "OURO" in kCGEventSourceUserData of every posted event (the same constant as the program's)
# A helper's layout or grant refusal precedes its first event, independently of any earlier clipboard write.
POSTING_METHODS = frozenset({"command_chord", "cg_events", "unicode_events", "paste"})
MODIFIERS = frozenset({"cmd", "ctrl", "alt", "shift", "fn"})
BUTTONS = ("left", "right", "middle")
_FKEYS = (122, 120, 99, 118, 96, 97, 98, 100, 101, 109, 103, 111, 105, 107, 113, 106)
KEY_CODES = {
    "return": 36, "enter": 36, "tab": 48, "space": 49, "delete": 51, "esc": 53, "fwd-delete": 117,
    "home": 115, "end": 119, "page-up": 116, "page-down": 121,
    "arrow-left": 123, "arrow-right": 124, "arrow-down": 125, "arrow-up": 126,
    "num-clear": 71, "num-equals": 81, "num-divide": 75, "num-multiply": 67, "num-minus": 78, "num-plus": 69,
    "num-enter": 76, "num-decimal": 65,
    **{f"num-{n}": code for n, code in enumerate((82, 83, 84, 85, 86, 87, 88, 89, 91, 92))},
    **{f"f{n}": code for n, code in enumerate(_FKEYS, 1)},
}
# The keypad keys of KEY_CODES, plus the JIS keypad comma (95) no name covers: input_events.js classifies the same
# set, and paste_chord.js is told it so an ordinary key wins over a keypad key in a named Command chord.
KEYPAD_CODES = tuple(code for name, code in KEY_CODES.items() if name.startswith("num-")) + (95,)
# System keys: NX key types of the NSSystemDefined events (subtype 8) a keyboard's media keys send, the names the
# former helper (cliclick) took for them.
SYSTEM_KEYS = {"volume-up": 0, "volume-down": 1, "brightness-up": 2, "brightness-down": 3, "mute": 7, "play-pause": 16,
               "play-next": 17, "play-previous": 18, "keys-light-up": 21, "keys-light-down": 22, "keys-light-toggle": 23}

# The one place the refusal's field names live (a later contract may rename them).
_REFUSAL_FIELD = "refusal"
_GRANT_PANES = {"accessibility": "Accessibility", "post_events": "Accessibility",
                "screen_recording": "Screen & System Audio Recording", "automation_system_events": "Automation"}
# The reasons the native helpers already give a missing grant (macos_native, macos_capture, macos_stream).
_GRANT_REASONS = {"accessibility_untrusted": "accessibility", "screen_recording_denied": "screen_recording"}


# Typing budget per grapheme, a delivery limit, not a judgement. Measured 21.11.2026 on hosted Macs typing 600
# characters at interval_ms=0 with a pause after each key down and up: 15.44 ms (macos-15-intel), 19.56 and 21.86 ms
# (arm64 macos-15 / macos-26), where 10 ms ran into the deadline at 485 and 514 characters; the pause after the down
# is gone since, and 40 ms keeps about twice the slowest measured rate.
TYPE_MS_PER_CHAR = 40
# type_text's registered timeout_sec: the host kills the child then, counting from its start; the last TYPE_RECEIPT_SEC
# of it are kept for the child's start before the handler and for the receipt after the program.
TYPE_HOST_SEC = 180
TYPE_RECEIPT_SEC = 10
TYPE_WINDOW_SEC = TYPE_HOST_SEC - TYPE_RECEIPT_SEC
_clock = time.monotonic  # the host's deadline counts on this clock too (a test double replaces this name only)


def type_seconds(text: str, interval_ms: int = 0, *, transport_sec: int = 0) -> int:
    """Budget for helper startup/layout, transport (if any), and the measured per-character allowance."""
    need = 10 + transport_sec + len(text) * (max(0, int(interval_ms or 0)) + TYPE_MS_PER_CHAR) // 1000
    return min(TYPE_WINDOW_SEC, need)


# An SSH input call whose ssh exited 0 while the remote sh printed none of the wrapper's lines: it ran no script.
SCRIPT_NOT_RUN = {"dispatched": False, "reason": "remote_script_not_run",
                  "error": "ssh exited 0 but the remote shell printed none of the input wrapper's lines, so the command never "
                           "reached it and nothing was sent: check that ssh passes stdin to the remote command for this "
                           "host (a StdinNull yes in the ssh configuration stops it)"}


def input_started_at() -> float:
    return _clock()


def time_left(until: float | None, cap: float) -> float:
    return cap if until is None else max(0, min(cap, until - _clock()))


def fit(cmd: list[str], timeout: int, *, margin_ms: int = 2000) -> tuple[list[str], float, float | None]:
    """Spend only what is left of typing's original deadline. Zero wait means do not start the helper.
    Other operations have no ``until`` and keep their own fixed timeout."""
    if ops_of(cmd) is None:
        return cmd, timeout, None
    spec = json.loads(cmd[-1])
    end = spec.pop("until", None)
    if not isinstance(end, (int, float)):
        return cmd, timeout, None
    left_ms = int(time_left(end, timeout) * 1000)
    if left_ms <= margin_ms:
        return cmd, 0, end
    spec["budget_ms"] = min(int(spec["budget_ms"]), left_ms - margin_ms)
    return [*cmd[:-1], json.dumps(spec, ensure_ascii=True, separators=(",", ":"))], left_ms / 1000, end


def fit_shell(command: str, timeout: int, *, margin_ms: int) -> tuple[str, float]:
    """``fit`` for the shell-quoted program an SSH Mac runs."""
    try:
        words = shlex.split(command)
    except ValueError:
        return command, timeout
    fitted, wait, _until = fit(words, timeout, margin_ms=margin_ms)
    return (shlex.join(fitted) if fitted is not words else command), wait


def typing_expired(target: dict[str, Any] | None) -> dict[str, Any]:
    """A switch may have completed even though there is no time left to start typing."""
    return {"ok": False, "reason": "typing_budget_exhausted", "dispatched": False, "method": "unicode_events",
            "error": "the typing budget ran out before the input helper could start",
            **({"activation_done": True, "observed_effect": True} if (target or {}).get("activated") else {})}


def ssh_paste_refusal(text: str) -> dict[str, Any] | None:
    """The SSH shell loses NUL; unpaired surrogates cannot reach it as UTF-8. No input stage has run."""
    if "\0" in text:
        reason, detail = "clipboard_nul", "NUL bytes"
    elif re.search(r"[\ud800-\udfff]", text):
        reason, detail = "clipboard_invalid_utf8", "unpaired Unicode surrogates"
    else:
        return None
    return {"ok": False, "backend": "ssh_macos", "reason": reason, "dispatched": False,
            "method": "paste", "error": f"SSH Mac paste cannot carry {detail}; nothing was sent"}


def complete_lines(part: bytes | str | None) -> str:
    """A lost stream can end in the middle of a marker or an application's name. Keep only newline-terminated lines."""
    text = part.decode("utf-8", "replace") if isinstance(part, bytes) else str(part or "")
    return text[:text.rfind("\n") + 1].replace("\r\n", "\n")


def ssh_transport_lost(rc: int | None) -> bool:
    return rc is None or rc < 0 or rc == 255  # no exit, a local signal, or an SSH failure


def ssh_input_receipt(rc: int | None, stdout: str, stderr: str, *, started: bool, completed: bool,
                      method: str, diagnostic: str) -> dict[str, Any]:
    """Wrapper completion, the helper's reports, and the clipboard stage are independent facts."""
    payload: dict[str, Any] = {"ok": rc == 0 and completed, "dispatched": True if completed else None}
    if rc is not None:
        payload["returncode"] = rc
    controls = stdout + stderr  # both streams end at a line boundary
    counted = answer_fields(stdout, stderr, ssh=True) if method in ("cg_events", "unicode_events") else {}
    clipboard = set(controls.split("\n")) & {"__CLIPBOARD_WRITTEN__", "__CLIPBOARD_FAILED__"} if method == "paste" else set()
    if rc == 0 and not (started or completed or counted or clipboard or posting_seen({"method": method}, controls)):
        return {**payload, **SCRIPT_NOT_RUN}
    problem = (diagnostic or f"exit {rc}")[:300]
    if not completed:
        detail = "the input wrapper started" if started else "the wrapper did not report its start"
        payload.update(transport_failed=True, reason="ssh_failed",
                       error=f"ssh did not confirm completion ({problem}); {detail} before the reply was cut short")
    elif rc != 0:
        payload["error"] = problem
    elif counted and _stopped_answer(diagnostic_lines(controls)) is not None:
        payload.update(ok=False, error="the input helper reported stopping before normal completion")
    if "__CLIPBOARD_WRITTEN__" in clipboard:
        payload["clipboard_replaced"] = True
    elif "__CLIPBOARD_FAILED__" in clipboard and not posting_seen({"method": method}, controls):
        payload.update(ok=False, clipboard_replaced=False, dispatched=False, reason="clipboard_failed",
                       error=f"the clipboard write failed on the remote Mac ({problem}); nothing was pasted")
    return {**payload, **counted}


def permission_refusal(grant: str) -> dict[str, Any]:
    """Report who can repair a refusal and where. Building this receipt does not prompt. The host keeps at most 200
    characters of ``where``."""
    where = f"System Settings > Privacy & Security > {_GRANT_PANES[grant]}"
    if grant == "automation_system_events":  # the declaration belongs to the signed app, not to the core
        where += ("; if this app lacks the Automation declaration, only a new signed app build can add it; "
                  "an ordinary core Update cannot.")
    return {_REFUSAL_FIELD: {"capability_unavailable": True, "permission": grant, "repair": "owner", "where": where}}


def proved(payload: dict[str, Any], permission: str) -> dict[str, Any]:
    """A successful answer names the permission the call just proved it holds (``permissions_available``)."""
    if payload.get("ok") is True:
        payload["permissions_available"] = sorted({*payload.get("permissions_available", []), permission})
    return payload


def with_refusal(payload: dict[str, Any]) -> dict[str, Any]:
    """``payload`` with the structured refusal field when its reason is a missing grant (the same field everywhere)."""
    grant = _GRANT_REASONS.get(str(payload.get("reason") or ""))
    return {**payload, **permission_refusal(grant)} if grant else payload


def argv(ops: list[dict[str, Any]], *, remote: bool = False, budget_ms: int = 8000, until: float | None = None) -> list[str]:
    """The program's argv: the file locally, its source over SSH (shell-quoted word by word by the caller), and the
    spec as the one word after it (ASCII JSON, so no locale on either end can change it). ``until``
    is for ``fit`` alone, which takes it out before the program runs."""
    body: dict[str, Any] = {"ops": ops, "budget_ms": int(budget_ms), **({"until": until} if until is not None else {})}
    if remote and ops and ops[0].get("op") != "position":
        body["ssh_receipt"] = True  # the command banner is not the helper's JSON
    spec = json.dumps(body, ensure_ascii=True, separators=(",", ":"))
    program = ["-e", INPUT_EVENTS_JS.read_text(encoding="utf-8")] if remote else [str(INPUT_EVENTS_JS)]
    return ["osascript", "-l", "JavaScript", *program, spec]


def ops_of(cmd: Any) -> list[dict[str, Any]] | None:
    """The operations of an argv this module built, else None."""
    if not isinstance(cmd, list) or cmd[:3] != ["osascript", "-l", "JavaScript"] or len(cmd) < 5:
        return None
    if not (cmd[3] == str(INPUT_EVENTS_JS) or (cmd[3] == "-e" and len(cmd) == 6
                                                and cmd[4] == INPUT_EVENTS_JS.read_text(encoding="utf-8"))):
        return None
    try:
        return json.loads(cmd[-1])["ops"]
    except (ValueError, KeyError, TypeError):
        return None


def method_of(ops: list[dict[str, Any]]) -> str:
    return "unicode_events" if any(op.get("op") == "type" for op in ops) else "cg_events"


def shown(cmd: list[str]) -> list[str]:
    """An input program argv as a receipt shows it: the spec readable (the text as typed, not escaped six times
    longer), the program's source over SSH named rather than repeated."""
    ops = ops_of(cmd)
    if ops is None:
        return cmd
    spec = json.loads(cmd[-1])
    spec.pop("until", None)  # a moment on this host's clock, meaningless in a receipt
    return [*cmd[:3], cmd[3] if cmd[3] != "-e" else "-e input_events.js", json.dumps(spec, ensure_ascii=False)]


_JXA_LOG_PREFIX = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d(?:\.\d+)? osascript\[\d+:[\da-fA-F]+\] ")
SSH_RESULT = "__INPUT_RESULT__ "


def diagnostic_lines(text: str) -> list[str]:
    return [_JXA_LOG_PREFIX.sub("", line.removesuffix("\r")) for line in text.split("\n")]


def _answers(lines: list[str]) -> Iterator[dict[str, Any]]:
    for line in lines:
        try:
            answer = json.loads(line)
        except ValueError:
            continue
        if isinstance(answer, dict):
            yield answer


def _stopped_answer(lines: list[str]) -> dict[str, Any] | None:
    reports = [line.removeprefix("__POSTED__ ") for line in lines if line.startswith("__POSTED__ ")]
    return next((answer for answer in _answers(reports) if type(answer.get("posted")) is int and answer["posted"] >= 0), None)


def answer_fields(stdout: str, stderr: str = "", *, ssh: bool = False) -> dict[str, Any]:
    """Read only the helper's own report. SSH tags its result so a JSON banner is not mistaken for it."""
    lines = diagnostic_lines(f"{stdout}\n{stderr}" if ssh else stderr)
    stopped = _stopped_answer(lines)
    reports = ([line.removeprefix(SSH_RESULT) for line in lines if line.startswith(SSH_RESULT)] if ssh
               else list(reversed(stdout.splitlines())))
    for answer in ((stopped,) if stopped is not None else _answers(reports)):
        if type(answer.get("posted")) is int and answer["posted"] >= 0:
            return {k: answer[k] for k in ("posted", "chars_sent", "chars_total", "override_only")
                    if type(answer.get(k)) is int and answer[k] >= 0}
    return {}


def resolve_argv(prepared: list[Any], *, remote: bool = False) -> tuple[list[str] | None, list[str], list[str]]:
    """For a key sequence: one ``resolve`` call (posts nothing) that finds every character its steps name before the
    first step is sent, and which steps those are; (argv or None when no step names a character, chars, command chars).
    A Command chord step (the chord program's argv) names its character as its last word."""
    chars, command = [], []
    for cmd in prepared:
        for op in ops_of(cmd) or []:
            if isinstance(op.get("char"), str):
                chars.append(op["char"])
        if isinstance(cmd, list) and ops_of(cmd) is None and cmd[:3] == ["osascript", "-l", "JavaScript"] and len(cmd[-1]) == 1:
            command.append(cmd[-1])
    if not chars and not command:
        return None, [], []
    return argv([{"op": "resolve", "chars": chars, "command_chars": command}], remote=remote), chars, command


def position_of(output: Any) -> dict[str, Any]:
    """The pointer the program read (``{"x":..,"y":..}`` on its last line) as receipt fields, else nothing."""
    try:
        at = json.loads(str(output or "").strip().splitlines()[-1])
    except (ValueError, IndexError):
        return {}
    if not (isinstance(at, dict) and all(type(at.get(k)) is int for k in ("x", "y"))):
        return {}
    return {"x": at["x"], "y": at["y"], "coordinate_space": "input (macOS logical points)"}


def resolve_refusal(rc: int | None, stdout: str, stderr: str, *, ssh: bool = False,
                    transport_error: str = "") -> dict[str, Any] | None:
    """The ``resolve`` answer (read on the target after any switch) as a refusal of the whole key sequence: no right
    to post first, then a character no key gives; an answer that cannot be read refuses too, since then nothing is
    known about the layout the steps would land in. None only when every character has its key."""
    cut = bool(transport_error) or (ssh_transport_lost(rc) if ssh else rc is None or rc < 0)
    if cut:
        stdout, stderr = complete_lines(stdout), complete_lines(stderr)
    lines = diagnostic_lines(stdout + "\n" + stderr) if ssh else stdout.strip().splitlines()[-1:]
    if ssh:
        lines = [line.removeprefix(SSH_RESULT) for line in lines if line.startswith(SSH_RESULT)]
    answer = next(_answers(lines), {})
    failure = {"transport_failed": True} if cut else {}
    if answer.get("post_events") is False:  # a complete negative still speaks when the transport did not finish
        return {"ok": False, "reason": "permission_denied", **permission_refusal("post_events"), "dispatched": False,
                **failure, "note": "the input was not sent",
                "error": "this process may not post input events (the Accessibility grant), so no step was sent"}
    missing, command = answer.get("missing"), answer.get("missing_command", [])
    if (answer.get("layout_unread") is True or not isinstance(missing, list) or not isinstance(command, list)
            or not all(isinstance(ch, str) for ch in missing + command) or ((cut or rc != 0) and not (missing or command))):
        why = ("the layout has no key data" if answer.get("layout_unread") is True else
               (transport_error or stderr or stdout or f"exit {rc}").strip()[:300])
        return {"ok": False, "reason": "layout_unread", "dispatched": False, **failure, "note": "the input was not sent",
                "error": f"the characters of the key sequence could not be looked up in the active keyboard layout ({why}), "
                         "so no step was sent"}
    if not (missing or command):
        return None
    layout = answer.get("layout") or "the active keyboard layout"
    return {"ok": False, "reason": "untypable_characters", "untyped": (missing + command)[:20], "dispatched": False, **failure,
            "note": "the input was not sent",
            "error": (f"no key of {layout} gives {', '.join(missing + command)}"
                      + (" (alone or with Shift or Option)" if missing else "") + (" under Command" if command else "")
                      + ", so no step of the sequence was sent: switch the layout, name the shortcut by its character "
                        "under Command, type the text with type_text, or use the app's own commands")}


def posting_seen(payload: dict[str, Any], diagnostics: str) -> bool:
    """Evidence that events went out: the input program's own count above zero, or the paste chord's line naming the
    key it pressed (a paste or a Command shortcut). An exit 0 with no answer (a cut reply, a program that printed
    nothing) proves no grant."""
    posted = payload.get("posted")
    if type(posted) is int:
        return posted > 0
    label = {"paste": r"paste chord: (Command)", "command_chord": r"Command chord: (Command(?:\+Shift)?)"}.get(payload.get("method"))
    return bool(label and any(re.fullmatch(label + r" \+ key code \d+ \(\S+ under \1 in .*\)", line)
                              for line in diagnostic_lines(diagnostics)))


def with_grants(payload: dict[str, Any], results: list[dict[str, Any]]) -> dict[str, Any]:
    """A successful multi-step answer names the grants its steps proved (each step's own ``permissions_available``)."""
    for result in results:
        for grant in result.get("permissions_available") or []:
            proved(payload, grant)
    return payload


def posted_effect(payload: dict[str, Any], diagnostics: str) -> dict[str, Any]:
    """What the input program said it posted decides the input's mark: an answer that posted nothing (an empty text)
    carries no input mark, and one that stopped after posting some keeps the mark and says how much went out. An
    cut local or SSH reply can still carry a complete event report, without proving the outcome of the call."""
    posted = payload.get("posted")
    if payload.get("ok") is not True:
        payload.pop("permissions_available", None)  # a receipt demoted after the first look proves nothing
        if posted is None and payload.get("dispatched") is not False and posting_seen(payload, diagnostics):
            payload.update(observed_effect=True, note=payload["note"] + "; the helper did report posting the chord")
    elif payload.get("method") in POSTING_METHODS and posting_seen(payload, diagnostics):
        proved(payload, "post_events")  # events went out: the right to post them is a fact, not a preflight
    if not isinstance(posted, int):
        return payload
    if payload.get("ok") and posted == 0:
        payload.pop("observed_effect", None)
        payload["note"] = "the input program posted nothing (there was nothing to type): no input reached the screen"
    elif not payload.get("ok") and posted > 0:
        payload["observed_effect"] = True
        typed = f" ({payload['chars_sent']} of {payload.get('chars_total')} characters)" if "chars_sent" in payload else ""
        cut = payload.get("transport_failed") or payload.get("reason") == "input_helper_timeout"
        stopped = not cut and _stopped_answer(diagnostic_lines(diagnostics)) is not None
        tail = ("the rest was not sent" if stopped else "completion is unknown; do not repeat the input blindly")
        report = f"the input program reported posting {posted} event(s){typed}; {tail}"
        payload["note"] = f"{payload['note']}; {report}" if payload.get("note") else report
    else:
        return payload
    if (payload.get("target") or {}).get("activated"):
        payload.update(observed_effect=True, activation_done=True)  # the switch before it is an effect of its own
    return payload


def key_op(mods: list[str], base: str, *, hold_ms: int | None = None) -> dict[str, Any]:
    """One key chord (or a hold of it) as an operation; raises ValueError for a modifier or key macOS has no code for.
    A single printable character is found in the active layout by the program; a named key is its virtual key code."""
    if any(m not in MODIFIERS for m in mods):
        raise ValueError(f"unsupported macOS modifiers {mods!r}")
    op: dict[str, Any] = {"op": "hold" if hold_ms is not None else "keys", "mods": list(mods)}
    if hold_ms is not None:
        op["ms"] = int(hold_ms)
    if base in MODIFIERS:
        op["mods"].append(base)  # a modifier alone: pressed as a modifier, its flag on the way down
        return op
    if len(base) == 1 and base.isprintable() and not base.isspace():
        op["char"] = base
    elif base.lower() in KEY_CODES:
        op["code"] = KEY_CODES[base.lower()]
    elif base.lower() in SYSTEM_KEYS:
        op["system"] = SYSTEM_KEYS[base.lower()]
    else:
        raise ValueError(f"unknown macOS key {base!r}")
    return op


# pyautogui key names (the remote snippets) -> this module's names; pyautogui's "delete" is forward delete.
_PYAUTOGUI_KEYS = {"enter": "return", "escape": "esc", "delete": "fwd-delete", "backspace": "delete",
                   "pagedown": "page-down", "pageup": "page-up", "down": "arrow-down", "up": "arrow-up",
                   "left": "arrow-left", "right": "arrow-right", "winleft": "cmd", "super": "cmd", "meta": "cmd",
                   "command": "cmd", "option": "alt", "control": "ctrl"}


def _call(text: str) -> tuple[str, list[Any], dict[str, Any]]:
    """(name, literal args, literal keywords) of ONE ``pyautogui.<name>(...)`` call; raises on anything else."""
    call = ast.parse(text, mode="eval").body
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)):
        raise ValueError("not a call")
    return call.func.attr, [ast.literal_eval(a) for a in call.args], {k.arg: ast.literal_eval(k.value) for k in call.keywords}


def ops_for_pyautogui(code: str) -> tuple[list[dict[str, Any]], str]:
    """The pyautogui snippets this skill's remote paths emit, as operations for a Mac over SSH; (ops, error)."""
    text = str(code or "").strip()
    if re.fullmatch(r"print\(.*pyautogui\.position\(\)\)", text):
        return [{"op": "position"}], ""
    try:
        m = re.fullmatch(r"(pyautogui\.moveTo\(.*?\)); (pyautogui\.dragTo\(.*\))", text)
        if m:
            (_n, (sx, sy), _k), (_m, (ex, ey), kw) = _call(m.group(1)), _call(m.group(2))
            return [{"op": "drag", "from": [sx, sy], "to": [ex, ey], "button": kw.get("button", "left")}], ""
        name, args, kw = _call(text)
        if name == "click":
            return [{"op": "click", "x": args[0], "y": args[1], "button": kw.get("button", "left"),
                     "count": max(1, min(3, int(kw.get("clicks", 1))))}], ""
        if name == "moveTo":
            return [{"op": "move", "x": args[0], "y": args[1]}], ""
        if name in ("mouseDown", "mouseUp"):
            op = {"op": "button", "down": name == "mouseDown", "button": kw.get("button", "left")}
            if "x" in kw:
                op.update(x=kw["x"], y=kw["y"])
            return [op], ""
        if name == "typewrite":
            return [{"op": "type", "text": str(args[0]), "interval_ms": int(float(kw.get("interval", 0)) * 1000)}], ""
        if name in ("press", "hotkey"):
            keys = [_PYAUTOGUI_KEYS.get(str(t).lower(), str(t).lower() if len(str(t)) > 1 else str(t)) for t in args]
            return [key_op(keys[:-1], keys[-1])], ""
        if name in ("scroll", "hscroll"):
            return [{"op": "scroll", "dy": int(args[0])} if name == "scroll" else {"op": "scroll", "dx": -int(args[0])}], ""
    except (ValueError, SyntaxError, IndexError, TypeError) as exc:
        return [], f"unsupported pyautogui snippet for ssh_macos ({exc}): {text[:120]}"
    return [], f"unsupported pyautogui snippet for ssh_macos: {text[:120]}"
